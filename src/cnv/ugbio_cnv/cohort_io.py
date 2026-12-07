"""
Reading and writing the files of the cohort CNV caller (the formats of the R cn.mops scripts it replaces).

- read_cohort_parquet / write_cohort_parquet: the cohort of read counts of the genome (bins x samples)
- genome_bins: the bins of a cohort (the genome tiled with fixed-length windows)
- write_cov_bed: a coverage BED as rtracklayer::export.bed writes it (chrom, start, end, name, score, strand)
- write_cnvs_csv: the CNV calls in the layout of cn.mops cnvs() written by write.csv (the input of process_cnvs)
- bedgraph_bin_means: mean of the bedGraph values over each bin, as bedtools map -c 4 -o mean prints it
"""

import shutil
import subprocess

import numba
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BIN_COLUMNS = ["chrom", "start", "end"]
COHORT_COMPRESSION_LEVEL = 9  # zstd: smaller than the R RDS, reads in about a second
CNVS_CSV_COLUMNS = ["seqnames", "start", "end", "width", "strand", "sampleName", "median", "mean", "CN"]


def read_cohort_parquet(path: str) -> pd.DataFrame:
    """
    Read a cohort of read counts: chrom, start (0-based), end, then one column per sample (bins x samples).

    Returns
    -------
    pd.DataFrame
        chrom, start (1-based, as the R GRanges had it), end, then one float64 column per sample, in file order
    """
    table = pq.read_table(path)
    names = table.column_names
    if names[:3] != BIN_COLUMNS:
        raise ValueError(f"{path}: the first columns must be {BIN_COLUMNS}, got {names[:3]}")
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicated column names")
    chrom = pc.dictionary_encode(table.column("chrom")).combine_chunks()
    bins = pd.DataFrame(
        {
            "chrom": np.asarray(chrom.dictionary.to_pylist(), dtype=object)[chrom.indices.to_numpy()],
            "start": table.column("start").to_numpy().astype(np.int64) + 1,
            "end": table.column("end").to_numpy().astype(np.int64),
        }
    )
    counts = np.empty((len(names) - 3, table.num_rows), dtype=np.float64)  # samples x bins: pandas' block layout
    for j, name in enumerate(names[3:]):
        counts[j] = table.column(name).cast(pa.float64()).to_numpy()
    samples = pd.DataFrame(counts.T, columns=names[3:], copy=False)
    return pd.concat([bins, samples], axis=1)


def write_cohort_parquet(cohort: pd.DataFrame, path: str) -> None:
    """Write a bins x samples table (1-based start, as read_cohort_parquet returns it) as a cohort parquet."""
    samples = sample_columns(cohort)
    if len(set(samples)) != len(samples):
        raise ValueError("duplicated sample names")
    table = pa.table(
        {
            "chrom": pa.array(cohort["chrom"].astype(str).to_numpy(), pa.string()),
            "start": pa.array(cohort["start"].to_numpy(dtype=np.int64) - 1, pa.int64()),
            "end": pa.array(cohort["end"].to_numpy(dtype=np.int64), pa.int64()),
            **{c: pa.array(cohort[c].to_numpy(dtype=np.float64), pa.float64()) for c in samples},
        }
    )
    pq.write_table(table, path, compression="zstd", compression_level=COHORT_COMPRESSION_LEVEL)


def genome_bins(fasta_index: str, window_length: int, chromosomes: list[str] | None = None) -> pd.DataFrame:
    """
    The bins of a cohort: each chromosome tiled with window_length bins from its start, the last one cut at the
    chromosome end (as cn.mops getReadCountsFromBAM makes them); chrom, start (1-based), end.
    """
    fai = pd.read_csv(fasta_index, sep="\t", header=None, usecols=[0, 1], names=["chrom", "length"], dtype={0: str})
    if chromosomes is not None:
        missing = sorted(set(chromosomes) - set(fai["chrom"]))
        if missing:
            raise ValueError(f"{fasta_index}: no {missing}")
        fai = fai.set_index("chrom").loc[chromosomes].reset_index()
    parts = []
    for chrom, length in zip(fai["chrom"].tolist(), fai["length"].tolist(), strict=True):
        start = np.arange(1, length + 1, window_length, dtype=np.int64)
        parts.append(
            pd.DataFrame({"chrom": chrom, "start": start, "end": np.minimum(start + window_length - 1, length)})
        )
    return pd.concat(parts, ignore_index=True)


def sample_columns(df: pd.DataFrame) -> list[str]:
    """The sample columns of a bins x samples table."""
    return [c for c in df.columns if c not in BIN_COLUMNS]


def _format_score(values: np.ndarray) -> list[str]:
    """Numbers as R's as.character / format with 15 significant digits (rtracklayer and write.csv), NaN as NA."""
    values = np.asarray(values, dtype=np.float64) + 0.0  # -0.0 -> 0
    return ["NA" if np.isnan(v) else "%.15g" % v for v in values]  # noqa: UP031


def bed_prefixes(bins: pd.DataFrame) -> list[str]:
    """The 'chrom, start (0-based), end, name' part of the coverage BED lines of the bins (shared by all the BEDs)."""
    chrom = bins["chrom"].to_numpy().astype(str).tolist()
    start = (bins["start"].to_numpy() - 1).tolist()
    end = bins["end"].to_numpy().tolist()
    return [f"{c}\t{s}\t{e}\t.\t" for c, s, e in zip(chrom, start, end, strict=True)]


def write_cov_bed(bins: pd.DataFrame, score: np.ndarray, path: str, prefixes: list[str] | None = None) -> None:
    """
    Write a coverage BED as rtracklayer::export.bed of a GRanges with a score column (name and strand '.');
    prefixes: bed_prefixes(bins), when several BEDs of the same bins are written.
    """
    prefixes = bed_prefixes(bins) if prefixes is None else prefixes
    score_s = _format_score(np.asarray(score, dtype=np.float64))
    if len(score_s) != len(prefixes):
        raise ValueError(f"{len(score_s)} values for {len(prefixes)} bins")
    with open(path, "w") as f:
        f.writelines(map(lambda pre, v: f"{pre}{v}\t.\n", prefixes, score_s))


def write_cnvs_csv(cnvs: pd.DataFrame, path: str) -> None:
    """Write CNV calls (chrom, start, end, sampleName, median, mean, CN; 1-based start) as cnvs() by write.csv."""
    out = pd.DataFrame(
        {
            "seqnames": cnvs["chrom"].to_numpy(),
            "start": cnvs["start"].to_numpy(),
            "end": cnvs["end"].to_numpy(),
            "width": (cnvs["end"] - cnvs["start"] + 1).to_numpy(),
            "strand": "*",
            "sampleName": cnvs["sampleName"].to_numpy(),
            "median": _format_score(cnvs["median"].to_numpy(dtype=np.float64)),
            "mean": _format_score(cnvs["mean"].to_numpy(dtype=np.float64)),
            "CN": cnvs["CN"].to_numpy(),
        },
        columns=CNVS_CSV_COLUMNS,
    )
    out.to_csv(path, index=False)


# ------------------------------------------------------------------------------------------------ bedGraph to bins

_CHUNK = 1 << 26  # bytes of the decompressed bedGraph parsed at a time
_PARTS = 64  # pieces of a chunk parsed in parallel
_ERR_UNSORTED = 1
_ERR_FORMAT = 2
_NL, _TAB, _CR, _HASH, _MINUS, _PLUS, _DOT, _ZERO, _NINE, _E, _UPPER_E = 10, 9, 13, 35, 45, 43, 46, 48, 57, 101, 69


@numba.njit(cache=True, nogil=True)
def _parse_float(buf, i, end):
    """
    The decimal number at buf[i:end] (sign, digits, fraction, exponent); returns the value, the index after it and
    whether it is a number (a digit in the mantissa, and in the exponent if there is one).
    """
    neg = False
    if i < end and (buf[i] == _MINUS or buf[i] == _PLUS):
        neg = buf[i] == _MINUS
        i += 1
    v = 0.0
    digits = i
    while i < end and _ZERO <= buf[i] <= _NINE:
        v = v * 10.0 + (buf[i] - _ZERO)
        i += 1
    ok = i > digits
    if i < end and buf[i] == _DOT:
        i += 1
        scale = 1.0
        frac = 0.0
        digits = i
        while i < end and _ZERO <= buf[i] <= _NINE:
            frac = frac * 10.0 + (buf[i] - _ZERO)
            scale *= 10.0
            i += 1
        ok = ok or i > digits
        v += frac / scale
    if i < end and (buf[i] == _E or buf[i] == _UPPER_E):
        i += 1
        eneg = False
        if i < end and (buf[i] == _MINUS or buf[i] == _PLUS):
            eneg = buf[i] == _MINUS
            i += 1
        e = 0
        digits = i
        while i < end and _ZERO <= buf[i] <= _NINE:
            e = e * 10 + (buf[i] - _ZERO)
            i += 1
        ok = ok and i > digits
        v = v * 10.0 ** (-e if eneg else e)
    return (-v if neg else v), i, ok


@numba.njit(cache=True, nogil=True)
def _parse_int(buf, i, end):
    v = 0
    j = i
    while j < end and _ZERO <= buf[j] <= _NINE:
        v = v * 10 + (buf[j] - _ZERO)
        j += 1
    return v, j, j > i


@numba.njit(cache=True, nogil=True)
def _find_chrom(buf, s, e, names, name_off):
    for c in range(name_off.shape[0] - 1):
        a, b = name_off[c], name_off[c + 1]
        if b - a == e - s:
            same = True
            for t in range(b - a):
                if names[a + t] != buf[s + t]:
                    same = False
                    break
            if same:
                return c
    return -1


@numba.njit(cache=True, nogil=True)
def _count_lines(buf, lo, hi):
    n = 0
    for i in range(lo, hi):
        if buf[i] == _NL:
            n += 1
    return n


@numba.njit(cache=True, nogil=True)
def _parse_fields(buf, tab, hi):
    """
    start, end and depth after the chrom (buf[tab] is its tab), the index where parsing stopped and whether the fields
    are valid: every field and its separator are checked, and parsing stays on the line (a missing field is not taken
    from the next line).
    """
    end, v = 0, 0.0
    start, j, ok = _parse_int(buf, tab + 1, hi)
    ok = ok and j < hi and buf[j] == _TAB
    if ok:
        end, j, ok = _parse_int(buf, j + 1, hi)
        ok = ok and j < hi and buf[j] == _TAB
    if ok:
        v, j, ok = _parse_float(buf, j + 1, hi)
        ok = ok and (j == hi or buf[j] == _NL or buf[j] == _TAB or buf[j] == _CR)
    return start, end, v, j, ok


@numba.njit(cache=True, nogil=True)
def _parse_part(buf, lo, hi, names, name_off, out_c, out_s, out_e, out_v, k):  # noqa: PLR0913
    """Parse the complete lines of buf[lo:hi] into out_*[k:]; chrom -1: not in the bins, -2: comment / empty line."""
    i = lo
    prev_s, prev_e, prev_c = 0, 0, -1
    while i < hi:
        tab = i
        while tab < hi and buf[tab] != _TAB and buf[tab] != _NL:
            tab += 1
        if tab == i or buf[i] == _HASH or buf[tab] == _NL:
            out_c[k] = -2 if (tab == i or buf[i] == _HASH) else -3
            while tab < hi and buf[tab] != _NL:
                tab += 1
            i = tab + 1
            k += 1
            continue
        same = (tab - i) == (prev_e - prev_s) and prev_c != -4  # noqa: PLR2004
        if same:
            for t in range(tab - i):
                if buf[prev_s + t] != buf[i + t]:
                    same = False
                    break
        if not same:
            prev_c = _find_chrom(buf, i, tab, names, name_off)
            prev_s, prev_e = i, tab
        start, end, v, j, ok = _parse_fields(buf, tab, hi)
        out_c[k] = prev_c if ok else -3
        out_s[k] = start
        out_e[k] = end
        out_v[k] = v
        while j < hi and buf[j] != _NL:
            j += 1
        i = j + 1
        k += 1


@numba.njit(parallel=True, cache=True, nogil=True)
def _parse_chunk(buf, n, names, name_off, parts):
    """Parse buf[:n] (complete lines) in parallel; parts: the line-aligned piece boundaries."""
    npart = parts.shape[0] - 1
    lines = np.zeros(npart + 1, dtype=np.int64)
    for t in numba.prange(npart):
        lines[t + 1] = _count_lines(buf, parts[t], parts[t + 1])
    for t in range(npart):
        lines[t + 1] += lines[t]
    m = lines[npart]
    out_c = np.empty(m, dtype=np.int32)
    out_s = np.empty(m, dtype=np.int64)
    out_e = np.empty(m, dtype=np.int64)
    out_v = np.empty(m, dtype=np.float64)
    for t in numba.prange(npart):
        _parse_part(buf, parts[t], parts[t + 1], names, name_off, out_c, out_s, out_e, out_v, lines[t])
    return out_c, out_s, out_e, out_v


@numba.njit(cache=True, nogil=True)
def _accumulate(out_c, out_s, out_e, out_v, chrom_bins, bin_start, bin_end, sums, counts, state):  # noqa: PLR0913
    """
    Add the parsed lines with a value > 0, in file order, to the bins they overlap (as bedtools map, in the same
    summation order).

    state: [current chrom (-1: none), next bin of the chrom, previous start, error code]
    """
    for k in range(out_c.shape[0]):
        c = out_c[k]
        if c == -2:  # noqa: PLR2004
            continue
        if c == -3:  # noqa: PLR2004
            state[3] = _ERR_FORMAT
            return
        if c != state[0]:
            state[0] = c
            state[1] = chrom_bins[c] if c >= 0 else 0
            state[2] = -1
        if c < 0 or out_v[k] <= 0:
            continue
        start = out_s[k]
        if start < state[2]:
            state[3] = _ERR_UNSORTED
            return
        state[2] = start
        last = chrom_bins[c + 1]
        p = state[1]
        while p < last and bin_end[p] <= start:
            p += 1
        state[1] = p
        end = out_e[k]
        v = out_v[k]
        q = p
        while q < last and bin_start[q] < end:
            sums[q] += v
            counts[q] += 1
            q += 1


def _open_text(path: str, threads: int):
    """The decompressed bytes of path: bgzip -dc (parallel) for .gz when bgzip is on the PATH, else gzip / plain."""
    if path.endswith(".gz"):
        bgzip = shutil.which("bgzip")
        if bgzip:
            proc = subprocess.Popen(  # noqa: S603
                [bgzip, "-dc", "-@", str(max(threads, 1)), path], stdout=subprocess.PIPE, bufsize=0
            )
            return proc.stdout, proc
        import gzip  # noqa: PLC0415

        return gzip.open(path, "rb"), None
    return open(path, "rb"), None  # noqa: SIM115


def _read_full(stream, view) -> int:
    """Fill view from stream (pipes return short reads); returns the bytes read (< len(view) only at the end)."""
    got = 0
    while got < len(view):
        r = stream.readinto(view[got:])
        if not r:
            break
        got += r
    return got


@numba.njit(cache=True, nogil=True)
def _line_parts(buf, lo, hi, nparts):
    """Boundaries of about nparts pieces of buf[lo:hi], each ending after a newline (buf[hi - 1] is one)."""
    cuts = np.empty(nparts + 1, dtype=np.int64)
    cuts[0] = lo
    m = 1
    for t in range(1, nparts):
        pos = max(lo + (hi - lo) * t // nparts, cuts[m - 1])
        while pos < hi and buf[pos] != _NL:
            pos += 1
        if pos + 1 >= hi:
            break
        if pos + 1 > cuts[m - 1]:
            cuts[m] = pos + 1
            m += 1
    cuts[m] = hi
    return cuts[: m + 1]


@numba.njit(cache=True, nogil=True)
def _last_line_end(buf, lo, hi):
    """Index after the last newline of buf[lo:hi] (lo if none)."""
    for i in range(hi - 1, lo - 1, -1):
        if buf[i] == _NL:
            return i + 1
    return lo


def _round_sig10(x: np.ndarray) -> np.ndarray:
    """Values as bedtools prints them (ostream precision 10, i.e. %.10g) and reads back."""
    return np.array([float(f"{v:.10g}") for v in x.tolist()], dtype=np.float64)


def _bin_index(bins: pd.DataFrame):
    """Bins grouped by chromosome (in order of first appearance), checked sorted and not overlapping."""
    chrom = bins["chrom"].to_numpy().astype(str)
    uniq = pd.unique(chrom)
    order = np.argsort(pd.Categorical(chrom, categories=uniq).codes, kind="stable")
    b_chrom = chrom[order]
    bin_start = bins["start"].to_numpy(dtype=np.int64)[order] - 1
    bin_end = bins["end"].to_numpy(dtype=np.int64)[order]
    first = np.searchsorted(pd.Categorical(b_chrom, categories=uniq).codes, np.arange(len(uniq)))
    chrom_bins = np.concatenate([first, [len(b_chrom)]]).astype(np.int64)
    for c, lo, hi in zip(uniq, chrom_bins[:-1], chrom_bins[1:], strict=True):
        if (np.diff(bin_start[lo:hi]) < 0).any() or (bin_start[lo + 1 : hi] < bin_end[lo : hi - 1]).any():
            raise ValueError(f"bins of {c} are not sorted / overlap")
    encoded = [str(c).encode() for c in uniq]
    names = np.frombuffer(b"".join(encoded), dtype=np.uint8).copy() if encoded else np.zeros(0, np.uint8)
    name_off = np.concatenate([[0], np.cumsum([len(e) for e in encoded])]).astype(np.int64)
    return order, names, name_off, chrom_bins, bin_start, bin_end


def bedgraph_bin_means(bedgraph: str, bins: pd.DataFrame, threads: int = 4) -> np.ndarray:
    """
    Mean of the bedGraph values of the records overlapping each bin, not length-weighted, 0 for bins without records:
    the values of bedtools map -a bins -b bedgraph -c 4 -o mean (printed with 10 significant digits, '.' as 0).
    The records with value <= 0 are skipped (awk '$4 > 0'): the bedGraphs of the sequencing data, which the cohorts
    are built from, have no depth-0 records, and mosdepth's per-base output has them; both give the same means.

    The bedGraph must be sorted by start within each chromosome; chromosomes not in the bins are skipped.

    Parameters
    ----------
    bedgraph : str
        bedGraph (chrom, start, end, value; 0-based), plain or gzip / bgzip compressed
    bins : pd.DataFrame
        chrom, start (1-based), end; sorted by start and not overlapping within each chromosome
    threads : int
        decompression threads (bgzip -@)

    Returns
    -------
    np.ndarray
        one mean per bin, in the order of bins
    """
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    order, names, name_off, chrom_bins, bin_start, bin_end = _bin_index(bins)
    sums = np.zeros(len(order))
    counts = np.zeros(len(order), dtype=np.int64)
    state = np.array([-1, 0, -1, 0], dtype=np.int64)
    reserve = _CHUNK  # room before each chunk for the incomplete last line of the previous one
    bufs = [np.empty(reserve + _CHUNK + 1, dtype=np.uint8) for _ in range(2)]
    stream, proc = _open_text(bedgraph, threads)

    def fill(buf):
        return _read_full(stream, memoryview(buf)[reserve : reserve + _CHUNK])

    try:
        with ThreadPoolExecutor(1) as pool:
            cur = 0
            got = fill(bufs[cur])
            carry = np.zeros(0, dtype=np.uint8)
            while True:
                buf = bufs[cur]
                eof = got < _CHUNK
                nxt = None if eof else pool.submit(fill, bufs[1 - cur])  # read the next chunk while parsing
                lo, hi = reserve - len(carry), reserve + got
                buf[lo:reserve] = carry
                if eof and hi > lo and buf[hi - 1] != _NL:
                    buf[hi] = _NL
                    hi += 1
                end = hi if eof else _last_line_end(buf, lo, hi)
                if end > lo:
                    parts = _line_parts(buf, lo, end, _PARTS)
                    out = _parse_chunk(buf, end, names, name_off, parts)
                    _accumulate(*out, chrom_bins, bin_start, bin_end, sums, counts, state)
                    if state[3]:
                        problem = "is not sorted" if state[3] == _ERR_UNSORTED else "has a malformed line"
                        raise ValueError(f"{bedgraph} {problem}")
                carry = buf[end:hi].copy()
                if len(carry) > reserve:
                    raise ValueError(f"{bedgraph}: line longer than {reserve} bytes")
                if eof:
                    break
                got = nxt.result()
                cur = 1 - cur
    finally:
        stream.close()
        if proc is not None and proc.wait() != 0 and proc.returncode != -13:  # noqa: PLR2004 - SIGPIPE on early close
            raise RuntimeError(f"bgzip -dc {bedgraph} failed ({proc.returncode})")
    means = np.zeros(len(order))
    has = counts > 0
    means[has] = _round_sig10(sums[has] / counts[has])
    out_means = np.empty(len(order))
    out_means[order] = means
    return out_means
