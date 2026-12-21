"""
Reading and writing the files of the cohort CNV caller.

- read_cohort_parquet / write_cohort_parquet: the cohort of read counts of the genome (bins x samples)
- bin_table: the bins of an existing cohort, as a table
- genome_bins: tile the genome into fixed-length bins (for a new cohort)
- bed_prefixes / write_cov_bed: a coverage BED (chrom, start, end, name, score, strand)
- bedgraph_bin_means: mean of the bedGraph values over each bin (bedtools map -c 4 -o mean)
"""

import os
import shlex
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from ugbio_core.exec_utils import print_and_execute

BIN_COLUMNS = ["chrom", "start", "end"]
COHORT_COMPRESSION_LEVEL = 9  # zstd


def read_cohort_parquet(path: str) -> pd.DataFrame:
    """
    Read a cohort of read counts: chrom, start (0-based), end, then one column per sample (bins x samples).

    Returns
    -------
    pd.DataFrame
        one float64 column per sample, in file order, indexed by the bins: chrom, start (1-based), end
    """
    names = pq.read_schema(path).names
    if names[:3] != BIN_COLUMNS:
        raise ValueError(f"{path}: the first columns must be {BIN_COLUMNS}, got {names[:3]}")
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicated column names")
    cohort = pd.read_parquet(path)
    cohort["start"] += 1
    return cohort.set_index(BIN_COLUMNS).astype(np.float64)


def write_cohort_parquet(cohort: pd.DataFrame, path: str) -> None:
    """Write a cohort (one column per sample, indexed by chrom, start 1-based, end) as a cohort parquet."""
    if list(cohort.index.names) != BIN_COLUMNS:
        raise ValueError(f"the cohort must be indexed by {BIN_COLUMNS}, got {list(cohort.index.names)}")
    if not cohort.columns.is_unique:
        raise ValueError("duplicated sample names")
    out = cohort.astype(np.float64).reset_index()
    out["chrom"] = out["chrom"].astype(str)
    out["start"] = out["start"].astype(np.int64) - 1
    out["end"] = out["end"].astype(np.int64)
    out.to_parquet(path, index=False, compression="zstd", compression_level=COHORT_COMPRESSION_LEVEL)


def bin_table(cohort: pd.DataFrame) -> pd.DataFrame:
    """The bins of an existing cohort (its index) as a table: chrom, start (1-based), end."""
    return cohort.index.to_frame(index=False)


def genome_bins(fasta_index: str, window_length: int, chromosomes: list[str] | None = None) -> pd.DataFrame:
    """
    Tile the genome into bins for a new cohort (bedtools makewindows): each chromosome cut into window_length bins
    from its start, the last one cut at the chromosome end.

    Parameters
    ----------
    fasta_index : str
        reference .fai (chromosome lengths)
    window_length : int
        bin length
    chromosomes : list[str] | None
        chromosomes of the bins, in this order; None: all the chromosomes of the fasta index, in its order

    Returns
    -------
    pd.DataFrame
        chrom, start (1-based), end
    """
    fai = pd.read_csv(fasta_index, sep="\t", header=None, usecols=[0, 1], names=["chrom", "length"], dtype={0: str})
    if chromosomes is not None:
        missing = sorted(set(chromosomes) - set(fai["chrom"]))
        if missing:
            raise ValueError(f"{fasta_index}: no {missing}")
        fai = fai.set_index("chrom").loc[chromosomes].reset_index()
    with tempfile.TemporaryDirectory() as tmp:
        genome, windows = os.path.join(tmp, "genome.txt"), os.path.join(tmp, "windows.bed")
        fai.to_csv(genome, sep="\t", header=False, index=False)
        print_and_execute(f"bedtools makewindows -g {shlex.quote(genome)} -w {int(window_length)}", output_file=windows)
        bins = pd.read_csv(windows, sep="\t", header=None, names=BIN_COLUMNS, dtype={0: str})
    bins["start"] += 1
    return bins


def bed_prefixes(bins: pd.DataFrame) -> list[str]:
    """The 'chrom, start (0-based), end, name' part of the coverage BED lines of the bins (shared by all the BEDs)."""
    chrom = bins["chrom"].to_numpy().astype(str).tolist()
    start = (bins["start"].to_numpy() - 1).tolist()
    end = bins["end"].to_numpy().tolist()
    return [f"{c}\t{s}\t{e}\t.\t" for c, s, e in zip(chrom, start, end, strict=True)]


def write_cov_bed(prefixes: list[str], score: np.ndarray, path: str) -> None:
    """
    Write a coverage BED: chrom, start (0-based), end, name '.', score, strand '.'.

    Parameters
    ----------
    prefixes : list[str]
        bed_prefixes(bins): the bin part of the lines
    score : np.ndarray
        the value of every bin
    path : str
        output BED
    """
    values = np.asarray(score, dtype=np.float64).tolist()
    if len(values) != len(prefixes):
        raise ValueError(f"{len(values)} values for {len(prefixes)} bins")
    with open(path, "w") as f:
        f.writelines(f"{pre}{v}\t.\n" for pre, v in zip(prefixes, values, strict=True))


# ------------------------------------------------------------------------------------------------ bedGraph to bins


def bedgraph_bin_means(bedgraph: str, bins: pd.DataFrame, fasta_index: str, threads: int = 4) -> np.ndarray:
    """
    Mean of the bedGraph values of the lines overlapping each bin, not length-weighted, 0 for bins without lines
    (bedtools map -a bins -b bedgraph -c 4 -o mean).

    TODO(BIOIN-3440): a temporary patch. The current cohorts hold this per-line mean of per-base bedGraphs, so a
    sample has to be binned the same way. Cohorts of mosdepth window means (mosdepth --by) would make this function
    and the per-base coverage of the pipeline unnecessary, but on HG002 they lowered the DEL precision with the
    current filtering model; they need a model retrained on them before they can replace the per-base cohorts.

    The bedGraph is checked against the reference: every chromosome of it has to be in the fasta index, in the same
    order (as mosdepth writes them, in the order of the CRAM header); its lines on chromosomes without bins (e.g. the
    HLA and alt contigs) are skipped. The lines with depth 0 are skipped (grep, which is fast, so that the pipe runs
    at the speed of bedtools map): the bedGraphs of the sequencing data, which the cohorts are built from, have no
    depth-0 lines, and mosdepth's per-base output has them; both give the same means. bedtools map does not check the
    values: a non-numeric one makes its bin 0 (with a warning).

    Parameters
    ----------
    bedgraph : str
        bedGraph (chrom, start, end, value; 0-based), plain or gzip / bgzip compressed; sorted by start within each
        chromosome, with the chromosomes in the order of the fasta index
    bins : pd.DataFrame
        chrom, start (1-based), end; the bins of each chromosome together, sorted by start, not overlapping, with the
        chromosomes in the order of the fasta index
    fasta_index : str
        .fai of the reference the bedGraph was made on (its chromosomes and their order: the bedtools genome file)
    threads : int
        decompression threads (bgzip -@)

    Returns
    -------
    np.ndarray
        one mean per bin, in the order of bins
    """
    chrom = bins["chrom"].astype(str).to_numpy()
    first = np.r_[True, chrom[1:] != chrom[:-1]]  # the first bin of every chromosome
    chroms = chrom[first]
    if len(set(chroms)) != len(chroms) or (np.diff(bins["start"].to_numpy())[~first[1:]] <= 0).any():
        raise ValueError("the bins must be sorted: the bins of each chromosome together, by start")
    fai_chroms = pd.read_csv(fasta_index, sep="\t", header=None, usecols=[0], dtype=str)[0]
    fai_order = {c: i for i, c in enumerate(fai_chroms)}
    missing = [c for c in chroms if c not in fai_order]
    if missing:
        raise ValueError(f"{fasta_index}: no {missing}, chromosomes of the bins")
    if (np.diff([fai_order[c] for c in chroms]) < 0).any():
        raise ValueError(f"the chromosomes of the bins are not in the order of {fasta_index}")
    with tempfile.TemporaryDirectory() as tmp:
        bed = os.path.join(tmp, "bins.bed")
        bins.assign(start=bins["start"] - 1)[BIN_COLUMNS].to_csv(bed, sep="\t", header=False, index=False)
        threads = max(threads, 1)
        read = f"bgzip -dc -@ {threads}" if bedgraph.endswith(".gz") else "cat"
        depth_0 = "\t0(\\.0*)?$"
        q = shlex.quote
        # bedtools map stops reading once it is past the last bin (e.g. at chrM and the alt contigs after chrY), so
        # bgzip and grep can be killed by SIGPIPE (exit 141): not an error, bedtools' own exit code tells; grep also
        # exits 1 when it selects no line
        pipe = (
            f"set -o pipefail; export LC_ALL=C; {{ {read} {q(bedgraph)}; s=$?; [ $s -eq 0 ] || [ $s -eq 141 ]; }}"
            f" | {{ grep -v -E {q(depth_0)}; s=$?; [ $s -le 1 ] || [ $s -eq 141 ]; }}"  # LC_ALL=C: byte-wise grep
            f" | bedtools map -g {q(fasta_index)} -a {q(bed)} -b stdin -c 4 -o mean"
        )
        mapped = os.path.join(tmp, "mapped.bed")
        try:
            print_and_execute(f"bash -c {q(pipe)}", output_file=mapped)
        except subprocess.CalledProcessError as e:
            raise ValueError(f"{bedgraph}: the bedtools map pipe failed (exit {e.returncode})") from e
        if not len(bins):
            return np.zeros(0)
        # empty when the bedGraph has no record left; "." in every bin when none of them is on a bin's chromosome
        values = (
            pd.read_csv(
                mapped,
                sep="\t",
                header=None,
                usecols=[3],
                na_values=".",
                dtype={3: np.float64},
                float_precision="round_trip",
            )[3]
            if os.path.getsize(mapped)
            else pd.Series(dtype=np.float64)
        )
    if values.isna().all():
        raise ValueError(f"{bedgraph}: no record with depth > 0 on the chromosomes of the bins ({', '.join(chroms)})")
    if len(values) != len(bins):
        raise ValueError(f"{bedgraph}: bedtools map gave {len(values)} values for {len(bins)} bins")
    return values.fillna(0.0).to_numpy()
