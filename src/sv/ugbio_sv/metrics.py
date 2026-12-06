"""Per-sample library metrics used to score SV evidence, and the empirical scoring model.

A read's soft clip / indel of length L is scored by how rare such CIGAR elements are in the library:
``phred = -10 log10(#elements of that operator with length >= L / #elements of that operator)``, where reads without
a clip contribute a zero-length element for each end. Scores are capped by the mapping qualities involved.
Discordant pairs are scored by the folded fragment size distribution.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pysam
from ugbio_sv.geometry import CIGAR_CHARS, HARD, end_clip, end_soft_clip, start_clip, start_soft_clip
from ugbio_sv.pairs import estimate_fragment_size, record_alignment

CIGAR_OPS = "MIDNSHP=X"
HQ_MAPQ = 20  # Picard AlignmentSummaryMetricsCollector MAPPING_QUALITY_THRESHOLD
CHIMERA_MAX_INSERT = 100000  # Picard ChimeraUtil.DEFAULT_INSERT_SIZE_LIMIT


@dataclass
class LibraryMetrics:
    """Counts collected from a sample of reads."""

    cigar_counts: dict[str, list[int]] = field(default_factory=lambda: {op: [] for op in CIGAR_OPS})
    # CollectIdsvMetrics
    reads: int = 0
    mapped_reads: int = 0
    max_read_length: int = 0
    max_read_mapped_length: int = 0
    read_pairs: int = 0
    read_pairs_both_mapped: int = 0
    read_pairs_one_mapped: int = 0
    min_proper_pair_fragment_length: int | None = None
    max_proper_pair_fragment_length: int | None = None
    # CollectInsertSizeMetrics (FR orientation, trimmed to median + 10 MAD by finalise)
    insert_sizes: dict[int, int] = field(default_factory=dict)
    insert_sizes_trimmed: bool = False
    # CollectAlignmentSummaryMetrics (PCT_CHIMERAS, PCT_PF_READS_IMPROPER_PAIRS) for the QC gate
    pf_reads_aligned: int = 0
    pf_reads_improper_pairs: int = 0
    chimeras: int = 0
    chimeras_denominator: int = 0
    # regions at or above the coverage threshold: contig -> [[start, end], ...] (1-based closed)
    coverage_blacklist: dict[str, list[list[int]]] = field(default_factory=dict)

    @property
    def max_soft_clip_length(self) -> int:
        """IdsvSamFileMetrics.getMaxSoftClipLength: longest soft clip length in the CIGAR metrics."""
        return max(0, len(self.cigar_counts.get("S", [])) - 1)

    @property
    def pct_chimeras(self) -> float:
        return self.chimeras / self.chimeras_denominator if self.chimeras_denominator else 0.0

    @property
    def pct_improper_pairs(self) -> float:
        return self.pf_reads_improper_pairs / self.pf_reads_aligned if self.pf_reads_aligned else 0.0

    # ------------------------------------------------------------------ collection
    def _count(self, op: str, length: int) -> None:
        counts = self.cigar_counts[op]
        if len(counts) <= length:
            counts.extend([0] * (length + 1 - len(counts)))
        counts[length] += 1

    def add_read(self, read: pysam.AlignedSegment) -> None:  # noqa: C901, PLR0912
        """Accumulate one record with the semantics of the GRIDSS / Picard metric collectors."""
        primary = not read.is_secondary and not read.is_supplementary
        if primary and not read.is_qcfail:
            self._add_alignment_summary(read)
        if read.is_duplicate:
            return
        cigar = read.cigartuples
        # CollectIdsvMetrics
        self.max_read_length = max(self.max_read_length, read.query_length or 0)
        if not read.is_unmapped and cigar:
            span = (read.reference_end + end_clip(cigar)) - (read.reference_start + 1 - start_clip(cigar)) + 1
            self.max_read_mapped_length = max(self.max_read_mapped_length, span)
        if primary:
            if read.is_paired:
                if read.is_proper_pair:
                    fs = abs(estimate_fragment_size(record_alignment(read)))
                    self.max_proper_pair_fragment_length = max(self.max_proper_pair_fragment_length or fs, fs)
                    self.min_proper_pair_fragment_length = min(self.min_proper_pair_fragment_length or fs, fs)
                if read.is_read1:
                    self.read_pairs += 1
                    if not read.is_unmapped and not read.mate_is_unmapped:
                        self.read_pairs_both_mapped += 1
                    elif read.is_unmapped != read.mate_is_unmapped:
                        self.read_pairs_one_mapped += 1
                elif not read.is_unmapped and not read.mate_is_unmapped and read.template_length != 0:
                    # CollectInsertSizeMetrics uses the second of pair; GRIDSS uses the FR histogram
                    if _pair_orientation_fr(read):
                        size = abs(read.template_length)
                        self.insert_sizes[size] = self.insert_sizes.get(size, 0) + 1
            self.reads += 1
            if not read.is_unmapped:
                self.mapped_reads += 1
        # CollectCigarMetrics
        if read.is_unmapped or not cigar:
            return
        found = set()
        for op, length in cigar:
            ch = CIGAR_CHARS[op]
            self._count(ch, length)
            found.add(ch)
        if start_soft_clip(cigar) == 0:
            self._count("S", 0)
        if end_soft_clip(cigar) == 0:
            self._count("S", 0)
        if cigar[0][0] != HARD:
            self._count("H", 0)
        if cigar[-1][0] != HARD:
            self._count("H", 0)
        for ch in CIGAR_OPS:
            if ch not in "SH" and ch not in found:
                self._count(ch, 0)

    def _add_alignment_summary(self, read: pysam.AlignedSegment) -> None:
        if read.is_unmapped:
            return
        self.pf_reads_aligned += 1
        if read.is_paired and not read.is_proper_pair:
            self.pf_reads_improper_pairs += 1
        if read.is_paired and not read.mate_is_unmapped:
            mate_mq = read.get_tag("MQ") if read.has_tag("MQ") else None
            if mate_mq is None or (mate_mq >= HQ_MAPQ and read.mapping_quality >= HQ_MAPQ):
                self.chimeras_denominator += 1
                if (
                    abs(read.template_length) > CHIMERA_MAX_INSERT
                    or read.reference_id != read.next_reference_id
                    or not _pair_orientation_fr(read)
                    or read.has_tag("SA")
                ):
                    self.chimeras += 1
        elif read.mapping_quality >= HQ_MAPQ:
            self.chimeras_denominator += 1
            if read.has_tag("SA"):
                self.chimeras += 1

    def merge(self, other: LibraryMetrics) -> None:
        """Add the counts of ``other`` (e.g. metrics collected in parallel over disjoint regions)."""
        for op, counts in other.cigar_counts.items():
            mine = self.cigar_counts[op]
            if len(mine) < len(counts):
                mine.extend([0] * (len(counts) - len(mine)))
            for i, c in enumerate(counts):
                mine[i] += c
        for key in (
            "reads",
            "mapped_reads",
            "read_pairs",
            "read_pairs_both_mapped",
            "read_pairs_one_mapped",
            "pf_reads_aligned",
            "pf_reads_improper_pairs",
            "chimeras",
            "chimeras_denominator",
        ):
            setattr(self, key, getattr(self, key) + getattr(other, key))
        self.max_read_length = max(self.max_read_length, other.max_read_length)
        self.max_read_mapped_length = max(self.max_read_mapped_length, other.max_read_mapped_length)
        for key, pick in (("min_proper_pair_fragment_length", min), ("max_proper_pair_fragment_length", max)):
            vals = [v for v in (getattr(self, key), getattr(other, key)) if v is not None]
            setattr(self, key, pick(vals) if vals else None)
        for size, c in other.insert_sizes.items():
            self.insert_sizes[size] = self.insert_sizes.get(size, 0) + c
        for contig, ivs in other.coverage_blacklist.items():
            self.coverage_blacklist.setdefault(contig, []).extend(ivs)

    def finalise(self, deviations: float = 10.0) -> None:
        """Trim the insert size histogram to median + deviations * MAD (Picard CollectInsertSizeMetrics output)."""
        if self.insert_sizes and not self.insert_sizes_trimmed:
            median = _histogram_median(self.insert_sizes)
            mad = _histogram_median(_deviation_histogram(self.insert_sizes, median))
            width = int(median + deviations * mad)
            self.insert_sizes = {k: v for k, v in self.insert_sizes.items() if k <= width}
        self.insert_sizes_trimmed = True

    # ------------------------------------------------------------------ io
    def to_json(self, path: str | Path) -> None:
        self.finalise()
        payload = dict(self.__dict__)
        payload["insert_sizes"] = {str(k): v for k, v in self.insert_sizes.items()}
        payload["pct_chimeras"] = self.pct_chimeras
        payload["pct_pf_reads_improper_pairs"] = self.pct_improper_pairs
        Path(path).write_text(json.dumps(payload, indent=1))

    @staticmethod
    def from_json(path: str | Path) -> LibraryMetrics:
        payload = json.loads(Path(path).read_text())
        payload.pop("pct_chimeras", None)
        payload.pop("pct_pf_reads_improper_pairs", None)
        payload["insert_sizes"] = {int(k): v for k, v in payload.get("insert_sizes", {}).items()}
        return LibraryMetrics(**payload)

    @staticmethod
    def from_gridss_working_dir(prefix: str) -> LibraryMetrics:
        """Load GRIDSS CollectGridssMetrics outputs (``<prefix>.cigar_metrics`` etc.)."""
        m = LibraryMetrics()
        for row in _read_picard_table(prefix + ".cigar_metrics"):
            counts = m.cigar_counts[row["OPERATOR"]]
            length = int(row["LENGTH"])
            if len(counts) <= length:
                counts.extend([0] * (length + 1 - len(counts)))
            counts[length] = int(row["COUNT"])
        idsv = _read_picard_table(prefix + ".idsv_metrics")[0]

        def _int(key):
            return int(idsv[key]) if idsv.get(key) not in (None, "") else None

        m.reads = _int("READS") or 0
        m.mapped_reads = _int("MAPPED_READS") or 0
        m.max_read_length = _int("MAX_READ_LENGTH") or 0
        m.max_read_mapped_length = _int("MAX_READ_MAPPED_LENGTH") or 0
        m.read_pairs = _int("READ_PAIRS") or 0
        m.read_pairs_both_mapped = _int("READ_PAIRS_BOTH_MAPPED") or 0
        m.read_pairs_one_mapped = _int("READ_PAIRS_ONE_MAPPED") or 0
        m.min_proper_pair_fragment_length = _int("MIN_PROPER_PAIR_FRAGMENT_LENGTH")
        m.max_proper_pair_fragment_length = _int("MAX_PROPER_PAIR_FRAGMENT_LENGTH")
        insert_path = Path(prefix + ".insert_size_metrics")
        if insert_path.exists():
            m.insert_sizes = _read_picard_histogram(insert_path)
        m.insert_sizes_trimmed = True
        return m


def _pair_orientation_fr(read: pysam.AlignedSegment) -> bool:
    """SamPairUtil.getPairOrientation(read) == FR."""
    if read.is_reverse == read.mate_is_reverse:
        return False
    if read.is_reverse:
        positive_five_prime, negative_five_prime = read.next_reference_start + 1, read.reference_end
    else:
        positive_five_prime = read.reference_start + 1
        negative_five_prime = read.reference_start + 1 + read.template_length
    return positive_five_prime < negative_five_prime


def _histogram_median(hist: dict[float, int]) -> float:
    """htsjdk Histogram.getMedian."""
    count = sum(hist.values())
    if count == 0:
        return 0.0
    keys = sorted(hist)
    if count == 1:
        return float(keys[0])
    if count % 2 == 0:
        mid_low = count / 2
        mid_high = mid_low + 1
    else:
        mid_low = mid_high = math.ceil(count / 2)
    total = 0
    low_value = high_value = None
    for k in keys:
        total += hist[k]
        if low_value is None and total >= mid_low:
            low_value = k
        if high_value is None and total >= mid_high:
            high_value = k
            break
    return (low_value + high_value) / 2


def _deviation_histogram(hist: dict[int, int], median: float) -> dict[float, int]:
    dev: dict[float, int] = {}
    for k, v in hist.items():
        d = abs(k - median)
        dev[d] = dev.get(d, 0) + v
    return dev


def _read_picard_table(path: str | Path) -> list[dict[str, str]]:
    lines = [ln.rstrip("\n") for ln in Path(path).read_text().splitlines()]
    rows: list[dict[str, str]] = []
    header = None
    for ln in lines:
        if ln.startswith("## METRICS CLASS"):
            header = None
            continue
        if not ln or ln.startswith("#"):
            if header is not None and not ln:
                break
            continue
        fields = ln.split("\t")
        if header is None:
            header = fields
        else:
            rows.append(dict(zip(header, fields + [""] * (len(header) - len(fields)), strict=False)))
    return rows


def _read_picard_histogram(path: Path) -> dict[int, int]:
    hist: dict[int, int] = {}
    in_hist = False
    for ln in path.read_text().splitlines():
        if ln.startswith("## HISTOGRAM"):
            in_hist = True
            continue
        if in_hist:
            if not ln.strip():
                break
            fields = ln.split("\t")
            if fields[0].isdigit():
                hist[int(fields[0])] = int(fields[1])
    return hist


def _phred_table(counts: list[int]) -> list[float]:
    total = sum(counts)
    phred = []
    score = 0.0
    cumsum = total
    for c in counts:
        if cumsum > 0:
            score = -10 * math.log10(max(1, cumsum) / max(1, total))
        phred.append(score)
        cumsum -= c
    return phred or [0.0]


def phred_from_probability(pr: float) -> float:
    return -10 * math.log10(pr) if pr > 0 else 0.0


class ScoringModel:
    """FastEmpiricalReferenceLikelihood scoring (one dominant term, capped by MAPQ)."""

    def __init__(self, metrics: LibraryMetrics):
        self.metrics = metrics
        self._phred = {op: _phred_table(counts) for op, counts in metrics.cigar_counts.items()}
        hist = metrics.insert_sizes
        self._insert_total = sum(hist.values())
        self._insert_cdf: dict[int, float] = {}
        if hist:
            cum = 0
            for size in range(max(hist) + 1):
                cum += hist.get(size, 0)
                self._insert_cdf[size] = cum / self._insert_total
            self._insert_lo, self._insert_hi = min(hist), max(hist)

    def cigar_phred(self, op: str, length: int) -> float:
        if length < 0:
            return 0.0
        table = self._phred[op]
        return table[length] if length < len(table) else table[-1]

    def split_read(self, clip_length: int, mapq1: int, mapq2: int) -> float:
        return min(self.cigar_phred("S", clip_length), mapq1, mapq2)

    def soft_clip(self, clip_length: int, mapq: int) -> float:
        return min(self.cigar_phred("S", clip_length), mapq)

    def indel(self, op: str, length: int, mapq: int) -> float:
        return min(self.cigar_phred(op, length), mapq)

    def read_pair(self, fragment_size: int, mapq1: int, mapq2: int) -> float:
        return min(phred_from_probability(self._read_pair_folded_cdf(fragment_size)), mapq1, mapq2)

    def unmapped_mate(self, mapq: int) -> float:
        m = self.metrics
        one = max(1, m.read_pairs_one_mapped)
        return min(phred_from_probability(one / max(1, m.read_pairs_one_mapped, m.mapped_reads)), mapq)

    def _read_pair_folded_cdf(self, fragment_size: int) -> float:
        total_pairs = self.metrics.read_pairs_both_mapped
        if total_pairs <= 0:
            return 1.0
        from_distribution = 0.0
        if self._insert_total and fragment_size > 0 and self._insert_lo <= fragment_size <= self._insert_hi:
            upper = 1.0 - self._insert_cdf.get(fragment_size - 1, 0.0)
            lower = self._insert_cdf.get(fragment_size, 1.0)
            from_distribution = min(upper, lower) * self._insert_total
        dp_pairs = total_pairs - self._insert_total + from_distribution
        return min(1.0, dp_pairs / total_pairs)


def assembly_quality(rp: int, rpq: float, sc: int, scq: float, local_mapq: int, remote_mapq: int | None) -> float:
    qual = rpq + scq
    qual = min(local_mapq * (rp + sc), qual)
    if remote_mapq is not None:
        qual = min(remote_mapq * (rp + sc), qual)
    return qual
