"""Per-sample library metrics (the ``sv_collect_metrics`` JSON).

For paired-end libraries the annotation needs the concordant fragment size range (the central 99.5% of the FR
insert size histogram, as GRIDSS) and the longest read: concordant pairs give the REFPAIR reference support, and the
allele fraction leaves REFPAIR out for events shorter than the fragments. The chimeric read rate (``pct_chimeras``)
feeds the pipeline's read quality gate. The histogram is only collected; the JSON keeps the range.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pysam
from ugbio_sv.geometry import end_clip, start_clip

HQ_MAPQ = 20  # Picard AlignmentSummaryMetricsCollector MAPPING_QUALITY_THRESHOLD
CHIMERA_MAX_INSERT = 100000  # Picard ChimeraUtil.DEFAULT_INSERT_SIZE_LIMIT
# GRIDSS READ_PAIR_CONCORDANT_PERCENT default is the Java float 0.995f
CONCORDANT_PERCENT = float(np.float32(0.995))


@dataclass
class LibraryMetrics:
    """Counts collected over the input reads."""

    # CollectIdsvMetrics: the longest read or mapped read span (with its clips), and the pair count
    max_read_length: int = 0
    read_pairs: int = 0
    # concordant fragment size range, set from the insert size histogram by finalise (0: no FR pairs)
    min_fragment_size: int = 0
    max_fragment_size: int = 0
    # CollectAlignmentSummaryMetrics (PCT_CHIMERAS) for the QC gate
    chimeras: int = 0
    chimeras_denominator: int = 0
    # CollectInsertSizeMetrics histogram (FR, second of pair); not written to the JSON
    insert_sizes: dict[int, int] = field(default_factory=dict)

    @property
    def pct_chimeras(self) -> float:
        return self.chimeras / self.chimeras_denominator if self.chimeras_denominator else 0.0

    def add_read(self, read: pysam.AlignedSegment) -> None:
        """Accumulate one record with the semantics of the GRIDSS / Picard metric collectors."""
        primary = not (read.is_secondary or read.is_supplementary)
        unmapped = read.is_unmapped
        if primary and not read.is_qcfail and not unmapped:
            self._add_alignment_summary(read)
        if read.is_duplicate:
            return
        length = read.query_length or 0
        if not unmapped and (cigar := read.cigartuples):
            length = max(length, read.reference_end - read.reference_start + start_clip(cigar) + end_clip(cigar))
        self.max_read_length = max(self.max_read_length, length)
        if not primary or not read.is_paired:
            return
        if read.is_read1:
            self.read_pairs += 1
        elif not unmapped and not read.mate_is_unmapped and read.template_length != 0 and _pair_orientation_fr(read):
            size = abs(read.template_length)
            self.insert_sizes[size] = self.insert_sizes.get(size, 0) + 1

    def _add_alignment_summary(self, read: pysam.AlignedSegment) -> None:
        """CollectAlignmentSummaryMetrics, for a mapped primary PF record."""
        if read.is_paired and not read.mate_is_unmapped:
            try:
                mate_mq = read.get_tag("MQ")
            except KeyError:
                mate_mq = None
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
        """Add the counts of ``other`` (metrics collected in parallel over disjoint regions)."""
        self.max_read_length = max(self.max_read_length, other.max_read_length)
        self.read_pairs += other.read_pairs
        self.chimeras += other.chimeras
        self.chimeras_denominator += other.chimeras_denominator
        for size, c in other.insert_sizes.items():
            self.insert_sizes[size] = self.insert_sizes.get(size, 0) + c

    def finalise(self, deviations: float = 10.0) -> None:
        """Trim the insert size histogram to median + deviations * MAD (Picard CollectInsertSizeMetrics output) and
        set the concordant fragment size range from it (GRIDSS ``PercentageReadPairConcordanceCalculator``)."""
        if not self.insert_sizes:
            return
        sizes = np.array(sorted(self.insert_sizes))
        counts = np.array([self.insert_sizes[s] for s in sizes])
        median = _median(sizes, counts)
        keep = sizes <= int(median + deviations * _median(np.abs(sizes - median), counts))
        self.insert_sizes = dict(zip(sizes[keep].tolist(), counts[keep].tolist(), strict=True))
        self.min_fragment_size, self.max_fragment_size = insert_size_bounds(sizes[keep], counts[keep])

    def to_json(self, path: str | Path) -> None:
        payload = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "insert_sizes"}
        payload["pct_chimeras"] = self.pct_chimeras  # read by the pipeline's read quality gate
        Path(path).write_text(json.dumps(payload, indent=1))

    @staticmethod
    def from_json(path: str | Path) -> LibraryMetrics:
        payload = json.loads(Path(path).read_text())
        payload.pop("pct_chimeras", None)  # computed from the counts
        return LibraryMetrics(**payload)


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


def _median(values: np.ndarray, counts: np.ndarray) -> float:
    """htsjdk Histogram.getMedian: the middle value, or the mean of the two middle values for an even count."""
    order = np.argsort(values, kind="stable")
    values, cum = values[order], np.cumsum(counts[order])
    n = int(cum[-1])
    return (values[np.searchsorted(cum, (n + 1) // 2)] + values[np.searchsorted(cum, n // 2 + 1)]) / 2


def insert_size_bounds(sizes: np.ndarray, counts: np.ndarray, concordant_percent: float = CONCORDANT_PERCENT) -> tuple:
    """Apache ``inverseCumulativeProbability`` (smallest size with CDF >= p) at both tails; ``sizes`` sorted."""
    cdf = np.cumsum(counts / float(counts.sum()))  # sequential sum, as the Java loop
    tail = (1.0 - concordant_percent) / 2
    lo, hi = (min(int(np.searchsorted(cdf, p)), len(sizes) - 1) for p in (tail, 1.0 - tail))
    return int(sizes[lo]), int(sizes[hi])
