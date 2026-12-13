"""Read pair concordance, for the REFPAIR reference support of paired-end libraries.

Mirrors GRIDSS ``ReadPairConcordanceCalculator`` / ``SAMRecordUtil`` (FR libraries). The mate of a record is only
known through the record's mate fields (and the optional ``MC`` tag). When ``MC`` is absent the mate has an empty
CIGAR (alignment end = start - 1), exactly as htsjdk models a record with CIGAR ``*``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pysam
from ugbio_sv.geometry import HARD, end_clip, parse_cigar, read_length, ref_length, start_clip

if TYPE_CHECKING:
    from ugbio_sv.metrics import LibraryMetrics

# GRIDSS READ_PAIR_CONCORDANT_PERCENT default is the Java float 0.995f
CONCORDANT_PERCENT = float(np.float32(0.995))


@dataclass(slots=True)
class Alignment:
    """The subset of a SAM record (or of its mate, reconstructed from the mate fields) used for pair logic."""

    tid: int
    start: int  # 1-based alignment start
    cigar: tuple  # () when unknown
    negative: bool
    read_len: int  # number of read bases (0 when the mate's sequence is unknown)
    mapq: int
    unmapped: bool
    proper_pair: bool
    mate_tid: int
    mate_start: int
    mate_negative: bool
    mate_unmapped: bool
    mate_cigar: tuple | None  # None: no MC tag

    @property
    def end(self) -> int:
        return self.start + ref_length(self.cigar) - 1

    @property
    def unclipped_start(self) -> int:
        return self.start - start_clip(self.cigar)

    @property
    def unclipped_end(self) -> int:
        return self.end + end_clip(self.cigar)


def record_alignment(record: pysam.AlignedSegment, *, mate_unmapped: bool | None = None) -> Alignment:
    mc = parse_cigar(record.get_tag("MC")) if record.has_tag("MC") else None
    return Alignment(
        tid=record.reference_id,
        start=record.reference_start + 1,
        cigar=tuple(record.cigartuples or ()),
        negative=record.is_reverse,
        read_len=record.query_length or len(record.query_sequence or ""),
        mapq=record.mapping_quality,
        unmapped=record.is_unmapped,
        proper_pair=record.is_proper_pair,
        mate_tid=record.next_reference_id,
        mate_start=record.next_reference_start + 1,
        mate_negative=record.mate_is_reverse,
        mate_unmapped=record.mate_is_unmapped if mate_unmapped is None else mate_unmapped,
        mate_cigar=tuple(mc) if mc is not None else None,
    )


class PairConcordance:
    """GRIDSS ``PercentageReadPairConcordanceCalculator`` (insert size histogram) or SAM proper-pair flag fallback."""

    def __init__(self, metrics: LibraryMetrics, concordant_percent: float = CONCORDANT_PERCENT):
        self.use_flag = not metrics.insert_sizes
        if self.use_flag:
            self.min_fragment = max(1, metrics.min_proper_pair_fragment_length or metrics.max_read_length)
            self.max_fragment = metrics.max_proper_pair_fragment_length or metrics.max_read_length
        else:
            lo, hi = insert_size_bounds(metrics.insert_sizes, concordant_percent)
            self.min_fragment, self.max_fragment = max(1, lo), hi
        # SAMEvidenceSource.getMaxConcordantFragmentSize / getMinConcordantFragmentSize
        self.max_concordant_fragment_size = max(
            metrics.max_read_length, metrics.max_read_mapped_length, self.max_fragment
        )
        self.min_concordant_fragment_size = max(1, self.min_fragment)

    def is_concordant(self, a: Alignment) -> bool:
        if self.use_flag:
            return a.proper_pair
        if a.unmapped or a.mate_unmapped or a.tid != a.mate_tid or a.negative == a.mate_negative:
            return False
        return self.min_fragment <= estimate_fragment_size(a) <= self.max_fragment


def insert_size_bounds(hist: dict[int, int], concordant_percent: float) -> tuple[int, int]:
    """Apache ``inverseCumulativeProbability`` (smallest x with CDF(x) >= p) at both tails."""
    sizes = sorted(hist)
    total = float(sum(hist.values()))
    tail = (1.0 - concordant_percent) / 2

    def inverse(p: float) -> int:
        cum = 0.0
        for s in sizes:
            cum += hist[s] / total
            if cum >= p:
                return s
        return sizes[-1]

    return inverse(tail), inverse(1.0 - tail)


def estimate_fragment_size(a: Alignment) -> int:
    """SAMRecordUtil.estimateFragmentSize (uses the mate CIGAR when known)."""
    if a.unmapped or a.mate_unmapped or a.tid != a.mate_tid or a.negative == a.mate_negative:
        return 0
    mc = a.mate_cigar
    if a.negative:
        r2start = a.mate_start if mc is None else a.mate_start - start_clip(mc)
        return a.unclipped_end - r2start + 1
    if mc is None:
        hard = sum(length for op, length in a.cigar if op == HARD)
        r2end = a.mate_start + read_length(a.cigar) + hard - 1
    else:
        r2end = a.mate_start + ref_length(mc) - 1 + end_clip(mc)
    return r2end - a.unclipped_start + 1


def record_fragment_size(record: pysam.AlignedSegment) -> int:
    """``estimate_fragment_size(record_alignment(record))`` without building an ``Alignment`` (metrics hot path)."""
    flag = record.flag
    # unmapped / mate unmapped, other contig, same strand
    if flag & 0xC or record.reference_id != record.next_reference_id or bool(flag & 0x10) == bool(flag & 0x20):
        return 0
    cigar = record.cigartuples or ()
    try:
        mc = parse_cigar(record.get_tag("MC"))
    except KeyError:
        mc = None
    mate_start = record.next_reference_start + 1
    if flag & 0x10:
        r2start = mate_start if mc is None else mate_start - start_clip(mc)
        unclipped_end = record.reference_start + ref_length(cigar) + end_clip(cigar)
        return unclipped_end - r2start + 1
    if mc is None:
        hard = sum(length for op, length in cigar if op == HARD)
        r2end = mate_start + read_length(cigar) + hard - 1
    else:
        r2end = mate_start + ref_length(mc) - 1 + end_clip(mc)
    return r2end - (record.reference_start + 1 - start_clip(cigar)) + 1
