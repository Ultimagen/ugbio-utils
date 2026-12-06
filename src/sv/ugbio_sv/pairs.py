"""Read pair geometry: concordance, discordant pair (DP) and unmapped mate (UM) breakend locations.

Mirrors GRIDSS ``NonReferenceReadPair`` / ``ReadPairConcordanceCalculator`` / ``SAMRecordUtil`` (FR libraries).
The mate of a record is only known through the record's mate fields (and the optional ``MC``/``MQ`` tags), so
the mate is modelled as an :class:`Alignment` built from those fields. When ``MC`` is absent the mate has an empty
CIGAR (alignment end = start - 1), exactly as htsjdk models a record with CIGAR ``*``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pysam
from ugbio_sv.geometry import (
    BWD,
    FWD,
    HARD,
    Breakend,
    Breakpoint,
    end_clip,
    end_soft_clip,
    parse_cigar,
    read_length,
    ref_length,
    start_clip,
    start_soft_clip,
)

if TYPE_CHECKING:
    from ugbio_sv.metrics import LibraryMetrics

UNKNOWN_MAPQ = 255
NO_SEPARATION = 1 << 31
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


def mate_pair(local: Alignment, record: pysam.AlignedSegment) -> tuple[Alignment, Alignment]:
    """(local, remote) after GRIDSS ``NonReferenceReadPair.create(source, record)`` / ``SamPairUtil.setMateInfo``."""
    remote_cigar = local.mate_cigar if local.mate_cigar is not None else ()
    remote = Alignment(
        tid=local.mate_tid,
        start=local.mate_start,
        cigar=remote_cigar,
        negative=local.mate_negative,
        read_len=len(record.get_tag("R2")) if record.has_tag("R2") else 0,
        mapq=record.get_tag("MQ") if record.has_tag("MQ") else UNKNOWN_MAPQ,
        unmapped=local.mate_unmapped,
        proper_pair=local.proper_pair,
        mate_tid=local.tid,
        mate_start=local.start,
        mate_negative=local.negative,
        mate_unmapped=False,
        mate_cigar=local.cigar,
    )
    if remote.unmapped:
        remote.negative = False
        remote.tid, remote.start = local.tid, local.start
        local = Alignment(
            **{
                **_as_dict(local),
                "mate_start": local.start,
                "mate_negative": False,
                "mate_unmapped": True,
                "mate_cigar": None,
            }
        )
    else:
        local = Alignment(**{**_as_dict(local), "mate_cigar": remote_cigar})
    return local, remote


def _as_dict(a: Alignment) -> dict:
    return {k: getattr(a, k) for k in Alignment.__slots__}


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

    def is_concordant_pair(self, a: Alignment, b: Alignment) -> bool:
        if self.use_flag:
            return a.proper_pair
        if a.unmapped or b.unmapped or a.tid != b.tid or a.negative == b.negative:
            return False
        return self.min_fragment <= fragment_size(a, b) <= self.max_fragment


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


def fragment_size(a: Alignment, b: Alignment) -> int:
    """SAMRecordUtil.calculateFragmentSize."""
    if a.unmapped or b.unmapped or a.tid != b.tid or a.negative == b.negative:
        return 0
    if a.negative:
        return a.unclipped_end - b.unclipped_start + 1
    return b.unclipped_end - a.unclipped_start + 1


def estimated_reads_overlap(a: Alignment, min_expected_anchor_bases: int) -> bool:
    if a.unmapped or a.mate_unmapped or a.tid != a.mate_tid or a.negative == a.mate_negative:
        return False
    if a.negative:
        if a.mate_start > a.start:
            return False
        offset = min(min_expected_anchor_bases, a.read_len) - 1
        return a.start <= a.mate_start + offset <= a.end
    return a.start <= a.mate_start <= a.end


def is_dovetailing(a: Alignment, b: Alignment, margin: int) -> bool:
    if a.unmapped or b.unmapped or a.tid != b.tid:
        return False
    if abs(a.start - b.start) > margin or a.negative == b.negative:
        return False
    end1, end2 = a.end, b.end
    if abs(end1 - end2) > margin:
        return False
    if not (a.start <= end2 and b.start <= end1):
        return False
    unexpected = end_soft_clip(a.cigar) if a.negative else start_soft_clip(a.cigar)
    unexpected += end_soft_clip(b.cigar) if b.negative else start_soft_clip(b.cigar)
    return unexpected <= margin


def pair_separation(a: Alignment, b: Alignment | None) -> int:
    if b is None or a.unmapped or b.unmapped or a.tid != b.tid or a.negative == b.negative:
        return NO_SEPARATION
    if (a.negative and a.start >= b.start) or (not a.negative and a.start <= b.start):
        return max(a.start, b.start) - min(a.end, b.end) - 1
    return NO_SEPARATION


def are_same_read(a: Alignment, b: Alignment) -> bool:
    return (
        not a.unmapped
        and not b.unmapped
        and a.tid == b.tid
        and (a.unclipped_start == b.unclipped_start or a.unclipped_end == b.unclipped_end)
        and a.negative == b.negative
    )


def local_breakend(a: Alignment, b: Alignment | None, max_fragment: int, contig_length: int) -> Breakend | None:
    """NonReferenceReadPair.calculateLocalBreakendSummary."""
    if a.negative:
        direction, closest, step = BWD, a.start, -1
        extended = a.start - a.unclipped_start
    else:
        direction, closest, step = FWD, a.end, 1
        extended = a.unclipped_end - a.end
    reduced = 1
    if b is not None and not b.unmapped:
        reduced = b.read_len
        reduced -= (b.start - b.unclipped_start) if b.negative else (b.unclipped_end - b.end)
    width = max_fragment - a.read_len + extended - reduced
    width = min(width, pair_separation(a, b))
    if width < 0:
        return None
    start, end = min(closest, closest + width * step), max(closest, closest + width * step)
    nominal = (start + end) // 2
    if start < 1 or end > contig_length:
        start, end = min(max(start, 1), contig_length), min(max(end, 1), contig_length)
        nominal = min(max(nominal, start), end)
    return Breakend(a.tid, direction, nominal, start, end)


def pair_location(local: Alignment, remote: Alignment | None, max_fragment: int, lengths: list[int]):
    bs_local = local_breakend(local, remote, max_fragment, lengths[local.tid])
    if remote is None or remote.unmapped:
        return bs_local
    bs_remote = local_breakend(remote, local, max_fragment, lengths[remote.tid])
    if bs_local is None or bs_remote is None:
        return None
    return Breakpoint(bs_local, bs_remote)
