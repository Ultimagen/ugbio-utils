"""
Analyze reads at CNV breakpoints for duplication and deletion evidence, and annotate the CNV VCF.

Reads are taken from +-cushion around each breakpoint; each fragment votes at most once per kind of
evidence.

Split reads (CNV_*_READS, CNV_*_FRAC, *_READS_MEDIAN_INSERT_SIZE): a read and its supplementary
alignment in the same orientation, with the first part after the second on the reference (duplication)
or before it (deletion).

Discordant read pairs (CNV_*_PAIRS, CNV_*_PAIRS_FRAC, *_PAIRS_MEDIAN_SPAN): an everted (RF) pair
(duplication) whose mates start more than MIN_RF_GAP apart, or an FR pair (deletion) spanning at least
--min-pair-span, bracketing both breakpoints.
Unpaired reads never qualify, so single-end input gets 0.

Supporting reads go to the evidence BAM under read group DUP / DEL, and pair-only support under PAIR.
"""

import argparse
import os
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from statistics import median

import pysam
from ugbio_cnv.worker_pool import map_in_processes
from ugbio_core.dna_sequence_utils import CIGAR_OPS, get_reference_alignment_end, parse_cigar_string
from ugbio_core.logger import logger

# CIGAR operation constants
CIGAR_SOFT_CLIP = CIGAR_OPS["S"]

# Shortest span (template length) of a deletion (FR) pair
MIN_PAIR_SPAN = 800
# Everted (RF) pairs: the mates must start more than this apart (overlapping short fragments also read RF)
MIN_RF_GAP = 50
# Lowest mapping quality of an alignment whose pair may count as evidence (the mate's is not available)
MIN_PAIR_MAPPING_QUALITY = 20
# Evidence BAM read group for discordant pair mates
PAIR_READ_GROUP = "PAIR"


@dataclass
class BreakpointEvidence:
    """Evidence for CNV at an interval breakpoint."""

    chrom: str
    start: int
    end: int
    duplication_reads: int
    deletion_reads: int
    total_reads: int
    dup_insert_sizes: list[int] = field(default_factory=list)
    del_insert_sizes: list[int] = field(default_factory=list)
    supporting_reads: list[tuple[pysam.AlignedSegment, str]] = field(default_factory=list)
    supplementary_reads: dict[tuple[str, bool], list[pysam.AlignedSegment]] = field(default_factory=dict)
    # Discordant read pair evidence
    duplication_pairs: int = 0
    deletion_pairs: int = 0
    dup_pair_spans: list[int] = field(default_factory=list)
    del_pair_spans: list[int] = field(default_factory=list)

    @property
    def dup_median_insert_size(self) -> float | None:
        """Calculate median insert size for duplication-supporting reads."""
        if len(self.dup_insert_sizes) < 1:
            return None
        return median(self.dup_insert_sizes)

    @property
    def del_median_insert_size(self) -> float | None:
        """Calculate median insert size for deletion-supporting reads."""
        if len(self.del_insert_sizes) < 1:
            return None
        return median(self.del_insert_sizes)

    @property
    def dup_median_pair_span(self) -> float | None:
        """Median span of duplication-supporting read pairs."""
        return median(self.dup_pair_spans) if self.dup_pair_spans else None

    @property
    def del_median_pair_span(self) -> float | None:
        """Median span of deletion-supporting read pairs."""
        return median(self.del_pair_spans) if self.del_pair_spans else None


@dataclass
class _EvidenceVotes:
    """
    DUP/DEL votes cast by one fragment's alignments from one kind of evidence (split or pair).

    Attributes
    ----------
    labels : set[str]
        CNV types voted for ("DUP"/"DEL"); the fragment votes only if exactly one
    sizes : list[int]
        Event lengths measured by the voting alignments: breakpoint distance for split reads, span for pairs
    alignments : list[pysam.AlignedSegment]
        The voting alignments; pair alignments are written to the evidence BAM only if the fragment has no
        split vote
    """

    labels: set[str] = field(default_factory=set)
    sizes: list[int] = field(default_factory=list)
    alignments: list[pysam.AlignedSegment] = field(default_factory=list)

    def add(self, read: pysam.AlignedSegment, label: str, size: int | None) -> None:
        """Record one alignment's vote and, if positive, its event length."""
        self.labels.add(label)
        if size is not None and size > 0:
            self.sizes.append(size)
        self.alignments.append(read)


@dataclass
class _FragmentEvidence:
    """Accumulated DUP/DEL votes for a single sequencing fragment."""

    split: _EvidenceVotes = field(default_factory=_EvidenceVotes)
    pair: _EvidenceVotes = field(default_factory=_EvidenceVotes)


def create_bam_header(reads_header: pysam.AlignmentHeader) -> pysam.AlignmentHeader:
    """Copy of the input alignment header with the evidence BAM's read groups added.

    Split-read evidence is written under DUP / DEL, discordant-pair evidence under PAIR_READ_GROUP; every RG value
    used in the reads must be declared in the header.

    Parameters
    ----------
    reads_header : pysam.AlignmentHeader
        Input alignment header to copy and extend

    Returns
    -------
    pysam.AlignmentHeader
        Header with the DUP, DEL and PAIR_READ_GROUP read groups
    """
    header_dict = reads_header.to_dict()
    read_groups = header_dict.setdefault("RG", [])
    existing = {rg["ID"] for rg in read_groups}
    for rgid in ("DUP", "DEL", PAIR_READ_GROUP):
        if rgid not in existing:
            read_groups.append({"ID": rgid, "SM": "SAMPLE", "PL": "ULTIMA"})
    return pysam.AlignmentHeader.from_dict(header_dict)


def has_right_soft_clip(cigar_tuples: list[tuple[int, int]] | None) -> bool:
    """
    Check if read has soft clipping on the right side.

    Parameters
    ----------
    cigar_tuples : list of tuples
        CIGAR tuples from pysam (operation, length)

    Returns
    -------
    bool
        True if last operation is soft clip
    """
    if not cigar_tuples:
        return False
    return cigar_tuples[-1][0] == CIGAR_SOFT_CLIP


def has_left_soft_clip(cigar_tuples: list[tuple[int, int]] | None) -> bool:
    """
    Check if read has soft clipping on the left side.

    Parameters
    ----------
    cigar_tuples : list of tuples
        CIGAR tuples from pysam (operation, length)

    Returns
    -------
    bool
        True if first operation is soft clip
    """
    if not cigar_tuples:
        return False
    return cigar_tuples[0][0] == CIGAR_SOFT_CLIP


def get_supplementary_alignments(
    read: pysam.AlignedSegment,
) -> list[tuple[str, int, int, bool, bool, bool]]:
    """
    Get supplementary alignments for a read from the SA tag.

    Parameters
    ----------
        Open BAM/CRAM file
    read : pysam.AlignedSegment
        The read to analyze

    Returns
    -------
    list of tuples
        List of (chrom, pos, end, has_left_soft_clip, has_right_soft_clip, is_reverse) for supplementary alignments
    """
    if not read.has_tag("SA"):
        return []

    sa_tag = read.get_tag("SA")
    if not isinstance(sa_tag, str):
        return []

    supplementary_alns = []

    # SA tag format: (rname,pos,strand,CIGAR,mapQ,NM;)+
    for sa_entry in sa_tag.rstrip(";").split(";"):
        parts = sa_entry.split(",")

        chrom = parts[0]
        pos = int(parts[1]) - 1  # Convert to 0-based
        strand = parts[2]
        cigar_str = parts[3]

        is_reverse = strand == "-"

        # Parse CIGAR to get soft clip info
        cigar_tups = parse_cigar_string(cigar_str)
        left_soft_clip = has_left_soft_clip(cigar_tups)
        right_soft_clip = has_right_soft_clip(cigar_tups)
        end = get_reference_alignment_end(pos, cigar_str)
        supplementary_alns.append((chrom, pos, end, left_soft_clip, right_soft_clip, is_reverse))

    return supplementary_alns


def _prepare_read_for_cnv_check(
    read: pysam.AlignedSegment,
    interval_start: int,
    interval_end: int,
    cushion: int,
) -> tuple[str, int, int, bool, bool, bool] | None:
    """
    Prepare and validate read information for CNV consistency checking.

    Parameters
    ----------
    read : pysam.AlignedSegment
        The primary alignment of the read
    interval_start : int
        Start position of the interval (0-based)
    interval_end : int
        End position of the interval (0-based)
    cushion : int
        Number of bases to extend search around breakpoints

    Returns
    -------
    tuple or None
        (chrom, start, end, is_reverse, has_left_clip, has_right_clip) or None if read is not valid for checking
    """
    primary_chrom = read.reference_name
    primary_start = read.reference_start
    if read.reference_end is None:
        raise RuntimeError(f"Corrupt read {read.query_name} with no reference end found")
    primary_end = read.reference_end
    primary_is_reverse = read.is_reverse

    if primary_chrom is None or primary_start is None or read.cigartuples is None:
        raise RuntimeError(f"Corrupt read {read.query_name} with no CIGAR tuples found")

    # Determine if primary is first or second part based on soft clipping
    primary_has_left_clip = has_left_soft_clip(read.cigartuples)
    primary_has_right_clip = has_right_soft_clip(read.cigartuples)

    return (
        primary_chrom,
        primary_start,
        primary_end,
        primary_is_reverse,
        primary_has_left_clip,
        primary_has_right_clip,
    )


def check_read_cnv_consistency(
    read: pysam.AlignedSegment,
    interval_start: int,
    interval_end: int,
    cushion: int,
    supplementary_alns: list[tuple[str, int, int, bool, bool, bool]],
) -> tuple[bool, bool, int | None]:
    """
    Check if a split read is consistent with duplication or deletion at this interval.

    For duplications: the first part FOLLOWS the second part on reference (positions reversed).
    For deletions: the first part PRECEDES the second part on reference (positions in order).
    Both parts must be in the same direction (both forward or both reverse).

    First part = alignment with right soft clip (end of read sequence)
    Second part = alignment with left soft clip (start of read sequence)

    Parameters
    ----------
    read : pysam.AlignedSegment
        The primary alignment of the read
    interval_start : int
        Start position of the interval (0-based)
    interval_end : int
        End position of the interval (0-based)
    cushion : int
        Number of bases to extend search around breakpoints
    supplementary_alns : list of tuples
        List of (chrom, pos, has_left_soft_clip, has_right_soft_clip, is_reverse) for supplementary alignments

    Returns
    -------
    tuple[bool, bool, int | None]
        (is_duplication, is_deletion, insert_size)
    """
    if not supplementary_alns:
        return False, False, None
    # Prepare and validate read information
    prep_result = _prepare_read_for_cnv_check(read, interval_start, interval_end, cushion)
    if prep_result is None:
        return False, False, None

    (
        primary_chrom,
        primary_start,
        primary_end,
        primary_is_reverse,
        primary_has_left_clip,
        primary_has_right_clip,
    ) = prep_result
    regions = _calculate_breakpoint_regions(interval_start, interval_end, cushion)
    primary_near_start, primary_near_end = _in_breakpoint_windows(primary_start, regions)

    # Check supplementary alignments
    for supp_chrom, supp_start, supp_end, supp_left_clip, supp_right_clip, supp_is_reverse in supplementary_alns:
        # Must be on same chromosome and same strand
        supp_near_start, supp_near_end = _in_breakpoint_windows(supp_start, regions)
        if supp_chrom != primary_chrom or supp_is_reverse != primary_is_reverse:
            continue

        if not (supp_near_start or supp_near_end):
            continue

        # The two alignments should be on opposite breakpoints
        if (primary_near_start and not supp_near_end) or (primary_near_end and not supp_near_start):
            continue

        # Determine which is first part (right clip) and which is second part (left clip)
        dup_insert_size = _alignment_consistent_with_dup(
            primary_start,
            primary_end,
            supp_start,
            supp_end,
            primary_has_left_clip,
            primary_has_right_clip,
            supp_left_clip,
            supp_right_clip,
        )
        del_insert_size = _alignment_consistent_with_del(
            primary_start,
            primary_end,
            supp_start,
            supp_end,
            primary_has_left_clip,
            primary_has_right_clip,
            supp_left_clip,
            supp_right_clip,
        )
        if dup_insert_size is not None:
            return True, False, dup_insert_size
        if del_insert_size is not None:
            return False, True, del_insert_size
    return False, False, None


def _alignment_consistent_with_dup(
    primary_start,
    primary_end,
    supp_start,
    supp_end,
    primary_left_clip,
    primary_right_clip,
    supp_left_clip,
    supp_right_clip,
) -> int | None:
    """Check if alignment is consistent with duplication and return insert size if so."""
    # Case 1: Primary has right clip (first part), supplementary has left clip (second part)
    if primary_right_clip and supp_left_clip:
        insert_size = primary_end - supp_start
        if primary_start > supp_end:
            return insert_size

    # Case 2: Primary has left clip (second part), supplementary has right clip (first part)
    if primary_left_clip and supp_right_clip:
        insert_size = supp_end - primary_start
        if supp_start > primary_end:
            return insert_size  # Duplication: first part AFTER second part

    return None


def _alignment_consistent_with_del(
    primary_start,
    primary_end,
    supp_start,
    supp_end,
    primary_left_clip,
    primary_right_clip,
    supp_left_clip,
    supp_right_clip,
) -> int | None:
    """Check if alignment is consistent with deletion and return insert size if so."""
    # Case 1: Primary has right clip (first part), supplementary has left clip (second part)
    if primary_right_clip and supp_left_clip:
        insert_size = supp_start - primary_end
        if primary_end < supp_start:
            return insert_size

    # Case 2: Primary has left clip (second part), supplementary has right clip (first part)
    if primary_left_clip and supp_right_clip:
        insert_size = primary_start - supp_end
        if supp_start < primary_start:
            return insert_size  # Deletion: first part BEFORE second part

    return None


def junction_svtype(first: int, second: int) -> str | None:
    """
    The DEL / DUP rule for two pieces of one DNA fragment, ordered along the fragment.

    Used for split reads (breakpoint_refinement.split_read_junctions: where the first piece ends and the second
    starts) and for discordant pairs (pair_svtype: the forward and the reverse mate's starts). A second piece after the
    first on the reference is a deletion, before it a tandem duplication.

    Parameters
    ----------
    first : int
        Reference position of the first piece (0-based)
    second : int
        Reference position of the second piece (0-based)

    Returns
    -------
    str | None
        "DEL", "DUP", or None when the positions are equal
    """
    if second > first:
        return "DEL"
    if second < first:
        return "DUP"
    return None


def pair_svtype(
    *,
    is_reverse: bool,
    mate_is_reverse: bool,
    pos: int,
    mate_pos: int,
    tlen: int,
    min_del_span: int = MIN_PAIR_SPAN,
    min_dup_span: int = 0,
    min_dup_gap: int = 0,
) -> str | None:
    """
    The CNV type a discordant pair supports: the pair rule of the depth caller.

    The breakpoint evidence (check_pair_cnv_consistency) and the pair candidates (pair_candidates) both use it. Mates
    must be on opposite strands (same-strand pairs are inversion-like). The forward and the reverse mate are the first
    and the second piece of junction_svtype: forward mate leftmost (FR) is a deletion, kept when the span |TLEN| is
    >= min_del_span; reverse mate leftmost (RF, everted) is a tandem duplication, kept when the span is
    >= min_dup_span and the mates start more than min_dup_gap apart (overlapping short fragments also read RF, with
    the mates close together).

    Parameters
    ----------
    is_reverse, mate_is_reverse : bool
        Strands of the read and of its mate
    pos, mate_pos : int
        Starts of the read and of its mate (0-based)
    tlen : int
        Template length
    min_del_span : int, optional
        Shortest span of a deletion pair
    min_dup_span : int, optional
        Shortest span of a duplication pair
    min_dup_gap : int, optional
        Mate starts of a duplication pair must be more than this apart

    Returns
    -------
    str | None
        "DEL", "DUP" or None
    """
    if is_reverse == mate_is_reverse:
        return None
    # Along the fragment the forward mate comes first and the reverse mate second
    forward_pos, reverse_pos = (mate_pos, pos) if is_reverse else (pos, mate_pos)
    svtype = junction_svtype(forward_pos, reverse_pos)
    span = abs(tlen)
    if svtype == "DEL" and span >= min_del_span:
        return svtype
    if svtype == "DUP" and span >= min_dup_span and abs(mate_pos - pos) > min_dup_gap:
        return svtype
    return None


def _should_skip_read(read: pysam.AlignedSegment) -> bool:
    """
    Check if a read should be skipped during breakpoint analysis.

    Skips unmapped, secondary, supplementary, and duplicate reads.

    Parameters
    ----------
    read : pysam.AlignedSegment
        The read to check

    Returns
    -------
    bool
        True if read should be skipped
    """
    return read.is_unmapped or read.is_secondary or read.is_supplementary or read.is_duplicate


def _mate_aware_key(read: pysam.AlignedSegment) -> tuple[str, bool]:
    """
    Build a (query_name, is_read1) key identifying one mate of one fragment.

    Both mates share a query name, so is_read1 tells them apart. It is False for unpaired reads,
    making the key equivalent to the query name alone.
    """
    return (str(read.query_name), read.is_read1)


def _process_read_for_cnv_evidence(
    read: pysam.AlignedSegment,
    start: int,
    end: int,
    cushion: int,
) -> tuple[bool, bool, int | None]:
    """
    Process a single read to determine CNV evidence.

    Parameters
    ----------
    read : pysam.AlignedSegment
        The read to process
    start : int
        Interval start position (0-based)
    end : int
        Interval end position (0-based)
    cushion : int
        Number of bases to extend search around breakpoints

    Returns
    -------
    tuple[bool, bool, int | None]
        (is_duplication, is_deletion, insert_size)
    """
    supplementary_alns = get_supplementary_alignments(read)
    return check_read_cnv_consistency(read, start, end, cushion, supplementary_alns)


def _calculate_breakpoint_regions(
    start: int,
    end: int,
    cushion: int,
) -> tuple[int, int, int, int]:
    """
    Calculate the breakpoint search regions.

    Parameters
    ----------
    start : int
        Interval start position (0-based)
    end : int
        Interval end position (0-based)
    cushion : int
        Number of bases to extend search around breakpoints

    Returns
    -------
    tuple[int, int, int, int]
        (start_region_start, start_region_end, end_region_start, end_region_end)
    """
    start_region_start = max(0, start - cushion)
    start_region_end = start + cushion
    end_region_start = max(0, end - cushion)
    end_region_end = end + cushion
    return start_region_start, start_region_end, end_region_start, end_region_end


def _in_breakpoint_windows(pos: int, regions: tuple[int, int, int, int]) -> tuple[bool, bool]:
    """Return whether pos lies in the start window and in the end window (bounds inclusive)."""
    start_region_start, start_region_end, end_region_start, end_region_end = regions
    return start_region_start <= pos <= start_region_end, end_region_start <= pos <= end_region_end


def _pair_is_analyzable(read: pysam.AlignedSegment, min_pair_mapping_quality: int) -> bool:
    """Check whether a read's pair can be used as breakpoint evidence."""
    return (
        read.is_paired
        and not read.mate_is_unmapped
        and read.next_reference_id == read.reference_id
        and read.template_length != 0
        and read.reference_start != read.next_reference_start  # mates must be orderable to read orientation
        and read.mapping_quality >= min_pair_mapping_quality
    )


def _pair_brackets_breakpoints(read: pysam.AlignedSegment, regions: tuple[int, int, int, int]) -> bool:
    """
    Check that the pair starts in the start window and its implied right end lands in the end window.

    This confines the span to interval_length +/- 2*cushion, so the span floor only bites on short intervals.
    It constrains the rightmost mate's *end* (from TLEN), not its start.
    """
    left_start = min(read.reference_start, read.next_reference_start)
    right_end = left_start + abs(read.template_length)
    return _in_breakpoint_windows(left_start, regions)[0] and _in_breakpoint_windows(right_end, regions)[1]


def check_pair_cnv_consistency(
    read: pysam.AlignedSegment,
    interval_start: int,
    interval_end: int,
    cushion: int,
    min_pair_span: int,
    min_pair_mapping_quality: int = MIN_PAIR_MAPPING_QUALITY,
    min_rf_gap: int = MIN_RF_GAP,
) -> tuple[bool, bool, int | None]:
    """
    Check if a read's pair is discordant consistently with duplication or deletion.

    It must bracket both breakpoints and have mapping quality >= min_pair_mapping_quality. Deletions read FR and
    span >= min_pair_span; duplications read RF ("everted") with mate starts more than min_rf_gap apart, with no span
    floor. Returns (is_dup, is_del, span).
    """
    if not _pair_is_analyzable(read, min_pair_mapping_quality):
        return False, False, None

    # FR pairs need a span above the tail of ordinary pairs. Everted pairs are discordant by orientation, and one lies
    # inside the duplicated copy, so its span is at most the duplication length: a span floor would drop every pair
    # of a duplication shorter than the floor (as pair_candidates, which creates candidates from these pairs)
    svtype = pair_svtype(
        is_reverse=read.is_reverse,
        mate_is_reverse=read.mate_is_reverse,
        pos=read.reference_start,
        mate_pos=read.next_reference_start,
        tlen=read.template_length,
        min_del_span=min_pair_span,
        min_dup_gap=min_rf_gap,
    )
    regions = _calculate_breakpoint_regions(interval_start, interval_end, cushion)
    if svtype is None or not _pair_brackets_breakpoints(read, regions):
        return False, False, None
    # For deletions the span overstates the deleted length by about one insert size
    return svtype == "DUP", svtype == "DEL", abs(read.template_length)


def _annotate_vcf_record_with_evidence(
    record: pysam.VariantRecord,
    evidence: BreakpointEvidence,
) -> None:
    """
    Annotate a VCF record with CNV breakpoint evidence.

    Parameters
    ----------
    record : pysam.VariantRecord
        VCF record to annotate
    evidence : BreakpointEvidence
        Breakpoint evidence data to add to record
    """
    # Add new INFO fields directly to the record
    record.info["CNV_DUP_READS"] = evidence.duplication_reads
    record.info["CNV_DEL_READS"] = evidence.deletion_reads
    record.info["CNV_TOTAL_READS"] = evidence.total_reads

    if evidence.total_reads > 0:
        record.info["CNV_DUP_FRAC"] = evidence.duplication_reads / evidence.total_reads
        record.info["CNV_DEL_FRAC"] = evidence.deletion_reads / evidence.total_reads
    else:
        record.info["CNV_DUP_FRAC"] = 0.0
        record.info["CNV_DEL_FRAC"] = 0.0

    # Add insert size statistics (use 0.0 if None to ensure downstream processing)
    record.info["DUP_READS_MEDIAN_INSERT_SIZE"] = (
        evidence.dup_median_insert_size if evidence.dup_median_insert_size is not None else 0.0
    )
    record.info["DEL_READS_MEDIAN_INSERT_SIZE"] = (
        evidence.del_median_insert_size if evidence.del_median_insert_size is not None else 0.0
    )

    record.info["CNV_DUP_PAIRS"] = evidence.duplication_pairs
    record.info["CNV_DEL_PAIRS"] = evidence.deletion_pairs
    total = evidence.total_reads
    record.info["CNV_DUP_PAIRS_FRAC"] = evidence.duplication_pairs / total if total > 0 else 0.0
    record.info["CNV_DEL_PAIRS_FRAC"] = evidence.deletion_pairs / total if total > 0 else 0.0
    dup_span, del_span = evidence.dup_median_pair_span, evidence.del_median_pair_span
    record.info["DUP_PAIRS_MEDIAN_SPAN"] = dup_span if dup_span is not None else 0.0
    record.info["DEL_PAIRS_MEDIAN_SPAN"] = del_span if del_span is not None else 0.0


def _add_pair_info_fields(hdr: pysam.VariantHeader) -> None:
    """Add the discordant read pair INFO fields to a VCF header."""
    hdr.info.add("CNV_DUP_PAIRS", "1", "Integer", "Number of discordant read pairs supporting duplication")
    hdr.info.add("CNV_DEL_PAIRS", "1", "Integer", "Number of discordant read pairs supporting deletion")
    hdr.info.add("CNV_DUP_PAIRS_FRAC", "1", "Float", "Fraction of fragments with read pairs supporting duplication")
    hdr.info.add("CNV_DEL_PAIRS_FRAC", "1", "Float", "Fraction of fragments with read pairs supporting deletion")
    hdr.info.add("DUP_PAIRS_MEDIAN_SPAN", "1", "Float", "Median span of duplication-supporting read pairs")
    hdr.info.add("DEL_PAIRS_MEDIAN_SPAN", "1", "Float", "Median span of deletion-supporting read pairs")


def _get_fragment_votes(
    read: pysam.AlignedSegment,
    interval: tuple[int, int, int],
    min_pair_span: int,
    min_pair_mapping_quality: int,
) -> list[tuple[bool, str, int | None]]:
    """
    Classify one alignment's split-read and discordant-pair evidence, each on its own.

    Returns
    -------
    list[tuple[bool, str, int | None]]
        (from_split, "DUP"/"DEL", event length) for each kind of evidence the alignment votes with
    """
    start, end, cushion = interval
    votes = []
    for from_split, (is_dup, is_del, size) in (
        (True, _process_read_for_cnv_evidence(read, start, end, cushion)),
        (False, check_pair_cnv_consistency(read, start, end, cushion, min_pair_span, min_pair_mapping_quality)),
    ):
        if is_dup or is_del:
            votes.append((from_split, "DUP" if is_dup else "DEL", size))
    return votes


def _may_be_fetched_twice(
    read: pysam.AlignedSegment,
    regions: tuple[int, int, int, int],
    *,
    from_start_region: bool,
) -> bool:
    """Check whether an alignment overlaps both breakpoint regions, so both fetches can return it."""
    _, start_region_end, end_region_start, _ = regions
    if from_start_region:
        return read.reference_end is None or read.reference_end > end_region_start
    return read.reference_start < start_region_end


def _summarize_fragments(
    fragments: dict[str, _FragmentEvidence | None],
    interval: tuple[str, int, int],
) -> BreakpointEvidence:
    """
    Reduce per-fragment votes (keyed on query_name) to interval-level evidence counts.

    Split and pair votes are counted separately: a fragment casts at most one DUP/DEL vote of each kind,
    none if its votes of that kind disagree. Every fragment, including a None (non-voting) one, counts
    toward the total. Supporting reads are the split votes' alignments, or the pair votes' alignments for
    a fragment with no split vote.
    """
    chrom, start, end = interval
    counts = {kind: {"DUP": 0, "DEL": 0} for kind in ("split", "pair")}
    sizes: dict[str, dict[str, list[int]]] = {kind: {"DUP": [], "DEL": []} for kind in ("split", "pair")}
    supporting_reads: list[tuple[pysam.AlignedSegment, str]] = []

    for fragment in fragments.values():
        if fragment is None:
            continue
        for kind, votes in (("split", fragment.split), ("pair", fragment.pair)):
            if len(votes.labels) != 1:
                continue
            (label,) = votes.labels
            counts[kind][label] += 1
            if votes.sizes:
                # One observation per fragment, so a multi-vote fragment cannot outweigh a single-vote one
                sizes[kind][label].append(round(median(votes.sizes)))

        if fragment.split.labels:
            if len(fragment.split.labels) == 1:
                (label,) = fragment.split.labels
                supporting_reads.extend((read, label) for read in fragment.split.alignments)
        elif len(fragment.pair.labels) == 1:
            supporting_reads.extend((read, PAIR_READ_GROUP) for read in fragment.pair.alignments)

    return BreakpointEvidence(
        chrom=chrom,
        start=start,
        end=end,
        duplication_reads=counts["split"]["DUP"],
        deletion_reads=counts["split"]["DEL"],
        total_reads=len(fragments),
        dup_insert_sizes=sizes["split"]["DUP"],
        del_insert_sizes=sizes["split"]["DEL"],
        supporting_reads=supporting_reads,
        duplication_pairs=counts["pair"]["DUP"],
        deletion_pairs=counts["pair"]["DEL"],
        dup_pair_spans=sizes["pair"]["DUP"],
        del_pair_spans=sizes["pair"]["DEL"],
    )


def _primary_may_overlap_windows(
    supplementary: pysam.AlignedSegment, chrom: str, windows: list[tuple[int, int]]
) -> bool:
    """
    Whether the primary alignment of a supplementary alignment may overlap one of the breakpoint windows.

    Only primary alignments in the windows are counted as evidence. If the primary alignment is elsewhere, the
    supplementary alignment can never support the call, so it does not have to be kept in memory. This matters in
    centromeric pileups, where almost half of the reads can be supplementary alignments, most of them with the primary
    alignment elsewhere.

    The SA tag lists the other alignments of the read and does not say which one is the primary, so it is enough that
    any of them overlaps a window. Without an SA tag the primary alignment is unknown, and the answer is True.
    """
    if not supplementary.has_tag("SA"):
        return True
    for alignment in str(supplementary.get_tag("SA")).rstrip(";").split(";"):
        alignment_chrom, pos, _, cigar, _ = alignment.split(",", 4)
        if alignment_chrom != chrom:
            continue
        start = int(pos) - 1
        end = get_reference_alignment_end(start, cigar)
        if any(start < window_end and end > window_start for window_start, window_end in windows):
            return True
    return False


def _fetch_breakpoint_windows(
    alignment_file: pysam.AlignmentFile,
    chrom: str,
    regions: tuple[int, int, int, int],
    supplementary: list[pysam.AlignedSegment],
) -> Iterator[tuple[bool, pysam.AlignedSegment]]:
    """
    (from_start_region, alignment) of each primary alignment in the start, then in the end breakpoint window.

    The supplementary alignments whose primary alignment may overlap the windows are appended to `supplementary`; the
    other alignments that _should_skip_read are dropped.
    The alignments are streamed, not listed: a window in a centromeric pileup holds hundreds of thousands of reads.
    Each window is read to the end before the next is fetched, so both come from the one open handle:
    fetch(multiple_iterators=True) would reopen the file (and reload a CRAM's index) for every window.
    """
    start_region_start, start_region_end, end_region_start, end_region_end = regions
    windows = [(start_region_start, start_region_end), (end_region_start, end_region_end)]
    for from_start_region, (window_start, window_end) in zip((True, False), windows, strict=True):
        for read in alignment_file.fetch(chrom, window_start, window_end):
            if read.is_supplementary and _primary_may_overlap_windows(read, chrom, windows):
                supplementary.append(read)
            if not _should_skip_read(read):
                yield from_start_region, read


def _supplementary_alignments_of_supporting_reads(
    window_supplementary: list[pysam.AlignedSegment],
    supporting_reads: list[tuple[pysam.AlignedSegment, str]],
) -> dict[tuple[str, bool], list[pysam.AlignedSegment]]:
    """
    The supplementary alignments, in the breakpoint windows, of the reads supporting CNV evidence.

    Only 10-100 reads typically support a call, out of thousands in its windows. A supplementary alignment in both
    windows is listed twice, once per window.

    Parameters
    ----------
    window_supplementary : list[pysam.AlignedSegment]
        The supplementary alignments kept from the start window, then from the end window
    supporting_reads : list[tuple[pysam.AlignedSegment, str]]
        (read, read group) of the supporting reads

    Returns
    -------
    dict[tuple[str, bool], list[pysam.AlignedSegment]]
        (query_name, is_read1) -> supplementary alignments
    """
    # The key carries the mate so that a paired-end fragment's two mates do not share a bucket
    supporting_keys = {_mate_aware_key(read) for read, _ in supporting_reads}
    supplementary_reads: dict[tuple[str, bool], list[pysam.AlignedSegment]] = {}
    if not supporting_keys:
        return supplementary_reads
    for read in window_supplementary:
        key = _mate_aware_key(read)
        if key in supporting_keys:
            supplementary_reads.setdefault(key, []).append(read)
    return supplementary_reads


def _collect_fragments_from_region(
    alignment_file: pysam.AlignmentFile,
    chrom: str,
    start: int,
    end: int,
    cushion: int,
    regions: tuple[int, int, int, int],
    min_pair_span: int,
    min_pair_mapping_quality: int,
) -> BreakpointEvidence:
    """
    Collect fragment-level CNV evidence from the two breakpoint regions given by `regions`.

    Both mates are evaluated (deduplication is per alignment);
    _summarize_fragments then reduces the votes to one per fragment.
    """
    # Non-voting fragments are stored as None, to bound memory on pileups
    fragments: dict[str, _FragmentEvidence | None] = {}
    processed_alignments: set[tuple[str, int]] = set()
    window_supplementary: list[pysam.AlignedSegment] = []

    try:
        for from_start_region, read in _fetch_breakpoint_windows(alignment_file, chrom, regions, window_supplementary):
            # Deduplicate per alignment, not per fragment: the breakpoint windows overlap
            # for intervals shorter than 2*cushion, so the same alignment can be fetched
            # twice, but the two mates of a fragment must both be evaluated.
            if _may_be_fetched_twice(read, regions, from_start_region=from_start_region):
                alignment_key = (str(read.query_name), read.flag)
                if alignment_key in processed_alignments:
                    continue
                if from_start_region:
                    processed_alignments.add(alignment_key)

            fragment_key = str(read.query_name)
            votes = _get_fragment_votes(read, (start, end, cushion), min_pair_span, min_pair_mapping_quality)
            if not votes:
                fragments.setdefault(fragment_key, None)
                continue

            fragment = fragments.get(fragment_key)
            if fragment is None:
                fragment = fragments[fragment_key] = _FragmentEvidence()
            for from_split, label, size in votes:
                (fragment.split if from_split else fragment.pair).add(read, label, size)

    except Exception as e:
        logger.warning(f"Error fetching reads for {chrom}:{start}-{end}: {e}")

    evidence = _summarize_fragments(fragments, (chrom, start, end))
    # The supplementary alignments of the supporting reads, from the same windows (for the evidence BAM)
    evidence.supplementary_reads = _supplementary_alignments_of_supporting_reads(
        window_supplementary, evidence.supporting_reads
    )
    return evidence


def analyze_interval_breakpoints(
    alignment_file: pysam.AlignmentFile,
    chrom: str,
    start: int,
    end: int,
    cushion: int,
    min_pair_span: int = MIN_PAIR_SPAN,
    min_pair_mapping_quality: int = MIN_PAIR_MAPPING_QUALITY,
) -> BreakpointEvidence:
    """
    Analyze reads at interval breakpoints for CNV evidence: split reads and discordant read pairs.

    Parameters
    ----------
    alignment_file : pysam.AlignmentFile
        Open BAM/CRAM file
    chrom : str
        Chromosome name
    start : int
        Interval start position (0-based)
    end : int
        Interval end position (0-based)
    cushion : int
        Number of bases to extend search around breakpoints
    min_pair_span : int, optional
        Shortest span of an FR (deletion) read pair that counts as evidence; everted (duplication) pairs have no
        span floor (default: MIN_PAIR_SPAN)
    min_pair_mapping_quality : int, optional
        Lowest mapping quality of an alignment whose pair counts as evidence (default: MIN_PAIR_MAPPING_QUALITY)

    Returns
    -------
    BreakpointEvidence
        Counts of reads supporting duplication and deletion
    """
    # Per-fragment evidence and the supporting reads' supplementary alignments, from one read of each window
    regions = _calculate_breakpoint_regions(start, end, cushion)
    return _collect_fragments_from_region(
        alignment_file, chrom, start, end, cushion, regions, min_pair_span, min_pair_mapping_quality
    )


def _write_supporting_reads_to_bam(
    bam_out: pysam.AlignmentFile,
    evidence: BreakpointEvidence,
) -> None:
    """
    Write supporting reads and their supplementary alignments to output BAM.

    Parameters
    ----------
    bam_out : pysam.AlignmentFile
        Output BAM file
    evidence : BreakpointEvidence
        Evidence containing supporting reads and supplementary alignments
    """
    for read, read_group in evidence.supporting_reads:
        # Set read group tag on the primary read
        read.set_tag("RG", read_group, value_type="Z")
        bam_out.write(read)

        # Write corresponding supplementary alignments with same read group
        for supp_read in evidence.supplementary_reads.get(_mate_aware_key(read), []):
            supp_read.set_tag("RG", read_group, value_type="Z")
            bam_out.write(supp_read)


def _process_variants(
    vcf_in: pysam.VariantFile,
    vcf_out: pysam.VariantFile,
    alignment_file: pysam.AlignmentFile,
    cushion: int,
    bam_out: pysam.AlignmentFile | None,
    min_pair_span: int = MIN_PAIR_SPAN,
    min_pair_mapping_quality: int = MIN_PAIR_MAPPING_QUALITY,
) -> int:
    """
    Process all variants in input VCF and write annotated results.

    Parameters
    ----------
    vcf_in : pysam.VariantFile
        Input VCF file
    vcf_out : pysam.VariantFile
        Output VCF file
    alignment_file : pysam.AlignmentFile
        Alignment file for reading reads
    cushion : int
        Number of bases to extend search around breakpoints
    bam_out : pysam.AlignmentFile | None
        Optional output BAM file for supporting reads
    min_pair_span : int, optional
        Shortest span of an FR (deletion) read pair that counts as evidence; everted (duplication) pairs have no
        span floor (default: MIN_PAIR_SPAN)
    min_pair_mapping_quality : int, optional
        Lowest mapping quality of an alignment whose pair counts as evidence (default: MIN_PAIR_MAPPING_QUALITY)

    Returns
    -------
    int
        Number of variants processed
    """
    variant_count = 0
    for record in vcf_in:
        variant_count += 1
        if variant_count % 100 == 0:
            logger.info(f"Processing variant {variant_count}: {record.chrom}:{record.start}-{record.stop}")

        # Analyze breakpoints for this variant
        evidence = analyze_interval_breakpoints(
            alignment_file, record.chrom, record.start, record.stop, cushion, min_pair_span, min_pair_mapping_quality
        )

        # Annotate VCF record with evidence
        _annotate_vcf_record_with_evidence(record, evidence)

        # Write annotated record
        vcf_out.write(record)

        # Write supporting reads to BAM if requested
        if bam_out:
            _write_supporting_reads_to_bam(bam_out, evidence)

    return variant_count


def analyze_cnv_breakpoints(
    bam_file: str,
    vcf_file: str,
    reference_fasta: str,
    cushion: int = 100,
    output_file: str | None = None,
    output_bam: str | None = None,
    *,
    min_pair_span: int = MIN_PAIR_SPAN,
    min_pair_mapping_quality: int = MIN_PAIR_MAPPING_QUALITY,
    threads: int = 1,
) -> None:
    """
    Analyze all CNV intervals in a VCF file for breakpoint evidence.

    With threads > 1 the records are processed in parallel, in chunks of consecutive records of one contig (about four
    chunks per process, the same per-interval analysis); the output VCF keeps the input record order.

    Parameters
    ----------
    bam_file : str
        Path to BAM or CRAM file
    vcf_file : str
        Path to VCF file with CNV variants
    cushion : int, optional
        Number of bases to extend search around breakpoints (default: 100)
    output_file : str, optional
        Path to output VCF file (default: None, writes to stdout)
    reference_fasta : str
        Path to reference FASTA file (required for CRAM files)
    output_bam : str, optional
        Path to output BAM file with reads supporting CNV calls: split reads under read group DUP/DEL
        and discordant pair mates under PAIR (default: None, no BAM output)
    min_pair_span : int, optional
        Shortest span of an FR (deletion) read pair that counts as evidence; everted (duplication) pairs have no
        span floor (default: MIN_PAIR_SPAN)
    min_pair_mapping_quality : int, optional
        Lowest mapping quality of an alignment whose pair counts as evidence (default: MIN_PAIR_MAPPING_QUALITY)
    threads : int, optional
        Processes analyzing the records in parallel (default: 1)
    """
    if threads > 1:
        _analyze_cnv_breakpoints_in_chunks(
            bam_file,
            vcf_file,
            reference_fasta,
            cushion,
            output_file,
            output_bam,
            min_pair_span=min_pair_span,
            min_pair_mapping_quality=min_pair_mapping_quality,
            threads=threads,
        )
        return
    logger.info(f"Discordant pairs: minimum span {min_pair_span}, minimum mapping quality {min_pair_mapping_quality}")
    alignment_file = pysam.AlignmentFile(bam_file, "r", reference_filename=reference_fasta)

    # Open input VCF and add new INFO fields to header
    with pysam.VariantFile(vcf_file) as vcf_in:
        hdr = vcf_in.header
        hdr.info.add("CNV_DUP_READS", "1", "Integer", "Number of reads supporting duplication at breakpoints")
        hdr.info.add("CNV_DEL_READS", "1", "Integer", "Number of reads supporting deletion at breakpoints")
        hdr.info.add("CNV_TOTAL_READS", "1", "Integer", "Total reads analyzed at breakpoints")
        hdr.info.add("CNV_DUP_FRAC", "1", "Float", "Fraction of reads supporting duplication")
        hdr.info.add("CNV_DEL_FRAC", "1", "Float", "Fraction of reads supporting deletion")
        hdr.info.add("DUP_READS_MEDIAN_INSERT_SIZE", "1", "Float", "Median insert size of duplication-supporting reads")
        hdr.info.add("DEL_READS_MEDIAN_INSERT_SIZE", "1", "Float", "Median insert size of deletion-supporting reads")
        _add_pair_info_fields(hdr)

        # Open output VCF with modified header
        if output_file:
            vcf_out = pysam.VariantFile(output_file, "w", header=hdr)
        else:
            vcf_out = pysam.VariantFile("-", "w", header=hdr)

        # Open output BAM if requested
        bam_out = None
        if output_bam:
            bam_header = create_bam_header(alignment_file.header)
            bam_out = pysam.AlignmentFile(output_bam, "wb", header=bam_header)

        # Process all variants
        variant_count = _process_variants(
            vcf_in, vcf_out, alignment_file, cushion, bam_out, min_pair_span, min_pair_mapping_quality
        )

        vcf_out.close()
        if bam_out:
            bam_out.close()

    # Close alignment file
    alignment_file.close()

    logger.info(f"Processed {variant_count} variants")
    if output_file:
        logger.info(f"Annotated VCF written to {output_file}")
    if output_bam:
        logger.info(f"Supporting reads BAM written to {output_bam}")


def _analyze_chunk(args: tuple) -> int:
    """Pool worker: analyze_cnv_breakpoints on one chunk of records; returns the number of records."""
    bam_file, vcf_file, reference_fasta, cushion, output_file, output_bam, min_pair_span, min_pair_mapping_quality = (
        args
    )
    analyze_cnv_breakpoints(
        bam_file,
        vcf_file,
        reference_fasta,
        cushion,
        output_file,
        output_bam,
        min_pair_span=min_pair_span,
        min_pair_mapping_quality=min_pair_mapping_quality,
    )
    with pysam.VariantFile(output_file) as v:
        return sum(1 for _ in v)


def _split_vcf_into_chunks(vcf_file: str, tmp: str, n_chunks: int) -> tuple[list[str], list[str]]:
    """
    Write the records to <tmp>/<k>.in.vcf in chunks of consecutive records of one contig (about n_chunks in total).

    Returns the chunk of each input record, in input order, and the chunk prefixes (no records: two empty lists).
    """
    with pysam.VariantFile(vcf_file) as vcf_in:
        header = vcf_in.header
        records = list(vcf_in)
    if not records:
        return [], []
    size = max(1, -(-len(records) // n_chunks))  # records per chunk
    record_chunks: list[str] = []
    prefixes: list[str] = []
    writer, current, n_in_chunk = None, None, 0
    for record in records:
        if record.chrom != current or n_in_chunk == size:
            if writer:
                writer.close()
            prefixes.append(os.path.join(tmp, str(len(prefixes))))
            writer = pysam.VariantFile(f"{prefixes[-1]}.in.vcf", "w", header=header)
            current, n_in_chunk = record.chrom, 0
        writer.write(record)
        record_chunks.append(prefixes[-1])
        n_in_chunk += 1
    writer.close()
    return record_chunks, prefixes


def _merge_chunk_outputs(prefixes: list[str], output_file: str | None, output_bam: str | None) -> None:
    """Merge the per-chunk outputs: VCF records in the input order, BAM reads chunk after chunk."""
    with pysam.VariantFile(f"{prefixes[0]}.out.vcf") as first:
        header = first.header
    with pysam.VariantFile(output_file or "-", "w", header=header) as vcf_out:
        for prefix in prefixes:  # chunks hold consecutive input records, in input order
            with pysam.VariantFile(f"{prefix}.out.vcf") as part:
                for record in part:
                    vcf_out.write(record)
    if output_bam:
        with pysam.AlignmentFile(f"{prefixes[0]}.bam") as first:
            header = first.header
        with pysam.AlignmentFile(output_bam, "wb", header=header) as bam_out:
            for prefix in prefixes:
                with pysam.AlignmentFile(f"{prefix}.bam") as bam_in:
                    for read in bam_in:
                        bam_out.write(read)


def _analyze_cnv_breakpoints_in_chunks(
    bam_file: str,
    vcf_file: str,
    reference_fasta: str,
    cushion: int,
    output_file: str | None,
    output_bam: str | None,
    *,
    min_pair_span: int,
    min_pair_mapping_quality: int,
    threads: int,
) -> None:
    """Analyze chunks of the input VCF in parallel and merge the outputs (see analyze_cnv_breakpoints)."""
    out_dir = os.path.dirname(os.path.abspath(output_file)) if output_file else None
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        record_chunks, prefixes = _split_vcf_into_chunks(vcf_file, tmp, n_chunks=4 * threads)
        if not prefixes:  # no records: the serial path writes the header (and an empty BAM)
            analyze_cnv_breakpoints(
                bam_file,
                vcf_file,
                reference_fasta,
                cushion,
                output_file,
                output_bam,
                min_pair_span=min_pair_span,
                min_pair_mapping_quality=min_pair_mapping_quality,
            )
            return
        jobs = [
            (
                bam_file,
                f"{p}.in.vcf",
                reference_fasta,
                cushion,
                f"{p}.out.vcf",
                f"{p}.bam" if output_bam else None,
                min_pair_span,
                min_pair_mapping_quality,
            )
            for p in prefixes
        ]
        map_in_processes(_analyze_chunk, jobs, threads)
        _merge_chunk_outputs(prefixes, output_file, output_bam)
    logger.info(f"Processed {len(record_chunks)} variants in {len(prefixes)} chunks with {threads} processes")


def get_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    """Create or populate argument parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser, optional
        Existing parser to add arguments to. If None, creates a new parser.
        This allows reusing the argument definitions in subparser contexts.

    Returns
    -------
    argparse.ArgumentParser
        Parser with all arguments added.
    """
    if parser is None:
        parser = argparse.ArgumentParser(
            description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
    parser.add_argument(
        "--bam-file",
        required=True,
        help="Path to BAM or CRAM file",
    )
    parser.add_argument(
        "--vcf-file",
        required=True,
        help="Path to VCF file with CNV variants to analyze",
    )
    parser.add_argument(
        "--cushion",
        type=int,
        default=100,
        help="Number of bases to extend search around breakpoints (default: 100)",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Path to output VCF file (default: stdout)",
    )
    parser.add_argument(
        "--reference-fasta",
        required=True,
        help="Path to reference FASTA file",
    )
    parser.add_argument(
        "--output-bam",
        default=None,
        help="Path to output BAM file with reads supporting CNV calls: split reads under read group DUP/DEL "
        "and discordant pair mates under read group PAIR (default: None, no BAM output)",
    )

    parser.add_argument(
        "--min-pair-span",
        type=int,
        default=MIN_PAIR_SPAN,
        help="Minimum span (template length), in bases, of an FR read pair for it to count as deletion evidence; "
        f"everted (duplication) pairs have no span floor (default: {MIN_PAIR_SPAN})",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Processes analyzing the records in parallel (default: 1)",
    )
    parser.add_argument(
        "--min-pair-mapping-quality",
        type=int,
        default=MIN_PAIR_MAPPING_QUALITY,
        help="Minimum mapping quality for a read pair to contribute discordant pair evidence "
        f"(default: {MIN_PAIR_MAPPING_QUALITY})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Main entry point."""
    parser = get_parser()
    args = parser.parse_args(argv)

    try:
        analyze_cnv_breakpoints(
            bam_file=args.bam_file,
            vcf_file=args.vcf_file,
            reference_fasta=args.reference_fasta,
            cushion=args.cushion,
            output_file=args.output_file,
            output_bam=args.output_bam,
            min_pair_span=args.min_pair_span,
            min_pair_mapping_quality=args.min_pair_mapping_quality,
            threads=args.threads,
        )
        return 0
    except Exception as e:
        logger.error(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
