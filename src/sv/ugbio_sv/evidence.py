"""Structural variant evidence extracted from reads and assembly contigs.

Each read alignment can provide:

* split read (SR) evidence: a breakpoint per adjacent chimeric (SA tag) alignment,
* soft clip (SC) evidence: a breakend at a clipped alignment end without a split alignment in that direction,
* indel (IC) evidence: two breakpoint evidences (one per side) for each indel of at least ``min_indel_size`` bases,
* (paired-end only) discordant pair (DP) or unmapped mate (UM) evidence.

Assembly contigs (records with ``aa:i:1``) provide the same evidence types; their quality and supporting fragments
come from the read support tags written by the read-to-haplotype rematching step
(``ez``/``ef`` read names, ``eq`` alignment score, ``os``/``oe`` contig offsets, ``ec`` sample, ``et`` support type).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pysam
from ugbio_sv.geometry import (
    BWD,
    DEL,
    FWD,
    HARD,
    INS,
    REF_SKIP,
    SOFT,
    Breakend,
    Breakpoint,
    aligned_blocks,
    end_clip,
    end_soft_clip,
    is_indel_or_skip,
    parse_cigar,
    read_length,
    read_length_with_hard_clips,
    ref_length,
    reverse_complement,
    start_clip,
    start_soft_clip,
)
from ugbio_sv.metrics import ScoringModel, assembly_quality
from ugbio_sv.pairs import (
    PairConcordance,
    are_same_read,
    estimated_reads_overlap,
    is_dovetailing,
    mate_pair,
    pair_location,
    pair_separation,
    record_alignment,
)
from ugbio_sv.pairs import fragment_size as pair_fragment_size

ADAPTERS = ("AGATCGGAAGAG", "ATGGAATTCTCG", "CTGTCTCTTATA")
MAX_ADAPTER_MICROHOMOLOGY = 6
SUPPORT_READ = 0
SUPPORT_READ_PAIR = 1
_COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}
MAX_CACHED_REFERENCE_BLOCKS = 4096
SA_MAPQ_FIELD = 4  # index of the MAPQ field in an SA tag entry (rname,pos,strand,CIGAR,mapQ,NM)
MIN_INDEL_CIGAR_OPERATIONS = 3  # an indel needs an aligned operation on each side


@dataclass(frozen=True, slots=True)
class Config:
    """Annotation parameters (GRIDSS defaults overridden by the Ultima SV pipeline configuration)."""

    min_mapq: int = 20
    soft_clip_min_length: int = 5
    soft_clip_min_average_qual: float = 5
    soft_clip_min_anchor_identity: float = 0.95
    min_anchor_entropy: float = 0.5
    dovetail_margin: int = 4
    min_size: int = 10
    min_reads: int = 2
    min_score: float = 50
    breakend_margin: int = 10
    breakpoint_low_quality: float = 120
    breakend_low_quality: float = 120
    call_unassembled_breakpoints: bool = True
    call_unassembled_breakends: bool = True
    breakend_max_assembly_support_bias: float = 100
    include_single_assembly_filter: bool = False
    require_read_pair: bool = False
    require_split_read: bool = False
    required_read_and_assembly_breakpoint_overlap: int = 5
    max_breakend_homology_length: int = 300
    breakend_homology_alignment_margin: int = 10
    filter_duplicates: bool = True
    # only assembly evidence (assembly records and the reads rematched to them); the reads only give REF/REFPAIR
    assembly_evidence_only: bool = False

    @property
    def min_indel_size(self) -> int:
        return min(self.soft_clip_min_length, self.min_size)

    def margin_for(self, bs: Breakend | Breakpoint) -> int:
        if isinstance(bs, Breakpoint) and bs.local.tid == bs.remote.tid:
            min_size = bs.min_size()
            if min_size < self.breakend_margin * 2:
                return min_size // 2
        return self.breakend_margin

    def with_margin(self, bs: Breakend | Breakpoint) -> Breakend | Breakpoint:
        return bs.expand(self.margin_for(bs))


class ReferenceCache:
    """Block cache over a FASTA so homology lookups don't hit the file per base."""

    BLOCK = 1 << 16

    def __init__(self, fasta: pysam.FastaFile):
        self.fasta = fasta
        self.names = list(fasta.references)
        self.lengths = list(fasta.lengths)
        self._blocks: dict[tuple[int, int], str] = {}

    def length(self, tid: int) -> int:
        return self.lengths[tid]

    def base(self, tid: int, pos: int) -> str:
        """1-based position."""
        block = (pos - 1) // self.BLOCK
        seq = self._block(tid, block)
        return seq[(pos - 1) - block * self.BLOCK]

    def fetch(self, tid: int, start: int, end: int) -> str:
        """1-based inclusive [start, end], clipped to the contig."""
        start = max(1, start)
        end = min(self.lengths[tid], end)
        if start > end:
            return ""
        first, last = (start - 1) // self.BLOCK, (end - 1) // self.BLOCK
        seq = "".join(self._block(tid, b) for b in range(first, last + 1))
        offset = first * self.BLOCK
        return seq[start - 1 - offset : end - offset]

    def _block(self, tid: int, block: int) -> str:
        key = (tid, block)
        seq = self._blocks.get(key)
        if seq is None:
            if len(self._blocks) > MAX_CACHED_REFERENCE_BLOCKS:
                self._blocks.clear()
            seq = self.fasta.fetch(
                self.names[tid], block * self.BLOCK, min(self.lengths[tid], (block + 1) * self.BLOCK)
            ).upper()
            self._blocks[key] = seq
        return seq


@dataclass(frozen=True, slots=True)
class ChimericAlignment:
    tid: int
    pos: int  # 1-based alignment start
    negative: bool
    cigar: tuple[tuple[int, int], ...]
    mapq: int

    @property
    def first_aligned_offset(self) -> int:
        return end_clip(self.cigar) if self.negative else start_clip(self.cigar)

    @property
    def last_aligned_offset(self) -> int:
        clip = start_clip(self.cigar) if self.negative else end_clip(self.cigar)
        return read_length_with_hard_clips(self.cigar) - 1 - clip

    @property
    def ref_end(self) -> int:
        return self.pos + ref_length(self.cigar) - 1

    def successor_breakend(self) -> Breakend:
        return Breakend.at(self.tid, BWD, self.pos) if self.negative else Breakend.at(self.tid, FWD, self.ref_end)

    def predecessor_breakend(self) -> Breakend:
        return Breakend.at(self.tid, FWD, self.ref_end) if self.negative else Breakend.at(self.tid, BWD, self.pos)


def parse_sa(sa: str, tid_of: dict[str, int]) -> list[ChimericAlignment]:
    out = []
    for entry in sa.split(";"):
        if not entry:
            continue
        fields = entry.split(",")
        tid = tid_of.get(fields[0])
        if tid is None:
            continue
        mapq = int(fields[SA_MAPQ_FIELD]) if len(fields) > SA_MAPQ_FIELD and fields[SA_MAPQ_FIELD] else 255
        out.append(ChimericAlignment(tid, int(fields[1]), fields[2] == "-", tuple(parse_cigar(fields[3])), mapq))
    return out


@dataclass(slots=True)
class AssemblySupport:
    """Read support of an assembly contig, from the rematching tags."""

    support_type: list[int]
    category: list[int]
    start: list[int]
    end: list[int]
    qual: list[float]
    fragment: list[str]
    strand_bias: float
    direction: str | None

    @staticmethod
    def from_record(record: pysam.AlignedSegment, category_map: list[int] | None) -> AssemblySupport:
        direction = record.get_tag("ad") if record.has_tag("ad") else None
        sb = float(record.get_tag("sb")) if record.has_tag("sb") else 0.0
        if not record.has_tag("ec"):
            return AssemblySupport([], [], [], [], [], [], sb, direction)
        category = list(record.get_tag("ec"))
        if category_map is not None:
            category = [category_map[c] for c in category]
        fragments = record.get_tag("ef").split(" ")
        return AssemblySupport(
            list(record.get_tag("et")),
            category,
            list(record.get_tag("os")),
            list(record.get_tag("oe")),
            [float(q) for q in record.get_tag("eq")],
            fragments,
            sb,
            direction,
        )

    def _selected(self, offset: int, overlap: int):
        for i, (s, e) in enumerate(zip(self.start, self.end, strict=False)):
            lo, hi = min(s + overlap, e - overlap), max(e - overlap, s + overlap)
            if lo <= offset <= hi:
                yield i

    def qual_at(self, offset: int, overlap: int = 0) -> float:
        return sum(self.qual[i] for i in self._selected(offset, overlap))

    def min_qual_position(self, lo: int, hi: int) -> int:
        best_pos, best = lo, self.qual_at(lo)
        for pos in range(lo + 1, hi + 1):
            q = self.qual_at(pos)
            if q < best:
                best, best_pos = q, pos
        return best_pos

    def counts_at(self, offset: int, overlap: int, category: int | None = None) -> tuple[int, float, int, float]:
        """(read pair count, read pair qual, read count, read qual) at the contig offset."""
        rp = sc = 0
        rpq = scq = 0.0
        for i in self._selected(offset, overlap):
            if category is not None and self.category[i] != category:
                continue
            if self.support_type[i] == SUPPORT_READ_PAIR:
                rp += 1
                rpq += self.qual[i]
            else:
                sc += 1
                scq += self.qual[i]
        return rp, rpq, sc, scq

    def qual_by_category(self, offset: int, overlap: int, n_categories: int) -> list[float]:
        out = [0.0] * n_categories
        for i in self._selected(offset, overlap):
            if self.category[i] < n_categories:
                out[self.category[i]] += self.qual[i]
        return out

    def fragments_at(self, offset: int, overlap: int, category: int) -> set[str]:
        return {self.fragment[i] for i in self._selected(offset, overlap) if self.category[i] == category}

    def read_support_count(self) -> int:
        return sum(1 for t in self.support_type if t == SUPPORT_READ)


@dataclass(slots=True, eq=False)
class Evidence:
    kind: str  # SR, SC, IC, DP, UM
    eid: str
    category: int
    bs: Breakend | Breakpoint
    exact: bool
    untemplated: str
    breakend_seq: str
    anchor_seq: str
    read_name: str
    local_mapq: int
    remote_mapq: int
    negative: bool
    supplementary: bool
    second_of_pair: bool
    involves_primary: bool
    record_pos: int
    record_cigar: tuple[tuple[int, int], ...]
    local_ca_offset: int = 0
    remote_ca_offset: int = -1
    qual: float = 0.0
    breakend_qual: float = 0.0
    is_assembly: bool = False
    assembly: AssemblySupport | None = None
    assembly_name: str = ""
    contig_offset: int = 0
    indel_is_high: bool = False
    remote_ca: ChimericAlignment | None = None
    indel_op: str = ""
    indel_len: int = 0
    fragment_size: int = 0  # for DP

    @property
    def is_breakpoint(self) -> bool:
        return isinstance(self.bs, Breakpoint)

    def homology_sequence(self) -> str:
        if not self.exact or self.kind in ("DP", "UM"):
            return ""
        loc = self.bs.local if isinstance(self.bs, Breakpoint) else self.bs
        homlen = loc.end - loc.start
        local_len = (loc.nominal - loc.start) if loc.direction == FWD else (loc.end - loc.nominal)
        remote_len = homlen - local_len
        anchor, breakend = self.anchor_seq, self.breakend_seq
        if local_len > len(anchor) or remote_len > len(breakend) or local_len < 0 or remote_len < 0:
            return ""
        if loc.direction == FWD:
            return anchor[len(anchor) - local_len :] + breakend[:remote_len]
        return breakend[len(breakend) - remote_len :] + anchor[:local_len]

    def strand_bias(self) -> float:
        if self.kind in ("DP", "UM"):
            return 1.0 if self.negative else 0.0
        bias = self.assembly.strand_bias if self.assembly is not None else 1.0
        return 1 - bias if self.negative else bias

    def fragments(self, category: int, overlap: int) -> set[str]:
        if self.assembly is not None:
            return self.assembly.fragments_at(self.contig_offset, overlap, category)
        return {self.read_name} if self.category == category else set()


class ReadContext:
    """Per-record derived values shared by all evidence created from a record."""

    __slots__ = ("record", "tid", "pos", "cigar", "seq", "quals", "negative", "read_len", "name")

    def __init__(self, record: pysam.AlignedSegment, *, hard_clip_to_n: bool):
        self.record = record
        self.tid = record.reference_id
        self.pos = record.reference_start + 1
        cigar = list(record.cigartuples)
        seq = record.query_sequence or ""
        quals = record.query_qualities
        quals = list(quals) if quals is not None else None
        if hard_clip_to_n and (cigar[0][0] == HARD or cigar[-1][0] == HARD):
            lead = cigar[0][1] if cigar[0][0] == HARD else 0
            trail = cigar[-1][1] if cigar[-1][0] == HARD else 0
            seq = "N" * lead + seq + "N" * trail
            if quals is not None:
                quals = [0] * lead + quals + [0] * trail
            cigar = [(SOFT, length) if op == HARD else (op, length) for op, length in cigar]
        self.cigar = tuple(cigar)
        self.seq = seq
        self.quals = quals
        self.negative = record.is_reverse
        self.read_len = len(seq)
        self.name = record.query_name


class EvidenceFactory:
    """Creates and scores evidence for one input (sample CRAM or assembly BAM)."""

    def __init__(
        self,
        config: Config,
        ref: ReferenceCache,
        tid_of: dict[str, int],
        blacklist,
        category: int,
        scoring: ScoringModel | None,
        *,
        is_assembly_source: bool = False,
        assembly_category_map: list[int] | None = None,
        concordance: PairConcordance | None = None,
        min_expected_anchor_bases: int = 0,
    ):
        self.config = config
        self.ref = ref
        self.tid_of = tid_of
        self.blacklist = blacklist
        self.category = category
        self.scoring = scoring
        self.is_assembly_source = is_assembly_source
        self.assembly_category_map = assembly_category_map
        self.concordance = concordance
        # IdsvMetrics.MAX_READ_LENGTH - max soft clip length (estimatedReadsOverlap)
        self.min_expected_anchor_bases = min_expected_anchor_bases

    # ------------------------------------------------------------------ record level
    def accept_record(self, record: pysam.AlignedSegment) -> bool:  # noqa: PLR0911
        if record.is_unmapped or record.is_secondary or record.cigartuples is None:
            return False
        if record.mapping_quality < self.config.min_mapq:
            return False
        if self.config.filter_duplicates and record.is_duplicate:
            return False
        if record.is_supplementary and record.has_tag("SA"):
            # GRIDSS treats a supplementary alignment as unmapped when its primary (first SA entry) is low MAPQ
            primary = record.get_tag("SA").split(";", 1)[0].split(",")
            if (
                len(primary) > SA_MAPQ_FIELD
                and primary[SA_MAPQ_FIELD]
                and int(primary[SA_MAPQ_FIELD]) < self.config.min_mapq
            ):
                return False
        if self.is_assembly_source:
            return record.has_tag("aa") and record.get_tag("aa") == 1
        has_indel_or_clip = any(op in (SOFT, HARD, DEL, INS, REF_SKIP) for op, _ in record.cigartuples)
        if not has_indel_or_clip and (not record.is_paired or self._is_concordant(record)):
            return False
        return not self.blacklist.overlaps(record.reference_id, record.reference_start + 1, record.reference_end)

    def evidence_for(self, record: pysam.AlignedSegment) -> list[Evidence]:
        """All (unfiltered-out) evidence of an accepted record."""
        sa = []
        if record.has_tag("SA"):
            sa = [
                ca
                for ca in parse_sa(record.get_tag("SA"), self.tid_of)
                if ca.mapq >= self.config.min_mapq and not self.blacklist.overlaps(ca.tid, ca.pos, ca.ref_end)
            ]
        ctx = ReadContext(record, hard_clip_to_n=bool(sa))
        out: list[Evidence] = []
        split = self._split_reads(ctx, sa)
        out.extend(split)
        if start_clip(ctx.cigar) != ctx.read_len and not self._is_dovetailing(record):
            has_fwd = any(e.bs.local.direction == FWD for e in split)
            has_bwd = any(e.bs.local.direction == BWD for e in split)
            raw_cigar = record.cigartuples
            if not has_fwd and end_soft_clip(raw_cigar) > 0:
                out.append(self._soft_clip(ctx, FWD))
            if not has_bwd and start_soft_clip(raw_cigar) > 0:
                out.append(self._soft_clip(ctx, BWD))
        out.extend(self._indels(ctx))
        if record.is_paired and not record.is_supplementary and self.concordance is not None:
            out.append(self._read_pair(ctx))
        result = []
        for e in out:
            if e is None or self._filtered(e, ctx):
                continue
            self._score(e, ctx, sa)
            result.append(e)
        return result

    def _is_concordant(self, record: pysam.AlignedSegment) -> bool:
        if self.concordance is None:
            return record.is_proper_pair
        return self.concordance.is_concordant(record_alignment(record))

    def _mate_unmapped(self, record: pysam.AlignedSegment) -> bool:
        """Mate flag after GRIDSS transforms: low MQ and blacklisted mates count as unmapped."""
        if record.mate_is_unmapped:
            return True
        if record.has_tag("MQ") and record.get_tag("MQ") < self.config.min_mapq:
            return True
        start = record.next_reference_start + 1
        end = start
        if record.has_tag("MC"):
            end += ref_length(parse_cigar(record.get_tag("MC"))) - 1
        return self.blacklist.overlaps(record.next_reference_id, start, end)

    def _meets_anchor(self, a, *, qc_fail: bool) -> bool:
        return (
            not a.unmapped
            and not qc_fail
            and a.mapq >= self.config.min_mapq
            and not estimated_reads_overlap(a, self.min_expected_anchor_bases)
            and not self.concordance.is_concordant(a)
        )

    def _read_pair(self, ctx: ReadContext) -> Evidence | None:  # noqa: PLR0911
        """Discordant pair / unmapped mate evidence (NonReferenceReadPair.create)."""
        record = ctx.record
        conc = self.concordance
        local = record_alignment(record, mate_unmapped=self._mate_unmapped(record))
        if conc.is_concordant(local):
            return None
        local, remote = mate_pair(local, record)
        if shannon_entropy(record.query_sequence or "") < self.config.min_anchor_entropy:
            return None
        if not self._meets_anchor(local, qc_fail=record.is_qcfail):
            return None
        if is_dovetailing(local, remote, self.config.dovetail_margin):
            return None
        if _contains_adapter(record.query_sequence or ""):
            return None
        if conc.is_concordant_pair(local, remote):
            return None
        if pair_separation(local, remote) < 0:
            return None
        if are_same_read(local, remote):
            return None
        remote_anchor = self._meets_anchor(remote, qc_fail=False)
        location = pair_location(
            local, remote if remote_anchor else None, conc.max_concordant_fragment_size, self.ref.lengths
        )
        if location is None:
            return None
        kind = "DP" if remote_anchor else "UM"
        loc = location.local if isinstance(location, Breakpoint) else location
        strand = "-" if ctx.negative else "+"
        return Evidence(
            kind=kind,
            eid=f"{ctx.name}/{record.flag & 0xC0}/{ctx.tid}:{ctx.pos}{strand}/{kind}{loc.direction}",
            category=self.category,
            bs=location,
            exact=False,
            untemplated="",
            breakend_seq="",
            anchor_seq="",
            read_name=ctx.name,
            local_mapq=record.mapping_quality,
            remote_mapq=remote.mapq,
            negative=ctx.negative,
            supplementary=False,
            second_of_pair=record.is_read2,
            involves_primary=True,
            record_pos=ctx.pos,
            record_cigar=ctx.cigar,
            fragment_size=pair_fragment_size(local, remote),
        )

    def _is_dovetailing(self, record: pysam.AlignedSegment) -> bool:
        """SAMRecordUtil.isDovetailing(record, FR, margin): mate CIGAR checks only when the MC tag is present."""
        if not record.is_paired or self._mate_unmapped(record) or record.reference_id != record.next_reference_id:
            return False
        margin = self.config.dovetail_margin
        start1, start2 = record.reference_start + 1, record.next_reference_start + 1
        if abs(start1 - start2) > margin or record.is_reverse == record.mate_is_reverse:
            return False
        cigar1 = record.cigartuples
        unexpected = end_soft_clip(cigar1) if record.is_reverse else start_soft_clip(cigar1)
        if record.has_tag("MC"):
            cigar2 = parse_cigar(record.get_tag("MC"))
            end1 = record.reference_end
            end2 = start2 + ref_length(cigar2) - 1
            if abs(end1 - end2) > margin or not (start1 <= end2 and start2 <= end1):
                return False
            unexpected += end_soft_clip(cigar2) if record.mate_is_reverse else start_soft_clip(cigar2)
        return unexpected <= margin

    # ------------------------------------------------------------------ evidence builders
    def _make(  # noqa: PLR0913, PLR0917
        self,
        kind: str,
        ctx: ReadContext,
        location: Breakend | Breakpoint,
        local_start: int,
        local_end: int,
        unmapped_start: int,
        unmapped_end: int,
        remote_start: int | None = None,
        remote_end: int | None = None,
        remote_ca: ChimericAlignment | None = None,
        side: str = "",
    ) -> Evidence | None:
        if remote_start is None:
            remote_start = remote_end = unmapped_end if local_start < unmapped_start else unmapped_start
        if local_start <= remote_end - 1 and remote_start <= local_end - 1:
            trim = unmapped_start - unmapped_end
            if local_start < remote_start:
                unmapped_end += trim
                remote_start += trim
            else:
                remote_end -= trim
                unmapped_start -= trim
        if (
            min(local_start, local_end, unmapped_start) < 0
            or local_end < local_start
            or unmapped_end < unmapped_start
            or remote_end < remote_start
            or max(local_end, unmapped_end, remote_end) > ctx.read_len
        ):
            return None
        seq = ctx.seq
        untemplated = seq[unmapped_start:unmapped_end]
        anchor = seq[local_start:local_end]
        breakend_seq = seq[min(remote_start, unmapped_start) : max(remote_end, unmapped_end)]
        if isinstance(location, Breakpoint) and location.local.start == location.local.end and not untemplated:
            location = self._with_exact_homology(location, anchor, breakend_seq)
        if isinstance(location, Breakpoint):
            location = location.clipped(self.ref.length(location.local.tid), self.ref.length(location.remote.tid))
        else:
            location = location.clipped(self.ref.length(location.tid))
        record = ctx.record
        local_ca = ChimericAlignment(ctx.tid, ctx.pos, ctx.negative, ctx.cigar, record.mapping_quality)
        loc = location.local if isinstance(location, Breakpoint) else location
        strand = "-" if ctx.negative else "+"
        eid = f"{ctx.name}/{record.flag & 0xC0}/{ctx.tid}:{ctx.pos}{strand}/{kind}{loc.direction}{side}"
        ev = Evidence(
            kind=kind,
            eid=eid,
            category=self.category,
            bs=location,
            exact=True,
            untemplated=untemplated,
            breakend_seq=breakend_seq,
            anchor_seq=anchor,
            read_name=ctx.name,
            local_mapq=record.mapping_quality,
            remote_mapq=remote_ca.mapq if remote_ca is not None else record.mapping_quality,
            remote_ca=remote_ca,
            negative=ctx.negative,
            supplementary=record.is_supplementary,
            second_of_pair=record.is_paired and record.is_read2,
            involves_primary=not record.is_supplementary,
            record_pos=ctx.pos,
            record_cigar=ctx.cigar,
            local_ca_offset=local_ca.first_aligned_offset,
        )
        nominal_offset = local_end - 1 if loc.direction == FWD else local_start
        if self.is_assembly_source:
            ev.is_assembly = True
            ev.assembly_name = ctx.name
            ev.assembly = AssemblySupport.from_record(record, self.assembly_category_map)
            ev.contig_offset = self._contig_offset(ev, ctx, loc, nominal_offset)
        return ev

    def _contig_offset(self, ev: Evidence, ctx: ReadContext, loc: Breakend, nominal_offset: int) -> int:
        start = nominal_offset + loc.start - loc.nominal
        end = nominal_offset + loc.end - loc.nominal
        if isinstance(ev.bs, Breakpoint) and ev.untemplated:
            if loc.direction == FWD:
                end += len(ev.untemplated)
            else:
                start -= len(ev.untemplated)
        if loc.direction == FWD:
            start += 1
            end += 1
        if ctx.negative:
            start, end = ctx.read_len - end, ctx.read_len - start
        return ev.assembly.min_qual_position(start, end)

    def _with_exact_homology(self, bp: Breakpoint, anchor: str, breakend_seq: str) -> Breakpoint:
        ref = self.ref
        a, b = bp.local, bp.remote
        if a.direction == FWD:
            remote_matching_local = self._homology_length(a.tid, a.nominal + 1, 1, breakend_seq, 0, 1)
            if b.direction == BWD:
                local_matching_remote = self._homology_length(b.tid, b.nominal - 1, -1, anchor, len(anchor) - 1, -1)
            else:
                local_matching_remote = self._homology_length(b.tid, b.nominal + 1, 1, anchor, len(anchor) - 1, -1)
        else:
            remote_matching_local = self._homology_length(
                a.tid, a.nominal - 1, -1, breakend_seq, len(breakend_seq) - 1, -1
            )
            if b.direction == FWD:
                local_matching_remote = self._homology_length(b.tid, b.nominal + 1, 1, anchor, 0, 1)
            else:
                local_matching_remote = self._homology_length(b.tid, b.nominal - 1, -1, anchor, 0, 1)
        adjusted = bp.adjust_position(local_matching_remote, remote_matching_local, adjust_nominal=False)
        if adjusted.local.start <= 0 and local_matching_remote > 0:
            local_matching_remote -= 1
        if adjusted.remote.start <= 0 and remote_matching_local > 0:
            remote_matching_local -= 1
        if adjusted.local.end > ref.length(a.tid) and local_matching_remote > 0:
            local_matching_remote -= 1
        if adjusted.remote.end > ref.length(b.tid) and remote_matching_local > 0:
            remote_matching_local -= 1
        return bp.adjust_position(local_matching_remote, remote_matching_local, adjust_nominal=False)

    def _homology_length(self, tid: int, ref_pos: int, ref_step: int, seq: str, seq_pos: int, seq_step: int) -> int:
        complement = ref_step != seq_step
        contig_len = self.ref.length(tid)
        n = 0
        while 0 <= seq_pos < len(seq) and 1 <= ref_pos <= contig_len:
            base = seq[seq_pos]
            if complement:
                base = _COMPLEMENT.get(base, "N")
            if base != "N" and base == self.ref.base(tid, ref_pos):
                ref_pos += ref_step
                seq_pos += seq_step
                n += 1
            else:
                break
        return n

    def _split_reads(self, ctx: ReadContext, sa: list[ChimericAlignment]) -> list[Evidence]:
        if not sa:
            return []
        chim = ChimericAlignment(ctx.tid, ctx.pos, ctx.negative, ctx.cigar, ctx.record.mapping_quality)
        offset = chim.first_aligned_offset
        pre = max(
            (ca for ca in sa if ca.first_aligned_offset < offset), key=lambda c: c.first_aligned_offset, default=None
        )
        post = min(
            (ca for ca in sa if ca.first_aligned_offset > offset), key=lambda c: c.first_aligned_offset, default=None
        )
        rl = ctx.read_len
        start_offset = chim.first_aligned_offset
        end_offset = chim.last_aligned_offset + 1
        out = []
        if pre is not None:
            overlap = pre.last_aligned_offset + 1 - start_offset
            bs = Breakpoint(
                _with_overlap(chim.predecessor_breakend(), overlap), _with_overlap(pre.successor_breakend(), overlap)
            )
            pre_end = pre.last_aligned_offset + 1
            if ctx.negative:
                ev = self._make(
                    "SR",
                    ctx,
                    bs,
                    rl - end_offset,
                    rl - start_offset,
                    rl - start_offset,
                    rl - pre_end,
                    rl - pre_end,
                    rl,
                    pre,
                    "p",
                )
            else:
                ev = self._make("SR", ctx, bs, start_offset, end_offset, pre_end, start_offset, 0, pre_end, pre, "p")
            if ev is not None:
                ev.remote_ca_offset = pre.first_aligned_offset
                ev.involves_primary = not ctx.record.is_supplementary or pre == sa[0]
                out.append(ev)
        if post is not None:
            overlap = end_offset - post.first_aligned_offset
            bs = Breakpoint(
                _with_overlap(chim.successor_breakend(), overlap), _with_overlap(post.predecessor_breakend(), overlap)
            )
            post_start = post.first_aligned_offset
            if ctx.negative:
                ev = self._make(
                    "SR",
                    ctx,
                    bs,
                    rl - end_offset,
                    rl - start_offset,
                    rl - post_start,
                    rl - end_offset,
                    0,
                    rl - post_start,
                    post,
                    "n",
                )
            else:
                ev = self._make(
                    "SR", ctx, bs, start_offset, end_offset, end_offset, post_start, post_start, rl, post, "n"
                )
            if ev is not None:
                ev.remote_ca_offset = post.first_aligned_offset
                ev.involves_primary = not ctx.record.is_supplementary or post == sa[0]
                out.append(ev)
        return out

    def _soft_clip(self, ctx: ReadContext, direction: str) -> Evidence | None:
        record = ctx.record
        raw = record.cigartuples
        rl = record.query_length
        if direction == BWD:
            clip = start_soft_clip(raw)
            loc = Breakend.at(ctx.tid, BWD, ctx.pos)
            ev = self._make_sc(ctx, loc, clip, rl - end_soft_clip(raw), 0, clip)
        else:
            clip = end_soft_clip(raw)
            loc = Breakend.at(ctx.tid, FWD, record.reference_end)
            ev = self._make_sc(ctx, loc, start_soft_clip(raw), rl - clip, rl - clip, rl)
        return ev

    def _make_sc(self, ctx, loc, local_start, local_end, unmapped_start, unmapped_end) -> Evidence | None:
        # soft clip evidence uses the record as is (hard clips are not converted to N)
        if ctx.read_len != ctx.record.query_length:
            ctx = ReadContext(ctx.record, hard_clip_to_n=False)
        return self._make("SC", ctx, loc, local_start, local_end, unmapped_start, unmapped_end)

    def _indels(self, ctx: ReadContext) -> list[Evidence]:
        cigar = ctx.record.cigartuples
        if len(cigar) < MIN_INDEL_CIGAR_OPERATIONS:
            return []
        out = []
        i = 1
        while i < len(cigar):
            if is_indel_or_skip(cigar[i][0]) and not is_indel_or_skip(cigar[i - 1][0]):
                j = i
                size = 0
                while j < len(cigar) and is_indel_or_skip(cigar[j][0]):
                    size += cigar[j][1]
                    j += 1
                if size >= self.config.min_indel_size and j < len(cigar):
                    out.extend(self._indel_pair(ctx, cigar, i, j))
                i = j
            else:
                i += 1
        return out

    def _indel_pair(self, ctx: ReadContext, cigar, i: int, j: int) -> list[Evidence]:
        if ctx.read_len != ctx.record.query_length:
            ctx = ReadContext(ctx.record, hard_clip_to_n=False)
        pre, indel, post = cigar[:i], cigar[i:j], cigar[j:]
        pre_read, indel_read, post_read = read_length(pre), read_length(indel), read_length(post)
        record = ctx.record
        location = Breakpoint(
            Breakend.at(ctx.tid, FWD, ctx.pos + ref_length(pre) - 1),
            Breakend.at(ctx.tid, BWD, record.reference_end - ref_length(post) + 1),
        )
        pre_start = start_soft_clip(pre)
        pre_end = pre_read
        unmapped_start, unmapped_end = pre_end, pre_end + indel_read
        post_start = unmapped_end
        post_end = unmapped_end + post_read - end_soft_clip(post)
        longest = max(indel, key=lambda x: x[1])
        side = f"{i}"
        left = self._make(
            "IC",
            ctx,
            location,
            pre_start,
            pre_end,
            unmapped_start,
            unmapped_end,
            post_start,
            post_end,
            None,
            side + "l",
        )
        right = self._make(
            "IC",
            ctx,
            location.remote_breakpoint(),
            post_start,
            post_end,
            unmapped_start,
            unmapped_end,
            pre_start,
            pre_end,
            None,
            side + "r",
        )
        out = []
        for ev in (left, right):
            if ev is None:
                continue
            ev.indel_is_high = ev.bs.is_high()
            ev.remote_ca_offset = ev.local_ca_offset
            ev.indel_op = "I" if longest[0] == INS else ("D" if longest[0] == DEL else "N")
            ev.indel_len = longest[1]
            out.append(ev)
        return out

    # ------------------------------------------------------------------ filters & scoring
    def _filtered(self, e: Evidence, ctx: ReadContext) -> bool:  # noqa: C901, PLR0911, PLR0912
        bs = e.bs
        local = bs.local if isinstance(bs, Breakpoint) else bs
        if self.blacklist.overlaps(local.tid, local.start - 1, local.end + 1):
            return True
        if isinstance(bs, Breakpoint) and self.blacklist.overlaps(
            bs.remote.tid, bs.remote.start - 1, bs.remote.end + 1
        ):
            return True
        if e.kind == "SR" and self._is_reference_split(e):
            return True
        if e.kind == "SC":
            clip = e.breakend_seq
            if len(clip) < self.config.soft_clip_min_length:
                return True
            quals = ctx.record.query_qualities
            if quals is not None and len(quals) == len(ctx.seq):
                if local.direction == FWD:
                    cq = quals[len(quals) - len(clip) :]
                else:
                    cq = quals[: len(clip)]
                if len(cq) and sum(cq) / len(cq) < self.config.soft_clip_min_average_qual:
                    return True
            if _is_adapter_soft_clip(ctx, local.direction, len(clip)):
                return True
            if not self.is_assembly_source:
                if self._anchor_identity(ctx) < self.config.soft_clip_min_anchor_identity:
                    return True
                if _aligned_entropy(ctx) < self.config.min_anchor_entropy:
                    return True
        return False

    def _is_reference_split(self, e: Evidence) -> bool:
        if e.untemplated:
            return False
        loc = e.bs.local
        anchor_hom = loc.nominal - loc.start
        remote_hom = loc.end - loc.nominal
        if loc.direction == BWD:
            anchor_hom, remote_hom = remote_hom, anchor_hom
        local_ca = ChimericAlignment(loc.tid, e.record_pos, e.negative, e.record_cigar, e.local_mapq)
        local_bases = local_ca.last_aligned_offset - local_ca.first_aligned_offset + 1
        remote = e.remote_ca
        remote_bases = remote.last_aligned_offset - remote.first_aligned_offset + 1
        return anchor_hom >= local_bases or remote_hom >= remote_bases

    def _anchor_identity(self, ctx: ReadContext) -> float:
        record = ctx.record
        cigar = record.cigartuples
        considered = record.query_length - start_soft_clip(cigar) - end_soft_clip(cigar)
        if considered <= 0:
            return 1.0
        mismatches = 0
        seq = record.query_sequence
        ref = self.ref.fetch(ctx.tid, ctx.pos, record.reference_end)
        rpos = 0
        qpos = 0
        for op, length in cigar:
            if op in (0, 7, 8):
                rs = ref[rpos : rpos + length]
                qs = seq[qpos : qpos + length]
                mismatches += sum(1 for x, y in zip(qs, rs, strict=False) if x != y)
                rpos += length
                qpos += length
            elif op in (1, 4):
                qpos += length
            elif op in (2, 3):
                rpos += length
        return (considered - mismatches) / considered

    def _score(self, e: Evidence, ctx: ReadContext, sa: list[ChimericAlignment]) -> None:
        if e.is_assembly:
            support = e.assembly
            rp, rpq, sc, scq = support.counts_at(
                e.contig_offset, self.config.required_read_and_assembly_breakpoint_overlap
            )
            if e.kind == "SC":
                e.qual = e.breakend_qual = assembly_quality(rp, rpq, sc, scq, e.local_mapq, None)
            else:
                e.qual = e.breakend_qual = assembly_quality(rp, rpq, sc, scq, e.local_mapq, e.remote_mapq)
            return
        scoring = self.scoring
        if e.kind == "DP":
            e.qual = scoring.read_pair(e.fragment_size, e.local_mapq, e.remote_mapq)
            e.breakend_qual = scoring.read_pair(e.fragment_size, e.local_mapq, 1 << 31)
        elif e.kind == "UM":
            e.qual = e.breakend_qual = scoring.unmapped_mate(e.local_mapq)
        elif e.kind == "SC":
            e.qual = e.breakend_qual = scoring.soft_clip(len(e.breakend_seq), e.local_mapq)
        elif e.kind == "IC":
            e.qual = e.breakend_qual = scoring.indel(e.indel_op, e.indel_len, e.local_mapq)
        elif e.kind == "SR":
            clip = len(e.breakend_seq)
            if e.supplementary and sa:
                primary = sa[0]
                this_first = ChimericAlignment(ctx.tid, ctx.pos, ctx.negative, ctx.cigar, 0).first_aligned_offset
                toward_this_bwd = (this_first < primary.first_aligned_offset) ^ primary.negative
                clip = start_soft_clip(primary.cigar) if toward_this_bwd else end_soft_clip(primary.cigar)
            e.qual = e.breakend_qual = scoring.split_read(clip, e.local_mapq, e.remote_mapq)


_ADAPTER_KMERS = frozenset(ADAPTERS) | frozenset(reverse_complement(a) for a in ADAPTERS)
_NON_ACGT = str.maketrans(dict.fromkeys("NRYKMSWBDHVnrykmswbdhv", "A"))


def _contains_adapter(seq: str) -> bool:
    """AdapterHelper.containsAdapter: any adapter k-mer (or its reverse complement) in the read; N encodes as A."""
    k = len(ADAPTERS[0])
    if len(seq) < k:
        return False
    seq = seq.upper().translate(_NON_ACGT)
    return any(seq[i : i + k] in _ADAPTER_KMERS for i in range(len(seq) - k + 1))


def _with_overlap(bs: Breakend, overlap: int) -> Breakend:
    if overlap <= 0:
        return bs
    return Breakend(
        bs.tid,
        bs.direction,
        bs.nominal,
        bs.start - (overlap if bs.direction == FWD else 0),
        bs.end + (overlap if bs.direction == BWD else 0),
    )


def _is_adapter_soft_clip(ctx: ReadContext, direction: str, clip_len: int) -> bool:
    negative = ctx.negative
    if direction == FWD and negative:
        return False
    if direction == BWD and not negative:
        return False
    seq = ctx.record.query_sequence
    for adapter in ADAPTERS:
        for i in range(MAX_ADAPTER_MICROHOMOLOGY + 1):
            if direction == FWD:
                if _matches_adapter(adapter, seq, len(seq) - clip_len - i, 1, complement=False):
                    return True
            elif _matches_adapter(adapter, seq, clip_len + i - 1, -1, complement=True):
                return True
    return False


def _matches_adapter(adapter: str, read: str, start: int, step: int, *, complement: bool) -> bool:
    compared = False
    i = 0
    while 0 <= start + i * step < len(read) and i < len(adapter):
        base = read[start + i * step]
        ab = adapter[i]
        if complement:
            ab = _COMPLEMENT[ab]
        if base in "ACGT" and base != ab:
            return False
        compared = True
        i += 1
    return compared


def _aligned_entropy(ctx: ReadContext) -> float:
    record = ctx.record
    cigar = record.cigartuples
    s = start_soft_clip(cigar)
    seq = record.query_sequence[s : record.query_length - end_soft_clip(cigar)]
    return shannon_entropy(seq)


def shannon_entropy(seq: str) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    total = 0
    counts = [seq.count(b) for b in "ACGT"]
    total = sum(counts)
    if total == 0:
        return 0.0
    ent = 0.0
    for c in counts:
        if c:
            p = c / total
            ent -= p * math.log2(p)
    return ent


def anchored_blocks(e: Evidence) -> list[tuple[int, int]]:
    """Reference intervals aligned by the evidence's underlying record (for the SC/ASC support CIGAR)."""
    return aligned_blocks(e.record_pos, list(e.record_cigar))


__all__ = [
    "Config",
    "Evidence",
    "EvidenceFactory",
    "ReferenceCache",
    "AssemblySupport",
    "anchored_blocks",
    "reverse_complement",
]
