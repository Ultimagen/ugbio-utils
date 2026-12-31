"""Structural variant evidence extracted from the assembly contigs.

Each contig alignment (records with ``aa:i:1``) can provide:

* split read (SR) evidence: a breakpoint per adjacent chimeric (SA tag) alignment,
* soft clip (SC) evidence: a breakend at a clipped alignment end without a split alignment in that direction,
* indel (IC) evidence: two breakpoint evidences (one per side) for each indel of at least ``min_indel_size`` bases.

The quality and supporting fragments of the evidence come from the read support tags of the contig: ``ef`` read
names, ``eq`` alignment scores, ``os``/``oe`` contig offsets, ``ec`` sample, ``et`` support type (read or read
pair), plus ``sb`` strand bias and ``ad`` assembly direction. The read-to-haplotype rematching step rewrites them for
the contigs in its regions; other contigs keep the tags of the GRIDSS assembler. The sample reads themselves are not
evidence; they only give the fragment depth at the break (REF/REFPAIR).
"""

from __future__ import annotations

from dataclasses import dataclass

import pysam
from Bio.Seq import complement
from ugbio_sv.geometry import (
    BWD,
    FWD,
    HARD,
    Breakend,
    Breakpoint,
    end_clip,
    is_indel_or_skip,
    parse_cigar,
    read_length,
    read_length_with_hard_clips,
    ref_length,
    start_clip,
)

SUPPORT_READ = 0
SUPPORT_READ_PAIR = 1
MAX_CACHED_REFERENCE_BLOCKS = 4096
SA_MAPQ_FIELD = 4  # index of the MAPQ field in an SA tag entry (rname,pos,strand,CIGAR,mapQ,NM)
MIN_INDEL_CIGAR_OPERATIONS = 3  # an indel needs an aligned operation on each side


@dataclass(frozen=True, slots=True)
class Config:
    """Annotation parameters (GRIDSS defaults overridden by the Ultima SV pipeline configuration)."""

    min_mapq: int = 20
    soft_clip_min_length: int = 5
    min_size: int = 10
    min_reads: int = 2
    min_score: float = 50
    breakend_margin: int = 10
    breakpoint_low_quality: float = 120
    breakend_low_quality: float = 120
    required_read_and_assembly_breakpoint_overlap: int = 5
    max_breakend_homology_length: int = 300
    breakend_homology_alignment_margin: int = 10
    filter_duplicates: bool = True

    @property
    def min_indel_size(self) -> int:
        return min(self.soft_clip_min_length, self.min_size)

    def margin_for(self, bs: Breakend | Breakpoint) -> int:
        """Bases by which evidence is widened before it is matched to calls: ``breakend_margin``, or for a breakpoint on
        one contig smaller than twice the margin, half its size (so its two sides stay apart)."""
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
        """The sequence (upper case) of one block of BLOCK bases, read from the FASTA on first use; the cache is emptied
        when it holds more than MAX_CACHED_REFERENCE_BLOCKS blocks."""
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
    """The alignments of an SA tag (rname,pos,strand,CIGAR,mapQ,NM;...) on contigs of the reference; MAPQ is 255 when
    the tag has none."""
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
    def from_record(record: pysam.AlignedSegment) -> AssemblySupport:
        """The read support of a contig from its tags (empty lists when the contig has no ``ec`` tag)."""
        direction = record.get_tag("ad") if record.has_tag("ad") else None
        sb = float(record.get_tag("sb")) if record.has_tag("sb") else 0.0
        if not record.has_tag("ec"):
            return AssemblySupport([], [], [], [], [], [], sb, direction)
        category = list(record.get_tag("ec"))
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
        """The contig offset in ``lo``..``hi`` with the lowest supporting read quality (the first one on ties)."""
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
        """The quality of the reads supporting contig offset ``offset``, per sample (category)."""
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
    kind: str  # SR, SC, IC
    eid: str
    bs: Breakend | Breakpoint
    untemplated: str
    breakend_seq: str
    anchor_seq: str
    read_name: str
    local_mapq: int
    remote_mapq: int
    negative: bool
    supplementary: bool
    involves_primary: bool
    record_pos: int
    record_cigar: tuple[tuple[int, int], ...]
    assembly: AssemblySupport  # the contig's read support
    local_ca_offset: int = 0
    qual: float = 0.0
    contig_offset: int = 0
    indel_is_high: bool = False
    remote_ca: ChimericAlignment | None = None

    @property
    def is_breakpoint(self) -> bool:
        return isinstance(self.bs, Breakpoint)

    def homology_sequence(self) -> str:
        """The homology bases around the break: the part of the interval on the anchor side of the nominal position
        comes from the anchor, the rest from the breakend sequence ('' when they are too short)."""
        loc = self.bs.local
        homlen = loc.end - loc.start
        local_len = (loc.nominal - loc.start) if loc.direction == FWD else (loc.end - loc.nominal)
        remote_len = homlen - local_len
        anchor, breakend = self.anchor_seq, self.breakend_seq
        if local_len > len(anchor) or remote_len > len(breakend) or local_len < 0 or remote_len < 0:
            return ""
        if loc.direction == FWD:
            return anchor[len(anchor) - local_len :] + breakend[:remote_len]
        return breakend[len(breakend) - remote_len :] + anchor[:local_len]

    def fragments(self, category: int, overlap: int) -> set[str]:
        return self.assembly.fragments_at(self.contig_offset, overlap, category)


class ReadContext:
    """Per-record derived values shared by all evidence created from a record."""

    __slots__ = ("record", "tid", "pos", "cigar", "seq", "negative", "read_len", "name", "support")

    def __init__(self, record: pysam.AlignedSegment):
        if any(op == HARD for op, _ in record.cigartuples):
            # the contig offsets of the evidence need the whole contig sequence in every record
            raise ValueError(f"{record.query_name}: hard clipped assembly contigs are not supported")
        self.record = record
        self.tid = record.reference_id
        self.pos = record.reference_start + 1
        self.cigar = tuple(record.cigartuples)
        self.seq = record.query_sequence or ""
        self.negative = record.is_reverse
        self.read_len = len(self.seq)
        self.name = record.query_name
        self.support: AssemblySupport | None = None  # set by the first evidence of the record


class EvidenceFactory:
    """Creates and scores the evidence of the assembly contigs."""

    def __init__(self, config: Config, ref: ReferenceCache, tid_of: dict[str, int], blacklist):
        self.config = config
        self.ref = ref
        self.tid_of = tid_of
        self.blacklist = blacklist

    # ------------------------------------------------------------------ record level
    def accept_record(self, record: pysam.AlignedSegment) -> bool:
        """Whether to read evidence from a record: an assembly contig alignment (``aa:i:1``), mapped, not secondary,
        with MAPQ >= ``min_mapq`` (for a supplementary, its primary too)."""
        if record.is_unmapped or record.is_secondary or record.cigartuples is None:
            return False
        if record.mapping_quality < self.config.min_mapq:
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
        return record.has_tag("aa") and record.get_tag("aa") == 1

    def evidence_for(self, record: pysam.AlignedSegment) -> list[Evidence]:
        """All (unfiltered-out) evidence of an accepted record."""
        sa = []
        if record.has_tag("SA"):
            sa = [
                ca
                for ca in parse_sa(record.get_tag("SA"), self.tid_of)
                if ca.mapq >= self.config.min_mapq and not self.blacklist.overlaps(ca.tid, ca.pos, ca.ref_end)
            ]
        ctx = ReadContext(record)
        out: list[Evidence] = []
        split = self._split_reads(ctx, sa)
        out.extend(split)
        if start_clip(ctx.cigar) != ctx.read_len:
            has_fwd = any(e.bs.local.direction == FWD for e in split)
            has_bwd = any(e.bs.local.direction == BWD for e in split)
            if not has_fwd and end_clip(ctx.cigar) > 0:
                out.append(self._soft_clip(ctx, FWD))
            if not has_bwd and start_clip(ctx.cigar) > 0:
                out.append(self._soft_clip(ctx, BWD))
        out.extend(self._indels(ctx))
        result = []
        for e in out:
            if e is None or self._filtered(e):
                continue
            self._score(e)
            result.append(e)
        return result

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
        """One piece of evidence from contig offsets: the bases anchoring the break (``local_start:local_end``), the
        bases not aligned at the break (``unmapped_start:unmapped_end``: inserted or clipped) and the bases aligned on
        the other side (``remote_start:remote_end``, none by default). When the local and remote bases overlap, the
        unmapped range is trimmed. None for impossible offsets. A precise breakpoint without inserted bases is widened
        over its exact homology; the location is clipped to the contigs."""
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
        loc = location.local
        if ctx.support is None:
            ctx.support = AssemblySupport.from_record(record)
        strand = "-" if ctx.negative else "+"
        eid = f"{ctx.name}/{ctx.tid}:{ctx.pos}{strand}/{kind}{loc.direction}{side}"
        ev = Evidence(
            kind=kind,
            eid=eid,
            bs=location,
            untemplated=untemplated,
            breakend_seq=breakend_seq,
            anchor_seq=anchor,
            read_name=ctx.name,
            local_mapq=record.mapping_quality,
            remote_mapq=remote_ca.mapq if remote_ca is not None else record.mapping_quality,
            remote_ca=remote_ca,
            negative=ctx.negative,
            supplementary=record.is_supplementary,
            involves_primary=not record.is_supplementary,
            record_pos=ctx.pos,
            record_cigar=ctx.cigar,
            local_ca_offset=end_clip(ctx.cigar) if ctx.negative else start_clip(ctx.cigar),
            assembly=ctx.support,
        )
        nominal_offset = local_end - 1 if loc.direction == FWD else local_start
        ev.contig_offset = self._contig_offset(ev, ctx, loc, nominal_offset)
        return ev

    def _contig_offset(self, ev: Evidence, ctx: ReadContext, loc: Breakend, nominal_offset: int) -> int:
        """The contig offset at which the read support of the evidence is counted: the offset with the lowest support
        quality in the break interval (with the inserted bases), on the contig's forward strand."""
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
        """Widen a precise breakpoint over the reference bases that match on both sides of the break (exact
        microhomology), without moving its nominal position or going past the contig ends."""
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
        """How many bases of ``seq`` from ``seq_pos`` (step ``seq_step``) match the reference from ``ref_pos`` (step
        ``ref_step``); the complement is compared when the steps differ. N never matches."""
        if ref_step != seq_step:  # the sequence runs against the reference: compare its complement
            seq = complement(seq)
        contig_len = self.ref.length(tid)
        n = 0
        while 0 <= seq_pos < len(seq) and 1 <= ref_pos <= contig_len:
            base = seq[seq_pos]
            if base != "N" and base == self.ref.base(tid, ref_pos):
                ref_pos += ref_step
                seq_pos += seq_step
                n += 1
            else:
                break
        return n

    def _split_reads(self, ctx: ReadContext, sa: list[ChimericAlignment]) -> list[Evidence]:
        """Split read evidence: a breakpoint to the alignment of the contig just before this one, and one to the
        alignment just after it (by their first aligned contig offset)."""
        if not sa:
            return []
        chim = ChimericAlignment(ctx.tid, ctx.pos, ctx.negative, ctx.cigar, ctx.record.mapping_quality)
        start_offset = chim.first_aligned_offset
        pre = max(
            (ca for ca in sa if ca.first_aligned_offset < start_offset),
            key=lambda c: c.first_aligned_offset,
            default=None,
        )
        post = min(
            (ca for ca in sa if ca.first_aligned_offset > start_offset),
            key=lambda c: c.first_aligned_offset,
            default=None,
        )
        rl = ctx.read_len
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
                ev.involves_primary = not ctx.record.is_supplementary or post == sa[0]
                out.append(ev)
        return out

    def _soft_clip(self, ctx: ReadContext, direction: str) -> Evidence | None:
        """Single breakend evidence at the soft clipped end of the alignment: its start for BWD, its end for FWD."""
        rl = ctx.read_len
        start, end = start_clip(ctx.cigar), end_clip(ctx.cigar)
        if direction == BWD:
            return self._make("SC", ctx, Breakend.at(ctx.tid, BWD, ctx.pos), start, rl - end, 0, start)
        loc = Breakend.at(ctx.tid, FWD, ctx.record.reference_end)
        return self._make("SC", ctx, loc, start, rl - end, rl - end, rl)

    def _indels(self, ctx: ReadContext) -> list[Evidence]:
        """Indel evidence: for each run of I/D/N operations of at least ``min_indel_size`` bases between aligned
        operations, one breakpoint evidence per side."""
        cigar = ctx.cigar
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
        """The two evidences (left and right side) of the indel made of CIGAR operations ``i``..``j - 1``."""
        pre, indel, post = cigar[:i], cigar[i:j], cigar[j:]
        pre_read, indel_read, post_read = read_length(pre), read_length(indel), read_length(post)
        record = ctx.record
        location = Breakpoint(
            Breakend.at(ctx.tid, FWD, ctx.pos + ref_length(pre) - 1),
            Breakend.at(ctx.tid, BWD, record.reference_end - ref_length(post) + 1),
        )
        pre_start = start_clip(pre)
        pre_end = pre_read
        unmapped_start, unmapped_end = pre_end, pre_end + indel_read
        post_start = unmapped_end
        post_end = unmapped_end + post_read - end_clip(post)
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
            out.append(ev)
        return out

    # ------------------------------------------------------------------ filters & scoring
    def _filtered(self, e: Evidence) -> bool:
        """Whether evidence is dropped: it touches a blacklisted region, it is a split alignment that the reference
        explains (see ``_is_reference_split``), or it is a soft clip shorter than ``soft_clip_min_length``."""
        bs = e.bs
        if self.blacklist.overlaps(bs.local.tid, bs.local.start - 1, bs.local.end + 1):
            return True
        if isinstance(bs, Breakpoint) and self.blacklist.overlaps(
            bs.remote.tid, bs.remote.start - 1, bs.remote.end + 1
        ):
            return True
        if e.kind == "SR":
            return self._is_reference_split(e)
        return e.kind == "SC" and len(e.breakend_seq) < self.config.soft_clip_min_length

    def _is_reference_split(self, e: Evidence) -> bool:
        """A split alignment without inserted bases whose homology is at least as long as the local or the remote
        aligned part: the contig matches the reference across the break."""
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

    def _score(self, e: Evidence) -> None:
        """Assembly quality from the reads rematched across the break (GRIDSS min(sum eq, mapq * reads))."""
        overlap = self.config.required_read_and_assembly_breakpoint_overlap
        rp, rpq, sc, scq = e.assembly.counts_at(e.contig_offset, overlap)
        remote_mapq = None if e.kind == "SC" else e.remote_mapq
        e.qual = assembly_quality(rp, rpq, sc, scq, e.local_mapq, remote_mapq)


def assembly_quality(rp: int, rpq: float, sc: int, scq: float, local_mapq: int, remote_mapq: int | None) -> float:
    """GRIDSS assembly support quality: the summed alignment scores, capped at MAPQ x supporting reads for the local
    and the remote alignment of the contig."""
    qual = rpq + scq
    qual = min(local_mapq * (rp + sc), qual)
    if remote_mapq is not None:
        qual = min(remote_mapq * (rp + sc), qual)
    return qual


def _with_overlap(bs: Breakend, overlap: int) -> Breakend:
    """Widen a breakend by ``overlap`` bases into its anchor: when two alignments of a contig both cover some bases, the
    break can be anywhere in them."""
    if overlap <= 0:
        return bs
    return Breakend(
        bs.tid,
        bs.direction,
        bs.nominal,
        bs.start - (overlap if bs.direction == FWD else 0),
        bs.end + (overlap if bs.direction == BWD else 0),
    )
