"""Annotate candidate SV calls with read and assembly support (replacement for GRIDSS AnnotateVariants).

For every candidate breakpoint/breakend (GRIDSS IdentifyVariants VCF) this:

1. collects evidence from the assembly contigs (with rematched read support tags) and from the sample CRAMs
   (split reads, soft clips, indels, and for paired-end discordant pairs / unmapped mates) near the calls,
2. assigns each piece of evidence to the single best overlapping call (highest candidate QUAL),
3. rebuilds the record: QUAL, per-sample support counts and qualities, fragment counts (VF/BVF), assembly
   support (AS/RAS/CAS/BA, BEID), call position / inserted sequence / homology from the best exact evidence,
   strand bias, support CIGARs and GRIDSS filters,
4. adds reference coverage (REF/REFPAIR), inexact homology (IHOMPOS) and allele fraction (AF).

The output keeps the GRIDSS VCF schema so the downstream linking (link_breakpoints.R), GRIPSS and format conversion
steps run unchanged. A shard (``--regions``) owns the events whose lowest breakend starts inside it, so both sides
of a breakpoint are always annotated together; shard outputs must be concatenated and sorted.
"""

from __future__ import annotations

import argparse
import bisect
import logging
import os
import sys
from collections import defaultdict
from importlib import resources

import numpy as np
import parasail
import pysam
from ugbio_sv.calls import Call, CallIndex, info_value, parse_breakend
from ugbio_sv.evidence import Config, Evidence, EvidenceFactory, ReferenceCache
from ugbio_sv.geometry import BWD, FWD, Breakend, Breakpoint, aligned_blocks, java_string_hash, reverse_complement
from ugbio_sv.metrics import LibraryMetrics, ScoringModel
from ugbio_sv.pairs import PairConcordance, record_alignment

CHUNKS_PER_PROCESS = 4
logger = logging.getLogger("sv_annotate")

READ_WINDOW_PAD = 50
TWO_BASE_BREAK_WIDTH = 2
_SW_MATRIX_CACHE: dict[str, object] = {}


# ---------------------------------------------------------------------------------------------- intervals
class IntervalSet:
    """Merged 1-based closed intervals per contig."""

    def __init__(self, n_contigs: int):
        self._starts: list[list[int]] = [[] for _ in range(n_contigs)]
        self._ends: list[list[int]] = [[] for _ in range(n_contigs)]

    @staticmethod
    def from_bed(path: str | None, tid_of: dict[str, int], n_contigs: int) -> IntervalSet:
        raw: dict[int, list[tuple[int, int]]] = defaultdict(list)
        if path:
            with open(path) as fh:
                for line in fh:
                    if not line.strip() or line.startswith(("#", "track", "browser")):
                        continue
                    f = line.split("\t")
                    tid = tid_of.get(f[0])
                    if tid is not None:
                        raw[tid].append((int(f[1]) + 1, int(f[2])))
        return IntervalSet.from_intervals(raw, n_contigs)

    @staticmethod
    def from_intervals(raw: dict[int, list[tuple[int, int]]], n_contigs: int) -> IntervalSet:
        s = IntervalSet(n_contigs)
        for tid, ivs in raw.items():
            ivs.sort()
            starts, ends = s._starts[tid], s._ends[tid]
            for a, b in ivs:
                if starts and a <= ends[-1] + 1:
                    ends[-1] = max(ends[-1], b)
                else:
                    starts.append(a)
                    ends.append(b)
        return s

    def union(self, other: IntervalSet) -> IntervalSet:
        raw: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for src in (self, other):
            for tid in src.contigs():
                raw[tid].extend(src.intervals(tid))
        return IntervalSet.from_intervals(raw, len(self._starts))

    def overlaps(self, tid: int, start: int, end: int) -> bool:
        if tid < 0 or tid >= len(self._starts):
            return False
        starts = self._starts[tid]
        if not starts:
            return False
        i = bisect.bisect_right(starts, end) - 1
        return i >= 0 and self._ends[tid][i] >= start

    def contains(self, tid: int, pos: int) -> bool:
        return self.overlaps(tid, pos, pos)

    def intervals(self, tid: int) -> list[tuple[int, int]]:
        return list(zip(self._starts[tid], self._ends[tid], strict=True))

    def contigs(self) -> list[int]:
        return [tid for tid, s in enumerate(self._starts) if s]


# ---------------------------------------------------------------------------------------------- calls
def load_calls(
    vcf_path: str, tid_of: dict[str, int], regions: IntervalSet | None, min_qual: float | None, context: int = 0
) -> list[Call]:
    """Load candidate calls; keep whole events whose lowest breakend starts in ``regions``.

    Events with a breakend within ``context`` bases of a kept call are loaded too, with ``owned=False``: they compete
    for the evidence of the kept calls, so that evidence is allocated as in a whole genome run.
    """
    calls: list[Call] = []
    with pysam.VariantFile(vcf_path) as vcf:
        for i, rec in enumerate(vcf):
            if min_qual is not None and (rec.qual is None or rec.qual <= min_qual):
                continue
            bs = parse_breakend(rec, tid_of)
            if bs is None:
                continue
            mate = info_value(rec, "MATEID")
            if isinstance(mate, tuple):
                mate = mate[0] if mate else None
            calls.append(
                Call(
                    record=rec,
                    id=rec.id,
                    mate_id=mate,
                    event=info_value(rec, "EVENT"),
                    score=rec.qual or 0.0,
                    bs=bs,
                    order=i,
                )
            )
    by_id = {c.id: c for c in calls}
    # drop breakpoints whose mate was filtered out (the linker drops these anyway)
    calls = [c for c in calls if not c.is_breakpoint or (c.mate_id in by_id)]
    if regions is None:
        return calls
    owned = [c for c in calls if regions.contains(*owner_position(c, by_id))]
    if context <= 0:
        return owned
    return _with_competitors(calls, owned, context, len(tid_of))


def _with_competitors(calls: list[Call], owned: list[Call], context: int, n_contigs: int) -> list[Call]:
    near = call_windows(owned, context, n_contigs)
    owned_ids = {c.id for c in owned}
    competitor_ids: set[str] = set()
    for c in calls:
        if c.id in owned_ids:
            continue
        loc = c.bs.local if c.is_breakpoint else c.bs
        if near.overlaps(loc.tid, loc.start, loc.end):
            competitor_ids.add(c.id)
            if c.is_breakpoint:
                competitor_ids.add(c.mate_id)
    for c in calls:
        if c.id in competitor_ids:
            c.owned = False
    return [c for c in calls if c.id in owned_ids or c.id in competitor_ids]


def owner_position(call: Call, by_id: dict[str, Call]) -> tuple[int, int]:
    """(tid, 1-based position) deciding which shard owns the call's event: the start of its lowest breakend."""
    if call.is_breakpoint:
        mate = by_id[call.mate_id]
        owner = call if call.bs.local.sort_key() <= mate.bs.local.sort_key() else mate
        be = owner.bs.local
    else:
        be = call.bs
    return be.tid, max(be.start, 1)


# ---------------------------------------------------------------------------------------------- reading
class _CoverageBuilder:
    """Accumulates read and concordant-pair intervals for REF / REFPAIR over one window."""

    __slots__ = ("concordance", "pends", "pstarts", "rends", "rstarts")

    def __init__(self, concordance: PairConcordance | None = None):
        self.concordance = concordance
        self.rstarts: list[int] = []
        self.rends: list[int] = []
        self.pstarts: list[int] = []
        self.pends: list[int] = []

    def add(self, read: pysam.AlignedSegment) -> None:
        # all mapped records count (GRIDSS reads the raw file for coverage)
        rs, re_ = read.reference_start + 1, read.reference_end
        self.rstarts.append(rs)
        self.rends.append(re_)  # read supports no break after p when rs <= p < re_
        if (
            read.is_paired
            and not read.mate_is_unmapped
            and read.next_reference_id == read.reference_id
            and re_ < read.next_reference_start + 1
            and (rs < read.next_reference_start + 1 or (rs == read.next_reference_start + 1 and read.is_read1))
            and self._concordant(read)
        ):
            self.pstarts.append(re_)
            self.pends.append(read.next_reference_start + 1)

    def _concordant(self, read: pysam.AlignedSegment) -> bool:
        if self.concordance is None:
            return True
        return self.concordance.is_concordant(record_alignment(read))

    def window(self, tid: int, start: int, end: int) -> tuple:
        def arr(x):
            return np.sort(np.asarray(x, dtype=np.int64))

        return (tid, start, end, arr(self.rstarts), arr(self.rends), arr(self.pstarts), arr(self.pends))


class SampleScan:
    """Evidence and reference coverage collected for one input file over the call windows."""

    def __init__(
        self,
        path: str | None = None,
        reference: str | None = None,
        names: list[str] | None = None,
        *,
        filter_duplicates: bool = True,
        concordance: PairConcordance | None = None,
        pad: int = 0,
    ):
        self.evidence: dict[str, Evidence] = {}
        # per window: (tid, start, end, read starts, read ends, pair starts, pair ends)
        self.coverage: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._path, self._reference, self._names = path, reference, names
        self._filter_duplicates = filter_duplicates
        self._concordance = concordance
        self._pad = pad
        self._bam: pysam.AlignmentFile | None = None
        self.category = 0  # sample column

    def _find_window(self, tid: int, first: int, last: int):
        for w in self.coverage:
            if w[0] == tid and w[1] <= first and last <= w[2]:
                return w
        return None

    def _fetch_window(self, tid: int, first: int, last: int):
        """Coverage for a span outside the scanned windows (e.g. a call whose CI grew after the position update)."""
        if self._path is None:
            return None
        if self._bam is None:
            self._bam = pysam.AlignmentFile(self._path, reference_filename=self._reference)
        cov = _CoverageBuilder(self._concordance)
        # pairs spanning the window start up to a fragment before it
        for read in self._bam.fetch(self._names[tid], max(0, first - 1 - self._pad), last):
            if read.is_unmapped or (self._filter_duplicates and read.is_duplicate):
                continue
            cov.add(read)
        w = cov.window(tid, first, last)
        self.coverage.append(w)
        return w

    def ref_counts(self, tid: int, positions: range) -> tuple[int, int]:
        """min over positions of (reads spanning p..p+1, concordant pairs spanning p)."""
        if len(positions) == 0:
            return 0, 0
        first, last = positions.start, positions.stop - 1
        win = self._find_window(tid, first, last) or self._fetch_window(tid, first, last)
        if win is None:
            return 0, 0
        _, _, _, starts, ends, pstarts, pends = win
        p = np.fromiter(positions, dtype=np.int64)
        reads = np.searchsorted(starts, p, side="right") - np.searchsorted(ends, p, side="right")
        if len(pstarts):
            pairs = np.searchsorted(pstarts, p, side="right") - np.searchsorted(pends, p, side="right")
        else:
            pairs = np.zeros_like(p)
        return int(reads.min()), int(pairs.min())

    def close(self) -> None:
        if self._bam is not None:
            self._bam.close()
            self._bam = None


def call_windows(calls: list[Call], pad: int, n_contigs: int) -> IntervalSet:
    raw: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for c in calls:
        loc = c.bs.local if c.is_breakpoint else c.bs
        raw[loc.tid].append((max(1, loc.start - pad), loc.end + pad))
    return IntervalSet.from_intervals(raw, n_contigs)


def scan_file(
    path: str,
    reference: str,
    windows: IntervalSet,
    factory: EvidenceFactory,
    names: list[str],
    *,
    collect_coverage: bool,
    metrics: LibraryMetrics | None,
    threads: int,
    collect_evidence: bool = True,
) -> SampleScan:
    concordance = factory.concordance
    pad = concordance.max_concordant_fragment_size if concordance is not None else 0
    scan = SampleScan(
        path,
        reference,
        names,
        filter_duplicates=factory.config.filter_duplicates,
        concordance=concordance,
        pad=pad,
    )
    with pysam.AlignmentFile(path, reference_filename=reference, threads=threads) as bam:
        for tid in windows.contigs():
            chrom = names[tid]
            for start, end in windows.intervals(tid):
                cov = _CoverageBuilder(concordance)
                for read in bam.fetch(chrom, start - 1, end):
                    if metrics is not None:
                        metrics.add_read(read)
                    if read.is_unmapped:
                        continue
                    if collect_coverage and not (factory.config.filter_duplicates and read.is_duplicate):
                        cov.add(read)
                    if not collect_evidence or not factory.accept_record(read):
                        continue
                    for ev in factory.evidence_for(read):
                        scan.evidence.setdefault(ev.eid, ev)
                if collect_coverage:
                    scan.coverage.append(cov.window(tid, start, end))
    return scan


# ---------------------------------------------------------------------------------------------- allocation
def allocate_to_high_breakend(ev: Evidence) -> bool:
    flip = ev.second_of_pair if ev.kind in ("DP", "UM") else ev.supplementary
    if ev.kind == "IC":
        flip ^= ev.indel_is_high
    allocate_low = (bin(java_string_hash(ev.read_name) & 0xFFFFFFFF).count("1") & 1) == 1
    return allocate_low ^ flip


def allocate(calls: list[Call], evidence: list[Evidence], config: Config) -> None:  # noqa: C901
    by_id = {c.id: c for c in calls}
    bp_index = CallIndex([c for c in calls if c.is_breakpoint])
    be_index = CallIndex([c for c in calls if not c.is_breakpoint])

    def to_breakpoint(bs, ev) -> Call | None:
        best = bp_index.best_overlapping(bs) if ev.is_breakpoint else bp_index.best_overlapping_by_position(bs)
        if best is None:
            return None
        mate = by_id.get(best.mate_id)
        if mate is not None and mate.bs.overlaps(bs) and allocate_to_high_breakend(ev):
            mate.support.append(ev)
        else:
            best.support.append(ev)
        return best

    def to_breakend(bs, ev) -> Call | None:
        best = be_index.best_overlapping(bs)
        if best is not None:
            best.support.append(ev)
        return best

    for ev in evidence:
        bs = config.with_margin(ev.bs)
        if ev.is_assembly:
            if ev.is_breakpoint:
                to_breakpoint(bs, ev)
            else:
                to_breakend(bs, ev)
        elif ev.is_breakpoint:
            to_breakpoint(bs, ev)
        elif to_breakpoint(bs, ev) is None:
            to_breakend(bs, ev)


# ---------------------------------------------------------------------------------------------- record building
class Annotation:
    """The rebuilt call: position, alleles, INFO and per-sample FORMAT values, filters."""

    def __init__(self, call: Call, n_samples: int):
        self.call = call
        self.bs: Breakend | Breakpoint = call.bs
        self.untemplated = ""
        self.homology = info_value(call.record, "HOMSEQ") or ""
        if isinstance(self.homology, tuple):
            self.homology = self.homology[0] if self.homology else ""
        self.imprecise = bool(info_value(call.record, "IMPRECISE", default=False))
        self.cigar_bs: Breakend | Breakpoint = call.bs
        self.qual = 0.0
        self.info: dict[str, object] = {}
        self.fmt: list[dict[str, object]] = [{} for _ in range(n_samples)]
        self.filters: list[str] = []


def _sum_per_category(evs: list[Evidence], n: int, value) -> list[float]:
    out = [0.0] * n
    for e in evs:
        out[e.category] += value(e)
    return out


def _count_per_category(evs: list[Evidence], n: int) -> list[int]:
    out = [0] * n
    for e in evs:
        out[e.category] += 1
    return out


def _by_best_breakpoint(e: Evidence):
    return (not e.exact, not e.is_assembly, -e.qual, len(e.untemplated), e.eid)


def _by_best_breakend(e: Evidence):
    return (not e.exact, not e.is_assembly, -e.breakend_qual, -len(e.breakend_seq), e.eid)


def make_support_cigar(blocks: list[tuple[int, int]], bs: Breakend) -> str:  # noqa: PLR0912
    """GRIDSS SC/ASC: anchored bases on the reference side of the break, then XNX for the break interval."""
    if bs.direction == FWD:
        ivs = [(a, min(b, bs.end + 1)) for a, b in blocks if a < bs.end + 1]
    else:
        ivs = [(max(a, bs.start), b) for a, b in blocks if b > bs.start]
    ivs.append((bs.start, bs.end + 1))
    ivs.sort()
    merged: list[list[int]] = []
    for a, b in ivs:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    elems: list[tuple[int, str]] = []
    last = merged[0][0]
    for a, b in merged:
        elems.append((a - last, "D"))
        elems.append((b - a, "M"))
        last = b
    elems.pop(0)
    width = bs.end - bs.start + 1
    if width == 1:
        brk = [(1, "X")]
    elif width == TWO_BASE_BREAK_WIDTH:
        brk = [(TWO_BASE_BREAK_WIDTH, "X")]
    else:
        brk = [(1, "X"), (width - 2, "N"), (1, "X")]
    if bs.direction == FWD:
        length, op = elems.pop()
        if length > width:
            elems.append((length - width, op))
        elems.extend(brk)
    else:
        length, op = elems.pop(0)
        if length > width:
            elems.insert(0, (length - width, op))
        elems[0:0] = brk
    return "".join(f"{n}{op}" for n, op in elems)


class CallBuilder:
    def __init__(self, config: Config, n_samples: int, ref: ReferenceCache, *, include_read_names: bool = False):
        self.include_read_names = include_read_names
        self.config = config
        self.n = n_samples
        self.ref = ref
        self.called_positions: dict[str, tuple[Breakpoint, str, str, bool]] = {}

    def build(self, call: Call) -> Annotation:  # noqa: C901, PLR0912, PLR0915
        cfg, n = self.config, self.n
        overlap = cfg.required_read_and_assembly_breakpoint_overlap
        ann = Annotation(call, n)
        seen = set()
        support = []
        for e in call.support:
            if e.eid not in seen:
                seen.add(e.eid)
                support.append(e)
        a_s, ras, cas, bas = [], [], [], []
        sr, ic, dp, sc, um = [], [], [], [], []
        for e in support:
            if e.is_assembly:
                if e.kind == "SC":
                    bas.append(e)
                elif not e.involves_primary:
                    cas.append(e)
                elif e.supplementary or (
                    e.assembly.direction is not None and e.assembly.direction != e.bs.local.direction
                ):
                    ras.append(e)
                else:
                    a_s.append(e)
            else:
                {"SR": sr, "IC": ic, "DP": dp, "SC": sc, "UM": um}[e.kind].append(e)
        bp_evidence = [e for e in support if e.is_breakpoint]
        be_evidence = [e for e in support if not e.is_breakpoint]
        info, fmt = ann.info, ann.fmt

        # quality
        be_qual = (
            sum(e.breakend_qual for e in bas) + sum(e.breakend_qual for e in sc) + sum(e.breakend_qual for e in um)
        )
        bp_qual = sum(e.qual for e in a_s + ras + cas + sr + ic + dp)
        info["CQ"] = call.score
        info["BQ"] = be_qual
        ann.qual = bp_qual if call.is_breakpoint else be_qual

        info["AS"], info["RAS"], info["CAS"], info["BA"] = len(a_s), len(ras), len(cas), len(bas)
        asq = self._prorata("ASQ", a_s, overlap, ann, use_breakend=False)
        rasq = self._prorata("RASQ", ras, overlap, ann, use_breakend=False)
        casq = self._prorata("CASQ", cas, overlap, ann, use_breakend=False)
        basq = self._prorata("BAQ", bas, overlap, ann, use_breakend=True)

        def count_attr(key, evs):
            per = _count_per_category(evs, n)
            for i in range(n):
                fmt[i][key] = per[i]
            info[key] = sum(per)

        def qual_attr(key, evs, *, use_breakend):
            per = _sum_per_category(evs, n, (lambda e: e.breakend_qual) if use_breakend else (lambda e: e.qual))
            for i in range(n):
                fmt[i][key] = per[i]
            info[key] = sum(per)
            return per

        count_attr("SR", sr)
        count_attr("IC", ic)
        count_attr("RP", dp)
        count_attr("BSC", sc)
        count_attr("BUM", um)
        srq = qual_attr("SRQ", sr, use_breakend=False)
        iq = qual_attr("IQ", ic, use_breakend=False)
        rpq = qual_attr("RPQ", dp, use_breakend=False)
        scq = qual_attr("BSCQ", sc, use_breakend=True)
        umq = qual_attr("BUMQ", um, use_breakend=True)
        for i in range(n):
            fmt[i]["QUAL"] = srq[i] + iq[i] + rpq[i] + asq[i] + rasq[i] + casq[i]
            fmt[i]["BQ"] = scq[i] + umq[i] + basq[i]
        if be_evidence:
            mq = [e.local_mapq for e in be_evidence]
            info["BMQ"], info["BMQX"], info["BMQN"] = sum(mq) / len(mq), float(max(mq)), float(min(mq))
        if bp_evidence:
            info["MQ"] = sum((e.local_mapq + e.remote_mapq) // 2 for e in bp_evidence) / len(bp_evidence)
            info["MQX"] = float(max(max(e.local_mapq, e.remote_mapq) for e in bp_evidence))
            info["MQN"] = float(min(min(e.local_mapq, e.remote_mapq) for e in bp_evidence))

        # non-supporting assembled reads: read evidence is never associated with an assembly
        for key in ("ANRP", "ANSR"):
            info[key] = 0
            for i in range(n):
                fmt[i][key] = 0
        for key in ("ANRPQ", "ANSRQ"):
            info[key] = 0.0
            for i in range(n):
                fmt[i][key] = 0.0

        # assembly read counts
        totals = defaultdict(int)
        for i in range(n):
            asr = asrp = basr = basrp = 0
            for e in a_s + ras + cas:
                rp, _, s, _ = e.assembly.counts_at(e.contig_offset, overlap, i)
                asr += s
                asrp += rp
            for e in bas:
                rp, _, s, _ = e.assembly.counts_at(e.contig_offset, overlap, i)
                basr += s
                basrp += rp
            fmt[i]["ASSR"], fmt[i]["ASRP"], fmt[i]["BASSR"], fmt[i]["BASRP"] = asr, asrp, basr, basrp
            totals["ASSR"] += asr
            totals["ASRP"] += asrp
            totals["BASSR"] += basr
            totals["BASRP"] += basrp
        info.update(totals)

        # fragments
        vf_total = bvf_total = 0
        for i in range(n):
            bp_frags = set()
            for e in bp_evidence:
                bp_frags |= e.fragments(i, overlap)
            be_frags = set()
            for e in be_evidence:
                be_frags |= e.fragments(i, overlap)
            be_frags -= bp_frags
            fmt[i]["VF"], fmt[i]["BVF"] = len(bp_frags), len(be_frags)
            vf_total += len(bp_frags)
            bvf_total += len(be_frags)
        info["VF"], info["BVF"] = vf_total, bvf_total

        if self.include_read_names:
            info["BPNAMES"] = sorted({e.read_name for e in sr + ic + dp})
            info["BENAMES"] = sorted({e.read_name for e in sc + um})

        # strand bias
        reads = 0
        strand_reads = 0.0
        for e in support:
            if e.kind in ("DP", "UM"):
                continue
            if e.is_assembly:
                k = e.assembly.read_support_count()
                reads += k
                strand_reads += e.assembly.strand_bias * k
            else:
                reads += 1
                strand_reads += e.strand_bias()
        if reads > 0:
            info["SB"] = strand_reads / reads

        # assembly ids
        assemblies = sorted(a_s + ras + cas + bas, key=lambda e: e.assembly_name)
        if assemblies:
            info["BEID"] = [e.assembly_name for e in assemblies]
            info["BEIDL"] = [e.local_ca_offset for e in assemblies]
            info["BEIDH"] = [
                e.remote_ca_offset if e.kind == "SR" else (e.local_ca_offset if e.kind == "IC" else -1)
                for e in assemblies
            ]

        self._update_position(ann, call, be_evidence, bp_evidence)

        blocks: list[tuple[int, int]] = []
        for e in sr + ic:
            blocks.extend(aligned_blocks(e.record_pos, list(e.record_cigar)))
        for e in dp:
            blocks.extend(aligned_blocks(e.record_pos, list(e.record_cigar)))
        supp_asm = [e for e in a_s + ras + cas if e.supplementary]
        for e in supp_asm:
            blocks.extend(aligned_blocks(e.record_pos, list(e.record_cigar)))
        loc = ann.cigar_bs.local if isinstance(ann.cigar_bs, Breakpoint) else ann.cigar_bs
        info["SC"] = make_support_cigar(blocks, loc)
        asm_blocks: list[tuple[int, int]] = []
        for e in [x for x in ras + cas if x.supplementary]:
            asm_blocks.extend(aligned_blocks(e.record_pos, list(e.record_cigar)))
        info["ASC"] = make_support_cigar(asm_blocks, loc)

        self._filters(ann, call)
        return ann

    def _prorata(
        self, key: str, assemblies: list[Evidence], overlap: int, ann: Annotation, *, use_breakend: bool
    ) -> list[float]:
        prorata = [0.0] * self.n
        total = 0.0
        for e in assemblies:
            ass_qual = e.breakend_qual if use_breakend else e.qual
            breakdown = e.assembly.qual_by_category(e.contig_offset, overlap, self.n)
            bt = sum(breakdown)
            if bt != 0:
                for i in range(self.n):
                    prorata[i] += ass_qual * breakdown[i] / bt
            total += ass_qual
        for i in range(self.n):
            ann.fmt[i][key] = prorata[i]
        ann.info[key] = total
        return prorata

    def _update_position(self, ann: Annotation, call: Call, be_evidence, bp_evidence) -> None:
        if not call.is_breakpoint:
            best = min(be_evidence, key=_by_best_breakend, default=None)
            if best is not None and best.exact:
                ann.bs = ann.cigar_bs = best.bs
                ann.untemplated = best.breakend_seq
                ann.imprecise = False
                ann.homology = ""
            else:
                ann.imprecise = True
            return
        np_ = self.called_positions.pop(call.event, None) if call.event else None
        if np_ is None:
            best = min(bp_evidence, key=_by_best_breakpoint, default=None)
            if best is not None and best.exact:
                nominal = ann.cigar_bs = best.bs.centre_aligned()
                untemplated = best.untemplated
                homo = best.homology_sequence()
                exact = True
            else:
                nominal, untemplated, homo, exact = call.bs, "", ann.homology, False
            if call.event:
                same_dir = nominal.local.direction == nominal.remote.direction
                self.called_positions[call.event] = (
                    nominal.remote_breakpoint(),
                    reverse_complement(untemplated) if same_dir else untemplated,
                    reverse_complement(homo) if same_dir else homo,
                    exact,
                )
            np_ = (nominal, untemplated, homo, exact)
        ann.bs, ann.untemplated, ann.homology, exact = np_
        ann.imprecise = not exact

    def _filters(self, ann: Annotation, call: Call) -> None:  # noqa: C901, PLR0912
        cfg = self.config
        info = ann.info
        f = ann.filters
        if call.is_breakpoint:
            bp = ann.bs
            size = call_event_size(bp, ann.untemplated)
            if size is not None and size < cfg.min_size:
                f.append("SMALL_EVENT")
            if bp.could_be_reference_allele(is_precise=not ann.imprecise) and not ann.untemplated:
                f.append("REF")
            if ann.qual < cfg.min_score:
                f.append("INSUFFICIENT_SUPPORT")
            if info["VF"] < cfg.min_reads:
                f.append("SINGLE_SUPPORT")
            asm = info["AS"] + info["RAS"]
            if not cfg.call_unassembled_breakpoints and asm == 0:
                f.append("NO_ASSEMBLY")
            elif cfg.include_single_assembly_filter and (info["AS"] == 0 or info["RAS"] == 0):
                f.append("SINGLE_ASSEMBLY")
            elif not cfg.assembly_evidence_only and asm + info["CAS"] > 0 and info["RP"] + info["SR"] + info["IC"] == 0:
                f.append("ASSEMBLY_ONLY")
            if ann.qual < cfg.breakpoint_low_quality:
                f.append("LOW_QUAL")
        else:
            if not cfg.call_unassembled_breakends and info["BA"] == 0:
                f.append("NO_ASSEMBLY")
            if info["BQ"] < cfg.min_score:
                f.append("INSUFFICIENT_SUPPORT")
            if info["BVF"] < cfg.min_reads:
                f.append("SINGLE_SUPPORT")
            if ann.qual < cfg.breakend_low_quality:
                f.append("LOW_QUAL")
            asm_support = info["BASSR"] + info["BASRP"]
            direct = info["BSC"] + info["BUM"]
            if (
                asm_support + direct > 0
                and abs((asm_support - direct) / (asm_support + direct)) > cfg.breakend_max_assembly_support_bias
            ):
                f.append("ASSEMBLY_BIAS")
            if info["BSC"] == 0 and cfg.require_split_read:
                f.append("NO_SR")
            if info["BUM"] == 0 and cfg.require_read_pair:
                f.append("NO_RP")
        # de-duplicate, keep order
        seen = set()
        ann.filters = [x for x in f if not (x in seen or seen.add(x))]


# ---------------------------------------------------------------------------------------------- post annotation
def annotate_reference_coverage(ann: Annotation, scans: list[SampleScan]) -> None:
    loc = ann.bs.local if isinstance(ann.bs, Breakpoint) else ann.bs
    offset = 0 if loc.direction == FWD else -1
    positions = range(loc.start + offset, loc.end + 1 + offset)
    ref_total = pair_total = 0
    for f in ann.fmt:
        f["REF"] = f["REFPAIR"] = 0
    for scan in scans:
        reads, pairs = scan.ref_counts(loc.tid, positions)
        f = ann.fmt[scan.category]
        f["REF"] += reads
        f["REFPAIR"] += pairs
        ref_total += reads
        pair_total += pairs
    ann.info["REF"], ann.info["REFPAIR"] = ref_total, pair_total


def _anchor_sequence(ref: ReferenceCache, be: Breakend, length: int) -> str:
    if be.direction == FWD:
        a_end = be.start
        a_start = a_end - length + 1
    else:
        a_start = be.start
        a_end = a_start + length - 1
    contig_len = ref.length(be.tid)
    if max(1, a_start) > min(contig_len, a_end):
        return "N" * max(0, a_end - a_start + 1)
    seq = ref.fetch(be.tid, a_start, a_end)
    if be.direction == BWD:
        seq = reverse_complement(seq)
    return seq


def _sw_matrix():
    matrix = _SW_MATRIX_CACHE.get("matrix")
    if matrix is None:
        matrix = _SW_MATRIX_CACHE["matrix"] = parasail.matrix_create("ACGTN", 1, -4)
    return matrix


def inexact_homology(ref: ReferenceCache, bp: Breakpoint, inserted: str, config: Config) -> tuple[int, int]:
    sw_matrix = _sw_matrix()
    bp = bp.nominal_position()
    if bp.local.direction == BWD:
        inserted = reverse_complement(inserted)
    seq_len = config.max_breakend_homology_length
    ref_len = config.max_breakend_homology_length + len(inserted) + config.breakend_homology_alignment_margin
    size = bp.event_size()
    if size is not None:
        seq_len = min(seq_len, size)
        ref_len = min(ref_len, size)
    if seq_len <= 0 or ref_len <= 0:
        return 0, 0
    local_seq = _anchor_sequence(ref, bp.local, ref_len)
    local_bs_seq = _anchor_sequence(ref, bp.local, seq_len)
    local_ref = _anchor_sequence(ref, bp.local.advance(ref_len), ref_len)
    remote_seq = reverse_complement(_anchor_sequence(ref, bp.remote, ref_len))
    remote_bs_seq = reverse_complement(_anchor_sequence(ref, bp.remote, seq_len))
    remote_ref = reverse_complement(_anchor_sequence(ref, bp.remote.advance(ref_len), ref_len))
    breakend = local_bs_seq + inserted + remote_bs_seq
    local = local_seq + local_ref
    remote = remote_ref + remote_seq
    local_hom = remote_hom = 0
    if breakend:
        if local:
            r = parasail.sw_trace_striped_16(breakend, local, 6, 1, sw_matrix)
            start_clip, end_clip = r.cigar.beg_query, len(breakend) - 1 - r.end_query
            remote_hom = max(0, len(remote_bs_seq) - end_clip)
            if start_clip > 0:
                remote_hom = 0
        if remote:
            rb, rr = reverse_complement(breakend), reverse_complement(remote)
            r = parasail.sw_trace_striped_16(rb, rr, 6, 1, sw_matrix)
            start_clip, end_clip = r.cigar.beg_query, len(rb) - 1 - r.end_query
            local_hom = max(0, len(local_bs_seq) - end_clip)
            if start_clip > 0:
                local_hom = 0
    return local_hom, remote_hom


def call_event_size(bp: Breakpoint, untemplated: str) -> int | None:
    """GRIDSS VariantContextDirectedBreakpoint.getEventSize: indel/dup size including inserted bases."""
    low, high = (bp.local, bp.remote) if bp.is_low() else (bp.remote, bp.local)
    if low.tid != high.tid or low.direction == high.direction:
        return None
    adjustment = 1 if (low.direction == BWD and high.direction == FWD) else -1
    return high.nominal - low.nominal + len(untemplated) + adjustment


def annotate_allele_fraction(ann: Annotation, rp_exclusion_threshold: int | None) -> None:
    ignore_rp = False
    if isinstance(ann.bs, Breakpoint):
        size = ann.bs.event_size()
        if size is not None and rp_exclusion_threshold is not None and size < rp_exclusion_threshold:
            ignore_rp = True
    for f in ann.fmt:
        var = f["VF"] if isinstance(ann.bs, Breakpoint) else f["BVF"]
        ref = f["REF"] + (0 if ignore_rp else f["REFPAIR"])
        total = ref + var
        f["AF"] = var / total if total else 0.0


# ---------------------------------------------------------------------------------------------- output
INT_INFO = {
    "AS",
    "RAS",
    "CAS",
    "BA",
    "SR",
    "IC",
    "RP",
    "BSC",
    "BUM",
    "ASSR",
    "ASRP",
    "BASSR",
    "BASRP",
    "VF",
    "BVF",
    "REF",
    "REFPAIR",
    "ANRP",
    "ANSR",
}


def input_label(path: str, reference: str) -> str:
    """GRIDSS category label of an input: its read group sample name when unique, else the file name."""
    with pysam.AlignmentFile(path, reference_filename=reference) as bam:
        samples = {rg.get("SM") for rg in bam.header.to_dict().get("RG", [])}
    if len(samples) == 1 and (sm := samples.pop()):
        return sm
    return os.path.basename(path)


def sample_categories(template: pysam.VariantHeader, inputs: list[str], reference: str) -> tuple[list[str], list[int]]:
    """(sample columns, category of each input). Inputs sharing a label are one sample, as in GRIDSS.

    The columns are named as in the candidate VCF when it has one sample per category (IdentifyVariants
    ``SAMPLE_NAMES``), else by the labels.
    """
    labels = [input_label(path, reference) for path in inputs]
    columns = list(dict.fromkeys(labels))
    categories = [columns.index(label) for label in labels]
    if len(template.samples) == len(columns):
        columns = list(template.samples)
    return columns, categories


def build_header(template: pysam.VariantHeader, samples: list[str]) -> pysam.VariantHeader:
    header = pysam.VariantHeader()
    for rec in template.records:
        if rec.type in {"CONTIG", "GENERIC"}:
            header.add_record(rec)
    lines = resources.files("ugbio_sv").joinpath("gridss_header.txt").read_text().splitlines()
    for line in lines:
        if line.startswith("##FILTER=<ID=PASS"):
            continue
        header.add_line(line)
    header.add_line("##source=ugbio_sv sv_annotate")
    for name in samples:
        header.add_sample(name)
    return header


def _fmt_float(x: float) -> float:
    return float(round(x, 2)) if isinstance(x, float) else x


def write_record(  # noqa: C901, PLR0912
    out: pysam.VariantFile, names: list[str], ref: ReferenceCache, ann: Annotation
) -> None:
    call = ann.call
    bs = ann.bs
    loc = bs.local if isinstance(bs, Breakpoint) else bs
    chrom = names[loc.tid]
    pos = loc.nominal
    ref_base = ref.base(loc.tid, pos)
    if ref_base not in "ACGTN":
        ref_base = "N"
    ins = ann.untemplated
    if isinstance(bs, Breakpoint):
        bracket = "]" if bs.remote.direction == FWD else "["
        target = f"{names[bs.remote.tid]}:{bs.remote.nominal}"
        alt = (
            f"{ref_base}{ins}{bracket}{target}{bracket}"
            if loc.direction == FWD
            else f"{bracket}{target}{bracket}{ins}{ref_base}"
        )
    else:
        alt = f"{ref_base}{ins}." if loc.direction == FWD else f".{ins}{ref_base}"
    rec = out.new_record(contig=chrom, start=pos - 1, alleles=(ref_base, alt), id=call.id, qual=round(ann.qual, 2))
    info = rec.info
    src = call.record.info
    if call.event:
        info["EVENT"] = call.event
    if call.mate_id:
        info["MATEID"] = call.mate_id
    info["SVTYPE"] = "BND"
    if loc.end != loc.start:
        info["CIPOS"] = (loc.start - pos, loc.end - pos)
    if isinstance(bs, Breakpoint) and bs.remote.end != bs.remote.start:
        info["CIRPOS"] = (bs.remote.start - bs.remote.nominal, bs.remote.end - bs.remote.nominal)
    if ann.imprecise:
        info["IMPRECISE"] = True
    if ann.homology:
        info["HOMSEQ"] = ann.homology
        info["HOMLEN"] = len(ann.homology)
    for key, value in ann.info.items():
        if isinstance(value, list):
            info[key] = value
        elif key in INT_INFO:
            info[key] = int(value)
        elif key == "SB":
            info[key] = float(value)
        else:
            info[key] = (
                _fmt_float(float(value)) if isinstance(value, (int, float)) and not isinstance(value, bool) else value
            )
    for k in ("INSRM", "INSRMP", "INSRMRC", "INSRMRO", "INSRMRT", "BEALN"):
        if k in src:
            info[k] = src[k]
    for i, sample in enumerate(rec.samples.values()):
        sample["GT"] = (None,)
        for key in sorted(ann.fmt[i]):
            v = ann.fmt[i][key]
            sample[key] = int(v) if key in INT_INFO else (round(float(v), 3) if key == "AF" else _fmt_float(float(v)))
    for flt in ann.filters:
        rec.filter.add(flt)
    if not ann.filters:
        rec.filter.add("PASS")
    out.write(rec)


# ---------------------------------------------------------------------------------------------- main
def run(args: argparse.Namespace) -> None:  # noqa: C901, PLR0912, PLR0915
    fasta = pysam.FastaFile(args.reference)
    ref = ReferenceCache(fasta)
    names = list(fasta.references)
    tid_of = {n: i for i, n in enumerate(names)}
    n_contigs = len(names)
    config = Config(
        breakpoint_low_quality=args.breakpoint_low_quality,
        breakend_low_quality=args.breakend_low_quality,
        required_read_and_assembly_breakpoint_overlap=args.required_read_and_assembly_breakpoint_overlap,
        min_mapq=args.min_mapq,
        assembly_evidence_only=args.assembly_evidence_only,
    )
    regions = IntervalSet.from_bed(args.regions, tid_of, n_contigs) if args.regions else None
    blacklist = IntervalSet.from_bed(args.blacklist, tid_of, n_contigs)
    inputs = args.input
    metrics_files = args.metrics or []
    if metrics_files and len(metrics_files) != len(inputs):
        raise ValueError("--metrics must be given once per --input")
    sample_metrics: list[LibraryMetrics | None] = []
    for i in range(len(inputs)):
        if metrics_files:
            mf = metrics_files[i]
            sample_metrics.append(
                LibraryMetrics.from_json(mf) if mf.endswith(".json") else LibraryMetrics.from_gridss_working_dir(mf)
            )
        else:
            sample_metrics.append(None)

    with pysam.VariantFile(args.input_vcf) as template:
        columns, categories = sample_categories(template.header, inputs, args.reference)
        header = build_header(template.header, columns)
    concordances = [PairConcordance(m) if m is not None and m.read_pairs else None for m in sample_metrics]
    max_fragment = max((c.max_concordant_fragment_size for c in concordances if c is not None), default=0)
    pad = config.breakend_margin + READ_WINDOW_PAD + max_fragment
    calls = load_calls(args.input_vcf, tid_of, regions, args.min_candidate_qual, context=2 * pad if regions else 0)
    logger.info("%d candidate calls (%d owned)", len(calls), sum(c.owned for c in calls))
    windows = call_windows(calls, pad, n_contigs)

    # assembly evidence
    asm_factory = EvidenceFactory(config, ref, tid_of, blacklist, category=0, scoring=None, is_assembly_source=True)
    asm_scan = scan_file(
        args.assembly,
        args.reference,
        windows,
        asm_factory,
        names,
        collect_coverage=False,
        metrics=None,
        threads=args.threads,
    )
    evidence: list[Evidence] = list(asm_scan.evidence.values())
    logger.info("%d assembly evidence", len(evidence))

    scans: list[SampleScan] = []
    for i, path in enumerate(inputs):
        metrics = sample_metrics[i]
        collected = None
        if metrics is None:
            collected = LibraryMetrics()
            # first pass: collect library metrics from the reads around the calls
            scan_file(
                path,
                args.reference,
                windows,
                _NullFactory(config),
                names,
                collect_coverage=False,
                metrics=collected,
                threads=args.threads,
            )
            collected.finalise()
            metrics = collected
        concordance = (
            concordances[i] if concordances[i] is not None or not metrics.read_pairs else PairConcordance(metrics)
        )
        sample_blacklist = blacklist
        if metrics_files and not metrics_files[i].endswith(".json"):
            # GRIDSS merges the per-input coverage blacklist (CollectGridssMetrics) into the blacklist
            sample_blacklist = blacklist.union(
                IntervalSet.from_bed(_existing(metrics_files[i] + ".coverage.blacklist.bed"), tid_of, n_contigs)
            )
        elif metrics.coverage_blacklist:
            sample_blacklist = blacklist.union(
                IntervalSet.from_intervals(
                    {
                        tid_of[c]: [tuple(iv) for iv in ivs]
                        for c, ivs in metrics.coverage_blacklist.items()
                        if c in tid_of
                    },
                    n_contigs,
                )
            )
        factory = EvidenceFactory(
            config,
            ref,
            tid_of,
            sample_blacklist,
            category=categories[i],
            scoring=ScoringModel(metrics),
            concordance=concordance,
            min_expected_anchor_bases=metrics.max_read_length - metrics.max_soft_clip_length,
        )
        scan = scan_file(
            path,
            args.reference,
            windows,
            factory,
            names,
            collect_coverage=True,
            metrics=None,
            threads=args.threads,
            collect_evidence=not config.assembly_evidence_only,
        )
        logger.info("%s: %d read evidence", path, len(scan.evidence))
        evidence.extend(scan.evidence.values())
        scan.category = categories[i]
        scans.append(scan)

    allocate(calls, evidence, config)

    rp_threshold = None
    pe = [c for c in concordances if c is not None and not c.use_flag]
    if pe:
        # AlleleFractionAnnotator: REFPAIR is ignored for events smaller than maxFS + (maxFS - minFS)
        max_fs = max(c.max_concordant_fragment_size for c in pe)
        min_fs = min(c.min_concordant_fragment_size for c in pe)
        rp_threshold = max_fs + (max_fs - min_fs)

    builder = CallBuilder(config, len(columns), ref, include_read_names=args.include_read_names)
    annotations = []
    for call in sorted(
        (c for c in calls if c.owned),
        key=lambda c: (c.bs.local.sort_key() if c.is_breakpoint else c.bs.sort_key(), c.order),
    ):
        ann = builder.build(call)
        annotate_reference_coverage(ann, scans)
        if isinstance(ann.bs, Breakpoint) and not ann.imprecise:
            lh, rh = inexact_homology(ref, ann.bs, ann.untemplated, config)
            ann.info["IHOMPOS"] = [-lh, rh] if ann.bs.local.direction == FWD else [-rh, lh]
        annotate_allele_fraction(ann, rp_threshold)
        annotations.append(ann)
    for scan in scans:
        scan.close()

    annotations.sort(
        key=lambda a: (
            (a.bs.local if isinstance(a.bs, Breakpoint) else a.bs).tid,
            (a.bs.local if isinstance(a.bs, Breakpoint) else a.bs).nominal,
            a.call.order,
        )
    )
    with pysam.VariantFile(args.output_vcf, "w", header=header) as out:
        for ann in annotations:
            write_record(out, names, ref, ann)
    logger.info("wrote %d records to %s", len(annotations), args.output_vcf)


def _existing(path: str) -> str | None:
    return path if os.path.exists(path) else None


class _NullFactory(EvidenceFactory):
    """Metrics-only pass: no evidence."""

    def __init__(self, config):
        self.config = config
        self.concordance = None

    def accept_record(self, record) -> bool:
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="sv_annotate", description=__doc__.split("\n\n")[0])
    p.add_argument("--input_vcf", required=True, help="Candidate SV calls (GRIDSS IdentifyVariants VCF)")
    p.add_argument("--assembly", required=True, help="Assembly BAM with rematched read support tags")
    p.add_argument(
        "--input", required=True, action="append", help="Sample CRAM/BAM, in VCF sample order (tumor first). Repeatable"
    )
    p.add_argument("--reference", required=True, help="Reference FASTA (indexed)")
    p.add_argument("--output_vcf", required=True)
    p.add_argument(
        "--metrics", action="append", help="Per-input metrics JSON (sv_collect_metrics) or GRIDSS metrics prefix"
    )
    p.add_argument("--regions", help="BED of the shard; events are owned by the shard containing their lowest breakend")
    p.add_argument("--blacklist", help="BED of regions to ignore evidence from")
    p.add_argument(
        "--min_candidate_qual", type=float, default=None, help="Skip candidates with QUAL <= this (prefilter)"
    )
    p.add_argument("--breakpoint_low_quality", type=float, default=120.0)
    p.add_argument("--breakend_low_quality", type=float, default=120.0)
    p.add_argument("--required_read_and_assembly_breakpoint_overlap", type=int, default=5)
    p.add_argument("--min_mapq", type=int, default=20)
    p.add_argument("--threads", type=int, default=1, help="htslib decompression threads (per process)")
    p.add_argument(
        "--processes",
        type=int,
        default=1,
        help="annotate genome chunks in this many processes (ignored with --regions)",
    )
    p.add_argument(
        "--assembly_evidence_only",
        action="store_true",
        help="Experimental: no direct read evidence (split reads, soft clips, indels, read pairs); support comes only "
        "from the assemblies and the reads rematched to them. The reads are still scanned for REF/REFPAIR",
    )
    p.add_argument("--include_read_names", action="store_true", help="Write BPNAMES/BENAMES (debugging)")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------------- parallel
def chunk_regions(keys: list[tuple[int, int]], lengths: list[int], n_chunks: int) -> list[list[tuple[int, int, int]]]:
    """Split the genome into up to ``n_chunks`` contiguous chunks with about the same number of owner positions.

    Returns per chunk a list of 1-based inclusive (tid, start, end) intervals. The chunks partition every contig, so
    each event is owned by exactly one chunk.
    """
    keys = sorted(keys)
    n_chunks = max(1, min(n_chunks, len(keys)))
    bounds = sorted({keys[(i * len(keys)) // n_chunks] for i in range(1, n_chunks)} - {(0, 1)})
    edges = [(0, 1), *bounds, (len(lengths), 1)]
    chunks = []
    for (ta, pa), (tb, pb) in zip(edges, edges[1:], strict=False):
        intervals = []
        for tid in range(ta, min(tb, len(lengths) - 1) + 1):
            start = pa if tid == ta else 1
            end = pb - 1 if tid == tb else lengths[tid]
            if start <= end:
                intervals.append((tid, start, end))
        chunks.append(intervals)
    return chunks


def _run_chunk(args: argparse.Namespace) -> str:
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(name)s %(message)s"
    )
    run(args)
    return args.output_vcf


def run_parallel(args: argparse.Namespace) -> None:
    """Annotate genome chunks in ``args.processes`` worker processes and merge them into ``args.output_vcf``.

    Every chunk loads the calls whose event it owns (``--regions`` semantics) and scans the reads around them, so the
    records are the same as from a single process run, provided ``--metrics`` are given (otherwise each chunk
    estimates the library metrics from its own reads).
    """
    import tempfile  # noqa: PLC0415
    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415
    from multiprocessing import get_context  # noqa: PLC0415

    if not args.metrics:
        logger.warning("--processes without --metrics: library metrics are estimated per chunk")
    with pysam.FastaFile(args.reference) as fasta:
        names, lengths = list(fasta.references), list(fasta.lengths)
    tid_of = {n: i for i, n in enumerate(names)}
    calls = load_calls(args.input_vcf, tid_of, None, args.min_candidate_qual)
    by_id = {c.id: c for c in calls}
    order = {c.id: c.order for c in calls}
    chunks = chunk_regions([owner_position(c, by_id) for c in calls], lengths, CHUNKS_PER_PROCESS * args.processes)
    logger.info("%d calls in %d chunks over %d processes", len(calls), len(chunks), args.processes)
    with tempfile.TemporaryDirectory(
        prefix="sv_annotate.", dir=os.path.dirname(os.path.abspath(args.output_vcf))
    ) as tmp:
        jobs = []
        for i, intervals in enumerate(chunks):
            bed = os.path.join(tmp, f"chunk{i}.bed")
            with open(bed, "w") as fh:
                for tid, start, end in intervals:
                    fh.write(f"{names[tid]}\t{start - 1}\t{end}\n")
            jobs.append(
                argparse.Namespace(
                    **{**vars(args), "regions": bed, "output_vcf": os.path.join(tmp, f"chunk{i}.vcf"), "processes": 1}
                )
            )
        with ProcessPoolExecutor(max_workers=args.processes, mp_context=get_context("spawn")) as pool:
            outputs = list(pool.map(_run_chunk, jobs))
        _merge_chunks(outputs, args.output_vcf, tid_of, order)


def _merge_chunks(outputs: list[str], output_vcf: str, tid_of: dict[str, int], order: dict[str, int]) -> None:
    header: list[str] = []
    body: list[tuple[tuple[int, int, int], str]] = []
    for i, path in enumerate(outputs):
        with pysam.BGZFile(path) if path.endswith(".gz") else open(path) as fh:
            for line in fh:
                if isinstance(line, bytes):
                    line = line.decode()  # noqa: PLW2901
                if line.startswith("#"):
                    if i == 0:
                        header.append(line)
                    continue
                chrom, pos, rid, _ = line.split("\t", 3)
                body.append(((tid_of[chrom], int(pos), order.get(rid, -1)), line))
    body.sort(key=lambda kv: kv[0])
    text = "".join(header) + "".join(line for _, line in body)
    if output_vcf.endswith(".gz"):
        with pysam.BGZFile(output_vcf, "wb") as out:
            out.write(text.encode())
    else:
        with open(output_vcf, "w") as out:
            out.write(text)
    logger.info("merged %d records from %d chunks into %s", len(body), len(outputs), output_vcf)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(name)s %(message)s"
    )
    if args.processes > 1 and not args.regions:
        run_parallel(args)
    else:
        run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
