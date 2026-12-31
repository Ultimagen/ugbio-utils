"""Annotate candidate SV calls with assembly support (replacement for GRIDSS AnnotateVariants).

For every candidate breakpoint/breakend (GRIDSS IdentifyVariants VCF) this:

1. collects evidence from the assembly contigs near the calls. The support of a contig comes from the reads that
   the read-to-haplotype rematching step aligned to it (read support tags); the sample reads are not evidence,
2. assigns each piece of evidence to the single best overlapping call (highest candidate QUAL),
3. rebuilds the record: QUAL, per-sample assembly support and quality, fragment counts (VF/BVF), assembly ids
   (BEID), call position / inserted sequence / homology from the best evidence, strand bias, support CIGAR and
   GRIDSS filters,
4. adds inexact homology (IHOMPOS),
5. shares support between the two breakends of a breakpoint: per sample, both take the side with the higher
   FORMAT QUAL (GRIDSS supports the other side with split reads),
6. adds the fragments at the break that do not support the call (REF: reads across it, REFPAIR: pairs whose mates
   are on both sides of it) and computes the allele fraction (AF) from the fragment depth.

The output keeps the subset of the GRIDSS VCF schema that the downstream linking (sv_link), GRIPSS and
format conversion steps read. There is no direct read support, so the GRIDSS read fields (SR, IC, RP, BSC) are not
written; GRIPSS reads a missing field as 0.
With ``--processes``, the events are split into genome chunks by their lowest breakend; both sides of a breakpoint are
always annotated together. The main process reads the candidate VCF once and sends each chunk its calls; a chunk has
about MAX_CALLS_PER_CHUNK of them at most, which limits the memory of a worker process.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import functools
import itertools
import logging
import math
import os
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import parasail
import pysam
from Bio.Seq import reverse_complement
from ugbio_sv.breakpoints import info_first
from ugbio_sv.calls import Call, CallIndex, parse_breakend
from ugbio_sv.evidence import Config, Evidence, EvidenceFactory, ReferenceCache
from ugbio_sv.geometry import (
    BWD,
    FWD,
    REFPAIR_MAX_GAP,
    Breakend,
    Breakpoint,
    aligned_blocks,
)

CHUNKS_PER_PROCESS = 4  # more with over MAX_CALLS_PER_CHUNK calls per chunk, fewer with very few calls
MAX_CALLS_PER_CHUNK = 5000
logger = logging.getLogger("sv_annotate")

READ_WINDOW_PAD = 50
# a pair spanning a break is found from its left read, up to refpair_max_gap + this many bases before the break: the
# margin is for calls whose position moves after the windows are set
PAIR_PAD_MARGIN = 1000
TWO_BASE_BREAK_WIDTH = 2


# ---------------------------------------------------------------------------------------------- intervals
class IntervalSet:
    """Merged 1-based closed intervals per contig (tid)."""

    def __init__(self, raw: dict[int, list[tuple[int, int]]] | None = None):
        self._intervals: dict[int, tuple[list[int], list[int]]] = {}
        for tid, ivs in (raw or {}).items():
            starts, ends = [], []
            for a, b in sorted(ivs):
                if starts and a <= ends[-1] + 1:
                    ends[-1] = max(ends[-1], b)
                else:
                    starts.append(a)
                    ends.append(b)
            self._intervals[tid] = (starts, ends)

    @staticmethod
    def from_bed(path: str, tid_of: dict[str, int]) -> IntervalSet:
        """The regions of a BED file (0-based half-open, converted to 1-based closed) on contigs of the reference."""
        raw: dict[int, list[tuple[int, int]]] = defaultdict(list)
        with open(path) as fh:
            for line in fh:
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                f = line.split("\t")
                if (tid := tid_of.get(f[0])) is not None:
                    raw[tid].append((int(f[1]) + 1, int(f[2])))
        return IntervalSet(raw)

    def overlaps(self, tid: int, start: int, end: int) -> bool:
        starts, ends = self._intervals.get(tid, ([], []))
        i = bisect.bisect_right(starts, end) - 1
        return i >= 0 and ends[i] >= start

    def find(self, tid: int, first: int, last: int) -> tuple[int, int] | None:
        """The interval that contains ``first``..``last``."""
        starts, ends = self._intervals.get(tid, ([], []))
        i = bisect.bisect_right(starts, first) - 1
        return (starts[i], ends[i]) if i >= 0 and last <= ends[i] else None

    def at(self, positions: Iterable[tuple[int, int]]) -> IntervalSet:
        """The intervals that contain any of the (tid, position) pairs."""
        raw: dict[int, set[tuple[int, int]]] = defaultdict(set)
        for tid, pos in positions:
            if (interval := self.find(tid, pos, pos)) is not None:
                raw[tid].add(interval)
        return IntervalSet({tid: list(intervals) for tid, intervals in raw.items()})

    def items(self) -> list[tuple[int, list[tuple[int, int]]]]:
        """(tid, intervals) in contig order."""
        return [(tid, list(zip(*self._intervals[tid], strict=True))) for tid in sorted(self._intervals)]


# ---------------------------------------------------------------------------------------------- calls
def load_calls(vcf_path: str, tid_of: dict[str, int]) -> list[Call]:
    """Load the candidate calls, without the breakpoints whose mate is missing (the linker drops these anyway)."""
    calls: list[Call] = []
    with pysam.VariantFile(vcf_path) as vcf:
        for i, rec in enumerate(vcf):
            bs = parse_breakend(rec, tid_of)
            if bs is None:
                continue
            calls.append(
                Call(
                    id=rec.id,
                    mate_id=info_first(rec, "MATEID"),
                    event=info_first(rec, "EVENT"),
                    score=rec.qual or 0.0,
                    bs=bs,
                    homology=info_first(rec, "HOMSEQ") or "",
                    order=i,
                )
            )
    ids = {c.id for c in calls}
    return [c for c in calls if not c.is_breakpoint or c.mate_id in ids]


# ---------------------------------------------------------------------------------------------- reading
def _spans(rows: list[tuple[int, int, str]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Intervals ``start <= p < end`` with their fragment names: the starts and ends as arrays, to find the ones at a
    break fast."""
    starts = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
    ends = np.fromiter((r[1] for r in rows), dtype=np.int64, count=len(rows))
    return starts, ends, [r[2] for r in rows]


def _overlapping(spans: tuple, first: int, last: int) -> list[tuple[int, int, str]]:
    """The intervals (start, end, name) that contain a position of ``first``..``last``."""
    starts, ends, names = spans
    idx = np.nonzero((starts <= last) & (ends > first))[0]
    return list(zip(starts[idx].tolist(), ends[idx].tolist(), [names[i] for i in idx], strict=True))


class SampleCoverage:
    """The reads and read pairs of one sample file over the call windows: per window the start, end and name of each
    mapped non-duplicate record, and of the gap between the mates of each pair with both mates on the contig.

    Only the last window is kept in memory: ask for the spans in position order, so that each window is read once."""

    def __init__(
        self,
        path: str,
        reference: str,
        names: list[str],
        windows: IntervalSet,
        *,
        category: int,
        filter_duplicates: bool = True,
        refpair_max_gap: int = REFPAIR_MAX_GAP,
    ):
        self.category = category  # sample column
        self._names = names
        self._windows = windows
        self._filter_duplicates = filter_duplicates
        self._refpair_max_gap = refpair_max_gap
        self._current: tuple | None = None  # the last window: (tid, start, end, reads, pairs)
        self._bam = pysam.AlignmentFile(path, reference_filename=reference)
        check_contig_order(path, self._bam.references, names)

    def _window(self, tid: int, first: int, last: int, fetch_start: int) -> tuple:
        """One window ``first``..``last`` read from ``fetch_start``: the reads (start, end, name) and the pairs (gap
        start, gap end, name). Every mapped non-duplicate record counts, secondary and supplementary too; a pair
        counts once, from its left read, when it looks normal: the left read is forward and the right one reverse, with
        a gap of at most ``refpair_max_gap``."""
        reads, pairs = [], []
        for read in self._bam.fetch(self._names[tid], fetch_start, last):
            if read.is_unmapped or (self._filter_duplicates and read.is_duplicate):
                continue
            rs, re_, name = read.reference_start + 1, read.reference_end, read.query_name
            reads.append((rs, re_, name))  # the read is across the break after p when rs <= p < re_
            if read.is_paired and not read.mate_is_unmapped and read.next_reference_id == read.reference_id:
                mate = read.next_reference_start + 1
                forward_reverse = not read.is_reverse and read.mate_is_reverse
                if forward_reverse and re_ < mate <= re_ + self._refpair_max_gap:
                    pairs.append((re_, mate, name))
        return (tid, first, last, _spans(reads), _spans(pairs))

    def _find_window(self, tid: int, first: int, last: int) -> tuple:
        """The window that contains positions ``first``..``last``, read from the file unless it is the last one."""
        window = self._windows.find(tid, first, last)
        if window is None:  # a span outside the windows (e.g. a call whose CI grew after the position update)
            # pairs spanning the window start before it
            return self._window(tid, first, last, max(0, first - 1 - self._refpair_max_gap - PAIR_PAD_MARGIN))
        if self._current is None or self._current[:3] != (tid, *window):
            self._current = None  # release it before the next one is read
            self._current = self._window(tid, *window, window[0] - 1)
        return self._current

    def spans(self, tid: int, first: int, last: int) -> tuple[list, list]:
        """The reads and pairs of the window around ``first``..``last`` that overlap it."""
        _, _, _, reads, pairs = self._find_window(tid, first, last)
        return _overlapping(reads, first, last), _overlapping(pairs, first, last)

    def close(self) -> None:
        self._bam.close()


def call_windows(calls: list[Call], pad: int) -> IntervalSet:
    """The regions ``pad`` bases around the local breakend of each call, merged."""
    raw: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for c in calls:
        loc = c.bs.local
        raw[loc.tid].append((max(1, loc.start - pad), loc.end + pad))
    return IntervalSet(raw)


def check_contig_order(path: str, bam_contigs: tuple[str, ...], names: list[str]) -> None:
    """Evidence keeps the BAM/CRAM reference ids, so contig ``i`` of the file must be contig ``i`` of the FASTA."""
    for i, contig in enumerate(bam_contigs):
        expected = names[i] if i < len(names) else None
        if contig != expected:
            raise ValueError(
                f"{path}: contig {i} is {contig!r} in the header but {expected!r} in the reference; "
                "the BAM/CRAM must be aligned to the --reference FASTA (same contigs in the same order)"
            )


def read_assembly_evidence(
    path: str, reference: str, windows: IntervalSet, names: list[str], factory: EvidenceFactory
) -> list[Evidence]:
    """The evidence of the assembly contigs in ``windows`` (each once, in file order)."""
    evidence: dict[str, Evidence] = {}
    with pysam.AlignmentFile(path, reference_filename=reference) as bam:
        check_contig_order(path, bam.references, names)
        for tid, intervals in windows.items():
            for start, end in intervals:
                for read in bam.fetch(names[tid], start - 1, end):
                    if not factory.accept_record(read):
                        continue
                    for ev in factory.evidence_for(read):
                        evidence.setdefault(ev.eid, ev)
    return list(evidence.values())


# ---------------------------------------------------------------------------------------------- allocation
def _java_string_hash(s: str) -> int:
    """java.lang.String.hashCode() as an unsigned 32-bit int."""
    h = 0
    for ch in s:
        h = (31 * h + ord(ch)) & 0xFFFFFFFF
    return h


def allocate_to_high_breakend(ev: Evidence) -> bool:
    """For evidence that overlaps both breakends of a call: whether it goes to the high breakend. The choice is random
    but repeatable (the parity of the read name hash, as GRIDSS), flipped for supplementary alignments and for the high
    side of an indel, so the two pieces of one contig go to different sides."""
    flip = ev.supplementary
    if ev.kind == "IC":
        flip ^= ev.indel_is_high
    allocate_low = bin(_java_string_hash(ev.read_name)).count("1") % 2 == 1
    return allocate_low ^ flip


def allocate(calls: list[Call], evidence: list[Evidence], config: Config) -> None:
    """Breakpoint evidence to the best overlapping breakpoint call, breakend evidence to the best breakend call."""
    by_id = {c.id: c for c in calls}
    bp_index = CallIndex([c for c in calls if c.is_breakpoint])
    be_index = CallIndex([c for c in calls if not c.is_breakpoint])
    for ev in evidence:
        bs = config.with_margin(ev.bs)
        if not ev.is_breakpoint:
            best = be_index.best_overlapping(bs)
            if best is not None:
                best.support.append(ev)
            continue
        best = bp_index.best_overlapping(bs)
        if best is None:
            continue
        mate = by_id.get(best.mate_id)
        if mate is not None and mate.bs.overlaps(bs) and allocate_to_high_breakend(ev):
            mate.support.append(ev)
        else:
            best.support.append(ev)


# ---------------------------------------------------------------------------------------------- record building
class Annotation:
    """The rebuilt call: position, alleles, INFO and per-sample FORMAT values, filters."""

    def __init__(self, call: Call, n_samples: int):
        self.call = call
        self.bs: Breakend | Breakpoint = call.bs
        self.untemplated = ""
        self.homology = call.homology
        self.imprecise = False  # set by CallBuilder._update_position
        self.cigar_bs: Breakend | Breakpoint = call.bs
        self.qual = 0.0
        self.info: dict[str, object] = {}
        self.fmt: list[dict[str, object]] = [{} for _ in range(n_samples)]
        self.filters: list[str] = []
        self.support_names: list[set[str]] = [set() for _ in range(n_samples)]  # the VF/BVF fragments per sample


def _by_best_breakpoint(e: Evidence):
    return (-e.qual, len(e.untemplated), e.eid)


def _by_best_breakend(e: Evidence):
    return (-e.qual, -len(e.breakend_seq), e.eid)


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


# breakpoint support copied from the stronger breakend to its mate (CallBuilder.share_mate_support)
MATE_SHARED_INFO = ("ASSR", "ASRP", "VF")
MATE_SHARED_FORMAT = ("QUAL", "ASSR", "ASRP", "VF")


def _split_breakpoint_assemblies(support: list[Evidence]) -> tuple[list[Evidence], list[Evidence], list[Evidence]]:
    """GRIDSS AS / RAS / CAS: assemblies anchored on this side, on the remote side, or by a supplementary only."""
    a_s, ras, cas = [], [], []
    for e in support:
        if not e.involves_primary:
            cas.append(e)
        elif e.supplementary or (e.assembly.direction is not None and e.assembly.direction != e.bs.local.direction):
            ras.append(e)
        else:
            a_s.append(e)
    return a_s, ras, cas


class CallBuilder:
    def __init__(self, config: Config, n_samples: int):
        self.config = config
        self.n = n_samples
        self.called_positions: dict[str, tuple[Breakpoint, str, str, bool]] = {}

    def build(self, call: Call) -> Annotation:
        """Rebuild a call from its assembly evidence.

        ``allocate`` gives breakpoint calls only breakpoint (SR/IC) evidence and breakend calls only breakend (SC)
        evidence, so a breakpoint call writes 0 in the breakend fields (BQ/BAQ/BASSR/BASRP/BVF) and a breakend
        call writes 0 in the breakpoint fields (QUAL/ASSR/ASRP/VF in FORMAT, AS/RAS/CAS).
        """
        overlap = self.config.required_read_and_assembly_breakpoint_overlap
        n, bp = self.n, call.is_breakpoint
        ann = Annotation(call, n)
        info, fmt = ann.info, ann.fmt
        a_s, ras, cas = _split_breakpoint_assemblies(call.support) if bp else ([], [], [])
        assemblies = a_s + ras + cas if bp else list(call.support)  # this order sets BEIDL on BEID ties
        prorata = self._prorata(assemblies, overlap)

        # quality
        ann.qual = sum(e.qual for e in assemblies)
        info["AS"], info["RAS"], info["CAS"] = len(a_s), len(ras), len(cas)
        for i in range(n):
            fmt[i]["QUAL"] = prorata[i] if bp else 0.0
            fmt[i]["BQ"] = fmt[i]["BAQ"] = 0.0 if bp else prorata[i]

        self._add_read_counts(ann, assemblies, overlap)
        self._add_fragment_counts(ann, assemblies, overlap)

        # strand bias of the reads supporting the assemblies
        reads = 0
        strand_reads = 0.0
        for e in call.support:
            k = e.assembly.read_support_count()
            reads += k
            strand_reads += e.assembly.strand_bias * k
        if reads > 0:
            info["SB"] = strand_reads / reads

        # assembly ids
        if assemblies:
            by_name = sorted(assemblies, key=lambda e: e.read_name)
            info["BEID"] = [e.read_name for e in by_name]
            info["BEIDL"] = [e.local_ca_offset for e in by_name]

        self._update_position(ann, call, assemblies)

        blocks: list[tuple[int, int]] = []  # aligned blocks of supplementary breakpoint assemblies only (GRIDSS)
        for e in assemblies if bp else []:
            if e.supplementary:
                blocks.extend(aligned_blocks(e.record_pos, list(e.record_cigar)))
        loc = ann.cigar_bs.local
        info["SC"] = make_support_cigar(blocks, loc)

        self._filters(ann, call)
        return ann

    def _add_read_counts(self, ann: Annotation, assemblies: list[Evidence], overlap: int) -> None:
        """Reads (ASSR / BASSR) and read pairs (ASRP / BASRP) rematched to the assemblies, per sample and in total."""
        reads_key, pairs_key = ("ASSR", "ASRP") if ann.call.is_breakpoint else ("BASSR", "BASRP")
        for i, f in enumerate(ann.fmt):
            f.update(ASSR=0, ASRP=0, BASSR=0, BASRP=0)
            for e in assemblies:
                rp, _, s, _ = e.assembly.counts_at(e.contig_offset, overlap, i)
                f[reads_key] += s
                f[pairs_key] += rp
        for key in ("ASSR", "ASRP", "BASSR", "BASRP"):
            ann.info[key] = sum(f[key] for f in ann.fmt)

    def _add_fragment_counts(self, ann: Annotation, assemblies: list[Evidence], overlap: int) -> None:
        """Distinct supporting fragments (VF for breakpoints, BVF for breakends), per sample and in total."""
        bp = ann.call.is_breakpoint
        for i, f in enumerate(ann.fmt):
            ann.support_names[i] = set().union(*(e.fragments(i, overlap) for e in assemblies))
            n_frags = len(ann.support_names[i])
            f["VF"], f["BVF"] = (n_frags, 0) if bp else (0, n_frags)
        ann.info["VF"], ann.info["BVF"] = (sum(f["VF"] for f in ann.fmt), sum(f["BVF"] for f in ann.fmt))

    def _prorata(self, assemblies: list[Evidence], overlap: int) -> list[float]:
        """Per-sample share of the assembly quality, in proportion to the sample's rematched read quality."""
        prorata = [0.0] * self.n
        for e in assemblies:
            breakdown = e.assembly.qual_by_category(e.contig_offset, overlap, self.n)
            bt = sum(breakdown)
            if bt != 0:
                for i in range(self.n):
                    prorata[i] += e.qual * breakdown[i] / bt
        return prorata

    def _update_position(self, ann: Annotation, call: Call, evidence: list[Evidence]) -> None:
        """Call position, inserted sequence and homology from the best evidence; imprecise without evidence."""
        if not call.is_breakpoint:
            best = min(evidence, key=_by_best_breakend, default=None)
            if best is not None:
                ann.bs = ann.cigar_bs = best.bs
                ann.untemplated = best.breakend_seq
                ann.homology = ""
            else:
                ann.imprecise = True
            return
        np_ = self.called_positions.pop(call.event, None) if call.event else None
        if np_ is None:
            best = min(evidence, key=_by_best_breakpoint, default=None)
            if best is not None:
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

    def share_mate_support(self, annotations: list[Annotation]) -> None:
        """Give both breakends of each breakpoint, per sample, the stronger assembly support of the two sides.

        A breakpoint is one event, but its assemblies are often anchored on one side only. GRIDSS covers the other
        side with split reads; with assembly-only support that side would get QUAL 0 and fail, and GRIPSS drops the
        whole breakpoint. Each sample takes the side with its higher FORMAT QUAL (the tumor may be assembled on one
        side and the normal on the other); INFO totals are summed again and QUAL is at least the stronger side's.
        Both breakends of an event are owned by the same chunk, so their mates are in the list.
        """
        by_id = {a.call.id: a for a in annotations if a.call.is_breakpoint}
        for a in by_id.values():
            b = by_id.get(a.call.mate_id)
            if b is None or a.call.id > b.call.id:  # each pair once
                continue
            shared, names = [], []
            for i, (fa, fb) in enumerate(zip(a.fmt, b.fmt, strict=True)):
                stronger = b if (fb["QUAL"], b.qual) > (fa["QUAL"], a.qual) else a
                shared.append({key: stronger.fmt[i][key] for key in MATE_SHARED_FORMAT})
                names.append(stronger.support_names[i])
            qual = max(a.qual, b.qual, sum(s["QUAL"] for s in shared))
            for ann in (a, b):
                ann.qual = qual
                ann.support_names = list(names)
                for f, s in zip(ann.fmt, shared, strict=True):
                    f.update(s)
                for key in MATE_SHARED_INFO:
                    ann.info[key] = sum(f[key] for f in ann.fmt)
                ann.filters.clear()
                self._filters(ann, ann.call)

    def _filters(self, ann: Annotation, call: Call) -> None:
        """GRIDSS filters reachable with the Ultima configuration (NO_ASSEMBLY and the bias filters are off)."""
        cfg, f, bp = self.config, ann.filters, call.is_breakpoint
        if bp:
            size = ann.bs.indel_size(ann.untemplated)
            if size is not None and size < cfg.min_size:
                f.append("SMALL_EVENT")
            if ann.bs.could_be_reference_allele(is_precise=not ann.imprecise) and not ann.untemplated:
                f.append("REF")
        if ann.qual < cfg.min_score:
            f.append("INSUFFICIENT_SUPPORT")
        if ann.info["VF" if bp else "BVF"] < cfg.min_reads:
            f.append("SINGLE_SUPPORT")
        if ann.qual < (cfg.breakpoint_low_quality if bp else cfg.breakend_low_quality):
            f.append("LOW_QUAL")


# ---------------------------------------------------------------------------------------------- post annotation
def annotate_reference_coverage(ann: Annotation, scans: list[SampleCoverage]) -> None:
    """REF / REFPAIR per sample and in total: the fragments at the break that do not support the call (V, the VF/BVF
    fragments). REF: the reads across the break that are not in V; REFPAIR: the pairs whose mates are on both sides of
    it, in neither. Fragments are counted by name, so overlapping mates and the parts of a split read count once,
    and VF + REF + REFPAIR is the fragment depth |V u D|. Over the positions of the break interval, the position with
    the fewest fragments is used."""
    loc = ann.bs.local
    offset = 0 if loc.direction == FWD else -1
    first, last = loc.start + offset, loc.end + offset
    reads, pairs = defaultdict(list), defaultdict(list)
    for scan in scans:
        r, p = scan.spans(loc.tid, first, last)
        reads[scan.category] += r
        pairs[scan.category] += p
    for i, f in enumerate(ann.fmt):
        support = ann.support_names[i]
        r_i = [s for s in reads[i] if s[2] not in support]
        p_i = [s for s in pairs[i] if s[2] not in support]
        # the fragments change only where a read or a gap starts or ends
        positions = sorted({first} | {x for s in r_i + p_i for x in s[:2] if first < x <= last})
        depths = []
        for p in positions:
            r = {name for start, end, name in r_i if start <= p < end}
            pr = {name for start, end, name in p_i if start <= p < end} - r
            depths.append((len(r), len(pr)))
        f["REF"], f["REFPAIR"] = min(depths, key=sum)  # the first of equal depths
    for key in ("REF", "REFPAIR"):
        ann.info[key] = sum(f[key] for f in ann.fmt)


def _anchor_sequence(ref: ReferenceCache, be: Breakend, length: int) -> str:
    """``length`` reference bases on the anchor side of a breakend, read away from the break (reverse complemented for
    BWD); N where the interval is outside the contig."""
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


@functools.cache
def _sw_matrix():
    """GRIDSS Smith-Waterman scoring for the inexact homology: match +1, mismatch -4."""
    return parasail.matrix_create("ACGTN", 1, -4)


def inexact_homology(ref: ReferenceCache, bp: Breakpoint, inserted: str, config: Config) -> tuple[int, int]:
    """(local, remote) inexact homology lengths: how far the breakend sequence (local anchor + inserted bases + remote
    anchor) also aligns, with Smith-Waterman, to the reference past the break on each side. At most
    ``max_breakend_homology_length`` bases and the event size."""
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
    if not breakend:
        return 0, 0
    local = local_seq + local_ref
    remote = remote_ref + remote_seq
    remote_hom = _sw_overhang(breakend, local, len(remote_bs_seq)) if local else 0
    local_hom = (
        _sw_overhang(reverse_complement(breakend), reverse_complement(remote), len(local_bs_seq)) if remote else 0
    )
    return local_hom, remote_hom


def _sw_overhang(query: str, target: str, tail: int) -> int:
    """How many of the last ``tail`` query bases the Smith-Waterman alignment to ``target`` covers (0 unless the
    alignment starts at the query start)."""
    r = parasail.sw_trace_striped_16(query, target, 6, 1, _sw_matrix())
    if r.cigar.beg_query > 0:
        return 0
    return max(0, tail - (len(query) - 1 - r.end_query))


def annotate_allele_fraction(ann: Annotation, refpair_max_gap: int = REFPAIR_MAX_GAP) -> None:
    """AF per sample: variant fragments / (variant fragments + REF + REFPAIR), without REFPAIR for breakpoints smaller
    than ``refpair_max_gap``."""
    bp = isinstance(ann.bs, Breakpoint)
    size = ann.bs.event_size() if bp else None
    ignore_rp = size is not None and size < refpair_max_gap
    for f in ann.fmt:
        var = f["VF" if bp else "BVF"]
        ref = f["REF"] + (0 if ignore_rp else f["REFPAIR"])
        total = ref + var
        f["AF"] = var / total if total else 0.0


# ---------------------------------------------------------------------------------------------- output
def sample_categories(template: pysam.VariantHeader, inputs: list[str], reference: str) -> list[int]:
    """The sample column of each input: the candidate VCF column named by its read group SM (IdentifyVariants
    ``SAMPLE_NAMES``). Inputs of one sample share a column."""
    columns = list(template.samples)
    categories = []
    for path in inputs:
        with pysam.AlignmentFile(path, reference_filename=reference) as bam:
            samples = sorted({str(rg.get("SM")) for rg in bam.header.to_dict().get("RG", [])})
        if len(samples) != 1 or samples[0] not in columns:
            raise ValueError(f"{path}: read group samples {samples}, expected one of the VCF samples {columns}")
        categories.append(columns.index(samples[0]))
    return categories


# The fields written; their definitions are copied from the candidate VCF (GRIDSS IdentifyVariants declares them all)
HEADER_FIELDS = {
    "FILTER": "INSUFFICIENT_SUPPORT LOW_QUAL REF SINGLE_SUPPORT SMALL_EVENT",
    "FORMAT": "AF ASRP ASSR BAQ BASRP BASSR BQ BVF GT QUAL REF REFPAIR VF",
    "INFO": "AS ASRP ASSR BASRP BASSR BEID BEIDL BVF CAS CIPOS CIRPOS EVENT HOMLEN HOMSEQ IHOMPOS IMPRECISE MATEID RAS "
    "REF REFPAIR SB SC SVTYPE VF",
}


# REF / REFPAIR are fragment depth, not GRIDSS reference support: their definitions are written here
DEPTH_FIELDS = {
    "REF": "Fragments with a read mapped across this breakend that do not support the call",
    "REFPAIR": "Read pairs with mates on both sides of this breakend, in forward-reverse orientation and at most "
    "{refpair_max_gap} bases apart, that do not support the call and have no read across it",
}


def build_header(template: pysam.VariantHeader, refpair_max_gap: int = REFPAIR_MAX_GAP) -> pysam.VariantHeader:
    """The output header: the contigs and the INFO/FORMAT/FILTER definitions of HEADER_FIELDS from the candidate VCF
    (REF / REFPAIR from DEPTH_FIELDS), and its samples. Raises when the candidate VCF lacks a definition."""
    fields = {(kind, key) for kind, keys in HEADER_FIELDS.items() for key in keys.split()}
    header = pysam.VariantHeader()
    for rec in template.records:
        key = (rec.type, rec.get("ID"))
        if rec.type in {"INFO", "FORMAT"} and key[1] in DEPTH_FIELDS:
            fields.discard(key)
            description = DEPTH_FIELDS[key[1]].format(refpair_max_gap=refpair_max_gap)
            header.add_line(f'##{rec.type}=<ID={key[1]},Number=1,Type=Integer,Description="{description}">')
        elif rec.type in {"CONTIG", "GENERIC"} or key in fields:
            header.add_record(rec)
            fields.discard(key)
    if fields:
        raise ValueError(f"the input VCF header does not define {' '.join(f'{k}/{i}' for k, i in sorted(fields))}")
    header.add_line("##source=ugbio_sv sv_annotate")
    for name in template.samples:
        header.add_sample(name)
    return header


def write_record(  # noqa: C901, PLR0912
    out: pysam.VariantFile, names: list[str], ref: ReferenceCache, ann: Annotation
) -> None:
    """Write an annotated call: the breakend ALT from its (updated) position and inserted bases, the INFO and FORMAT
    values (floats rounded) and the filters."""
    call = ann.call
    bs = ann.bs
    loc = bs.local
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
        info[key] = value
    for i, sample in enumerate(rec.samples.values()):
        sample["GT"] = (None,)
        for key in sorted(ann.fmt[i]):  # pysam writes FORMAT in the order set; floats (QUAL, BQ, BAQ, AF) rounded
            v = ann.fmt[i][key]
            sample[key] = round(v, 3 if key == "AF" else 2) if isinstance(v, float) else v
    for flt in ann.filters or ["PASS"]:
        rec.filter.add(flt)
    out.write(rec)


# ---------------------------------------------------------------------------------------------- main
def window_pad(config: Config, refpair_max_gap: int) -> int:
    """The bases around a call in which its evidence and fragment depth are read."""
    return config.breakend_margin + READ_WINDOW_PAD + refpair_max_gap + PAIR_PAD_MARGIN


def run(args: argparse.Namespace) -> None:
    """Annotate the candidate VCF in this process and write ``args.output_vcf``."""
    with pysam.FastaFile(args.reference) as fasta:
        tid_of = {n: i for i, n in enumerate(fasta.references)}
    calls = load_calls(args.input_vcf, tid_of)
    annotate_calls(args, calls, call_windows(calls, window_pad(Config(), args.refpair_max_gap)))


def annotate_calls(args: argparse.Namespace, calls: list[Call], windows: IntervalSet) -> None:
    """Annotate the owned ``calls`` from the evidence and reads in ``windows`` and write ``args.output_vcf``. The other
    calls only compete for the evidence."""
    fasta = pysam.FastaFile(args.reference)
    ref = ReferenceCache(fasta)
    names = list(fasta.references)
    tid_of = {n: i for i, n in enumerate(names)}
    config = Config()
    blacklist = IntervalSet.from_bed(args.blacklist, tid_of) if args.blacklist else IntervalSet()
    with pysam.VariantFile(args.input_vcf) as template:
        categories = sample_categories(template.header, args.input, args.reference)
        header = build_header(template.header, args.refpair_max_gap)
    logger.info("%d candidate calls (%d owned)", len(calls), sum(c.owned for c in calls))

    # assembly evidence
    factory = EvidenceFactory(config, ref, tid_of, blacklist)
    evidence = read_assembly_evidence(args.assembly, args.reference, windows, names, factory)
    logger.info("%d assembly evidence", len(evidence))
    allocate(calls, evidence, config)
    del evidence  # keep only what supports a call

    builder = CallBuilder(config, len(header.samples))
    annotations = []
    for call in sorted(
        (c for c in calls if c.owned),
        key=lambda c: (c.bs.local.sort_key(), c.order),
    ):
        ann = builder.build(call)
        if isinstance(ann.bs, Breakpoint) and not ann.imprecise:
            lh, rh = inexact_homology(ref, ann.bs, ann.untemplated, config)
            ann.info["IHOMPOS"] = [-lh, rh] if ann.bs.local.direction == FWD else [-rh, lh]
        annotations.append(ann)
    builder.share_mate_support(annotations)

    # the reads and pairs at the calls (REF/REFPAIR), in position order: SampleCoverage keeps one window at a time
    annotations.sort(key=lambda a: (a.bs.local.tid, a.bs.local.nominal, a.call.order))
    scans = [
        SampleCoverage(
            path,
            args.reference,
            names,
            windows,
            category=category,
            filter_duplicates=config.filter_duplicates,
            refpair_max_gap=args.refpair_max_gap,
        )
        for path, category in zip(args.input, categories, strict=True)
    ]
    for ann in annotations:
        annotate_reference_coverage(ann, scans)
        annotate_allele_fraction(ann, args.refpair_max_gap)
    for scan in scans:
        scan.close()

    mode = "wz" if args.output_vcf.endswith(".gz") else "w"
    with pysam.VariantFile(args.output_vcf, mode, header=header) as out:
        for ann in annotations:
            write_record(out, names, ref, ann)
    logger.info("wrote %d records to %s", len(annotations), args.output_vcf)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="sv_annotate", description=__doc__.split("\n\n")[0])
    p.add_argument("--input_vcf", required=True, help="Candidate SV calls (GRIDSS IdentifyVariants VCF)")
    p.add_argument("--assembly", required=True, help="Assembly BAM with rematched read support tags")
    p.add_argument(
        "--input", required=True, action="append", help="Sample CRAM/BAM (VCF column = its read group SM). Repeatable"
    )
    p.add_argument("--reference", required=True, help="Reference FASTA (indexed)")
    p.add_argument("--output_vcf", required=True, help="Output VCF (.vcf.gz: bgzip-compressed, with a .tbi index)")
    p.add_argument("--blacklist", help="BED of regions to ignore evidence from")
    p.add_argument("--processes", type=int, default=1, help="annotate genome chunks in this many processes")
    p.add_argument(
        "--refpair_max_gap",
        type=int,
        default=REFPAIR_MAX_GAP,
        help="Largest gap (bases) between the mates of a normal read pair. REFPAIR counts only pairs up to it, and AF "
        "leaves out REFPAIR for events shorter than it. Raise it for libraries with long fragments, in sv_link too. "
        "Default %(default)s",
    )
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------------- parallel
def split_calls(calls: list[Call], n_chunks: int, pad: int) -> list[tuple[list[Call], IntervalSet]]:
    """Split the calls into up to ``n_chunks`` genome chunks with about the same number of owned calls.

    Returns per chunk its calls and the windows to read for them. The events (a single breakend, or both sides of a
    breakpoint) are sorted by their lowest breakend and cut into equal parts. The calls of a chunk also include copies,
    with ``owned = False``, of the other calls (and their mates) near the owned ones: evidence is allocated to the best
    overlapping call, so a chunk must see its neighbours' calls to allocate as a whole genome run does. The windows are
    those of the whole genome run too.
    """
    by_id = {c.id: c for c in calls}
    windows = call_windows(calls, pad)
    events: dict[str, list[Call]] = defaultdict(list)
    for call in calls:
        events[min(call.id, call.mate_id) if call.is_breakpoint else call.id].append(call)
    ordered = sorted(events.values(), key=lambda event: min(c.bs.local.sort_key() for c in event))
    n_chunks = max(1, min(n_chunks, len(ordered)))
    edges = [i * len(ordered) // n_chunks for i in range(n_chunks + 1)]

    by_contig: dict[int, list[Call]] = defaultdict(list)
    for call in sorted(calls, key=lambda c: c.bs.local.start):
        by_contig[call.bs.local.tid].append(call)
    starts = {tid: [c.bs.local.start for c in cs] for tid, cs in by_contig.items()}
    width = {tid: max(c.bs.local.end - c.bs.local.start for c in cs) for tid, cs in by_contig.items()}

    out = []
    for first_event, last_event in itertools.pairwise(edges):
        owned = [call for event in ordered[first_event:last_event] for call in event]
        near: dict[str, Call] = {}
        for tid, intervals in call_windows(owned, 2 * pad).items():
            for start, end in intervals:
                first = bisect.bisect_left(starts[tid], start - width[tid])
                last = bisect.bisect_right(starts[tid], end)
                for call in by_contig[tid][first:last]:
                    if call.bs.local.end >= start:
                        near[call.id] = call
                        if call.is_breakpoint:
                            near[call.mate_id] = by_id[call.mate_id]
        owned_ids = {c.id for c in owned}
        competitors = [dataclasses.replace(c, owned=False) for c in near.values() if c.id not in owned_ids]
        out.append((owned + competitors, windows.at((c.bs.local.tid, max(c.bs.local.start, 1)) for c in owned)))
    return out


def _setup_logging(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def _run_chunk(args: argparse.Namespace, calls: list[Call], windows: IntervalSet) -> str:
    _setup_logging(args)  # spawned workers start without the parent's logging
    annotate_calls(args, calls, windows)
    return args.output_vcf


def run_parallel(args: argparse.Namespace) -> None:
    """Annotate genome chunks in ``args.processes`` worker processes and merge them into ``args.output_vcf``.

    Every chunk gets the calls it owns, their competitors and the windows around them (``split_calls``), so the records
    are the same as from a single process run.
    """
    with pysam.FastaFile(args.reference) as fasta:
        tid_of = {n: i for i, n in enumerate(fasta.references)}
    calls = load_calls(args.input_vcf, tid_of)
    order = {c.id: c.order for c in calls}
    n_chunks = max(CHUNKS_PER_PROCESS * args.processes, math.ceil(len(calls) / MAX_CALLS_PER_CHUNK))
    chunks = split_calls(calls, n_chunks, window_pad(Config(), args.refpair_max_gap))
    logger.info("%d calls in %d chunks over %d processes", len(calls), len(chunks), args.processes)
    with tempfile.TemporaryDirectory(
        prefix="sv_annotate.", dir=os.path.dirname(os.path.abspath(args.output_vcf))
    ) as tmp:
        jobs = [
            argparse.Namespace(**{**vars(args), "output_vcf": os.path.join(tmp, f"chunk{i}.vcf"), "processes": 1})
            for i in range(len(chunks))
        ]
        with ProcessPoolExecutor(max_workers=args.processes, mp_context=get_context("spawn")) as pool:
            outputs = list(pool.map(_run_chunk, jobs, *zip(*chunks, strict=True)))
        _merge_chunks(outputs, args.output_vcf, tid_of, order)


def _merge_chunks(outputs: list[str], output_vcf: str, tid_of: dict[str, int], order: dict[str, int]) -> None:
    """Merge the chunk VCFs into ``output_vcf`` (bgzip when it ends with .gz), sorted by contig, position and input
    order."""
    header: list[str] = []
    body: list[tuple[tuple[int, int, int], str]] = []
    for i, path in enumerate(outputs):  # chunk outputs are plain text
        with open(path) as fh:
            for line in fh:
                if line.startswith("#"):
                    if i == 0:
                        header.append(line)
                    continue
                chrom, pos, rid, _ = line.split("\t", 3)
                body.append(((tid_of[chrom], int(pos), order.get(rid, -1)), line))
    body.sort(key=lambda kv: kv[0])
    with pysam.BGZFile(output_vcf, "wb") if output_vcf.endswith(".gz") else open(output_vcf, "wb") as out:
        for line in header:
            out.write(line.encode())
        for _, line in body:
            out.write(line.encode())
    logger.info("merged %d records from %d chunks into %s", len(body), len(outputs), output_vcf)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _setup_logging(args)
    if args.processes > 1:
        run_parallel(args)
    else:
        run(args)
    if args.output_vcf.endswith(".gz"):
        pysam.tabix_index(args.output_vcf, preset="vcf", force=True)


if __name__ == "__main__":
    main(sys.argv[1:])
