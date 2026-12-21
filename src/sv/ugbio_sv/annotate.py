"""Annotate candidate SV calls with assembly support (replacement for GRIDSS AnnotateVariants).

For every candidate breakpoint/breakend (GRIDSS IdentifyVariants VCF) this:

1. collects evidence from the assembly contigs near the calls. The support of a contig comes from the reads that
   the read-to-haplotype rematching step aligned to it (read support tags); the sample reads are not evidence,
2. assigns each piece of evidence to the single best overlapping call (highest candidate QUAL),
3. rebuilds the record: QUAL, per-sample assembly support and quality, fragment counts (VF/BVF), assembly ids
   (BEID), call position / inserted sequence / homology from the best evidence, strand bias, support CIGAR and
   GRIDSS filters,
4. adds reference coverage from the sample reads (REF/REFPAIR) and inexact homology (IHOMPOS),
5. shares support between the two breakends of a breakpoint: per sample, both take the side with the higher
   FORMAT QUAL (GRIDSS supports the other side with split reads),
6. computes the allele fraction (AF) from the shared fragment counts.

The output keeps the subset of the GRIDSS VCF schema that the downstream linking (sv_link), GRIPSS and
format conversion steps read. There is no direct read support, so the GRIDSS read fields (SR, IC, RP, BSC) are not
written; GRIPSS reads a missing field as 0.
With ``--processes``, each genome chunk owns the events whose lowest breakend starts inside it, so both sides of a
breakpoint are always annotated together.
"""

from __future__ import annotations

import argparse
import bisect
import functools
import logging
import os
import sys
import tempfile
from collections import defaultdict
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
    Breakend,
    Breakpoint,
    aligned_blocks,
    end_clip,
    parse_cigar,
    read_length_with_hard_clips,
    ref_length,
    start_clip,
)
from ugbio_sv.metrics import LibraryMetrics

CHUNKS_PER_PROCESS = 4
logger = logging.getLogger("sv_annotate")

READ_WINDOW_PAD = 50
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

    def items(self) -> list[tuple[int, list[tuple[int, int]]]]:
        """(tid, intervals) in contig order."""
        return [(tid, list(zip(*self._intervals[tid], strict=True))) for tid in sorted(self._intervals)]


# ---------------------------------------------------------------------------------------------- calls
def load_calls(vcf_path: str, tid_of: dict[str, int], regions: IntervalSet | None, context: int = 0) -> list[Call]:
    """Load candidate calls; keep whole events whose lowest breakend starts in ``regions``.

    Events with a breakend within ``context`` bases of a kept call are loaded too, with ``owned=False``: they compete
    for the evidence of the kept calls, so that evidence is allocated as in a whole genome run.
    """
    calls: list[Call] = []
    with pysam.VariantFile(vcf_path) as vcf:
        for i, rec in enumerate(vcf):
            bs = parse_breakend(rec, tid_of)
            if bs is None:
                continue
            calls.append(
                Call(
                    record=rec,
                    id=rec.id,
                    mate_id=info_first(rec, "MATEID"),
                    event=info_first(rec, "EVENT"),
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
    owned = []
    for c in calls:
        tid, pos = owner_position(c, by_id)
        if regions.overlaps(tid, pos, pos):
            owned.append(c)
    return _with_competitors(calls, owned, context)


def _with_competitors(calls: list[Call], owned: list[Call], context: int) -> list[Call]:
    """The owned calls plus the not-owned calls (and their mates) within ``context`` of them: evidence is allocated
    to the best overlapping call, so a chunk must see its neighbours' calls to allocate as a whole-genome run does.
    The neighbours get ``owned = False`` and are not written."""
    near = call_windows(owned, context)
    owned_ids = {c.id for c in owned}
    competitor_ids: set[str] = set()
    for c in calls:
        if c.id in owned_ids:
            continue
        loc = c.bs.local
        if near.overlaps(loc.tid, loc.start, loc.end):
            competitor_ids.add(c.id)
            if c.is_breakpoint:
                competitor_ids.add(c.mate_id)
    for c in calls:
        if c.id in competitor_ids:
            c.owned = False
    return [c for c in calls if c.id in owned_ids or c.id in competitor_ids]


def owner_position(call: Call, by_id: dict[str, Call]) -> tuple[int, int]:
    """(tid, 1-based position) deciding which chunk owns the call's event: the start of its lowest breakend."""
    ends = [call.bs.local, by_id[call.mate_id].bs.local] if call.is_breakpoint else [call.bs]
    be = min(ends, key=Breakend.sort_key)
    return be.tid, max(be.start, 1)


# ---------------------------------------------------------------------------------------------- reading
class PairConcordance:
    """GRIDSS ``PercentageReadPairConcordanceCalculator``: a pair is concordant if it is FR on one contig and its
    fragment size is in the library's concordant range (``sv_collect_metrics``)."""

    def __init__(self, metrics: LibraryMetrics):
        self.min_fragment, self.max_fragment = max(1, metrics.min_fragment_size), metrics.max_fragment_size
        # SAMEvidenceSource.getMaxConcordantFragmentSize
        self.max_concordant_fragment_size = max(metrics.max_read_length, self.max_fragment)

    def is_concordant(self, read: pysam.AlignedSegment) -> bool:
        return self.min_fragment <= fragment_size(read) <= self.max_fragment  # 0: not FR on one contig


def fragment_size(read: pysam.AlignedSegment) -> int:
    """GRIDSS SAMRecordUtil.estimateFragmentSize; 0 unless both mates are mapped on one contig on opposite strands.

    The mate is only known through the record's mate fields and the optional ``MC`` tag. Without ``MC`` a reverse
    read takes the mate start as the mate's unclipped start, and a forward read assumes the mate has the same read
    length (with hard clips) as the read itself."""
    if (
        read.is_unmapped
        or read.mate_is_unmapped
        or read.reference_id != read.next_reference_id
        or read.is_reverse == read.mate_is_reverse
    ):
        return 0
    cigar = read.cigartuples or ()
    mc = parse_cigar(read.get_tag("MC")) if read.has_tag("MC") else None
    mate_start = read.next_reference_start + 1
    if read.is_reverse:  # from the mate's (unclipped) start to this read's unclipped end
        r2start = mate_start if mc is None else mate_start - start_clip(mc)
        return read.reference_start + ref_length(cigar) + end_clip(cigar) - r2start + 1
    if mc is None:
        r2end = mate_start + read_length_with_hard_clips(cigar) - 1
    else:
        r2end = mate_start + ref_length(mc) - 1 + end_clip(mc)
    return r2end - (read.reference_start + 1 - start_clip(cigar)) + 1


class SampleCoverage:
    """REF / REFPAIR coverage of one sample file over the call windows: per window the sorted starts and ends of the
    reads, and of the gaps between the mates of the concordant pairs."""

    def __init__(
        self,
        path: str,
        reference: str,
        names: list[str],
        windows: IntervalSet,
        *,
        category: int,
        filter_duplicates: bool = True,
        concordance: PairConcordance | None = None,
    ):
        self.category = category  # sample column
        self._path, self._reference, self._names = path, reference, names
        self._filter_duplicates = filter_duplicates
        self._concordance = concordance
        self._pad = concordance.max_concordant_fragment_size if concordance is not None else 0
        self._bam: pysam.AlignmentFile | None = None
        # per contig: the window starts and the windows (tid, start, end, read starts, read ends, pair starts,
        # pair ends), in start order; the windows of an IntervalSet do not overlap
        self._windows: dict[int, tuple[list[int], list[tuple]]] = {}
        self._extra: list[tuple] = []  # windows read later for spans outside the call windows
        with pysam.AlignmentFile(path, reference_filename=reference) as bam:
            check_contig_order(path, bam.references, names)
            for tid, intervals in windows.items():
                ws = [self._window(bam, tid, start, end, start - 1) for start, end in intervals]
                self._windows[tid] = ([w[1] for w in ws], ws)

    def _window(self, bam: pysam.AlignmentFile, tid: int, first: int, last: int, fetch_start: int) -> tuple:
        """The coverage of one window ``first``..``last``: sorted starts and ends of the mapped, non-duplicate reads
        from ``fetch_start``, and of the gaps between the mates of the concordant pairs."""
        rstarts, rends, pstarts, pends = [], [], [], []
        for read in bam.fetch(self._names[tid], fetch_start, last):
            if read.is_unmapped or (self._filter_duplicates and read.is_duplicate):
                continue
            if read.is_paired and self._concordance is None:
                # REFPAIR needs the concordant fragment size range of the library
                raise ValueError(
                    f"{self._path} has paired reads: give its --metrics (from sv_collect_metrics, with read pairs)"
                )
            # every mapped non-duplicate record counts, secondary and supplementary too (as in GRIDSS)
            rs, re_ = read.reference_start + 1, read.reference_end
            rstarts.append(rs)
            rends.append(re_)  # the read supports no break after p when rs <= p < re_
            mate = read.next_reference_start + 1
            # a concordant pair has its mate mapped on the same contig (fragment_size)
            if read.is_paired and re_ < mate and self._concordance.is_concordant(read):
                pstarts.append(re_)
                pends.append(mate)

        def arr(x):
            return np.sort(np.asarray(x, dtype=np.int64))

        return (tid, first, last, arr(rstarts), arr(rends), arr(pstarts), arr(pends))

    def _find_window(self, tid: int, first: int, last: int) -> tuple:
        """The window that contains positions ``first``..``last``; read from the file if there is none."""
        starts, ws = self._windows.get(tid, ([], []))
        i = bisect.bisect_right(starts, first) - 1
        if i >= 0 and last <= ws[i][2]:
            return ws[i]
        for w in self._extra:
            if w[0] == tid and w[1] <= first and last <= w[2]:
                return w
        if self._bam is None:  # a span outside the windows (e.g. a call whose CI grew after the position update)
            self._bam = pysam.AlignmentFile(self._path, reference_filename=self._reference)
        # pairs spanning the window start up to a fragment before it
        w = self._window(self._bam, tid, first, last, max(0, first - 1 - self._pad))
        self._extra.append(w)
        return w

    def ref_counts(self, tid: int, positions: range) -> tuple[int, int]:
        """min over positions of (reads spanning p..p+1, concordant pairs spanning p)."""
        if len(positions) == 0:
            return 0, 0
        _, _, _, starts, ends, pstarts, pends = self._find_window(tid, positions.start, positions.stop - 1)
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
        self.homology = info_first(call.record, "HOMSEQ") or ""
        self.imprecise = False  # set by CallBuilder._update_position
        self.cigar_bs: Breakend | Breakpoint = call.bs
        self.qual = 0.0
        self.info: dict[str, object] = {}
        self.fmt: list[dict[str, object]] = [{} for _ in range(n_samples)]
        self.filters: list[str] = []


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
            n_frags = len(set().union(*(e.fragments(i, overlap) for e in assemblies)))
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
            shared = []
            for fa, fb in zip(a.fmt, b.fmt, strict=True):
                stronger = fb if (fb["QUAL"], b.qual) > (fa["QUAL"], a.qual) else fa
                shared.append({key: stronger[key] for key in MATE_SHARED_FORMAT})
            qual = max(a.qual, b.qual, sum(s["QUAL"] for s in shared))
            for ann in (a, b):
                ann.qual = qual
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
    """REF / REFPAIR per sample and in total: the minimum, over the positions of the break interval, of the reads that
    span the break and of the concordant pairs whose mates are on both sides of it."""
    loc = ann.bs.local
    offset = 0 if loc.direction == FWD else -1
    positions = range(loc.start + offset, loc.end + 1 + offset)
    for f in ann.fmt:
        f["REF"] = f["REFPAIR"] = 0
    for scan in scans:
        reads, pairs = scan.ref_counts(loc.tid, positions)
        f = ann.fmt[scan.category]
        f["REF"] += reads
        f["REFPAIR"] += pairs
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


def annotate_allele_fraction(ann: Annotation, rp_exclusion_threshold: int | None) -> None:
    """AF per sample: variant fragments / (variant fragments + REF + REFPAIR), without REFPAIR for breakpoints smaller
    than ``rp_exclusion_threshold``."""
    bp = isinstance(ann.bs, Breakpoint)
    size = ann.bs.event_size() if bp and rp_exclusion_threshold is not None else None
    ignore_rp = size is not None and size < rp_exclusion_threshold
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


def build_header(template: pysam.VariantHeader) -> pysam.VariantHeader:
    """The output header: the contigs and the INFO/FORMAT/FILTER definitions of HEADER_FIELDS from the candidate VCF,
    and its samples. Raises when the candidate VCF lacks a definition."""
    fields = {(kind, key) for kind, keys in HEADER_FIELDS.items() for key in keys.split()}
    header = pysam.VariantHeader()
    for rec in template.records:
        if rec.type in {"CONTIG", "GENERIC"} or (rec.type, rec.get("ID")) in fields:
            header.add_record(rec)
            fields.discard((rec.type, rec.get("ID")))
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
def run(args: argparse.Namespace) -> None:  # noqa: PLR0915
    """Annotate the candidate VCF (``args.chunk``: only the calls that chunk owns) and write ``args.output_vcf``."""
    fasta = pysam.FastaFile(args.reference)
    ref = ReferenceCache(fasta)
    names = list(fasta.references)
    tid_of = {n: i for i, n in enumerate(names)}
    config = Config()
    chunk = getattr(args, "chunk", None)  # set by run_parallel: (tid, start, end), one interval per contig
    regions = IntervalSet({tid: [(start, end)] for tid, start, end in chunk}) if chunk is not None else None
    blacklist = IntervalSet.from_bed(args.blacklist, tid_of) if args.blacklist else IntervalSet()
    inputs = args.input
    metrics_files = args.metrics or []
    if metrics_files and len(metrics_files) != len(inputs):
        raise ValueError("--metrics must be given once per --input")
    sample_metrics: list[LibraryMetrics | None] = []
    for i in range(len(inputs)):
        m = LibraryMetrics.from_json(metrics_files[i]) if metrics_files else None
        if m is not None and m.read_pairs and not m.max_fragment_size:
            raise ValueError(f"{metrics_files[i]} has no fragment sizes (no FR pair with both mates mapped)")
        sample_metrics.append(m)  # paired reads without metrics with pairs fail in SampleCoverage

    with pysam.VariantFile(args.input_vcf) as template:
        categories = sample_categories(template.header, inputs, args.reference)
        header = build_header(template.header)
    concordances = [PairConcordance(m) if m is not None and m.read_pairs else None for m in sample_metrics]
    max_fragment = max((c.max_concordant_fragment_size for c in concordances if c is not None), default=0)
    pad = config.breakend_margin + READ_WINDOW_PAD + max_fragment
    calls = load_calls(args.input_vcf, tid_of, regions, context=2 * pad if regions else 0)
    logger.info("%d candidate calls (%d owned)", len(calls), sum(c.owned for c in calls))
    windows = call_windows(calls, pad)

    # assembly evidence
    factory = EvidenceFactory(config, ref, tid_of, blacklist)
    evidence = read_assembly_evidence(args.assembly, args.reference, windows, names, factory)
    logger.info("%d assembly evidence", len(evidence))

    # reference coverage (REF/REFPAIR) from the sample reads
    scans = [
        SampleCoverage(
            path,
            args.reference,
            names,
            windows,
            category=categories[i],
            filter_duplicates=config.filter_duplicates,
            concordance=concordances[i],
        )
        for i, path in enumerate(inputs)
    ]

    allocate(calls, evidence, config)

    rp_threshold = None
    pe = [c for c in concordances if c is not None]
    if pe:
        # AlleleFractionAnnotator: REFPAIR is ignored for events smaller than maxFS + (maxFS - minFS)
        max_fs = max(c.max_concordant_fragment_size for c in pe)
        min_fs = min(c.min_fragment for c in pe)
        rp_threshold = max_fs + (max_fs - min_fs)

    builder = CallBuilder(config, len(header.samples))
    annotations = []
    for call in sorted(
        (c for c in calls if c.owned),
        key=lambda c: (c.bs.local.sort_key(), c.order),
    ):
        ann = builder.build(call)
        annotate_reference_coverage(ann, scans)
        if isinstance(ann.bs, Breakpoint) and not ann.imprecise:
            lh, rh = inexact_homology(ref, ann.bs, ann.untemplated, config)
            ann.info["IHOMPOS"] = [-lh, rh] if ann.bs.local.direction == FWD else [-rh, lh]
        annotations.append(ann)
    for scan in scans:
        scan.close()
    builder.share_mate_support(annotations)
    for ann in annotations:
        annotate_allele_fraction(ann, rp_threshold)

    annotations.sort(key=lambda a: (a.bs.local.tid, a.bs.local.nominal, a.call.order))
    with pysam.VariantFile(args.output_vcf, "w", header=header) as out:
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
    p.add_argument("--output_vcf", required=True)
    p.add_argument(
        "--metrics",
        action="append",
        help="Metrics JSON of each input (sv_collect_metrics), once per --input (all or none); "
        "required when an input has paired reads",
    )
    p.add_argument("--blacklist", help="BED of regions to ignore evidence from")
    p.add_argument("--processes", type=int, default=1, help="annotate genome chunks in this many processes")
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


def _setup_logging(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def _run_chunk(args: argparse.Namespace) -> str:
    _setup_logging(args)  # spawned workers start without the parent's logging
    run(args)
    return args.output_vcf


def run_parallel(args: argparse.Namespace) -> None:
    """Annotate genome chunks in ``args.processes`` worker processes and merge them into ``args.output_vcf``.

    Every chunk loads the calls whose event it owns (lowest breakend inside the chunk) and scans the reads around
    them, so the records are the same as from a single process run.
    """
    with pysam.FastaFile(args.reference) as fasta:
        names, lengths = list(fasta.references), list(fasta.lengths)
    tid_of = {n: i for i, n in enumerate(names)}
    calls = load_calls(args.input_vcf, tid_of, None)
    by_id = {c.id: c for c in calls}
    order = {c.id: c.order for c in calls}
    chunks = chunk_regions([owner_position(c, by_id) for c in calls], lengths, CHUNKS_PER_PROCESS * args.processes)
    logger.info("%d calls in %d chunks over %d processes", len(calls), len(chunks), args.processes)
    with tempfile.TemporaryDirectory(
        prefix="sv_annotate.", dir=os.path.dirname(os.path.abspath(args.output_vcf))
    ) as tmp:
        jobs = [
            argparse.Namespace(
                **{**vars(args), "chunk": c, "output_vcf": os.path.join(tmp, f"chunk{i}.vcf"), "processes": 1}
            )
            for i, c in enumerate(chunks)
        ]
        with ProcessPoolExecutor(max_workers=args.processes, mp_context=get_context("spawn")) as pool:
            outputs = list(pool.map(_run_chunk, jobs))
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
    _setup_logging(args)
    if args.processes > 1:
        run_parallel(args)
    else:
        run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
