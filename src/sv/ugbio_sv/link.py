"""Link the breakends of a germline annotated VCF (sv_annotate) into events and apply the final filters.

1. Clean up: drop breakpoints whose mate is missing, move each breakpoint to the centre of its confidence
   interval, and set REF to the reference base at the new position.
2. Filter each call: af (allele fraction TAF below 0.005), imprecise, LongPolyC (a single breakend with 16 C or
   16 G in its inserted bases), strand_bias (a DEL/DUP shorter than 1000 bp with more than 95% of its supporting
   reads on one strand) and cohortMinSize (DEL/DUP/INS shorter than 30 bp).
3. Find the links between calls: a shared assembly contig (asm), an insertion made of two single breakends
   (bebeins) or of a breakpoint and a single breakend (bpbeins), a simple inversion (inv), a double strand break
   (dsb), and equivalent calls (eqv: the same sequence at the same place).
4. Write each call's links to LOCAL_LINKED_BY and its mate's to REMOTE_LINKED_BY. A call with QUAL below
   --min_qual gets the qual filter, unless it or its mate is in an asm, insertion, inv or dsb link.
5. Join linked insertions: two linked single breakends become one breakpoint (MATEID, EVENT and a joined ALT).
   Both sides get the summed QUAL; they pass when either side passes, otherwise they get the union of their
   filters.
"""

from __future__ import annotations

import argparse
import bisect
import functools
import logging
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import parasail
import pysam
from Bio.Seq import reverse_complement
from ugbio_sv.breakpoints import (
    BND_ALT,
    BreakendRange,
    breakpoint_breakends,
    check_breakends,
    info_first,
    single_breakends,
    write_vcf,
)
from ugbio_sv.geometry import REF_SKIP, REFPAIR_MAX_GAP, parse_cigar, ref_length

logger = logging.getLogger("sv_link")

# thresholds: the GRIDSS defaults
MIN_QUAL = 350
SINGLE_BREAKEND_MULTIPLIER = 1000 / 350
SHORT_EVENT_SIZE_THRESHOLD = 1000
MAX_ALLOWABLE_SHORT_EVENT_STRAND_BIAS = 0.95
MIN_AF = 0.005
MIN_EVENT_SIZE = 30
LINK_MAXGAP = 35  # gridss.dsb.maxgap = insertion.maxgap = inversion.maxgap
MIN_RESCUE_PORTION = 0.25
EQV_MAXGAP = 5
EQV_MIN_ANCHOR_BASES = 20
EQV_MAX_PER_BASE_EDIT_DISTANCE = 0.1
INS_JOIN = "NNNNNNNNNN"

NEW_INFO = (
    (
        "TAF",
        ".",
        "Float",
        "Allele fraction of the sample: VF / (VF + REF + REFPAIR), BVF for single breakends, without REFPAIR for "
        "DEL/DUP shorter than {refpair_max_gap} bp; this side and partner side for breakpoints",
    ),
    ("LOCAL_LINKED_BY", ".", "String", "Breakend linking information"),
    ("REMOTE_LINKED_BY", ".", "String", "Partner breakend linking information"),
)
NEW_FILTERS = (  # the FILTERs sv_link writes
    ("imprecise", "Imprecise variant"),
    ("strand_bias", "Short event with excessive strand bias in split reads/soft clipped reads overlapping breakpoint"),
    ("af", "Variant allele fraction too low (gridss.min_af)"),
    ("LongPolyC", "Single breakend containing long polyC or polyG run. Likely to be an NovaSeq artefact."),
    ("cohortMinSize", "Variant is smaller than the minimum event size considered for this cohort"),
    ("qual", "Variant quality score"),
)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein (edit) distance: a substitution, insertion or deletion costs 1."""
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    return -parasail.nw(a, b, 1, 1, _edit_matrix()).score


@functools.cache
def _edit_matrix():
    """parasail scores for ``edit_distance``: 0 for the same letter, -1 for different ones, over the IUPAC nucleotide
    codes."""
    return parasail.matrix_create("ACGTNMRWSYKVHDB", 0, -1)


def support_cigar_width(sc: str) -> int:
    """Reference bases of an SC support CIGAR, without the N of the break interval: the anchor length of a call."""
    cigar = parse_cigar(sc)
    return ref_length(cigar) - sum(n for op, n in cigar if op == REF_SKIP)


@dataclass
class Link:
    """One call of a link. The calls with the same ``label`` (asm ``<assembly>/<offset>``, ``bebeins<n>``,
    ``bpbeins<n>``, ``inv<n>``, ``dsb<n>``, ``eqv<n>``) are linked together."""

    call: str  # record ID
    label: str
    has_pair: bool = False  # a single breakend whose insertion link has its other side
    assembly: str | None = None  # the assembly of an asm link


class Hit(NamedTuple):
    """Two nearby breakends (indices into a breakend list) and their QUALs."""

    query: int
    subject: int
    query_qual: float
    subject_qual: float


def find_overlaps(
    query: list[BreakendRange], subject: list[BreakendRange], maxgap: int, *, strand: str
) -> list[tuple[int, int]]:
    """Pairs (query index, subject index) of breakends on the same contig that are at most ``maxgap`` bases apart
    (0: adjacent or overlapping), with ``strand`` "any", "same" (``*`` matches both) or "opposite".
    Sorted by query index, then subject index."""
    by_chrom: dict[str, list[int]] = defaultdict(list)
    for j, b in enumerate(subject):
        by_chrom[b.chrom].append(j)
    index = {}
    for chrom, js in by_chrom.items():
        js.sort(key=lambda j: subject[j].start)
        index[chrom] = (js, [subject[j].start for j in js], max(subject[j].end - subject[j].start for j in js))
    hits = []
    for i, q in enumerate(query):
        entry = index.get(q.chrom)
        if entry is None:
            continue
        js, starts, max_width = entry
        lo = bisect.bisect_left(starts, q.start - maxgap - 1 - max_width)
        hi = bisect.bisect_right(starts, q.end + maxgap + 1)
        found = []
        for k in range(lo, hi):
            s = subject[js[k]]
            # gap between the ranges: 0 when adjacent, negative when overlapping
            if max(q.start, s.start) - min(q.end, s.end) - 1 > maxgap:
                continue
            if (
                strand == "any"
                or (q.strand != s.strand) == (strand == "opposite")
                or (strand == "same" and "*" in (q.strand, s.strand))
            ):
                found.append(js[k])
        hits.extend((i, j) for j in sorted(found))
    return hits


def _keep_best(hits: list[Hit], group: Callable[[Hit], int], score: Callable[[Hit], float]) -> list[Hit]:
    """The hits with the highest ``score`` among the hits of the same ``group`` (all of them on ties), in order."""
    best: dict[int, float] = {}
    for h in hits:
        g = group(h)
        if g not in best or score(h) > best[g]:
            best[g] = score(h)
    return [h for h in hits if score(h) == best[group(h)]]


def _best_partners(hits: list[Hit]) -> list[Hit]:
    """Each query breakend keeps its highest QUAL subjects, then each subject its highest QUAL queries."""
    hits = _keep_best(hits, group=lambda h: h.query, score=lambda h: h.subject_qual)
    return _keep_best(hits, group=lambda h: h.subject, score=lambda h: h.query_qual)


def _numbered_links(prefix: str, hits: list, *members: Callable) -> list[Link]:
    """One link per hit, labelled ``<prefix>1``, ``<prefix>2``... Each of ``members`` gives one call of a hit. The
    links are listed member by member (the first call of every hit, then the second...), each (call, label) once."""
    labels = [f"{prefix}{k + 1}" for k in range(len(hits))]
    unique = dict.fromkeys((member(h), label) for member in members for h, label in zip(hits, labels, strict=True))
    return [Link(call, label) for call, label in unique]


def _links_of_size(links: list[Link], size: int) -> list[Link]:
    """The links with exactly ``size`` calls."""
    count = Counter(link.label for link in links)
    return [link for link in links if count[link.label] == size]


def _mate(rec: pysam.VariantRecord) -> str | None:
    """The mate ID of a breakpoint, None for a single breakend."""
    return info_first(rec, "MATEID")


class Linker:
    """Links and filters the calls of one germline sample (the steps of the module docstring).

    It drops breakpoints whose mate is missing and keeps the FILTER of each call in ``filters`` while the steps run.
    ``run()`` runs all steps and returns the records with their new INFO, QUAL and FILTER.
    """

    def __init__(
        self,
        header: pysam.VariantHeader,
        records: list[pysam.VariantRecord],
        reference: pysam.FastaFile,
        min_qual: float = MIN_QUAL,
        refpair_max_gap: int = REFPAIR_MAX_GAP,
    ):
        self.header = header
        self.reference = reference
        self.min_qual = min_qual
        self.refpair_max_gap = refpair_max_gap
        check_breakends(records)
        names = {r.id for r in records}
        # hard filter unpaired breakpoints
        self.records = [r for r in records if _mate(r) is None or _mate(r) in names]
        self.by_name = {r.id: r for r in self.records}
        self.filters: dict[str, list[str]] = {r.id: [] for r in self.records}  # FILTER by record ID; empty: PASS

    # ----- helpers -----
    def passes_final_filters(
        self, rec: pysam.VariantRecord, *, include_existing: bool = True, has_pair: bool = False
    ) -> bool:
        """Whether a call passes the final QUAL cut: QUAL >= ``min_qual``, times SINGLE_BREAKEND_MULTIPLIER for a single
        breakend not linked into a pair. With ``include_existing`` its input FILTER must also be PASS."""
        if include_existing and any(f != "PASS" for f in rec.filter.keys()):
            return False
        qual = rec.qual
        if qual is None:
            return False
        if _mate(rec) is None and not has_pair:
            return qual >= self.min_qual * SINGLE_BREAKEND_MULTIPLIER
        return qual >= self.min_qual

    def _add_filter(self, name: str, flt: str) -> None:
        self.filters[name].append(flt)

    # ----- step 1: clean up -----
    def align_breakpoints(self) -> None:
        """Move each breakpoint to the centre of its CIPOS interval (the partner position in ALT moves with it), shift
        CIPOS / IHOMPOS by the same amount, drop CIRPOS, and take REF from the reference."""
        for rec in self.records:
            cipos = rec.info.get("CIPOS")
            a = rec.alts[0]
            # ALT t]p] or [p[t: both breakends on the same strand (an inversion), so the partner interval is mirrored:
            # when this side moves by adjust, the partner moves by -adjust
            same_strand = a.startswith("[") or a.endswith("]")
            if cipos is None:
                adjust = None
            else:
                lo, hi = cipos
                target = lo + (hi - lo) / 2.0
                mate = _mate(rec)
                is_higher = mate is not None and rec.id < mate
                adjust = math.ceil(target) if is_higher and same_strand else math.floor(target)
            if adjust and ("[" in a or "]" in a):  # a single breakend keeps POS; only its CIPOS / IHOMPOS move
                m = BND_ALT.match(a)
                if m is None:
                    raise ValueError(f"{rec.id}: cannot parse ALT {a}")
                pre, chrom, pos, bracket, post = m.group("pre", "chrom", "pos", "b2", "post")
                partner_pos = int(pos) + (-adjust if same_strand else adjust)
                rec.alts = ("N" * len(pre) + bracket + chrom + ":" + str(partner_pos) + bracket + "N" * len(post),)
                rec.pos += adjust
            for key in ("CIPOS", "IHOMPOS"):
                _shift_info(rec, key, adjust)
            rec.info.pop("CIRPOS", None)
            rec.ref = self.reference.fetch(rec.chrom, rec.pos - 1, rec.pos).upper()

    # ----- step 2: allele fraction and filters -----
    def _af(self, rec: pysam.VariantRecord, support_key: str, *, include_ref_pair: bool) -> float:
        """Allele fraction of the first sample: support / (support + REF [+ REFPAIR])."""
        g = rec.samples[0]
        support, ref = g.get(support_key), g.get("REF")
        refpair = g.get("REFPAIR") if include_ref_pair else 0
        if None in (support, ref, refpair):
            raise ValueError(f"{rec.id}: missing {support_key}/REF/REFPAIR")
        total = support + ref + refpair
        return 0.0 if total == 0 else support / total

    def breakend_filters(self, singles: list[BreakendRange]) -> None:
        """TAF and the filters of single breakends: af, imprecise, LongPolyC (16 C or 16 G in the inserted bases) and
        cohortMinSize (fewer than MIN_EVENT_SIZE inserted bases)."""
        for b in singles:
            rec = self.records[b.rec]
            af = self._af(rec, "BVF", include_ref_pair=True)
            rec.info["TAF"] = round(af, 5)
            f = []
            if af < MIN_AF:
                f.append("af")
            if "IMPRECISE" in rec.info:
                f.append("imprecise")
            if "C" * 16 in b.ins_seq or "G" * 16 in b.ins_seq:
                f.append("LongPolyC")
            if len(b.ins_seq) < MIN_EVENT_SIZE:
                f.append("cohortMinSize")
            self.filters[rec.id] = f

    def breakpoint_filters(self, breakpoints: list[BreakendRange]) -> None:
        """TAF (this side, partner side) and the filters of breakpoints: strand_bias (short DEL/DUP with a strand bias
        above MAX_ALLOWABLE_SHORT_EVENT_STRAND_BIAS) and cohortMinSize (DEL/DUP/INS shorter than MIN_EVENT_SIZE).
        REFPAIR is left out of the AF of a DEL/DUP shorter than ``refpair_max_gap``."""
        by_name = {b.name: b for b in breakpoints}
        af = {}
        for b in breakpoints:
            p = by_name[b.partner]
            short = _is_short_deldup(b, p, self.refpair_max_gap)
            af[b.name] = round(self._af(self.records[b.rec], "VF", include_ref_pair=not short), 5)
        for b in breakpoints:
            rec = self.records[b.rec]
            p = by_name[b.partner]
            rec.info["TAF"] = (af[b.name], af[b.partner])
            f = []
            sb = rec.info.get("SB")
            short = _is_short_deldup(b, p, SHORT_EVENT_SIZE_THRESHOLD)
            if sb is not None and short and max(sb, 1 - sb) > MAX_ALLOWABLE_SHORT_EVENT_STRAND_BIAS:
                f.append("strand_bias")
            event = _gridss_event_type(b, p)
            svlen = abs(b.start - p.start) + len(b.ins_seq) + (-1 if event in ("DEL", "INS") else 1)
            if event in ("DEL", "DUP", "INS") and svlen < MIN_EVENT_SIZE:
                f.append("cohortMinSize")
            self.filters[rec.id] = f

    def imprecise_filter(self) -> None:
        """The imprecise filter: calls flagged IMPRECISE, and calls whose assemblies have no read that crosses the
        break (ASSR for a breakpoint, BASSR for a single breakend: split, soft-clipped or indel reads in the
        assemblies). Without such reads the exact position of the break is not known."""
        for rec in self.records:
            precise = (rec.info["ASSR"] if _mate(rec) is not None else rec.info["BASSR"]) > 0
            if "IMPRECISE" in rec.info or not precise:
                self._add_filter(rec.id, "imprecise")

    # ----- step 3: links -----
    def assembly_links(self) -> list[Link]:
        """Assembly links. An assembly contig aligned in pieces (A -> B -> C) gives one call per junction, and the two
        calls around piece B come from the same place of the contig. BEID lists the assembly contigs that support a
        call and BEIDL where on each contig's split alignment the call is, so an assembly position (BEID/BEIDL) shared
        by exactly two calls that join two different breakpoints is a link. The links of an assembly are kept when at
        least one of its calls passes the final filters. Single breakends with fewer than two assemblies
        (AS + RAS + CAS) take no part."""
        links = []
        for rec in self.records:
            beid, beidl = rec.info.get("BEID", ()), rec.info.get("BEIDL", ())
            if len(beid) != len(beidl):
                raise ValueError(f"{rec.id}: BEID and BEIDL differ in length")
            if _mate(rec) is None and rec.info["AS"] + rec.info["RAS"] + rec.info["CAS"] < 2:  # noqa: PLR2004
                continue
            for assembly, offset in zip(beid, beidl, strict=True):
                # an assembly position, written to LOCAL_LINKED_BY as <assembly>/<offset>
                links.append(Link(rec.id, f"{assembly}/{offset}", assembly=assembly))
        links = _links_of_size(links, 2)
        calls = defaultdict(set)  # both breakends of the linked breakpoints
        for link in links:
            mate = _mate(self.by_name[link.call])
            if mate is not None:
                calls[link.label] |= {link.call, mate}
        # drop self links: an assembly with one junction gives both sides of that breakpoint the same position
        self_links = {label for label, names in calls.items() if len(names) != 4}  # noqa: PLR2004
        links = [link for link in links if link.label not in self_links]
        passing = {link.assembly for link in links if self.passes_final_filters(self.by_name[link.call])}
        return [link for link in links if link.assembly in passing]

    def _with_a_passing_call(self, links: list[Link], *, use_has_pair: bool = False) -> list[Link]:
        """The links in which at least one call passes the final filters (with ``use_has_pair``, a single breakend
        linked into a pair needs only the breakpoint QUAL)."""
        passing = defaultdict(bool)
        for link in links:
            passing[link.label] |= self.passes_final_filters(
                self.by_name[link.call], has_pair=use_has_pair and link.has_pair
            )
        return [link for link in links if passing[link.label]]

    def _facing_hits(self, query: list[BreakendRange], subject: list[BreakendRange]) -> list[Hit]:
        """The query and subject breakends within LINK_MAXGAP of each other on opposite strands, with their QUALs."""
        return [
            Hit(q, s, self.records[query[q].rec].qual, self.records[subject[s].rec].qual)
            for q, s in find_overlaps(query, subject, LINK_MAXGAP, strand="opposite")
        ]

    def breakend_insertion_links(self, singles: list[BreakendRange]) -> list[Link]:
        """Insertions made of two single breakends facing each other within LINK_MAXGAP: each side keeps its highest
        QUAL partner, and only pairs that chose each other are linked (bebeinsN)."""
        hits = _best_partners(self._facing_hits(singles, singles))
        queries, subjects = {h.query for h in hits}, {h.subject for h in hits}
        hits = [h for h in hits if h.query in subjects and h.subject in queries and h.query < h.subject]
        links = _numbered_links("bebeins", hits, lambda h: singles[h.query].name, lambda h: singles[h.subject].name)
        count = Counter(link.label for link in links)
        for link in links:
            link.has_pair = count[link.label] > 1 and _mate(self.by_name[link.call]) is None
        return self._with_a_passing_call(links, use_has_pair=True)

    def breakpoint_breakend_insertion_links(
        self, breakpoints: list[BreakendRange], singles: list[BreakendRange]
    ) -> list[Link]:
        """Insertions made of a breakpoint and a single breakend facing each other within LINK_MAXGAP, each keeping its
        highest QUAL partner (bpbeinsN)."""
        hits = _best_partners(self._facing_hits(breakpoints, singles))
        links = _numbered_links("bpbeins", hits, lambda h: breakpoints[h.query].name, lambda h: singles[h.subject].name)
        return self._with_a_passing_call(links)

    def inversion_links(self, breakpoints: list[BreakendRange]) -> list[Link]:
        """Simple inversions: two inversion breakpoints (both breakends on the same strand) whose breakends face each
        other within LINK_MAXGAP at both ends (invN)."""
        by_name = {b.name: b for b in breakpoints}
        inversions = [
            b for b in breakpoints if b.strand == by_name[b.partner].strand and b.chrom == by_name[b.partner].chrom
        ]
        index = {b.name: i for i, b in enumerate(inversions)}
        partners = [by_name[b.partner] for b in inversions]
        partners_near = set(find_overlaps(partners, partners, LINK_MAXGAP, strand="any"))
        hits = [h for h in self._facing_hits(inversions, inversions) if (h.query, h.subject) in partners_near]
        hits = _best_partners(hits)
        hits = [h for h in hits if h.query < h.subject and h.query < index[inversions[h.query].partner]]
        links = _numbered_links(
            "inv",
            hits,
            lambda h: inversions[h.query].name,
            lambda h: inversions[h.query].partner,
            lambda h: inversions[h.subject].name,
            lambda h: inversions[h.subject].partner,
        )
        return self._with_a_passing_call(links)

    def dsb_links(self, breakpoints: list[BreakendRange]) -> list[Link]:
        """Double strand breaks: two breakpoints whose breakends face each other within LINK_MAXGAP, each without
        another such neighbour (dsbN)."""
        hits = self._facing_hits(breakpoints, breakpoints)
        n_query, n_subject = Counter(h.query for h in hits), Counter(h.subject for h in hits)
        hits = [
            h
            for h in hits
            if n_query[h.query] == 1
            and n_subject[h.subject] == 1
            and breakpoints[h.query].partner != breakpoints[h.subject].name
            and h.query < h.subject
        ]
        links = _numbered_links("dsb", hits, lambda h: breakpoints[h.query].name, lambda h: breakpoints[h.subject].name)
        return self._with_a_passing_call(links)

    def event_links(self, links: list[Link]) -> tuple[list[Link], dict[str, float]]:
        """The insertion, inversion and dsb links that keep both sides (each side with at least MIN_RESCUE_PORTION of
        the other's fragments, or a poly-A run), and the summed QUAL of each linked insertion by label."""
        by_label: dict[str, list[Link]] = defaultdict(list)
        for link in links:
            by_label[link.label].append(link)
        kept, insertion_qual = set(), {}
        for label, group in by_label.items():
            recs = [self.by_name[link.call] for link in group]
            fragments = [rec.info["BVF"] if _mate(rec) is None else rec.info["VF"] for rec in recs]
            poly_a = any("A" * 16 in rec.alts[0] for rec in recs)
            if min(fragments) >= MIN_RESCUE_PORTION * max(fragments) or poly_a:
                kept.add(label)
            qual = sum(rec.qual for rec in recs) if any(link.has_pair for link in group) else 0
            if qual != 0:
                insertion_qual[label] = qual
        links = _links_of_size([link for link in links if link.label in kept], 2)
        return links, {label: q for label, q in insertion_qual.items() if label in {link.label for link in links}}

    def equivalent_links(
        self, breakpoints: list[BreakendRange], singles: list[BreakendRange], rescue: set[str]
    ) -> list[Link]:
        """Equivalent calls (eqvN): two calls at the same place (within EQV_MAXGAP, same strand) whose inserted bases
        plus partner anchor sequence differ by at most EQV_MAX_PER_BASE_EDIT_DISTANCE edits per base. Both must pass the
        final filters or be in ``rescue`` (kept by another link)."""
        breakends = breakpoints + singles
        by_name = {b.name: b for b in breakpoints}
        width = {b.name: support_cigar_width(self.records[b.rec].info["SC"]) for b in breakends}
        lengths = dict(zip(self.reference.references, self.reference.lengths, strict=True))
        sequences = []  # inserted bases + partner anchor, read away from the break
        for b in breakends:
            anchor = ""
            if b.partner is not None:
                n = max(EQV_MIN_ANCHOR_BASES, width[b.partner] - 1)
                p = by_name[b.partner]
                start, end = (p.start - n + 1, p.end) if p.strand == "+" else (p.start, p.end + n - 1)
                if p.chrom in lengths and start >= 1 and end <= lengths[p.chrom]:
                    anchor = self.reference.fetch(p.chrom, start - 1, end).upper()
                    if p.strand == "+":
                        anchor = reverse_complement(anchor)
            sequences.append(b.ins_seq + anchor if b.strand == "+" else reverse_complement(anchor + b.ins_seq))
        pairs = []
        for q, s in find_overlaps(breakends, breakends, EQV_MAXGAP, strand="same"):
            if q >= s or breakends[q].name == breakends[s].partner:
                continue
            length = min(len(sequences[q]), len(sequences[s]))
            if length == 0:
                continue
            if edit_distance(sequences[q][:length], sequences[s][:length]) / length <= EQV_MAX_PER_BASE_EDIT_DISTANCE:
                pairs.append((breakends[q].name, breakends[s].name))
        links = _numbered_links("eqv", pairs, lambda pair: pair[1], lambda pair: pair[0])
        links = [link for link in links if self.passes_final_filters(self.by_name[link.call]) or link.call in rescue]
        return _links_of_size(links, 2)

    # ----- run -----
    def run(self) -> list[pysam.VariantRecord]:  # noqa: C901
        """Run all steps (see the module docstring) and return the records with their new INFO, QUAL and FILTER."""
        header, records = self.header, self.records
        self.align_breakpoints()
        for key, number, typ, description in NEW_INFO:
            if key not in header.info:
                header.info.add(key, number, typ, description.format(refpair_max_gap=self.refpair_max_gap))
        for key, description in NEW_FILTERS:
            if key not in header.filters:
                header.filters.add(key, None, None, description)

        singles = single_breakends(records)
        self.breakend_filters(singles)
        breakpoints = breakpoint_breakends(records)
        self.breakpoint_filters(breakpoints)
        self.imprecise_filter()

        assembly = self.assembly_links()
        events, insertion_qual = self.event_links(
            self.breakend_insertion_links(singles)
            + self.breakpoint_breakend_insertion_links(breakpoints, singles)
            + self.inversion_links(breakpoints)
            + self.dsb_links(breakpoints)
        )
        partner = {b.name: b.partner for b in breakpoints}
        rescue = {link.call for link in assembly + events}  # calls kept by a link, with their mates
        rescue |= {partner[call] for call in rescue if call in partner}
        equivalent = self.equivalent_links(breakpoints, singles, rescue)

        labels: dict[str, list[str]] = defaultdict(list)
        for link in assembly + events + equivalent:
            labels[link.call].append(link.label)
        local = {call: ",".join(v) for call, v in labels.items()}
        for rec in records:  # calls without links get no LOCAL_LINKED_BY / REMOTE_LINKED_BY
            if rec.id in local:
                rec.info["LOCAL_LINKED_BY"] = local[rec.id]
            if _mate(rec) in local:
                rec.info["REMOTE_LINKED_BY"] = local[_mate(rec)]
        for rec in records:
            if not self.passes_final_filters(rec, include_existing=False) and rec.id not in rescue:
                self._add_filter(rec.id, "qual")
        self._join_linked_breakends(records, local)
        self._insertion_qual_and_filters(events, insertion_qual)
        for rec in records:
            rec.filter.clear()
            for flt in dict.fromkeys(self.filters[rec.id]) or ("PASS",):
                rec.filter.add(flt)
        return records

    def _join_linked_breakends(self, records: list[pysam.VariantRecord], local: dict[str, str]) -> None:
        """A pair of single breakends linked together becomes one breakpoint."""
        linked = [rec for rec in records if _mate(rec) is None and rec.id in local]
        first = [local[rec.id].split(",", 1)[0] for rec in linked]
        alts = [rec.alts[0] for rec in linked]
        mate: list[str | None] = [None] * len(linked)
        groups: dict[str, list[int]] = defaultdict(list)
        for k, lb in enumerate(first):
            groups[lb].append(k)
        for idx in groups.values():
            if len(idx) != 2:  # noqa: PLR2004
                continue
            a, b = idx
            mate[a], mate[b] = linked[b].id, linked[a].id
            # the joined ALT names the partner contig, also for breakends on different contigs
            joined = f"{linked[a].alts[0]}{INS_JOIN}{linked[b].alts[0]}"
            alts[a] = f"{joined}[{linked[b].chrom}:{linked[b].pos}["
            alts[b] = f"]{linked[a].chrom}:{linked[a].pos}]{joined}"
        for k, rec in enumerate(linked):
            rec.alts = (alts[k],)
            if mate[k] is None:
                rec.info.pop("EVENT", None)  # a linked breakend without a pair is not an event
            else:
                rec.info["EVENT"] = first[k]
                rec.info["MATEID"] = mate[k]

    def _insertion_qual_and_filters(self, links: list[Link], insertion_qual: dict[str, float]) -> None:
        """Linked insertions (the labels in ``insertion_qual``): both sides get the summed QUAL; they PASS when either
        side passes, otherwise they get the union of the filters of both sides."""
        insertions = [link for link in links if link.label in insertion_qual]
        qual: dict[str, float] = {}
        for link in insertions:
            qual.setdefault(
                link.call, insertion_qual[link.label]
            )  # a breakend in two linked insertions keeps the first
        for call, q in qual.items():
            self.by_name[call].qual = q
        sides: dict[str, list[list[str]]] = defaultdict(list)
        for link in insertions:
            sides[link.label].append(self.filters[link.call])
        for label in sorted(sides):
            passes = any(not side for side in sides[label])
            value = [] if passes else list(dict.fromkeys(f for side in sides[label] for f in side))
            for link in insertions:
                if link.label == label:
                    self.filters[link.call] = value


def _shift_info(rec: pysam.VariantRecord, key: str, adjust: int | None) -> None:
    """Shift an INFO interval (CIPOS, IHOMPOS) by ``-adjust`` when the position moves by ``adjust``; drop it when
    ``adjust`` is None (the record has no CIPOS)."""
    values = rec.info.get(key)
    if values is None:
        return
    if adjust is None:
        rec.info.pop(key)  # without CIPOS there is no centre to shift to: drop the value
        return
    rec.info[key] = tuple(v - adjust for v in values)


def _is_short_deldup(b: BreakendRange, p: BreakendRange, size: int) -> bool:
    """Whether a breakpoint is a DEL or DUP (opposite strands, same contig) shorter than ``size``."""
    return b.strand != p.strand and b.chrom == p.chrom and abs(b.start - p.start) < size


def _gridss_event_type(b: BreakendRange, p: BreakendRange) -> str:
    """Event type of a breakpoint for the filters: ITX (other contig), INS (inserted bases >= 70% of the distance),
    INV (same strand), else DEL or DUP."""
    if b.chrom != p.chrom:
        return "ITX"
    if len(b.ins_seq) >= abs(b.start - p.start) * 0.7:
        return "INS"
    if b.strand == p.strand:
        return "INV"
    return "DEL" if (b.start < p.start) != (b.strand == "-") else "DUP"


def run(args: argparse.Namespace) -> str:
    """Link the ``--input`` VCF and write ``--fulloutput``; returns its path."""
    with pysam.VariantFile(args.input) as vcf:
        header, records = vcf.header, list(vcf)
    reference = pysam.FastaFile(args.ref)
    linker = Linker(header, records, reference, args.min_qual, args.refpair_max_gap)
    out = linker.run()
    path = write_vcf(args.fulloutput, header, out)
    logger.info("%d records written to %s", len(out), path)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="sv_link", description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, help="Annotated GRIDSS VCF (sv_annotate)")
    p.add_argument("--fulloutput", required=True, help="Output VCF (.vcf.gz: bgzip-compressed, with a .tbi index)")
    p.add_argument("--ref", required=True, help="Reference FASTA (indexed): REF bases and equivalent call links")
    p.add_argument(
        "--min_qual",
        type=float,
        default=MIN_QUAL,
        help="Minimum QUAL of the final filter; calls below it get FILTER qual unless rescued by a link "
        "(single breakends: x1000/350). Default %(default)s",
    )
    p.add_argument(
        "--refpair_max_gap",
        type=int,
        default=REFPAIR_MAX_GAP,
        help="The allele fraction leaves out REFPAIR for a DEL/DUP shorter than this; use the sv_annotate value. "
        "Default %(default)s",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
