"""Link the breakends of a germline annotated VCF (sv_annotate) into events and apply the final filters.

1. Drop breakpoints whose mate is missing; move each breakpoint to the centre of its confidence interval and take
   REF from the reference.
2. Allele fraction (TAF) and the call filters: af, imprecise, LongPolyC (single breakends with a long poly-C/G
   run), strand_bias (short DEL/DUP) and cohortMinSize (events shorter than 30 bp).
3. Links between calls: a shared assembly (asm), an insertion made of two single breakends (bebeins) or of a
   breakpoint and a single breakend (bpbeins), a simple inversion (inv), a double strand break (dsb), and
   equivalent calls (eqv: the same sequence at the same place).
4. LOCAL_LINKED_BY / REMOTE_LINKED_BY, and the qual filter for calls below --min_qual that no link rescues.
5. Two linked single breakends become one breakpoint (MATEID, EVENT, joined ALT); both sides of a linked insertion
   get the summed QUAL and the union of their filters.

Replaces GRIDSS link_breakpoints.R on the germline path (no panel of normals, no somatic filters).
"""

from __future__ import annotations

import argparse
import bisect
import functools
import logging
import math
import sys
from collections import defaultdict
from dataclasses import dataclass

import parasail
import pysam
from Bio.Seq import reverse_complement
from ugbio_sv.breakpoints import BND_ALT, BreakendRange, alt, breakpoint_ranges, info_first, write_vcf
from ugbio_sv.geometry import REF_SKIP, parse_cigar, ref_length

logger = logging.getLogger("sv_link")

# thresholds: the GRIDSS defaults (gridss.config.R)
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
        "Overall unadjusted allele fraction of tumour samples (not weighted by sample depth, nor purity adjusted)",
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
    return parasail.matrix_create("ACGTNMRWSYKVHDB", 0, -1)


def support_cigar_width(sc: str) -> int:
    """Reference bases of an SC support CIGAR, without the N of the break interval: the anchor length of a call."""
    cigar = parse_cigar(sc)
    return ref_length(cigar) - sum(n for op, n in cigar if op == REF_SKIP)


@dataclass
class LinkRow:
    source: str
    linked_by: str
    has_pair: bool | None = None


def find_overlaps(
    query: list[BreakendRange], subject: list[BreakendRange], maxgap: int, *, ignore_strand: bool
) -> list[tuple[int, int]]:
    """Pairs (query index, subject index) of breakends on the same contig that are at most ``maxgap`` bases apart
    (0: adjacent or overlapping) and, unless ``ignore_strand``, on the same strand (``*`` matches both).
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
            if ignore_strand or q.strand == s.strand or "*" in (q.strand, s.strand):
                found.append(js[k])
        hits.extend((i, j) for j in sorted(found))
    return hits


def _top1(rows: list[tuple], group: int, weight: int) -> list[tuple]:
    """The rows with the highest ``weight`` in their ``group`` (all of them on ties), in input order."""
    best: dict = {}
    for r in rows:
        if r[group] not in best or r[weight] > best[r[group]]:
            best[r[group]] = r[weight]
    return [r for r in rows if r[weight] == best[r[group]]]


def _distinct(rows: list[LinkRow]) -> list[LinkRow]:
    """The rows without repeated (source, linked_by) pairs, in order (the first one kept)."""
    seen = set()
    out = []
    for r in rows:
        if (r.source, r.linked_by) not in seen:
            seen.add((r.source, r.linked_by))
            out.append(r)
    return out


def _mate(rec: pysam.VariantRecord) -> str | None:
    return info_first(rec, "MATEID")


class Linker:
    def __init__(
        self,
        header: pysam.VariantHeader,
        records: list[pysam.VariantRecord],
        reference: pysam.FastaFile | None,
        min_qual: float = MIN_QUAL,
    ):
        self.header = header
        self.reference = reference
        self.min_qual = min_qual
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

    # ----- 1. align_breakpoints -----
    def align_breakpoints(self) -> None:
        """Move each breakpoint to the centre of its CIPOS interval (the partner position in ALT moves with it), shift
        CIPOS / IHOMPOS by the same amount, drop CIRPOS, and take REF from the reference."""
        ref_names = set(self.reference.references) if self.reference is not None else set()
        for rec in self.records:
            cipos = rec.info.get("CIPOS")
            a = alt(rec)
            # both breakends on the same strand (inversion): [p[t and t]p
            opposite = a.startswith("[") or a.endswith("]")
            if cipos is None:
                adjust = None
            else:
                lo, hi = cipos
                target = lo + (hi - lo) / 2.0
                is_higher = _mate(rec) is not None and rec.id < _mate(rec)
                adjust = math.ceil(target) if is_higher and opposite else math.floor(target)
            if adjust and ("[" in a or "]" in a):  # a single breakend keeps POS; only its CIPOS / IHOMPOS move
                m = BND_ALT.match(a)
                if m is None:
                    raise ValueError(f"{rec.id}: cannot parse ALT {a}")
                pre, chrom, pos, bracket, post = m.group("pre", "chrom", "pos", "b2", "post")
                partner_pos = int(pos) + (-adjust if opposite else adjust)
                rec.alts = ("N" * len(pre) + bracket + chrom + ":" + str(partner_pos) + bracket + "N" * len(post),)
                rec.pos += adjust
            for key in ("CIPOS", "IHOMPOS"):
                _shift_info(rec, key, adjust)
            rec.info.pop("CIRPOS", None)
            if self.reference is not None and rec.chrom in ref_names:
                rec.ref = self.reference.fetch(rec.chrom, rec.pos - 1, rec.pos).upper()

    # ----- 2. allele fraction and filters -----
    def _af(self, rec: pysam.VariantRecord, support_key: str, *, include_ref_pair: bool) -> float:
        """Allele fraction of the first sample: support / (support + REF [+ REFPAIR])."""
        g = rec.samples[0]
        support, ref = g.get(support_key), g.get("REF")
        refpair = g.get("REFPAIR") if include_ref_pair else 0
        if None in (support, ref, refpair):
            raise ValueError(f"{rec.id}: missing {support_key}/REF/REFPAIR")
        total = support + ref + refpair
        return 0.0 if total == 0 else support / total

    def breakend_filters(self, begr: list[BreakendRange]) -> None:
        """TAF and the filters of single breakends: af, imprecise, LongPolyC (16 C or 16 G in the inserted bases) and
        cohortMinSize (fewer than MIN_EVENT_SIZE inserted bases)."""
        for b in begr:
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

    def breakpoint_filters(self, bpgr: list[BreakendRange]) -> None:
        """TAF (this side, partner side) and the filters of breakpoints: strand_bias (short DEL/DUP with a strand bias
        above MAX_ALLOWABLE_SHORT_EVENT_STRAND_BIAS) and cohortMinSize (DEL/DUP/INS shorter than MIN_EVENT_SIZE).
        REFPAIR is left out of the AF of short DEL/DUP."""
        by_name = {b.name: b for b in bpgr}
        af = {}
        for b in bpgr:
            p = by_name[b.partner]
            af[b.name] = round(self._af(self.records[b.rec], "VF", include_ref_pair=not _is_short_deldup(b, p)), 5)
        for b in bpgr:
            rec = self.records[b.rec]
            p = by_name[b.partner]
            rec.info["TAF"] = (af[b.name], af[b.partner])
            f = []
            sb = rec.info.get("SB")
            if sb is not None and _is_short_deldup(b, p) and max(sb, 1 - sb) > MAX_ALLOWABLE_SHORT_EVENT_STRAND_BIAS:
                f.append("strand_bias")
            event = _gridss_event_type(b, p)
            svlen = abs(b.start - p.start) + len(b.ins_seq) + (-1 if event in ("DEL", "INS") else 1)
            if event in ("DEL", "DUP", "INS") and svlen < MIN_EVENT_SIZE:
                f.append("cohortMinSize")
            self.filters[rec.id] = f

    def imprecise_filter(self) -> None:
        """The imprecise filter: IMPRECISE calls, and calls without reads rematched across the break."""
        for rec in self.records:
            # precise: reads were rematched across the break
            precise = (rec.info["ASSR"] if _mate(rec) is not None else rec.info["BASSR"]) > 0
            if "IMPRECISE" in rec.info or not precise:
                self._add_filter(rec.id, "imprecise")

    # ----- 3. links -----
    def assembly_links(self) -> list[LinkRow]:
        """Calls linked by a shared assembly (BEID/BEIDL): an assembly position shared by exactly two calls that join
        two different breakpoints, in groups of one assembly where at least one call passes the final filters. Single
        breakends with fewer than two assemblies (AS + RAS + CAS) take no part."""
        rows = []
        for rec in self.records:
            beid, beidl = rec.info.get("BEID", ()), rec.info.get("BEIDL", ())
            if len(beid) != len(beidl):
                raise ValueError(f"{rec.id}: BEID and BEIDL differ in length")
            if _mate(rec) is None and rec.info["AS"] + rec.info["RAS"] + rec.info["CAS"] < 2:  # noqa: PLR2004
                continue
            rows.extend(LinkRow(rec.id, f"{a}/{o}") for a, o in zip(beid, beidl, strict=True))
        count = defaultdict(int)
        for r in rows:
            count[r.linked_by] += 1
        rows = [r for r in rows if count[r.linked_by] == 2]  # noqa: PLR2004
        ids = defaultdict(set)
        for r in rows:
            mate = _mate(self.by_name[r.source])
            if mate is not None:
                ids[r.linked_by] |= {r.source, mate}
        # exclude_self_links: links that do not join two different breakpoints
        self_links = {lb for lb, names in ids.items() if len(names) != 4}  # noqa: PLR2004
        rows = [r for r in rows if r.linked_by not in self_links]
        groups = defaultdict(list)
        for r in rows:
            groups[r.linked_by.split("/", 1)[0]].append(r)
        passing = {g for g, rs in groups.items() if any(self.passes_final_filters(self.by_name[r.source]) for r in rs)}
        return [r for r in rows if r.linked_by.split("/", 1)[0] in passing]

    def _passing_groups(self, rows: list[LinkRow], *, use_has_pair: bool = False) -> list[LinkRow]:
        """The rows of the link groups in which at least one call passes the final filters (with ``use_has_pair``, a
        single breakend linked into a pair needs only the breakpoint QUAL)."""
        ok = defaultdict(bool)
        for r in rows:
            ok[r.linked_by] |= self.passes_final_filters(
                self.by_name[r.source], has_pair=bool(use_has_pair and r.has_pair)
            )
        return [r for r in rows if ok[r.linked_by]]

    def breakend_insertion_links(self, begr: list[BreakendRange]) -> list[LinkRow]:
        """Insertions made of two single breakends facing each other within LINK_MAXGAP: each side keeps its highest
        QUAL partner, and only pairs that chose each other are linked (bebeinsN)."""
        qual = [self.records[b.rec].qual for b in begr]
        hits = [
            (q, s, qual[q], qual[s])
            for q, s in find_overlaps(begr, begr, LINK_MAXGAP, ignore_strand=True)
            if begr[q].strand != begr[s].strand
        ]
        hits = _top1(_top1(hits, 0, 3), 1, 2)
        queries, subjects = {h[0] for h in hits}, {h[1] for h in hits}
        hits = [h for h in hits if h[0] in subjects and h[1] in queries and h[0] < h[1]]
        labels = [f"bebeins{k + 1}" for k in range(len(hits))]
        rows = _distinct(
            [LinkRow(begr[h[0]].name, lb) for h, lb in zip(hits, labels, strict=True)]
            + [LinkRow(begr[h[1]].name, lb) for h, lb in zip(hits, labels, strict=True)]
        )
        count = defaultdict(int)
        for r in rows:
            count[r.linked_by] += 1
        for r in rows:
            r.has_pair = count[r.linked_by] > 1 if _mate(self.by_name[r.source]) is None else False
        return self._passing_groups(rows, use_has_pair=True)

    def breakpoint_breakend_insertion_links(
        self, bpgr: list[BreakendRange], begr: list[BreakendRange]
    ) -> list[LinkRow]:
        """Insertions made of a breakpoint and a single breakend facing each other within LINK_MAXGAP, each keeping its
        highest QUAL partner (bpbeinsN)."""
        hits = [
            (q, s, self.records[bpgr[q].rec].qual, self.records[begr[s].rec].qual)
            for q, s in find_overlaps(bpgr, begr, LINK_MAXGAP, ignore_strand=True)
            if bpgr[q].strand != begr[s].strand
        ]
        hits = _top1(_top1(hits, 0, 3), 1, 2)
        labels = [f"bpbeins{k + 1}" for k in range(len(hits))]
        rows = _distinct(
            [LinkRow(bpgr[h[0]].name, lb) for h, lb in zip(hits, labels, strict=True)]
            + [LinkRow(begr[h[1]].name, lb) for h, lb in zip(hits, labels, strict=True)]
        )
        return self._passing_groups(rows)

    def inversion_links(self, bpgr: list[BreakendRange]) -> list[LinkRow]:
        """Simple inversions: two inversion breakpoints (both breakends on the same strand) whose breakends face each
        other within LINK_MAXGAP at both ends (invN)."""
        by_name = {b.name: b for b in bpgr}
        inv = [b for b in bpgr if b.strand == by_name[b.partner].strand]
        inv = [b for b in inv if b.chrom == by_name[b.partner].chrom]
        position = {b.name: i for i, b in enumerate(inv)}
        partners = [by_name[b.partner] for b in inv]
        remote = set(find_overlaps(partners, partners, LINK_MAXGAP, ignore_strand=True))
        qual = [self.records[b.rec].qual for b in inv]
        hits = [
            (q, s, qual[q], qual[s])
            for q, s in find_overlaps(inv, inv, LINK_MAXGAP, ignore_strand=True)
            if (q, s) in remote and inv[q].strand != inv[s].strand
        ]
        hits = _top1(_top1(hits, 0, 3), 1, 2)
        hits = [h for h in hits if h[0] < h[1] and h[0] < position[inv[h[0]].partner]]
        labels = [f"inv{k + 1}" for k in range(len(hits))]
        rows = []
        for pick in (
            lambda h: inv[h[0]].name,
            lambda h: inv[h[0]].partner,
            lambda h: inv[h[1]].name,
            lambda h: inv[h[1]].partner,
        ):
            rows += [LinkRow(pick(h), lb) for h, lb in zip(hits, labels, strict=True)]
        return self._passing_groups(_distinct(rows))

    def dsb_links(self, bpgr: list[BreakendRange]) -> list[LinkRow]:
        """Double strand breaks: two breakpoints whose breakends face each other within LINK_MAXGAP, each without
        another such neighbour (dsbN)."""
        hits = [
            (q, s)
            for q, s in find_overlaps(bpgr, bpgr, LINK_MAXGAP, ignore_strand=True)
            if bpgr[q].strand != bpgr[s].strand
        ]
        nq, ns = defaultdict(int), defaultdict(int)
        for q, s in hits:
            nq[q] += 1
            ns[s] += 1
        hits = [(q, s) for q, s in hits if nq[q] == 1 and ns[s] == 1]
        hits = [(q, s) for q, s in hits if bpgr[q].partner != bpgr[s].name and q < s]
        labels = [f"dsb{k + 1}" for k in range(len(hits))]
        rows = _distinct(
            [LinkRow(bpgr[q].name, lb) for (q, _), lb in zip(hits, labels, strict=True)]
            + [LinkRow(bpgr[s].name, lb) for (_, s), lb in zip(hits, labels, strict=True)]
        )
        return self._passing_groups(rows)

    def event_links(self, rows: list[LinkRow]) -> list[tuple[LinkRow, float]]:
        """Insertion/inversion/dsb links that keep both sides, with the summed QUAL of insertions (sum_qual)."""
        groups: dict[str, list[LinkRow]] = defaultdict(list)
        for r in rows:
            groups[r.linked_by].append(r)
        keep_group, sum_qual = {}, {}
        for lb, rs in groups.items():
            recs = [self.by_name[r.source] for r in rs]
            count = [rec.info["BVF"] if _mate(rec) is None else rec.info["VF"] for rec in recs]
            poly_a = any("A" * 16 in alt(rec) for rec in recs)
            sum_qual[lb] = sum(rec.qual for rec in recs) if any(r.has_pair for r in rs) else 0
            keep_group[lb] = min(count) >= MIN_RESCUE_PORTION * max(count) or poly_a
        rows = [r for r in rows if keep_group[r.linked_by]]
        count = defaultdict(int)
        for r in rows:
            count[r.linked_by] += 1
        return [(r, sum_qual[r.linked_by]) for r in rows if count[r.linked_by] == 2]  # noqa: PLR2004

    def equivalent_links(self, bpgr: list[BreakendRange], begr: list[BreakendRange], rescue: set[str]) -> list[LinkRow]:  # noqa: C901
        """Equivalent calls (eqvN): two calls at the same place (within EQV_MAXGAP, same strand) whose inserted bases
        plus partner anchor sequence differ by at most EQV_MAX_PER_BASE_EDIT_DISTANCE edits per base. Both must pass the
        final filters or be in ``rescue`` (kept by another link)."""
        gr = bpgr + begr
        by_name = {b.name: b for b in bpgr}
        width = {b.name: support_cigar_width(self.records[b.rec].info["SC"]) for b in gr}
        anchors = []
        for b in gr:
            w = width[b.partner] if b.partner is not None else width[b.name]
            anchors.append(max(EQV_MIN_ANCHOR_BASES, w - 1))
        anchor_seq = []
        lengths = dict(zip(self.reference.references, self.reference.lengths, strict=True))
        for b, n in zip(gr, anchors, strict=True):
            if b.partner is None:
                anchor_seq.append("")
                continue
            p = by_name[b.partner]
            if p.strand == "+":
                start, end, strand = p.start - n + 1, p.end, "-"
            else:
                start, end, strand = p.start, p.end + n - 1, "+"
            if p.chrom not in lengths or start < 1 or end > lengths[p.chrom]:
                anchor_seq.append("")
                continue
            seq = self.reference.fetch(p.chrom, start - 1, end).upper()
            anchor_seq.append(reverse_complement(seq) if strand == "-" else seq)
        pairs = []
        for q, s in find_overlaps(gr, gr, EQV_MAXGAP, ignore_strand=False):
            if not (q < s and gr[q].name != gr[s].partner):
                continue
            seqs = []
            for i in (q, s):
                seq = gr[i].ins_seq + anchor_seq[i] if gr[i].strand == "+" else anchor_seq[i] + gr[i].ins_seq
                seqs.append(seq if gr[i].strand == "+" else reverse_complement(seq))
            length = min(len(seqs[0]), len(seqs[1]))
            if length == 0:
                continue
            if edit_distance(seqs[0][:length], seqs[1][:length]) / length <= EQV_MAX_PER_BASE_EDIT_DISTANCE:
                pairs.append((gr[q].name, gr[s].name))
        labels = [f"eqv{k + 1}" for k in range(len(pairs))]
        rows = [LinkRow(s, lb) for (_, s), lb in zip(pairs, labels, strict=True)]
        rows += [LinkRow(q, lb) for (q, _), lb in zip(pairs, labels, strict=True)]
        rows = [r for r in rows if self.passes_final_filters(self.by_name[r.source]) or r.source in rescue]
        count = defaultdict(int)
        for r in rows:
            count[r.linked_by] += 1
        return [r for r in rows if count[r.linked_by] == 2]  # noqa: PLR2004

    # ----- run -----
    def run(self) -> list[pysam.VariantRecord]:  # noqa: C901
        """Run all steps (see the module docstring) and return the records with their new INFO, QUAL and FILTER."""
        header, records = self.header, self.records
        self.align_breakpoints()
        for key, number, typ, description in NEW_INFO:
            if key not in header.info:
                header.info.add(key, number, typ, description)
        for key, description in NEW_FILTERS:
            if key not in header.filters:
                header.filters.add(key, None, None, description)

        begr = breakpoint_ranges(records, unpartnered=True)
        self.breakend_filters(begr)
        bpgr = breakpoint_ranges(records)
        self.breakpoint_filters(bpgr)
        self.imprecise_filter()
        # transitive_calls: always empty (see module docstring)

        link_rows = self.assembly_links()
        event_rows = (
            self.breakend_insertion_links(begr)
            + self.breakpoint_breakend_insertion_links(bpgr, begr)
            + self.inversion_links(bpgr)
            + self.dsb_links(bpgr)
        )
        events = self.event_links(event_rows)
        partner = {b.name: b.partner for b in bpgr}
        rescue = {r.source for r in link_rows} | {r.source for r, _ in events}
        rescue |= {partner[s] for s in rescue if s in partner}
        eqv_rows = self.equivalent_links(bpgr, begr, rescue) if self.reference is not None else []

        linked_by: dict[str, list[str]] = defaultdict(list)
        for r in link_rows + [r for r, _ in events] + eqv_rows:
            linked_by[r.source].append(r.linked_by)
        local = {name: ",".join(v) for name, v in linked_by.items()}
        for rec in records:  # calls without links get no LOCAL_LINKED_BY / REMOTE_LINKED_BY
            if rec.id in local:
                rec.info["LOCAL_LINKED_BY"] = local[rec.id]
            if _mate(rec) in local:
                rec.info["REMOTE_LINKED_BY"] = local[_mate(rec)]
        for rec in records:
            if not self.passes_final_filters(rec, include_existing=False) and rec.id not in rescue:
                self._add_filter(rec.id, "qual")
        self._join_linked_breakends(records, local)
        self._insertion_qual_and_filters(events)
        for rec in records:
            rec.filter.clear()
            for flt in dict.fromkeys(self.filters[rec.id]) or ("PASS",):
                rec.filter.add(flt)
        return records

    def _join_linked_breakends(self, records: list[pysam.VariantRecord], local: dict[str, str]) -> None:
        """A pair of single breakends linked together becomes one breakpoint."""
        linked = [rec for rec in records if _mate(rec) is None and rec.id in local]
        first = [local[rec.id].split(",", 1)[0] for rec in linked]
        alts = [alt(rec) for rec in linked]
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
            joined = f"{alt(linked[a])}{INS_JOIN}{alt(linked[b])}"
            alts[a] = f"{joined}[{linked[b].chrom}:{linked[b].pos}["
            alts[b] = f"]{linked[a].chrom}:{linked[a].pos}]{joined}"
        for k, rec in enumerate(linked):
            rec.alts = (alts[k],)
            if mate[k] is None:
                rec.info.pop("EVENT", None)  # a linked breakend without a pair is not an event
            else:
                rec.info["EVENT"] = first[k]
                rec.info["MATEID"] = mate[k]

    def _insertion_qual_and_filters(self, events: list[tuple[LinkRow, float]]) -> None:
        """Linked insertions (rows with a summed QUAL): both sides get the summed QUAL; they PASS when either side
        passes, otherwise they get the union of the filters of both sides."""
        summed: dict[str, float] = {}
        sides: dict[str, list[list[str]]] = defaultdict(list)
        for r, q in events:
            if q != 0:
                summed.setdefault(r.source, q)  # a breakend in more than one linked insertion keeps the first
                sides[r.linked_by].append(self.filters[r.source])
        for source, q in summed.items():
            self.by_name[source].qual = q
        for lb in sorted(sides):
            if any(not side for side in sides[lb]):
                value = []
            else:
                value = list(dict.fromkeys(f for side in sides[lb] for f in side))
            for r, _ in events:
                if r.linked_by == lb:
                    self.filters[r.source] = value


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


def _is_short_deldup(b: BreakendRange, p: BreakendRange) -> bool:
    return b.strand != p.strand and b.chrom == p.chrom and abs(b.start - p.start) < SHORT_EVENT_SIZE_THRESHOLD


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
    linker = Linker(header, records, reference, args.min_qual)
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
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
