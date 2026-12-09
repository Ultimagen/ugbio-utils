"""Link germline GRIDSS breakends into events and apply the final filters (port of link_breakpoints.R).

Port of ``link_breakpoints.R --fulloutput`` and the parts of libgridss.R it runs on the germline path
(no panel of normals, no somatic filters). Steps, in the order of the R script:

1. drop breakpoints whose mate is missing; centre each breakpoint in its confidence interval (``align_breakpoints``);
2. allele fraction (TAF) and breakend / breakpoint filters (af, imprecise, NoAssembledRP, LongPolyC, strand_bias,
   cohortMinSize);
3. links: shared assembly (``asm``), insertion from two single breakends (``bebeins``) or a breakpoint and a single
   breakend (``bpbeins``), simple inversion (``inv``), double strand break (``dsb``) and equivalent calls (``eqv``);
4. LOCAL_LINKED_BY / REMOTE_LINKED_BY, the QUAL filter with rescue of linked calls, FILTER;
5. a pair of linked single breakends becomes one breakpoint (MATEID, EVENT, joined ALT); linked insertions get the
   summed QUAL and the union of their filters.

The output is the R output (see ``vcf_text``). Known R quirks are reproduced on purpose and marked "R quirk";
fixing them changes the output and is a separate decision. Transitive linking is not ported: with the arguments
link_breakpoints.R uses, a path can only start at an imprecise breakpoint and only pass through precise ones, and
its first hop must be both, so ``transitive_breakpoints`` always returns no calls.
"""

from __future__ import annotations

import argparse
import bisect
import logging
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass

import parasail
import pysam
from ugbio_sv.breakpoints import BreakendRange, breakpoint_ranges
from ugbio_sv.vcf_text import EMPTY, Header, Record, r_double, read_vcf, write_vcf

logger = logging.getLogger("sv_link")

# gridss.config.R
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
NEW_FILTERS = (
    ("PON", "Found in panel of normals"),
    ("imprecise", "Imprecise variant"),
    ("strand_bias", "Short event with excessive strand bias in split reads/soft clipped reads overlapping breakpoint"),
    ("homlen", "Breakpoint homology length too long (gridss.max_homology_length)"),
    ("ihomlen", "Inexact breakpoint homology length too long (gridss.max_inexact_homology_length)"),
    ("largeNoRP", "Large event not supported by any read pairs either directly or via assembly"),
    ("smallNoSR", "Short event not supported by any split reads either directly or via assembly"),
    ("small.del.ligation.fp", "Short deletion that appears to be a ligation artefact"),
    ("small.inv.hom.fp", "Short inversion with significant sequence homology"),
    ("small.replacement.fp", "Deletion with insertion of the same length that is not a simple inversion."),
    ("normalSupport", "Too many supporting reads from the normal sample(s) (gridss.allowable_normal_contamination)"),
    ("SRNormalSupport", "Short event with split reads support in the normal sample"),
    ("normalCoverage", "Insufficient normal coverage to determine somatic status (gridss.min_normal_depth)"),
    ("af", "Variant allele fraction too low (gridss.min_af)"),
    ("NoAssembledRP", "Single breakend with no assembled read pairs"),
    ("LongPolyC", "Single breakend containing long polyC or polyG run. Likely to be an NovaSeq artefact."),
    ("minRead", "Too few reads directly support the variant (gridss.min_direct_read_support)"),
    ("noAssembly", "no assembly support"),
    ("cohortMinSize", "Variant is smaller than the minimum event size considered for this cohort"),
    ("qual", "Variant quality score"),
)
_PARTNER_ALT = re.compile(r"^([^\]\[]*)[\]\[]([^:]+):([0-9]+)([\]\[])([^\]\[]*)$")
_COMPLEMENT = str.maketrans("ACGTMRWSYKVHDBNacgtmrwsykvhdbn", "TGCAKYWSRMBDHVNtgcakywsrmbdhvn")
_EDIT_MATRIX = None


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (R ``stringdist(method="lv")``)."""
    global _EDIT_MATRIX  # noqa: PLW0603
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    if _EDIT_MATRIX is None:
        _EDIT_MATRIX = parasail.matrix_create("ACGTNMRWSYKVHDB", 0, -1)
    return -parasail.nw(a, b, 1, 1, _EDIT_MATRIX).score


def r_round(x: float, digits: int) -> float:
    """R (>= 4.0) ``round(x, digits)``: the closer of the two candidates ``floor``/``ceil(x * 10^d) / 10^d``,
    computed in doubles; a tie goes to the even last digit. Differs from Python ``round`` (0.009375 -> 0.00938)."""
    if math.isnan(x) or math.isinf(x) or x == 0:
        return x
    sign = 1.0
    if x < 0:
        sign, x = -1.0, -x
    if digits + (math.frexp(x)[1] - 1 + 0.5) * math.log10(2) > 15:  # noqa: PLR2004  DBL_DIG
        return sign * x
    pow10 = 10.0**digits
    x10 = pow10 * x
    i10 = math.floor(x10)
    xd, xu = i10 / pow10, math.ceil(x10) / pow10
    du, dd = xu - x, x - xd
    return sign * (xu if du < dd or (du == dd and i10 % 2 == 1) else xd)


def contig_codes(contigs: list[str]) -> dict[str, str]:
    """R quirk: ``as.numeric(gsub("\\\\D", "", seqnames(vcf)))`` gives factor codes, not chromosome numbers.

    ``gsub`` on the seqnames factor rewrites its levels (the header contigs) and merges equal ones in order of first
    appearance, so chr1..chr22 keep their number, chrX, chrY and chrM all become 23 (level ""), and e.g.
    chr1_KI270706v1_random becomes a new level.
    """
    levels: dict[str, int] = {}
    codes = {}
    for contig in contigs:
        key = re.sub(r"\D", "", contig)
        codes[contig] = str(levels.setdefault(key, len(levels) + 1))
    return codes


def cigar_reference_width(cigar: str | None) -> int | None:
    """GenomicAlignments ``cigarWidthAlongReferenceSpace(N.regions.removed=TRUE)``."""
    if cigar is None:
        return None
    return sum(int(n) for n, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar) if op in "MD=X")


@dataclass
class LinkRow:
    source: str
    linked_by: str
    has_pair: bool | None = None


def find_overlaps(
    query: list[BreakendRange], subject: list[BreakendRange], maxgap: int, *, ignore_strand: bool
) -> list[tuple[int, int]]:
    """IRanges/GenomicRanges ``findOverlaps(query, subject, maxgap)``.

    Hits come by query, and for one query in NCList order: subject start ascending, then end descending, then
    subject index (the pre-order walk of the nested containment list, filtered by strand).
    """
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
        hits.extend((i, j) for j in sorted(found, key=lambda j: (subject[j].start, -subject[j].end, j)))
    return hits


def _top1(rows: list[tuple], group: int, weight: int) -> list[tuple]:
    """dplyr ``group_by(rows[group]) %>% top_n(1, rows[weight])``: rows with the group maximum, order kept."""
    best: dict = {}
    for r in rows:
        if r[group] not in best or r[weight] > best[r[group]]:
            best[r[group]] = r[weight]
    return [r for r in rows if r[weight] == best[r[group]]]


def _distinct(rows: list[LinkRow]) -> list[LinkRow]:
    seen = set()
    out = []
    for r in rows:
        if (r.source, r.linked_by) not in seen:
            seen.add((r.source, r.linked_by))
            out.append(r)
    return out


class Linker:
    def __init__(
        self, header: Header, records: list[Record], reference: pysam.FastaFile | None, min_qual: float = MIN_QUAL
    ):
        self.header = header
        self.reference = reference
        self.min_qual = min_qual
        for rec in records:
            if len(rec.info_values("MATEID")) > 1:
                raise ValueError("Multiple MATEID for a single record not supported.")
        if header.has_info("PARID") and not header.has_info("MATEID"):
            raise NotImplementedError("PARID without MATEID (GRIDSS before 2.8.0) is not supported")
        names = {r.id for r in records}
        # hard filter unpaired breakpoints
        self.records = [r for r in records if r.mate_id is None or r.mate_id in names]
        self.by_name = {r.id: r for r in self.records}
        self.filters = {r.id: "" for r in self.records}
        self.local_linked_by: dict[str, str] = {}

    # ----- helpers -----
    def passes_final_filters(self, rec: Record, *, include_existing: bool = True, has_pair: bool = False) -> bool:
        if include_existing and rec.filter not in (".", "PASS"):
            return False
        qual = rec.qual_value()
        if qual is None:
            return False
        if rec.mate_id is None and not has_pair:
            return qual >= self.min_qual * SINGLE_BREAKEND_MULTIPLIER
        return qual >= self.min_qual

    def _add_filter(self, name: str, flt: str) -> None:
        self.filters[name] += ";" + flt

    # ----- 1. align_breakpoints -----
    def align_breakpoints(self) -> None:
        ref_names = set(self.reference.references) if self.reference is not None else set()
        for rec in self.records:
            lo, hi = rec.info_int("CIPOS", 0), rec.info_int("CIPOS", 1)
            if lo is None or hi is None:
                adjust = None
            else:
                target = lo + (hi - lo) / 2.0
                mate = rec.mate_id
                is_higher = mate is not None and rec.id < mate
                opposite = _orientation(rec.alt) in ("--", "++")
                adjust = math.ceil(target) if is_higher and opposite else math.floor(target)
            is_bp = "[" in rec.alt or "]" in rec.alt
            if is_bp and adjust:
                m = _PARTNER_ALT.match(rec.alt)
                if m is None:
                    raise ValueError(f"{rec.id}: cannot parse ALT {rec.alt}")
                pre, chrom, pos, bracket, post = m.groups()
                partner_pos = int(pos) + (-adjust if _orientation(rec.alt) in ("--", "++") else adjust)
                rec.alt = "N" * len(pre) + bracket + chrom + ":" + str(partner_pos) + bracket + "N" * len(post)
                rec.pos += adjust
            for key in ("CIPOS", "CIEND", "IHOMPOS"):
                if key == "CIPOS" or self.header.has_info(key):
                    _shift_info(rec, key, adjust)
            rec.info.pop("CIRPOS", None)
            if self.reference is not None and rec.chrom in ref_names:
                rec.ref = self.reference.fetch(rec.chrom, rec.pos - 1, rec.pos).upper()

    # ----- 2. allele fraction and filters -----
    def _af(self, rec: Record, support_key: str, *, include_ref_pair: bool) -> float:
        g = rec.samples[0]
        support = _num(g.get(support_key))
        ref = _num(g.get("REF"))
        refpair = _num(g.get("REFPAIR")) if include_ref_pair else 0
        if None in (support, ref, refpair):
            raise ValueError(f"{rec.id}: missing {support_key}/REF/REFPAIR")
        total = support + ref + refpair
        return 0.0 if total == 0 else support / total

    def breakend_filters(self, begr: list[BreakendRange]) -> None:
        for b in begr:
            rec = self.records[b.rec]
            af = self._af(rec, "BVF", include_ref_pair=True)
            rec.info["TAF"] = r_double(r_round(af, 5))
            f = ""
            if af < MIN_AF:
                f += ";af"
            if rec.info_flag("IMPRECISE"):
                f += ";imprecise"
            if "NO_ASSEMBLY" in rec.filter:
                f += ";NO_ASSEMBLY"
            if rec.info_int("BASRP") == 0:
                f += ";NoAssembledRP"
            if "C" * 16 in b.ins_seq or "G" * 16 in b.ins_seq:
                f += ";LongPolyC"
            if len(b.ins_seq) < MIN_EVENT_SIZE:
                f += ";cohortMinSize"
            self.filters[rec.id] = f

    def breakpoint_filters(self, bpgr: list[BreakendRange]) -> None:
        by_name = {b.name: b for b in bpgr}
        af = {}
        for b in bpgr:
            p = by_name[b.partner]
            af[b.name] = r_round(self._af(self.records[b.rec], "VF", include_ref_pair=not _is_short_deldup(b, p)), 5)
        for b in bpgr:
            rec = self.records[b.rec]
            p = by_name[b.partner]
            rec.info["TAF"] = r_double(af[b.name]) + "," + r_double(af[b.partner])
            f = ""
            sb = rec.info_float("SB")
            if sb is not None and _is_short_deldup(b, p) and max(sb, 1 - sb) > MAX_ALLOWABLE_SHORT_EVENT_STRAND_BIAS:
                f += ";strand_bias"
            event = _gridss_event_type(b, p)
            svlen = abs(b.start - p.start) + len(b.ins_seq) + (-1 if event in ("DEL", "INS") else 1)
            if event in ("DEL", "DUP", "INS") and svlen < MIN_EVENT_SIZE:
                f += ";cohortMinSize"
            self.filters[rec.id] = f

    def imprecise_filter(self) -> None:
        for rec in self.records:
            if rec.mate_id is not None:
                precise = rec.info_int("ASSR") + rec.info_int("SR") + rec.info_int("IC") > 0
            else:
                precise = rec.info_int("BASSR") + rec.info_int("BSC") > 0
            if rec.info_flag("IMPRECISE") or not precise:
                self._add_filter(rec.id, "imprecise")

    # ----- 3. links -----
    def assembly_links(self) -> list[LinkRow]:
        rows = []
        for rec in self.records:
            beid, beidl = rec.info_values("BEID"), rec.info_values("BEIDL")
            if len(beid) != len(beidl):
                raise ValueError(f"{rec.id}: BEID and BEIDL differ in length")
            # R quirk: .linked_assemblies_fix_indels is computed and then overwritten, so it has no effect
            if rec.mate_id is None and rec.info_int("AS") + rec.info_int("RAS") + rec.info_int("CAS") < 2:  # noqa: PLR2004
                continue
            rows.extend(LinkRow(rec.id, f"{a}/{o}") for a, o in zip(beid, beidl, strict=True) if f"{a}/{o}" != "")
        count = defaultdict(int)
        for r in rows:
            count[r.linked_by] += 1
        rows = [r for r in rows if count[r.linked_by] == 2]  # noqa: PLR2004
        ids = defaultdict(set)
        bp_rows = defaultdict(int)
        for r in rows:
            mate = self.by_name[r.source].mate_id
            if mate is not None:
                ids[r.linked_by] |= {r.source, mate}
                bp_rows[r.linked_by] += 1
        # exclude_self_links: links that do not join two different breakpoints
        self_links = {lb for lb in bp_rows if len(ids[lb]) != 4}  # noqa: PLR2004
        rows = [r for r in rows if r.linked_by not in self_links]
        groups = defaultdict(list)
        for r in rows:
            groups[r.linked_by.split("/", 1)[0]].append(r)
        passing = {g for g, rs in groups.items() if any(self.passes_final_filters(self.by_name[r.source]) for r in rs)}
        return [r for r in rows if r.linked_by.split("/", 1)[0] in passing]

    def _passing_groups(self, rows: list[LinkRow], *, use_has_pair: bool = False) -> list[LinkRow]:
        ok = defaultdict(bool)
        for r in rows:
            ok[r.linked_by] |= self.passes_final_filters(
                self.by_name[r.source], has_pair=bool(use_has_pair and r.has_pair)
            )
        return [r for r in rows if ok[r.linked_by]]

    def breakend_insertion_links(self, begr: list[BreakendRange]) -> list[LinkRow]:
        qual = [self.records[b.rec].qual_value() for b in begr]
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
            r.has_pair = count[r.linked_by] > 1 if self.by_name[r.source].mate_id is None else False
        return self._passing_groups(rows, use_has_pair=True)

    def breakpoint_breakend_insertion_links(
        self, bpgr: list[BreakendRange], begr: list[BreakendRange]
    ) -> list[LinkRow]:
        hits = [
            (q, s, self.records[bpgr[q].rec].qual_value(), self.records[begr[s].rec].qual_value())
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
        by_name = {b.name: b for b in bpgr}
        inv = [b for b in bpgr if b.strand == by_name[b.partner].strand]
        inv = [b for b in inv if b.chrom == by_name[b.partner].chrom]
        position = {b.name: i for i, b in enumerate(inv)}
        partners = [by_name[b.partner] for b in inv]
        remote = set(find_overlaps(partners, partners, LINK_MAXGAP, ignore_strand=True))
        qual = [self.records[b.rec].qual_value() for b in inv]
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
            count = [rec.info_int("BVF") if rec.mate_id is None else rec.info_int("VF") for rec in recs]
            poly_a = any("A" * 16 in rec.alt for rec in recs)
            sum_qual[lb] = sum(rec.qual_value() for rec in recs) if any(r.has_pair for r in rs) else 0
            keep_group[lb] = min(count) >= MIN_RESCUE_PORTION * max(count) or poly_a
        # R quirk: linkQUAL = pmin(QUAL) is not a group minimum, so the 'best QUAL linkage' step keeps every row
        rows = [r for r in rows if keep_group[r.linked_by]]
        count = defaultdict(int)
        for r in rows:
            count[r.linked_by] += 1
        return [(r, sum_qual[r.linked_by]) for r in rows if count[r.linked_by] == 2]  # noqa: PLR2004

    def equivalent_links(self, bpgr: list[BreakendRange], begr: list[BreakendRange], rescue: set[str]) -> list[LinkRow]:  # noqa: C901
        gr = bpgr + begr
        by_name = {b.name: b for b in bpgr}
        width = {b.name: cigar_reference_width(self.records[b.rec].info_str("SC")) for b in gr}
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
            if not (q < s and gr[q].name != (gr[s].partner or "NA_placeholder")):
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
    def run(self) -> list[Record]:  # noqa: C901, PLR0912
        header, records = self.header, self.records
        self.align_breakpoints()
        for key, number, typ, description in NEW_INFO:
            header.add_info(key, number, typ, description)
        for key, description in NEW_FILTERS:
            header.add_filter(key, description)

        for rec in records:
            rec.info["TAF"] = EMPTY
        begr = breakpoint_ranges(header, records, unpartnered=True)
        self.breakend_filters(begr)
        bpgr = breakpoint_ranges(header, records)
        self.breakpoint_filters(bpgr)
        self.imprecise_filter()
        # transitive_calls: always empty (see module docstring)

        link_rows = self.assembly_links() if records else []
        event_rows = (
            self.breakend_insertion_links(begr)
            + self.breakpoint_breakend_insertion_links(bpgr, begr)
            + self.inversion_links(bpgr)
            + self.dsb_links(bpgr)
        )
        events = self.event_links(event_rows)
        partner = {b.name: b.partner for b in bpgr}
        rescue = {r.source for r in link_rows} | {r.source for r, _ in events}
        rescue |= {partner[s] for s in list(rescue) if s in partner}
        eqv_rows = self.equivalent_links(bpgr, begr, rescue) if self.reference is not None else []

        linked_by: dict[str, list[str]] = defaultdict(list)
        for r in link_rows + [r for r, _ in events] + eqv_rows:
            linked_by[r.source].append(r.linked_by)
        local = {name: ",".join(v) for name, v in linked_by.items()}
        for rec in records:
            rec.info["LOCAL_LINKED_BY"] = local.get(rec.id, EMPTY)
        for rec in records:
            rec.info["REMOTE_LINKED_BY"] = local.get(rec.mate_id, EMPTY) if rec.mate_id is not None else EMPTY
        for rec in records:
            if not self.passes_final_filters(rec, include_existing=False) and rec.id not in rescue:
                self._add_filter(rec.id, "qual")
        for rec in records:
            f = self.filters[rec.id].replace("NoAssembledRP", "")
            f = re.sub(";{2,}", ";", f)
            f = re.sub("^;|;$", "", f)
            rec.filter = "PASS" if f == "" else f
        self._join_linked_breakends(records, local)
        self._insertion_qual_and_filters(records, events)
        return records

    def _join_linked_breakends(self, records: list[Record], local: dict[str, str]) -> None:
        """A pair of single breakends linked together becomes one breakpoint."""
        if self.reference is None:
            raise ValueError("--ref is required")  # R reads seqinfo(refgenome) here
        with_chr = self.reference.references[0].startswith("chr")
        linked = [rec for rec in records if rec.mate_id is None and local.get(rec.id, "") != ""]
        first = [local[rec.id].split(",", 1)[0] for rec in linked]
        codes = contig_codes(self.header.contigs)
        chrom_num = [codes.get(rec.chrom, "") for rec in linked]
        alts = [rec.alt for rec in linked]
        mate: list[str | None] = [None] * len(linked)
        groups: dict[str, list[int]] = defaultdict(list)
        for k, lb in enumerate(first):
            groups[lb].append(k)
        prefix = "chr" if with_chr else ""
        for idx in groups.values():
            if len(idx) != 2:  # noqa: PLR2004
                continue
            a, b = idx
            mate[a], mate[b] = linked[b].id, linked[a].id
            if chrom_num[a] == "" or chrom_num[a] != chrom_num[b]:
                raise ValueError(f"linked breakends {linked[a].id} and {linked[b].id}: R stopifnot(chr) fails here")
            ca, cb = chrom_num[a], chrom_num[b]
            alts[a] = f"{linked[a].alt}{INS_JOIN}{linked[b].alt}[{prefix}{cb}:{linked[b].pos}["
            alts[b] = f"]{prefix}{ca}:{linked[a].pos}]{linked[a].alt}{INS_JOIN}{linked[b].alt}"
        for k, rec in enumerate(linked):
            rec.alt = alts[k]
            if mate[k] is None:
                rec.info.pop("EVENT", None)  # R quirk: EVENT of a linked breakend without a pair is set to NA
            else:
                rec.info["EVENT"] = first[k]
                rec.info["MATEID"] = mate[k]
        for rec in records:
            f = rec.filter.replace("largeNoRP;", "").replace(";largeNoRP", "")
            rec.filter = "" if f == "largeNoRP" else f

    def _insertion_qual_and_filters(self, records: list[Record], events: list[tuple[LinkRow, float]]) -> None:  # noqa: C901
        """Linked insertions: QUAL of both sides summed, FILTER the union of both sides."""
        summed = [r.source for r, q in events if q != 0]
        first = {}
        for k, source in enumerate(summed):
            first.setdefault(source, k)
        for rec in records:
            if rec.id in first:
                # R quirk: the index into the sum_qual != 0 rows is used on all rows of event_link_df
                rec.qual = r_double(events[first[rec.id]][1])
        by_name = {rec.id: rec for rec in records}
        union: dict[str, list[str]] = defaultdict(list)
        for r, q in events:
            if q != 0:
                union[r.linked_by].append(by_name[r.source].filter)
        for lb in sorted(union):
            parts = []
            for f in dict.fromkeys(union[lb]):
                parts += f.split(";")
            value = ";".join(dict.fromkeys(parts))
            if value in ("PASS;cohortMinSize", "cohortMinSize;PASS"):
                value = "PASS"
            for r, _ in events:
                if r.linked_by == lb:
                    by_name[r.source].filter = value


def _orientation(alt: str) -> str:  # noqa: PLR0911
    """libgridss ``.vcfAltToStrandPair``."""
    if alt.startswith("."):
        return "-"
    if alt.endswith("."):
        return "+"
    if alt.startswith("]"):
        return "-+"
    if alt.startswith("["):
        return "--"
    if alt.endswith("]"):
        return "++"
    if alt.endswith("["):
        return "+-"
    return ""


def _shift_info(rec: Record, key: str, adjust: int | None) -> None:
    values = rec.info_values(key)
    if not values:
        return
    if adjust is None:
        rec.info.pop(key)  # value - NA is NA
        return
    rec.info[key] = ",".join(str(int(v) - adjust) for v in values)


def _num(value: str | None) -> float | None:
    if value is None or value == ".":
        return None
    return float(value)


def _is_short_deldup(b: BreakendRange, p: BreakendRange) -> bool:
    return b.strand != p.strand and b.chrom == p.chrom and abs(b.start - p.start) < SHORT_EVENT_SIZE_THRESHOLD


def _gridss_event_type(b: BreakendRange, p: BreakendRange) -> str:
    """libgridss ``simpleEventType`` (not the StructuralVariantAnnotation one)."""
    if b.chrom != p.chrom:
        return "ITX"
    if len(b.ins_seq) >= abs(b.start - p.start) * 0.7:
        return "INS"
    if b.strand == p.strand:
        return "INV"
    return "DEL" if (b.start < p.start) != (b.strand == "-") else "DUP"


def run(args: argparse.Namespace) -> str:
    header, records = read_vcf(args.input)
    reference = pysam.FastaFile(args.ref) if args.ref else None
    if reference is None:
        logger.warning("No reference genome supplied using --ref. Not performing variant equivalence checks.")
    linker = Linker(header, records, reference, MIN_QUAL if args.min_qual is None else args.min_qual)
    out = linker.run()
    path = write_vcf(args.fulloutput, header, out, filter_last=True)  # R sets fixed(header)$FILTER
    logger.info("%d records written to %s", len(out), path)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="sv_link", description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, help="Annotated GRIDSS VCF (sv_annotate)")
    p.add_argument("--fulloutput", required=True, help="Output VCF without the .bgz suffix (writes .bgz + .tbi)")
    p.add_argument("--ref", default="", help="Reference FASTA (indexed)")
    p.add_argument(
        "--min_qual",
        type=float,
        default=None,
        help=f"Minimum QUAL of a linked breakpoint (single breakends: x1000/350). Default {MIN_QUAL}",
    )
    p.add_argument("--scriptdir", help="Accepted for compatibility with the R script; unused")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
