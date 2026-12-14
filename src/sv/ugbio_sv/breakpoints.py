"""Breakpoint ranges of a GRIDSS VCF, as StructuralVariantAnnotation 1.28 ``breakpointRanges`` builds them.

Only the record forms sv_annotate, sv_link and GRIPSS write are supported: breakpoints in breakend notation
(``A[chr1:100[``, paired through MATEID/PARID) and single breakends (``A.`` / ``.A``). Other structural records
(symbolic alleles, simple indels) raise, so a silent difference from R is not possible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ugbio_sv.vcf_text import Header, Record

_BND = re.compile(r"(.*)(\[|])(.*)(\[|])(.*)")


@dataclass
class BreakendRange:
    """One breakend (a GRanges row). ``start``/``end`` are the confidence interval: CIPOS, else the homology."""

    name: str
    rec: int  # index of the VCF record
    chrom: str
    pos: int  # nominal position
    start: int
    end: int
    strand: str
    partner: str | None
    ins_seq: str
    ins_len: int
    sv_len: int | None


def is_structural(rec: Record) -> bool:
    if rec.alt in (".", "<NON_REF>"):  # R reads ALT "." as NA
        return False
    return len(rec.ref) != len(rec.alt) or any(c in rec.alt for c in "<[].")


def _confidence(rec: Record, header: Header) -> tuple[int, int]:
    """(cistartoffset, ciwidth) of a record."""
    ciwidth = 0
    if header.has_info("HOMSEQ"):
        seq = rec.info_str("HOMSEQ")
        if seq is not None and seq != ".":
            ciwidth = len(seq)
    if header.has_info("HOMLEN"):
        homlen = rec.info_int("HOMLEN")
        if homlen is not None:
            ciwidth = homlen
    cistart = 0
    if header.has_info("CIPOS"):
        lo, hi = rec.info_int("CIPOS", 0), rec.info_int("CIPOS", 1)
        if lo is not None:
            cistart = lo
        if lo is not None and hi is not None:
            ciwidth = hi - lo
    return cistart, ciwidth


def breakpoint_ranges(header: Header, records: list[Record], *, unpartnered: bool = False) -> list[BreakendRange]:  # noqa: C901, PLR0912
    """``breakpointRanges(vcf, unpartneredBreakends=unpartnered)`` (``nominalPosition=FALSE``).

    With ``unpartnered`` the single breakends are returned, otherwise the breakends of paired breakpoints.
    """
    rows = [i for i, r in enumerate(records) if is_structural(r)]
    names = [records[i].id for i in rows]
    if len(set(names)) != len(names) or "." in names:
        raise ValueError("breakpoint_ranges needs unique record IDs")
    out: list[BreakendRange] = []
    for i in rows:
        rec = records[i]
        bracket = "[" in rec.alt or "]" in rec.alt
        if not bracket and not rec.alt.startswith(".") and not rec.alt.endswith("."):
            raise NotImplementedError(f"{rec.id}: ALT {rec.alt} is not in breakend notation")
        if bracket == unpartnered:
            continue
        if bracket:
            pre, post = _BND.match(rec.alt).group(1, 5)
            strand = "-" if pre == "" else "+"
            partner = rec.info_str("PARID") if header.has_info("PARID") else None
            if partner is None and header.has_info("MATEID"):
                partner = rec.info_str("MATEID")
            ins_seq = pre[1:] + post[:-1]  # R takes the REF length as elementNROWS of a character vector, which is 1
        else:
            strand = "-" if rec.alt.startswith(".") else "+"
            partner = None
            ins_seq = rec.alt[1:-1]
        cistart, ciwidth = _confidence(rec, header)
        start = rec.pos + cistart
        out.append(
            BreakendRange(
                rec.id, i, rec.chrom, rec.pos, start, start + ciwidth, strand, partner, ins_seq, len(ins_seq), None
            )
        )
    if not unpartnered:
        present = {b.name for b in out}
        out = [b for b in out if b.partner is not None and b.partner in present]
        by_name = {b.name: b for b in out}
        for b in out:
            mate = by_name.get(b.partner)
            if mate is None:
                raise ValueError(f"{b.name}: partner {b.partner} lost its own partner")
            if b.chrom != mate.chrom:
                sv_len = None
            else:
                sv_len = abs(b.pos - mate.pos) - 1
                if b.strand != mate.strand and (
                    (b.pos < mate.pos and b.strand == "+") or (b.pos > mate.pos and b.strand == "-")
                ):
                    sv_len = -sv_len
                sv_len += b.ins_len
            b.sv_len = sv_len
    if not unpartnered:
        by_name = {b.name: b for b in out}
        out = [b for b in out if by_name[b.partner].partner == b.name]
        names_left = {b.name for b in out}
        if any(b.partner not in names_left for b in out):
            raise ValueError("Sanity check failure: unpaired breakends")
    return out


def simple_event_length(b: BreakendRange, p: BreakendRange | None) -> int | None:
    if p is None or b.chrom != p.chrom or b.strand == p.strand:
        return None
    return b.ins_len + 1 + (b.start - p.start if b.strand == "+" else p.start - b.start)


def simple_event_type(bes: list[BreakendRange], insertion_length_threshold: float = 0.5) -> list[str]:
    """StructuralVariantAnnotation ``simpleEventType`` (uses the confidence interval starts)."""
    by_name = {b.name: b for b in bes}
    result = []
    for b in bes:
        p = by_name.get(b.partner) if b.partner is not None else None
        if b.partner is None:
            result.append("BND")
        elif b.chrom != p.chrom:
            result.append("CTX")
        elif b.strand == p.strand:
            result.append("INV")
        elif b.ins_len >= abs(simple_event_length(b, p)) * insertion_length_threshold:
            result.append("INS")
        elif (b.start < p.start) != (b.strand == "-"):
            result.append("DEL")
        else:
            result.append("DUP")
    return result
