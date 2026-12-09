"""Breakpoint ranges of a GRIDSS VCF, as StructuralVariantAnnotation 1.28 ``breakpointRanges`` builds them.

Only the record forms GRIDSS, the linker and GRIPSS write are supported: breakpoints in breakend notation
(``A[chr1:100[``, paired through MATEID/PARID) and single breakends (``A.`` / ``.A``). Other forms (symbolic
alleles, simple indels, Delly/TIGRA translocations) raise, so a silent difference from R is not possible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ugbio_sv.vcf_text import Header, Record

_BND = re.compile(r"(.*)(\[|])(.*)(\[|])(.*)")
_SYMBOLIC_SKIP = {"CNV", "*", "NON_REF", "U", "R", "Y", "S", "W", "K", "M", "B", "D", "H", "V", "N"}
_UNSUPPORTED = {"DEL", "INS", "DUP", "RPL", "UNK", "INV", "TRA", "CTX"}


@dataclass
class BreakendRange:
    """One breakend (a GRanges row). ``start``/``end`` are the confidence interval unless nominal positions."""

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
    homlen: int
    cistart: int = 0  # CIPOS start offset
    ciwidth: int = 0  # confidence interval width (HOMSEQ/HOMLEN, then CIPOS)


def is_symbolic(alt: str) -> bool:
    return any(c in alt for c in "<[].")


def is_structural(rec: Record) -> bool:
    if rec.alt in (".", "<NON_REF>"):  # R reads ALT "." as NA
        return False
    return len(rec.ref) != len(rec.alt) or is_symbolic(rec.alt)


def _svtype(rec: Record) -> str | None:
    m = re.search(r"<(.*)>", rec.alt)
    svtype = m.group(1) if m else rec.info_str("SVTYPE")
    if "[" in rec.alt or "]" in rec.alt or rec.alt.startswith(".") or rec.alt.endswith("."):
        svtype = "BND"
    return None if svtype is None else svtype.split(":")[0]


def _confidence(rec: Record, header: Header) -> tuple[int, int, int]:
    """(cistartoffset, ciwidth, HOMLEN column) of a record."""
    ciwidth = 0
    if header.has_info("HOMSEQ"):
        seq = rec.info_str("HOMSEQ")
        if seq is not None and seq != ".":
            ciwidth = len(seq)
    if header.has_info("HOMLEN"):
        homlen = rec.info_int("HOMLEN")
        if homlen is not None:
            ciwidth = homlen
    homlen_col = ciwidth
    cistart = 0
    if header.has_info("CIPOS"):
        lo, hi = rec.info_int("CIPOS", 0), rec.info_int("CIPOS", 1)
        if lo is not None:
            cistart = lo
        if lo is not None and hi is not None:
            ciwidth = hi - lo
    return cistart, ciwidth, homlen_col


def breakpoint_ranges(  # noqa: C901, PLR0912, PLR0915
    header: Header, records: list[Record], *, unpartnered: bool = False, nominal_position: bool = False
) -> list[BreakendRange]:
    """``breakpointRanges(vcf, unpartneredBreakends=unpartnered, nominalPosition=nominal_position)``.

    With ``unpartnered`` the single breakends are returned, otherwise the breakends of paired breakpoints.
    """
    rows = [i for i, r in enumerate(records) if is_structural(r)]
    names = [records[i].id for i in rows]
    if len(set(names)) != len(names) or "." in names:
        raise ValueError("breakpoint_ranges needs unique record IDs")
    out: list[BreakendRange] = []
    paired: list[BreakendRange] = []
    for i in rows:
        rec = records[i]
        svtype = _svtype(rec)
        if svtype in _SYMBOLIC_SKIP:
            continue
        if svtype != "BND":
            if not unpartnered and (svtype in _UNSUPPORTED or not is_symbolic(rec.alt)):
                raise NotImplementedError(f"{rec.id}: ALT {rec.alt} (SVTYPE {svtype}) is not supported")
            if svtype not in _UNSUPPORTED and is_symbolic(rec.alt):
                raise ValueError(f"Unrecognised format for variant {rec.id}")
            continue
        cistart, ciwidth, homlen = _confidence(rec, header)
        bracket = "[" in rec.alt or "]" in rec.alt
        if bracket and not unpartnered:
            m = _BND.match(rec.alt)
            pre, post = m.group(1), m.group(5)
            strand = "-" if pre == "" else "+"
            partner = rec.info_str("PARID") if header.has_info("PARID") else None
            if partner is None and header.has_info("MATEID"):
                partner = rec.info_str("MATEID")
            # R takes the REF length as elementNROWS of a character vector, which is 1
            ins_seq = pre[1:] + post[:-1]
            paired.append(
                BreakendRange(
                    rec.id,
                    i,
                    rec.chrom,
                    rec.pos,
                    rec.pos,
                    rec.pos,
                    strand,
                    partner,
                    ins_seq,
                    len(ins_seq),
                    None,
                    homlen,
                    cistart,
                    ciwidth,
                )
            )
        elif not bracket and unpartnered:
            strand = "*" if rec.alt == "" else ("-" if rec.alt.startswith(".") else "+")
            ins_seq = rec.alt[1:-1]
            out.append(
                BreakendRange(
                    rec.id,
                    i,
                    rec.chrom,
                    rec.pos,
                    rec.pos,
                    rec.pos,
                    strand,
                    None,
                    ins_seq,
                    len(ins_seq),
                    None,
                    homlen,
                    cistart,
                    ciwidth,
                )
            )
    if not unpartnered:
        present = {b.name for b in paired}
        paired = [b for b in paired if b.partner is not None and b.partner in present]
        by_name = {b.name: b for b in paired}
        for b in paired:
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
        out = paired
    if not nominal_position:
        for b in out:
            b.start = b.pos + b.cistart
            b.end = b.start + b.ciwidth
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
