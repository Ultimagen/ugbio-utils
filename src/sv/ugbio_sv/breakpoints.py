"""Breakends of a VCF as ranges (for sv_link and sv_convert), their simple event types, and the VCF writer.

Supported records: breakpoints in breakend notation (``A[chr1:100[``, paired through MATEID) and single breakends
(``A.`` / ``.A``). Other structural records (symbolic alleles, simple indels) raise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pysam

# breakend ALT: bases, bracket, partner contig:position, bracket, bases. The partner contig may contain ':'
# (HLA-DRB1*10:01:01): the last ':' before the position ends it.
BND_ALT = re.compile(
    r"^(?P<pre>[^\[\]]*)(?P<b1>[\[\]])(?P<chrom>[^\[\]]+):(?P<pos>\d+)(?P<b2>[\[\]])(?P<post>[^\[\]]*)$"
)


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


def info(rec: pysam.VariantRecord, key: str):
    """INFO value (None when absent or not in the header: pysam raises for a field the header does not define)."""
    return rec.info.get(key) if key in rec.header.info else None


def info_first(rec: pysam.VariantRecord, key: str):
    """First value of an INFO field (None when absent, empty or not in the header)."""
    value = info(rec, key)
    if isinstance(value, tuple):
        return value[0] if value else None
    return value


def alt(rec: pysam.VariantRecord) -> str:
    return rec.alts[0] if rec.alts else "."


def is_structural(rec: pysam.VariantRecord) -> bool:
    a = alt(rec)
    if a in (".", "<NON_REF>"):  # no alternative allele: not an SV
        return False
    return len(rec.ref) != len(a) or any(c in a for c in "<[].")


def _confidence(rec: pysam.VariantRecord) -> tuple[int, int]:
    """(cistartoffset, ciwidth) of a record."""
    ciwidth = 0
    seq = info_first(rec, "HOMSEQ")
    if seq is not None and seq != ".":
        ciwidth = len(seq)
    homlen = info_first(rec, "HOMLEN")
    if homlen is not None:
        ciwidth = homlen
    cipos = info(rec, "CIPOS")
    if cipos is None:
        return 0, ciwidth
    return cipos[0], cipos[1] - cipos[0]


def breakpoint_ranges(records: list[pysam.VariantRecord], *, unpartnered: bool = False) -> list[BreakendRange]:  # noqa: C901, PLR0912
    """``breakpointRanges(vcf, unpartneredBreakends=unpartnered)`` (``nominalPosition=FALSE``).

    With ``unpartnered`` the single breakends are returned, otherwise the breakends of paired breakpoints.
    """
    rows = [i for i, r in enumerate(records) if is_structural(r)]
    names = [records[i].id for i in rows]
    if len(set(names)) != len(names) or None in names:
        raise ValueError("breakpoint_ranges needs unique record IDs")
    out: list[BreakendRange] = []
    for i in rows:
        rec = records[i]
        a = alt(rec)
        bracket = "[" in a or "]" in a
        if not bracket and not a.startswith(".") and not a.endswith("."):
            raise NotImplementedError(f"{rec.id}: ALT {a} is not in breakend notation")
        if bracket == unpartnered:
            continue
        if bracket:
            m = BND_ALT.match(a)
            if m is None:
                raise NotImplementedError(f"{rec.id}: cannot parse ALT {a}")
            pre, post = m.group("pre", "post")
            strand = "-" if pre == "" else "+"
            partner = info_first(rec, "MATEID")
            ins_seq = pre[1:] + post[:-1]  # the bases between the REF base and the bracket
        else:
            strand = "-" if a.startswith(".") else "+"
            partner = None
            ins_seq = a[1:-1]
        cistart, ciwidth = _confidence(rec)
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
            mate = by_name[b.partner]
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
        out = [b for b in out if by_name[b.partner].partner == b.name]  # MATEIDs that point to each other
    return out


def simple_event_length(b: BreakendRange, p: BreakendRange | None) -> int | None:
    if p is None or b.chrom != p.chrom or b.strand == p.strand:
        return None
    return b.ins_len + 1 + (b.start - p.start if b.strand == "+" else p.start - b.start)


def simple_event_type(bes: list[BreakendRange], insertion_length_threshold: float = 0.5) -> list[str]:
    """SV type of each breakend from its partner: BND (no partner), CTX (other contig), INV (same strand), INS
    (inserted bases >= ``insertion_length_threshold`` x event length), else DEL or DUP. Uses the confidence interval
    starts."""
    by_name = {b.name: b for b in bes}
    result = []
    for b in bes:
        p = by_name.get(b.partner)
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


def write_vcf(
    path: str,
    header: pysam.VariantHeader,
    records: list[pysam.VariantRecord],
) -> str:
    """Write ``records`` sorted by contig (header order) and position; records at the same position keep their
    order. A ``path`` ending in ``.gz`` is bgzip-compressed and gets a ``.tbi`` index."""
    records = sorted(records, key=lambda r: (r.rid, r.pos))
    compressed = path.endswith(".gz")
    with pysam.BGZFile(path, "wb") if compressed else open(path, "wb") as out:
        out.write(str(header).encode())
        for rec in records:
            out.write(str(rec).encode())
    if compressed:
        pysam.tabix_index(path, preset="vcf", force=True)
    return path
