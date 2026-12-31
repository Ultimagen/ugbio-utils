"""Convert a linked (germline, sv_link) or GRIPSS (somatic) VCF from breakend notation to simple SV types.

- SVTYPE is the StructuralVariantAnnotation simple event type (DEL, INS, DUP, INV, CTX), with END and SVLEN.
- Events shorter than ``--min_event_size`` (default 30) bp are removed; of the two breakends of a DEL/INS/DUP only
  the left one is kept.
- INV becomes BND (breakend notation, no END/SVLEN).
- DEL up to 329 bp get the deleted sequence as REF; longer ones become ``<DEL>``. DUP become ``<DUP:TANDEM>``.
- INS keep the inserted sequence, without the partner location, or become ``<INS>`` with
  LEFT_SVINSSEQ/RIGHT_SVINSSEQ when the two sides were joined by the linker with ``NNNNNNNNNN``.
- A deletion-insertion (delins) that removes more bases than it inserts, which the simple event type calls INS
  (inserted bases >= half the event length), becomes a DEL: REF the anchor and deleted bases, ALT the anchor and the
  inserted bases (``<DEL>`` above MAX_SHORT_DEL deleted bases).
- GT is set from AF (< 0.1: 0/0, < 0.8: 0/1, else 1/1). Single breakends are removed.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass

import pysam
from ugbio_sv.breakpoints import breakpoint_breakends, info_first, simple_event_type, write_vcf

logger = logging.getLogger("sv_convert")

MIN_EVENT_SIZE = 30
MAX_SHORT_DEL = 329
INS_JOIN = "NNNNNNNNNN"
# the partner location in a breakend ALT (removed from INS ALTs)
_BRACKET_LOCATION = re.compile(r"\[[^\[\]]+:[0-9]+\[|\][^\[\]]+:[0-9]+\]")
NEW_INFO = (
    ("END", "1", "Integer", "End position of the variant described in this record"),  # rec.stop in pysam
    ("SVLEN", ".", "Integer", "Difference in length between REF and ALT alleles"),
    ("LEFT_SVINSSEQ", ".", "String", "Known left side of insertion for an insertion of unknown length"),
    ("RIGHT_SVINSSEQ", ".", "String", "Known rigth side of insertion for an insertion of unknown length"),
)


def _select_left_breakends(records: list[pysam.VariantRecord], svtype: list[str | None]) -> set[int]:
    """Indices of the right breakends of DEL/INS/DUP to drop: the higher position, or at the same position the later
    record. Clears MATEID of the kept left ones."""
    rows = [i for i, rec in enumerate(records) if svtype[i] in ("DEL", "INS", "DUP") and "MATEID" in rec.info]
    index = {records[i].id: i for i in rows}
    drop = set()
    for i in rows:
        j = index.get(info_first(records[i], "MATEID"))
        if j is not None and (records[j].pos, j) < (records[i].pos, i):
            drop.add(i)
    for i in rows:
        if i not in drop:
            records[i].info.pop("MATEID")  # the kept breakend is a simple SV now
    return drop


def _insertion(a: str) -> tuple[str, str | None, str | None]:
    """(ALT, LEFT_SVINSSEQ, RIGHT_SVINSSEQ) of an insertion with ALT ``a``: the ALT without the partner location, or
    ``<INS>`` with the bases of each side when the linker joined two single breakends with INS_JOIN."""
    bases = _BRACKET_LOCATION.sub("", a)
    if INS_JOIN not in bases:
        return bases, None, None
    left, right = bases.split(INS_JOIN, 1)[0], bases.rsplit(INS_JOIN, 1)[1]
    return "<INS>", left.strip("."), right.strip(".")


def _genotype(af: tuple | None) -> tuple:
    """GT from the first AF value."""
    value = af[0] if af else None
    if value is None:
        return (None,)
    if value < 0.1:  # noqa: PLR2004
        return (0, 0)
    if value < 0.8:  # noqa: PLR2004
        return (0, 1)
    return (1, 1)


@dataclass
class _Call:
    rec: pysam.VariantRecord
    svtype: str | None  # simple event type; None for records that are not breakpoints (removed)
    svlen: int | None
    deleted: int | None = None  # bases between a left breakend and its partner (delins), else None


def _deleted_bases(breakends: list) -> dict[int, int]:
    """For the left breakend of each deletion-oriented breakpoint (forward strand, partner on the reverse strand
    downstream on the same contig): the number of reference bases between the two breakends."""
    by_name = {b.name: b for b in breakends}
    out = {}
    for b in breakends:
        p = by_name.get(b.partner) if b.partner else None
        if p is not None and p.chrom == b.chrom and b.strand == "+" and p.strand == "-" and p.pos > b.pos:
            out[b.rec] = p.pos - b.pos - 1
    return out


def _delins_alleles(
    rec: pysam.VariantRecord, svlen: int | None, reference: pysam.FastaFile, deleted: int | None
) -> tuple[str, int, int, None, None] | None:
    """The DEL fields of a delins with a net loss (simple type INS), its alleles set; None for other records."""
    if svlen is None or svlen >= 0 or not deleted:
        return None
    inserted = _BRACKET_LOCATION.sub("", rec.alts[0])[len(rec.ref) :]
    if INS_JOIN in inserted or "." in inserted:
        return None
    if deleted > MAX_SHORT_DEL:
        rec.alts = ("<DEL>",)
        return "DEL", -deleted, rec.pos + deleted, None, None
    ref = reference.fetch(rec.chrom, rec.pos - 1, rec.pos + deleted).upper()
    rec.alleles = (ref, ref[0] + inserted.upper())
    return "DEL", len(inserted) - deleted, rec.pos + deleted, None, None


def _simple_alleles(
    rec: pysam.VariantRecord, svtype: str, svlen: int | None, reference: pysam.FastaFile
) -> tuple[str, int | None, int | None, str | None, str | None]:
    """Set the simple alleles of a breakpoint record; returns its SVTYPE, SVLEN, END, LEFT_SVINSSEQ and
    RIGHT_SVINSSEQ (None: not written)."""
    if svtype == "INV":
        return "BND", None, None, None, None
    if svtype == "DEL" and abs(svlen) <= MAX_SHORT_DEL:
        deleted = reference.fetch(rec.chrom, rec.pos - 1, rec.pos - 1 + abs(svlen)).upper()
        rec.alleles = (deleted, rec.ref)
        return "DEL", svlen, rec.pos + len(deleted), None, None
    if svtype == "DEL":
        rec.alts = ("<DEL>",)
        return "DEL", svlen, rec.pos - svlen, None, None
    if svtype == "INS":
        ins_alt, left, right = _insertion(rec.alts[0])
        rec.alts = (ins_alt,)
        return "INS", svlen, rec.pos + len(rec.ref) - 1, left, right  # END is the end of REF: pysam writes no END
    if svtype == "DUP":
        rec.alts = ("<DUP:TANDEM>",)
        return "DUP", svlen, rec.pos + svlen, None, None
    return svtype, svlen, None, None, None  # CTX


def convert(
    records: list[pysam.VariantRecord], reference: pysam.FastaFile, min_event_size: int = MIN_EVENT_SIZE
) -> list[pysam.VariantRecord]:
    """Convert the records in place; returns the records to write (events of at least ``min_event_size`` bp)."""
    breakends = breakpoint_breakends(records)
    svtype = dict(zip((b.rec for b in breakends), simple_event_type(breakends), strict=True))
    svlen = {b.rec: b.sv_len for b in breakends}
    deleted = _deleted_bases(breakends)
    calls = [_Call(rec, svtype.get(i), svlen.get(i), deleted.get(i)) for i, rec in enumerate(records)]
    calls = [c for c in calls if c.svlen is None or abs(c.svlen) >= min_event_size]
    right_breakends = _select_left_breakends([c.rec for c in calls], [c.svtype for c in calls])

    out = []
    for i, call in enumerate(calls):
        if i in right_breakends or call.svtype is None:
            continue
        rec = call.rec
        fields = _delins_alleles(rec, call.svlen, reference, call.deleted) if call.svtype == "INS" else None
        if fields is None:
            fields = _simple_alleles(rec, call.svtype, call.svlen, reference)
        if "GT" in rec.format or "AF" in rec.format:
            for sample in rec.samples.values():
                sample["GT"] = _genotype(sample.get("AF"))
        rec.info["SVTYPE"], sv_len, end, left, right = fields
        if end is not None:
            rec.stop = end
        for key, value in (("SVLEN", sv_len), ("LEFT_SVINSSEQ", left), ("RIGHT_SVINSSEQ", right)):
            if value is not None:  # values that do not apply are not written
                rec.info[key] = value
        out.append(rec)
    return out


def run(args: argparse.Namespace) -> str:
    """Convert ``--input_vcf`` and write ``--output_vcf``; returns its path."""
    with pysam.VariantFile(args.input_vcf) as vcf:
        header, records = vcf.header, list(vcf)
    for key, number, typ, description in NEW_INFO:
        if key not in header.info:
            header.info.add(key, number, typ, description)
    reference = pysam.FastaFile(args.reference)
    out = convert(records, reference, args.min_event_size)
    path = write_vcf(args.output_vcf, header, out)
    logger.info("%d of %d records written to %s", len(out), len(records), path)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="sv_convert", description=__doc__.split("\n\n")[0])
    p.add_argument("--input_vcf", required=True, help="Linked (germline) or GRIPSS (somatic) VCF")
    p.add_argument("--output_vcf", required=True, help="Output VCF (.vcf.gz: bgzip-compressed, with a .tbi index)")
    p.add_argument("--reference", required=True, help="Reference FASTA (indexed): the deleted bases of short deletions")
    p.add_argument(
        "--min_event_size",
        type=int,
        default=MIN_EVENT_SIZE,
        help="Events shorter than this are removed. Default %(default)s",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
