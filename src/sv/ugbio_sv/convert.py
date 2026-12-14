"""Convert a linked (germline) or GRIPSS (somatic) GRIDSS VCF to simple SV types (port of convert_vcf_format.R).

- SVTYPE is the StructuralVariantAnnotation simple event type (DEL, INS, DUP, INV, CTX), with END and SVLEN.
- Events shorter than 30 bp are removed; of the two breakends of a DEL/INS/DUP only the left one is kept.
- INV becomes BND (breakend notation, no END/SVLEN).
- DEL up to 329 bp get the deleted sequence as REF; longer ones become ``<DEL>``. DUP become ``<DUP:TANDEM>``.
- INS keep the inserted sequence, or become ``<INS>`` with LEFT_SVINSSEQ/RIGHT_SVINSSEQ when the two sides
  were joined by the linker with ``NNNNNNNNNN``.
- GT is set from AF (< 0.1: 0/0, < 0.8: 0/1, else 1/1). Single breakends are removed.

The output has the records and values the R script writes, so downstream steps see no difference, with one fix:
the partner location is removed from an INS ALT on any contig (R removes it only on chr1-22, chrX and chrY and
leaves it on chrM, alt and HLA contigs).
"""

from __future__ import annotations

import argparse
import logging
import re
import sys

import pysam
from ugbio_sv.breakpoints import alt, breakpoint_ranges, info_first, simple_event_type, write_vcf

logger = logging.getLogger("sv_convert")

MIN_EVENT_SIZE = 30
MAX_SHORT_DEL = 329
INS_JOIN = "NNNNNNNNNN"
# R quirk fixed: R matches only (chr)[0-9XY]+ contigs, so an INS on chrM or an alt/HLA contig kept its partner location
_BRACKET_LOCATION = re.compile(r"\[[^\[\]]+:[0-9]+\[|\][^\[\]]+:[0-9]+\]")
NEW_INFO = (
    ("END", "1", "Integer", "End position of the variant described in this record"),  # rec.stop in pysam
    ("SVLEN", ".", "Integer", "Difference in length between REF and ALT alleles"),
    ("LEFT_SVINSSEQ", ".", "String", "Known left side of insertion for an insertion of unknown length"),
    ("RIGHT_SVINSSEQ", ".", "String", "Known rigth side of insertion for an insertion of unknown length"),
)


def _select_left_breakends(records: list[pysam.VariantRecord], svtype: list[str | None]) -> set[int]:
    """Indices of the right breakends of DEL/INS/DUP to drop; clears MATEID of the kept left ones."""
    rows = [i for i, rec in enumerate(records) if svtype[i] in ("DEL", "INS", "DUP") and "MATEID" in rec.info]
    position = {records[i].id: records[i].pos for i in rows}
    keep, drop, equal = [], [], []
    for i in rows:
        mate_pos = position.get(info_first(records[i], "MATEID"))
        if mate_pos is None or records[i].pos < mate_pos:
            keep.append(i)
        elif records[i].pos > mate_pos:
            drop.append(i)
        else:
            equal.append(i)
    keep += equal[0::2]
    drop += equal[1::2]
    for i in keep:
        records[i].info.pop("MATEID")  # set to NA in R: not written
    return set(drop)


def _insertion(a: str) -> tuple[str, str | None, str | None]:
    """(ALT, LEFT_SVINSSEQ, RIGHT_SVINSSEQ) of an insertion with ALT ``a``."""
    if INS_JOIN not in a:
        return _BRACKET_LOCATION.sub("", a), None, None
    left = re.sub(r"NNNNNNNNNN.*", "", a, count=1)
    left = re.sub(r"\.$", "", left, count=1)
    left = re.sub(r"^.*\.", "", left, count=1)
    left = re.sub(r"^.*\]", "", left, count=1)
    right = re.sub(r".*NNNNNNNNNN", "", a, count=1)
    right = re.sub(r"^\.", "", right, count=1)
    right = re.sub(r"\..*.", "", right, count=1)
    right = re.sub(r"\[.*.", "", right, count=1)
    return "<INS>", left, right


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


def convert(records: list[pysam.VariantRecord], reference: pysam.FastaFile) -> list[pysam.VariantRecord]:  # noqa: C901, PLR0912
    """Convert records in place; returns the records to write."""
    bps = breakpoint_ranges(records)
    event = dict(zip((b.rec for b in bps), simple_event_type(bps), strict=True))
    sv_len = {b.rec: b.sv_len for b in bps}
    svtype: list[str | None] = [event.get(i) for i in range(len(records))]
    svlen: list[int | None] = [sv_len.get(i) for i in range(len(records))]
    end: list[int | None] = [None if svlen[i] is None else rec.pos + svlen[i] for i, rec in enumerate(records)]

    keep = [i for i in range(len(records)) if svlen[i] is None or abs(svlen[i]) >= MIN_EVENT_SIZE]
    records = [records[i] for i in keep]
    svtype, svlen, end = [svtype[i] for i in keep], [svlen[i] for i in keep], [end[i] for i in keep]

    dropped = _select_left_breakends(records, svtype)
    keep = [i for i in range(len(records)) if i not in dropped]
    records = [records[i] for i in keep]
    svtype, svlen, end = [svtype[i] for i in keep], [svlen[i] for i in keep], [end[i] for i in keep]

    out = []
    for i, rec in enumerate(records):
        t = svtype[i]
        left = right = None
        if t == "INV":
            t, svlen[i], end[i] = "BND", None, None
        elif t == "DEL" and abs(svlen[i]) <= MAX_SHORT_DEL:
            length = abs(svlen[i])
            seq = reference.fetch(rec.chrom, rec.pos - 1, rec.pos - 1 + length).upper()  # Biostrings DNAString
            rec.alleles = (seq, rec.ref)
            end[i] = rec.pos + len(seq)
        elif t == "DEL":
            rec.alts = ("<DEL>",)
            end[i] = rec.pos - svlen[i]
        elif t == "INS":
            ins_alt, left, right = _insertion(alt(rec))
            rec.alts = (ins_alt,)
            end[i] = rec.pos + len(rec.ref) - 1  # the end of REF: pysam writes no END
        elif t == "DUP":
            rec.alts = ("<DUP:TANDEM>",)
            end[i] = rec.pos + svlen[i]
        if "GT" in rec.format or "AF" in rec.format:
            for sample in rec.samples.values():
                sample["GT"] = _genotype(sample.get("AF"))
        if t is None:
            continue
        rec.info["SVTYPE"] = t
        if end[i] is not None:
            rec.stop = end[i]
        for key, value in (("SVLEN", svlen[i]), ("LEFT_SVINSSEQ", left), ("RIGHT_SVINSSEQ", right)):
            if value is not None:  # NA values are not written
                rec.info[key] = value
        out.append(rec)
    return out


def run(args: argparse.Namespace) -> str:
    with pysam.VariantFile(args.input_vcf) as vcf:
        header, records = vcf.header, list(vcf)
    for key, number, typ, description in NEW_INFO:
        if key not in header.info:
            header.info.add(key, number, typ, description)
    reference = pysam.FastaFile(args.reference)
    widths = {id(r): len(r.ref) for r in records}  # R sorts on the input ranges, not on the converted REF
    out = convert(records, reference)
    path = write_vcf(args.output_vcf, header, out, widths=widths)
    logger.info("%d of %d records written to %s", len(out), len(records), path)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="sv_convert", description=__doc__.split("\n\n")[0])
    p.add_argument("--input_vcf", required=True, help="Linked (germline) or GRIPSS (somatic) VCF")
    p.add_argument("--output_vcf", required=True, help="Output VCF (.vcf.gz: bgzip-compressed, with a .tbi index)")
    p.add_argument("--reference", required=True, help="Reference FASTA (indexed): the deleted bases of short deletions")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
