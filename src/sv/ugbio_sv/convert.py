"""Convert a linked (germline) or GRIPSS (somatic) GRIDSS VCF to simple SV types (port of convert_vcf_format.R).

- SVTYPE is the StructuralVariantAnnotation simple event type (DEL, INS, DUP, INV, CTX), with END and SVLEN.
- Events shorter than 30 bp are removed; of the two breakends of a DEL/INS/DUP only the left one is kept.
- INV becomes BND (breakend notation, no END/SVLEN).
- DEL up to 329 bp get the deleted sequence as REF; longer ones become ``<DEL>``. DUP become ``<DUP:TANDEM>``.
- INS keep the inserted sequence, or become ``<INS>`` with LEFT_SVINSSEQ/RIGHT_SVINSSEQ when the two sides
  were joined by the linker with ``NNNNNNNNNN``.
- GT is set from AF (< 0.1: 0/0, < 0.8: 0/1, else 1/1). Single breakends are removed.

The output is what the R script writes (see ``vcf_text``), so downstream steps see no difference.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys

import pysam
from ugbio_sv.breakpoints import breakpoint_ranges, simple_event_type
from ugbio_sv.vcf_text import Header, Record, read_vcf, write_vcf

logger = logging.getLogger("sv_convert")

MIN_EVENT_SIZE = 30
MAX_SHORT_DEL = 329
INS_JOIN = "NNNNNNNNNN"
# R matches only (chr)[0-9XY]+ contigs; since sv_link names the contig in joined ALTs, any contig is matched
_BRACKET_LOCATION = re.compile(r"\[[^\[\]]+:[0-9]+\[|\][^\[\]]+:[0-9]+\]")
NEW_INFO = (
    ("END", "1", "Integer", "End position of the variant described in this record"),
    ("SVLEN", ".", "Integer", "Difference in length between REF and ALT alleles"),
    ("LEFT_SVINSSEQ", ".", "String", "Known left side of insertion for an insertion of unknown length"),
    ("RIGHT_SVINSSEQ", ".", "String", "Known rigth side of insertion for an insertion of unknown length"),
)


def _in_interval(rec: Record, interval: tuple[str, int, int] | None) -> bool:
    if interval is None:
        return True
    chrom, start, end = interval
    return rec.chrom == chrom and rec.pos <= end and rec.pos + max(len(rec.ref), 1) - 1 >= start


def _parse_interval(text: str | None) -> tuple[str, int, int] | None:
    if not text:
        return None
    m = re.match(r"^(chr[^:]+):(\d+)-(\d+)$", text)
    if not m:
        raise ValueError(f"--interval must be chrN:start-end, got {text}")
    return m.group(1), int(m.group(2)), int(m.group(3))


def _select_left_breakends(records: list[Record], svtype: list[str | None]) -> set[int]:
    """Indices of the right breakends of DEL/INS/DUP to drop; clears MATEID of the kept left ones."""
    rows = [i for i, rec in enumerate(records) if svtype[i] in ("DEL", "INS", "DUP") and rec.info_values("MATEID")]
    position = {records[i].id: records[i].pos for i in rows}
    keep, drop, equal = [], [], []
    for i in rows:
        mate_pos = position.get(records[i].info_values("MATEID")[0])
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


def _insertion(rec: Record) -> tuple[str, str | None, str | None]:
    """(ALT, LEFT_SVINSSEQ, RIGHT_SVINSSEQ) of an insertion."""
    alt = rec.alt
    if INS_JOIN not in alt:
        return _BRACKET_LOCATION.sub("", alt), None, None
    left = re.sub(r"NNNNNNNNNN.*", "", alt, count=1)
    left = re.sub(r"\.$", "", left, count=1)
    left = re.sub(r"^.*\.", "", left, count=1)
    left = re.sub(r"^.*\]", "", left, count=1)
    right = re.sub(r".*NNNNNNNNNN", "", alt, count=1)
    right = re.sub(r"^\.", "", right, count=1)
    right = re.sub(r"\..*.", "", right, count=1)
    right = re.sub(r"\[.*.", "", right, count=1)
    return "<INS>", left, right


def _genotype(af: str) -> str:
    try:
        value = float(af.split(",", maxsplit=1)[0])
    except ValueError:
        return "."
    if value < 0.1:  # noqa: PLR2004
        return "0/0"
    if value < 0.8:  # noqa: PLR2004
        return "0/1"
    return "1/1"


def convert(header: Header, records: list[Record], reference: pysam.FastaFile | None) -> list[Record]:  # noqa: C901, PLR0912
    """Convert records in place; returns the records to write."""
    bps = breakpoint_ranges(header, records)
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
            if reference is None:
                raise ValueError("--reference is needed for short deletions")
            seq = reference.fetch(rec.chrom, rec.pos - 1, rec.pos - 1 + length).upper()  # Biostrings DNAString
            rec.alt, rec.ref = rec.ref, seq
            end[i] = rec.pos + len(seq)
        elif t == "DEL":
            rec.alt = "<DEL>"
            end[i] = rec.pos - svlen[i]
        elif t == "INS":
            rec.alt, left, right = _insertion(rec)
            end[i] = rec.pos + len(rec.ref) - 1
        elif t == "DUP":
            rec.alt = "<DUP:TANDEM>"
            end[i] = rec.pos + svlen[i]
        if "GT" in rec.fmt_keys or "AF" in rec.fmt_keys:
            if "GT" not in rec.fmt_keys:
                rec.fmt_keys.insert(0, "GT")
            for sample in rec.samples:
                sample["GT"] = _genotype(sample.get("AF", "."))
        if t is None:
            continue
        rec.info.pop("SVTYPE", None)
        for key, value in (
            ("SVTYPE", t),
            ("END", end[i]),
            ("SVLEN", svlen[i]),
            ("LEFT_SVINSSEQ", left),
            ("RIGHT_SVINSSEQ", right),
        ):
            if value is not None:  # NA values are not written
                rec.info[key] = str(value)
        out.append(rec)
    return out


def run(args: argparse.Namespace) -> str:
    header, records = read_vcf(args.input_vcf)
    interval = _parse_interval(args.interval)
    records = [r for r in records if _in_interval(r, interval)]
    for key, number, typ, description in NEW_INFO:
        header.add_info(key, number, typ, description)
    reference = pysam.FastaFile(args.reference) if args.reference else None
    widths = {id(r): len(r.ref) for r in records}  # R sorts on the input ranges, not on the converted REF
    out = convert(header, records, reference)
    # INFO keys in header order, with SVTYPE (re-added by the R script) and the new keys at the end
    new_keys = ["SVTYPE"] + [k for k, *_ in NEW_INFO]
    order = [k for k in header.info if k not in new_keys] + new_keys
    # convert_vcf_format.R sets options(scipen = 999): numbers are written in fixed notation
    path = write_vcf(args.output_vcf, header, out, info_order=order, scipen=999, widths=widths)
    logger.info("%d of %d records written to %s", len(out), len(records), path)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="sv_convert", description=__doc__.split("\n\n")[0])
    p.add_argument("--input_vcf", required=True, help="Linked (germline) or GRIPSS (somatic) VCF")
    p.add_argument("--output_vcf", required=True, help="Output VCF without the .bgz suffix (writes .bgz + .tbi)")
    p.add_argument("--reference", default="", help="Reference FASTA (indexed); needed for short deletions")
    p.add_argument("--interval", default=None, help="Convert only chrN:start-end")
    p.add_argument("--n_jobs", type=int, default=1, help="Accepted for compatibility with the R script; unused")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
