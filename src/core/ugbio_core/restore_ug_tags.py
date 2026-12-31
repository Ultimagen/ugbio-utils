#!/usr/bin/env python3
"""
Restore the Ultima tags and header that a FASTQ-based aligner (bwameth, bwa-mem2) drops.

The aligned BAM is merged with the unaligned BAM it was made from. Both must have the reads in the same order (one or
more consecutive aligned records per read):

- Every input tag that is missing from an aligned record is copied from its input record; the input RG always wins.
  Per-base tags are reversed on reverse-strand records, and skipped on secondary, supplementary and hard-clipped ones.
- The header gets the @SQ lines of the .dict (with M5) and the input @RG, @PG and @CO lines, and is marked as grouped by
  query name (the sorter needs M5 and the @RG PM field). ``tp:synthesis`` in @RG becomes ``tp:reference``, because the
  per-base tags are now in reference orientation.
- With ``--bwameth``, the peculiarities of bwameth.py output are fixed: split hits that bwa-mem2 -M flagged as secondary
  (0x100 with an SA tag) become supplementary (0x800), the f/r contig prefixes of the converted reference are removed
  from SA and XA, and the SEQ of unmapped reads placed at a reverse-strand mate (0x10) is reverse-complemented to match
  their reversed QUAL.

Paired-end input records without the paired flag (trimming failures) are written unchanged. The step fails when the two
files are not in the same order, or when the sequence of a read differs between them (checked every 1000 reads).

Usage:
    restore_ug_tags --aligned aligned.bam --input shard.bam --dict ref.dict --output restored.bam --stats stats.tsv
"""

import argparse
import shlex
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from importlib.metadata import version

import pysam
from ugbio_core.logger import logger

PROGRAM = "restore_ug_tags"
DEFAULT_PER_BASE_TAGS = "tp,t0,ti"
SECONDARY = 0x100
SUPPLEMENTARY = 0x800
VERIFY_EVERY = 1000
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _reverse_complement(sequence: str) -> str:
    return sequence.translate(COMPLEMENT)[::-1]


def _header_lines(header_text: str, record_type: str) -> list[str]:
    return [line for line in header_text.splitlines() if line.startswith(record_type + "\t")]


def _header_field(line: str, key: str) -> str | None:
    for field in line.split("\t")[1:]:
        if field.startswith(key + ":"):
            return field[len(key) + 1 :]
    return None


def _sequence_lines(dict_path: str, aligned_text: str) -> list[str]:
    """The @SQ lines of the .dict, which must hold the contigs of the aligned BAM in the same order."""
    with open(dict_path, encoding="utf-8") as handle:
        lines = _header_lines(handle.read(), "@SQ")
    aligned_lines = _header_lines(aligned_text, "@SQ")
    if [(_header_field(x, "SN"), _header_field(x, "LN")) for x in lines] != [
        (_header_field(x, "SN"), _header_field(x, "LN")) for x in aligned_lines
    ]:
        raise ValueError(f"@SQ SN/LN of {dict_path} differ from the aligned BAM header")
    return lines


def _read_group_lines(input_text: str, aligned_text: str) -> list[str]:
    """The input @RG lines, with the per-base tags declared to be in reference orientation (as UA --tp reference)."""
    lines = [
        "\t".join("tp:reference" if field == "tp:synthesis" else field for field in line.split("\t"))
        for line in _header_lines(input_text, "@RG")
    ]
    if not lines:
        raise ValueError("the input has no @RG line")
    aligned_ids = {_header_field(x, "ID") for x in _header_lines(aligned_text, "@RG")}
    unknown_ids = aligned_ids - {_header_field(x, "ID") for x in lines}
    if unknown_ids:
        raise ValueError(f"aligned @RG IDs {sorted(map(str, unknown_ids))} are not in the input @RG IDs")
    return lines


def _rename_colliding_programs(input_lines: list[str], used_ids: set[str | None]) -> tuple[list[str], dict[str, str]]:
    """Rename the input @PG IDs that the aligned BAM also uses (x -> x.in, x.in1, ...), including in PP."""
    renamed: dict[str, str] = {}
    input_ids = [_header_field(line, "ID") for line in input_lines]
    taken_ids = used_ids.union(input_ids)  # a new ID must also differ from the input IDs that are kept
    for program_id in input_ids:
        if program_id in used_ids:
            new_id, i = f"{program_id}.in", 1
            while new_id in taken_ids:
                new_id, i = f"{program_id}.in{i}", i + 1
            renamed[program_id] = new_id
            taken_ids.add(new_id)
    lines = [
        "\t".join(
            field[:3] + renamed[field[3:]] if field[:3] in ("ID:", "PP:") and field[3:] in renamed else field
            for field in line.split("\t")
        )
        for line in input_lines
    ]
    return lines, renamed


def build_header(
    aligned_text: str, input_text: str, dict_path: str, command_line: str = PROGRAM
) -> tuple[str, dict[str, str]]:
    """
    Build the header of the restored BAM.

    Parameters
    ----------
    aligned_text : str
        header of the aligned BAM
    input_text : str
        header of the unaligned BAM the reads were aligned from
    dict_path : str
        sequence dictionary of the reference, with M5
    command_line : str, optional
        command line for the @PG line of this program

    Returns
    -------
    tuple[str, dict[str, str]]
        the header text, and the input @PG IDs that were renamed (old ID to new ID)

    Raises
    ------
    ValueError
        if the contigs or the read groups of the files do not match
    """
    sequences = _sequence_lines(dict_path, aligned_text)
    read_groups = _read_group_lines(input_text, aligned_text)
    aligned_programs = _header_lines(aligned_text, "@PG")
    input_programs, renamed = _rename_colliding_programs(
        _header_lines(input_text, "@PG"), {_header_field(x, "ID") for x in aligned_programs} | {PROGRAM}
    )
    own_program = f"@PG\tID:{PROGRAM}\tPN:{PROGRAM}\tVN:{version('ugbio_core')}"
    if aligned_programs:
        own_program += f"\tPP:{_header_field(aligned_programs[-1], 'ID')}"
    own_program += "\tCL:" + command_line.replace("\t", " ")
    lines = [
        "@HD\tVN:1.6\tSO:unsorted\tGO:query",
        *sequences,
        *read_groups,
        *input_programs,
        *aligned_programs,
        own_program,
        *_header_lines(input_text, "@CO"),
    ]
    return "\n".join(lines) + "\n", renamed


def strip_converted_contigs(value: str, contigs: set[str], stats: Counter, tag: str) -> str:
    """Remove the f/r prefix that bwameth leaves on the contig names of an SA or XA value (``fchr1,...;rchr2,...;``)."""
    entries = []
    for entry in value.split(";"):
        name, separator, rest = entry.partition(",")
        if name[:1] in ("f", "r") and name[1:] in contigs:
            name = name[1:]
        elif entry:
            stats[f"unexpected_contig_in_{tag}"] += 1
        entries.append(name + separator + rest)
    return ";".join(entries)


def iter_templates(
    records: Iterable[pysam.AlignedSegment], stats: Counter, *, paired_end: bool
) -> Iterator[list[pysam.AlignedSegment]]:
    """
    Group the input records by template: ``[read]`` for single-end reads, ``[read1, read2]`` for pairs.

    In paired-end mode, a record without the paired flag (a trimming failure, not aligned) is yielded as ``[read]``.
    """
    records = iter(records)
    for read in records:
        stats["input_records"] += 1
        if read.is_secondary or read.is_supplementary:
            raise ValueError(f"the input has a secondary/supplementary record: {read.query_name}")
        if not paired_end and read.is_paired:
            raise ValueError(f"single-end input record {read.query_name} has the paired flag")
        if not read.is_paired:
            yield [read]
            continue
        mate = next(records, None)
        stats["input_records"] += 1
        if not read.is_read1 or mate is None or mate.query_name != read.query_name or not mate.is_read2:
            raise ValueError(f"input record {read.query_name} (flag {read.flag}) is not followed by its mate")
        yield [read, mate]


def _source_read(aligned: pysam.AlignedSegment, template: list[pysam.AlignedSegment]) -> pysam.AlignedSegment:
    """The input record that an aligned record was made from."""
    if len(template) == 1:
        if aligned.is_paired:
            raise ValueError(
                f"aligned record {aligned.query_name} (flag {aligned.flag}) of a single-end read has the paired flag"
            )
        return template[0]
    if aligned.is_read1:
        return template[0]
    if aligned.is_read2:
        return template[1]
    raise ValueError(f"aligned record {aligned.query_name} (flag {aligned.flag}) has neither 0x40 nor 0x80")


class TagRestorer:
    """Copies the tags of input records to their aligned records, in place."""

    def __init__(self, contigs: set[str], per_base_tags: set[str], stats: Counter, *, bwameth: bool):
        self.contigs = contigs
        self.per_base_tags = per_base_tags
        self.stats = stats
        self.bwameth = bwameth

    def restore(self, aligned: pysam.AlignedSegment, source: pysam.AlignedSegment) -> None:
        """Add the tags of ``source`` to ``aligned``, after the bwameth fixes if they were asked for."""
        if self.bwameth:
            self._fix_split_hits(aligned)
        has_all_bases = (
            not (aligned.is_secondary or aligned.is_supplementary) and aligned.query_length == source.query_length
        )
        if not has_all_bases:
            self.stats["records_with_per_read_tags_only"] += 1
        elif self.bwameth and aligned.is_unmapped and aligned.is_reverse:
            self._fix_unmapped_reverse_sequence(aligned, source)
        self._copy_tags(aligned, source, has_all_bases=has_all_bases)
        if has_all_bases:
            self.stats["full_records"] += 1
            if self.stats["full_records"] % VERIFY_EVERY == 1:
                self._verify_sequence(aligned, source)

    def _fix_split_hits(self, aligned: pysam.AlignedSegment) -> None:
        if aligned.is_secondary and aligned.has_tag("SA"):
            aligned.flag = (aligned.flag & ~SECONDARY) | SUPPLEMENTARY
            self.stats["secondary_split_hits_to_supplementary"] += 1
        for tag in ("SA", "XA"):
            if aligned.has_tag(tag):
                value = strip_converted_contigs(aligned.get_tag(tag), self.contigs, self.stats, tag)
                aligned.set_tag(tag, value, value_type="Z")

    def _fix_unmapped_reverse_sequence(self, aligned: pysam.AlignedSegment, source: pysam.AlignedSegment) -> None:
        qualities = aligned.query_qualities  # setting the sequence clears the qualities
        aligned.query_sequence = _reverse_complement(source.query_sequence)
        aligned.query_qualities = qualities
        self.stats["unmapped_reverse_seq_fixed"] += 1

    def _copy_tags(self, aligned: pysam.AlignedSegment, source: pysam.AlignedSegment, *, has_all_bases: bool) -> None:
        for tag, source_value, value_type in source.get_tags(with_value_type=True):
            if tag != "RG" and aligned.has_tag(tag):
                continue
            value = source_value
            if tag in self.per_base_tags:
                if not has_all_bases:
                    continue
                if aligned.is_reverse:
                    value = value[::-1]
            # pysam rejects the value type "B": it takes the array subtype from the typecode of the array
            aligned.set_tag(tag, value, value_type=None if value_type == "B" else value_type)

    def _verify_sequence(self, aligned: pysam.AlignedSegment, source: pysam.AlignedSegment) -> None:
        expected = source.query_sequence
        if aligned.is_reverse:
            expected = _reverse_complement(expected)
        if expected != aligned.query_sequence:
            raise ValueError(f"SEQ of aligned record {aligned.query_name} (flag {aligned.flag}) differs from the input")
        self.stats["records_verified"] += 1


def _merge(
    aligned_records: Iterator[pysam.AlignedSegment],
    templates: Iterable[list[pysam.AlignedSegment]],
    restorer: TagRestorer,
    output: pysam.AlignmentFile,
    *,
    paired_end: bool,
) -> None:
    """Walk through both files in lockstep and write the restored records."""
    stats = restorer.stats
    pending = next(aligned_records, None)
    for template in templates:
        name = template[0].query_name
        if paired_end and len(template) == 1:
            stats["unpaired_input_records_passed_through"] += 1
            output.write(template[0])
            continue
        if pending is None:
            raise ValueError(f"the aligned BAM ended before input read {name}")
        if pending.query_name != name:
            raise ValueError(
                f"read name mismatch: input {name}, aligned {pending.query_name} (after {stats['templates']} templates)"
            )
        stats["templates"] += 1
        while pending is not None and pending.query_name == name:
            restorer.restore(pending, _source_read(pending, template))
            output.write(pending)
            stats["aligned_records_written"] += 1
            pending = next(aligned_records, None)
    if pending is not None:
        raise ValueError(f"the aligned BAM has records after the input ended: {pending.query_name}")


def restore_ug_tags(  # noqa: PLR0913
    aligned_path: str,
    input_path: str,
    dict_path: str,
    output_path: str,
    *,
    per_base_tags: Iterable[str] = tuple(DEFAULT_PER_BASE_TAGS.split(",")),
    bwameth: bool = False,
    paired_end: bool = True,
    threads: int = 2,
    command_line: str = PROGRAM,
) -> Counter:
    """
    Write the aligned BAM with the tags and header of the unaligned BAM it was made from.

    Parameters
    ----------
    aligned_path : str
        aligned BAM, with the reads in the order of ``input_path``
    input_path : str
        unaligned BAM with the Ultima tags; pairs must be adjacent, read 1 first
    dict_path : str
        sequence dictionary of the reference, with M5
    output_path : str
        output BAM
    per_base_tags : Iterable[str], optional
        tags with one value per base
    bwameth : bool, optional
        the aligned BAM is bwameth.py output: apply the bwameth fixes
    paired_end : bool, optional
        paired-end reads; if False, every input record must be single-end and aligned
    threads : int, optional
        BAM compression threads per file
    command_line : str, optional
        command line for the @PG line

    Returns
    -------
    Counter
        record counts

    Raises
    ------
    ValueError
        if the files do not match
    """
    stats: Counter = Counter()
    with (
        pysam.AlignmentFile(input_path, "rb", check_sq=False, threads=threads) as input_bam,
        pysam.AlignmentFile(aligned_path, "rb", check_sq=False, threads=threads) as aligned_bam,
    ):
        header_text, renamed = build_header(str(aligned_bam.header), str(input_bam.header), dict_path, command_line)
        if renamed:
            logger.info(f"renamed input @PG IDs: {renamed}")
        restorer = TagRestorer(set(aligned_bam.header.references), set(per_base_tags), stats, bwameth=bwameth)
        header = pysam.AlignmentHeader.from_text(header_text)
        with pysam.AlignmentFile(output_path, "wb", header=header, threads=threads) as output:
            templates = iter_templates(input_bam, stats, paired_end=paired_end)
            _merge(iter(aligned_bam), templates, restorer, output, paired_end=paired_end)
    return stats


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=PROGRAM, description="Restore the Ultima tags and header that a FASTQ-based aligner drops"
    )
    parser.add_argument("--aligned", required=True, help="aligned BAM, with the reads in the order of --input")
    parser.add_argument("--input", required=True, help="unaligned BAM that was aligned")
    parser.add_argument("--dict", required=True, help="sequence dictionary of the reference, with M5")
    parser.add_argument("--output", required=True, help="output BAM")
    parser.add_argument("--stats", required=True, help="output TSV with record counts")
    parser.add_argument(
        "--per-base-tags", default=DEFAULT_PER_BASE_TAGS, help="comma-separated tags with one value per base"
    )
    parser.add_argument(
        "--bwameth", action="store_true", help="the aligned BAM is bwameth.py output: apply the bwameth fixes"
    )
    parser.add_argument("--single-end", action="store_true", help="single-end reads: every input record was aligned")
    parser.add_argument("--threads", type=int, default=2, help="BAM compression threads per file")
    return parser.parse_args(argv[1:])


def run(argv: list[str]) -> None:
    args = parse_args(argv)
    start = time.time()
    stats = restore_ug_tags(
        args.aligned,
        args.input,
        args.dict,
        args.output,
        per_base_tags=args.per_base_tags.split(","),
        bwameth=args.bwameth,
        paired_end=not args.single_end,
        threads=args.threads,
        command_line=shlex.join([PROGRAM, *argv[1:]]),
    )
    stats["seconds"] = int(time.time() - start)
    with open(args.stats, "w", encoding="utf-8") as handle:
        for name, count in sorted(stats.items()):
            handle.write(f"{name}\t{count}\n")


def main() -> None:
    run(sys.argv)


if __name__ == "__main__":
    main()
