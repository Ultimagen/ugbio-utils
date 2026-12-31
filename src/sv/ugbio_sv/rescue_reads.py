"""Rescue the unmapped reads of an SV insertion: align the input's unplaced unmapped reads to the reference plus the
assembled haplotypes that carry an insertion (alt contigs), and write those placed on a haplotype's novel sequence on
the reference, for read-to-haplotype matching (sv_rematch reads them as more reads of the sample).

- Alt contigs: the primary records of ``--assembly`` (realigned haplotypes) with an insertion of at least
  ``--min_insertion`` bases or a soft clip of at least ``--min_clip`` bases; their novel parts are those insertions and
  clips.
- The unmapped reads (both mates unmapped, at the end of the input) are aligned with minimap2 (mappy, short-read preset)
  to the alt contigs (and the reference with ``--index_reference``), pairs as pairs, with gap weights that make long
  gaps cheap (``--scoring``).
- A read is rescued when its primary alignment is on an alt contig with MAPQ >= ``--min_mapq`` and overlaps the
  contig's novel part by at least ``--min_novel_overlap`` bases. Its alignment to the haplotype is composed with the
  haplotype's alignment to the reference: the novel bases become an insertion, or a soft clip at a read end. Rescued
  reads are written unpaired, with the read group of the input record and NM against the reference.
"""

from __future__ import annotations

import argparse
import gzip
import logging
import os
import shutil
import sys
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property

import mappy
import pysam
from pysam.libchtslib import HFile

logger = logging.getLogger("sv_rescue_reads")

# minimap2 scoring: match, mismatch, gap open (short, long), gap extend (short, long): a long gap costs 1/5 of a match
# per base (the -x sr default is 1/2)
DEFAULT_SCORING = "5,20,30,5,80,1"
CONTIG_PREFIX = "svrescue_"
BATCH = 2000
# the CRAM 3 end-of-file container
CRAM_EOF = "0f000000ffffffff0fe0454f4600000000010005bdd94f0001000606010001000100ee63014b"
# CIGAR operations (pysam and mappy codes)
MATCH, INSERTION, DELETION, SKIP, SOFT_CLIP, EQUAL, DIFF = 0, 1, 2, 3, 4, 7, 8
ALIGNED = (MATCH, EQUAL, DIFF)
PAIR = 2

_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(sequence: str) -> str:
    return sequence.translate(_COMPLEMENT)[::-1]


@dataclass
class AltContig:
    name: str
    chrom: str
    sequence: str
    reference_start: int
    cigar: tuple[tuple[int, int], ...]  # alignment of the contig to the reference, pysam (op, length)
    novel: list[tuple[int, int]]  # novel intervals [start, end) in contig coordinates

    @cached_property
    def reference_positions(self) -> list[int | None]:
        """The reference position (0-based) of each contig base (None: novel); computed for contigs with hits only."""
        return _reference_positions(self.reference_start, self.cigar)


def _reference_positions(reference: int, cigar) -> list[int | None]:
    """The reference position of each query base of an alignment (None: inserted or soft-clipped)."""
    positions: list[int | None] = []
    for op, length in cigar:
        if op in ALIGNED:
            positions.extend(range(reference, reference + length))
            reference += length
        elif op in (INSERTION, SOFT_CLIP):
            positions.extend([None] * length)
        elif op in (DELETION, SKIP):
            reference += length
    return positions


def alt_contigs(assembly: str, min_insertion: int, min_clip: int) -> list[AltContig]:
    """The haplotypes of ``assembly`` with an insertion >= min_insertion or a soft clip >= min_clip."""
    out = []
    with pysam.AlignmentFile(assembly) as bam:
        for record in bam.fetch(until_eof=True):
            if record.is_unmapped or record.is_secondary or record.is_supplementary or not record.cigartuples:
                continue
            if not record.query_sequence:
                continue
            novel, query = [], 0
            for op, length in record.cigartuples:
                if (op == INSERTION and length >= min_insertion) or (op == SOFT_CLIP and length >= min_clip):
                    novel.append((query, query + length))
                if op in (*ALIGNED, INSERTION, SOFT_CLIP):
                    query += length
            if novel:
                out.append(
                    AltContig(
                        f"{CONTIG_PREFIX}{len(out)}",
                        record.reference_name,
                        record.query_sequence.upper(),
                        record.reference_start,
                        tuple(record.cigartuples),
                        novel,
                    )
                )
    return out


def _novel_overlap(contig: AltContig, start: int, cigar: list[tuple[int, int]]) -> int:
    """Aligned read bases on the contig's novel sequence; ``cigar``: (length, op) pairs from contig position
    ``start`` (a deletion from the contig covers no novel base)."""
    overlap, position = 0, start
    for length, op in cigar:
        if op in ALIGNED:
            overlap += sum(
                max(0, min(position + length, novel_end) - max(position, novel_start))
                for novel_start, novel_end in contig.novel
            )
        if op in (*ALIGNED, DELETION):
            position += length
    return overlap


def _read_targets(
    read_length: int, query_start: int, cigar: list[tuple[int, int]], contig_start: int, contig: AltContig
) -> list[int | None]:
    """The reference position of each read base through the contig (None: novel, inserted or unaligned)."""
    targets: list[int | None] = [None] * query_start
    position = contig_start
    for length, op in cigar:
        if op in ALIGNED:
            targets.extend(contig.reference_positions[position : position + length])
            position += length
        elif op == INSERTION:
            targets.extend([None] * length)
        elif op == DELETION:
            position += length
    targets.extend([None] * (read_length - len(targets)))
    return targets


def _add_op(ops: list[tuple[int, int]], op: int, length: int) -> None:
    if length <= 0:
        return
    if ops and ops[-1][0] == op:
        ops[-1] = (op, ops[-1][1] + length)
    else:
        ops.append((op, length))


def lift_cigar(
    read_length: int, query_start: int, cigar: list[tuple[int, int]], contig_start: int, contig: AltContig
) -> tuple[int, list[tuple[int, int]]] | None:
    """Compose the alignment of a read (in SAM orientation: its aligned part starts at ``query_start``, ``cigar`` as
    (length, op) pairs from contig position ``contig_start``) with the contig's alignment to the reference: (reference
    start, cigar as pysam (op, length) tuples), or None when the composed alignment is not colinear or has no aligned
    base."""
    targets = _read_targets(read_length, query_start, cigar, contig_start, contig)
    aligned = [index for index, target in enumerate(targets) if target is not None]
    if not aligned:
        return None
    first, last = aligned[0], aligned[-1]
    ops: list[tuple[int, int]] = []
    _add_op(ops, SOFT_CLIP, first)
    previous = None
    for target in targets[first : last + 1]:
        if target is None:
            _add_op(ops, INSERTION, 1)
            continue
        if previous is not None:
            if target <= previous:
                return None
            _add_op(ops, DELETION, target - previous - 1)
        _add_op(ops, MATCH, 1)
        previous = target
    _add_op(ops, SOFT_CLIP, read_length - 1 - last)
    return targets[first], ops


def _nm(sequence: str, ops: list[tuple[int, int]], reference: str) -> int:
    """Edit distance of the aligned part of ``sequence`` to ``reference`` (the reference bases of its span)."""
    nm, read_position, reference_position = 0, 0, 0
    for op, length in ops:
        if op == MATCH:
            segment = reference[reference_position : reference_position + length]
            read_segment = sequence[read_position : read_position + length]
            nm += sum(1 for a, b in zip(read_segment, segment, strict=False) if a != b)
            read_position += length
            reference_position += length
        elif op == INSERTION:
            nm += length
            read_position += length
        elif op == DELETION:
            nm += length
            reference_position += length
        elif op == SOFT_CLIP:
            read_position += length
    return nm


@dataclass
class Rescued:
    name: str
    read_group: str | None
    sequence: str  # SAM orientation
    qualities: list[int] | None
    reverse: bool
    chrom: str
    start: int
    ops: list[tuple[int, int]]
    mapq: int


def _rescue_hit(hit, name, read_group, sequence, qualities, contigs, min_mapq, min_overlap) -> Rescued | None:
    if not hit.is_primary or hit.mapq < min_mapq or not hit.ctg.startswith(CONTIG_PREFIX):
        return None
    contig = contigs[hit.ctg]
    if _novel_overlap(contig, hit.r_st, hit.cigar) < min_overlap:
        return None
    reverse = hit.strand < 0
    sam_sequence = revcomp(sequence) if reverse else sequence
    sam_qualities = (qualities[::-1] if reverse else qualities) if qualities is not None else None
    query_start = len(sequence) - hit.q_en if reverse else hit.q_st
    lifted = lift_cigar(len(sequence), query_start, hit.cigar, hit.r_st, contig)
    if lifted is None:
        return None
    start, ops = lifted
    return Rescued(name, read_group, sam_sequence, sam_qualities, reverse, contig.chrom, start, ops, hit.mapq)


def _map_batch(aligner, batch, contigs, min_mapq, min_overlap) -> list[Rescued]:
    buffer = mappy.ThreadBuffer()
    out = []
    for name, reads in batch:
        if len(reads) == PAIR:
            for hit in aligner.map(reads[0][0], seq2=reads[1][0], buf=buffer):
                sequence, qualities, group = reads[0] if hit.read_num == 1 else reads[1]
                rescued = _rescue_hit(hit, name, group, sequence, qualities, contigs, min_mapq, min_overlap)
                if rescued:
                    out.append(rescued)
        else:
            for sequence, qualities, group in reads:
                for hit in aligner.map(sequence, buf=buffer):
                    rescued = _rescue_hit(hit, name, group, sequence, qualities, contigs, min_mapq, min_overlap)
                    if rescued:
                        out.append(rescued)
    return out


def unplaced_cram(path: str, index: str, output: str) -> None:
    """Copy the header and the unplaced containers (at the end) of the CRAM ``path`` to ``output``, by the byte
    offsets of its index: htslib's iterator over the unplaced reads ("*") stops after the first containers."""
    with gzip.open(index, "rt") as crai:
        rows = [line.split("\t") for line in crai if line.strip()]
    first = min(int(row[3]) for row in rows)
    unplaced = [int(row[3]) for row in rows if row[0] == "-1"]
    source = HFile(path, "r")
    try:
        with open(output, "wb") as out:
            out.write(source.read(first))
            if unplaced:
                source.seek(min(unplaced))
                while chunk := source.read(1 << 24):
                    out.write(chunk)
            else:  # no unplaced reads: an empty CRAM
                out.write(bytes.fromhex(CRAM_EOF))
    finally:
        source.close()


def _unmapped_reads(path: str, reference: str, *, unplaced_only: bool, index: str | None = None):
    """(name, [(sequence, qualities, read group)]) of the unplaced unmapped reads in their original orientation: the
    two mates of a pair together (read 1 first), any other read alone. ``unplaced_only``: ``path`` holds only them."""
    pending: dict[str, list] = {}
    with pysam.AlignmentFile(
        path, reference_filename=reference, check_sq=False, index_filename=None if unplaced_only else index
    ) as alignments:
        records = alignments.fetch(until_eof=True) if unplaced_only else alignments.fetch("*")
        for record in records:
            if record.reference_id >= 0:
                continue
            if record.is_secondary or record.is_supplementary or not record.query_sequence:
                continue
            sequence = record.query_sequence
            qualities = list(record.query_qualities) if record.query_qualities is not None else None
            if record.is_reverse:
                sequence = revcomp(sequence)
                qualities = qualities[::-1] if qualities is not None else None
            read = (sequence, qualities, record.get_tag("RG") if record.has_tag("RG") else None)
            if not (record.is_paired and (record.is_read1 or record.is_read2)):
                yield record.query_name, [read]
                continue
            slots = pending.setdefault(record.query_name, [None, None])
            slots[0 if record.is_read1 else 1] = read
            if slots[0] is not None and slots[1] is not None:
                del pending[record.query_name]
                yield record.query_name, slots
    for name, slots in pending.items():
        yield name, [read for read in slots if read is not None]


def rescue(args: argparse.Namespace) -> int:
    contigs = alt_contigs(args.assembly, args.min_insertion, args.min_clip)
    logger.info("%d haplotypes with novel sequence", len(contigs))
    with pysam.AlignmentFile(args.input, reference_filename=args.reference) as alignments:
        header = alignments.header.to_dict()
    header.pop("PG", None)
    header.setdefault("PG", []).append({"ID": "sv_rescue_reads", "PN": "sv_rescue_reads"})
    tmp = tempfile.mkdtemp(prefix="sv_rescue_", dir=args.tmp_dir)
    unsorted = os.path.join(tmp, "rescued.unsorted.bam")
    count = 0
    try:
        with pysam.AlignmentFile(unsorted, "wb", header=header) as out:
            if contigs:
                count = _align_and_write(args, contigs, tmp, out)
        pysam.sort("-o", args.output_bam, unsorted)
        pysam.index(args.output_bam)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    logger.info("%d reads rescued to %s", count, args.output_bam)
    return count


def _batches(path: str, reference: str, *, unplaced_only: bool, index: str | None = None):
    batch = []
    for item in _unmapped_reads(path, reference, unplaced_only=unplaced_only, index=index):
        batch.append(item)
        if len(batch) == BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def _aligner(reference: str | None, contigs: list[AltContig], tmp: str, scoring: str, threads: int) -> mappy.Aligner:
    """minimap2 index of the alt contigs, after the reference if given."""
    combined = os.path.join(tmp, "reference_and_haplotypes.fa")
    with open(combined, "wb") as fasta:
        if reference:
            with open(reference, "rb") as reference_file:
                shutil.copyfileobj(reference_file, fasta)
        for contig in contigs:
            fasta.write(f"\n>{contig.name}\n{contig.sequence}\n".encode())
    aligner = mappy.Aligner(combined, preset="sr", scoring=[int(v) for v in scoring.split(",")], n_threads=threads)
    if not aligner:
        raise RuntimeError(f"cannot build the minimap2 index of {combined}")
    os.remove(combined)
    return aligner


def _align_and_write(args, contigs: list[AltContig], tmp: str, out: pysam.AlignmentFile) -> int:
    reads, unplaced_only = args.input, False
    if args.input.endswith(".cram"):
        reads, unplaced_only = os.path.join(tmp, "unplaced.cram"), True
        unplaced_cram(args.input, args.input_index or args.input + ".crai", reads)
    aligner = _aligner(args.reference if args.index_reference else None, contigs, tmp, args.scoring, args.threads)
    by_name = {contig.name: contig for contig in contigs}
    reference = pysam.FastaFile(args.reference)

    def write(future) -> int:
        rescued_reads = future.result()
        for rescued in rescued_reads:
            out.write(_record(rescued, out.header, reference))
        return len(rescued_reads)

    count = 0
    pending: deque = deque()
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for batch in _batches(reads, args.reference, unplaced_only=unplaced_only, index=args.input_index):
            pending.append(pool.submit(_map_batch, aligner, batch, by_name, args.min_mapq, args.min_novel_overlap))
            if len(pending) > 2 * args.threads:
                count += write(pending.popleft())
        while pending:
            count += write(pending.popleft())
    return count


def _record(rescued: Rescued, header: pysam.AlignmentHeader, reference: pysam.FastaFile) -> pysam.AlignedSegment:
    """The rescued read as an unpaired record on the reference, with NM and the read group of the input record."""
    span = sum(length for op, length in rescued.ops if op in (MATCH, DELETION))
    window = reference.fetch(rescued.chrom, rescued.start, rescued.start + span).upper()
    record = pysam.AlignedSegment(header)
    record.query_name = rescued.name
    record.query_sequence = rescued.sequence
    if rescued.qualities is not None:
        record.query_qualities = pysam.qualitystring_to_array("".join(chr(q + 33) for q in rescued.qualities))
    record.flag = 16 if rescued.reverse else 0
    record.reference_name = rescued.chrom
    record.reference_start = rescued.start
    record.mapping_quality = rescued.mapq
    record.cigartuples = rescued.ops
    tags = [("NM", _nm(rescued.sequence, rescued.ops, window))]
    if rescued.read_group:
        tags.append(("RG", rescued.read_group))
    record.set_tags(tags)
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="sv_rescue_reads", description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, help="Input CRAM/BAM (indexed); its unplaced unmapped reads are aligned")
    p.add_argument("--input_index", default=None, help="Index of the input (default: the input name + .crai/.bai)")
    p.add_argument("--assembly", required=True, help="Realigned haplotypes (BAM): the alt contigs")
    p.add_argument("--reference", required=True, help="Reference FASTA (indexed)")
    p.add_argument("--output_bam", required=True, help="Rescued reads on the reference (sorted BAM, with an index)")
    p.add_argument("--min_insertion", type=int, default=50, help="Haplotype insertion length of an alt contig (50)")
    p.add_argument("--min_clip", type=int, default=30, help="Haplotype soft clip length of an alt contig (30)")
    p.add_argument("--min_mapq", type=int, default=20, help="Minimum MAPQ of a rescued read (20)")
    p.add_argument(
        "--min_novel_overlap", type=int, default=30, help="Minimum overlap of a rescued read with novel sequence (30)"
    )
    p.add_argument(
        "--scoring",
        default=DEFAULT_SCORING,
        help="minimap2 scoring: match,mismatch,open,extend,long_open,long_extend (default %(default)s)",
    )
    p.add_argument(
        "--index_reference",
        action="store_true",
        help="Align to the reference too, not only to the alt contigs (a read better placed on the reference is not "
        "rescued; about 20 GB more memory for hg38)",
    )
    p.add_argument("--threads", type=int, default=os.cpu_count() or 1, help="Threads (default: all)")
    p.add_argument("--tmp_dir", default=None, help="Directory of the temporary files (the reference copy)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    rescue(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
