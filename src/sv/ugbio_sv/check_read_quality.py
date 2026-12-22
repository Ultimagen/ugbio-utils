"""sv_check_read_quality: the chimeric read rate of a CRAM/BAM, and the SV pipeline's read quality gate.

Computes PCT_CHIMERAS (as Picard CollectAlignmentSummaryMetrics) in one pass over the reads and writes it to a JSON.
With ``--max_chimeric_rate`` it fails when the rate is above that value, so the pipeline stops before calling SVs
on a library with too many chimeric reads. Replaces GRIDSS CollectGridssMetrics and the pipeline's chimeric rate
check.
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context

import pysam
from ugbio_sv.metrics import LibraryMetrics

logger = logging.getLogger("sv_check_read_quality")

CHUNK_SIZE = 5_000_000  # bases per task with --processes > 1


# (contig, 0-based start, end): a read is counted by the region it starts in, so a read crossing two regions is
# counted once. Contig None: the whole file in order; "*": the unplaced unmapped reads.
Region = tuple[str | None, int, int]


def plan_tasks(
    references: tuple[str, ...], lengths: tuple[int, ...], processes: int, chunk_size: int
) -> list[list[Region]]:
    """The regions each worker reads: one task over the whole file with one process; otherwise every contig cut into
    ``chunk_size`` pieces, consecutive small contigs grouped into a task of about ``chunk_size`` bases, and a last
    task for the unplaced unmapped reads."""
    if processes <= 1:
        return [[(None, 0, 0)]]
    tasks: list[list[Region]] = []
    size = chunk_size
    for chrom, length in zip(references, lengths, strict=True):
        for start in range(0, length, chunk_size):
            end = min(length, start + chunk_size)
            if size + end - start > chunk_size:
                tasks.append([])
                size = 0
            tasks[-1].append((chrom, start, end))
            size += end - start
    return [*tasks, [("*", 0, 0)]]


def collect_regions(path: str, reference: str | None, regions: list[Region]) -> tuple[LibraryMetrics, int]:
    """Metrics of the records in ``regions`` (each record counted once); returns the metrics and the record count."""
    metrics = LibraryMetrics()
    n = 0
    with pysam.AlignmentFile(path, reference_filename=reference) as bam:
        for chrom, start, end in regions:
            if chrom is None:
                it = bam.fetch(until_eof=True)
            elif chrom == "*":
                it = bam.fetch(region="*")
            else:
                it = (read for read in bam.fetch(chrom, start, end) if read.reference_start >= start)
            for read in it:
                metrics.add_read(read)
                n += 1
    return metrics, n


def collect(args: argparse.Namespace, chunk_size: int = CHUNK_SIZE) -> LibraryMetrics:
    """The metrics of ``args.input``, collected in ``args.processes`` processes over chunks of ``chunk_size`` bases."""
    with pysam.AlignmentFile(args.input, reference_filename=args.reference) as bam:
        references, lengths = bam.references, bam.lengths
    tasks = plan_tasks(references, lengths, args.processes, chunk_size)
    if args.processes <= 1:
        metrics, n = collect_regions(args.input, args.reference, tasks[0])
    else:
        metrics, n = LibraryMetrics(), 0
        with ProcessPoolExecutor(max_workers=args.processes, mp_context=get_context("spawn")) as pool:
            for part, count in pool.map(collect_regions, repeat(args.input), repeat(args.reference), tasks):
                metrics.merge(part)
                n += count
    logger.info("%d records: PCT_CHIMERAS %.4f", n, metrics.pct_chimeras)
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="sv_check_read_quality", description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="CRAM/BAM")
    ap.add_argument("--reference", help="reference FASTA (required for CRAM)")
    ap.add_argument("--output", required=True, help="output JSON with the chimeric read counts and pct_chimeras")
    ap.add_argument("--processes", type=int, default=1, help="worker processes, each reading part of the genome")
    ap.add_argument("--max_chimeric_rate", type=float, help="fail (exit code 1) when PCT_CHIMERAS is above this value")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(message)s",
        stream=sys.stderr,
    )
    metrics = collect(args)
    metrics.to_json(args.output)
    if args.max_chimeric_rate is not None and metrics.pct_chimeras > args.max_chimeric_rate:
        logger.error(
            "%s: the chimeric read rate %.4f is above --max_chimeric_rate %s",
            args.input,
            metrics.pct_chimeras,
            args.max_chimeric_rate,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
