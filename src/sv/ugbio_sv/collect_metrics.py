"""sv_collect_metrics: library metrics for sv_annotate (replaces GRIDSS CollectGridssMetrics).

Collects, in one pass over the reads:

* the pair count and maximum read lengths (CollectIdsvMetrics),
* the concordant fragment size range, the central 99.5% of the FR insert size histogram (CollectInsertSizeMetrics),
  used for read pair concordance (REFPAIR),
* PCT_CHIMERAS (CollectAlignmentSummaryMetrics), used by the pipeline QC gate.

The output JSON is read by ``sv_annotate --metrics``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from itertools import repeat

import pysam
from ugbio_sv.metrics import LibraryMetrics

logger = logging.getLogger("sv_collect_metrics")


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


def collect_regions(
    path: str, reference: str | None, regions: list[Region], threads: int = 1
) -> tuple[LibraryMetrics, int]:
    """Metrics of the records in ``regions`` (each record counted once); returns the metrics and the record count."""
    metrics = LibraryMetrics()
    n = 0
    with pysam.AlignmentFile(path, reference_filename=reference, threads=threads) as bam:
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


def collect(args: argparse.Namespace) -> LibraryMetrics:
    with pysam.AlignmentFile(args.input, reference_filename=args.reference) as bam:
        references, lengths = bam.references, bam.lengths
    tasks = plan_tasks(references, lengths, args.processes, args.chunk_size)
    if args.processes <= 1:
        metrics, n = collect_regions(args.input, args.reference, tasks[0], args.threads)
    else:
        from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415
        from multiprocessing import get_context  # noqa: PLC0415

        metrics, n = LibraryMetrics(), 0
        with ProcessPoolExecutor(max_workers=args.processes, mp_context=get_context("spawn")) as pool:
            for part, count in pool.map(collect_regions, repeat(args.input), repeat(args.reference), tasks):
                metrics.merge(part)
                n += count
    metrics.finalise()
    logger.info(
        "%d records: %d pairs, max read length %d, fragment size %d-%d, PCT_CHIMERAS %.4f",
        n,
        metrics.read_pairs,
        metrics.max_read_length,
        metrics.min_fragment_size,
        metrics.max_fragment_size,
        metrics.pct_chimeras,
    )
    return metrics


def write_alignment_summary(metrics: LibraryMetrics, path: str) -> None:
    """The Picard ``alignment_summary_metrics`` columns read by the pipeline's chimeric rate check."""
    columns = ["CATEGORY", "PCT_CHIMERAS"]
    row = ["PAIR" if metrics.read_pairs else "UNPAIRED", f"{metrics.pct_chimeras:.6f}"]
    with open(path, "w") as out:
        out.write("## METRICS CLASS\tpicard.analysis.AlignmentSummaryMetrics\n")
        out.write("\t".join(columns) + "\n" + "\t".join(row) + "\n\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="sv_collect_metrics", description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="CRAM/BAM")
    ap.add_argument("--reference", help="reference FASTA (required for CRAM)")
    ap.add_argument("--output", required=True, help="output metrics JSON")
    ap.add_argument("--threads", type=int, default=1, help="decompression threads (with --processes 1)")
    ap.add_argument("--processes", type=int, default=1, help="worker processes, each reading part of the genome")
    ap.add_argument("--chunk_size", type=int, default=5_000_000, help="bases per task with --processes > 1")
    ap.add_argument(
        "--alignment_summary_metrics",
        help="also write PCT_CHIMERAS as a Picard alignment_summary_metrics table",
    )
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(message)s",
        stream=sys.stderr,
    )
    metrics = collect(args)
    metrics.to_json(args.output)
    if args.alignment_summary_metrics:
        write_alignment_summary(metrics, args.alignment_summary_metrics)


if __name__ == "__main__":
    main()
