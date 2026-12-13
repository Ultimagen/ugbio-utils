"""sv_collect_metrics: library metrics for sv_annotate (replaces GRIDSS CollectGridssMetrics).

Collects, in one pass over the reads (optionally restricted to regions):

* read/pair counts, maximum read lengths and proper pair fragment bounds (CollectIdsvMetrics),
* the FR insert size histogram (CollectInsertSizeMetrics), used for read pair concordance (REFPAIR),
* PCT_CHIMERAS / PCT_PF_READS_IMPROPER_PAIRS (CollectAlignmentSummaryMetrics), used by the pipeline QC gate.

The output JSON is read by ``sv_annotate --metrics``.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys

import pysam
from ugbio_sv.metrics import LibraryMetrics

logger = logging.getLogger("sv_collect_metrics")


# (contig, 0-based start, end, keep_from): reads starting before ``keep_from`` were already counted by the
# previous region of the contig. None contig: the whole file in order; "*": the unplaced unmapped reads.
Region = tuple[str | None, int | None, int | None, int | None]


def parse_interval(interval: str, lengths: dict[str, int]) -> tuple[str, int, int]:
    """``chr[:start[-end]]`` (1-based, inclusive) to a 0-based half-open interval.

    A whole contig name is matched first: contig names may contain ':' (e.g. ``HLA-DRB1*10:01:01``).
    """
    if interval in lengths:
        return interval, 0, lengths[interval]
    m = re.match(r"^(?P<chrom>.+):(?P<start>[\d,]+)(?:-(?P<end>[\d,]*))?$", interval)
    if m is None or m.group("chrom") not in lengths:
        raise ValueError(f"unknown contig in interval {interval!r}")
    chrom = m.group("chrom")
    end = m.group("end")
    return chrom, int(m.group("start").replace(",", "")) - 1, int(end.replace(",", "")) if end else lengths[chrom]


def merge_intervals(intervals: list[tuple[str, int, int]], references: tuple[str, ...]) -> list[Region]:
    """Sort and merge overlapping or adjacent intervals; set ``keep_from`` so a read spanning two is counted once."""
    order = {c: i for i, c in enumerate(references)}
    merged: list[list] = []
    for chrom, start, end in sorted(intervals, key=lambda r: (order[r[0]], r[1], r[2])):
        if merged and merged[-1][0] == chrom and start <= merged[-1][2]:
            merged[-1][2] = max(merged[-1][2], end)
        else:
            merged.append([chrom, start, end])
    out: list[Region] = []
    for i, (chrom, start, end) in enumerate(merged):
        prev_end = merged[i - 1][2] if i and merged[i - 1][0] == chrom else None
        out.append((chrom, start, end, prev_end))
    return out


def _requested(args: argparse.Namespace, lengths: dict[str, int]) -> list[tuple[str, int, int]]:
    intervals = [parse_interval(i, lengths) for i in args.interval or []]
    if args.regions:
        with open(args.regions) as fh:
            for line in fh:
                if line.strip() and not line.startswith(("#", "track", "browser")):
                    f = line.rstrip("\n").split("\t")
                    intervals.append((f[0], int(f[1]), int(f[2])))
    return intervals


def subsampled(references: tuple[str, ...], lengths: tuple[int, ...], stride: int, block: int) -> list[tuple]:
    """Every ``stride``-th block of ``block`` bases over all contigs (evenly spread sample of the genome)."""
    out = []
    i = 0
    for chrom, length in zip(references, lengths, strict=True):
        for start in range(0, length, block):
            if i % stride == 0:
                out.append((chrom, start, min(length, start + block)))
            i += 1
    return out


def plan_regions(args: argparse.Namespace, references: tuple[str, ...], lengths: tuple[int, ...]) -> list[Region]:
    """The regions to read; with ``--processes`` > 1 they are cut into ``--chunk_size`` pieces."""
    requested = _requested(args, dict(zip(references, lengths, strict=True)))
    if args.block_stride > 1:
        if requested:
            raise ValueError("--block_stride cannot be combined with --interval/--regions")
        requested = subsampled(references, lengths, args.block_stride, args.block_size)
    if requested:
        regions = merge_intervals(requested, references)
    elif args.processes <= 1:
        return [(None, None, None, None)]
    else:
        regions = [(chrom, 0, length, None) for chrom, length in zip(references, lengths, strict=True)]
    if args.processes > 1:
        regions = split_regions(regions, args.chunk_size)
    return regions if requested else [*regions, ("*", None, None, None)]


def split_regions(regions: list[Region], size: int) -> list[Region]:
    """Cut regions into pieces of ``size`` bases; a read is counted by the piece it starts in."""
    out: list[Region] = []
    for chrom, start, end, keep_from in regions:
        for piece in range(start, end, size):
            out.append((chrom, piece, min(end, piece + size), keep_from if piece == start else piece))
    return out


def _batches(regions: list[Region], chunk_size: int) -> list[list[Region]]:
    """Group consecutive regions into tasks of about ``chunk_size`` bases (many small contigs share a task)."""
    batches: list[list[Region]] = []
    size = chunk_size
    for region in regions:
        span = region[2] - region[1] if region[1] is not None and region[2] is not None else chunk_size
        if size + span > chunk_size:
            batches.append([])
            size = 0
        batches[-1].append(region)
        size += span
    return batches


def collect_regions(
    path: str, reference: str | None, regions: list[Region], threads: int = 1, max_reads: int = 0
) -> tuple[LibraryMetrics, int]:
    """Metrics of the records in ``regions`` (each record counted once); returns the metrics and the record count."""
    metrics = LibraryMetrics()
    n = 0
    with pysam.AlignmentFile(path, reference_filename=reference, threads=threads) as bam:
        for chrom, start, end, keep_from in regions:
            if chrom is None:
                it = bam.fetch(until_eof=True)
            elif chrom == "*":
                it = bam.fetch(region="*")
            else:
                it = bam.fetch(chrom, start, end)
            for read in it:
                if keep_from is not None and read.reference_start < keep_from:
                    continue
                metrics.add_read(read)
                n += 1
                if max_reads and n >= max_reads:
                    return metrics, n
    return metrics, n


def _collect_task(task: tuple[str, str | None, list[Region]]) -> tuple[LibraryMetrics, int]:
    path, reference, regions = task
    return collect_regions(path, reference, regions)


def collect(args: argparse.Namespace) -> LibraryMetrics:
    with pysam.AlignmentFile(args.input, reference_filename=args.reference) as bam:
        references, lengths = bam.references, bam.lengths
    regions = plan_regions(args, references, lengths)
    if args.processes <= 1:
        metrics, n = collect_regions(args.input, args.reference, regions, args.threads, args.max_reads)
    else:
        if args.max_reads:
            raise ValueError("--max_reads needs --processes 1")
        from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415
        from multiprocessing import get_context  # noqa: PLC0415

        tasks = [(args.input, args.reference, batch) for batch in _batches(regions, args.chunk_size)]
        metrics, n = LibraryMetrics(), 0
        with ProcessPoolExecutor(max_workers=args.processes, mp_context=get_context("spawn")) as pool:
            for part, count in pool.map(_collect_task, tasks):
                metrics.merge(part)
                n += count
    metrics.finalise()
    logger.info(
        "%d records: %d reads, %d pairs, max read length %d, PCT_CHIMERAS %.4f, PCT_PF_READS_IMPROPER_PAIRS %.4f",
        n,
        metrics.reads,
        metrics.read_pairs,
        metrics.max_read_length,
        metrics.pct_chimeras,
        metrics.pct_improper_pairs,
    )
    return metrics


def write_alignment_summary(metrics: LibraryMetrics, path: str) -> None:
    """The Picard ``alignment_summary_metrics`` columns read by the pipeline's chimeric rate check."""
    columns = ["CATEGORY", "PF_READS_ALIGNED", "PF_READS_IMPROPER_PAIRS", "PCT_PF_READS_IMPROPER_PAIRS", "PCT_CHIMERAS"]
    row = [
        "PAIR" if metrics.read_pairs else "UNPAIRED",
        str(metrics.pf_reads_aligned),
        str(metrics.pf_reads_improper_pairs),
        f"{metrics.pct_improper_pairs:.6f}",
        f"{metrics.pct_chimeras:.6f}",
    ]
    with open(path, "w") as out:
        out.write("## METRICS CLASS\tpicard.analysis.AlignmentSummaryMetrics\n")
        out.write("\t".join(columns) + "\n" + "\t".join(row) + "\n\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="sv_collect_metrics", description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="CRAM/BAM")
    ap.add_argument("--reference", help="reference FASTA (required for CRAM)")
    ap.add_argument("--output", required=True, help="output metrics JSON")
    ap.add_argument("--interval", action="append", help="region chr[:start-end] to collect over (repeatable)")
    ap.add_argument("--regions", help="BED of regions to collect over")
    ap.add_argument("--max_reads", type=int, default=0, help="stop after this many records (0: all)")
    ap.add_argument(
        "--block_stride",
        type=int,
        default=1,
        help="sample every N-th block of --block_size bases (1: all reads)",
    )
    ap.add_argument("--block_size", type=int, default=1_000_000)
    ap.add_argument("--threads", type=int, default=1, help="decompression threads (with --processes 1)")
    ap.add_argument("--processes", type=int, default=1, help="worker processes, each reading part of the genome")
    ap.add_argument("--chunk_size", type=int, default=5_000_000, help="bases per task with --processes > 1")
    ap.add_argument(
        "--alignment_summary_metrics",
        help="also write PCT_CHIMERAS / PCT_PF_READS_IMPROPER_PAIRS as a Picard alignment_summary_metrics table",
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
