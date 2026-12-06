"""sv_collect_metrics: library metrics for SV evidence scoring (replaces GRIDSS CollectGridssMetrics).

Collects, in one pass over the reads (optionally restricted to regions):

* CIGAR operator length distributions (CollectCigarMetrics), used to score soft clips and indels,
* read/pair counts, maximum read lengths and proper pair fragment bounds (CollectIdsvMetrics),
* the FR insert size histogram (CollectInsertSizeMetrics), used for read pair concordance and scoring,
* PCT_CHIMERAS / PCT_PF_READS_IMPROPER_PAIRS (CollectAlignmentSummaryMetrics), used by the pipeline QC gate,
* regions with coverage of at least ``--coverage_threshold`` reads (ReportThresholdCoverage), which are blacklisted.

The output JSON is read by ``sv_annotate --metrics``.
"""

from __future__ import annotations

import argparse
import heapq
import logging
import re
import sys

import pysam
from ugbio_sv.metrics import LibraryMetrics

logger = logging.getLogger("sv_collect_metrics")


class CoverageThreshold:
    """GRIDSS SequentialCoverageThreshold: intervals where at least ``threshold`` mapped records overlap."""

    def __init__(self, threshold: int):
        self.threshold = threshold
        self.intervals: dict[str, list[list[int]]] = {}
        self._active: list[int] = []
        self._contig: str | None = None
        self._start = 0

    def add(self, read: pysam.AlignedSegment) -> None:
        if read.is_unmapped:
            return
        contig = read.reference_name
        if contig != self._contig:
            self._flush(None)
            self._contig = contig
        start, end = read.reference_start + 1, read.reference_end
        self._flush(start)
        heapq.heappush(self._active, end)
        if len(self._active) == self.threshold:
            self._start = start

    def _flush(self, position: int | None) -> None:
        active = self._active
        while active and (position is None or active[0] < position):
            if len(active) == self.threshold:
                self.intervals.setdefault(self._contig, []).append([self._start, active[0]])
            heapq.heappop(active)

    def finish(self) -> dict[str, list[list[int]]]:
        self._flush(None)
        return self.intervals


def _regions(args) -> list[tuple[str | None, int | None, int | None]]:
    regions: list[tuple[str | None, int | None, int | None]] = []
    for interval in args.interval or []:
        # contig names may contain ':' (e.g. HLA-DRB1*10:01:01), so only a trailing ":start[-end]" is a span
        m = re.match(r"^(?P<chrom>.+):(?P<span>[\d,]+(?:-[\d,]*)?)$", interval)
        chrom, span = (m.group("chrom"), m.group("span")) if m else (interval, "")
        if span:
            start, _, end = span.replace(",", "").partition("-")
            regions.append((chrom, int(start) - 1, int(end) if end else None))
        else:
            regions.append((chrom, None, None))
    if args.regions:
        with open(args.regions) as fh:
            for line in fh:
                if line.strip() and not line.startswith(("#", "track", "browser")):
                    f = line.split("\t")
                    regions.append((f[0], int(f[1]), int(f[2])))
    return regions or [(None, None, None)]


def _subsampled(bam: pysam.AlignmentFile, stride: int, block: int) -> list[tuple[str, int, int]]:
    """Every ``stride``-th block of ``block`` bases over all contigs (evenly spread sample of the genome)."""
    out = []
    i = 0
    for chrom, length in zip(bam.references, bam.lengths, strict=True):
        for start in range(0, length, block):
            if i % stride == 0:
                out.append((chrom, start, min(length, start + block)))
            i += 1
    return out


def collect(args: argparse.Namespace) -> LibraryMetrics:
    metrics = LibraryMetrics()
    coverage = CoverageThreshold(args.coverage_threshold) if args.coverage_threshold > 0 else None
    n = 0
    with pysam.AlignmentFile(args.input, reference_filename=args.reference, threads=args.threads) as bam:
        regions = _regions(args)
        if args.block_stride > 1:
            if regions != [(None, None, None)]:
                raise ValueError("--block_stride cannot be combined with --interval/--regions")
            regions = _subsampled(bam, args.block_stride, args.block_size)
        for chrom, start, end in regions:
            it = bam.fetch(chrom, start, end) if chrom is not None else bam.fetch(until_eof=True)
            for read in it:
                metrics.add_read(read)
                if coverage is not None:
                    coverage.add(read)
                n += 1
                if args.max_reads and n >= args.max_reads:
                    break
            if args.max_reads and n >= args.max_reads:
                break
    if coverage is not None:
        metrics.coverage_blacklist = coverage.finish()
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
        help="sample every N-th block of --block_size bases (1: all reads); the coverage blacklist then "
        "only covers the sampled blocks",
    )
    ap.add_argument("--block_size", type=int, default=1_000_000)
    ap.add_argument(
        "--coverage_threshold",
        type=int,
        default=25000,
        help="blacklist regions with at least this many overlapping records (0: disable)",
    )
    ap.add_argument("--threads", type=int, default=1, help="decompression threads")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(message)s",
        stream=sys.stderr,
    )
    collect(args).to_json(args.output)


if __name__ == "__main__":
    main()
