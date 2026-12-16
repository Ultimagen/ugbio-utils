"""
Build a cohort of read counts for the cohort CNV caller (call_cohort_cnvs) from the per-base depth bedGraphs of its
samples.

build_cohort_counts: the genome (fasta index, --chromosomes) tiled with --window-length bins, then for every sample
the mean of its bedGraph values over each bin (as bedtools map -c 4 -o mean prints it, bins without records: 0;
depth-0 records skipped, so mosdepth's per-base output can be given),
written as a cohort parquet (chrom, start 0-based, end, one column per sample).
"""

import argparse
import os
import sys
import time

import numba
import pandas as pd
from ugbio_cnv.cohort_io import bedgraph_bin_means, genome_bins, write_cohort_parquet
from ugbio_core.logger import logger

DEFAULT_CHROMOSOMES = [f"chr{c}" for c in [*range(1, 23), "X", "Y"]]


def build_cohort_counts(  # noqa: PLR0913
    bedgraphs: list[str],
    sample_names: list[str],
    fasta_index: str,
    output: str,
    window_length: int = 1000,
    chromosomes: list[str] | None = None,
    threads: int = 4,
) -> pd.DataFrame:
    """
    Mean depth of every sample in every bin, written to output as a cohort parquet.

    Parameters
    ----------
    bedgraphs : list[str]
        per-base depth bedGraph of every sample (.gz ok)
    sample_names : list[str]
        sample names, in the order of the bedGraphs
    fasta_index : str
        reference .fai (chromosome lengths)
    output : str
        output parquet
    window_length : int
        bin length
    chromosomes : list[str] | None
        chromosomes of the bins, in this order; None: all the chromosomes of the fasta index
    threads : int
        threads of the bedGraph parsing

    Returns
    -------
    pd.DataFrame
        the cohort (chrom, start 1-based, end, one column per sample)
    """
    if len(bedgraphs) != len(sample_names):
        raise ValueError(f"{len(bedgraphs)} bedGraphs for {len(sample_names)} sample names")
    if len(set(sample_names)) != len(sample_names):
        raise ValueError("duplicated sample names")
    t0 = time.time()
    bins = genome_bins(fasta_index, window_length, chromosomes)
    columns = {}
    for name, bedgraph in zip(sample_names, bedgraphs, strict=True):
        columns[name] = bedgraph_bin_means(bedgraph, bins, threads)
        logger.info(f"{name}: {bedgraph} ({time.time() - t0:.0f}s)")
    cohort = pd.concat([bins, pd.DataFrame(columns)], axis=1)
    write_cohort_parquet(cohort, output)
    logger.info(f"{output}: {len(bins)} bins, {len(sample_names)} samples ({time.time() - t0:.0f}s)")
    return cohort


def _read_list(path: str) -> list[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="build_cohort_counts",
        description="Cohort of read counts (parquet) for call_cohort_cnvs from the per-base depth of its samples",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--bedgraphs", nargs="+", help="Per-base depth bedGraphs of the samples (.gz ok)")
    src.add_argument("--bedgraphs-list", help="File with one bedGraph path per line")
    names = parser.add_mutually_exclusive_group(required=True)
    names.add_argument("--sample-names", nargs="+", help="Sample names, in the order of the bedGraphs")
    names.add_argument("--sample-names-list", help="File with one sample name per line")
    parser.add_argument("--fasta-index", required=True, help="Reference .fai (chromosome lengths)")
    parser.add_argument("--output", required=True, help="Output cohort parquet")
    parser.add_argument("--window-length", type=int, default=1000, help="Bin length, default 1000")
    parser.add_argument(
        "--chromosomes", nargs="+", default=DEFAULT_CHROMOSOMES, help="Chromosomes of the bins, default chr1-22, X, Y"
    )
    parser.add_argument("--threads", type=int, default=0, help="Threads (decompression, parsing), default all cores")
    return parser.parse_args(argv)


def run(argv: list[str]):
    a = parse_args(argv[1:])
    threads = a.threads if a.threads > 0 else (os.cpu_count() or 1)
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    build_cohort_counts(
        a.bedgraphs or _read_list(a.bedgraphs_list),
        a.sample_names or _read_list(a.sample_names_list),
        a.fasta_index,
        a.output,
        a.window_length,
        a.chromosomes,
        threads,
    )


def main():
    run(sys.argv)


if __name__ == "__main__":
    main()
