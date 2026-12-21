"""
Cohort CNV caller: calls CNVs by comparing samples with a cohort of read counts (the cn.mops method).

Two modes:
- Single sample (--bedgraph, --sample-name and --fasta-index): one new sample is called against the cohort.
- Cohort (no --bedgraph): every sample of the cohort is called.

Steps:
1. Read the cohort (a parquet made by build_cohort_counts).
2. Single sample: compute the sample's mean depth in each cohort bin from its bedGraph and add it to the cohort.
   With several bedGraphs, their means are summed.
3. Rebin all the samples to --window-length (consecutive bins are summed).
4. Normalize the read counts (cohort_normalize). The chrX ploidy comes from --ploidy, or is estimated from chrX.
5. Run the copy-number model and segment each called sample (cohort_cnv_model). With --mod-cnv, the moderate
   classes CN1.5 and CN2.5 are called too.

Outputs, in --out-dir. For each called sample S:
- S.cnvs.bed: the calls (chrom, start, end, CN), the input of process_cnvs
- S.cov.bed: normalized coverage
- S.raw.cov.bed: coverage before normalization
And for all the samples:
- cohort.cov.bed: mean normalized coverage
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
import pandas as pd
from ugbio_cnv.cohort_cnv_model import CohortCnvParams, call_cnvs, em_bins, integer_copy_numbers
from ugbio_cnv.cohort_io import (
    bed_prefixes,
    bedgraph_bin_means,
    bin_table,
    read_cohort_parquet,
    write_cov_bed,
)
from ugbio_cnv.cohort_normalize import normalize_genomewide, rebin
from ugbio_core.logger import logger


def read_ploidy(path: str) -> np.ndarray:
    """The ploidy file: chrX ploidy of every sample of the cohort (and then of the added sample), one per line."""
    with open(path) as f:
        return np.array([float(line) for line in f.read().splitlines() if line.strip()])


def write_cnvs_bed(cnvs: pd.DataFrame, path: str) -> None:
    """The calls as BED: chrom, start (0-based), end, CN (the process_cnvs input)."""
    pd.DataFrame({"chrom": cnvs["chrom"], "start": cnvs["start"] - 1, "end": cnvs["end"], "CN": cnvs["CN"]}).to_csv(
        path, sep="\t", header=False, index=False
    )


def _write_coverage_beds(  # noqa: PLR0913
    bins: pd.DataFrame, x: np.ndarray, x_norm: np.ndarray, names: list[str], columns: list[int], out_dir: str
) -> None:
    """
    Write the coverage BEDs: cohort.cov.bed (the mean normalized coverage of all the samples), and for every called
    sample S.cov.bed (normalized) and S.raw.cov.bed (before normalization).

    Parameters
    ----------
    bins : pd.DataFrame
        chrom, start (1-based), end
    x, x_norm : np.ndarray
        read counts before and after normalization, bins x samples
    names : list[str]
        names of the called samples
    columns : list[int]
        their columns in x and x_norm
    out_dir : str
        output directory
    """
    prefixes = bed_prefixes(bins)  # the bin part of the lines, the same in every BED
    write_cov_bed(prefixes, x_norm.mean(axis=1), os.path.join(out_dir, "cohort.cov.bed"))
    for name, k in zip(names, columns, strict=True):
        write_cov_bed(prefixes, x_norm[:, k], os.path.join(out_dir, f"{name}.cov.bed"))
        write_cov_bed(prefixes, x[:, k], os.path.join(out_dir, f"{name}.raw.cov.bed"))


def call_cohort_cnvs(  # noqa: PLR0913
    cohort_path: str,
    ploidy_file: str | None,
    out_dir: str,
    bedgraph: str | list[str] | None = None,
    sample_name: str | None = None,
    fasta_index: str | None = None,
    window_length: int = 1000,
    chrx_name: str = "chrX",
    chry_name: str = "chrY",
    params: CohortCnvParams | None = None,
    threads: int = 4,
) -> pd.DataFrame:
    """
    Call the CNVs of one sample against the cohort, or of every sample of the cohort.

    Parameters
    ----------
    cohort_path : str
        cohort parquet (build_cohort_counts)
    ploidy_file : str | None
        chrX ploidy of the cohort samples (and then of the sample), one per line; None: estimated from chrX
    out_dir : str
        output directory (see the module doc)
    bedgraph : str | list[str] | None
        per-base depth bedGraph(s) of the sample (several: their bin means are summed); None: cohort mode
    sample_name : str | None
        name of the sample (with bedgraph)
    fasta_index : str | None
        .fai of the reference of the bedGraph (with bedgraph)
    window_length : int
        bin length of the calling, a multiple of the cohort's
    chrx_name, chry_name : str
        sex chromosome names in the cohort
    params : CohortCnvParams | None
        model parameters; None: CohortCnvParams.mod_cnv()
    threads : int
        threads of the bedGraph decompression and of the model

    Returns
    -------
    pd.DataFrame
        the calls of the called samples: chrom, start (1-based), end, sampleName, median and mean sINI, CN
    """
    if (bedgraph is None) != (sample_name is None):
        raise ValueError("give both the bedgraph and the sample name of the sample, or neither (cohort mode)")
    if bedgraph is not None and fasta_index is None:
        raise ValueError("the bedgraph needs the fasta index of its reference")
    p = params or CohortCnvParams.mod_cnv()
    t0 = time.time()
    cohort = read_cohort_parquet(cohort_path)
    samples = cohort.columns.tolist()
    logger.info(f"cohort {cohort_path}: {len(cohort)} bins, {len(samples)} samples ({time.time() - t0:.0f}s)")
    if bedgraph is not None:
        if sample_name in samples:
            raise ValueError(f"sample {sample_name} is already in the cohort {cohort_path}")
        raw = np.zeros(len(cohort))
        for path in [bedgraph] if isinstance(bedgraph, str) else bedgraph:
            raw += bedgraph_bin_means(path, bin_table(cohort), fasta_index, threads)
            logger.info(f"{path}: mean depth of the bins ({time.time() - t0:.0f}s)")
        cohort[sample_name] = raw  # on the cohort's bins, so that the sample is rebinned as the cohort samples
        names = [*samples, sample_name]
        called = [len(samples)]
    else:
        names = samples
        called = list(range(len(samples)))
    cohort = rebin(cohort, window_length)
    bins = bin_table(cohort)
    x = cohort[names].to_numpy(dtype=np.float64)
    del cohort
    x_norm = normalize_genomewide(
        x, bins["chrom"].to_numpy(), read_ploidy(ploidy_file) if ploidy_file else None, chrx_name, chry_name
    )
    logger.info(f"normalized ({time.time() - t0:.0f}s)")
    os.makedirs(out_dir, exist_ok=True)
    with ThreadPoolExecutor(1) as writer:  # the coverage BEDs are written in a thread while the model runs
        beds = writer.submit(_write_coverage_beds, bins, x, x_norm, [names[k] for k in called], called, out_dir)
        sini, _ = em_bins(x_norm, p, called)
        logger.info(f"local modeling ({time.time() - t0:.0f}s)")
        all_calls = []
        for j, k in enumerate(called):
            cnvs = call_cnvs(bins, sini[:, j], p, threads)
            cnvs["sampleName"] = names[k]
            cnvs["CN"] = integer_copy_numbers(cnvs, x_norm, k, p)
            write_cnvs_bed(cnvs, os.path.join(out_dir, f"{names[k]}.cnvs.bed"))
            all_calls.append(cnvs)
        logger.info(f"{len(called)} samples: {sum(map(len, all_calls))} CNVs ({time.time() - t0:.0f}s)")
        beds.result()
    logger.info(f"done ({time.time() - t0:.0f}s)")
    return pd.concat(all_calls, ignore_index=True)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="call_cohort_cnvs",
        description="CNV calls of one sample against the genome's cohort of read counts, or of all the cohort samples",
    )
    parser.add_argument("--cohort", required=True, help="Cohort read counts (parquet, see build_cohort_counts)")
    parser.add_argument(
        "--ploidy",
        help="chrX ploidy (1 or 2) of the cohort samples and then of the sample, one per line; without it, estimated "
        "from the chrX coverage",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument(
        "--bedgraph",
        nargs="+",
        help="Per-base depth bedGraph of the sample (.gz ok; several: their bin means are summed); without it, the "
        "cohort samples are called",
    )
    parser.add_argument("--sample-name", help="Sample name of --bedgraph (the sampleName of the calls)")
    parser.add_argument(
        "--fasta-index", help="Reference .fai of --bedgraph (its chromosomes, in the order of the bedGraph)"
    )
    parser.add_argument("--window-length", type=int, default=1000, help="Bin length, default 1000")
    parser.add_argument("--chrX-name", default="chrX", help="chrX name in the cohort, default chrX")
    parser.add_argument("--chrY-name", default="chrY", help="chrY name in the cohort, default chrY")
    parser.add_argument("--min-width", type=int, default=2, help="Minimal CNV length in bins, default 2")
    parser.add_argument(
        "--mod-cnv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also call moderate CNVs (CN1.5 / CN2.5 classes), default true",
    )
    parser.add_argument(
        "--threads", type=int, default=0, help="Threads (decompression, local modeling), default all cores"
    )
    return parser.parse_args(argv)


def run(argv: list[str]) -> pd.DataFrame:
    a = parse_args(argv[1:])
    threads = a.threads if a.threads > 0 else (os.cpu_count() or 1)
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    params = CohortCnvParams.mod_cnv(a.min_width) if a.mod_cnv else CohortCnvParams(min_width=a.min_width)
    return call_cohort_cnvs(
        a.cohort,
        a.ploidy,
        a.out_dir,
        a.bedgraph,
        a.sample_name,
        a.fasta_index,
        a.window_length,
        a.chrX_name,
        a.chrY_name,
        params,
        threads,
    )


def main():
    run(sys.argv)


if __name__ == "__main__":
    main()
