"""
Read-count normalization of the cohort CNV caller (the normalization of the cn.mops method).

The model compares the samples bin by bin, so they must be on the same scale. normalize_genomewide:
1. Scales every sample so that its mean autosome coverage is the cohort's mean (a 40x and a 30x sample become alike).
2. Divides all the samples by the same Poisson correction, so that a typical bin has variance = mean across the
   samples, as the model assumes (the most common variance-to-mean ratio of the autosome bins).
3. Doubles chrX and chrY of the samples with one chrX (males), so they compare with the females. The chrX ploidy is
   from the ploidy file, or estimated from the chrX coverage.

Some autosome bins have almost no reads in any sample (every sample < 1): centromeres, gaps in the reference. They
are ignored when the scaling of the samples is computed, and set to 0. Only autosome bins are set to 0: the R cn.mops
code also set to 0 the chrX / chrY bins at the same positions (e.g. chrX:125-143 Mb, where chr1's centromere is).

rebin: makes larger bins (e.g. 2 kb from 1 kb) by summing the counts of consecutive bins.
"""

import numpy as np
import pandas as pd
from ugbio_cnv.cohort_io import BIN_COLUMNS, bin_table
from ugbio_core.logger import logger


def bw_nrd0(x: np.ndarray) -> float:
    """Bandwidth of a Gaussian kernel density estimate by Silverman's rule of thumb (as R bw.nrd0)."""
    q75, q25 = np.quantile(x, [0.75, 0.25])
    sd = np.std(x, ddof=1)
    lo = min(sd, (q75 - q25) / 1.34) or sd or abs(x[0]) or 1.0  # IQR 0: the sd; constant x: |x[0]|, then 1
    return 0.9 * lo * len(x) ** (-0.2)


def kde_mode(x: np.ndarray, upper: float) -> float:
    """
    Mode of the Gaussian kernel density of x (bandwidth bw_nrd0), on ceil(upper * 100) evenly spaced points of
    [0, upper].
    """
    grid = np.linspace(0.0, upper, int(np.ceil(upper * 100)))
    h = bw_nrd0(x)
    dens = [np.exp(-0.5 * ((g - x) / h) ** 2).sum() for g in grid]
    return float(grid[int(np.argmax(dens))])


def _poisson_mode_correction(y_auto: np.ndarray) -> float:
    """Mode of the variance-to-mean ratio of the autosome bins (rows), below its 95% quantile."""
    v2m = y_auto.var(axis=1, ddof=1) / y_auto.mean(axis=1)
    return kde_mode(v2m, np.quantile(v2m, 0.95))


def _variance_sum(means: np.ndarray, cutoff: float) -> float | None:
    """The variances of the means on both sides of the cutoff, summed (None if a side has fewer than 2 values)."""
    left, right = means[means <= cutoff], means[means > cutoff]
    if len(left) > 1 and len(right) > 1:
        return float(np.var(left, ddof=1) + np.var(right, ddof=1))
    return None


def estimate_chrx_ploidy(y_chrx: np.ndarray) -> np.ndarray:
    """
    The chrX ploidy of every sample from its scaled chrX coverage (bins x samples): the mean of every sample over the
    chrX bins with coverage, and the cutoff (min + 1 to max - 1, step 1) with the smallest sum of the variances of the
    two sides; the samples at or below it are 1, the others 2.
    """
    means = np.nanmean(y_chrx[y_chrx.sum(axis=1) > 0], axis=0)
    cutoff, best = means.min() + 1, None
    for c in np.arange(means.min() + 1, means.max() - 1 + 1e-9, 1.0):
        v = _variance_sum(means, c)
        if v is not None and (best is None or v < best):
            best, cutoff = v, c
    ploidy = np.full(y_chrx.shape[1], 2)
    ploidy[means <= cutoff] = 1
    return ploidy


def _check_ploidy(ploidy: np.ndarray, nsamp: int) -> np.ndarray:
    """Check the ploidy values; all 2 when every sample has the same ploidy (nothing to correct)."""
    ploidy_f = np.asarray(ploidy, dtype=np.float64)
    if (ploidy_f != np.round(ploidy_f)).any():
        raise ValueError(f"the ploidy values must be integers, got {ploidy_f.tolist()}")
    if len(ploidy_f) != nsamp:
        raise ValueError(f"{len(ploidy_f)} ploidy values for {nsamp} samples")
    ploidy_i = ploidy_f.astype(np.int64)
    if len(np.unique(ploidy_i)) == 1:
        ploidy_i = np.full(nsamp, 2)
    if not (ploidy_i >= 2).any():  # noqa: PLR2004
        raise ValueError("no sample with ploidy >= 2: the chrX normalization needs samples with two chrX")
    return ploidy_i


def _scale_to_autosomes(x: np.ndarray, auto: np.ndarray) -> np.ndarray:
    """
    Scale every sample to the mean autosome coverage, with the Poisson correction; the autosome bins where every
    sample has < 1 read are left out of both and set to 0.
    """
    y_auto = x[auto]
    low = (y_auto < 1).all(axis=1)
    if (~low).sum() < 2:  # noqa: PLR2004
        raise ValueError("fewer than 2 autosome bins with reads")
    size_factors = y_auto[~low].mean(axis=0)
    if (size_factors == 0).any():
        raise ValueError(f"samples without autosome reads: {np.flatnonzero(size_factors == 0).tolist()} (columns)")
    correct = np.mean(size_factors) / size_factors
    correct = correct / _poisson_mode_correction(y_auto[~low] * correct)
    y = x * correct
    y[np.flatnonzero(auto)[low]] = 0.0
    return y


def normalize_genomewide(
    x: np.ndarray, chrom: np.ndarray, ploidy: np.ndarray | None, chrx_name: str = "chrX", chry_name: str = "chrY"
) -> np.ndarray:
    """
    Normalize the read counts of the cohort (see the module doc).

    Parameters
    ----------
    x : np.ndarray
        read counts, bins x samples
    chrom : np.ndarray
        chromosome of every bin
    ploidy : np.ndarray | None
        chrX ploidy of every sample (1 male, 2 female), as the ploidy file; None: estimated from the chrX coverage
        (estimate_chrx_ploidy)
    chrx_name, chry_name : str
        names of the sex chromosomes in the cohort

    Returns
    -------
    np.ndarray
        normalized counts, bins x samples
    """
    x = np.asarray(x, dtype=np.float64)
    chrom = np.asarray(chrom).astype(str)
    nsamp = x.shape[1]
    totals = x.sum(axis=0)
    if np.isnan(totals).any():
        raise ValueError("the read counts have NaN values")
    if (totals == 0).any():
        raise ValueError(f"samples without reads: {np.flatnonzero(totals == 0).tolist()} (columns)")
    if nsamp < 2:  # noqa: PLR2004
        raise ValueError("the cohort normalization needs at least two samples")
    auto = (chrom != chrx_name) & (chrom != chry_name)
    y = _scale_to_autosomes(x, auto)
    if (chrom == chrx_name).sum() <= 1:
        return y
    if ploidy is None:
        ploidy = estimate_chrx_ploidy(y[chrom == chrx_name])
        logger.info(f"chrX ploidy estimated from the chrX coverage: {' '.join(map(str, ploidy))}")
    ploidy_i = _check_ploidy(ploidy, nsamp)
    sex = np.flatnonzero((chrom == chrx_name) | (chrom == chry_name))
    y[np.ix_(sex, np.flatnonzero(ploidy_i != 2))] *= 2  # noqa: PLR2004
    return y


def rebin(cohort: pd.DataFrame, window_length: int) -> pd.DataFrame:
    """
    Sum the counts of consecutive bins into bins of window_length (a multiple of the cohort's bin length, the
    largest bin width); the end of a new bin is the largest end of its bins.

    Parameters
    ----------
    cohort : pd.DataFrame
        one column per sample, indexed by chrom, start (1-based), end
    window_length : int
        the length of the new bins

    Returns
    -------
    pd.DataFrame
        the cohort on the new bins, indexed the same way; the cohort itself if window_length is its bin length
    """
    bins = bin_table(cohort)
    width = int((bins["end"] - bins["start"] + 1).max())
    if window_length == width:
        return cohort
    if window_length == 0 or window_length % width:
        raise ValueError(f"window length {window_length} is not a multiple of the cohort's bin length {width}")
    key = [bins["chrom"].to_numpy(), ((bins["start"] - 1) // window_length * window_length + 1).to_numpy()]
    out = cohort.groupby(key, sort=False).sum()
    end = bins["end"].groupby(key, sort=False).max()
    out.index = pd.MultiIndex.from_arrays(
        [out.index.get_level_values(0), out.index.get_level_values(1), end.to_numpy()], names=BIN_COLUMNS
    )
    return out
