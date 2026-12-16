"""
Read-count normalization of the cohort CNV caller (the cn.mops method's normalization, as in the germline pipeline).

normalize_genomewide: every sample is scaled to the cohort's mean autosome coverage, with a Poisson correction (the
mode of the variance-to-mean ratio of the autosome bins); then chrX and chrY of the samples with chrX ploidy != 2
(males) are doubled. The ploidy is from the ploidy file, or estimated from the chrX coverage.

The autosome bins where every sample has < 1 read are set to 0 and left out of the size factors and of the Poisson
correction. (The R cn.mops code applied that autosome index to the whole genome, which recycled it over
chrX / chrY and also set to 0 the sex chromosome bins at the same positions, e.g. chrX:125-143 Mb, the position of the
chr1 centromere; this module does not.)

rebin: consecutive bins summed into larger bins.
"""

import numpy as np
import pandas as pd
from ugbio_cnv.cohort_io import BIN_COLUMNS, sample_columns
from ugbio_core.logger import logger


def bw_nrd0(x: np.ndarray) -> float:
    """Bandwidth of a Gaussian kernel density estimate by Silverman's rule of thumb (as R bw.nrd0)."""
    q75, q25 = np.quantile(x, [0.75, 0.25])
    return 0.9 * min(np.std(x, ddof=1), (q75 - q25) / 1.34) * len(x) ** (-0.2)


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
    cutoff = means.min() + 1
    best = _variance_sum(means, cutoff)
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
        raise ValueError("Ploidy values must be integers!")
    if len(ploidy_f) != nsamp:
        raise ValueError(f"{len(ploidy_f)} ploidy values for {nsamp} samples")
    ploidy_i = ploidy_f.astype(np.int64)
    if len(np.unique(ploidy_i)) == 1:
        ploidy_i = np.full(nsamp, 2)
    if not (ploidy_i >= 2).any():  # noqa: PLR2004
        raise ValueError("At least two diploid samples must be contained in the data.")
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
        raise ValueError(
            "Some normalization factors are zero! Remove samples or chromosomes for which the average "
            "read count is zero, e.g. chromosome Y."
        )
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
    global_sf = x.sum(axis=0)
    if np.isnan(global_sf).any():
        raise ValueError("NAs in readcount matrix.")
    if (global_sf == 0).any():
        raise ValueError("Zero columns in readcount matrix.")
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
    """
    width = int((cohort["end"] - cohort["start"] + 1).max())
    if window_length == width:
        return cohort
    if window_length == 0 or window_length % width:
        raise ValueError(f"window length {window_length} is not a multiple of the cohort's bin length {width}")
    samples = sample_columns(cohort)
    new_start = (cohort["start"] - 1) // window_length * window_length + 1
    grouped = cohort.assign(start=new_start).groupby(["chrom", "start"], sort=False)
    out = grouped.agg({"end": "max", **{s: "sum" for s in samples}}).reset_index()
    return out[BIN_COLUMNS + samples]
