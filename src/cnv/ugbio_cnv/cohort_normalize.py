"""
Cohort read-count normalization of the cohort CNV caller (same results as normalize_reads_count.R and
rebin_cohort_reads_count.R).

normalize_genomewide: every sample scaled to the mean autosome coverage of the cohort, with the Poisson
correction (the mode of the variance-to-mean ratio of the bins), then chrX / chrY of the samples with ploidy != 2
(males) doubled (ploidy from the ploidy file, or estimated from the chrX coverage without it). Follows the R code
step by step, including the R recycling of the autosome low-count index over the whole matrix (zeroes chrX / chrY
bins at the positions of the low-count bins at the start of the autosomes).
"""

import numpy as np
import pandas as pd
from ugbio_cnv.cohort_io import BIN_COLUMNS, sample_columns
from ugbio_core.logger import logger


def _r_seq(start: float, stop: float, length_out: float) -> np.ndarray:
    """R seq.int(start, stop, length.out=) (a fractional length.out is rounded up)."""
    return np.linspace(start, stop, int(np.ceil(length_out)))


def bw_nrd0(x: np.ndarray) -> float:
    """R bw.nrd0: Silverman's rule of thumb."""
    hi = np.std(x, ddof=1)
    q75, q25 = np.quantile(x, [0.75, 0.25])
    lo = min(hi, (q75 - q25) / 1.34)
    if not lo:
        lo = hi or abs(x[0]) or 1.0
    return 0.9 * lo * len(x) ** (-0.2)


def r_density(x: np.ndarray, from_: float, to: float, n: float) -> tuple[np.ndarray, np.ndarray]:
    """
    R density(x, na.rm=TRUE, from=, to=, n=) with the default gaussian kernel and bw.nrd0 (R >= 4.4 coordinates).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        the grid (seq(from, to, length.out=n)) and the density on it
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    nx = len(x)
    n_user = n
    n = max(n, 512)
    if n > 512:  # noqa: PLR2004
        n = 2 ** int(np.ceil(np.log2(n)))
    n = int(n)
    bw = bw_nrd0(x)
    lo = from_ - 4 * bw
    up = to + 4 * bw
    # C BinDist: linear binning of the weights 1/nx on n points of [lo, up], in a vector of 2n
    y = np.zeros(2 * n)
    xdelta = (up - lo) / (n - 1)
    xpos = (x - lo) / xdelta
    ix = np.floor(xpos).astype(np.int64)
    fx = xpos - ix
    w = 1.0 / nx
    inside = (ix >= 0) & (ix <= n - 2)
    np.add.at(y, ix[inside], w * (1 - fx[inside]))
    np.add.at(y, ix[inside] + 1, w * fx[inside])
    left = ix == -1
    y[0] += np.sum(w * fx[left])
    right = ix == n - 1
    np.add.at(y, ix[right], w * (1 - fx[right]))
    kords = np.linspace(0, (2 * n - 1) / (n - 1) * (up - lo), 2 * n)
    kords[n + 1 :] = -kords[n - 1 : 0 : -1]
    kords = np.exp(-0.5 * (kords / bw) ** 2) / (np.sqrt(2 * np.pi) * bw)
    conv = np.fft.ifft(np.fft.fft(y) * np.conj(np.fft.fft(kords))).real[:n]
    dens = np.maximum(0.0, conv)
    xords = np.linspace(lo, up, n)
    grid = _r_seq(from_, to, n_user)
    return grid, np.interp(grid, xords, dens)


def _poisson_mode_correction(y_auto: np.ndarray) -> float:
    """Mode of the variance-to-mean ratio of the autosome bins (NaN rows skipped), from R density."""
    ok = ~np.isnan(y_auto).any(axis=1)
    v2m = np.full(y_auto.shape[0], np.nan)
    rows = y_auto[ok]
    v2m[ok] = rows.var(axis=1, ddof=1) / rows.mean(axis=1)
    v2m = v2m[~np.isnan(v2m)]
    uut = np.quantile(v2m, 0.95)
    grid, dens = r_density(v2m, 0.0, uut, uut * 100)
    return grid[int(np.argmax(dens))]


def _median_is_zero(v: np.ndarray) -> bool:
    """np.nanmedian(v) == 0 without sorting: for values >= 0, more than half of the non-NaN values are 0."""
    v = v[~np.isnan(v)]
    if not len(v):
        return False  # nanmedian is NaN
    if (v < 0).any():
        return bool(np.median(v) == 0)
    return int((v == 0).sum()) >= len(v) // 2 + 1


def _variance_sum(means: np.ndarray, cutoff: float) -> float | None:
    """GetVarianceSum of normalize_reads_count.R: the variances of the means on both sides of the cutoff, summed."""
    left, right = means[means <= cutoff], means[means > cutoff]
    if len(left) > 1 and len(right) > 1:
        return float(np.var(left, ddof=1) + np.var(right, ddof=1))
    return None


def estimate_chrx_ploidy(y_chrx: np.ndarray) -> np.ndarray:
    """
    The chrX ploidy of every sample from its scaled chrX coverage (bins x samples), as normalize_reads_count.R does
    without a ploidy file: the mean of every sample over the chrX bins with coverage, and the cutoff (min + 1 to
    max - 1, step 1) with the smallest sum of the variances of the two sides; the samples at or below it are 1.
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
    """The ploidy vector as normalize_reads_count.R uses it (all 2 when every sample has the same ploidy)."""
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


def _scale_to_autosomes(x: np.ndarray, auto: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Scale every sample to the mean autosome coverage with the Poisson correction.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        the scaled counts, and per autosome bin whether every sample has < 1 (those bins are set to 0)
    """
    nbins, nsamp = x.shape
    n_auto = int(auto.sum())
    y_auto = x[auto].copy()
    if (y_auto == 0).all():
        y = np.zeros_like(x)
        y[auto] = y_auto
        return y, np.zeros(n_auto, dtype=bool)
    low = (y_auto < 1).all(axis=1)
    y_auto[low] = np.nan
    correct = np.ones(nsamp)
    if n_auto - int(low.sum()) > 1:
        size_factors = np.nanmean(y_auto, axis=0)
        if np.isnan(size_factors).any():
            size_factors = x.sum(axis=0)
        if (size_factors == 0).any():
            raise ValueError(
                "Some normalization factors are zero! Remove samples or chromosomes for which the average "
                "read count is zero, e.g. chromosome Y."
            )
        correct = np.mean(size_factors) / size_factors
        mode = _poisson_mode_correction(y_auto * correct)
        if np.isfinite(mode):
            correct = correct * 1 / mode
    if (~np.isfinite(correct)).any():
        correct = np.ones(nsamp)
    y = x * correct
    # R: Ytmp[idxSG, ] <- 0 with idxSG over the autosome bins only, recycled over all the bins
    y[low[np.arange(nbins) % n_auto]] = 0.0
    return y, low


def normalize_genomewide(
    x: np.ndarray, chrom: np.ndarray, ploidy: np.ndarray | None, chrx_name: str = "chrX", chry_name: str = "chrY"
) -> np.ndarray:
    """
    normalizeChromosomesGenomewize of normalize_reads_count.R (normType poisson, sizeFactor mean).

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
    nbins, nsamp = x.shape
    global_sf = x.sum(axis=0)
    if np.isnan(global_sf).any():
        raise ValueError("NAs in readcount matrix.")
    if (global_sf == 0).any():
        raise ValueError("Zero columns in readcount matrix.")
    if nsamp < 2:  # noqa: PLR2004
        raise ValueError("the cohort normalization needs at least two samples")
    auto = (chrom != chrx_name) & (chrom != chry_name)
    y, low = _scale_to_autosomes(x, auto)
    if (chrom == chrx_name).sum() <= 1:
        return y
    if ploidy is None:
        ploidy = estimate_chrx_ploidy(y[chrom == chrx_name])
        logger.info(f"chrX ploidy estimated from the chrX coverage: {' '.join(map(str, ploidy))}")
    ploidy_i = _check_ploidy(ploidy, nsamp)
    not_low = ~low[np.arange(nbins) % int(auto.sum())]  # R: Y[!idxSG, ] recycles the same way
    # R skips the doubling when the median of the diploid samples and the median of all are both 0
    medians_zero = _median_is_zero(y[np.ix_(not_low, ploidy_i == 2)]) and _median_is_zero(y[not_low])  # noqa: PLR2004
    sex = np.flatnonzero((chrom == chrx_name) | (chrom == chry_name))
    if not medians_zero:
        for pp in np.unique(ploidy_i):
            if pp != 2:  # noqa: PLR2004
                cols = np.flatnonzero(ploidy_i == pp)
                y[np.ix_(sex, cols)] *= 2
    return y


def rebin(cohort: pd.DataFrame, window_length: int) -> pd.DataFrame:
    """
    rebin_cohort_reads_count.R: sum the counts of consecutive bins into bins of window_length (a multiple of the
    cohort's bin length, the largest bin width); the end of a new bin is the largest end of its bins.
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
