"""
Copy-number model of the cohort CNV caller.

The method is cn.mops (Klambauer et al. 2012, "cn.MOPS: mixture of Poissons for discovering copy number variations in
next-generation sequencing data with a low false discovery rate", Nucleic Acids Research 40:e69), reimplemented from
the Ultimagen fork of its Bioconductor package; the calls are the same as the package's.

- em_bins: in every bin, the read counts of all the samples are a mixture of Poissons, one per copy-number class, with
  means proportional to the class's fold change, fitted by EM. Gives the expected log2 fold change of every sample
  (sINI) and its most likely class.
- segment: splits one sample's sINI along a chromosome into segments of similar values.
- call_cnvs: the segments whose mean sINI is beyond the gain or loss threshold and that span at least min_width bins.
- integer_copy_numbers: the copy-number class of each call, from the EM on every sample's mean count over the call.

Two details of the package are kept so that the calls are the same: the first E-step uses the class means
fold^2 * median (not fold * median), and the posterior returned is the one of the last E-step. The EM uses its own
vectorizing exp (within 2 ulp of libm) and fused multiply-adds, so sINI differs from the package's by ~1e-9.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numba
import numpy as np
import pandas as pd
from llvmlite import ir
from numba.core import types
from numba.extending import intrinsic
from scipy import stats
from scipy.ndimage import maximum_filter1d

PRIOR_IMPACT = 1.0  # weight of the prior on the CN2 class in the EM
EM_CYCLES = 20
MIN_READ_COUNT = 5.0  # bins where no sample has more reads are not modeled (sINI 0, CN2)
CLASSES = ("CN0", "CN1", "CN2", "CN3", "CN4", "CN5", "CN6", "CN7", "CN8")
FOLDS = (0.025, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4)
MOD_CLASSES = ("CN0", "CN1", "CN1.5", "CN2", "CN2.5", "CN3", "CN4", "CN5", "CN6", "CN7", "CN8")
MOD_FOLDS = (0.025, 0.5, 0.7, 1, 1.2, 1.5, 2, 2.5, 3, 3.5, 4)


@dataclass(frozen=True)
class CohortCnvParams:
    """
    Model and segmentation parameters (the defaults of the germline pipeline).

    Attributes
    ----------
    classes, folds : tuple
        Copy-number classes and their fold changes relative to CN2
    upper_threshold, lower_threshold : float
        A segment is a gain call if its mean sINI is >= upper_threshold, a loss call if <= lower_threshold
    min_width : int
        Minimal length of a call, in bins
    seg_alpha : float
        Fraction of the positions taken as breakpoints (the top of the breakpoint statistic)
    seg_median_t : tuple[float, float] | None
        Median sINI above / below which a segment counts as a gain / loss when segments are merged; None: +-min(2 sd,
        0.5), from the sd of the sample's chromosome
    """

    classes: tuple[str, ...] = CLASSES
    folds: tuple[float, ...] = FOLDS
    upper_threshold: float = 0.5
    lower_threshold: float = -0.9
    min_width: int = 2
    seg_alpha: float = 0.05
    seg_median_t: tuple[float, float] | None = None  # None: from the sd of the sample's chromosome

    @classmethod
    def mod_cnv(cls, min_width: int = 2) -> "CohortCnvParams":
        """Parameters that also call moderate CNVs: the CN1.5 and CN2.5 classes and lower thresholds."""
        return cls(
            classes=MOD_CLASSES,
            folds=MOD_FOLDS,
            upper_threshold=0.2,
            lower_threshold=-0.3,
            min_width=min_width,
            seg_alpha=0.065,
            seg_median_t=(0.25, -0.3),
        )

    @property
    def idx_cn2(self) -> int:
        return self.classes.index("CN2")


# ------------------------------------------------------------------------------------------------ EM


@intrinsic
def _i64_as_f64(typingctx, v):  # noqa: ARG001
    sig = types.float64(types.int64)

    def codegen(context, builder, signature, args):  # noqa: ARG001
        return builder.bitcast(args[0], ir.DoubleType())

    return sig, codegen


@intrinsic
def _f64_as_i64(typingctx, v):  # noqa: ARG001
    sig = types.int64(types.float64)

    def codegen(context, builder, signature, args):  # noqa: ARG001
        return builder.bitcast(args[0], ir.IntType(64))

    return sig, codegen


_LOG2E = 1.4426950408889634
_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10
_ROUND = 6755399441055744.0  # 1.5 * 2^52: x + _ROUND - _ROUND rounds x to the nearest integer
_FASTMATH = {"contract"}  # fused multiply-add only: no reassociation


@numba.njit(inline="always", fastmath=_FASTMATH)
def _exp(a):
    """
    exp(a) within 2 ulp, branch-free so that loops over it vectorize (libm exp does not).

    a is clamped to [-700, 700]: the E-step floors every term at 1e-100, so terms below exp(-700) give the same result.
    """
    a = min(max(a, -700.0), 700.0)
    t = a * _LOG2E + _ROUND
    n = t - _ROUND
    r = (a - n * _LN2_HI) - n * _LN2_LO
    r2 = r * r
    r4 = r2 * r2
    r8 = r4 * r4
    q0 = (1.0 + r) + r2 * (0.5 + r * (1.0 / 6.0))
    q1 = (1.0 / 24.0 + r * (1.0 / 120.0)) + r2 * (1.0 / 720.0 + r * (1.0 / 5040.0))
    q2 = (1.0 / 40320.0 + r * (1.0 / 362880.0)) + r2 * (1.0 / 3628800.0 + r * (1.0 / 39916800.0))
    q3 = 1.0 / 479001600.0 + r * (1.0 / 6227020800.0)
    p = (q0 + r4 * q1) + r8 * (q2 + r4 * q3)  # Taylor series to r^13 (Estrin's scheme), |r| <= ln2 / 2
    return p * _i64_as_f64((_f64_as_i64(t) + 1023) << 52)  # the low bits of t are n: 2^n without float -> int


@numba.njit(cache=True)
def _lambda_start(x):
    """Starting lambda of the CN2 class: the median, or max(mean, 1) when the median is 0."""
    lam0 = np.median(x)
    if lam0 < 1e-10:  # noqa: PLR2004
        lam0 = max(np.mean(x), 1.0)
    return lam0


@numba.njit(cache=True, fastmath=_FASTMATH)
def _e_step(x, lg, alpha_est, lambda_est, post, col):
    """
    Posterior of the classes (rows) for every sample (columns), each term floored at 1e-100 before normalizing.

    Loops over the samples innermost so they vectorize; col is scratch (one per sample).
    """
    n = alpha_est.shape[0]
    nsamp = x.shape[0]
    for k in range(nsamp):
        col[k] = 0.0
    for i in range(n):
        log_lam = math.log(lambda_est[i])
        lam = lambda_est[i]
        alpha = alpha_est[i]
        for k in range(nsamp):
            a = max(alpha * _exp((x[k] * log_lam) - lg[k] - lam), 1e-100)
            post[i, k] = a
            col[k] += a
    for k in range(nsamp):
        col[k] = 1.0 / col[k]
    for i in range(n):
        for k in range(nsamp):
            post[i, k] *= col[k]


@numba.njit(cache=True, fastmath=_FASTMATH)
def _em_one(x, folds, alpha_init, alpha_prior, cyc, post, lg, col, alpha_est, lambda_est):  # noqa: PLR0913
    """
    EM of one bin: fills post (classes x samples) with the posterior of the last E-step.

    alpha_est (class weights, with a prior on CN2) and lambda_est (class means) are scratch; the M-step keeps the class
    means proportional to the folds.
    """
    n = folds.shape[0]
    nsamp = x.shape[0]
    lam0 = _lambda_start(x)
    meanx = 0.0
    for k in range(nsamp):
        lg[k] = math.lgamma(x[k] + 1.0)
        meanx += x[k]
    meanx = meanx / nsamp
    sum_prior = 0.0
    for i in range(n):
        sum_prior += alpha_prior[i]
        alpha_est[i] = alpha_init[i]
        lambda_est[i] = folds[i] * lam0 * folds[i]  # lambda.init = I * median in R, then * I again in C
    for _ in range(cyc):
        _e_step(x, lg, alpha_est, lambda_est, post, col)
        sum_i_alpha = 0.0
        for i in range(n):
            ai = 0.0
            for k in range(nsamp):
                ai += post[i, k]
            sum_i_alpha += folds[i] * ai
            alpha_est[i] = (alpha_prior[i] + ai / nsamp) / (1.0 + sum_prior)
        for i in range(n):
            lambda_est[i] = nsamp * meanx / sum_i_alpha * folds[i]


@numba.njit(parallel=True, cache=True, nogil=True, fastmath=_FASTMATH)
def _em_bins(x_mat, folds, alpha_init, alpha_prior, cyc, min_read_count, idx_cn2, cols, nblocks):  # noqa: PLR0913
    """Kernel of em_bins: the bins are split into nblocks blocks run in parallel, each with its own scratch arrays."""
    nbins, nsamp = x_mat.shape
    n = folds.shape[0]
    log2f = np.log2(folds)
    sini = np.zeros((nbins, cols.shape[0]))
    cn = np.full((nbins, cols.shape[0]), idx_cn2, dtype=np.int8)
    for blk in numba.prange(nblocks):
        post = np.empty((n, nsamp))  # scratch of the block
        lg = np.empty(nsamp)
        col = np.empty(nsamp)
        alpha_est = np.empty(n)
        lambda_est = np.empty(n)
        for r in range(blk * nbins // nblocks, (blk + 1) * nbins // nblocks):
            x = x_mat[r]
            skip = True
            for k in range(nsamp):
                if x[k] > min_read_count:
                    skip = False
                    break
            if skip:
                continue
            _em_one(x, folds, alpha_init, alpha_prior, cyc, post, lg, col, alpha_est, lambda_est)
            for c in range(cols.shape[0]):
                k = cols[c]
                s = 0.0
                best = 0
                for i in range(n):
                    s += log2f[i] * post[i, k]
                    if post[i, k] > post[best, k]:
                        best = i
                sini[r, c] = s
                cn[r, c] = best
    return sini, cn


def em_bins(
    x_mat: np.ndarray, params: CohortCnvParams, samples: list[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Local modeling of every bin (row) over the samples (columns) of the normalized read counts.

    Bins where every sample has <= MIN_READ_COUNT are not modeled (sINI 0, CN2). Runs in parallel over blocks of bins
    (numba prange, with numba's number of threads).

    Parameters
    ----------
    x_mat : np.ndarray
        normalized read counts, bins x samples
    params : CohortCnvParams
        model parameters
    samples : list[int] | None
        column indexes of the samples to return (all when None); the model always uses all the samples

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        sINI (bins x the samples, expected log2 fold change) and the index of the most likely class (int8)
    """
    folds = np.asarray(params.folds, dtype=np.float64)
    n = len(folds)
    alpha_init = np.full(n, 0.05)
    alpha_init[params.idx_cn2] = 0.6
    alpha_init = alpha_init / alpha_init.sum()
    alpha_prior = np.zeros(n)
    alpha_prior[params.idx_cn2] = PRIOR_IMPACT
    cols = np.arange(x_mat.shape[1]) if samples is None else np.asarray(samples, dtype=np.int64)
    return _em_bins(
        np.ascontiguousarray(x_mat, dtype=np.float64),
        folds,
        alpha_init,
        alpha_prior,
        EM_CYCLES,
        MIN_READ_COUNT,
        params.idx_cn2,
        cols.astype(np.int64),
        max(1, min(x_mat.shape[0], numba.get_num_threads() * 16)),  # blocks of bins sharing scratch arrays
    )


# ------------------------------------------------------------------------------------------------ segmentation

_SEG_DELTA = 20  # window widths tested after the last improvement of the p-value
_SEG_MAX_INT = 40  # largest window half-width
_SEG_CYBER_WEIGHT = 50.0  # weight of the chromosome's variance in the variance of each window
_EPS1 = 1e-15


@numba.njit(cache=True, nogil=True)
def _segment_tests(x, eps, min_seg, max_int, cyber_weight):
    """
    Welch t tests between the two sides of every candidate breakpoint.

    The candidates are the positions i where x jumps by more than eps to i + 1, more than min_seg from both ends. For
    every window half-width j = min_seg..max_int that fits, the j + 1 values ending at i are compared with the j + 1
    values after i; each variance is shrunk toward the chromosome's variance with weight cyber_weight.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        the candidate positions, and the t statistic and degrees of freedom per candidate and j (NaN: the window does
        not fit)
    """
    n = x.shape[0]
    ps = np.empty(n)
    pss = np.empty(n)
    global_mean = 0.0
    m2 = 0.0
    for i in range(n):
        diff = x[i] - global_mean
        global_mean = global_mean + diff / (i + 1)
        m2 = m2 + diff * (x[i] - global_mean)
        if i == 0:
            ps[0] = x[0]
            pss[0] = x[0] * x[0]
        else:
            ps[i] = ps[i - 1] + x[i]
            pss[i] = pss[i - 1] + x[i] * x[i]
    global_var = m2 / (n - 1)
    global_var = max(global_var, _EPS1)
    cand = []
    for i in range(n - 1):
        if abs(x[i + 1] - x[i]) > eps and i > min_seg and i < n - min_seg - 1:
            cand.append(i)
    nj = max_int - min_seg + 1
    tt = np.full((len(cand), nj), np.nan)
    dof = np.full((len(cand), nj), np.nan)
    for c in range(len(cand)):
        i = cand[c]
        j = min_seg
        while j <= max_int and (i + j + 1) < n and (i - j - 1) >= 0:
            nn = float(j) + cyber_weight - 1.0
            mean_left = (ps[i] - ps[i - j - 1]) / (j + 1)
            var_left = (pss[i] - pss[i - j - 1]) - (j + 1) * mean_left * mean_left
            var_left = (var_left + cyber_weight * global_var) / nn
            mean_right = (ps[i + j + 1] - ps[i]) / (j + 1)
            var_right = (pss[i + j + 1] - pss[i]) - (j + 1) * mean_right * mean_right
            var_right = (var_right + cyber_weight * global_var) / nn
            tt[c, j - min_seg] = abs(mean_left - mean_right) / math.sqrt(
                var_left / (nn + 1.0) + var_right / (nn + 1.0) + _EPS1
            )
            a = var_left / (nn + 1.0)
            b = var_right / (nn + 1.0)
            dof[c, j - min_seg] = (a + b) * (a + b) / ((a * a) / nn + (b * b) / nn)
            j += 1
    return np.array(cand, dtype=np.int64), tt, dof


@numba.njit(cache=True, nogil=True)
def _max_pvalue(p, delta):
    """
    Per candidate, the largest -log p over the window widths, scanned in increasing order and stopped after delta
    widths without improvement.
    """
    out = np.zeros(p.shape[0])
    for c in range(p.shape[0]):
        d = 0
        max_p = 0.0
        old_p = 0.0
        for jj in range(p.shape[1]):
            if d > delta or np.isnan(p[c, jj]):
                break
            new_p = p[c, jj]
            max_p = max(new_p, max_p)
            if new_p > old_p:
                d = 0
            else:
                d += 1
            old_p = new_p
        out[c] = max_p
    return out


def neg_log_t_sf(t: np.ndarray, dof: np.ndarray) -> np.ndarray:
    """-log of the upper-tail p-value of Student's t with dof degrees of freedom (inf where it underflows)."""
    return -stats.t.logsf(t, dof)


@numba.njit(cache=True, nogil=True)
def _segment_stats(x, starts, ends):
    """Median and mean of x over every segment [start, end] (1-based, inclusive)."""
    med = np.empty(starts.shape[0])
    mean = np.empty(starts.shape[0])
    for i in range(starts.shape[0]):
        v = x[starts[i] - 1 : ends[i]]
        med[i] = np.median(v)
        mean[i] = np.mean(v)
    return med, mean


def _breakpoint_statistic(x: np.ndarray, min_seg: int) -> np.ndarray:
    """
    Breakpoint statistic of every position: the largest -log p of the window t tests (0: not a candidate). With
    min_seg > 2, only the local maxima within +-min_seg // 2 positions are kept.
    """
    m = len(x)
    stat = np.zeros(m)
    eps = np.quantile(np.abs(np.diff(x)), 0.75)
    cand, tt, dof = _segment_tests(x, eps, min_seg, max(_SEG_MAX_INT, min_seg + 5), _SEG_CYBER_WEIGHT)
    if len(cand):
        p = np.full(tt.shape, np.nan)
        ok = ~np.isnan(tt)
        p[ok] = neg_log_t_sf(tt[ok], dof[ok])
        stat[cand] = _max_pvalue(p, _SEG_DELTA)
    if min_seg > 2:  # noqa: PLR2004
        stat = _local_maxima(stat, min_seg // 2)
    return stat


def _local_maxima(stat: np.ndarray, half: int) -> np.ndarray:
    """
    Set to 0 the statistic of every position that is below the statistic of a position up to `half` away (only the
    positions with i - half > 0 and i + half < n are checked; ties are kept).
    """
    out = stat.copy()
    lo, hi = half + 1, len(stat) - half  # positions lo..hi-1 are checked; their windows are inside stat
    if hi > lo:
        below = stat[lo:hi] < maximum_filter1d(stat, 2 * half + 1)[lo:hi]
        out[lo:hi][below] = 0
    return out


def _merge_segments(
    starts: np.ndarray, ends: np.ndarray, med: np.ndarray, t_up: float, t_low: float, min_seg: int, m: int
) -> list[tuple[int, int]]:
    """
    Final segments from the segments between breakpoints.

    Runs of consecutive gain segments (median > t_up) are merged into one, and so are runs of loss segments (median <
    t_low); the merged segments shorter than min_seg bins are dropped, and every gap between the remaining ones
    becomes one segment, so the result covers 1..m.

    Parameters
    ----------
    starts, ends : np.ndarray
        segments between breakpoints (1-based, inclusive, in order, covering 1..m)
    med : np.ndarray
        median of each segment
    t_up, t_low : float
        gain / loss median thresholds
    min_seg : int
        minimal segment length, in bins
    m : int
        number of positions

    Returns
    -------
    list[tuple[int, int]]
        the final segments (1-based, inclusive)
    """
    label = np.where(med > t_up, 1, np.where(med < t_low, -1, 0))
    keep: list[tuple[int, int]] = []
    i = 0
    while i < len(label):
        j = i
        while j + 1 < len(label) and label[j + 1] == label[i]:
            j += 1
        if label[i] != 0 and ends[j] - starts[i] + 1 >= min_seg:
            keep.append((int(starts[i]), int(ends[j])))
        i = j + 1
    final: list[tuple[int, int]] = []
    pos = 1
    for s, e in keep:
        if s > pos:
            final.append((pos, s - 1))
        final.append((s, e))
        pos = e + 1
    if pos <= m:
        final.append((pos, m))
    return final


def segment(
    x: np.ndarray,
    alpha: float = 0.05,
    seg_median_t: tuple[float, float] | None = None,
    min_seg: int = 2,
) -> pd.DataFrame:
    """
    Segment one sample's sINI along one chromosome.

    The breakpoint statistic is computed at every position (window t tests, _breakpoint_statistic); the positions above
    its 1 - alpha quantile are breakpoints. The segments between breakpoints are then merged (_merge_segments).

    Parameters
    ----------
    x : np.ndarray
        sINI of the bins of the chromosome, in order (finite)
    alpha : float
        fraction of the positions taken as breakpoints
    seg_median_t : tuple[float, float] | None
        median thresholds of gain / loss segments for the merging; None: +-min(2 sd, 0.5), with the sd of x clipped to
        [-1, 1]
    min_seg : int
        minimal segment length, in bins (at least 2)

    Returns
    -------
    pd.DataFrame
        start, end (1-based bin indexes in x, inclusive), mean, median of every segment, covering all of x
    """
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("segment: x has NaN or infinite values")
    m = len(x)
    if m < 2:  # noqa: PLR2004
        raise ValueError("segment: x needs at least 2 values")
    if seg_median_t is None:
        sd = np.std(np.clip(x, -1, 1), ddof=1)
        t_up, t_low = min(2 * sd, 0.5), max(-2 * sd, -0.5)
    else:
        t_up, t_low = seg_median_t
    min_seg = max(min_seg, 2)
    stat = _breakpoint_statistic(x, min_seg)
    brk = np.flatnonzero(stat > np.quantile(stat, 1 - alpha)) + 1
    starts = np.concatenate([[1], brk + 1])  # brk: 1-based ends of the left segments
    ends = np.concatenate([brk, [m]])
    med, _ = _segment_stats(x, starts.astype(np.int64), ends.astype(np.int64))
    final = _merge_segments(starts, ends, med, t_up, t_low, min_seg, m)
    f_start = np.array([s for s, _ in final], dtype=np.int64)
    f_end = np.array([e for _, e in final], dtype=np.int64)
    f_med, f_mean = _segment_stats(x, f_start, f_end)
    return pd.DataFrame({"start": f_start, "end": f_end, "mean": f_mean, "median": f_med})


# ------------------------------------------------------------------------------------------------ calls


def call_cnvs(bins: pd.DataFrame, sini: np.ndarray, params: CohortCnvParams, threads: int = 1) -> pd.DataFrame:
    """
    The CNV calls of one sample: its sINI segmented per chromosome, and the segments beyond the gain / loss thresholds
    that span at least min_width bins.

    Parameters
    ----------
    bins : pd.DataFrame
        chrom, start (1-based), end of the bins; the bins of each chromosome contiguous and in order
    sini : np.ndarray
        sINI of the sample in every bin (em_bins)
    params : CohortCnvParams
        thresholds, min_width and segmentation parameters
    threads : int
        chromosomes segmented in parallel

    Returns
    -------
    pd.DataFrame
        chrom, start, end (genomic, 1-based), bin_start, bin_end (0-based row indexes, inclusive), median, mean
    """
    chrom = bins["chrom"].to_numpy()
    starts = bins["start"].to_numpy()
    ends = bins["end"].to_numpy()
    change = np.flatnonzero(chrom[1:] != chrom[:-1]) + 1
    bounds = np.concatenate([[0], change, [len(chrom)]]).astype(np.int64)
    seen = set()
    for lo in bounds[:-1]:
        if chrom[lo] in seen:
            raise ValueError(f"bins of {chrom[lo]} are not contiguous")
        seen.add(chrom[lo])

    def one(lo: int, hi: int) -> list[tuple]:
        if hi - lo < 2:  # noqa: PLR2004  a chromosome of one bin: no call
            return []
        seg = segment(sini[lo:hi], alpha=params.seg_alpha, seg_median_t=params.seg_median_t, min_seg=params.min_width)
        sel = ((seg["mean"] >= params.upper_threshold) | (seg["mean"] <= params.lower_threshold)) & (
            seg["end"] - seg["start"] + 1 >= params.min_width
        )
        rows = []
        for s in seg[sel].itertuples():
            b0, b1 = lo + s.start - 1, lo + s.end - 1
            rows.append((chrom[lo], starts[b0], ends[b1], b0, b1, s.median, s.mean))
        return rows

    spans = list(zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True))
    with ThreadPoolExecutor(max(1, threads)) as pool:  # numba / scipy release the GIL
        per_chrom = list(pool.map(lambda span: one(*span), spans))
    rows = [r for chrom_rows in per_chrom for r in chrom_rows]
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "bin_start", "bin_end", "median", "mean"])


def integer_copy_numbers(cnvs: pd.DataFrame, x_norm: np.ndarray, sample_idx: int, params: CohortCnvParams) -> list[str]:
    """
    The copy-number class of each CNV call of one sample.

    For each call, the mean normalized count of every sample over the call's bins (without the first and the last bin
    when there are at least 3) is modeled by the EM, and the call gets the sample's most likely class. A call whose
    class is CN2 is moved one class up (mean sINI > upper threshold) or down (mean sINI < lower threshold).

    Parameters
    ----------
    cnvs : pd.DataFrame
        calls of the sample (call_cnvs)
    x_norm : np.ndarray
        normalized read counts, bins x samples
    sample_idx : int
        column of the sample in x_norm
    params : CohortCnvParams
        classes, folds and thresholds

    Returns
    -------
    list[str]
        the class of each call (e.g. "CN1")
    """
    if not len(cnvs):
        return []
    b0 = cnvs["bin_start"].to_numpy(dtype=np.int64)
    b1 = cnvs["bin_end"].to_numpy(dtype=np.int64)
    inner = b1 - b0 + 1 >= 3  # noqa: PLR2004
    b0 = np.where(inner, b0 + 1, b0)
    b1 = np.where(inner, b1 - 1, b1)
    means = np.array([x_norm[s : e + 1].mean(axis=0) for s, e in zip(b0.tolist(), b1.tolist(), strict=True)])
    _, cn = em_bins(means, params, [sample_idx])
    i2 = params.idx_cn2
    out = []
    for c, k in zip(cnvs["mean"].to_numpy(), cn[:, 0].tolist(), strict=True):
        cls = params.classes[k]
        if cls == "CN2" and c > params.upper_threshold:
            cls = params.classes[i2 + 1]
        elif cls == "CN2" and c < params.lower_threshold:
            cls = params.classes[i2 - 1]
        out.append(cls)
    return out
