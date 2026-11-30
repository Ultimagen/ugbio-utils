"""
Copy-number model of the cohort CNV caller: the cn.mops method (Klambauer et al. 2012), reimplemented from the
Ultimagen fork of the R package, only the part the germline single-sample path uses. Gives the same calls as
cn.mops(norm=0, segAlgorithm="fast", minWidth, I, classes, upperThreshold, lowerThreshold, mod_cnv) followed by
calcIntegerCopyNumbers, for one sample of the cohort:

- em_bins: per bin, a Poisson mixture over the copy-number classes fitted by EM across all samples (C function
  cnmops of the R package); gives the expected log2 fold change (sINI) and the most likely class of every sample
- segment: the fast segmentation of one sample's sINI along a chromosome (R segment + C segment)
- call_cnvs: segments of the sample with mean >= upperThreshold or <= lowerThreshold and >= minWidth bins
- integer_copy_numbers: CN class of each call from the EM on the mean of every sample over the call
  (calcIntegerCopyNumbers)

The arithmetic follows the R / C code step by step (including what looks like quirks: the first E-step uses
lambda = I^2 * median, and the posterior returned is the one of the last E-step) so the calls are the same. The EM
uses its own vectorizing exp (within 2 ulp of libm) and fused multiply-adds, so sINI differs from R's by ~1e-9.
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
from scipy.special import betaln, stdtr

CLASSES = ("CN0", "CN1", "CN2", "CN3", "CN4", "CN5", "CN6", "CN7", "CN8")
FOLDS = (0.025, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4)
MOD_CLASSES = ("CN0", "CN1", "CN1.5", "CN2", "CN2.5", "CN3", "CN4", "CN5", "CN6", "CN7", "CN8")
MOD_FOLDS = (0.025, 0.5, 0.7, 1, 1.2, 1.5, 2, 2.5, 3, 3.5, 4)


@dataclass(frozen=True)
class CohortCnvParams:
    """Model and segmentation parameters, the defaults of cnv_calling_using_cnmops.R (mod_cnv: its --mod_cnv call)."""

    classes: tuple[str, ...] = CLASSES
    folds: tuple[float, ...] = FOLDS
    upper_threshold: float = 0.5
    lower_threshold: float = -0.9
    min_width: int = 2
    seg_alpha: float = 0.05
    seg_median_t: tuple[float, float] | None = None  # None: from the sd of the sample's chromosome
    prior_impact: float = 1.0
    cyc: int = 20
    min_read_count: float = 5.0

    @classmethod
    def mod_cnv(cls, min_width: int = 2) -> "CohortCnvParams":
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
    """C function cnmops with cov = 1: fills post (n classes x N samples) with the posterior of the last E-step."""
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

    Bins where every sample has <= min_read_count are not modeled (sINI 0, CN2).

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
    alpha_prior[params.idx_cn2] = params.prior_impact
    cols = np.arange(x_mat.shape[1]) if samples is None else np.asarray(samples, dtype=np.int64)
    return _em_bins(
        np.ascontiguousarray(x_mat, dtype=np.float64),
        folds,
        alpha_init,
        alpha_prior,
        params.cyc,
        float(params.min_read_count),
        params.idx_cn2,
        cols.astype(np.int64),
        max(1, min(x_mat.shape[0], numba.get_num_threads() * 16)),  # blocks of bins sharing scratch arrays
    )


# ------------------------------------------------------------------------------------------------ segmentation

_SEG_DELTA = 20
_SEG_MAX_INT = 40
_SEG_CYBER_WEIGHT = 50.0
_EPS1 = 1e-15


@numba.njit(cache=True, nogil=True)
def _segment_tests(x, eps, min_seg, max_int, cyber_weight):
    """
    Welch t statistics of the C function segment for every candidate breakpoint and window half-width j.

    Returns the candidate positions, and per candidate and j (min_seg..max_int) t and DOF (NaN: window not tested).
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
    """Per candidate, the max -log p over j with the C loop's stop after delta windows without improvement."""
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
    """-log upper-tail p of Student's t, as R -pt(t, dof, lower.tail=FALSE, log.p=TRUE), also where p underflows."""
    with np.errstate(divide="ignore"):
        out = -np.log(stdtr(dof, -t))  # what scipy.stats.t.logsf computes, without its argument checks
    bad = ~np.isfinite(out)
    if bad.any():
        # sf = I_z(dof/2, 1/2) / 2 with z = dof / (dof + t^2) -> 0; leading terms of the series of I_z(a, b)
        tb, db = t[bad], dof[bad]
        a = db / 2.0
        log_z = np.log(db) - 2.0 * np.log(tb) - np.log1p(db / tb**2)
        z = np.exp(log_z)
        log_sf = (
            np.log(0.5)
            + a * log_z
            + 0.5 * np.log1p(-z)
            - np.log(a)
            - betaln(a, 0.5)
            + np.log1p((a + 0.5) / (a + 1) * z)
        )
        out[bad] = -log_sf
    return out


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


def _reduce(starts: np.ndarray, ends: np.ndarray) -> list[tuple[int, int]]:
    """IRanges::reduce of integer ranges [start, end]: merge overlapping and adjacent ranges."""
    out: list[list[int]] = []
    for s, e in sorted(zip(starts.tolist(), ends.tolist(), strict=True)):
        if out and s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(r[0], r[1]) for r in out]


def _clean(x: np.ndarray) -> np.ndarray:
    """R segment: +-Inf to the largest / smallest finite value, NA to 0 (the global median of log ratios)."""
    x = np.array(x, dtype=np.float64)
    if (~np.isfinite(x)).any():
        finite = x[np.isfinite(x)]
        if len(finite):
            x[x == np.inf] = finite.max()
            x[x == -np.inf] = finite.min()
        x[np.isnan(x)] = 0.0
    return x


def _breakpoint_statistic(x: np.ndarray, min_seg: int) -> np.ndarray:
    """C segment: max -log p of the windowed Welch t test at every position (0: not a candidate)."""
    m = len(x)
    stat = np.zeros(m)
    if m < 2:  # noqa: PLR2004
        return stat
    eps = np.quantile(np.abs(np.diff(x)), 0.75)
    cand, tt, dof = _segment_tests(x, eps, min_seg, max(_SEG_MAX_INT, min_seg + 5), _SEG_CYBER_WEIGHT)
    if len(cand):
        p = np.full(tt.shape, np.nan)
        ok = ~np.isnan(tt)
        p[ok] = neg_log_t_sf(tt[ok], dof[ok])
        stat[cand] = _max_pvalue(p, _SEG_DELTA)
    # EXPERIMENT: the minSeg > 2 local maxima at every minSeg (minSeg 2: half 1); cn.mops skips it at minSeg <= 2
    stat = _local_maxima(stat, min_seg // 2)
    return stat


def _local_maxima(stat: np.ndarray, half: int) -> np.ndarray:
    """
    C segment with minSeg > 2: a position whose statistic is below that of a position up to `half` away is set to 0
    (positions with i - half > 0 and i + half < n only; ties are kept).
    """
    m = len(stat)
    out = stat.copy()
    lo, hi = half + 1, m - half  # positions lo..hi-1 are checked
    if hi > lo:
        mid = stat[lo:hi]
        below = np.zeros(hi - lo, dtype=bool)
        for j in range(1, half + 1):
            below |= (stat[lo - j : hi - j] > mid) | (stat[lo + j : hi + j] > mid)
        out[lo:hi][below] = 0
    return out


def _merge_segments(
    starts: np.ndarray, ends: np.ndarray, med: np.ndarray, t_up: float, t_low: float, min_seg: int, m: int
) -> list[tuple[int, int]]:
    """
    R segment merging: gain (median > t_up) and loss (median < t_low) segments are reduced separately, the ones
    shorter than min_seg dropped, and every gap between the rest is one segment.
    """
    if t_up == 0 and t_low == 0:
        keep = [(s, e) for s, e in zip(starts.tolist(), ends.tolist(), strict=True) if e - s + 1 >= min_seg]
    else:
        amp = _reduce(starts[med > t_up], ends[med > t_up])
        loss = _reduce(starts[med < t_low], ends[med < t_low])
        keep = [(s, e) for s, e in sorted(amp + loss) if e - s + 1 >= min_seg]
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
    Fast segmentation (cn.mops R segment with eps missing, delta 20, maxInt 40, cyberWeight 50) of one chromosome.

    Returns
    -------
    pd.DataFrame
        start, end (1-based bin indexes in x, inclusive), mean, median of every segment, covering all of x
    """
    x = _clean(x)
    m = len(x)
    if seg_median_t is None:
        sd = np.std(np.clip(x, -1, 1), ddof=1) if m > 1 else np.nan
        t_up, t_low = min(2 * sd, 0.5), max(-2 * sd, -0.5)
    else:
        t_up, t_low = seg_median_t
    min_seg = max(min_seg, 2)
    stat = _breakpoint_statistic(x, min_seg)
    brk = np.flatnonzero(stat > np.quantile(stat, 1 - alpha)) + 1 if m else np.array([], dtype=np.int64)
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
    Segment one sample's sINI per chromosome (in the order of the bins) and keep the CNV segments.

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
    calcIntegerCopyNumbers for the CNVs of one sample: EM on the mean normalized count of every sample over the
    call's bins (without the first and last bin when >= 3), the class of the sample, and CN2 calls moved one class
    up (mean > upper threshold) or down (mean < lower threshold).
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
