"""
The cohort CNV model against the R cn.mops package (Ultimagen fork): expected values from R (the expected_* files of
src/cnv/tests/resources/cohort_cnv, made with the R cn.mops scripts of ugbio_cnv:1.36.1, and the .cn.mopsC values
below).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ugbio_cnv.cohort_cnv_model import (
    CohortCnvParams,
    _local_maxima,
    call_cnvs,
    em_bins,
    integer_copy_numbers,
    neg_log_t_sf,
    segment,
)
from ugbio_cnv.cohort_io import read_cohort_parquet, sample_columns

RESOURCES = Path(__file__).parent.parent / "resources" / "cohort_cnv"


@pytest.fixture(scope="module")
def norm():
    """Normalized cohort + TEST sample of the R path (normalize_reads_count.R output)."""
    table = pd.read_csv(RESOURCES / "expected_norm.csv.gz")
    return table.rename(columns={"seqnames": "chrom"}).drop(columns=["width", "strand"])


# R: cn.mops:::.cn.mopsC(x, minReadCount=5)$sini / $expectedCN, default and mod_cnv classes
EM_CASES = [
    (
        [0, 0, 0, 0, 0, 0, 0, 20, 30],  # median 0: lambda from max(mean, 1)
        False,
        [-5.3219270520057274] * 7 + [0.0084791783870623114, 0.89751083293406242],
        ["CN0"] * 7 + ["CN2", "CN4"],
    ),
    (
        [0, 0, 0, 0, 0, 0, 0, 20, 30],
        True,
        [-5.3219270388207098] * 7 + [0.0086148705884192423, 0.89898185748744641],
        ["CN0"] * 7 + ["CN2", "CN4"],
    ),
    (
        [30, 32, 29, 15, 31, 60, 33, 30, 28, 0.5],
        False,
        [
            -0.00014359368556442252,
            -1.4288963694895442e-05,
            -0.00029584254264189419,
            -0.83040585545048906,
            -6.3136549297073945e-05,
            0.99983465721103659,
            2.7339444563261804e-05,
            -0.00014359368556442252,
            -0.00059587912322200238,
            -5.3219177982883288,
        ],
        ["CN2", "CN2", "CN2", "CN1", "CN2", "CN4", "CN2", "CN2", "CN2", "CN0"],
    ),
    (
        [30, 32, 29, 15, 31, 60, 33, 30, 28, 0.5],
        True,
        [
            -0.00014356628556869827,
            -1.436423535718121e-05,
            -0.00029572879231306074,
            -0.83033532960977885,
            -6.3165141900165171e-05,
            0.99983571478059052,
            2.7214289234853804e-05,
            -0.00014356628556869827,
            -0.00059560981247323906,
            -5.3219177993355569,
        ],
        ["CN2", "CN2", "CN2", "CN1", "CN2", "CN4", "CN2", "CN2", "CN2", "CN0"],
    ),
]


@pytest.mark.parametrize(("x", "mod", "sini_r", "cn_r"), EM_CASES)
def test_em_matches_r(x, mod, sini_r, cn_r):
    p = CohortCnvParams.mod_cnv() if mod else CohortCnvParams()
    sini, cn = em_bins(np.array([x], dtype=float), p)
    np.testing.assert_allclose(sini[0], sini_r, rtol=1e-12, atol=1e-14)
    assert [p.classes[i] for i in cn[0]] == cn_r


def test_em_skips_low_count_bins():
    p = CohortCnvParams()
    sini, cn = em_bins(np.array([[5, 0, 3, 5], [5, 0, 3, 6]], dtype=float), p)
    assert (sini[0] == 0).all()
    assert (cn[0] == p.idx_cn2).all()
    assert (sini[1] != 0).any()


def test_em_returns_requested_samples():
    p = CohortCnvParams.mod_cnv()
    x = np.array([[30, 32, 29, 15, 31, 60], [10, 12, 9, 20, 11, 30]], dtype=float)
    sini, cn = em_bins(x, p)
    sini4, cn4 = em_bins(x, p, [4, 0])
    np.testing.assert_array_equal(sini4, sini[:, [4, 0]])
    np.testing.assert_array_equal(cn4, cn[:, [4, 0]])


@pytest.mark.parametrize("mode", ["mod", "nomod"])
def test_sini_matches_r(norm, mode):
    p = CohortCnvParams.mod_cnv() if mode == "mod" else CohortCnvParams()
    samples = sample_columns(norm)
    sini, _ = em_bins(norm[samples].to_numpy(), p, [samples.index("TEST")])
    expected = pd.read_csv(RESOURCES / f"expected_TEST.{mode}.sini.csv.gz")["sini"].to_numpy()
    np.testing.assert_allclose(sini[:, 0], expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("mode", ["mod", "nomod"])
@pytest.mark.parametrize("width", [2, 3, 4, 5])
def test_segmentation_matches_r(mode, width):
    """segment() of R's sINI of the TEST sample, per chromosome, gives R's segmentation (cn.mops -minWidth width)."""
    p = CohortCnvParams.mod_cnv(width) if mode == "mod" else CohortCnvParams(min_width=width)
    sini = pd.read_csv(RESOURCES / f"expected_TEST.{mode}.sini.csv.gz")["sini"].to_numpy()  # sINI: not minWidth
    bins = pd.read_csv(RESOURCES / "cohort.csv.gz", usecols=["seqnames", "start", "end"])
    expected = pd.read_csv(RESOURCES / f"expected_TEST.{mode}{'' if width == 2 else f'.w{width}'}.segmentation.csv")
    rows = []
    for chrom, idx in bins.groupby("seqnames", sort=False).indices.items():
        seg = segment(sini[idx], alpha=p.seg_alpha, seg_median_t=p.seg_median_t, min_seg=p.min_width)
        b = bins.iloc[idx].reset_index(drop=True)
        rows.append(
            pd.DataFrame(
                {
                    "seqnames": chrom,
                    "start": b["start"][seg["start"] - 1].to_numpy(),
                    "end": b["end"][seg["end"] - 1].to_numpy(),
                    "mean": seg["mean"],
                    "median": seg["median"],
                }
            )
        )
    ours = pd.concat(rows, ignore_index=True)
    assert ours[["seqnames", "start", "end"]].equals(expected[["seqnames", "start", "end"]])
    np.testing.assert_allclose(ours["mean"], expected["mean"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ours["median"], expected["median"], rtol=1e-10, atol=1e-12)


def test_local_maxima():
    """minSeg > 2 (C segment): positions below a neighbour within half are zeroed; the ends and ties are kept."""
    stat = np.array([0.0, 5, 3, 5, 1, 9, 2, 0])
    np.testing.assert_array_equal(_local_maxima(stat, 1), [0, 5, 0, 5, 0, 9, 0, 0])
    np.testing.assert_array_equal(_local_maxima(np.array([0.0, 4, 4, 4, 0]), 1), [0, 4, 4, 4, 0])
    np.testing.assert_array_equal(_local_maxima(stat, 2), [0, 5, 3, 0, 0, 9, 2, 0])  # 3..5 checked
    np.testing.assert_array_equal(_local_maxima(stat[:4], 2), stat[:4])  # too short: nothing checked


def test_segment_constant_and_short():
    seg = segment(np.zeros(50))
    assert seg[["start", "end"]].to_numpy().tolist() == [[1, 50]]
    seg = segment(np.array([1.0]))
    assert seg[["start", "end"]].to_numpy().tolist() == [[1, 1]]


def test_segment_step():
    x = np.concatenate([np.zeros(100), np.full(30, -1.0), np.zeros(100)]) + np.linspace(0, 1e-3, 230)
    seg = segment(x, alpha=0.065, seg_median_t=(0.25, -0.3))
    assert [101, 130] in seg[["start", "end"]].to_numpy().tolist()


def test_neg_log_t_sf_matches_r():
    """R: -pt(t, df, lower.tail=FALSE, log.p=TRUE); the last two underflow in scipy's logsf."""
    t = np.array([5, 50, 500, 1e4, 1e6, 1e8])
    dof = np.array([60, 60, 60, 60, 90, 1.5])
    expected = [12.843213057567338, 115.5613450192352, 253.02350934828146, 432.76038044972546, 1044.0761361449288,
                28.606305123733399]  # fmt: skip
    np.testing.assert_allclose(neg_log_t_sf(t, dof), expected, rtol=1e-12)


def test_integer_cn_moves_cn2_calls():
    """A CN2 call (by the EM on the call's means) with a mean above / below the thresholds is moved one class."""
    p = CohortCnvParams.mod_cnv()
    x = np.full((6, 4), 30.0)
    cnvs = pd.DataFrame({"bin_start": [0, 3], "bin_end": [2, 5], "mean": [0.25, -0.35]})
    assert integer_copy_numbers(cnvs, x, 0, p) == ["CN2.5", "CN1.5"]
    x[1, 0] = 0.0  # middle bin of the first call: CN0 by the EM
    assert integer_copy_numbers(cnvs, x, 0, p)[0] == "CN0"


def test_calls_match_r_cohort():
    """All samples of the R cn.mops test cohort (its cohort_reads_count.rds as parquet; cn.mops -minWidth 2, no mod)."""
    cohort = read_cohort_parquet(str(RESOURCES / "cnmops_r_cohort.parquet"))  # the R cn.mops test cohort
    samples = sample_columns(cohort)
    x = cohort[samples].to_numpy()
    bins = cohort[["chrom", "start", "end"]]
    p = CohortCnvParams(min_width=2)
    sini, _ = em_bins(x, p)
    rows = []
    for k, name in enumerate(samples):
        c = call_cnvs(bins, sini[:, k], p)
        c["sampleName"] = name
        c["CN"] = integer_copy_numbers(c, x, k, p)
        rows.append(c)
    ours = pd.concat(rows, ignore_index=True)
    expected = pd.read_csv(RESOURCES / "expected_cnmops_r_cohort.cnvs.csv")
    assert len(ours) == len(expected)
    assert (ours["chrom"].to_numpy() == expected["seqnames"].to_numpy()).all()
    for col in ("start", "end", "sampleName", "CN"):
        assert (ours[col].to_numpy() == expected[col].to_numpy()).all(), col
    np.testing.assert_allclose(ours["mean"], expected["mean"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ours["median"], expected["median"], rtol=1e-10, atol=1e-12)
