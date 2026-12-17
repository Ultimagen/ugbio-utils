"""
The cohort normalization against normalize_reads_count.R / rebin_cohort_reads_count.R and R density
(expected values from R: the expected_* files of src/cnv/tests/resources/cohort_cnv, made with the R cn.mops scripts of
ugbio_cnv:1.36.1).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ugbio_cnv.cohort_io import bin_table, read_cohort_parquet
from ugbio_cnv.cohort_normalize import bw_nrd0, estimate_chrx_ploidy, kde_mode, normalize_genomewide, rebin

RESOURCES = Path(__file__).parent.parent / "resources" / "cohort_cnv"


def test_kde_mode_matches_r():
    """R: q <- quantile(v, 0.95); d <- density(v, from=0, to=q, n=q*100); d$x[which.max(d$y)]."""
    v = np.loadtxt(RESOURCES / "r_density_input.txt.gz")
    q = np.quantile(v, 0.95)
    assert kde_mode(v, q) == pytest.approx(0.94298769903168356, rel=1e-14)


@pytest.mark.parametrize(
    "x, lo",
    [
        ([1.0, 1, 1, 1, 5], np.std([1.0, 1, 1, 1, 5], ddof=1)),  # IQR 0: the sd
        ([2.0, 2, 2], 2.0),  # constant: |x[0]|
        ([0.0, 0, 0], 1.0),  # all 0: 1
    ],
)
def test_bw_nrd0_fallbacks(x, lo):
    """As R bw.nrd0: a positive bandwidth also when the IQR or the sd is 0, so the KDE has a mode."""
    assert bw_nrd0(np.array(x)) == pytest.approx(0.9 * lo * len(x) ** (-0.2), rel=1e-15)
    assert np.isfinite(kde_mode(np.array(x), max(x) + 1))


def test_normalize_matches_r():
    cohort = read_cohort_parquet(str(RESOURCES / "cohort.parquet"))
    sample = pd.read_csv(RESOURCES / "expected_sample.win.bedGraph", sep="\t", header=None)
    x = np.column_stack([cohort.to_numpy(), sample[3].to_numpy()])
    ploidy = np.loadtxt(RESOURCES / "cohort_plus_sample.ploidy")
    chrom = bin_table(cohort)["chrom"].to_numpy()
    ours = normalize_genomewide(x, chrom, ploidy)
    expected = pd.read_csv(RESOURCES / "expected_norm.csv.gz")
    expected = expected[[*cohort.columns, "TEST"]].to_numpy()
    # R applies the autosome index of the low-count bins (every sample < 1) to the whole genome, recycled: it also
    # zeroes the chrX / chrY bins at the same positions (e.g. chrY 200-229, as chr1 1200-1229); ours only zeroes the
    # autosome bins, and is the same as R everywhere else
    auto = ~np.isin(chrom, ["chrX", "chrY"])
    low = (x[auto] < 1).all(axis=1)
    recycled = ~auto & low[np.arange(len(chrom)) % auto.sum()]
    assert recycled.any()
    assert (expected[recycled] == 0).all()
    np.testing.assert_array_equal(ours[recycled] > 0, x[recycled] > 0)
    assert (ours[np.flatnonzero(auto)[low]] == 0).all()
    np.testing.assert_allclose(ours[~recycled], expected[~recycled], rtol=1e-12, atol=1e-12)


def test_normalize_one_ploidy_is_no_sex_correction():
    rng = np.random.default_rng(1)
    chrom = np.array(["chr1"] * 300 + ["chrX"] * 100)
    x = rng.poisson(30, (400, 4)).astype(float)
    same = normalize_genomewide(x, chrom, np.array([1, 1, 1, 1]))
    females = normalize_genomewide(x, chrom, np.array([2, 2, 2, 2]))
    np.testing.assert_array_equal(same, females)
    males = normalize_genomewide(x, chrom, np.array([1, 2, 2, 1]))
    np.testing.assert_allclose(males[300:, 0], 2 * females[300:, 0])
    np.testing.assert_allclose(males[300:, 1], females[300:, 1])


def test_normalize_estimates_ploidy_without_ploidy_file():
    cohort = read_cohort_parquet(RESOURCES / "cohort.parquet")
    x = cohort.to_numpy()
    chrom = bin_table(cohort)["chrom"].to_numpy()
    ploidy = np.loadtxt(RESOURCES / "cohort_plus_sample.ploidy")[: x.shape[1]]  # the cohort samples, without TEST
    y = normalize_genomewide(x, chrom, None)
    np.testing.assert_array_equal(y, normalize_genomewide(x, chrom, ploidy))


def test_estimate_chrx_ploidy():
    rng = np.random.default_rng(3)
    y = rng.poisson([30, 15, 30, 15, 15, 30], (200, 6)).astype(float)
    y[:20] = 0  # bins without coverage are not used
    np.testing.assert_array_equal(estimate_chrx_ploidy(y), [2, 1, 2, 1, 1, 2])


def test_rebin():
    cohort = pd.DataFrame(
        {
            "chrom": ["chr1"] * 5 + ["chr2"] * 3,
            "start": [1, 1001, 2001, 3001, 4001, 1, 1001, 2001],
            "end": [1000, 2000, 3000, 4000, 4500, 1000, 2000, 3000],
            "S1": [1.0, 2, 3, 4, 5, 6, 7, 8],
        }
    ).set_index(["chrom", "start", "end"])
    assert rebin(cohort, 1000) is cohort
    out = rebin(cohort, 2000)
    assert out.reset_index().to_numpy().tolist() == [
        ["chr1", 1, 2000, 3.0],
        ["chr1", 2001, 4000, 7.0],
        ["chr1", 4001, 4500, 5.0],
        ["chr2", 1, 2000, 13.0],
        ["chr2", 2001, 3000, 8.0],
    ]
    with pytest.raises(ValueError, match="multiple"):
        rebin(cohort, 1500)


def test_normalize_input_errors():
    chrom = np.array(["chr1"] * 200 + ["chrX"] * 20)
    x = np.random.default_rng(1).poisson(30, (220, 3)).astype(float)
    with pytest.raises(ValueError, match="NaN"):
        normalize_genomewide(np.where(np.eye(220, 3) > 0, np.nan, x), chrom, None)
    with pytest.raises(ValueError, match=r"samples without reads: \[1\]"):
        normalize_genomewide(x * [1, 0, 1], chrom, None)
    with pytest.raises(ValueError, match="at least two samples"):
        normalize_genomewide(x[:, :1], chrom, None)
    with pytest.raises(ValueError, match="integers"):
        normalize_genomewide(x, chrom, np.array([1.5, 2, 2]))
    with pytest.raises(ValueError, match="no sample with ploidy >= 2"):
        normalize_genomewide(x, chrom, np.array([0, 1, 1]))
