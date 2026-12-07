"""
The cohort normalization against normalize_reads_count.R / rebin_cohort_reads_count.R and R density
(expected values from R: the expected_* files of src/cnv/tests/resources/cohort_cnv, made with the R cn.mops scripts of
ugbio_cnv:1.36.1).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ugbio_cnv.cohort_io import read_cohort_parquet, sample_columns
from ugbio_cnv.cohort_normalize import estimate_chrx_ploidy, normalize_genomewide, r_density, rebin

RESOURCES = Path(__file__).parent.parent / "resources" / "cohort_cnv"


def test_r_density():
    """R: q <- quantile(v, 0.95); d <- density(v, from=0, to=q, n=q*100)."""
    v = np.loadtxt(RESOURCES / "r_density_input.txt.gz")
    q = np.quantile(v, 0.95)
    assert q == pytest.approx(1.6251490132248163, rel=1e-15)
    grid, dens = r_density(v, 0.0, q, q * 100)
    assert len(grid) == 163
    assert grid[np.argmax(dens)] == pytest.approx(0.94298769903168356, rel=1e-14)
    assert dens.max() == pytest.approx(1.7464805013791354, rel=1e-12)
    np.testing.assert_allclose(dens[[49, 99]], [0.07518919791085657, 1.6695015795419228], rtol=1e-12)


def test_normalize_matches_r():
    cohort = read_cohort_parquet(str(RESOURCES / "cohort.parquet"))
    sample = pd.read_csv(RESOURCES / "expected_sample.win.bedGraph", sep="\t", header=None)
    x = np.column_stack([cohort[sample_columns(cohort)].to_numpy(), sample[3].to_numpy()])
    ploidy = np.loadtxt(RESOURCES / "cohort_plus_sample.ploidy")
    ours = normalize_genomewide(x, cohort["chrom"].to_numpy(), ploidy)
    expected = pd.read_csv(RESOURCES / "expected_norm.csv.gz")
    expected = expected[[*sample_columns(cohort), "TEST"]].to_numpy()
    np.testing.assert_allclose(ours, expected, rtol=1e-12, atol=1e-12)
    # the R recycling of the autosome low-count index zeroes chrY bins 200-229 (as chr1 bins 1200-1229)
    chry = np.flatnonzero(cohort["chrom"].to_numpy() == "chrY")
    assert (ours[chry[200:230]] == 0).all()
    assert (ours[chry[230:300], 1] > 0).all()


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
    x = cohort[sample_columns(cohort)].to_numpy()
    chrom = cohort["chrom"].to_numpy()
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
    )
    assert rebin(cohort, 1000) is cohort
    out = rebin(cohort, 2000)
    assert out.to_numpy().tolist() == [
        ["chr1", 1, 2000, 3.0],
        ["chr1", 2001, 4000, 7.0],
        ["chr1", 4001, 4500, 5.0],
        ["chr2", 1, 2000, 13.0],
        ["chr2", 2001, 3000, 8.0],
    ]
    with pytest.raises(ValueError, match="multiple"):
        rebin(cohort, 1500)
