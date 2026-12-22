"""--nonhmer-indel-min-share: raise the share of non-hmer-indel rows in the duplex_pe training selection."""

import polars as pl
import pytest
from ugbio_featuremap.featuremap_to_dataframe import (
    DUPLEX_PRIORITY_FP,
    SAMPLE_WEIGHT_COL,
    _merge_parquet_files_lazy,
    _priority_preserve_downsample,
)

NH = pl.col("X_INDEL_CLASS") == "non_hmer"
HM = pl.col("X_INDEL_CLASS") == "hmer"


def _row(rn, pos, x_ic=None, cls=None, ref="C", alt="T", dx=1):
    return {
        "RN": rn,
        "CHROM": "chr1",
        "POS": pos,
        "REF": ref,
        "ALT": alt,
        "CS": rn,
        "nf": 2,
        "nr": 0,
        "dx": dx,
        "po": "F1R2",
        "X_IC": x_ic,
        "X_IL": 1 if x_ic else None,
        "X_INDEL_CLASS": cls,
    }


def _pool(n_snv=1500, n_hmer=1300, n_nonhmer=200, dx_every=0):
    """Pool of 3000 rows: 200 non-hmer (6.7%); ``dx_every`` > 0 puts every k-th row in the simplex tier."""
    rows = [_row(f"v{j}", 10 * j) for j in range(n_snv)]
    rows += [_row(f"h{j}", 100000 + 10 * j, "del", "hmer", "CAA", "CA") for j in range(n_hmer)]
    rows += [_row(f"n{j}", 200000 + 10 * j, "ins", "non_hmer", "C", "CAG") for j in range(n_nonhmer)]
    if dx_every:
        rows = [{**r, "dx": 0} if i % dx_every == 0 else r for i, r in enumerate(rows)]
    return pl.DataFrame(rows, infer_schema_length=None)


def _parts(tmp_path, pool, n_parts=3):
    pool = pool.with_columns((pl.col("POS") // 1000 % n_parts).alias("_p"))
    files = []
    for i in range(n_parts):
        f = str(tmp_path / f"p{i}.parquet")
        pool.filter(pl.col("_p") == i).drop("_p").write_parquet(f)
        files.append(f)
    return files


def _run(tmp_path, share, pool=None, seed=3, target=1000):
    tmp_path.mkdir(exist_ok=True)
    files = _parts(tmp_path, _pool() if pool is None else pool)
    out = str(tmp_path / "out.parquet")
    _priority_preserve_downsample(
        files, out, target, seed, list(DUPLEX_PRIORITY_FP), 0.5, nonhmer_indel_min_share=share
    )
    return pl.read_parquet(out)


def test_enrichment_raises_share_keeps_total(tmp_path):
    base = _run(tmp_path / "a", None)
    enr = _run(tmp_path / "b", 0.15)
    assert "_row_id" not in enr.columns
    assert enr.columns == base.columns
    assert enr.height == base.height == 1000
    assert enr["RN"].n_unique() == enr.height  # no duplicated rows
    assert base.filter(NH).height < 150
    assert enr.filter(NH).height == 150
    # swapped-out rows come from SNV and hmer alike (neither class is emptied)
    assert enr.filter(HM).height > 0
    assert enr.filter(pl.col("X_INDEL_CLASS").is_null()).height > 0  # SNV


def test_enrichment_never_lowers(tmp_path):
    base = _run(tmp_path / "a", None)
    enr = _run(tmp_path / "b", 0.01)
    assert enr.sort("RN").equals(base.sort("RN"))


def test_enrichment_limited_by_pool(tmp_path):
    enr = _run(tmp_path, 0.5)
    assert enr.height == 1000
    assert enr.filter(NH).height == 200  # every non-hmer row in the pool taken, best-effort


def test_enrichment_is_deterministic(tmp_path):
    a = _run(tmp_path / "a", 0.15)
    b = _run(tmp_path / "b", 0.15)
    assert a.sort("RN").equals(b.sort("RN"))


def test_enrichment_keeps_tier_counts(tmp_path):
    pool = _pool(dx_every=4)  # mixed duplex / simplex tiers
    base = _run(tmp_path / "a", None, pool=pool)
    enr = _run(tmp_path / "b", 0.15, pool=pool)

    def _tier_counts(df):
        return dict(df.group_by("dx").len().sort("dx").iter_rows())

    assert _tier_counts(enr) == _tier_counts(base)
    assert enr.filter(NH).height == 150


def test_sample_weight_undoes_oversampling(tmp_path):
    pool = _pool()
    f = str(tmp_path / "p0.parquet")
    pool.write_parquet(f)
    out = str(tmp_path / "o.parquet")
    _merge_parquet_files_lazy(
        [f],
        out,
        downsample_reads=1000,
        downsample_seed=1,
        indel_snv_balance_fraction=0.5,
        duplex_oversample_priority=list(DUPLEX_PRIORITY_FP),
        nonhmer_indel_min_share=0.15,
    )
    o = pl.read_parquet(out)
    assert o.filter(NH).height == 150
    w_nh = o.filter(NH)[SAMPLE_WEIGHT_COL].mean()
    w_hm = o.filter(HM)[SAMPLE_WEIGHT_COL].mean()
    assert w_nh < w_hm  # over-represented non-hmer rows get the smaller importance weight
    # weights reconstruct the pre-downsample class counts
    assert o.filter(NH)[SAMPLE_WEIGHT_COL].sum() == pytest.approx(200, rel=1e-6)
    assert o.filter(HM)[SAMPLE_WEIGHT_COL].sum() == pytest.approx(1300, rel=1e-6)
