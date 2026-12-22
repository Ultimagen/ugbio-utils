"""Unit tests for the indel/SNV-balanced (stratified) downsample in featuremap_to_dataframe.

Covers `_stratified_downsample_by_variant_type` and the guard logic in
`_merge_parquet_files_lazy` that decides between the uniform and stratified paths.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from ugbio_featuremap.featuremap_to_dataframe import (
    COL_X_IC,
    _merge_parquet_files_lazy,
    _sample_pool_from_parts,
    _stratified_downsample_by_variant_type,
    main,
)

SEED = 12345


def _write_part(path: Path, n_indel: int, n_snv: int, tag: str) -> str:
    """Write a small parquet part-file with n_indel indel rows and n_snv SNV rows.

    Indels alternate ins/del in X_IC; SNVs have a null X_IC. A unique row id and the
    part tag are stored so we can verify no duplication / correct provenance.
    """
    x_ic = ["ins" if i % 2 == 0 else "del" for i in range(n_indel)] + [None] * n_snv
    rid = list(range(n_indel + n_snv))
    result_df = pl.DataFrame(
        {
            "CHROM": ["chr1"] * (n_indel + n_snv),
            "POS": rid,
            COL_X_IC: x_ic,
            "part": [tag] * (n_indel + n_snv),
        }
    )
    result_df.write_parquet(path)
    return str(path)


def _indel_pred() -> pl.Expr:
    return pl.col(COL_X_IC).is_in(["ins", "del"])


# ---------------------------------------------------------------------------
# Helper-level behavior
# ---------------------------------------------------------------------------
def test_realized_fraction_matches_target_when_supply(tmp_path: Path) -> None:
    # Plenty of both pools: 5000 indels, 5000 SNVs, target 40% of 2000 rows.
    parts = [_write_part(tmp_path / f"p{i}.parquet", 2500, 2500, f"p{i}") for i in range(2)]
    out = tmp_path / "out.parquet"
    _stratified_downsample_by_variant_type(parts, str(out), 2000, SEED, 0.4)

    result_df = pl.read_parquet(out)
    assert result_df.height == 2000
    frac = result_df.filter(_indel_pred()).height / result_df.height
    assert frac == pytest.approx(0.4, abs=0.02)
    # Part files cleaned up.
    assert all(not Path(p).exists() for p in parts)


def test_take_all_indels_when_scarce(tmp_path: Path) -> None:
    # Only 50 indels available, but target would want 0.5 * 2000 = 1000.
    parts = [_write_part(tmp_path / "p0.parquet", 50, 10000, "p0")]
    out = tmp_path / "out.parquet"
    _stratified_downsample_by_variant_type(parts, str(out), 2000, SEED, 0.5)

    result_df = pl.read_parquet(out)
    assert result_df.height == 2000
    # All 50 indels kept (never upsampled beyond supply), rest filled with SNVs.
    assert result_df.filter(_indel_pred()).height == 50
    assert result_df.height - result_df.filter(_indel_pred()).height == 1950


def test_snv_scarce_refills_with_indels(tmp_path: Path) -> None:
    # Few SNVs: 100 SNV, 5000 indel, target total 2000, indel target frac 0.4 -> want 800 indel,
    # but SNV supply is only 100, so indels refill to 1900.
    parts = [_write_part(tmp_path / "p0.parquet", 5000, 100, "p0")]
    out = tmp_path / "out.parquet"
    _stratified_downsample_by_variant_type(parts, str(out), 2000, SEED, 0.4)

    result_df = pl.read_parquet(out)
    assert result_df.height == 2000
    assert result_df.height - result_df.filter(_indel_pred()).height == 100
    assert result_df.filter(_indel_pred()).height == 1900


def test_deterministic_same_seed(tmp_path: Path) -> None:
    parts_a = [_write_part(tmp_path / f"a{i}.parquet", 1500, 3000, f"p{i}") for i in range(3)]
    out_a = tmp_path / "a.parquet"
    _stratified_downsample_by_variant_type(parts_a, str(out_a), 2000, SEED, 0.3)

    parts_b = [_write_part(tmp_path / f"b{i}.parquet", 1500, 3000, f"p{i}") for i in range(3)]
    out_b = tmp_path / "b.parquet"
    _stratified_downsample_by_variant_type(parts_b, str(out_b), 2000, SEED, 0.3)

    df_a = pl.read_parquet(out_a)
    df_b = pl.read_parquet(out_b)
    assert df_a.equals(df_b)


# ---------------------------------------------------------------------------
# Guard / dispatch behavior in _merge_parquet_files_lazy
# ---------------------------------------------------------------------------
def test_noop_when_fraction_none_multipart(tmp_path: Path) -> None:
    # fraction None -> uniform path; result is a uniform downsample (no rebalance).
    parts = [_write_part(tmp_path / f"p{i}.parquet", 100, 4900, f"p{i}") for i in range(2)]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(
        parts, str(out), downsample_reads=2000, downsample_seed=SEED, indel_snv_balance_fraction=None
    )
    result_df = pl.read_parquet(out)
    assert result_df.height == 2000
    # Uniform sampling keeps roughly the original 2% indel ratio, NOT a rebalanced fraction.
    frac = result_df.filter(_indel_pred()).height / result_df.height
    assert frac < 0.1


def test_noop_when_no_x_ic_column(tmp_path: Path) -> None:
    # No X_IC column -> must fall back to uniform path even if fraction is set.
    df_in = pl.DataFrame({"CHROM": ["chr1"] * 5000, "POS": list(range(5000))})
    p = tmp_path / "p0.parquet"
    df_in.write_parquet(p)
    p2 = tmp_path / "p1.parquet"
    df_in.write_parquet(p2)
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(
        [str(p), str(p2)], str(out), downsample_reads=2000, downsample_seed=SEED, indel_snv_balance_fraction=0.4
    )
    result_df = pl.read_parquet(out)
    assert result_df.height == 2000
    assert COL_X_IC not in result_df.columns


def test_noop_when_no_indels(tmp_path: Path) -> None:
    # X_IC column present but all null (no indels) -> uniform path.
    parts = [_write_part(tmp_path / "p0.parquet", 0, 5000, "p0")]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(
        parts, str(out), downsample_reads=2000, downsample_seed=SEED, indel_snv_balance_fraction=0.4
    )
    result_df = pl.read_parquet(out)
    assert result_df.height == 2000


def test_noop_when_fits_within_downsample(tmp_path: Path) -> None:
    # total rows <= downsample_reads -> keep all (uniform path), no rebalance.
    parts = [_write_part(tmp_path / "p0.parquet", 100, 400, "p0")]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(
        parts, str(out), downsample_reads=2000, downsample_seed=SEED, indel_snv_balance_fraction=0.4
    )
    result_df = pl.read_parquet(out)
    assert result_df.height == 500  # all kept
    assert result_df.filter(_indel_pred()).height == 100


def test_stratified_via_merge_singlepart(tmp_path: Path) -> None:
    # Single part-file that triggers the stratified path through the public merge entry point.
    parts = [_write_part(tmp_path / "p0.parquet", 3000, 3000, "p0")]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(
        parts, str(out), downsample_reads=2000, downsample_seed=SEED, indel_snv_balance_fraction=0.4
    )
    result_df = pl.read_parquet(out)
    assert result_df.height == 2000
    frac = result_df.filter(_indel_pred()).height / result_df.height
    assert frac == pytest.approx(0.4, abs=0.02)


def test_stratified_via_merge_upper_case_x_ic(tmp_path: Path) -> None:
    """Upper-case X_IC ("INS"/"DEL") is an indel for the balance gate and both sampling pools (was: 0 indels ->
    uniform downsample, or the indel pool treated as SNV)."""
    p = tmp_path / "p0.parquet"
    _write_part(p, 3000, 3000, "p0")
    pl.read_parquet(p).with_columns(pl.col(COL_X_IC).str.to_uppercase()).write_parquet(p)
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(
        [str(p)], str(out), downsample_reads=2000, downsample_seed=SEED, indel_snv_balance_fraction=0.2
    )
    result_df = pl.read_parquet(out)
    assert result_df.height == 2000
    assert result_df.filter(pl.col(COL_X_IC).is_in(["INS", "DEL"])).height == 400  # exact stratified target


def test_stratified_via_merge_multipart(tmp_path: Path) -> None:
    parts = [_write_part(tmp_path / f"p{i}.parquet", 1000, 1000, f"p{i}") for i in range(4)]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(
        parts, str(out), downsample_reads=3000, downsample_seed=SEED, indel_snv_balance_fraction=0.25
    )
    result_df = pl.read_parquet(out)
    assert result_df.height == 3000
    frac = result_df.filter(_indel_pred()).height / result_df.height
    assert frac == pytest.approx(0.25, abs=0.02)


# ---------------------------------------------------------------------------
# Unseeded downsample (downsample_seed=None, the CLI / vcf_to_parquet default)
# ---------------------------------------------------------------------------
def test_uniform_multipart_downsample_without_seed(tmp_path: Path) -> None:
    # Regression: the per-part sampling seed was `downsample_seed + i`, a TypeError for the default seed=None.
    parts = [_write_part(tmp_path / f"p{i}.parquet", 0, 500, f"p{i}") for i in range(3)]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(parts, str(out), downsample_reads=600, downsample_seed=None)
    result_df = pl.read_parquet(out)
    assert result_df.height == 600
    assert result_df.unique().height == 600  # no duplication


def test_stratified_multipart_downsample_without_seed(tmp_path: Path) -> None:
    parts = [_write_part(tmp_path / f"p{i}.parquet", 50, 500, f"p{i}") for i in range(3)]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(
        parts, str(out), downsample_reads=400, downsample_seed=None, indel_snv_balance_fraction=0.25
    )
    result_df = pl.read_parquet(out)
    assert result_df.height == 400
    assert result_df.filter(_indel_pred()).height == 100  # 0.25 * 400, indels available (150)


def test_indel_pool_sampled_per_part_not_collected_fully(tmp_path: Path, monkeypatch) -> None:
    """Indel-dominated input (WGS with hmer indels): indels must be Bernoulli-sampled per part like SNVs,
    never concatenated in full before trimming (that OOM'd PrepareRawFeatureMap on 171M indel rows)."""
    parts = [_write_part(tmp_path / f"p{i}.parquet", 20000, 2000, f"p{i}") for i in range(5)]
    out = tmp_path / "out.parquet"
    seen_heights: list[int] = []
    real_concat = pl.concat

    def spy_concat(items, *a, **k):
        items = list(items)
        if items and isinstance(items[0], pl.DataFrame):
            seen_heights.append(sum(x.height for x in items))
        return real_concat(items, *a, **k)

    monkeypatch.setattr(pl, "concat", spy_concat)
    _stratified_downsample_by_variant_type(parts, str(out), 1000, SEED, 0.3)
    monkeypatch.setattr(pl, "concat", real_concat)

    result_df = pl.read_parquet(out)
    assert result_df.height == 1000
    assert result_df.filter(_indel_pred()).height == 300
    # no in-memory concat ever held anything close to the 100k-row indel pool
    assert max(seen_heights) < 5000, seen_heights
    assert result_df.select("part", "POS").n_unique() == result_df.height  # no duplicated rows


@pytest.mark.parametrize(
    "kwargs",
    [
        {"indel_snv_balance_fraction": 2.0},
        {"indel_snv_balance_fraction": -0.1},
        {"duplex_group_min_fraction": 1.5},
        {"hmer_multi_alt_min_share": float("nan")},
        {"nonhmer_indel_min_share": 1.5},
    ],
)
def test_fraction_options_out_of_range_rejected_before_touching_parts(tmp_path: Path, kwargs) -> None:
    part = _write_part(tmp_path / "p0.parquet", 40, 40, "p0")
    before = pl.read_parquet(part)
    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        _merge_parquet_files_lazy([part], str(tmp_path / "out.parquet"), downsample_reads=10, **kwargs)
    assert Path(part).exists()
    assert pl.read_parquet(part).equals(before)  # not annotated / rewritten


@pytest.mark.parametrize(
    "flag",
    [
        "--indel-snv-balance-fraction",
        "--duplex-group-min-fraction",
        "--hmer-multi-alt-min-share",
        "--nonhmer-indel-min-share",
    ],
)
def test_cli_rejects_out_of_range_fraction(flag: str) -> None:
    with pytest.raises(SystemExit):
        main(["--input", "x.vcf.gz", "--output", "x.parquet", flag, "2"])


def test_pool_sample_over_many_one_row_parts_is_exact(tmp_path: Path) -> None:
    """2000 parts x 1 pool row, target 100 -> exactly 100 rows (per-part sample(fraction=...) truncated to 0)."""
    parts = [_write_part(tmp_path / f"p{i}.parquet", 1, 3, f"p{i}") for i in range(2000)]
    got = _sample_pool_from_parts(parts, _indel_pred(), [1] * 2000, 100, SEED, seed_offset=0)
    assert got.height == 100
    assert got.select("part").n_unique() == 100
    again = _sample_pool_from_parts(parts, _indel_pred(), [1] * 2000, 100, SEED, seed_offset=0)
    assert again.equals(got)  # deterministic for a given seed


def test_stratified_over_many_tiny_parts_hits_targets(tmp_path: Path) -> None:
    parts = [_write_part(tmp_path / f"p{i}.parquet", 2, 2, f"p{i}") for i in range(1000)]
    out = tmp_path / "out.parquet"
    _stratified_downsample_by_variant_type(parts, str(out), 200, SEED, 0.25)
    result_df = pl.read_parquet(out)
    assert result_df.height == 200
    assert result_df.filter(_indel_pred()).height == 50
    assert result_df.select("part", "POS").n_unique() == 200
