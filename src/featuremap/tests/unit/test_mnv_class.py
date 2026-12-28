"""MNV records (snvfind ``--mnv``, X_IC == "mnv") as a 4th variant class: cell key, per-class counts, and the
MNV budget cap of the training downsample (``mnv_max_fraction``)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from ugbio_featuremap.featuremap_to_dataframe import (
    COL_X_IC,
    SAMPLE_WEIGHT_COL,
    _merge_parquet_files_lazy,
    _write_per_class_counts,
    main,
)
from ugbio_featuremap.featuremap_utils import CELL_MNV, cell_key_expr, is_indel_expr, is_mnv_expr

SEED = 7


def _part(path: Path, n_snv: int, n_ins: int, n_mnv: int, tag: str) -> str:
    x_ic = [None] * n_snv + ["ins"] * n_ins + ["mnv"] * n_mnv
    n = len(x_ic)
    pl.DataFrame(
        {
            "CHROM": ["chr1"] * n,
            "POS": list(range(n)),
            COL_X_IC: x_ic,
            "X_INDEL_CLASS": [None] * n_snv + ["hmer"] * n_ins + [None] * n_mnv,
            "X_IL": [None] * n_snv + [1] * n_ins + [2 + (i % 2) for i in range(n_mnv)],
            "part": [tag] * n,
        }
    ).write_parquet(path)
    return str(path)


def test_cell_key_and_predicates():
    frame = pl.DataFrame(
        {"X_IC": ["mnv", "MNV", "ins", None, "del"], "X_INDEL_CLASS": [None, None, "hmer", None, "non_hmer"]}
    )
    out = frame.select(
        cell_key_expr(frame.columns).alias("cell"),
        is_mnv_expr(frame.columns).alias("mnv"),
        is_indel_expr(frame.columns).alias("indel"),
    )
    assert out["cell"].to_list() == [CELL_MNV, CELL_MNV, "hmer_indel", "snv", "non_hmer_indel"]
    assert out["mnv"].to_list() == [True, True, False, False, False]
    assert out["indel"].to_list() == [False, False, True, False, True]
    assert pl.DataFrame({"a": [1]}).select(is_mnv_expr(["a"]))["literal"].to_list() == [False]


def test_per_class_counts_with_mnv(tmp_path):
    p = _part(tmp_path / "p.parquet", n_snv=5, n_ins=2, n_mnv=3, tag="p")
    counts = _write_per_class_counts([p], str(tmp_path / "c.json"))
    assert counts == {"snv": 5, "hmer_indel": 2, "non_hmer_indel": 0, "total": 10, "mnv": 3}
    assert json.loads((tmp_path / "c.json").read_text()) == counts


def test_per_class_counts_without_mnv_has_no_key(tmp_path):
    p = _part(tmp_path / "p.parquet", n_snv=5, n_ins=2, n_mnv=0, tag="p")
    assert "mnv" not in _write_per_class_counts([p], str(tmp_path / "c.json"))


def test_mnv_cap_rare_mnvs_all_kept(tmp_path):
    # 30 MNVs < 5% of 1000: all kept, the other classes fill the remaining 970 rows.
    parts = [_part(tmp_path / f"p{i}.parquet", 900, 100, 15, f"p{i}") for i in range(2)]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(parts, str(out), downsample_reads=1000, downsample_seed=SEED)
    out_df = pl.read_parquet(out)
    assert out_df.height == 1000
    assert out_df.filter(pl.col(COL_X_IC) == "mnv").height == 30
    assert out_df.select(pl.struct("part", "POS").is_unique().all()).item()
    # strata were tagged before the split: the kept MNVs get weight 1 (nothing dropped), the rest > 1
    is_mnv = is_mnv_expr(out_df.columns)
    assert out_df.filter(is_mnv)[SAMPLE_WEIGHT_COL].unique().to_list() == [pytest.approx(1.0)]
    assert (out_df.filter(~is_mnv)[SAMPLE_WEIGHT_COL] > 1).all()
    assert not (tmp_path / "out.parquet.nomnv.parquet").exists()
    assert not list(tmp_path.glob("p*.nomnv.parquet"))


def test_mnv_cap_abundant_mnvs_capped(tmp_path):
    # 600 MNVs >> 5% of 1000: exactly 50 kept and reweighted by 600/50.
    parts = [_part(tmp_path / f"p{i}.parquet", 500, 0, 300, f"p{i}") for i in range(2)]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(parts, str(out), downsample_reads=1000, downsample_seed=SEED)
    out_df = pl.read_parquet(out)
    assert out_df.height == 1000
    mnv = out_df.filter(pl.col(COL_X_IC) == "mnv")
    assert mnv.height == 50
    assert mnv[SAMPLE_WEIGHT_COL].unique().to_list() == [pytest.approx(12.0)]
    assert set(mnv["part"].unique().to_list()) == {"p0", "p1"}


def test_mnv_cap_deterministic(tmp_path):
    outs = []
    for rep in range(2):
        d = tmp_path / f"r{rep}"
        d.mkdir()
        parts = [_part(d / f"p{i}.parquet", 500, 50, 200, f"p{i}") for i in range(2)]
        out = d / "out.parquet"
        _merge_parquet_files_lazy(parts, str(out), downsample_reads=600, downsample_seed=SEED)
        outs.append(pl.read_parquet(out))
    assert outs[0].equals(outs[1])


def test_mnv_cap_none_pools_mnvs(tmp_path):
    # mnv_max_fraction=None: MNVs are not set aside (uniform sample over all rows; ~1/3 MNV here).
    parts = [_part(tmp_path / f"p{i}.parquet", 500, 0, 250, f"p{i}") for i in range(2)]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(parts, str(out), downsample_reads=600, downsample_seed=SEED, mnv_max_fraction=None)
    n_mnv = pl.read_parquet(out).filter(pl.col(COL_X_IC) == "mnv").height
    assert n_mnv > 100


def test_mnv_cap_noop_without_downsample(tmp_path):
    parts = [_part(tmp_path / f"p{i}.parquet", 10, 2, 5, f"p{i}") for i in range(2)]
    out = tmp_path / "out.parquet"
    _merge_parquet_files_lazy(parts, str(out), downsample_reads=1000, downsample_seed=SEED)
    out_df = pl.read_parquet(out)
    assert out_df.height == 34
    assert SAMPLE_WEIGHT_COL not in out_df.columns


def test_mnv_max_fraction_validated(tmp_path):
    p = _part(tmp_path / "p.parquet", 10, 0, 5, "p")
    with pytest.raises(ValueError, match="mnv_max_fraction"):
        _merge_parquet_files_lazy([p], str(tmp_path / "o.parquet"), downsample_reads=5, mnv_max_fraction=1.5)


def test_cli_rejects_bad_mnv_max_fraction(tmp_path):
    with pytest.raises(SystemExit):
        main(["--input", "x.vcf.gz", "--output", str(tmp_path / "o.parquet"), "--mnv-max-fraction", "2"])
