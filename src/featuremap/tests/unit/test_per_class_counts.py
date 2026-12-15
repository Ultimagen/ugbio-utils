"""Unit test for per-class pre-downsample row counts (featuremap_to_dataframe._write_per_class_counts)."""

import json

import polars as pl
from ugbio_featuremap.featuremap_to_dataframe import _is_hmer_indel_expr, _is_indel_expr, _write_per_class_counts
from ugbio_featuremap.featuremap_utils import cell_key_expr


def _part(path, x_ic, x_cls):
    pl.DataFrame({"X_IC": x_ic, "X_INDEL_CLASS": x_cls}).write_parquet(path)
    return str(path)


def test_counts_three_classes(tmp_path):
    p1 = _part(
        tmp_path / "p1.parquet", [None, None, None, "ins", "ins", "del"], [None, None, None, "hmer", "hmer", "non_hmer"]
    )
    p2 = _part(tmp_path / "p2.parquet", ["del", "ins"], ["hmer", "non_hmer"])
    out = tmp_path / "c.json"
    counts = _write_per_class_counts([p1, p2], str(out))
    assert counts == {"snv": 3, "hmer_indel": 3, "non_hmer_indel": 2, "total": 8}
    assert json.loads(out.read_text()) == counts


def test_counts_snv_only_no_x_ic(tmp_path):
    p = tmp_path / "p.parquet"
    pl.DataFrame({"MQUAL": [1, 2, 3]}).write_parquet(p)
    counts = _write_per_class_counts([str(p)], str(tmp_path / "c.json"))
    assert counts == {"snv": 3, "hmer_indel": 0, "non_hmer_indel": 0, "total": 3}


def test_counts_no_indel_class_treats_indels_as_hmer(tmp_path):
    p = tmp_path / "p.parquet"
    pl.DataFrame({"X_IC": [None, "ins", "del"]}).write_parquet(p)  # no X_INDEL_CLASS column
    counts = _write_per_class_counts([str(p)], str(tmp_path / "c.json"))
    assert counts == {"snv": 1, "hmer_indel": 2, "non_hmer_indel": 0, "total": 3}


def test_counts_mixed_case_class_matches_cell_key(tmp_path):
    """Upper/mixed-case X_IC / X_INDEL_CLASS are classed like lowercase, and the raw class counts agree with the
    per-bin cell keys (was: snv=3, hmer_indel=0 but hmer_indel|L1=1 for X_IC=["INS","DEL",null])."""
    p = tmp_path / "p.parquet"
    pl.DataFrame(
        {"X_IC": ["INS", "DEL", None], "X_INDEL_CLASS": ["hmer", "Non_Hmer", None], "X_HMER_RUN": [1, 4, None]}
    ).write_parquet(p)
    counts = _write_per_class_counts([str(p)], str(tmp_path / "c.json"))
    assert counts == {"snv": 1, "hmer_indel": 1, "non_hmer_indel": 1, "total": 3, "hmer_indel|L1": 1}
    # every hmer-indel row counted in the class total is also counted in exactly one run-length bin
    assert counts["hmer_indel"] == sum(v for k, v in counts.items() if k.startswith("hmer_indel|"))


def test_shared_class_predicates_mixed_case():
    """The sampling predicates (indel/SNV balance, duplex strata, hmer multi-ALT) and cell_key_expr share one
    case-insensitive class predicate."""
    frame = pl.DataFrame(
        {
            "X_IC": ["ins", "INS", "Del", "del", None, "DEL"],
            "X_INDEL_CLASS": ["hmer", "HMER", "hmer", "non_hmer", None, None],
        }
    )
    out = frame.select(
        _is_indel_expr(frame.columns).alias("indel"),
        _is_hmer_indel_expr(frame.columns).alias("hmer"),
        cell_key_expr(frame.columns).alias("cell"),
    )
    assert out["indel"].to_list() == [True, True, True, True, False, True]
    assert out["hmer"].to_list() == [True, True, True, False, False, True]
    assert out["cell"].to_list() == ["hmer_indel", "hmer_indel", "hmer_indel", "non_hmer_indel", "snv", "hmer_indel"]
