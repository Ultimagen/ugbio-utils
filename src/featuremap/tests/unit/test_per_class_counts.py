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


def _located_part(path):
    # chr1 panel rows at 100/200 (in), 150 (gap), 300 (in, last base); chr2 off-panel; chrX not in the regions
    pl.DataFrame(
        {
            "CHROM": ["chr1", "chr1", "chr1", "chr1", "chr1", "chr2", "chrX"],
            "POS": [100, 150, 200, 300, 301, 100, 100],
            "X_IC": [None, "ins", "del", "ins", None, "del", "ins"],
            "X_INDEL_CLASS": [None, "hmer", "non_hmer", "hmer", None, "hmer", "hmer"],
            "X_HMER_RUN": [None, 2, None, 5, None, 2, 2],
        }
    ).write_parquet(path)
    return str(path)


def _interval_list(path, rows):
    path.write_text("@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:1000\n" + "".join(f"{c}\t{s}\t{e}\t+\t.\n" for c, s, e in rows))
    return str(path)


def test_counts_restricted_to_regions_interval_list(tmp_path):
    """Off-region FPs (genome-wide FeatureMap vs panel training intervals) are not counted as panel errors."""
    p = _located_part(tmp_path / "p.parquet")
    regions = _interval_list(tmp_path / "r.interval_list", [("chr1", 90, 120), ("chr1", 180, 300), ("chr1", 200, 210)])
    counts = _write_per_class_counts([p], str(tmp_path / "c.json"), regions)
    # in: chr1:100 (snv), chr1:200 (non-hmer del), chr1:300 (hmer ins, run 5, last base); out: 150, 301, chr2, chrX
    assert counts == {"snv": 1, "hmer_indel": 1, "non_hmer_indel": 1, "total": 3, "hmer_indel|L5-6": 1}
    unrestricted = _write_per_class_counts([p], str(tmp_path / "u.json"))
    assert unrestricted["total"] == 7 and unrestricted["hmer_indel"] == 4


def test_counts_regions_bed_is_zero_based(tmp_path):
    p = _located_part(tmp_path / "p.parquet")
    bed = tmp_path / "r.bed"
    bed.write_text("chr1\t99\t100\nchr1\t299\t301\n")  # 1-based 100 and 300..301
    counts = _write_per_class_counts([p], str(tmp_path / "c.json"), str(bed))
    assert (counts["total"], counts["snv"], counts["hmer_indel"]) == (3, 2, 1)


def test_counts_regions_covering_everything_match_unrestricted(tmp_path):
    p = _located_part(tmp_path / "p.parquet")
    regions = _interval_list(tmp_path / "r.interval_list", [("chr1", 1, 1000), ("chr2", 1, 1000), ("chrX", 1, 1000)])
    assert _write_per_class_counts([p], str(tmp_path / "c.json"), regions) == _write_per_class_counts(
        [p], str(tmp_path / "u.json")
    )


def test_counts_regions_format_rule_matches_srsnv(tmp_path):
    """Headerless file with a non-BED suffix is BED; headerless ``.interval_list.gz`` is interval_list.

    Same rule as srsnv_training._iter_intervals (the opportunity denominators over the same regions).
    """
    import gzip

    p = _located_part(tmp_path / "p.parquet")
    other = tmp_path / "r.regions"
    other.write_text("chr1\t99\t100\nchr1\t299\t301\n")  # BED: 1-based 100 and 300..301
    bed = tmp_path / "r.bed"
    bed.write_text(other.read_text())
    assert _write_per_class_counts([p], str(tmp_path / "c3.json"), str(other)) == _write_per_class_counts(
        [p], str(tmp_path / "c4.json"), str(bed)
    )
    il_gz = tmp_path / "r.interval_list.gz"
    with gzip.open(il_gz, "wt") as fh:
        fh.write("chr1\t100\t100\t+\ta\nchr1\t300\t301\t+\tb\n")  # headerless, 1-based closed
    assert _write_per_class_counts([p], str(tmp_path / "c5.json"), str(il_gz)) == _write_per_class_counts(
        [p], str(tmp_path / "c6.json"), str(bed)
    )
