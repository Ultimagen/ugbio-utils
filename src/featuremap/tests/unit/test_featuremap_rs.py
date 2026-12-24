"""featuremap-rs (Rust per-shard VCF -> filtered Parquet) + merge_filtered_shards vs the Python vcf_to_parquet path.

Each case writes a raw-text featuremap VCF (bgzip + tabix, no re-encoding), splits its records into contiguous
shards, runs ``featuremap-rs filter`` on every shard and ``merge_filtered_shards`` on the results, and requires the
output to be frame-equal (values, float bit patterns, row order, dtypes) to ``vcf_to_parquet`` on the whole VCF with
the same arguments. Cases polars rejects must fail in featuremap-rs too.

The binary is looked up in $FEATUREMAP_RS, then $PATH, then the crate's target/release; the module is skipped when
it (or bcftools / bedtools / gawk for the Python path) is missing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pysam
import pytest
from polars.testing import assert_frame_equal
from ugbio_featuremap import featuremap_to_dataframe as f2d

CRATE_DIR = Path(__file__).resolve().parents[2] / "featuremap-rs"


def _find_binary() -> str | None:
    for cand in (os.environ.get("FEATUREMAP_RS"), shutil.which("featuremap-rs")):
        if cand and Path(cand).is_file():
            return cand
    local = CRATE_DIR / "target" / "release" / "featuremap-rs"
    return str(local) if local.is_file() else None


FEATUREMAP_RS = _find_binary()
pytestmark = pytest.mark.skipif(
    FEATUREMAP_RS is None or not all(shutil.which(t) for t in ("bcftools", "bedtools", "gawk")),
    reason="featuremap-rs binary (or bcftools/bedtools/gawk) not available",
)

HEADER = (
    "##fileformat=VCFv4.2\n"
    "##contig=<ID=chr1,length=1000>\n"
    "##contig=<ID=chr2,length=450>\n"
    "##contig=<ID=chrUn_x,length=300>\n"
    '##INFO=<ID=I_INT,Number=1,Type=Integer,Description="int">\n'
    '##INFO=<ID=I_FLT,Number=1,Type=Float,Description="float">\n'
    '##INFO=<ID=I_STR,Number=1,Type=String,Description="string">\n'
    '##INFO=<ID=I_ENUM,Number=1,Type=String,Description="enum {b,a,c}">\n'
    '##INFO=<ID=I_FLAG,Number=0,Type=Flag,Description="flag">\n'
    '##INFO=<ID=gnomAD_AF,Number=1,Type=Float,Description="gnomad af">\n'
    '##INFO=<ID=UG_HCR,Number=0,Type=Flag,Description="hcr">\n'
    '##INFO=<ID=X_IC,Number=1,Type=String,Description="indel class {del,ins,undetermined}">\n'
    '##INFO=<ID=X_HMER_REF,Number=1,Type=Integer,Description="hmer ref">\n'
    '##INFO=<ID=X_HMER_ALT,Number=1,Type=Integer,Description="hmer alt">\n'
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
    '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="depth">\n'
    '##FORMAT=<ID=S_FLT,Number=1,Type=Float,Description="scalar float">\n'
    '##FORMAT=<ID=S_STR,Number=1,Type=String,Description="scalar string">\n'
    '##FORMAT=<ID=L_INT,Number=.,Type=Integer,Description="list int">\n'
    '##FORMAT=<ID=L_FLT,Number=.,Type=Float,Description="list float">\n'
    '##FORMAT=<ID=L_STR,Number=.,Type=String,Description="list string">\n'
    '##FORMAT=<ID=L_ENUM,Number=.,Type=String,Description="strand {PLUS,MINUS,MIXED}">\n'
    '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="allele depth">\n'
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
)
FMT = "GT:DP:S_FLT:S_STR:L_INT:L_FLT:L_STR:L_ENUM:AD"

# Raw records: missing values, uneven list lengths (padding), multi-allelic / missing ALT, flags, enum values,
# float text that needs htslib's float32 round trip, NaN / inf / -0, several records at one POS, records on a
# contig outside the region grid (chrUn_x), the first and last base of a contig.
RECORDS = [
    "chr1\t1\t.\tA\tG\t30\tPASS\tI_INT=5;I_FLT=0.1;I_STR=foo;I_ENUM=a;I_FLAG;gnomAD_AF=0.00001;UG_HCR;X_IC=undetermined"
    f"\t{FMT}\t0/1:25:1.5:x:1,2,3:0.5,nan,-0:r1,r2,r3:PLUS,MINUS,MIXED:1,2",
    "chr1\t20\trs1\tC\tT,A\t.\tPASS\tI_INT=.;I_ENUM=c;X_IC=ins;X_HMER_REF=3;X_HMER_ALT=4"
    f"\t{FMT}\t0/1:.:.:.:1,.,3:0.25:r4,r5:PLUS:1,2,3",
    "chr1\t20\t.\tC\tCA\t12.5\tPASS\tI_FLT=1e-50;I_STR=bar;gnomAD_AF=0.3;UG_HCR;X_IC=ins;X_HMER_REF=3;X_HMER_ALT=4"
    f"\t{FMT}\t0/1:40:3.5e38:y:7:1e20,-1.5,0.30000001192092896,123456789:r6,r7,r8,r9:.:.",
    "chr1\t20\t.\tCA\tC\t1\tPASS\tI_INT=-3;I_ENUM=b;UG_HCR;X_IC=del;X_HMER_REF=8;X_HMER_ALT=7"
    f"\t{FMT}\t0/1:20:inf:z:.:.:r10:MIXED,MINUS:.",
    "chr1\t150\t.\tG\t.\t0\tPASS\tI_STR=caf\u00e9;UG_HCR\tGT:DP\t0/1:30",
    "chr1\t333\t.\tT\tC\t99\tPASS\tI_INT=2147483647;I_FLT=-inf;gnomAD_AF=0;UG_HCR"
    f"\t{FMT}\t0/1:21:-0.0:x:-2147483640,0:1.17549435e-38,2.5:r11,r11:PLUS,PLUS:3,4",
    "chr1\t999\t.\tA\tT\t5\tPASS\tI_FLAG;UG_HCR;I_FLT=NaN" f"\t{FMT}\t0/1:42:2:x:4,5,6,7:.:r12,r13:MINUS,MINUS,PLUS:.",
    "chr1\t1000\t.\tA\tC\t5\tPASS\tUG_HCR;X_IC=undetermined" f"\t{FMT}\t0/1:22:0.001:w:1:0.5:r14:PLUS:1,1",
    "chr2\t1\t.\tG\tA\t7\tPASS\tI_ENUM=a;UG_HCR\tGT:DP:L_STR:L_INT\t0/1:23:r15,r16:9,10",
    "chr2\t100\trs2;rs3\tG\tT\t7\tPASS\tgnomAD_AF=0.00009;UG_HCR"
    f"\t{FMT}\t0/1:24:100000000:v:2,2:0.5,0.5:r17,r18:PLUS,MIXED:.",
    "chr2\t101\t.\tG\tT\t7\tPASS\t.\t.\t.",
    "chr2\t450\t.\tG\tT\t7\tPASS\tUG_HCR;X_IC=del;X_HMER_REF=2;X_HMER_ALT=1"
    f"\t{FMT}\t0/1:26:0.5:x:1,2:0.75,0.125:r19,r20:MINUS,PLUS:.",
    "chrUn_x\t10\t.\tA\tG\t3\tPASS\tUG_HCR\tGT:DP:L_INT\t0/1:30:1,2",
]


def _write_vcf(path: Path, records: list[str], header: str = HEADER) -> Path:
    """Raw-text VCF -> bgzip + .tbi (pysam), keeping the record text byte-for-byte."""
    path.write_text(header + "".join(r + "\n" for r in records))
    pysam.tabix_index(str(path), preset="vcf", force=True)
    return Path(str(path) + ".gz")


def _write_filters(path: Path, rules: list | dict | None) -> str:
    path.write_text(json.dumps({"key": rules}))
    return str(path)


def _split(records: list[str], cuts: list[int]) -> list[list[str]]:
    bounds = [0, *cuts, len(records)]
    return [records[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def _run_rs(vcf: Path, out: Path, filters: str | None, extra: list[str] | None = None) -> None:
    cmd = [FEATUREMAP_RS, "filter", "--input", str(vcf), "--output", str(out), "--threads", "2"]
    if filters:
        cmd += ["--read-filters-json", filters, "--read-filter-json-key", "key"]
    subprocess.run(cmd + (extra or []), check=True, capture_output=True, text=True)


def _run_py(vcf: Path, out: Path, filters: str | None) -> None:
    f2d.vcf_to_parquet(
        str(vcf),
        str(out),
        drop_format={"GT", "AD", "X_TCM"},
        jobs=1,
        read_filters_json=filters,
        read_filter_json_key="key" if filters else None,
    )


def _assert_frames_identical(expected: pl.DataFrame, actual: pl.DataFrame) -> None:
    assert expected.schema == actual.schema
    assert_frame_equal(expected, actual, check_exact=True, check_row_order=True, check_dtypes=True)
    for col, dtype in expected.schema.items():
        if dtype == pl.Float64:  # bit-exact (NaN payload aside, -0.0 vs 0.0 must agree)
            a = expected[col].fill_null(np.nan).to_numpy().view(np.int64)
            b = actual[col].fill_null(np.nan).to_numpy().view(np.int64)
            assert np.array_equal(a, b), col


def _both_paths(  # noqa: PLR0913
    tmp_path: Path,
    records: list[str],
    rules,
    *,
    cuts: list[int] | None = None,
    chunk_bp: int | None = None,
    merge_kwargs: dict | None = None,
    header: str = HEADER,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    merge_kwargs = dict(merge_kwargs or {})
    pcc = merge_kwargs.pop("per_class_counts_json", None) is not None
    whole = _write_vcf(tmp_path / "whole.vcf", records, header)
    filters = _write_filters(tmp_path / "filters.json", rules) if rules is not None else None
    py_out = tmp_path / "py.parquet"
    py_error = None
    try:
        f2d.vcf_to_parquet(
            str(whole),
            str(py_out),
            drop_format={"GT", "AD", "X_TCM"},
            jobs=1,
            chunk_bp=chunk_bp,
            read_filters_json=filters,
            read_filter_json_key="key" if filters else None,
            per_class_counts_json=str(tmp_path / "py.pcc.json") if pcc else None,
            **merge_kwargs,
        )
    except RuntimeError as e:  # e.g. every row filtered out: the merge must fail the same way
        py_error = e
    shard_outs = []
    for i, shard_records in enumerate(_split(records, cuts or [])):
        shard_vcf = _write_vcf(tmp_path / f"shard_{i}.vcf", shard_records, header)
        shard_out = tmp_path / f"shard_{i}.parquet"
        _run_rs(shard_vcf, shard_out, filters)
        shard_outs.append(str(shard_out))
    rs_out = tmp_path / "rs.parquet"
    try:
        f2d.merge_filtered_shards(
            shard_outs,
            str(rs_out),
            chunk_bp=chunk_bp,
            read_filters_json=filters,
            read_filter_json_key="key" if filters else None,
            per_class_counts_json=str(tmp_path / "rs.pcc.json") if pcc else None,
            **merge_kwargs,
        )
    except RuntimeError as e:
        if py_error is None:
            raise
        assert str(e) == str(py_error)
        raise
    if py_error is not None:
        raise AssertionError(f"Python path failed but the featuremap-rs path did not: {py_error}")
    if pcc:
        assert json.loads((tmp_path / "py.pcc.json").read_text()) == json.loads((tmp_path / "rs.pcc.json").read_text())
    return pl.read_parquet(py_out), pl.read_parquet(rs_out)


# ─────────────────────────── parse / cast (no filters) ───────────────────────────
@pytest.mark.parametrize("cuts", [[], [1], [2, 3, 9], list(range(1, len(RECORDS)))])
@pytest.mark.parametrize("chunk_bp", [None, 100, 7])
def test_unfiltered_matches_python(tmp_path: Path, cuts: list[int], chunk_bp: int | None) -> None:
    expected, actual = _both_paths(tmp_path, RECORDS, None, cuts=cuts, chunk_bp=chunk_bp)
    assert expected.height > len(RECORDS)  # lists exploded
    _assert_frames_identical(expected, actual)


def test_enum_and_null_semantics(tmp_path: Path) -> None:
    _, actual = _both_paths(tmp_path, RECORDS, None)
    assert isinstance(actual["L_ENUM"].dtype, pl.Enum)
    assert actual["L_ENUM"].dtype.categories.to_list() == ["MINUS", "MIXED", "PLUS", ""]
    assert actual["I_FLAG"].dtype == pl.String
    assert set(actual["I_FLAG"].unique().to_list()) == {"1", None}
    assert actual["L_INT"].null_count() == 0  # Integer: fill_null(0)
    assert actual.filter(pl.col("CHROM") == "chrUn_x").is_empty()  # contig outside the region grid


# ─────────────────────────── read filters ───────────────────────────
REGION_RULES = [
    {"name": "not_in_dbsnp", "type": "region", "field": "ID", "op": "eq", "value": "."},
    {"name": "not_in_gnomad", "type": "region", "field": "gnomAD_AF", "op": "le", "value": 0.0001},
    {"name": "in_hcr", "type": "region", "field": "UG_HCR", "op": "ne", "value": False},
]
FILTER_CASES = {
    "region_hooks": REGION_RULES,
    "numeric_literals": [
        {"field": "DP", "op": "ge", "value": 20},
        {"field": "DP", "op": "le", "value": 41.5},  # float literal on an Int64 column
        {"field": "L_INT", "op": "ne", "value": True},  # bool literal on Int64 = 1
        {"field": "S_FLT", "op": "gt", "value": -1},
        {"field": "L_FLT", "op": "le", "value": 1e20},  # NaN fails le
    ],
    "float_nan_and_zero": [
        {"field": "L_FLT", "op": "gt", "value": 0.1},  # NaN passes gt (NaN sorts above all numbers)
        {"field": "S_FLT", "op": "ne", "value": 0},  # -0.0 == 0
    ],
    "strings": [
        {"field": "L_STR", "op": "ge", "value": "r11"},
        {"field": "S_STR", "op": "ne", "value": "y"},
        {"field": "I_FLAG", "op": "ne", "value": True},  # String vs bool -> "true"
    ],
    "enum_compare": [
        {"field": "L_ENUM", "op": "ne", "value": "MIXED"},
        {"field": "L_ENUM", "op": "le", "value": "PLUS"},  # category order; "" (missing) is last
        {"field": "I_ENUM", "op": "ne", "value": "not_a_category"},  # unknown category: constant True
    ],
    "enum_unknown_eq": [{"field": "L_ENUM", "op": "eq", "value": "not_a_category"}],
    "is_in": [
        {"field": "L_INT", "op": "in", "value": [1, None, 2, 3, 0]},
        {"field": "L_FLT", "op": "not_in", "value": [0.25, 1]},
        {"field": "L_STR", "op": "not_in", "value": ["r1", None]},
        {"field": "L_ENUM", "op": "in", "value": ["PLUS", "MINUS", "bogus"]},
        {"field": "X_IC", "op": "not_in", "value": []},
    ],
    "is_in_empty_list": [{"field": "DP", "op": "in", "value": []}],
    "null_ops": [
        {"field": "I_STR", "op": "is_null"},
        {"field": "S_STR", "op": "is_not_null"},
        {"op": "any_not_null", "fields": ["gnomAD_AF", "I_FLAG"]},
    ],
    "any_of_nested": [
        {
            "name": "pop",
            "type": "region",
            "op": "any_of",
            "filters": [
                {"field": "gnomAD_AF", "op": "gt", "value": 0.5},
                {"field": "ID", "op": "eq", "value": "."},
                {"op": "any_of", "filters": [{"field": "UG_HCR", "op": "ne", "value": False}]},
            ],
        },
        {
            "op": "any_of",
            "filters": [
                {"field": "L_ENUM", "op": "eq", "value": "MINUS"},
                {"field": "DP", "op": "lt", "value": 23},
                {"field": "I_STR", "op": "is_not_null"},
            ],
        },
    ],
    "value_field": [
        {"field": "L_STR", "op": "ne", "value_field": "S_STR"},
        {"field": "DP", "op": "ge", "value_field": "L_INT"},  # both cast to String: lexicographic
        {"field": "REF", "op": "ne", "value_field": "ALT"},
        {"field": "L_ENUM", "op": "ne", "value_field": "I_ENUM"},
    ],
    "list_form_and_raw": {"filters": [{"name": "raw", "type": "raw"}, *REGION_RULES, {"type": "downsample"}]},
    "only_raw": [{"name": "raw", "type": "raw"}],
    "falsy": [],
}


def _typed(rules):
    """Top-level rules need a ``type``; give the untyped test rules ``quality`` (no null hooks)."""
    if isinstance(rules, list):
        return [r if "type" in r else {**r, "type": "quality"} for r in rules]
    return rules


@pytest.mark.parametrize("case", list(FILTER_CASES))
def test_filters_match_python(tmp_path: Path, case: str) -> None:
    rules = _typed(FILTER_CASES[case])
    try:
        expected, actual = _both_paths(tmp_path, RECORDS, rules, cuts=[3, 8], chunk_bp=100)
    except RuntimeError as e:  # everything filtered out: both paths must agree on that
        assert "No Parquet part-files" in str(e)
        assert case in {"enum_unknown_eq", "is_in_empty_list"}
        return
    _assert_frames_identical(expected, actual)


@pytest.mark.parametrize(
    "rule",
    [
        {"field": "DP", "op": "eq", "value": "20"},  # str vs Int64
        {"field": "L_STR", "op": "eq", "value": 1},  # number vs String
        {"field": "L_ENUM", "op": "lt", "value": "bogus"},  # unknown Enum category in an order comparison
        {"field": "L_FLT", "op": "in", "value": [0, 1]},  # int list on a Float64 column
        {"field": "NOT_A_COLUMN", "op": "eq", "value": 1},
        {"field": "DP", "value": 1},  # no op (validation)
        {"field": "DP", "op": "between", "value": [1, 2]},  # unsupported op (validation)
        {"field": "DP", "op": "eq"},  # no value (validation)
    ],
)
def test_filters_polars_rejects_rs_fails(tmp_path: Path, rule: dict) -> None:
    whole = _write_vcf(tmp_path / "whole.vcf", RECORDS)
    filters = _write_filters(tmp_path / "f.json", _typed([rule]) if "op" in rule else [rule])
    with pytest.raises(RuntimeError):  # region worker failures are re-raised as RuntimeError
        _run_py(whole, tmp_path / "py.parquet", filters)
    with pytest.raises(subprocess.CalledProcessError):
        _run_rs(whole, tmp_path / "rs.parquet", filters)


@pytest.mark.parametrize(
    "rule",
    [
        {"field": "L_FLT", "op": "eq", "value_field": "S_FLT"},  # polars float->string formatting
        {"field": "DP", "op": "in", "value": [True, False]},
        {"field": "DP", "op": "eq", "value": 2**70},
    ],
)
def test_unsupported_filter_forms_fail_loudly(tmp_path: Path, rule: dict) -> None:
    whole = _write_vcf(tmp_path / "whole.vcf", RECORDS)
    with pytest.raises(subprocess.CalledProcessError):
        _run_rs(whole, tmp_path / "rs.parquet", _write_filters(tmp_path / "f.json", _typed([rule])))


@pytest.mark.parametrize(
    "record",
    [
        "chr1\t5\t.\tA\tG\t1\tPASS\tI_STR=a b\tGT:DP\t0/1:3",  # whitespace shifts the awk fields
        'chr1\t5\t.\tA\tG\t1\tPASS\tI_STR=a"b\tGT:DP\t0/1:3',  # polars quote char
        "chr1\t5\t.\tA\tG\t1\tPASS\tI_ENUM=zz\tGT:DP\t0/1:3",  # not an Enum category (polars strict cast)
        "chr1\t5\t.\tA\tG\t1\tPASS\tI_INT=1,2\tGT:DP\t0/1:3",  # two values in a Number=1 Integer
    ],
)
def test_unparseable_values_fail_loudly(tmp_path: Path, record: str) -> None:
    vcf = _write_vcf(tmp_path / "bad.vcf", [record])
    with pytest.raises(subprocess.CalledProcessError):
        _run_rs(vcf, tmp_path / "rs.parquet", None)


@pytest.mark.parametrize("contig", ["chr1", "chrUn_x"])
def test_bad_value_on_filtered_out_record(tmp_path: Path, contig: str) -> None:
    """Python casts every row it reads before filtering: a bad value fails the run even on a row the filters drop
    (featuremap-rs too); rows outside the region grid (chrUn_x) are never read by either path."""
    bad = f"{contig}\t50\trs9\tA\tG\t1\tPASS\tI_ENUM=zz;UG_HCR\t{FMT}\t0/1:30:1:x:1:0.5:r1:PLUS:."
    records = sorted(
        [*RECORDS, bad], key=lambda r: (r.split("\t")[0] == "chrUn_x", r.split("\t")[0], int(r.split("\t")[1]))
    )
    rules = REGION_RULES  # rs9 fails "not_in_dbsnp" by its record-level ID
    if contig == "chrUn_x":
        expected, actual = _both_paths(tmp_path, records, rules, cuts=[4])
        _assert_frames_identical(expected, actual)
        return
    whole = _write_vcf(tmp_path / "whole.vcf", records)
    filters = _write_filters(tmp_path / "f.json", rules)
    with pytest.raises(RuntimeError):
        _run_py(whole, tmp_path / "py.parquet", filters)
    with pytest.raises(subprocess.CalledProcessError):
        _run_rs(whole, tmp_path / "rs.parquet", filters)


def test_multi_sample_rejected(tmp_path: Path) -> None:
    header = HEADER.replace("\tS1\n", "\tS1\tS2\n")
    vcf = _write_vcf(tmp_path / "ms.vcf", ["chr1\t5\t.\tA\tG\t1\tPASS\t.\tGT:DP\t0/1:3\t0/1:4"], header)
    with pytest.raises(subprocess.CalledProcessError):
        _run_rs(vcf, tmp_path / "rs.parquet", None)


# ─────────────────────────── merge / downsample ───────────────────────────
def _many_records(n: int) -> list[str]:
    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        pos = 1 + i * 2
        ic = ["ins", "del", "undetermined"][i % 3]
        reads = int(rng.integers(1, 5))
        dp = int(rng.integers(15, 45))
        l_flt = ",".join(f"{x:.3f}" for x in rng.random(reads))
        l_str = ",".join(f"r{i}_{j}" for j in range(reads))
        l_enum = ",".join(rng.choice(["PLUS", "MINUS", "MIXED"], reads))
        ref, alt = ("C", "CA") if ic == "ins" else (("CA", "C") if ic == "del" else ("C", "T"))
        out.append(
            f"chr1\t{pos}\t.\t{ref}\t{alt}\t10\tPASS\tUG_HCR;X_IC={ic};X_HMER_REF=3;X_HMER_ALT=4"
            f"\t{FMT}\t0/1:{dp}:1:x:{','.join(['1'] * reads)}:{l_flt}:{l_str}:{l_enum}:."
        )
    return out


@pytest.mark.parametrize(
    "merge_kwargs",
    [
        {"downsample_reads": 50, "downsample_seed": 5},
        {"downsample_reads": 60, "downsample_seed": 1, "indel_snv_balance_fraction": 0.3},
        {"downsample_reads": 40, "downsample_seed": 2, "per_class_counts_json": "yes"},
        {"downsample_reads": 10_000, "per_class_counts_json": "yes"},
    ],
)
def test_downsample_and_per_class_counts_match_python(tmp_path: Path, merge_kwargs: dict) -> None:
    records = _many_records(300)
    rules = [*REGION_RULES, {"type": "region", "field": "DP", "op": "ge", "value": 20}]
    expected, actual = _both_paths(
        tmp_path, records, rules, cuts=[17, 140, 141, 299], chunk_bp=37, merge_kwargs=merge_kwargs
    )
    _assert_frames_identical(expected, actual)


def test_recut_with_small_read_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shard read chunks that split regions (several fragments per region, across chunks and shards)."""
    monkeypatch.setattr(f2d, "_SHARD_READ_CHUNK_ROWS", 7)
    records = _many_records(120)
    expected, actual = _both_paths(
        tmp_path,
        records,
        REGION_RULES,
        cuts=[30, 31, 77],
        chunk_bp=25,
        merge_kwargs={"downsample_reads": 100, "downsample_seed": 4},
    )
    _assert_frames_identical(expected, actual)


# ─────────────────────────── merge argument checks ───────────────────────────
def test_merge_rejects_mismatched_arguments(tmp_path: Path) -> None:
    vcf = _write_vcf(tmp_path / "w.vcf", RECORDS)
    f1 = _write_filters(tmp_path / "f1.json", REGION_RULES)
    f2 = _write_filters(tmp_path / "f2.json", REGION_RULES[:1])
    _run_rs(vcf, tmp_path / "a.parquet", f1)
    _run_rs(vcf, tmp_path / "b.parquet", f2)
    out = str(tmp_path / "o.parquet")
    with pytest.raises(ValueError, match="differs"):
        f2d.merge_filtered_shards([str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")], out)
    with pytest.raises(ValueError, match="different read filters"):
        f2d.merge_filtered_shards([str(tmp_path / "a.parquet")], out, read_filters_json=f2, read_filter_json_key="key")
    with pytest.raises(ValueError, match="drop-format"):
        f2d.merge_filtered_shards([str(tmp_path / "a.parquet")], out, drop_format={"GT"})
    _run_rs(vcf, tmp_path / "r.parquet", f1, ["--region", "chr1:1-100"])
    with pytest.raises(ValueError, match="--region"):
        f2d.merge_filtered_shards([str(tmp_path / "r.parquet")], out)
    plain = tmp_path / "plain.parquet"
    pl.DataFrame({"a": [1]}).write_parquet(plain)
    with pytest.raises(ValueError, match="not a featuremap-rs"):
        f2d.merge_filtered_shards([str(plain)], out)


def test_cli_filtered_shards_list(tmp_path: Path) -> None:
    vcf = _write_vcf(tmp_path / "w.vcf", RECORDS)
    filters = _write_filters(tmp_path / "f.json", REGION_RULES)
    py_out = tmp_path / "py.parquet"
    f2d.main(
        ["--in", str(vcf), "--out", str(py_out), "--jobs", "1"]
        + ["--read-filters-json", filters, "--read-filter-json-key", "key"]
    )
    shards = []
    for i, recs in enumerate(_split(RECORDS, [5])):
        shard = _write_vcf(tmp_path / f"s{i}.vcf", recs)
        _run_rs(shard, tmp_path / f"s{i}.parquet", filters)
        shards.append(str(tmp_path / f"s{i}.parquet"))
    (tmp_path / "shards.txt").write_text("\n".join(shards) + "\n")
    rs_out = tmp_path / "rs.parquet"
    f2d.main(
        ["--filtered-shards-list", str(tmp_path / "shards.txt"), "--out", str(rs_out)]
        + ["--read-filters-json", filters, "--read-filter-json-key", "key", "--drop-format", "GT", "AD", "X_TCM"]
    )
    _assert_frames_identical(pl.read_parquet(py_out), pl.read_parquet(rs_out))
