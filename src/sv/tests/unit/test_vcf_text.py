"""vcf_text writes records as R VariantAnnotation writeVcf does.

The expected files in ``resources/r_writevcf`` were written by R in the gridss image (VariantAnnotation 1.58):

- ``o*.vcf`` (records) with ``writeVcf(readVcf("t*.vcf"), "o*.vcf")``; ``o4b.vcf`` with ``options(scipen=999)``;
- ``oh*.vcf`` (headers) with ``writeVcf(readVcf("h*.vcf"), "oh*.vcf")``; ``oh5.vcf`` from ``h3.vcf`` after adding
  an INFO line (N) and a FILTER line (Q) and setting ``fixed(header)$FILTER``, as link_breakpoints.R does.
"""

from pathlib import Path

import pytest
from ugbio_sv.vcf_text import EMPTY, Header, Record, format_record, r_double, read_vcf, sort_like_r, write_vcf

RES = Path(__file__).parent.parent / "resources" / "r_writevcf"


def _r_records(path: Path) -> list[str]:
    return [line.rstrip("\n") for line in path.open() if not line.startswith("#")]


def _r_header(path: Path) -> list[str]:
    return [line.rstrip("\n") for line in path.open() if line.startswith("##") and not line.startswith("##fileDate")]


@pytest.mark.parametrize(
    ("source", "expected", "scipen"),
    [
        ("t.vcf", "o.vcf", 0),
        ("t2.vcf", "o2.vcf", 0),
        ("t3.vcf", "o3.vcf", 0),
        ("t4.vcf", "o4a.vcf", 0),
        ("t4.vcf", "o4b.vcf", 999),
        ("t5.vcf", "o5.vcf", 0),
    ],
)
def test_records_match_r_writevcf(source, expected, scipen):
    header, records = read_vcf(str(RES / source))
    assert [format_record(r, header, scipen=scipen) for r in records] == _r_records(RES / expected)
    assert [s for s in header.r_lines() if not s.startswith("##fileDate")] == _r_header(RES / expected)


@pytest.mark.parametrize(
    ("source", "expected", "filter_last", "date_line"),
    [
        ("h1.vcf", "oh1.vcf", False, 2),
        ("h2.vcf", "oh2.vcf", False, 1),
        ("h3.vcf", "oh3.vcf", False, 1),
        ("h3.vcf", "oh5.vcf", True, 1),
    ],
)
def test_header_order_matches_r_writevcf(source, expected, filter_last, date_line):
    """Sorted key=value lines without non-alphanumeric keys, FILTER (PASS first) then groups by first appearance,
    GT first; ``filter_last`` as after R ``fixed(header)$FILTER <-``. ``oh5.vcf`` also has an INFO and a FILTER
    line that R added."""
    header, _ = read_vcf(str(RES / source))
    if expected == "oh5.vcf":
        header.add_info("N", "1", "Integer", "n")
        header.add_filter("Q", "q")
    lines = header.r_lines(filter_last=filter_last, today="20261209")
    with (RES / expected).open() as fh:
        expected_lines = [s.rstrip("\n") for s in fh if s.startswith("##")]
    assert lines == expected_lines
    assert lines[date_line] == "##fileDate=20261209"


@pytest.mark.parametrize(
    ("value", "scipen", "text"),
    [
        (300000, 0, "3e+05"),
        (466316, 0, "466316"),
        (0.0001, 0, "1e-04"),
        (0.00063, 0, "0.00063"),
        (0.0006, 0, "6e-04"),
        (12345678.5, 0, "12345678.5"),
        (0.1 + 0.2, 0, "0.3"),
        (-2e-05, 0, "-2e-05"),
        (0, 0, "0"),
        (300000, 999, "300000"),
        (0.0006, 999, "0.0006"),
        (float("nan"), 0, "NA"),
    ],
)
def test_r_double(value, scipen, text):
    assert r_double(value, scipen) == text


def _header(*info: str) -> Header:
    lines = [
        "##fileformat=VCFv4.2",
        *(f'##INFO=<ID={i.split(":")[0]},Number=1,Type={i.split(":")[1]},Description="x">' for i in info),
    ]
    return Header.from_lines(lines, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO")


def test_info_rules():
    header = _header("S:String", "I:Integer", "F:Flag", "E:String")
    rec = Record.parse("chr1\t1\ta\tA\tA.\t.\tPASS\tE=x;I=.;S=;F;X=1")
    rec.info["E"] = EMPTY  # an empty string assigned in R
    # header order; numeric NA, empty values read from the file and keys missing from the header are dropped
    assert format_record(rec, header).split("\t")[7] == "F;E="


def test_info_order_override():
    header = _header("A:Integer", "B:Integer")
    rec = Record.parse("chr1\t1\ta\tA\tA.\t.\tPASS\tA=1;B=2")
    assert format_record(rec, header, info_order=["B", "A"]).split("\t")[7] == "B=2;A=1"


def _contig_header(samples: str = "") -> Header:
    lines = ["##fileformat=VCFv4.2", "##contig=<ID=chr2,length=1000>", "##contig=<ID=chr1,length=1000>"]
    return Header.from_lines(lines, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO" + samples)


def test_sort_like_r_contig_header_order_then_start_end_stable():
    recs = [
        Record.parse(t.replace(" ", "\t"))
        for t in (
            "chr1 5 a A T . PASS .",
            "chr2 9 b A T . PASS .",
            "chrZ 1 c A T . PASS .",
            "chr2 9 d A T . PASS .",
            "chr2 3 e AC T . PASS .",
            "chr2 3 f A T . PASS .",
        )
    ]
    assert [r.id for r in sort_like_r(_contig_header(), recs)] == ["f", "e", "b", "d", "a", "c"]


@pytest.mark.parametrize(("samples", "columns"), [("", 8), ("\tS1\tS2", 11)])
def test_write_vcf_format_column_only_with_samples(tmp_path, samples, columns):
    path = write_vcf(str(tmp_path / "o.vcf"), _contig_header("\tFORMAT" + samples if samples else ""), [], index=False)
    chrom_line = next(line for line in Path(path).read_text().splitlines() if line.startswith("#CHROM"))
    assert len(chrom_line.split("\t")) == columns
