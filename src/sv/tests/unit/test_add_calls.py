"""Unit tests of sv_add_calls."""

import pysam
from ugbio_sv import add_calls

HEADER = [
    "##fileformat=VCFv4.2",
    "##contig=<ID=chr1,length=100000>",
    '##FILTER=<ID=PASS,Description="All filters passed">',
    '##FILTER=<ID=qual,Description="low QUAL">',
    '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="x">',
    '##INFO=<ID=END,Number=1,Type=Integer,Description="x">',
    '##INFO=<ID=SVLEN,Number=.,Type=Integer,Description="x">',
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="x">',
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1",
]


def _write(path, *records):
    path.write_text("\n".join([*HEADER, *("\t".join(r.split()) for r in records)]) + "\n")
    return str(path)


def test_adds_only_passing_far_calls_of_allowed_types(tmp_path):
    main = _write(
        tmp_path / "main.vcf",
        "chr1 1000 m1 A <DEL> 500 PASS SVTYPE=DEL;END=1500;SVLEN=-500 GT 0/1",
        "chr1 20000 m2 A <DEL> 100 qual SVTYPE=DEL;END=20200;SVLEN=-200 GT 0/1",
    )
    calls = _write(
        tmp_path / "calls.vcf",
        # within 500 bp of the end of m1: not added
        "chr1 1900 c1 A <DEL> 3000 PASS SVTYPE=DEL;END=2000;SVLEN=-100 GT 0/1",
        # near a filtered main call only: added (not with --any_filter)
        "chr1 20500 c2 A <DUP:TANDEM> 3000 PASS SVTYPE=DUP;END=20600;SVLEN=100 GT 0/1",
        # far from main calls: added
        "chr1 40000 c3 A <DEL> 3000 PASS SVTYPE=DEL;END=40100;SVLEN=-100 GT 0/1",
        # low QUAL, filtered, or a BND: not added
        "chr1 50000 c4 A <DEL> 1000 PASS SVTYPE=DEL;END=50100;SVLEN=-100 GT 0/1",
        "chr1 60000 c5 A <DEL> 3000 qual SVTYPE=DEL;END=60100;SVLEN=-100 GT 0/1",
        "chr1 70000 c6 A A[chr1:90000[ 3000 PASS SVTYPE=BND GT 0/1",
    )

    def added(*extra):
        out = str(tmp_path / "out.vcf.gz")
        args = ["--input_vcf", main, "--calls", calls, "--output_vcf", out, "--model", "none", "--min_qual", "1500"]
        add_calls.run(add_calls.parse_args([*args, *extra]))
        with pysam.VariantFile(out) as vcf:
            return [(r.id, "ADDED_CALL" in r.info) for r in vcf]

    assert added() == [("m1", False), ("m2", False), ("c2", True), ("c3", True)]
    assert added("--any_filter") == [("m1", False), ("m2", False), ("c3", True)]


def test_default_selector_model_scores_calls(tmp_path):
    calls = _write(
        tmp_path / "calls.vcf",
        "chr1 40000 c1 A <DEL> 3000 PASS SVTYPE=DEL;END=40100;SVLEN=-100 GT 0/1",
    )
    with pysam.VariantFile(calls) as vcf:
        rec = next(iter(vcf))
    selector = add_calls.Selector(add_calls.DEFAULT_MODEL)
    assert len(add_calls.features(rec)) == len(selector.features)
    assert 0 < selector.probability(rec) < 1


def test_replaces_partial_main_calls_of_a_larger_call(tmp_path):
    main = _write(
        tmp_path / "main.vcf",
        # one piece of a fragmented delins, inside the call c1: replaced
        "chr1 10000 m1 A <DEL> 900 PASS SVTYPE=DEL;END=10036;SVLEN=-36 GT 0/1",
        # nearly the size of c2: not a partial call, so c2 is not added
        "chr1 30000 m2 A <DEL> 900 PASS SVTYPE=DEL;END=30050;SVLEN=-50 GT 0/1",
        # inside c3, but c3 is above --replace_max_size; inside c4, but of another type: kept, and c3/c4 not added
        "chr1 50000 m3 A <DEL> 900 PASS SVTYPE=DEL;END=50040;SVLEN=-40 GT 0/1",
        "chr1 70100 m4 A <DEL> 900 PASS SVTYPE=DEL;END=70140;SVLEN=-40 GT 0/1",
    )
    calls = _write(
        tmp_path / "calls.vcf",
        "chr1 9990 c1 A <DEL> 3000 PASS SVTYPE=DEL;END=10071;SVLEN=-52 GT 0/1",
        "chr1 29995 c2 A <DEL> 3000 PASS SVTYPE=DEL;END=30060;SVLEN=-52 GT 0/1",
        "chr1 49000 c3 A <DEL> 3000 PASS SVTYPE=DEL;END=54000;SVLEN=-5000 GT 0/1",
        "chr1 70000 c4 A <DUP:TANDEM> 3000 PASS SVTYPE=DUP;END=70300;SVLEN=300 GT 0/1",
    )

    def result(*extra):
        out = str(tmp_path / "out.vcf.gz")
        args = ["--input_vcf", main, "--calls", calls, "--output_vcf", out, "--model", "none", "--min_qual", "1500"]
        add_calls.run(add_calls.parse_args([*args, *extra]))
        with pysam.VariantFile(out) as vcf:
            return [(r.id, list(r.filter.keys()), "ADDED_CALL" in r.info) for r in vcf]

    assert result() == [
        ("c1", ["PASS"], True),
        ("m1", ["replaced"], False),
        ("m2", ["PASS"], False),
        ("m3", ["PASS"], False),
        ("m4", ["PASS"], False),
    ]
    # above 1: no call replaces another
    assert result("--replace_min_prob", "2") == [(m, ["PASS"], False) for m in ("m1", "m2", "m3", "m4")]


def test_a_call_inside_a_passing_call_is_not_added(tmp_path):
    main = _write(
        tmp_path / "main.vcf",
        "chr1 1000 m1 A <DEL> 500 PASS SVTYPE=DEL;END=10000;SVLEN=-9000 GT 0/1",
    )
    calls = _write(
        tmp_path / "calls.vcf",
        # inside m1, more than 500 bp from both of its ends
        "chr1 4000 c1 A <DEL> 3000 PASS SVTYPE=DEL;END=4500;SVLEN=-500 GT 0/1",
        "chr1 40000 c2 A <DEL> 3000 PASS SVTYPE=DEL;END=40100;SVLEN=-100 GT 0/1",
    )
    out = str(tmp_path / "out.vcf.gz")
    add_calls.run(add_calls.parse_args(["--input_vcf", main, "--calls", calls, "--output_vcf", out, "--model", "none"]))
    with pysam.VariantFile(out) as vcf:
        assert [r.id for r in vcf] == ["m1", "c2"]


def test_contigs_of_added_calls_are_declared(tmp_path):
    main = _write(tmp_path / "main.vcf")
    calls_path = tmp_path / "calls.vcf"
    calls_path.write_text(
        "\n".join(
            [
                HEADER[0],
                "##contig=<ID=chr1,length=100000>",
                "##contig=<ID=chr2,length=50000>",
                *HEADER[2:],
                "\t".join("chr2 4000 c1 A <DEL> 3000 PASS SVTYPE=DEL;END=4100;SVLEN=-100 GT 0/1".split()),
            ]
        )
        + "\n"
    )
    out = str(tmp_path / "out.vcf.gz")
    add_calls.run(
        add_calls.parse_args(["--input_vcf", main, "--calls", str(calls_path), "--output_vcf", out, "--model", "none"])
    )
    with pysam.VariantFile(out) as vcf:
        assert vcf.header.contigs["chr2"].length == 50000
        assert [(r.chrom, r.id) for r in vcf] == [("chr2", "c1")]
