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
