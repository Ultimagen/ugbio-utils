"""sv_link and sv_convert write what link_breakpoints.R and convert_vcf_format.R write.

Fixture (``resources/sv_link_fixture``, built by ``make_fixture.py`` there): 841 sv_annotate records of the HG002 SE
sample around linked calls of every type (asm, bebeins, bpbeins, dsb, eqv) on chr21, chrX and chrY, moved onto mini
contigs (``fixture_ref.fa``). ``r_linked.vcf.gz`` is ``link_breakpoints.R --min_qual 300`` on it and
``r_converted.vcf.gz`` is ``convert_vcf_format.R`` on ``r_linked.vcf.gz``, both from the gridss image (R 4.5,
VariantAnnotation 1.58, StructuralVariantAnnotation 1.28).
"""

import gzip
import re
import shutil
from pathlib import Path

import pysam
import pytest
from ugbio_sv import convert, link

RES = Path(__file__).parent.parent / "resources" / "sv_link_fixture"


def _lines(path: Path) -> tuple[list[str], list[str]]:
    with gzip.open(path, "rt") as handle:
        lines = [line.rstrip("\n") for line in handle]
    header = [line for line in lines if line.startswith("#") and not line.startswith("##fileDate")]
    return header, [line for line in lines if not line.startswith("#")]


@pytest.fixture
def reference(tmp_path):
    ref = tmp_path / "ref.fa"
    shutil.copy(RES / "fixture_ref.fa", ref)
    pysam.faidx(str(ref))
    return ref


def _fix_joined_alt(record: str) -> str:
    """R golden -> sv_link output: the joined ALT of two linked single breakends names the contig (fixed R quirk:
    R writes chr23 for chrX and chrY)."""
    cols = record.split("\t")
    if "NNNNNNNNNN" in cols[4]:
        cols[4] = re.sub(r"([\[\]])chr\d+:", lambda m: f"{m.group(1)}{cols[0]}:", cols[4])
    return "\t".join(cols)


def test_sv_link_matches_r(tmp_path, reference):
    out = tmp_path / "linked.vcf"
    link.main(
        [
            "--input",
            str(RES / "fixture.ann.vcf.gz"),
            "--fulloutput",
            str(out),
            "--ref",
            str(reference),
            "--min_qual",
            "300",
        ]
    )
    header, records = _lines(Path(f"{out}.bgz"))
    r_header, r_records = _lines(RES / "r_linked.vcf.gz")
    assert len(records) == len(r_records) == 841
    assert records == [_fix_joined_alt(r) for r in r_records]
    assert sum(r != _fix_joined_alt(r) for r in r_records) > 0
    assert header == r_header
    assert Path(f"{out}.bgz.tbi").exists()


def test_sv_link_fixture_covers_link_types_and_quirks():
    _, r_records = _lines(RES / "r_linked.vcf.gz")
    kinds = set()
    for record in r_records:
        m = re.search(r"(?:^|;)LOCAL_LINKED_BY=([^;\t]+)", record.split("\t")[7])
        for lb in m.group(1).split(",") if m else []:
            kinds.add("asm" if "/" in lb else re.sub(r"\d+$", "", lb))
    assert kinds == {"asm", "bebeins", "bpbeins", "dsb", "eqv"}
    # joined single breakends; R writes chrX and chrY as "chr23" (fixed in sv_link, see _fix_joined_alt)
    joined = [r.split("\t") for r in r_records if "NNNNNNNNNN" in r.split("\t")[4]]
    assert {r[0] for r in joined} == {"chr21", "chrX", "chrY"}
    assert all("chr23:" in r[4] for r in joined if r[0] in ("chrX", "chrY"))


def test_sv_convert_matches_r(tmp_path, reference):
    out = tmp_path / "converted.vcf"
    convert.main(["--input_vcf", str(RES / "r_linked.vcf.gz"), "--output_vcf", str(out), "--reference", str(reference)])
    header, records = _lines(Path(f"{out}.bgz"))
    r_header, r_records = _lines(RES / "r_converted.vcf.gz")
    assert len(records) == len(r_records) == 203
    assert records == r_records
    assert header == r_header
