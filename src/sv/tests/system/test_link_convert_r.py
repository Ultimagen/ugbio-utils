"""sv_link and sv_convert write the records and values link_breakpoints.R and convert_vcf_format.R write.

Both outputs are read with pysam and compared by value. R also writes an empty ``LOCAL_LINKED_BY=`` /
``REMOTE_LINKED_BY=`` (sv_link leaves them out), an INS END equal to POS (pysam leaves it out) and a FILTER twice
when two steps set it (``imprecise``; pysam keeps one), and PASS with other filters (``imprecise;PASS``; sv_link
drops PASS).

Fixture (``resources/sv_link_fixture``, built by ``make_fixture.py`` there): 841 sv_annotate records of the HG002 SE
sample around linked calls of every type (asm, bebeins, bpbeins, dsb, eqv) on chr21, chrX and chrY, moved onto mini
contigs (``fixture_ref.fa``). ``r_linked.vcf.gz`` is ``link_breakpoints.R --min_qual 300`` on it and
``r_converted.vcf.gz`` is ``convert_vcf_format.R`` on ``r_linked.vcf.gz``; ``r_linked_default.vcf.gz`` is
``link_breakpoints.R`` with its default min_qual (350).

GRIPSS fixture (``resources/sv_convert_gripss_fixture``, built by ``make_fixture.py`` there): the 156 records of a
chr9 tumor/normal GRIPSS VCF on mini contigs; ``r_converted.vcf.gz`` is ``convert_vcf_format.R`` on it.

All goldens are from the gridss image (R 4.5, VariantAnnotation 1.58, StructuralVariantAnnotation 1.28).
"""

import re
import shutil
from pathlib import Path

import pysam
import pytest
from ugbio_sv import convert, link

RES = Path(__file__).parent.parent / "resources" / "sv_link_fixture"
GRIPSS = Path(__file__).parent.parent / "resources" / "sv_convert_gripss_fixture"


# FILTER lines link_breakpoints.R declares but never writes on the germline path; sv_link leaves them out
R_ONLY_FILTERS = re.compile(
    r"##FILTER=<ID=(PON|homlen|ihomlen|largeNoRP|smallNoSR|small\.del\.ligation\.fp|small\.inv\.hom\.fp|"
    r"small\.replacement\.fp|normalSupport|SRNormalSupport|normalCoverage|NoAssembledRP|minRead|noAssembly),"
)


def _values(rec: pysam.VariantRecord) -> tuple:
    info = {k: v for k, v in rec.info.items() if v not in ("", ())}  # R writes empty strings as KEY=
    samples = [dict(s.items()) for s in rec.samples.values()]
    filters = [f for f in dict.fromkeys(rec.filter.keys()) if f != "PASS"] or ["PASS"]
    return rec.chrom, rec.pos, rec.id, rec.ref, rec.alts, rec.qual, filters, rec.stop, info, samples


def _read(path: Path) -> tuple[list[str], list[tuple]]:
    """Header lines (sorted) and record values."""
    with pysam.VariantFile(str(path)) as vcf:
        header = sorted(
            line
            for line in str(vcf.header).splitlines()
            if not line.startswith("##fileDate") and not R_ONLY_FILTERS.match(line)
        )
        return header, [_values(rec) for rec in vcf]


def _indexed(src: Path, tmp_path: Path) -> Path:
    ref = tmp_path / f"{src.parent.name}.fa"
    shutil.copy(src, ref)
    pysam.faidx(str(ref))
    return ref


@pytest.fixture
def reference(tmp_path):
    return _indexed(RES / "fixture_ref.fa", tmp_path)


def _fix_joined_alt(record: tuple) -> tuple:
    """R golden -> sv_link output: the joined ALT of two linked single breakends names the contig (fixed R quirk:
    R writes chr23 for chrX and chrY)."""
    chrom, alt = record[0], record[4][0]
    if "NNNNNNNNNN" not in alt:
        return record
    alt = re.sub(r"([\[\]])chr\d+:", lambda m: f"{m.group(1)}{chrom}:", alt)
    return (*record[:4], (alt,), *record[5:])


@pytest.mark.parametrize(
    ("min_qual", "golden", "n_pass"),
    [(["--min_qual", "300"], "r_linked.vcf.gz", 236), ([], "r_linked_default.vcf.gz", 204)],
)
def test_sv_link_matches_r(tmp_path, reference, min_qual, golden, n_pass):
    out = tmp_path / "linked.vcf.gz"
    link.main(
        ["--input", str(RES / "fixture.ann.vcf.gz"), "--fulloutput", str(out), "--ref", str(reference), *min_qual]
    )
    header, records = _read(out)
    r_header, r_records = _read(RES / golden)
    assert len(records) == len(r_records) == 841
    assert sum(r[6] == ["PASS"] for r in r_records) == n_pass
    assert records == [_fix_joined_alt(r) for r in r_records]
    assert sum(r != _fix_joined_alt(r) for r in r_records) > 0
    assert header == r_header
    assert Path(f"{out}.tbi").exists()


def test_sv_link_fixture_covers_link_types_and_quirks():
    """Guards the fixture (not the code): the R golden has every link type and the joined-ALT quirk."""
    _, r_records = _read(RES / "r_linked.vcf.gz")
    kinds = set()
    for record in r_records:
        for lb in record[8].get("LOCAL_LINKED_BY", ()):
            kinds.add("asm" if "/" in lb else re.sub(r"\d+$", "", lb))
    assert kinds == {"asm", "bebeins", "bpbeins", "dsb", "eqv"}
    # joined single breakends; R writes chrX and chrY as "chr23" (fixed in sv_link, see _fix_joined_alt)
    joined = [r for r in r_records if "NNNNNNNNNN" in r[4][0]]
    assert {r[0] for r in joined} == {"chr21", "chrX", "chrY"}
    assert all("chr23:" in r[4][0] for r in joined if r[0] in ("chrX", "chrY"))


def test_sv_convert_matches_r(tmp_path, reference):
    out = tmp_path / "converted.vcf.gz"
    convert.main(["--input_vcf", str(RES / "r_linked.vcf.gz"), "--output_vcf", str(out), "--reference", str(reference)])
    header, records = _read(out)
    r_header, r_records = _read(RES / "r_converted.vcf.gz")
    assert len(records) == len(r_records) == 203
    assert records == r_records
    assert header == r_header


def test_sv_convert_gripss_matches_r(tmp_path):
    out = tmp_path / "converted.vcf.gz"
    reference = _indexed(GRIPSS / "fixture_ref.fa", tmp_path)
    convert.main(
        ["--input_vcf", str(GRIPSS / "fixture.gripss.vcf.gz"), "--output_vcf", str(out), "--reference", str(reference)]
    )
    header, records = _read(out)
    r_header, r_records = _read(GRIPSS / "r_converted.vcf.gz")
    assert len(records) == len(r_records) == 11
    assert {r[8]["SVTYPE"] for r in r_records} == {"DEL", "DUP", "INS"}
    assert any(len(r[3]) > 1 for r in r_records)  # short DEL: REF from the reference
    assert records == r_records
    assert header == r_header
