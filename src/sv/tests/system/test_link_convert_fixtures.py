"""sv_link and sv_convert on small fixtures of real calls.

Fixture (``resources/sv_link_fixture``, built by ``make_fixture.py`` there): 841 sv_annotate records of the HG002 SE
sample around linked calls of every type (asm, bebeins, bpbeins, dsb, eqv) on chr21, chrX and chrY, moved onto mini
contigs (``fixture_ref.fa``). ``expected_linked.vcf.gz`` is ``sv_link --min_qual 300`` on it and
``expected_linked_default.vcf.gz`` is ``sv_link`` with the default min_qual (350).

sv_convert is compared with GRIDSS convert_vcf_format.R (gridss image: R 4.5, VariantAnnotation 1.58,
StructuralVariantAnnotation 1.28): ``r_converted.vcf.gz`` is the R script on ``r_linked.vcf.gz`` (the output of
link_breakpoints.R on the fixture). GRIPSS fixture (``resources/sv_convert_gripss_fixture``): the 156 records of a
chr9 tumor/normal GRIPSS VCF on mini contigs; ``r_converted.vcf.gz`` is convert_vcf_format.R on it.

Both outputs are read with pysam and compared by value. R also writes an empty ``LOCAL_LINKED_BY=`` /
``REMOTE_LINKED_BY=`` and an INS END equal to POS (pysam leaves both out).
"""

import re
import shutil
from pathlib import Path

import pysam
import pytest
from ugbio_sv import convert, link
from ugbio_sv.breakpoints import breakpoint_breakends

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
    return rec.chrom, rec.pos, rec.id, rec.ref, rec.alts, rec.qual, list(rec.filter.keys()), rec.stop, info, samples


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


@pytest.mark.parametrize(
    ("min_qual", "golden", "n_pass"),
    [(["--min_qual", "300"], "expected_linked.vcf.gz", 236), ([], "expected_linked_default.vcf.gz", 204)],
)
def test_sv_link_fixture(tmp_path, reference, min_qual, golden, n_pass):
    out = tmp_path / "linked.vcf.gz"
    link.main(
        ["--input", str(RES / "fixture.ann.vcf.gz"), "--fulloutput", str(out), "--ref", str(reference), *min_qual]
    )
    header, records = _read(out)
    expected_header, expected = _read(RES / golden)
    assert len(records) == len(expected) == 841
    assert sum(r[6] == ["PASS"] for r in records) == n_pass
    assert records == expected
    assert header == expected_header
    assert Path(f"{out}.tbi").exists()


def test_sv_link_fixture_covers_link_types():
    """Guards the fixture (not the code): it has every link type and joined single breakends on every contig."""
    _, records = _read(RES / "expected_linked.vcf.gz")
    kinds = set()
    for record in records:
        for lb in record[8].get("LOCAL_LINKED_BY", ()):
            kinds.add("asm" if "/" in lb else re.sub(r"\d+$", "", lb))
    assert kinds == {"asm", "bebeins", "bpbeins", "dsb", "eqv"}
    joined = [r for r in records if "NNNNNNNNNN" in r[4][0]]
    assert {r[0] for r in joined} == {"chr21", "chrX", "chrY"}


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


@pytest.mark.parametrize("max_gap", [None, 0, 100, 10**9])
def test_sv_link_refpair_max_gap(tmp_path, reference, max_gap):
    """TAF counts REFPAIR for a DEL/DUP of at least --refpair_max_gap (default 1000) and for every other breakpoint."""
    annotated, out = tmp_path / "annotated.vcf", tmp_path / "linked.vcf"
    refpair = 10
    with (
        pysam.VariantFile(str(RES / "fixture.ann.vcf.gz")) as vcf,
        pysam.VariantFile(str(annotated), "w", header=vcf.header) as edited,
    ):
        for rec in vcf:  # the fixture is single-end: REFPAIR is 0
            rec.samples[0]["REFPAIR"] = refpair
            edited.write(rec)
    option = [] if max_gap is None else ["--refpair_max_gap", str(max_gap)]
    link.main(["--input", str(annotated), "--fulloutput", str(out), "--ref", str(reference), *option])
    limit = 1000 if max_gap is None else max_gap
    with pysam.VariantFile(str(out)) as vcf:
        assert f"shorter than {limit} bp" in vcf.header.info["TAF"].description
        breakpoints = {b.name: b for b in breakpoint_breakends(list(vcf))}
    n_short = 0
    with pysam.VariantFile(str(out)) as vcf:
        for rec in vcf:
            b = breakpoints.get(rec.id)
            if b is None or "NNNN" in rec.alts[0]:  # joined insertions keep the TAF of their single breakends
                continue
            p = breakpoints[b.partner]
            short = b.chrom == p.chrom and b.strand != p.strand and abs(b.start - p.start) < limit
            n_short += short
            sample = rec.samples[0]
            depth = sample["VF"] + sample["REF"] + (0 if short else refpair)
            assert rec.info["TAF"][0] == pytest.approx(sample["VF"] / depth if depth else 0, abs=1e-4)
    assert (n_short > 0) == (limit > 0)
