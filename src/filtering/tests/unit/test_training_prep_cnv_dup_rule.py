import pysam
import pytest
from ugbio_filtering import training_prep_cnv_pipeline as tp


def test_insertion_inside_a_duplication_matches():
    # 1 kb duplication at 10,000; a 600 bp insertion in the middle of it
    matched = tp.match_dups_inside([("d", "chr1", 10_000, 1000)], {"chr1": [(10_500, 600)]})
    assert matched == {"d": ("chr1", 10_500)}


@pytest.mark.parametrize(
    "insertion, matches",
    [
        ((9_500, 600), True),  # DUP_SLACK before the start
        ((9_499, 600), False),
        ((11_499, 600), True),  # DUP_SLACK after the last base (10,999)
        ((11_500, 600), False),
        ((10_500, 500), True),  # half the duplication length
        ((10_500, 499), False),
        ((10_500, 50_000), True),  # no upper size bound
    ],
)
def test_window_and_size_bounds(insertion, matches):
    matched = tp.match_dups_inside([("d", "chr1", 10_000, 1000)], {"chr1": [insertion]})
    assert bool(matched) == matches


def test_records_at_the_same_position_match_separately():
    # two haplotype records at one position: each can label one duplication
    dups = [("a", "chr1", 10_000, 1000), ("b", "chr1", 10_200, 1000)]
    matched = tp.match_dups_inside(dups, {"chr1": [(10_500, 600), (10_500, 1200)]})
    assert matched == {"a": ("chr1", 10_500), "b": ("chr1", 10_500)}


def test_one_to_one_closest_first():
    # two overlapping duplications, a (10,000-11,000) and b (10,100-10,800); 10,900 is inside a only
    dups = [("a", "chr1", 10_000, 1000), ("b", "chr1", 10_100, 700)]
    assert tp.match_dups_inside(dups, {"chr1": [(10_900, 600)]}) == {"a": ("chr1", 10_900)}
    # with two insertions, each call gets one: b takes the one 101 bp past its last base
    matched = tp.match_dups_inside(dups, {"chr1": [(10_400, 600), (10_900, 600)]})
    assert matched == {"a": ("chr1", 10_400), "b": ("chr1", 10_900)}


def test_other_chromosome_does_not_match():
    assert tp.match_dups_inside([("d", "chr2", 10_000, 1000)], {"chr1": [(10_500, 600)]}) == {}


def test_read_insertions(tmp_path):
    h = pysam.VariantHeader()
    h.contigs.add("chr1", length=100_000)
    h.info.add("SVTYPE", "1", "String", "")
    h.info.add("SVLEN", "1", "Integer", "")
    path = str(tmp_path / "truth.vcf.gz")
    with pysam.VariantFile(path, "wz", header=h) as out:
        for pos, alleles, info in (
            (1000, ("A", "A" + "C" * 300), {}),  # sequence insertion, 300 bp
            (2000, ("A", "A" + "C" * 20), {}),  # too short
            (3000, ("A" * 400, "A"), {}),  # deletion
            (4000, ("A", "<INS>"), {"SVTYPE": "INS", "SVLEN": 800}),  # symbolic insertion
            (5000, ("A", "<DUP>"), {"SVTYPE": "DUP", "SVLEN": 800}),  # not an insertion
        ):
            r = out.new_record(contig="chr1", start=pos - 1, alleles=alleles)
            for k, v in info.items():
                r.info[k] = v
            if alleles[1] == "<INS>" or alleles[1] == "<DUP>":
                r.stop = pos
            out.write(r)
    assert tp.read_insertions(path) == {"chr1": [(1000, 300), (4000, 800)]}
