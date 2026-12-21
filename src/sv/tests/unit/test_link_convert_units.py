"""Unit tests of sv_link / sv_convert steps on small hand-made records."""

import tempfile

import pysam
import pytest
from ugbio_sv import convert, link
from ugbio_sv.breakpoints import BreakendRange, breakpoint_ranges

HEADER = [
    "##fileformat=VCFv4.2",
    *(f"##contig=<ID={c},length=100000>" for c in ("chr1", "chr2", "chrX", "HLA-DRB1*16:02:01")),
    *(
        f'##INFO=<ID={k},Number={n},Type={t},Description="x">'
        for k, n, t in (
            ("MATEID", ".", "String"),
            ("EVENT", "1", "String"),
            ("CIPOS", "2", "Integer"),
            ("IHOMPOS", "2", "Integer"),
            ("HOMLEN", ".", "Integer"),
            ("SVTYPE", "1", "String"),
            ("BEID", ".", "String"),
            ("BEIDL", ".", "String"),
            ("AS", "1", "Integer"),
            ("RAS", "1", "Integer"),
            ("CAS", "1", "Integer"),
        )
    ),
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
]


def _vcf(*records: str) -> tuple[pysam.VariantHeader, list[pysam.VariantRecord]]:
    """Header and records of a VCF with ``HEADER`` and the given records (columns separated by spaces)."""
    with tempfile.NamedTemporaryFile("w", suffix=".vcf") as handle:
        handle.write("\n".join([*HEADER, *("\t".join(r.split()) for r in records)]) + "\n")
        handle.flush()
        with pysam.VariantFile(handle.name) as vcf:
            return vcf.header, list(vcf)


def _be(name, start, end, strand="+", chrom="chr1"):
    return BreakendRange(name, 0, chrom, start, start, end, strand, None, "", 0, None)


def test_find_overlaps_hits_by_query_then_subject():
    """Hits of breakends within maxgap, on the same strand unless ignore_strand, sorted by subject index."""
    gr = [
        _be("a", 100, 101, "-"),
        _be("b", 105, 108, "-"),
        _be("c", 105, 120, "-"),
        _be("d", 105, 113, "-"),
        _be("e", 200, 210, "-"),
        _be("f", 104, 130, "+"),
    ]
    hits = link.find_overlaps(gr, gr, 5, ignore_strand=False)
    assert [s for q, s in hits if q == 0] == [0, 1, 2, 3]
    assert [s for q, s in hits if q == 5] == [5]
    hits = link.find_overlaps(gr, gr, 5, ignore_strand=True)
    assert [s for q, s in hits if q == 0] == [0, 1, 2, 3, 5]


def test_find_overlaps_maxgap():
    a, b = _be("a", 100, 100), _be("b", 106, 106)
    assert link.find_overlaps([a], [b], 5, ignore_strand=True) == [(0, 0)]
    assert link.find_overlaps([a], [b], 4, ignore_strand=True) == []


def test_joined_single_breakends_name_the_contig():
    """Two linked single breakends become one breakpoint; the joined ALT names the partner contig."""
    header, recs = _vcf(*(f"chrX {p} {i} A A. 500 PASS SVTYPE=BND" for p, i in ((1000, "a"), (1040, "b"))))
    link.Linker(header, recs, None)._join_linked_breakends(recs, {"a": "bebeins1", "b": "bebeins1"})
    assert [r.alts[0] for r in recs] == ["A.NNNNNNNNNNA.[chrX:1040[", "]chrX:1000]A.NNNNNNNNNNA."]
    assert [(r.info["MATEID"], r.info["EVENT"]) for r in recs] == [(("b",), "bebeins1"), (("a",), "bebeins1")]


def test_edit_distance_and_cigar_width():
    assert link.edit_distance("ACGT", "ACGT") == 0
    assert link.edit_distance("ACGT", "AGT") == 1
    assert link.edit_distance("ACGT", "TGCA") == 4
    assert link.edit_distance("", "ACG") == 3
    assert link.support_cigar_width("5S10M2D3I4M1X") == 17
    assert link.support_cigar_width("20M1X3N1X") == 22


def test_top1_keeps_ties_and_order():
    rows = [(0, 1, 5.0), (0, 2, 7.0), (1, 3, 2.0), (0, 4, 7.0)]
    assert link._top1(rows, 0, 2) == [(0, 2, 7.0), (1, 3, 2.0), (0, 4, 7.0)]


def test_align_single_breakend_shifts_cipos_not_pos():
    """A single breakend gets CIPOS/IHOMPOS shifted but keeps POS; with no CIPOS, IHOMPOS is dropped."""
    header, (shifted, no_ci) = _vcf(
        "chr1 1000 s1 A A. 100 PASS CIPOS=-2,4;IHOMPOS=-2,4;SVTYPE=BND",
        "chr1 2000 s2 A A. 100 PASS IHOMPOS=-1,1;SVTYPE=BND",
    )
    link.Linker(header, [shifted, no_ci], None).align_breakpoints()
    assert shifted.pos == 1000
    assert shifted.info["CIPOS"] == (-3, 3)
    assert shifted.info["IHOMPOS"] == (-3, 3)
    assert "IHOMPOS" not in no_ci.info


def test_align_breakpoint_moves_both_sides_to_the_centre():
    header, (o, h) = _vcf(
        "chr1 1000 bo A A[chr1:5000[ 100 PASS CIPOS=0,4;MATEID=bh;SVTYPE=BND",
        "chr1 5000 bh A ]chr1:1000]A 100 PASS CIPOS=0,4;MATEID=bo;SVTYPE=BND",
    )
    link.Linker(header, [o, h], None).align_breakpoints()
    assert (o.pos, o.alts[0], o.info["CIPOS"]) == (1002, "N[chr1:5002[", (-2, 2))
    assert (h.pos, h.alts[0], h.info["CIPOS"]) == (5002, "]chr1:1002]N", (-2, 2))


def test_breakpoint_ranges_insseq_and_svlen():
    """StructuralVariantAnnotation 1.28: insSeq drops one base of each side (REF length taken as 1)."""
    _, recs = _vcf(
        "chr1 1000 bo A ACGT[chr1:1100[ 100 PASS MATEID=bh;SVTYPE=BND",
        "chr1 1100 bh A ]chr1:1000]TGCA 100 PASS MATEID=bo;SVTYPE=BND",
    )
    bps = {b.name: b for b in breakpoint_ranges(recs)}
    assert bps["bo"].ins_seq == "CGT"
    assert bps["bh"].ins_seq == "TGC"
    assert bps["bo"].sv_len == -(1100 - 1000 - 1) + 3
    assert (bps["bo"].strand, bps["bh"].strand) == ("+", "-")


def test_convert_insertion_alt():
    assert convert._insertion("ACGTNNNNNNNNNNTTGG[chr23:1100[") == ("<INS>", "ACGT", "TTGG")


def test_convert_genotype_from_af():
    afs = [(0.05,), (0.1,), (0.79,), (0.8,), None]
    assert [convert._genotype(v) for v in afs] == [(0, 0), (0, 1), (0, 1), (1, 1), (None,)]


def test_convert_left_breakend_selection_alternates_on_equal_positions():
    _, recs = _vcf(
        *(
            f"chr1 {p} {i} A A[chr1:1[ 1 PASS MATEID={m}"
            for p, i, m in ((100, "a", "b"), (200, "b", "a"), (300, "c", "d"), (300, "d", "c"), (400, "e", "x"))
        )
    )
    dropped = convert._select_left_breakends(recs, ["DEL"] * 5)
    assert dropped == {1, 3}
    assert [("MATEID" in r.info) for r in recs] == [False, True, False, True, False]


def test_assembly_links_join_breakpoints_not_single_breakends():
    """A shared assembly links two breakpoints, but not a breakpoint and a single breakend (that link is
    dropped as a self link)."""
    header, recs = _vcf(
        "chr1 1000 ao A A[chr1:2000[ 500 PASS MATEID=ah;BEID=X1,X2;BEIDL=1,2;AS=1;RAS=0;CAS=0",
        "chr1 2000 ah A ]chr1:1000]A 500 PASS MATEID=ao;AS=1;RAS=0;CAS=0",
        "chr1 3000 s A A. 2000 PASS BEID=X1;BEIDL=1;AS=1;RAS=1;CAS=0",
        "chr1 5000 bo A A[chr1:6000[ 500 PASS MATEID=bh;BEID=X2;BEIDL=2;AS=1;RAS=0;CAS=0",
        "chr1 6000 bh A ]chr1:5000]A 500 PASS MATEID=bo;AS=1;RAS=0;CAS=0",
    )
    rows = link.Linker(header, recs, None, 300).assembly_links()
    assert [(r.source, r.linked_by) for r in rows] == [("ao", "X2/2"), ("bo", "X2/2")]


def test_linked_insertion_takes_its_own_summed_qual():
    """Each side of a linked insertion gets the summed QUAL of its own insertion, also after a row without one."""
    header, recs = _vcf(*(f"chr1 {p} {i} A A. 100 PASS ." for p, i in ((100, "x"), (200, "a"), (300, "b"))))
    linker = link.Linker(header, recs, None, 300)
    events = [
        (link.LinkRow("x", "bpbeins1"), 0),
        (link.LinkRow("a", "bebeins1"), 700.0),
        (link.LinkRow("b", "bebeins1"), 700.0),
    ]
    linker._insertion_qual_and_filters(events)
    assert [r.qual for r in recs] == [100, 700, 700]


@pytest.mark.parametrize(
    ("side_filters", "expected"),
    [((["imprecise"], []), []), ((["imprecise"], ["qual"]), ["imprecise", "qual"]), ((["af"], ["af"]), ["af"])],
)
def test_linked_insertion_passes_when_either_side_passes(side_filters, expected):
    """A linked insertion passes when either side passes; otherwise both sides get the union of their filters."""
    header, recs = _vcf("chr1 200 a A A. 100 PASS .", "chr1 300 b A A. 100 PASS .")
    linker = link.Linker(header, recs, None, 300)
    linker.filters = {"a": side_filters[0], "b": side_filters[1]}
    linker._insertion_qual_and_filters([(link.LinkRow("a", "bebeins1"), 200.0), (link.LinkRow("b", "bebeins1"), 200.0)])
    assert linker.filters == {"a": expected, "b": expected}


def test_single_breakends_linked_across_chromosomes_are_joined():
    """Single breakends linked across chromosomes are joined, with the contig names in the ALT."""
    header, recs = _vcf("chr1 1000 a A A. 500 PASS SVTYPE=BND", "chr2 2000 b A A. 500 PASS SVTYPE=BND")
    link.Linker(header, recs, None)._join_linked_breakends(recs, {"a": "bebeins1", "b": "bebeins1"})
    assert [r.alts[0] for r in recs] == ["A.NNNNNNNNNNA.[chr2:2000[", "]chr1:1000]A.NNNNNNNNNNA."]


def test_align_breakpoint_with_colon_in_partner_contig():
    """HLA contig names contain ':'; the partner position is the digits after the last ':'."""
    header, (o, h) = _vcf(
        "chr1 1000 bo A A[HLA-DRB1*16:02:01:5000[ 100 PASS CIPOS=0,4;MATEID=bh;SVTYPE=BND",
        "HLA-DRB1*16:02:01 5000 bh A ]chr1:1000]A 100 PASS CIPOS=0,4;MATEID=bo;SVTYPE=BND",
    )
    link.Linker(header, [o, h], None).align_breakpoints()
    assert (o.pos, o.alts[0]) == (1002, "N[HLA-DRB1*16:02:01:5002[")
    assert (h.pos, h.alts[0]) == (5002, "]chr1:1002]N")


@pytest.mark.parametrize("alt", ["ACGTAC[chr1:1001[", "ACGTAC[chrUn_KI270742v1:1001[", "]HLA-A*01:01:01:1001]ACGTAC"])
def test_convert_insertion_alt_drops_any_partner_location(alt):
    assert convert._insertion(alt)[0] == "ACGTAC"
