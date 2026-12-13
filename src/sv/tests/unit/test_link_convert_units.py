"""Unit tests of the R behaviour sv_link / sv_convert reproduce. Expected values were checked in R (gridss image)."""

import pytest
from ugbio_sv import convert, link
from ugbio_sv.breakpoints import BreakendRange, breakpoint_ranges
from ugbio_sv.vcf_text import Header, Record


def _be(name, start, end, strand="+", chrom="chr1"):
    return BreakendRange(name, 0, chrom, start, start, end, strand, None, "", 0, None, 0)


def test_find_overlaps_hit_order_is_nclist_order():
    """R: for one query, hits come by subject start, then end descending (not by subject index)."""
    gr = [
        _be("a", 100, 101, "-"),
        _be("b", 105, 108, "-"),
        _be("c", 105, 120, "-"),
        _be("d", 105, 113, "-"),
        _be("e", 200, 210, "-"),
        _be("f", 104, 130, "+"),
    ]
    hits = link.find_overlaps(gr, gr, 5, ignore_strand=False)
    assert [s for q, s in hits if q == 0] == [0, 2, 3, 1]
    assert [s for q, s in hits if q == 5] == [5]
    hits = link.find_overlaps(gr, gr, 5, ignore_strand=True)
    assert [s for q, s in hits if q == 0] == [0, 5, 2, 3, 1]


def test_find_overlaps_maxgap():
    a, b = _be("a", 100, 100), _be("b", 106, 106)
    assert link.find_overlaps([a], [b], 5, ignore_strand=True) == [(0, 0)]
    assert link.find_overlaps([a], [b], 4, ignore_strand=True) == []


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (0.009375, 0.00938),
        (3 / 320, 0.00938),
        (0.123455, 0.12345),
        (0.5, 0.5),
        (0.0, 0.0),
        (-0.009375, -0.00938),
        (2 / 3, 0.66667),
    ],
)
def test_r_round(x, expected):
    """R >= 4.0 round(x, 5); Python round(0.009375, 5) gives 0.00937."""
    assert link.r_round(x, 5) == expected


def test_joined_single_breakends_name_the_contig():
    """Fixed R quirk: R writes chr23 for chrX, chrY and chrM in the joined ALT; the contig name is written."""
    recs = [_rec(f"chrX {p} {i} A A. 500 PASS SVTYPE=BND") for p, i in ((1000, "a"), (1040, "b"))]
    header = Header.from_lines([*HEADER.lines, '##INFO=<ID=EVENT,Number=1,Type=String,Description="x">'], "#CHROM")
    link.Linker(header, recs, None)._join_linked_breakends(recs, {"a": "bebeins1", "b": "bebeins1"})  # noqa: SLF001
    assert [r.alt for r in recs] == ["A.NNNNNNNNNNA.[chrX:1040[", "]chrX:1000]A.NNNNNNNNNNA."]
    assert [(r.info["MATEID"], r.info["EVENT"]) for r in recs] == [("b", "bebeins1"), ("a", "bebeins1")]


def test_edit_distance_and_cigar_width():
    assert link.edit_distance("ACGT", "ACGT") == 0
    assert link.edit_distance("ACGT", "AGT") == 1
    assert link.edit_distance("ACGT", "TGCA") == 4  # noqa: PLR2004
    assert link.edit_distance("", "ACG") == 3  # noqa: PLR2004
    assert link.cigar_reference_width("5S10M2D3I4M1X") == 17  # noqa: PLR2004
    assert link.reverse_complement("ACGTN") == "NACGT"


def test_top1_keeps_ties_and_order():
    rows = [(0, 1, 5.0), (0, 2, 7.0), (1, 3, 2.0), (0, 4, 7.0)]
    assert link._top1(rows, 0, 2) == [(0, 2, 7.0), (1, 3, 2.0), (0, 4, 7.0)]  # noqa: SLF001


HEADER = Header.from_lines(
    [
        "##fileformat=VCFv4.2",
        "##contig=<ID=chr1,length=100000>",
        '##INFO=<ID=MATEID,Number=.,Type=String,Description="x">',
        '##INFO=<ID=CIPOS,Number=2,Type=Integer,Description="x">',
        '##INFO=<ID=IHOMPOS,Number=2,Type=Integer,Description="x">',
        '##INFO=<ID=HOMLEN,Number=.,Type=Integer,Description="x">',
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="x">',
    ],
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
)


def _rec(text):
    return Record.parse("\t".join(text.split()))


def test_align_single_breakend_shifts_cipos_not_pos():
    """R quirk: a single breakend gets CIPOS/IHOMPOS shifted but keeps POS; with no CIPOS, IHOMPOS is dropped."""
    shifted = _rec("chr1 1000 s1 A A. 100 PASS CIPOS=-2,4;IHOMPOS=-2,4;SVTYPE=BND")
    no_ci = _rec("chr1 2000 s2 A A. 100 PASS IHOMPOS=-1,1;SVTYPE=BND")
    linker = link.Linker(HEADER, [shifted, no_ci], None)
    linker.align_breakpoints()
    assert shifted.pos == 1000  # noqa: PLR2004
    assert shifted.info["CIPOS"] == "-3,3"
    assert shifted.info["IHOMPOS"] == "-3,3"
    assert "IHOMPOS" not in no_ci.info


def test_align_breakpoint_moves_both_sides_to_the_centre():
    o = _rec("chr1 1000 bo A A[chr1:5000[ 100 PASS CIPOS=0,4;MATEID=bh;SVTYPE=BND")
    h = _rec("chr1 5000 bh A ]chr1:1000]A 100 PASS CIPOS=0,4;MATEID=bo;SVTYPE=BND")
    link.Linker(HEADER, [o, h], None).align_breakpoints()
    assert (o.pos, o.alt, o.info["CIPOS"]) == (1002, "N[chr1:5002[", "-2,2")
    assert (h.pos, h.alt, h.info["CIPOS"]) == (5002, "]chr1:1002]N", "-2,2")


def test_breakpoint_ranges_insseq_and_svlen():
    """StructuralVariantAnnotation 1.28: insSeq drops one base of each side (REF length taken as 1)."""
    o = _rec("chr1 1000 bo A ACGT[chr1:1100[ 100 PASS MATEID=bh;SVTYPE=BND")
    h = _rec("chr1 1100 bh A ]chr1:1000]TGCA 100 PASS MATEID=bo;SVTYPE=BND")
    bps = {b.name: b for b in breakpoint_ranges(HEADER, [o, h])}
    assert bps["bo"].ins_seq == "CGT"
    assert bps["bh"].ins_seq == "TGC"
    assert bps["bo"].sv_len == -(1100 - 1000 - 1) + 3
    assert (bps["bo"].strand, bps["bh"].strand) == ("+", "-")


def test_convert_insertion_alt():
    rec = _rec("chr1 1000 a A ACGTNNNNNNNNNNTTGG[chr23:1100[ 1 PASS SVTYPE=BND")
    assert convert._insertion(rec) == ("<INS>", "ACGT", "TTGG")  # noqa: SLF001
    rec = _rec("chr1 1000 a A ACGTAC[chr1:1001[ 1 PASS SVTYPE=BND")
    assert convert._insertion(rec) == ("ACGTAC", None, None)  # noqa: SLF001


def test_convert_genotype_from_af():
    assert [convert._genotype(v) for v in ("0.05", "0.1", "0.79", "0.8", ".")] == [  # noqa: SLF001
        "0/0",
        "0/1",
        "0/1",
        "1/1",
        ".",
    ]


def test_convert_left_breakend_selection_alternates_on_equal_positions():
    recs = [
        _rec(f"chr1 {p} {i} A A[chr1:1[ 1 PASS MATEID={m}")
        for p, i, m in ((100, "a", "b"), (200, "b", "a"), (300, "c", "d"), (300, "d", "c"), (400, "e", "x"))
    ]
    dropped = convert._select_left_breakends(recs, ["DEL"] * 5)  # noqa: SLF001
    assert dropped == {1, 3}
    assert [("MATEID" in r.info) for r in recs] == [False, True, False, True, False]


ASM_HEADER = Header.from_lines(
    [
        "##fileformat=VCFv4.2",
        "##contig=<ID=chr1,length=100000>",
        *(
            f'##INFO=<ID={k},Number={n},Type={t},Description="x">'
            for k, n, t in (
                ("MATEID", ".", "String"),
                ("BEID", ".", "String"),
                ("BEIDL", ".", "String"),
                ("AS", "1", "Integer"),
                ("RAS", "1", "Integer"),
                ("CAS", "1", "Integer"),
            )
        ),
    ],
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
)


def test_assembly_self_link_quirk_drops_breakpoint_to_single_breakend_links():
    """R quirk (exclude_self_links): a shared assembly between a breakpoint and a single breakend is removed;
    one between two breakpoints is kept. Not seen in SE/PE WGS; logic as in libgridss.R."""
    recs = [
        _rec("chr1 1000 ao A A[chr1:2000[ 500 PASS MATEID=ah;BEID=X1,X2;BEIDL=1,2;AS=1;RAS=0;CAS=0"),
        _rec("chr1 2000 ah A ]chr1:1000]A 500 PASS MATEID=ao;AS=1;RAS=0;CAS=0"),
        _rec("chr1 3000 s A A. 2000 PASS BEID=X1;BEIDL=1;AS=1;RAS=1;CAS=0"),
        _rec("chr1 5000 bo A A[chr1:6000[ 500 PASS MATEID=bh;BEID=X2;BEIDL=2;AS=1;RAS=0;CAS=0"),
        _rec("chr1 6000 bh A ]chr1:5000]A 500 PASS MATEID=bo;AS=1;RAS=0;CAS=0"),
    ]
    rows = link.Linker(ASM_HEADER, recs, None, 300).assembly_links()
    assert [(r.source, r.linked_by) for r in rows] == [("ao", "X2/2"), ("bo", "X2/2")]


def test_sum_qual_index_quirk():
    """R quirk: QUAL of a linked insertion is read at its index among the sum_qual != 0 rows, but from all rows.

    In sv_link the bebeins rows (sum_qual != 0) come first, so the indices agree; here a sum_qual = 0 row comes first.
    """
    recs = [_rec(f"chr1 {p} {i} A A. 100 PASS .") for p, i in ((100, "x"), (200, "a"), (300, "b"))]
    linker = link.Linker(HEADER, recs, None, 300)
    events = [
        (link.LinkRow("x", "bpbeins1"), 0),
        (link.LinkRow("a", "bebeins1"), 700.0),
        (link.LinkRow("b", "bebeins1"), 700.0),
    ]
    linker._insertion_qual_and_filters(recs, events)  # noqa: SLF001
    assert [r.qual for r in recs] == ["100", "0", "700"]


def test_single_breakends_linked_across_chromosomes_are_joined():
    """R stops here (stopifnot on the contig numbers); the port joins them with the contig names."""
    recs = [_rec("chr1 1000 a A A. 500 PASS SVTYPE=BND"), _rec("chr2 2000 b A A. 500 PASS SVTYPE=BND")]
    header = Header.from_lines([*HEADER.lines, '##INFO=<ID=EVENT,Number=1,Type=String,Description="x">'], "#CHROM")
    link.Linker(header, recs, None)._join_linked_breakends(recs, {"a": "bebeins1", "b": "bebeins1"})  # noqa: SLF001
    assert [r.alt for r in recs] == ["A.NNNNNNNNNNA.[chr2:2000[", "]chr1:1000]A.NNNNNNNNNNA."]


def test_align_breakpoint_with_colon_in_partner_contig():
    """HLA contig names contain ':' (R gives NA there); the partner position is the digits after the last ':'."""
    o = _rec("chr1 1000 bo A A[HLA-DRB1*16:02:01:5000[ 100 PASS CIPOS=0,4;MATEID=bh;SVTYPE=BND")
    h = _rec("HLA-DRB1*16:02:01 5000 bh A ]chr1:1000]A 100 PASS CIPOS=0,4;MATEID=bo;SVTYPE=BND")
    link.Linker(HEADER, [o, h], None).align_breakpoints()
    assert (o.pos, o.alt) == (1002, "N[HLA-DRB1*16:02:01:5002[")
    assert (h.pos, h.alt) == (5002, "]chr1:1002]N")


@pytest.mark.parametrize("alt", ["ACGTAC[chr1:1001[", "ACGTAC[chrUn_KI270742v1:1001[", "]HLA-A*01:01:01:1001]ACGTAC"])
def test_convert_insertion_alt_drops_any_partner_location(alt):
    assert convert._insertion(_rec(f"chr1 1000 a A {alt} 1 PASS SVTYPE=BND"))[0] == "ACGTAC"  # noqa: SLF001
