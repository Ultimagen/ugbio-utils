"""Unit tests of sv_link / sv_convert steps on small hand-made records."""

import tempfile

import pysam
import pytest
from ugbio_sv import convert, link
from ugbio_sv.breakpoints import BreakendRange, breakpoint_breakends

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


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """A FASTA with the contigs of ``HEADER``: an A at every position."""
    path = tmp_path_factory.mktemp("ref") / "ref.fa"
    path.write_text("".join(f">{c}\n" + "A" * 100000 + "\n" for c in ("chr1", "chr2", "chrX", "HLA-DRB1*16:02:01")))
    pysam.faidx(str(path))
    with pysam.FastaFile(str(path)) as fasta:
        yield fasta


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
    """Hits of breakends within maxgap, by strand mode, sorted by subject index."""
    gr = [
        _be("a", 100, 101, "-"),
        _be("b", 105, 108, "-"),
        _be("c", 105, 120, "-"),
        _be("d", 105, 113, "-"),
        _be("e", 200, 210, "-"),
        _be("f", 104, 130, "+"),
    ]
    hits = link.find_overlaps(gr, gr, 5, strand="same")
    assert [s for q, s in hits if q == 0] == [0, 1, 2, 3]
    assert [s for q, s in hits if q == 5] == [5]
    hits = link.find_overlaps(gr, gr, 5, strand="any")
    assert [s for q, s in hits if q == 0] == [0, 1, 2, 3, 5]
    hits = link.find_overlaps(gr, gr, 5, strand="opposite")
    assert [s for q, s in hits if q == 0] == [5]


def test_find_overlaps_maxgap():
    a, b = _be("a", 100, 100), _be("b", 106, 106)
    assert link.find_overlaps([a], [b], 5, strand="any") == [(0, 0)]
    assert link.find_overlaps([a], [b], 4, strand="any") == []


def test_joined_single_breakends_name_the_contig(reference):
    """Two linked single breakends become one breakpoint; the joined ALT names the partner contig."""
    header, recs = _vcf(*(f"chrX {p} {i} A A. 500 PASS SVTYPE=BND" for p, i in ((1000, "a"), (1040, "b"))))
    link.Linker(header, recs, reference)._join_linked_breakends(recs, {"a": "bebeins1", "b": "bebeins1"})
    assert [r.alts[0] for r in recs] == ["A.NNNNNNNNNNA.[chrX:1040[", "]chrX:1000]A.NNNNNNNNNNA."]
    assert [(r.info["MATEID"], r.info["EVENT"]) for r in recs] == [(("b",), "bebeins1"), (("a",), "bebeins1")]


def test_edit_distance_and_cigar_width():
    assert link.edit_distance("ACGT", "ACGT") == 0
    assert link.edit_distance("ACGT", "AGT") == 1
    assert link.edit_distance("ACGT", "TGCA") == 4
    assert link.edit_distance("", "ACG") == 3
    assert link.support_cigar_width("5S10M2D3I4M1X") == 17
    assert link.support_cigar_width("20M1X3N1X") == 22


def test_best_partners_keep_ties_and_order():
    """Each query keeps its highest QUAL subjects (all on ties), then each subject its highest QUAL queries."""
    hits = [link.Hit(0, 1, 9.0, 5.0), link.Hit(0, 2, 9.0, 7.0), link.Hit(1, 3, 4.0, 2.0), link.Hit(0, 4, 9.0, 7.0)]
    assert link._best_partners(hits) == [hits[1], hits[2], hits[3]]
    hits = [link.Hit(0, 2, 9.0, 7.0), link.Hit(1, 2, 4.0, 7.0)]
    assert link._best_partners(hits) == [hits[0]]


def test_align_single_breakend_shifts_cipos_not_pos(reference):
    """A single breakend gets CIPOS/IHOMPOS shifted but keeps POS; with no CIPOS, IHOMPOS is dropped."""
    header, (shifted, no_ci) = _vcf(
        "chr1 1000 s1 A A. 100 PASS CIPOS=-2,4;IHOMPOS=-2,4;SVTYPE=BND",
        "chr1 2000 s2 A A. 100 PASS IHOMPOS=-1,1;SVTYPE=BND",
    )
    link.Linker(header, [shifted, no_ci], reference).align_breakpoints()
    assert shifted.pos == 1000
    assert shifted.info["CIPOS"] == (-3, 3)
    assert shifted.info["IHOMPOS"] == (-3, 3)
    assert "IHOMPOS" not in no_ci.info


def test_align_breakpoint_moves_both_sides_to_the_centre(reference):
    header, (o, h) = _vcf(
        "chr1 1000 bo A A[chr1:5000[ 100 PASS CIPOS=0,4;MATEID=bh;SVTYPE=BND",
        "chr1 5000 bh A ]chr1:1000]A 100 PASS CIPOS=0,4;MATEID=bo;SVTYPE=BND",
    )
    link.Linker(header, [o, h], reference).align_breakpoints()
    assert (o.pos, o.alts[0], o.info["CIPOS"]) == (1002, "N[chr1:5002[", (-2, 2))
    assert (h.pos, h.alts[0], h.info["CIPOS"]) == (5002, "]chr1:1002]N", (-2, 2))


def test_breakpoint_breakends_insseq_and_svlen():
    """The inserted bases are those between the REF base and the bracket; SVLEN adds them to the distance."""
    _, recs = _vcf(
        "chr1 1000 bo A ACGT[chr1:1100[ 100 PASS MATEID=bh;SVTYPE=BND",
        "chr1 1100 bh A ]chr1:1000]TGCA 100 PASS MATEID=bo;SVTYPE=BND",
    )
    bps = {b.name: b for b in breakpoint_breakends(recs)}
    assert bps["bo"].ins_seq == "CGT"
    assert bps["bh"].ins_seq == "TGC"
    assert bps["bo"].sv_len == -(1100 - 1000 - 1) + 3
    assert (bps["bo"].strand, bps["bh"].strand) == ("+", "-")


@pytest.mark.parametrize(
    ("alt", "error"), [(".", "bo: record without ALT"), ("C", "bo: ALT C is not in breakend notation")]
)
def test_records_that_are_not_breakends_are_an_error(alt, error):
    _, recs = _vcf(f"chr1 1000 bo A {alt} 100 PASS SVTYPE=BND")
    with pytest.raises(ValueError, match=error):
        breakpoint_breakends(recs)


@pytest.mark.parametrize(
    "alt", ["ACGTNNNNNNNNNNTTGG[chr23:1100[", "ACGT.NNNNNNNNNN.TTGG[chr2:1100[", "]chr1:100].ACGTNNNNNNNNNNTTGG."]
)
def test_convert_insertion_alt(alt):
    """The two sides of a joined insertion are its bases, without the partner location and the single breakend '.'."""
    assert convert._insertion(alt) == ("<INS>", "ACGT", "TTGG")


def test_convert_genotype_from_af():
    afs = [(0.05,), (0.1,), (0.79,), (0.8,), None]
    assert [convert._genotype(v) for v in afs] == [(0, 0), (0, 1), (0, 1), (1, 1), (None,)]


def test_convert_keeps_the_left_breakend():
    """The lower position is kept, at the same position the first record; a breakend without its mate is kept."""
    _, recs = _vcf(
        *(
            f"chr1 {p} {i} A A[chr1:1[ 1 PASS MATEID={m}"
            for p, i, m in ((100, "a", "b"), (200, "b", "a"), (300, "c", "d"), (300, "d", "c"), (400, "e", "x"))
        )
    )
    dropped = convert._select_left_breakends(recs, ["DEL"] * 5)
    assert dropped == {1, 3}
    assert [("MATEID" in r.info) for r in recs] == [False, True, False, True, False]


def test_assembly_links_join_breakpoints_not_single_breakends(reference):
    """A shared assembly links two breakpoints, but not a breakpoint and a single breakend (that link is
    dropped as a self link)."""
    header, recs = _vcf(
        "chr1 1000 ao A A[chr1:2000[ 500 PASS MATEID=ah;BEID=X1,X2;BEIDL=1,2;AS=1;RAS=0;CAS=0",
        "chr1 2000 ah A ]chr1:1000]A 500 PASS MATEID=ao;AS=1;RAS=0;CAS=0",
        "chr1 3000 s A A. 2000 PASS BEID=X1;BEIDL=1;AS=1;RAS=1;CAS=0",
        "chr1 5000 bo A A[chr1:6000[ 500 PASS MATEID=bh;BEID=X2;BEIDL=2;AS=1;RAS=0;CAS=0",
        "chr1 6000 bh A ]chr1:5000]A 500 PASS MATEID=bo;AS=1;RAS=0;CAS=0",
    )
    links = link.Linker(header, recs, reference, 300).assembly_links()
    assert [(x.call, x.label) for x in links] == [("ao", "X2/2"), ("bo", "X2/2")]


def test_linked_insertion_takes_its_own_summed_qual(reference):
    """Each side of a linked insertion gets the summed QUAL of its own insertion, also after a row without one."""
    header, recs = _vcf(*(f"chr1 {p} {i} A A. 100 PASS ." for p, i in ((100, "x"), (200, "a"), (300, "b"))))
    linker = link.Linker(header, recs, reference, 300)
    links = [link.Link("x", "bpbeins1"), link.Link("a", "bebeins1"), link.Link("b", "bebeins1")]
    linker._insertion_qual_and_filters(links, {"bebeins1": 700.0})
    assert [r.qual for r in recs] == [100, 700, 700]


@pytest.mark.parametrize(
    ("side_filters", "expected"),
    [((["imprecise"], []), []), ((["imprecise"], ["qual"]), ["imprecise", "qual"]), ((["af"], ["af"]), ["af"])],
)
def test_linked_insertion_passes_when_either_side_passes(side_filters, expected, reference):
    """A linked insertion passes when either side passes; otherwise both sides get the union of their filters."""
    header, recs = _vcf("chr1 200 a A A. 100 PASS .", "chr1 300 b A A. 100 PASS .")
    linker = link.Linker(header, recs, reference, 300)
    linker.filters = {"a": side_filters[0], "b": side_filters[1]}
    linker._insertion_qual_and_filters([link.Link("a", "bebeins1"), link.Link("b", "bebeins1")], {"bebeins1": 200.0})
    assert linker.filters == {"a": expected, "b": expected}


def test_single_breakends_linked_across_chromosomes_are_joined(reference):
    """Single breakends linked across chromosomes are joined, with the contig names in the ALT."""
    header, recs = _vcf("chr1 1000 a A A. 500 PASS SVTYPE=BND", "chr2 2000 b A A. 500 PASS SVTYPE=BND")
    link.Linker(header, recs, reference)._join_linked_breakends(recs, {"a": "bebeins1", "b": "bebeins1"})
    assert [r.alts[0] for r in recs] == ["A.NNNNNNNNNNA.[chr2:2000[", "]chr1:1000]A.NNNNNNNNNNA."]


def test_align_breakpoint_with_colon_in_partner_contig(reference):
    """HLA contig names contain ':'; the partner position is the digits after the last ':'."""
    header, (o, h) = _vcf(
        "chr1 1000 bo A A[HLA-DRB1*16:02:01:5000[ 100 PASS CIPOS=0,4;MATEID=bh;SVTYPE=BND",
        "HLA-DRB1*16:02:01 5000 bh A ]chr1:1000]A 100 PASS CIPOS=0,4;MATEID=bo;SVTYPE=BND",
    )
    link.Linker(header, [o, h], reference).align_breakpoints()
    assert (o.pos, o.alts[0]) == (1002, "N[HLA-DRB1*16:02:01:5002[")
    assert (h.pos, h.alts[0]) == (5002, "]chr1:1002]N")


@pytest.mark.parametrize("alt", ["ACGTAC[chr1:1001[", "ACGTAC[chrUn_KI270742v1:1001[", "]HLA-A*01:01:01:1001]ACGTAC"])
def test_convert_insertion_alt_drops_any_partner_location(alt):
    assert convert._insertion(alt)[0] == "ACGTAC"


def test_convert_types_a_net_loss_delins_as_deletion(tmp_path, reference):
    """A delins whose inserted bases are at least half the net change (simple type INS) is written as a DEL with the
    deleted bases in REF and the inserted ones in ALT; a pure insertion stays an INS."""
    inserted = "ACGT" * 8  # 32 bases replace 80: net -48
    insertion = "CGTA" * 10
    vcf = tmp_path / "linked.vcf"
    vcf.write_text(
        "\n".join(
            [
                *HEADER,
                *(
                    "\t".join(r.split())
                    for r in (
                        f"chr1 1000 do A A{inserted}[chr1:1081[ 100 PASS MATEID=dh;SVTYPE=BND",
                        f"chr1 1081 dh A ]chr1:1000]{inserted}A 100 PASS MATEID=do;SVTYPE=BND",
                        f"chr1 5000 io A A{insertion}[chr1:5001[ 100 PASS MATEID=ih;SVTYPE=BND",
                        f"chr1 5001 ih A ]chr1:5000]{insertion}A 100 PASS MATEID=io;SVTYPE=BND",
                    )
                ),
            ]
        )
        + "\n"
    )
    out = str(tmp_path / "converted.vcf")
    convert.run(
        convert.parse_args(["--input_vcf", str(vcf), "--output_vcf", out, "--reference", reference.filename.decode()])
    )
    with pysam.VariantFile(out) as converted:
        recs = {r.id: r for r in converted}
    assert set(recs) == {"do", "io"}
    delins = recs["do"]
    assert (delins.info["SVTYPE"], delins.info["SVLEN"]) == ("DEL", (-48,))
    assert delins.ref == "A" * 81
    assert delins.alts == ("A" + inserted,)
    assert delins.stop == 1080
    assert (recs["io"].info["SVTYPE"], recs["io"].info["SVLEN"]) == ("INS", (40,))


def _min_size_vcf(tmp_path):
    """A 25 bp deletion as a breakpoint, with the FORMAT and INFO fields that the filters read."""
    vcf = tmp_path / "deletion.vcf"
    header = [
        *HEADER[:-1],
        '##INFO=<ID=TAF,Number=.,Type=Float,Description="x">',
        '##INFO=<ID=SB,Number=1,Type=Float,Description="x">',
        *(f'##FORMAT=<ID={k},Number=1,Type=Integer,Description="x">' for k in ("VF", "REF", "REFPAIR")),
        HEADER[-1] + "\tFORMAT\ts1",
    ]
    records = (
        "chr1 1000 do A A[chr1:1026[ 500 PASS MATEID=dh;SVTYPE=BND VF:REF:REFPAIR 10:10:0",
        "chr1 1026 dh A ]chr1:1000]A 500 PASS MATEID=do;SVTYPE=BND VF:REF:REFPAIR 10:10:0",
    )
    vcf.write_text("\n".join([*header, *("\t".join(r.split()) for r in records)]) + "\n")
    return str(vcf)


@pytest.mark.parametrize(("min_event_size", "filtered"), [(None, True), (20, False)])
def test_link_min_event_size(tmp_path, reference, min_event_size, filtered):
    """A 25 bp deletion is below the default minimum event size (30): FILTER cohortMinSize, not with 20."""
    with pysam.VariantFile(_min_size_vcf(tmp_path)) as vcf:
        recs = list(vcf)
    args = () if min_event_size is None else (min_event_size,)
    linker = link.Linker(vcf.header, recs, reference, 300, *args)
    linker.breakpoint_filters(breakpoint_breakends(linker.records))
    assert ("cohortMinSize" in linker.filters["do"]) is filtered


@pytest.mark.parametrize(("extra", "kept"), [((), False), (("--min_event_size", "20"), True)])
def test_convert_min_event_size(tmp_path, reference, extra, kept):
    """sv_convert removes events shorter than --min_event_size (default 30)."""
    out = str(tmp_path / "converted.vcf")
    args = ["--input_vcf", _min_size_vcf(tmp_path), "--output_vcf", out, "--reference", reference.filename.decode()]
    convert.run(convert.parse_args([*args, *extra]))
    with pysam.VariantFile(out) as converted:
        assert [r.id for r in converted] == (["do"] if kept else [])
