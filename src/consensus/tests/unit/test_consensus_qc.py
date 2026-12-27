"""Tests for the hmer calibration and region handling of consensus_qc.py."""

import gzip
from types import SimpleNamespace

import numpy as np
import pysam
import pytest
from ugbio_consensus import consensus_qc as cqc

REF = "ACGTACGAAAACGTACGTAC"
HEADER = pysam.AlignmentHeader.from_dict({"HD": {"VN": "1.6"}, "SQ": [{"SN": "chr1", "LN": 1000}]})


def aligned(seq, cigar, qual):
    seg = pysam.AlignedSegment(HEADER)
    seg.query_name = "r"
    seg.flag = 0
    seg.reference_id = 0
    seg.reference_start = 0
    seg.mapping_quality = 60
    seg.query_sequence = seq
    seg.cigarstring = cigar
    seg.query_qualities = pysam.qualitystring_to_array("".join(chr(q + 33) for q in qual))
    return cqc.parse_read(seg, 0, np.frombuffer(REF.encode(), np.uint8))


def calibrate(rd, clean=None):
    cal = cqc.HmerCalibration()
    clean = np.ones(len(REF), bool) if clean is None else clean
    cal.add(rd, list(rd.events()), "1", clean, 0, np.frombuffer(REF.encode(), np.uint8))
    return cal.hmers["1"], cal.errors["1"]


def test_insertion_charged_to_min_quality_of_its_hmer():
    seq = "ACGTACGAAAAACGTACGTAC"  # one extra A in the AAAA hmer
    qual = [40] * len(seq)
    qual[9] = 20
    hmers, errors = calibrate(aligned(seq, "7M1I13M", qual))
    assert errors.sum() == 1
    assert errors[20] == 1
    # all hmers but the first and the last of the read; only the A hmer has Q20
    assert hmers.sum() == 15
    assert hmers[20] == 1


def test_deletion_charged_to_neighbour_hmer_with_the_deleted_base():
    seq = "ACGTACGAAACGTACGTAC"  # one A deleted from the AAAA hmer
    qual = [40] * len(seq)
    qual[6] = 10  # the G before the hmer: lower quality, but not the deleted base
    qual[8] = 25
    _, errors = calibrate(aligned(seq, "7M1D12M", qual))
    assert errors.sum() == 1
    assert errors[25] == 1


def test_errors_outside_clean_mask_are_not_counted():
    seq = "ACGTACGAAAAACGTACGTAC"
    clean = np.ones(len(REF), bool)
    clean[7] = False
    hmers, errors = calibrate(aligned(seq, "7M1I13M", [30] * len(seq)), clean)
    assert errors.sum() == 0
    assert 0 < hmers.sum() < 15


def test_error_of_a_hmer_left_out_of_the_denominator_is_not_counted():
    seq = "ACGTACGAAAAACGTACGTAC"
    qual = [40] * len(seq)
    qual[9] = 20
    clean = np.ones(len(REF), bool)
    clean[10] = False  # last base of the A hmer: the hmer leaves the denominator, the insertion anchor stays clean
    hmers, errors = calibrate(aligned(seq, "7M1I13M", qual), clean)
    assert hmers[20] == 0
    assert errors.sum() == 0


def write_bed(path, lines, *, gz=False):
    text = "".join(f"{x}\n" for x in lines)
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    return str(path)


@pytest.mark.parametrize("gz", [False, True])
def test_bed_intervals_are_merged_and_filtered_by_contig(tmp_path, gz):
    bed = write_bed(
        tmp_path / ("t.bed.gz" if gz else "t.bed"),
        ["track name=x", "chr1\t100\t200", "chr1\t150\t250", "chr1\t250\t300", "chr1\t400\t500", "chr2\t0\t10"],
        gz=gz,
    )
    assert cqc.read_bed(bed)["chr1"] == [(100, 300), (400, 500)]
    assert cqc.expand_regions([bed, "chr3:1-5"], {"chr1"}) == ["chr1:101-300", "chr1:401-500", "chr3:1-5"]
    assert cqc.expand_regions([bed]) == ["chr1:101-300", "chr1:401-500", "chr2:1-10"]


def test_clean_mask_intersects_beds_and_pads_truth_variants(tmp_path):
    hcr = write_bed(tmp_path / "hcr.bed", ["chr1\t0\t150"])
    targets = write_bed(tmp_path / "targets.bed", ["chr1\t50\t300"])
    header = pysam.VariantHeader()
    header.contigs.add("chr1", length=1000)
    vcf = str(tmp_path / "truth.vcf.gz")
    with pysam.VariantFile(vcf, "wz", header=header) as out:
        out.write(out.new_record(contig="chr1", start=99, alleles=("A", "G")))
    pysam.tabix_index(vcf, preset="vcf", force=True)
    args = SimpleNamespace(hcr=hcr, targets=targets, truth_vcf=vcf, truth_pad=10)
    m = cqc.clean_mask(args, "chr1", 0, 200)
    expected = np.zeros(200, bool)
    expected[50:150] = True
    expected[89:110] = False
    np.testing.assert_array_equal(m, expected)


def test_regions_accept_colon_contigs_and_any_bed_name(tmp_path):
    hla = "HLA-A*01:01:01:01"
    assert cqc.parse_region(f"{hla}:1,001-2000") == (hla, 1000, 2000)
    plain = write_bed(tmp_path / "targets.txt", ["chr1\t0\t10"])
    upper = write_bed(tmp_path / "PANEL.BED.GZ", [f"{hla}\t0\t10"], gz=True)
    assert cqc.expand_regions([plain, upper, f"{hla}:1-5"]) == ["chr1:1-10", f"{hla}:1-10", f"{hla}:1-5"]


def test_contig_missing_from_a_vcf(tmp_path):
    header = pysam.VariantHeader()
    header.contigs.add("chr20", length=1000)
    vcf = str(tmp_path / "chr20.vcf.gz")
    with pysam.VariantFile(vcf, "wz", header=header) as out:
        out.write(out.new_record(contig="chr20", start=99, alleles=("A", "G")))
    pysam.tabix_index(vcf, preset="vcf", force=True)
    assert cqc.known_positions(vcf, "chr21", 0, 200) == set()
    args = SimpleNamespace(hcr=None, targets=None, truth_vcf=vcf, truth_pad=10)
    assert not cqc.clean_mask(args, "chr21", 0, 200).any()
    assert "No hmer calibration" in cqc.calibration_html(SimpleNamespace(calib=_empty_calibration()), args)


def _empty_calibration():
    return {"raw": cqc.HmerCalibration(), "consensus": cqc.HmerCalibration()}


class _Source:
    def __init__(self, cs, name, rev, mate):
        self.cs, self.rev, self.mate = cs, rev, mate
        self.key = (name, rev)


@pytest.mark.parametrize(
    ("rn", "nf", "nr", "expected"),
    [
        (["a0", "a1"], 1, 1, [("a", False), ("a", True)]),  # names with the strand digit
        # without it, the name is not cut to 123, and the mate is the one of the strand that was fused
        (["1230"], 1, 0, [("1230", False)]),
        (["1230"], 0, 1, [("1230", True)]),
        (["b/1", "b/2"], 1, 1, [("b", False), ("b", True)]),
        (["b/2"], 1, 1, [("b", True)]),  # the suffix names the mate
        (["other0"], 1, 0, []),  # a read of that name in another molecule is not a source
        (["4560"], 1, 0, []),  # 4560 exists (other mate only), so it is not read as 456 + strand digit
        (["f0"], 2, 0, [("f", False), ("f", False)]),  # both mates of an FF pair
    ],
)
def test_sources_of_a_consensus_read(rn, nf, nr, expected):
    molecules = {"a": "m1", "1230": "m1", "123": "m1", "b": "m1", "other": "m2"}
    raw = {
        n: {(rev, mate): _Source(cs, n, rev, mate) for rev, mate in ((False, "1"), (True, "2"))}
        for n, cs in molecules.items()
    }
    for name, rev, mate in (("4560", True, "2"), ("456", False, "1"), ("f", False, "1"), ("f", False, "2")):
        raw.setdefault(name, {})[(rev, mate)] = _Source("m1", name, rev, mate)
    assert set(expected) <= {k for n in rn for k in cqc.source_keys(n)}
    cons = SimpleNamespace(rn=rn, cs="m1", nf=nf, nr=nr)
    assert [r.key for r in cqc.find_sources(cons, raw)] == expected


def test_both_mates_of_a_same_strand_raw_pair_are_kept(tmp_path):
    """rn names mate 1 of an FF pair: the event is checked against it, not against mate 2 stored under the same
    name and strand."""
    ref = "".join(np.random.default_rng(2).choice(list("ACGT"), 3000))
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">chr1\n{ref}\n")
    pysam.faidx(str(fasta))
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(ref)}]}
    with_snv = ref[1100:1150] + ("A" if ref[1150] != "A" else "C") + ref[1151:1200]

    def write(name, reads):
        path = str(tmp_path / name)
        with pysam.AlignmentFile(path, "wb", header=header) as out:
            for qname, flag, seq, tags in reads:
                a = pysam.AlignedSegment(out.header)
                a.query_name, a.flag, a.reference_id, a.reference_start = qname, flag, 0, 1100
                a.mapping_quality, a.query_sequence, a.cigarstring = 60, seq, "100M"
                a.query_qualities = pysam.qualitystring_to_array("I" * 100)
                a.set_tags([("CS", "m1"), ("po", "FF"), *tags])
                out.write(a)
        pysam.index(path)
        return path

    cons = write("cons.bam", [("c", 0, with_snv, [("rn", "a/1"), ("nf", 1), ("nr", 0)])])
    raw = write("raw.bam", [("a/1", 65, ref[1100:1200], []), ("a/2", 129, with_snv, [])])
    an = cqc.run_analysis(_qc_args(str(fasta), cons, raw))
    assert [row["category"] for row in an.event_rows] == ["in no raw read"]


def test_static_figure_failure_without_a_message(monkeypatch):
    def fail(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setitem(cqc._STATIC_FIGURES, "enabled", value=True)
    monkeypatch.setattr(cqc.go.Figure, "to_image", fail)
    assert "fig-static" not in cqc.fig_html(cqc.go.Figure())


def _molecule_fixture(tmp_path, *, raw_without_mate_fields=False, cons_po=True):
    """Consensus + raw BAMs of 4 molecules around chr1:[1000, 2000), each read a perfect copy of the reference:
    m1 duplex (family 3+3+2+2 = 10), m2 simplex (4+4), m3 simplex with only its forward read in the region (3+3),
    m4 outside the region, m5 simplex (2+2) outside the region but with a passed-through raw read (no rn) in it,
    so family 2+2+1 = 5. m2's raw reads carry /1 and /2 mate suffixes, which rn names do not have."""
    rng = np.random.default_rng(1)
    ref = "".join(rng.choice(list("ACGT"), 5000))
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">chr1\n{ref}\n")
    pysam.faidx(str(fasta))
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(ref)}]}
    hdr = pysam.AlignmentHeader.from_dict(header)

    def read(name, pos, rev, tags):
        a = pysam.AlignedSegment(hdr)
        a.query_name, a.reference_id, a.reference_start = name, 0, pos
        a.flag = 16 if rev else 0
        a.mapping_quality = 60
        a.query_sequence = ref[pos : pos + 100]
        a.cigarstring = "100M"
        a.query_qualities = pysam.qualitystring_to_array("I" * 100)
        a.set_tags(tags)
        return a

    # (cs, po, forward start, reverse start, raw pairs, duplex)
    strands = [
        ("m1", "F1R2", 1000, 1100, 3, True),
        ("m1", "F2R1", 1000, 1100, 2, True),
        ("m2", "F1R2", 1500, 1600, 4, False),
        ("m3", "F1R2", 1950, 2100, 3, False),
        ("m4", "F1R2", 3000, 3100, 2, False),
        ("m5", "F1R2", 2600, 2700, 2, False),
    ]
    cons, raw = [], []
    for cs, po, fpos, rpos, n, dx in strands:
        names = [f"{cs}{po}_{i}" for i in range(n)]
        for rev, pos in ((False, fpos), (True, rpos)):
            rn = ",".join(f"{q}{int(rev)}" for q in names)
            tags = [("CS", cs), ("rn", rn), ("nf", 0 if rev else n), ("nr", n if rev else 0)]
            tags += [("po", po)] if cons_po else []
            cons.append(read(f"{cs}{po}", pos, rev, tags + ([("dx", 1)] if dx else [])))
            mate = ("/2" if rev else "/1") if cs == "m2" else ""
            for q in names:
                a = read(q + mate, pos, rev, [("CS", cs), ("po", po)])
                if raw_without_mate_fields:
                    a.set_tag("po", None)
                    a.flag |= 1 | (64 if rev == (po == "F2R1") else 128)
                raw.append(a)
    passed = read("m5F2R1_0", 1200, rev=False, tags=[("CS", "m5"), ("po", "F2R1")])
    cons.append(passed)
    raw.append(passed)
    paths = []
    for name, reads in (("cons.bam", cons), ("raw.bam", raw)):
        path = str(tmp_path / name)
        with pysam.AlignmentFile(path, "wb", header=header) as out:
            for r in sorted(reads, key=lambda r: r.reference_start):
                out.write(r)
        pysam.index(path)
        paths.append(path)
    return str(fasta), *paths


@pytest.mark.parametrize("regions", [["chr1:1001-2000"], ["chr1:1001-1500", "chr1:1501-2000"]])
def test_qc_and_duplex_scan_count_the_same_molecules_and_families(tmp_path, regions):
    """A molecule belongs to a region when any of its reads overlaps it, is counted once, and its family is the
    sum of nf + nr over all its consensus reads - in both the duplex scan (section 0) and the QC sections."""
    from ugbio_consensus import duplex_metrics

    fasta, cons, raw = _molecule_fixture(tmp_path)
    intervals = list(map(cqc.parse_region, regions))
    per = duplex_metrics.collect_family_metrics_from_strand_tags(cons, intervals, None)["per_category"]
    assert per.loc["duplex", "n_molecules"] == 1
    assert per.loc["simplex", "n_molecules"] == 3
    assert per.loc["duplex", "avg_family_size"] == 10
    assert per.loc["simplex", "avg_family_size"] == pytest.approx(19 / 3)

    args = SimpleNamespace(
        consensus=cons, consensus_index=None, raw=raw, raw_index=None, reference=fasta, regions=list(regions),
        contigs=None, known_sites=None, truth_vcf=None, hcr=None, targets=None, truth_pad=10, min_molecules=2,
        min_vaf=0.2, raw_sample=1.0, margin=2000, max_examples=5, sample="s", pair_orientation_tag="po",
    )  # fmt: skip
    an = cqc.run_analysis(args)
    _, summary = cqc.qc_sections(an, args)
    assert summary["duplex_molecules"] == per.loc["duplex", "n_molecules"]
    assert summary["simplex_molecules"] == per.loc["simplex", "n_molecules"]
    assert summary["duplex_avg_family_size"] == per.loc["duplex", "avg_family_size"]
    assert summary["simplex_avg_family_size"] == per.loc["simplex", "avg_family_size"]
    # all consensus reads of the counted molecules, including m3's reverse and m5's reads outside the region
    assert summary["consensus_reads"] == per.loc["duplex", "n_reads"] + per.loc["simplex", "n_reads"] == 10
    assert summary["passed_through_raw_reads"] == per.loc["passed_through", "n_reads"] == 1
    # raw mates pair up by name stem, m2's /1 and /2 included: m1 3 + 2, m2 4, m3 3, m5 2
    assert sum(r["class"] == "raw" for r in an.mate_rows) == 14


@pytest.mark.parametrize("region", ["chr1:1551-1560", "chr1:4401-4500"])
def test_qc_of_a_region_with_one_class_or_no_consensus(tmp_path, region):
    """Only simplex molecules (m2), or no consensus reads at all: the sections still render."""
    fasta, cons, raw = _molecule_fixture(tmp_path)
    args = SimpleNamespace(
        consensus=cons, consensus_index=None, raw=raw, raw_index=None, reference=fasta, regions=[region],
        contigs=None, known_sites=None, truth_vcf=None, hcr=None, targets=None, truth_pad=10, min_molecules=2,
        min_vaf=0.2, raw_sample=1.0, margin=2000, max_examples=5, sample="s", pair_orientation_tag="po",
    )  # fmt: skip
    parts, summary = cqc.qc_sections(cqc.run_analysis(args), args)
    assert len(parts) == len(cqc.QC_SECTIONS)
    assert summary["duplex_molecules"] == 0
    assert summary["simplex_molecules"] == (1 if region == "chr1:1551-1560" else 0)


def _qc_args(fasta, cons, raw):
    return SimpleNamespace(
        consensus=cons, consensus_index=None, raw=raw, raw_index=None, reference=fasta, regions=["chr1:1001-2000"],
        contigs=None, known_sites=None, truth_vcf=None, hcr=None, targets=None, truth_pad=10, min_molecules=2,
        min_vaf=0.2, raw_sample=1.0, margin=2000, max_examples=5, sample="s", pair_orientation_tag="po",
    )  # fmt: skip


def test_raw_mates_without_mate_fields_are_oriented_by_name(tmp_path):
    args = _qc_args(*_molecule_fixture(tmp_path, raw_without_mate_fields=True))
    an = cqc.run_analysis(args)
    duplex = next(row for row in an.mol_rows if row["class"] == "duplex")
    assert (duplex["raw_reads_F1R2"], duplex["raw_reads_F2R1"], duplex["raw_slots"]) == (3, 2, 4)


def test_molecules_of_unknown_orientation_stay_in_the_representations_table(tmp_path):
    args = _qc_args(*_molecule_fixture(tmp_path, cons_po=False))
    parts, _ = cqc.qc_sections(cqc.run_analysis(args), args)
    assert "0 (unknown orientation)" in parts[0]


def test_json_summary_has_no_nan(tmp_path):
    import json

    path = tmp_path / "s.json"
    cqc.write_json({"a": float("nan"), "b": [np.float64(np.inf), np.int64(3)], "c": {1: np.nan}}, path)
    assert json.loads(path.read_text(), parse_constant=pytest.fail) == {
        "a": None,
        "b": [None, 3],
        "c": {"1": None},
    }
