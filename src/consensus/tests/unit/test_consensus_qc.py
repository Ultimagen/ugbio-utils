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


def _molecule_fixture(tmp_path):
    """Consensus + raw BAMs of 4 molecules around chr1:[1000, 2000), each read a perfect copy of the reference:
    m1 duplex (family 3+3+2+2 = 10), m2 simplex (4+4), m3 simplex with only its forward read in the region (3+3),
    m4 outside the region."""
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
    ]
    cons, raw = [], []
    for cs, po, fpos, rpos, n, dx in strands:
        names = [f"{cs}{po}_{i}" for i in range(n)]
        for rev, pos in ((False, fpos), (True, rpos)):
            rn = ",".join(f"{q}{int(rev)}" for q in names)
            tags = [("CS", cs), ("po", po), ("rn", rn), ("nf", 0 if rev else n), ("nr", n if rev else 0)]
            cons.append(read(f"{cs}{po}", pos, rev, tags + ([("dx", 1)] if dx else [])))
            raw.extend(read(q, pos, rev, [("CS", cs), ("po", po)]) for q in names)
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
    assert per.loc["simplex", "n_molecules"] == 2
    assert per.loc["duplex", "avg_family_size"] == 10
    assert per.loc["simplex", "avg_family_size"] == 7

    args = SimpleNamespace(
        consensus=cons, consensus_index=None, raw=raw, raw_index=None, reference=fasta, regions=list(regions),
        contigs=None, known_sites=None, truth_vcf=None, hcr=None, targets=None, truth_pad=10, min_molecules=2,
        min_vaf=0.2, raw_sample=1.0, margin=2000, max_examples=5, sample="s",
    )  # fmt: skip
    _, summary = cqc.qc_sections(cqc.run_analysis(args), args)
    assert summary["duplex_molecules"] == per.loc["duplex", "n_molecules"]
    assert summary["simplex_molecules"] == per.loc["simplex", "n_molecules"]
    assert summary["duplex_avg_family_size"] == per.loc["duplex", "avg_family_size"]
    assert summary["simplex_avg_family_size"] == per.loc["simplex", "avg_family_size"]
    # all consensus reads of the counted molecules, including m3's reverse read outside the region
    assert summary["consensus_reads"] == per.loc["duplex", "n_reads"] + per.loc["simplex", "n_reads"] == 8
