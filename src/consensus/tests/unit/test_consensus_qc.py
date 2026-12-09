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
