import random

import pysam
import pytest
from ugbio_sv import rescue_reads
from ugbio_sv.rescue_reads import AltContig, lift_cigar, revcomp


def _contig(start, cigar):
    return AltContig("svrescue_0", "chr1", "", start, tuple(cigar), [])


def test_lift_cigar_turns_novel_bases_into_an_insertion():
    contig = _contig(100, [(0, 60), (1, 20), (0, 40)])
    assert lift_cigar(60, 0, [(60, 0)], 50, contig) == (150, [(0, 10), (1, 20), (0, 30)])


def test_lift_cigar_soft_clips_novel_read_ends_and_unaligned_parts():
    contig = _contig(100, [(0, 60), (1, 20), (0, 40)])
    assert lift_cigar(30, 0, [(30, 0)], 65, contig) == (160, [(4, 15), (0, 15)])
    assert lift_cigar(70, 5, [(60, 0)], 80, contig) == (160, [(4, 5), (0, 40), (4, 25)])


def test_lift_cigar_keeps_haplotype_and_read_deletions():
    contig = _contig(100, [(0, 50), (2, 50), (0, 50)])
    assert lift_cigar(40, 0, [(20, 0), (5, 2), (20, 0)], 25, contig) == (125, [(0, 20), (2, 55), (0, 20)])


def test_lift_cigar_rejects_non_colinear_or_fully_novel_reads():
    contig = _contig(110, [(0, 10), (4, 10)])
    contig.reference_positions[10:] = range(100, 110)
    assert lift_cigar(20, 0, [(20, 0)], 0, contig) is None
    assert lift_cigar(20, 0, [(20, 0)], 0, _contig(100, [(4, 20)])) is None


def _write_inputs(tmp_path):
    rng = random.Random(7)
    chrom = "".join(rng.choice("ACGT") for _ in range(20000))
    novel = "".join(rng.choice("ACGT") for _ in range(150))
    reference = tmp_path / "ref.fa"
    reference.write_text(f">chr1\n{chrom}\n")
    pysam.faidx(str(reference))
    haplotype = chrom[5000:5300] + novel + chrom[5300:5600]
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(chrom)}], "RG": [{"ID": "g"}]}

    assembly = tmp_path / "assembly.bam"
    with pysam.AlignmentFile(str(assembly), "wb", header=header) as out:
        record = pysam.AlignedSegment(out.header)
        record.query_name, record.query_sequence, record.flag = "hap", haplotype, 0
        record.reference_id, record.reference_start, record.mapping_quality = 0, 5000, 60
        record.cigartuples = [(0, 300), (1, 150), (0, 300)]
        out.write(record)

    unsorted = tmp_path / "reads.unsorted.bam"
    with pysam.AlignmentFile(str(unsorted), "wb", header=header) as out:
        mapped = pysam.AlignedSegment(out.header)
        mapped.query_name, mapped.query_sequence, mapped.flag = "mapped", chrom[1000:1150], 0
        mapped.reference_id, mapped.reference_start, mapped.mapping_quality = 0, 1000, 60
        mapped.cigartuples = [(0, 150)]
        mapped.query_qualities = pysam.qualitystring_to_array("I" * 150)
        out.write(mapped)
        mates = [
            ("ins", 0x1 | 0x4 | 0x8 | 0x40, haplotype[250:400]),
            ("ins", 0x1 | 0x4 | 0x8 | 0x80, revcomp(haplotype[350:500])),
        ]
        mates.append(("noise", 0x4, "".join(rng.choice("ACGT") for _ in range(150))))
        for name, flag, sequence in mates:
            read = pysam.AlignedSegment(out.header)
            read.query_name, read.query_sequence, read.flag = name, sequence, flag
            read.reference_id, read.reference_start = -1, -1
            read.query_qualities = pysam.qualitystring_to_array("I" * len(sequence))
            read.set_tag("RG", "g")
            out.write(read)
    reads = tmp_path / "reads.bam"
    pysam.sort("-o", str(reads), str(unsorted))
    pysam.index(str(reads))
    return reference, assembly, reads


def test_novel_overlap_counts_only_aligned_bases():
    contig = AltContig("svrescue_0", "chr1", "", 0, ((0, 100), (1, 100), (0, 100)), [(100, 200)])
    assert rescue_reads._novel_overlap(contig, 50, [(50, 0), (100, 2), (50, 0)]) == 0
    assert rescue_reads._novel_overlap(contig, 120, [(80, 0)]) == 80


@pytest.mark.parametrize("kind", ["bam", "bam_index_elsewhere", "cram"])
def test_rescues_unmapped_reads_of_an_insertion(tmp_path, kind):
    reference, assembly, reads = _write_inputs(tmp_path)
    extra = []
    if kind == "cram":
        reads_cram = tmp_path / "reads.cram"
        pysam.view("-C", "-T", str(reference), "-o", str(reads_cram), str(reads), catch_stdout=False)
        pysam.index(str(reads_cram))
        reads = reads_cram
    elif kind == "bam_index_elsewhere":
        (tmp_path / "index").mkdir()
        index = tmp_path / "index" / "reads.index.bai"
        (tmp_path / "reads.bam.bai").rename(index)
        extra = ["--input_index", str(index)]
    output = tmp_path / "rescued.bam"
    count = rescue_reads.rescue(
        rescue_reads.parse_args(
            [
                *("--input", str(reads), "--assembly", str(assembly), "--reference", str(reference)),
                *("--output_bam", str(output), "--threads", "2", "--tmp_dir", str(tmp_path)),
                *extra,
            ]
        )
    )
    with pysam.AlignmentFile(str(output)) as bam:
        records = sorted(bam.fetch("chr1"), key=lambda record: record.reference_start)
    assert count == len(records) == 2
    assert [(r.reference_start, r.cigarstring, r.is_reverse) for r in records] == [
        (5250, "50M100S", False),
        (5300, "100S50M", True),
    ]
    assert all(r.get_tag("RG") == "g" and r.get_tag("NM") == 0 for r in records)
    assert all(not r.is_paired for r in records)
