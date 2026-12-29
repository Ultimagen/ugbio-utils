import pysam
import pytest
from ugbio_cnv.multi_alignment_file import MultiAlignmentFile


def write_bam(path, reads: list[tuple[str, int]], contig_length: int = 20000) -> str:
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": contig_length}]}
    with pysam.AlignmentFile(str(path), "wb", header=header) as out:
        for name, pos in reads:
            r = pysam.AlignedSegment(out.header)
            r.query_name, r.reference_id, r.reference_start = name, 0, pos
            r.query_sequence, r.cigartuples, r.mapping_quality = "A" * 100, [(0, 100)], 60
            out.write(r)
    pysam.index(str(path))
    return str(path)


def test_reads_of_all_files_come_in_position_order(tmp_path):
    a = write_bam(tmp_path / "a.bam", [("a1", 100), ("a2", 500), ("a3", 5000)])
    b = write_bam(tmp_path / "b.bam", [("b1", 50), ("b2", 300), ("b3", 700)])
    with MultiAlignmentFile([a, b]) as aln:
        assert aln.references == ("chr1",)
        assert [r.query_name for r in aln.fetch("chr1", 0, 1000)] == ["b1", "a1", "b2", "a2", "b3"]
        assert [r.query_name for r in aln.fetch("chr1", 4900, 6000)] == ["a3"]


def test_one_path_is_one_file(tmp_path):
    a = write_bam(tmp_path / "a.bam", [("a1", 100)])
    with MultiAlignmentFile(a) as aln:
        assert [r.query_name for r in aln.fetch("chr1", 0, 1000)] == ["a1"]


def test_files_with_different_contigs_are_rejected(tmp_path):
    a = write_bam(tmp_path / "a.bam", [("a1", 100)])
    b = write_bam(tmp_path / "b.bam", [("b1", 100)], contig_length=30000)
    with pytest.raises(ValueError, match="different contigs"):
        MultiAlignmentFile([a, b])
