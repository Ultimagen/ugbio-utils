"""sv_annotate input checks and genome chunks for --processes."""

import pysam
import pytest
from ugbio_sv.annotate import check_contig_order, chunk_regions, is_paired_end


def test_contig_order_must_match_the_reference():
    check_contig_order("x.bam", ("chr1", "chr2"), ["chr1", "chr2", "chr3"])
    with pytest.raises(ValueError, match="contig 0 is 'chr2'"):
        check_contig_order("x.bam", ("chr2", "chr1"), ["chr1", "chr2"])
    with pytest.raises(ValueError, match="contig 2 is 'chr3'"):
        check_contig_order("x.bam", ("chr1", "chr2", "chr3"), ["chr1", "chr2"])


def test_paired_end_detection(tmp_path):
    header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 1000}]})

    def bam(name, flag):
        a = pysam.AlignedSegment(header)
        a.query_name, a.flag, a.reference_id, a.reference_start, a.cigarstring = "r", flag, 0, 100, "10M"
        a.query_sequence, a.next_reference_id, a.next_reference_start = "A" * 10, 0, 200
        path = str(tmp_path / name)
        with pysam.AlignmentFile(path, "wb", header=header) as out:
            out.write(a)
        return path

    assert is_paired_end(bam("pe.bam", 1 | 32 | 64), None)
    assert not is_paired_end(bam("se.bam", 0), None)


def test_chunk_regions_partition_every_contig():
    lengths = [1000, 500, 800]
    keys = [(0, 10), (0, 20), (0, 900), (2, 5), (2, 700), (2, 700)]
    chunks = chunk_regions(keys, lengths, 3)
    assert len(chunks) == 3
    covered = {tid: [] for tid in range(3)}
    for intervals in chunks:
        for tid, start, end in intervals:
            covered[tid].extend(range(start, end + 1))
    for tid, length in enumerate(lengths):
        assert sorted(covered[tid]) == list(range(1, length + 1))  # no gaps, no overlaps
    owners = [sum(1 for k in keys if any(t == k[0] and s <= k[1] <= e for t, s, e in c)) for c in chunks]
    assert sum(owners) == len(keys) and all(owners)
    assert chunk_regions([], lengths, 4) == [[(0, 1, 1000), (1, 1, 500), (2, 1, 800)]]
