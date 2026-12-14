"""sv_annotate input checks (contig order, hard clipped contigs, header) and genome chunks for --processes."""

import pysam
import pytest
from ugbio_sv.annotate import build_header, check_contig_order, chunk_regions
from ugbio_sv.evidence import ReadContext


def test_contig_order_must_match_the_reference():
    check_contig_order("x.bam", ("chr1", "chr2"), ["chr1", "chr2", "chr3"])
    with pytest.raises(ValueError, match="contig 0 is 'chr2'"):
        check_contig_order("x.bam", ("chr2", "chr1"), ["chr1", "chr2"])
    with pytest.raises(ValueError, match="contig 2 is 'chr3'"):
        check_contig_order("x.bam", ("chr1", "chr2", "chr3"), ["chr1", "chr2"])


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


def test_hard_clipped_contig_is_an_error():
    header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 1000}]})
    contig = pysam.AlignedSegment(header)
    contig.query_name, contig.reference_id, contig.reference_start = "asm1", 0, 100
    contig.cigarstring, contig.query_sequence = "10H50M", "A" * 50
    with pytest.raises(ValueError, match="asm1: hard clipped assembly contigs are not supported"):
        ReadContext(contig)


def test_input_vcf_must_define_the_written_fields():
    template = pysam.VariantHeader()
    template.add_line('##INFO=<ID=SVTYPE,Number=1,Type=String,Description="x">')
    with pytest.raises(ValueError, match="does not define .*INFO/MATEID") as err:
        build_header(template)
    assert "INFO/SVTYPE" not in str(err.value)
