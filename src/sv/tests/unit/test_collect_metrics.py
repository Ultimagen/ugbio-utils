"""sv_collect_metrics regions / processes, the metrics hot path, and the sv_annotate input checks."""

import argparse

import pysam
import pytest
from ugbio_sv import collect_metrics as cm
from ugbio_sv.annotate import check_contig_order, is_paired_end
from ugbio_sv.geometry import parse_cigar
from ugbio_sv.metrics import LibraryMetrics
from ugbio_sv.pairs import estimate_fragment_size, record_alignment, record_fragment_size

CONTIGS = [("chr1", 10_000), ("HLA-DRB1*16:02:01", 5_000), ("chr2", 10_000)]
HEADER = pysam.AlignmentHeader.from_dict({"HD": {"SO": "coordinate"}, "SQ": [{"SN": n, "LN": ln} for n, ln in CONTIGS]})


def _read(name, flag, tid, pos, cigar="100M", mpos=0, tlen=0, mc=None, mtid=None):
    a = pysam.AlignedSegment(HEADER)
    a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = name, flag, tid, pos, 60
    a.cigarstring = cigar if not flag & 4 else None
    length = sum(n for op, n in parse_cigar(cigar) if op in (0, 1, 4, 7, 8)) if not flag & 4 else 100
    a.query_sequence = "A" * length
    a.query_qualities = pysam.qualitystring_to_array("I" * length)
    if flag & 1:
        a.next_reference_id = tid if mtid is None else mtid
        a.next_reference_start = mpos
        a.template_length = tlen
    if mc is not None:
        a.set_tag("MC", mc)
    return a


def _pairs():
    reads = []
    for i, pos in enumerate(range(0, 9_000, 450)):  # pairs spanning chunk boundaries
        reads.append(_read(f"p{i}", 1 | 2 | 32 | 64, 0, pos, "10S90M", pos + 300, 400, mc="95M5S"))
        reads.append(_read(f"p{i}", 1 | 2 | 16 | 128, 0, pos + 300, "95M5S", pos, -400, mc="10S90M"))
    reads.append(_read("h", 1 | 32 | 64, 1, 100, mpos=200, tlen=200))
    reads.append(_read("h", 1 | 16 | 128, 1, 200, mpos=100, tlen=-200))
    reads.append(_read("x", 1 | 64 | 2048, 2, 50, "50M50S", mpos=4000, tlen=0, mtid=2))
    reads.append(_read("u", 1 | 4 | 8 | 64, -1, -1))  # unplaced unmapped
    reads.append(_read("u", 1 | 4 | 8 | 128, -1, -1))
    return reads


@pytest.fixture
def bam(tmp_path):
    unsorted, path = tmp_path / "u.bam", tmp_path / "s.bam"
    with pysam.AlignmentFile(str(unsorted), "wb", header=HEADER) as out:
        for r in _pairs():
            out.write(r)
    pysam.sort("-o", str(path), str(unsorted))
    pysam.index(str(path))
    return str(path)


def _args(**kw):
    base = {
        "interval": None,
        "regions": None,
        "block_stride": 1,
        "block_size": 1_000_000,
        "processes": 1,
        "chunk_size": 1_000,
        "max_reads": 0,
        "threads": 1,
        "reference": None,
    }
    base.update(kw)
    return argparse.Namespace(**base)


def test_processes_and_chunks_give_the_whole_file_metrics(bam):
    whole = cm.collect(_args(input=bam))
    chunked = cm.collect(_args(input=bam, processes=2))
    assert whole.reads == 2 * 20 + 2 + 2  # the supplementary is not counted, the unplaced reads are
    assert chunked.__dict__ == whole.__dict__


def test_overlapping_intervals_count_each_read_once(bam):
    one = cm.collect(_args(input=bam, interval=["chr1:1-5000"]))
    split = cm.collect(_args(input=bam, interval=["chr1:2001-5000", "chr1:1-2050", "chr1:1500-2500"]))
    assert split.__dict__ == one.__dict__


def test_read_overlapping_two_disjoint_intervals_counted_once(bam):
    # the pair read at 4950-5040 overlaps both intervals
    m = cm.collect(_args(input=bam, interval=["chr1:5001-5100", "chr1:4901-4960"]))
    with pysam.AlignmentFile(bam) as f:
        names = {(r.query_name, r.flag) for s, e in ((4900, 4960), (5000, 5100)) for r in f.fetch("chr1", s, e)}
    assert m.reads == len(names) == 1


def test_interval_matches_a_contig_name_with_colons_first():
    lengths = dict(CONTIGS)
    assert cm.parse_interval("HLA-DRB1*16:02:01", lengths) == ("HLA-DRB1*16:02:01", 0, 5000)
    assert cm.parse_interval("HLA-DRB1*16:02:01:11-20", lengths) == ("HLA-DRB1*16:02:01", 10, 20)
    assert cm.parse_interval("chr1:1,001-2,000", lengths) == ("chr1", 1000, 2000)
    with pytest.raises(ValueError, match="unknown contig"):
        cm.parse_interval("chr3:1-10", lengths)


def test_alignment_summary_table_is_read_by_the_chimeric_rate_check(tmp_path):
    m = LibraryMetrics(read_pairs=1, pf_reads_aligned=4, pf_reads_improper_pairs=1, chimeras=1, chimeras_denominator=4)
    cm.write_alignment_summary(m, str(tmp_path / "a"))
    lines = (tmp_path / "a").read_text().splitlines()
    row = dict(zip(lines[1].split("\t"), lines[2].split("\t"), strict=True))
    assert (row["CATEGORY"], row["PCT_CHIMERAS"], row["PCT_PF_READS_IMPROPER_PAIRS"]) == (
        "PAIR",
        "0.250000",
        "0.250000",
    )


@pytest.mark.parametrize(
    ("flag", "cigar", "mc"),
    [
        (1 | 2 | 32 | 64, "10S90M", "95M5S"),
        (1 | 2 | 16 | 128, "95M5S", "10S90M"),
        (1 | 2 | 32 | 64, "5H10S85M", None),
        (1 | 2 | 16 | 128, "90M10S", None),
        (1 | 2 | 64, "100M", "100M"),  # same strand
        (1 | 8 | 64, "100M", None),  # mate unmapped
    ],
)
def test_record_fragment_size_matches_estimate_fragment_size(flag, cigar, mc):
    r = _read("r", flag, 0, 1000, cigar, mpos=1300, tlen=400, mc=mc)
    assert record_fragment_size(r) == estimate_fragment_size(record_alignment(r))


def test_unknown_cigar_parses_empty():
    assert parse_cigar("*") == []


def test_contig_order_must_match_the_reference():
    check_contig_order("x.bam", ("chr1", "chr2"), ["chr1", "chr2", "chr3"])
    with pytest.raises(ValueError, match="contig 0 is 'chr2'"):
        check_contig_order("x.bam", ("chr2", "chr1"), ["chr1", "chr2"])
    with pytest.raises(ValueError, match="contig 2 is 'chr3'"):
        check_contig_order("x.bam", ("chr1", "chr2", "chr3"), ["chr1", "chr2"])


def test_paired_end_detection(bam, tmp_path):
    assert is_paired_end(bam, None)
    se = tmp_path / "se.bam"
    with pysam.AlignmentFile(str(se), "wb", header=HEADER) as out:
        out.write(_read("s", 0, 0, 100))
    assert not is_paired_end(str(se), None)
