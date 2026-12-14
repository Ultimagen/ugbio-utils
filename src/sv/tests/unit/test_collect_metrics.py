"""sv_collect_metrics: --processes, the alignment summary table and the per-read fragment size."""

import argparse

import pysam
import pytest
from ugbio_sv import collect_metrics as cm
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
        "processes": 1,
        "chunk_size": 1_000,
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


def test_tasks_cut_long_contigs_and_group_small_ones():
    tasks = cm.plan_tasks(("a", "b", "c"), (10, 10, 2500), processes=2, chunk_size=1000)
    assert tasks == [
        [("a", 0, 10), ("b", 0, 10)],
        [("c", 0, 1000)],
        [("c", 1000, 2000)],
        [("c", 2000, 2500)],
        [("*", 0, 0)],
    ]
    assert cm.plan_tasks(("a",), (10,), processes=1, chunk_size=1000) == [[(None, 0, 0)]]


def test_alignment_summary_table_is_read_by_the_chimeric_rate_check(tmp_path):
    m = LibraryMetrics(read_pairs=1, pf_reads_aligned=4, chimeras=1, chimeras_denominator=4)
    cm.write_alignment_summary(m, str(tmp_path / "a"))
    lines = (tmp_path / "a").read_text().splitlines()
    row = dict(zip(lines[1].split("\t"), lines[2].split("\t"), strict=True))
    assert (row["CATEGORY"], row["PCT_CHIMERAS"]) == ("PAIR", "0.250000")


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
