"""sv_check_read_quality: --processes and the JSON read by the pipeline QC gate."""

import argparse
import json

import pysam
import pytest
from ugbio_sv import check_read_quality as cm
from ugbio_sv.geometry import parse_cigar
from ugbio_sv.metrics import LibraryMetrics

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
        "reference": None,
    }
    base.update(kw)
    return argparse.Namespace(**base)


def test_processes_and_chunks_give_the_whole_file_metrics(bam):
    whole = cm.collect(_args(input=bam))
    chunked = cm.collect(_args(input=bam, processes=2), chunk_size=1_000)
    # the mapped primary records of the 21 pairs; the supplementary and the unplaced pair are not counted
    assert (whole.chimeras, whole.chimeras_denominator) == (0, 42)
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


def test_json_has_the_chimeric_rate_of_the_qc_gate(tmp_path):
    m = LibraryMetrics(chimeras=1, chimeras_denominator=4)
    m.to_json(tmp_path / "m.json")
    assert json.loads((tmp_path / "m.json").read_text())["pct_chimeras"] == 0.25
    assert LibraryMetrics.from_json(tmp_path / "m.json") == m


def test_max_chimeric_rate_fails_above_the_limit(bam, tmp_path):
    """With --max_chimeric_rate the JSON is written and the run fails when the rate is above the limit."""
    out = tmp_path / "m.json"
    cm.main(["--input", bam, "--output", str(out), "--max_chimeric_rate", "0"])  # 0 is not above 0
    split = tmp_path / "split.bam"
    with pysam.AlignmentFile(bam) as src, pysam.AlignmentFile(str(split), "wb", template=src) as dst:
        for read in src:
            if read.query_name == "p0":
                read.set_tag("SA", "chr2,100,+,100M,60,0;")
            dst.write(read)
    pysam.index(str(split))
    with pytest.raises(SystemExit) as err:
        cm.main(["--input", str(split), "--output", str(out), "--max_chimeric_rate", "0.01"])
    assert err.value.code == 1
    assert json.loads(out.read_text())["pct_chimeras"] == pytest.approx(2 / 42)
