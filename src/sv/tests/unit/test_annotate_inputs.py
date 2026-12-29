"""sv_annotate input checks (contig order, hard clipped contigs, header) and genome chunks for --processes."""

import pysam
import pytest
from ugbio_sv.annotate import build_header, check_contig_order, split_calls
from ugbio_sv.calls import Call
from ugbio_sv.evidence import ReadContext
from ugbio_sv.geometry import BWD, FWD, Breakend, Breakpoint


def test_contig_order_must_match_the_reference():
    check_contig_order("x.bam", ("chr1", "chr2"), ["chr1", "chr2", "chr3"])
    with pytest.raises(ValueError, match="contig 0 is 'chr2'"):
        check_contig_order("x.bam", ("chr2", "chr1"), ["chr1", "chr2"])
    with pytest.raises(ValueError, match="contig 2 is 'chr3'"):
        check_contig_order("x.bam", ("chr1", "chr2", "chr3"), ["chr1", "chr2"])


def _breakpoint(event, low, high):
    """The two calls of a breakpoint between (tid, position) ``low`` and ``high``."""
    a, b = Breakend.at(low[0], FWD, low[1]), Breakend.at(high[0], BWD, high[1])
    return [
        Call(id=f"{event}o", mate_id=f"{event}h", event=event, score=1.0, bs=Breakpoint(a, b)),
        Call(id=f"{event}h", mate_id=f"{event}o", event=event, score=1.0, bs=Breakpoint(b, a)),
    ]


def test_split_calls_owns_each_event_once_and_adds_the_competitors():
    """Every call is owned by one chunk, with its mate. The calls near an owned one come along not owned, with their
    mates; the input calls are not changed. The windows cover the owned calls only."""
    pad = 100
    calls = [
        *_breakpoint("a", (0, 1000), (0, 5000)),
        *_breakpoint("b", (0, 1150), (1, 9000)),  # within 2 * pad of a
        *_breakpoint("c", (0, 20000), (1, 3000)),
        *_breakpoint("d", (1, 3150), (1, 7000)),  # near the high side of c
    ]
    chunks = split_calls(calls, 4, pad)
    owned = [{c.id for c in chunk if c.owned} for chunk, _ in chunks]
    others = [{c.id for c in chunk if not c.owned} for chunk, _ in chunks]
    assert owned == [{"ao", "ah"}, {"bo", "bh"}, {"co", "ch"}, {"do", "dh"}]
    assert others == [{"bo", "bh"}, {"ao", "ah"}, {"do", "dh"}, {"co", "ch"}]
    assert all(c.owned for c in calls)
    # the windows are those of the whole genome: a and b share one, c (high side) and d too
    assert [w.items() for _, w in chunks] == [
        [(0, [(900, 1250), (4900, 5100)])],
        [(0, [(900, 1250)]), (1, [(8900, 9100)])],
        [(0, [(19900, 20100)]), (1, [(2900, 3250)])],
        [(1, [(2900, 3250), (6900, 7100)])],
    ]


def test_split_calls_without_calls_gives_one_empty_chunk():
    [(calls, windows)] = split_calls([], 4, 100)
    assert calls == [] and windows.items() == []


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
