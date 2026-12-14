"""Candidate calls: the overlap index used for evidence allocation, and breakend ALT parsing."""

import pytest
from ugbio_sv.calls import _BND_RE, Call, CallIndex
from ugbio_sv.geometry import BWD, FWD, Breakend, Breakpoint


def _bp_call(cid, score, start, end):
    bp = Breakpoint(Breakend(0, BWD, start, start, end), Breakend(0, FWD, 100, 100, 100))
    return Call(record=None, id=cid, mate_id=None, event=cid, score=score, bs=bp)


def test_breakpoint_evidence_goes_to_the_highest_scoring_overlapping_call():
    low = _bp_call("low", 400, 657, 657)
    high = _bp_call("high", 840, 650, 682)
    far = _bp_call("far", 900, 900, 910)
    index = CallIndex([low, high, far])
    evidence = Breakpoint(Breakend(0, BWD, 655, 650, 660), Breakend(0, FWD, 100, 95, 105))
    assert index.best_overlapping(evidence) is high


@pytest.mark.parametrize(
    ("alt", "chrom", "pos"),
    [
        ("T]chr1:100]", "chr1", 100),
        ("A]HLA-DRB1*10:01:01:10791]", "HLA-DRB1*10:01:01", 10791),
        ("[HLA-DQB1*05:01:01:01:2515[C", "HLA-DQB1*05:01:01:01", 2515),
    ],
)
def test_breakend_alt_with_colons_in_contig_name(alt, chrom, pos):
    m = _BND_RE.match(alt)
    assert m is not None
    assert (m.group("chrom"), int(m.group("pos"))) == (chrom, pos)
