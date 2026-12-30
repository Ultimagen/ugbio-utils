from collections import Counter, defaultdict

from ugbio_consensus import duplex_metrics
from ugbio_consensus.duplex_metrics import DUPLEX, SINGLE_STRAND, SINGLETON, classify_family


def test_classify_duplex():
    assert classify_family(4, 4) == DUPLEX
    assert classify_family(1, 6) == DUPLEX


def test_classify_single_strand():
    assert classify_family(5, 0) == SINGLE_STRAND
    assert classify_family(0, 3) == SINGLE_STRAND


def test_classify_singleton():
    assert classify_family(1, 0) == SINGLETON
    assert classify_family(0, 1) == SINGLETON
    assert classify_family(0, 0) == SINGLETON


def test_merge_intervals_disjoint():
    merged = duplex_metrics._merge_intervals(
        [("chr1", 100, 200), ("chr1", 150, 250), ("chr1", 400, 500), ("chr2", 0, 50)]
    )
    assert merged == [("chr1", 100, 250), ("chr1", 400, 500), ("chr2", 0, 50)]


def test_categories_order():
    assert duplex_metrics.CATEGORIES == (DUPLEX, SINGLE_STRAND, SINGLETON)


def test_incremental_depth_sweep_matches_a_single_sweep():
    segments = [(0, 10), (5, 20), (5, 8), (30, 40), (35, 50), (18, 60), (100, 110)]
    once, chunked = defaultdict(int), defaultdict(int)
    sweep = duplex_metrics._DepthSweep(once)
    for s in segments:
        sweep.add(*s)
    sweep.advance()
    sweep = duplex_metrics._DepthSweep(chunked)
    for i, s in enumerate(segments):
        sweep.add(*s)
        # a boundary no later segment starts before
        sweep.advance(min(seg[0] for seg in segments[i + 1 :]) if i + 1 < len(segments) else None)
    per_base = Counter(Counter(b for s, e in segments for b in range(s, e)).values())
    assert once == chunked == per_base
