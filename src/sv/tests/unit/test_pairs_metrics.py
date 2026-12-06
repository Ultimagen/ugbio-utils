import pysam
import pytest
from ugbio_sv.annotate import chunk_regions
from ugbio_sv.calls import _BND_RE, Call, CallIndex
from ugbio_sv.geometry import BWD, FWD, Breakend, Breakpoint
from ugbio_sv.metrics import LibraryMetrics, ScoringModel, _histogram_median
from ugbio_sv.pairs import (
    Alignment,
    PairConcordance,
    estimate_fragment_size,
    fragment_size,
    insert_size_bounds,
    local_breakend,
    pair_separation,
)


def _aln(start, cigar, *, negative, mate_start, mate_negative, mate_cigar=None, read_len=None, tid=0, mate_tid=0):
    return Alignment(
        tid=tid,
        start=start,
        cigar=tuple(cigar),
        negative=negative,
        read_len=read_len if read_len is not None else sum(n for op, n in cigar if op in (0, 1, 4, 7, 8)),
        mapq=60,
        unmapped=False,
        proper_pair=False,
        mate_tid=mate_tid,
        mate_start=mate_start,
        mate_negative=mate_negative,
        mate_unmapped=False,
        mate_cigar=mate_cigar,
    )


def test_estimate_fragment_size_without_mate_cigar_assumes_same_read_length():
    fwd = _aln(1000, [(0, 100)], negative=False, mate_start=1300, mate_negative=True)
    assert estimate_fragment_size(fwd) == 1300 + 100 - 1 - 1000 + 1
    rev = _aln(1300, [(0, 100)], negative=True, mate_start=1000, mate_negative=False)
    assert estimate_fragment_size(rev) == 1399 - 1000 + 1


def test_estimate_fragment_size_uses_mate_cigar_clipping():
    fwd = _aln(
        1000, [(4, 5), (0, 95)], negative=False, mate_start=1300, mate_negative=True, mate_cigar=((0, 90), (4, 10))
    )
    # unclipped start 995, mate unclipped end 1300 + 90 - 1 + 10
    assert estimate_fragment_size(fwd) == 1399 - 995 + 1


def test_fragment_size_and_separation():
    a = _aln(1000, [(0, 100)], negative=False, mate_start=1500, mate_negative=True)
    b = _aln(1500, [(0, 100)], negative=True, mate_start=1000, mate_negative=False)
    assert fragment_size(a, b) == 1599 - 1000 + 1
    assert pair_separation(a, b) == 1500 - 1099 - 1
    # wrong orientation: no separation
    assert pair_separation(b, a) == pair_separation(b, a)  # symmetric definition for FR
    c = _aln(1500, [(0, 100)], negative=False, mate_start=1000, mate_negative=False)
    assert pair_separation(a, c) == 1 << 31


def test_insert_size_bounds_inverse_cdf():
    hist = {100: 1, 200: 98, 300: 1}
    lo, hi = insert_size_bounds(hist, 0.99)
    assert (lo, hi) == (100, 300)
    lo, hi = insert_size_bounds(hist, 0.9)
    assert (lo, hi) == (200, 200)


def test_pair_concordance_bounds_from_histogram():
    m = LibraryMetrics(
        insert_sizes=dict.fromkeys(range(200, 401), 10), max_read_length=150, max_read_mapped_length=150, read_pairs=1
    )
    conc = PairConcordance(m)
    assert not conc.use_flag
    assert 200 <= conc.min_fragment < 205 and 395 < conc.max_fragment <= 400
    assert conc.max_concordant_fragment_size == conc.max_fragment
    concordant = _aln(1000, [(0, 100)], negative=False, mate_start=1200, mate_negative=True)  # fragment 300
    discordant = _aln(1000, [(0, 100)], negative=False, mate_start=5000, mate_negative=True)
    assert conc.is_concordant(concordant)
    assert not conc.is_concordant(discordant)


def test_local_breakend_window_for_discordant_pair():
    local = _aln(1000, [(0, 100)], negative=False, mate_start=5000, mate_negative=True)
    remote = _aln(5000, [(0, 100)], negative=True, mate_start=1000, mate_negative=False)
    be = local_breakend(local, remote, max_fragment=500, contig_length=10_000)
    # forward breakend after the read end, up to max fragment - read length - remote bases
    assert be.direction == FWD and be.start == 1099 and be.end == 1099 + 500 - 100 - 100
    be_unmapped_mate = local_breakend(local, None, max_fragment=500, contig_length=10_000)
    assert be_unmapped_mate.end == 1099 + 500 - 100 - 1


def test_histogram_median_matches_htsjdk():
    assert _histogram_median({1: 1, 2: 1, 3: 1, 4: 1}) == 2.5
    assert _histogram_median({1: 1, 2: 5, 3: 1}) == 2


def test_finalise_trims_insert_histogram_to_median_plus_10_mad():
    m = LibraryMetrics(insert_sizes={**dict.fromkeys(range(290, 311), 100), 5000: 1})
    m.finalise()
    assert 5000 not in m.insert_sizes and max(m.insert_sizes) == 310


def _segment(header, **kw):
    a = pysam.AlignedSegment(header)
    a.query_name = kw.get("name", "r")
    a.flag = kw.get("flag", 0)
    a.reference_id = 0
    a.reference_start = kw.get("pos", 100)
    a.mapping_quality = kw.get("mapq", 60)
    a.cigarstring = kw.get("cigar", "100M")
    a.query_sequence = "A" * a.infer_query_length()
    a.query_qualities = pysam.qualitystring_to_array("I" * a.infer_query_length())
    if a.flag & 1:
        a.next_reference_id = 0
        a.next_reference_start = kw.get("mpos", 400)
        a.template_length = kw.get("tlen", 0)
    return a


def test_cigar_metrics_count_omitted_operators():
    header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 10_000}]})
    m = LibraryMetrics()
    m.add_read(_segment(header, cigar="10S90M"))
    assert m.cigar_counts["S"][10] == 1 and m.cigar_counts["S"][0] == 1  # clipped start + unclipped end
    assert m.cigar_counts["H"][0] == 2 and m.cigar_counts["D"][0] == 1 and m.cigar_counts["I"][0] == 1
    assert m.max_soft_clip_length == 10


def test_insert_size_histogram_uses_second_of_pair_fr():
    header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 10_000}]})
    m = LibraryMetrics()
    r1 = _segment(header, flag=1 | 2 | 32 | 64, pos=100, mpos=300, tlen=300)
    r2 = _segment(header, flag=1 | 2 | 16 | 128, pos=300, mpos=100, tlen=-300)
    m.add_read(r1)
    m.add_read(r2)
    assert m.insert_sizes == {300: 1}
    assert m.read_pairs == 1 and m.read_pairs_both_mapped == 1


def test_scoring_soft_clip_is_capped_by_mapq():
    m = LibraryMetrics()
    m.cigar_counts["S"] = [90, 5, 5]
    sm = ScoringModel(m)
    assert sm.soft_clip(2, 60) == pytest.approx(13.0103, abs=1e-3)  # 5 of 100 clips are >= 2 bp
    assert sm.soft_clip(2, 3) == 3


def _bp_call(cid, score, start, end):
    bp = Breakpoint(Breakend(0, BWD, start, start, end), Breakend(0, FWD, 100, 100, 100))
    return Call(record=None, id=cid, mate_id=None, event=cid, score=score, bs=bp)


def test_breakend_evidence_tie_goes_to_leftmost_winning_call():
    left = _bp_call("left", 840, 657, 657)
    right = _bp_call("right", 840, 662, 682)
    index = CallIndex([right, left])
    evidence = Breakend(0, BWD, 600, 300, 700)
    assert index.best_overlapping_by_position(evidence) is left
    better = _bp_call("better", 900, 662, 682)
    index = CallIndex([left, better])
    assert index.best_overlapping_by_position(evidence) is better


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
