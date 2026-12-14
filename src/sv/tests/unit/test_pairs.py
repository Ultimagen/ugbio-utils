"""Read pair concordance for REFPAIR: fragment size estimation and insert size bounds."""

from ugbio_sv.metrics import LibraryMetrics
from ugbio_sv.pairs import Alignment, PairConcordance, estimate_fragment_size, insert_size_bounds


def _aln(start, cigar, *, negative, mate_start, mate_negative, mate_cigar=None, tid=0, mate_tid=0):
    return Alignment(
        tid=tid,
        start=start,
        cigar=tuple(cigar),
        negative=negative,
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
