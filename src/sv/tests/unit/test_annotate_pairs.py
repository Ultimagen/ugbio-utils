"""sv_annotate read pair concordance for REFPAIR: the fragment size of a pair and the concordant range."""

import pysam
import pytest
from ugbio_sv.annotate import PairConcordance, fragment_size
from ugbio_sv.metrics import LibraryMetrics

PAIR_HEADER = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 10_000}, {"SN": "chr2", "LN": 10_000}]})


def _pair_read(pos, cigar, *, reverse, mate_pos, mate_reverse, mc=None, mate_tid=0):
    """A paired record at 1-based ``pos`` with its mate at 1-based ``mate_pos``."""
    a = pysam.AlignedSegment(PAIR_HEADER)
    a.query_name = "r"
    a.flag = 1 | (16 if reverse else 0) | (32 if mate_reverse else 0) | (128 if reverse else 64)
    a.reference_id, a.reference_start, a.cigarstring = 0, pos - 1, cigar
    a.next_reference_id, a.next_reference_start = mate_tid, mate_pos - 1
    if mc is not None:
        a.set_tag("MC", mc)
    return a


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        # no MC: a forward read assumes the mate has its read length
        (_pair_read(1000, "100M", reverse=False, mate_pos=1300, mate_reverse=True), 1399 - 1000 + 1),
        (_pair_read(1000, "5H95M", reverse=False, mate_pos=1300, mate_reverse=True), 1399 - 995 + 1),
        # a reverse read takes the mate start
        (_pair_read(1300, "100M", reverse=True, mate_pos=1000, mate_reverse=False), 1399 - 1000 + 1),
        # MC: unclipped start 995, mate unclipped end 1300 + 90 - 1 + 10
        (_pair_read(1000, "5S95M", reverse=False, mate_pos=1300, mate_reverse=True, mc="90M10S"), 1399 - 995 + 1),
        (_pair_read(1300, "100M", reverse=True, mate_pos=1005, mate_reverse=False, mc="5S95M"), 1399 - 1000 + 1),
        # not FR on one contig
        (_pair_read(1000, "100M", reverse=False, mate_pos=1300, mate_reverse=False), 0),
        (_pair_read(1000, "100M", reverse=False, mate_pos=1300, mate_reverse=True, mate_tid=1), 0),
    ],
)
def test_fragment_size(read, expected):
    assert fragment_size(read) == expected


def test_pair_concordance_uses_the_fragment_size_range():
    m = LibraryMetrics(insert_sizes=dict.fromkeys(range(200, 401), 10), max_read_length=150, read_pairs=1)
    m.finalise()
    conc = PairConcordance(m)
    assert 200 <= conc.min_fragment < 205 and 395 < conc.max_fragment <= 400
    assert conc.max_concordant_fragment_size == conc.max_fragment
    assert conc.is_concordant(_pair_read(1000, "100M", reverse=False, mate_pos=1200, mate_reverse=True))  # fragment 300
    assert not conc.is_concordant(_pair_read(1000, "100M", reverse=False, mate_pos=5000, mate_reverse=True))
