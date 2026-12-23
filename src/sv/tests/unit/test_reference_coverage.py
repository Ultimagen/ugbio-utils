"""annotate_reference_coverage: REF / REFPAIR are the fragments at the break that do not support the call."""

from types import SimpleNamespace

from ugbio_sv.annotate import annotate_reference_coverage
from ugbio_sv.geometry import FWD, Breakend


class _Scan:
    def __init__(self, category, reads, pairs):
        self.category = category
        self._reads, self._pairs = reads, pairs

    def spans(self, tid, first, last):
        def overlapping(rows):
            return [s for s in rows if s[0] <= last and s[1] > first]

        return overlapping(self._reads), overlapping(self._pairs)


def _ann(start, end, support, n_samples=1):
    return SimpleNamespace(
        bs=SimpleNamespace(local=Breakend(0, FWD, start, start, end)),
        fmt=[{} for _ in range(n_samples)],
        info={},
        support_names=support,
    )


def test_fragments_count_once_and_support_is_not_reference():
    """Overlapping mates and a read with its supplementary count once; supporting fragments are not counted; a pair
    whose read is also across the break is a read (REF), not REFPAIR."""
    reads = [
        (90, 120, "mates"),
        (95, 130, "mates"),  # the other mate, overlapping
        (80, 110, "split"),
        (100, 140, "split"),  # its supplementary
        (50, 150, "support"),
        (60, 101, "pair_and_read"),
    ]
    pairs = [(70, 200, "pair"), (101, 300, "pair_and_read"), (90, 200, "support")]
    ann = _ann(100, 100, [{"support"}])
    annotate_reference_coverage(ann, [_Scan(0, reads, pairs)])
    assert (ann.fmt[0]["REF"], ann.fmt[0]["REFPAIR"]) == (3, 1)
    assert (ann.info["REF"], ann.info["REFPAIR"]) == (3, 1)


def test_the_position_with_the_fewest_fragments_is_used():
    """Over the break interval, REF and REFPAIR come from the position with the fewest fragments."""
    reads = [(90, 105, "a"), (90, 105, "b"), (90, 105, "d"), (104, 120, "c")]
    pairs = [(103, 130, "p")]
    ann = _ann(100, 110, [set()])
    annotate_reference_coverage(ann, [_Scan(0, reads, pairs)])
    # 100: a, b, d; 103: a, b, d + p; 104: a, b, d, c + p; 105..110: c + p
    assert (ann.fmt[0]["REF"], ann.fmt[0]["REFPAIR"]) == (1, 1)


def test_files_of_one_sample_are_merged_by_name():
    """Two files of one sample: a fragment in both counts once; a sample with no file gets 0."""
    one = _Scan(0, [(90, 120, "x"), (90, 120, "y")], [])
    two = _Scan(0, [(90, 120, "x")], [])
    ann = _ann(100, 100, [set(), set()], n_samples=2)
    annotate_reference_coverage(ann, [one, two])
    assert [(f["REF"], f["REFPAIR"]) for f in ann.fmt] == [(2, 0), (0, 0)]
