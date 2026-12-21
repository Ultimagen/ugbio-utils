"""LibraryMetrics: insert size histogram, its trimming and the concordant fragment size range."""

import numpy as np
import pysam
from ugbio_sv.metrics import LibraryMetrics, _median, insert_size_bounds


def test_histogram_median_matches_htsjdk():
    assert _median(np.array([1, 2, 3, 4]), np.array([1, 1, 1, 1])) == 2.5
    assert _median(np.array([1, 2, 3]), np.array([1, 5, 1])) == 2
    assert _median(np.array([3, 1, 2]), np.array([1, 1, 2])) == 2  # unsorted values
    assert _median(np.array([7]), np.array([1])) == 7


def test_finalise_trims_insert_histogram_to_median_plus_10_mad():
    # 10 of 2110 pairs at 5000 are above the 99.75% quantile: without the trimming the range would end at 5000
    m = LibraryMetrics(insert_sizes={**dict.fromkeys(range(290, 311), 100), 5000: 10})
    m.finalise()
    assert (m.min_fragment_size, m.max_fragment_size) == (290, 310)


def test_insert_size_bounds_inverse_cdf():
    sizes, counts = np.array([100, 200, 300]), np.array([1, 98, 1])
    assert insert_size_bounds(sizes, counts, 0.99) == (100, 300)
    assert insert_size_bounds(sizes, counts, 0.9) == (200, 200)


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


def test_insert_size_histogram_uses_second_of_pair_fr():
    header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 10_000}]})
    m = LibraryMetrics()
    r1 = _segment(header, flag=1 | 2 | 32 | 64, pos=100, mpos=300, tlen=300)
    r2 = _segment(header, flag=1 | 2 | 16 | 128, pos=300, mpos=100, tlen=-300)
    m.add_read(r1)
    m.add_read(r2)
    assert m.insert_sizes == {300: 1}
    assert m.read_pairs == 1


def test_duplicates_are_not_counted_in_pct_chimeras():
    header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 10_000}]})
    m = LibraryMetrics()
    chimeric = _segment(header)
    chimeric.set_tag("SA", "chr1,5000,+,100M,60,0;")
    duplicate = _segment(header, flag=1024)
    duplicate.set_tag("SA", "chr1,5000,+,100M,60,0;")
    for read in (chimeric, _segment(header), duplicate):
        m.add_read(read)
    assert (m.chimeras, m.chimeras_denominator) == (1, 2)
