"""LibraryMetrics: the chimeric read counts (Picard PCT_CHIMERAS)."""

import pysam
from ugbio_sv.metrics import LibraryMetrics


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


def test_pct_chimeras_counts_supplementary_and_discordant_pairs():
    """A read with an SA tag and a pair on two contigs are chimeric; an FR pair is not; secondary, supplementary and
    unmapped records are not counted."""
    header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 10_000}, {"SN": "chr2", "LN": 10_000}]})
    m = LibraryMetrics()
    split = _segment(header)
    split.set_tag("SA", "chr1,5000,+,100M,60,0;")
    fr1 = _segment(header, name="fr", flag=1 | 2 | 32 | 64, pos=100, mpos=300, tlen=300)
    fr2 = _segment(header, name="fr", flag=1 | 2 | 16 | 128, pos=300, mpos=100, tlen=-300)
    other = _segment(header, name="tr", flag=1 | 32 | 64, pos=100, mpos=300)
    other.next_reference_id = 1
    skipped = [_segment(header, flag=256), _segment(header, flag=2048), _segment(header, flag=4)]
    for read in (split, fr1, fr2, other, *skipped):
        m.add_read(read)
    assert (m.chimeras, m.chimeras_denominator) == (2, 4)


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
