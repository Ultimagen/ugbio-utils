"""CIGAR parsing."""

from ugbio_sv.geometry import parse_cigar


def test_unknown_cigar_parses_empty():
    assert parse_cigar("*") == []
