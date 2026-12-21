"""Candidate calls: the overlap index used for evidence allocation, breakend ALT parsing and input errors."""

import tempfile

import pysam
import pytest
from ugbio_sv.breakpoints import BND_ALT, breakpoint_ranges
from ugbio_sv.calls import Call, CallIndex, parse_breakend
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
    m = BND_ALT.match(alt)
    assert m is not None
    assert (m.group("chrom"), int(m.group("pos"))) == (chrom, pos)


def _records(*lines: str) -> list[pysam.VariantRecord]:
    header = [
        "##fileformat=VCFv4.2",
        "##contig=<ID=chr1,length=10000>",
        "##contig=<ID=chr2,length=10000>",
        '##INFO=<ID=MATEID,Number=.,Type=String,Description="x">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".vcf") as handle:
        handle.write("\n".join([*header, *("\t".join(line.split()) for line in lines)]) + "\n")
        handle.flush()
        with pysam.VariantFile(handle.name) as vcf:
            return list(vcf)


@pytest.mark.parametrize(
    ("lines", "error"),
    [
        (["chr2 100 a A A[chr1:200[ 50 . MATEID=b"], "a: contig 'chr2' of the candidate VCF is not in the reference"),
        (["chr1 100 a A A[chr2:200[ 50 . MATEID=b"], "a: contig 'chr2' of the candidate VCF is not in the reference"),
        (["chr1 100 a A A. 50 . .", "chr1 300 a A A. 50 . ."], "breakpoint_ranges needs unique record IDs"),
    ],
)
def test_input_errors(lines, error):
    """Contigs the reference lacks (the call's or the ALT partner's) and duplicate record IDs are rejected."""
    records = _records(*lines)
    with pytest.raises(ValueError, match=error):
        for rec in records:
            parse_breakend(rec, {"chr1": 0})
        breakpoint_ranges(records, unpartnered=True)
