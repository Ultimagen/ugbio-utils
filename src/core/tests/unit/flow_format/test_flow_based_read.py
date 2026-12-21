import os
import pickle
import tempfile
from os.path import join as pjoin
from pathlib import Path

import numpy as np
import pysam
import pytest
import ugbio_core.flow_format.flow_based_read as fbr
from ugbio_core.consts import DEFAULT_FLOW_ORDER


@pytest.fixture
def resources_dir():
    return Path(__file__).parent.parent.parent / "resources"


def test_matrix_from_qual_tp(resources_dir):
    data = list(pysam.AlignmentFile(pjoin(resources_dir, "chr9.sample.bam")))
    expected = pickle.load(open(pjoin(resources_dir, "matrices.trim.pkl"), "rb"))
    fbrs = [fbr.FlowBasedRead.from_sam_record(x, flow_order=DEFAULT_FLOW_ORDER, max_hmer_size=12) for x in data]
    for i, rec in enumerate(fbrs):
        assert rec.key.sum() == len(rec.record.query_sequence)
        if i < len(expected):
            assert np.allclose(expected[i], rec._flow_matrix)


def test_matrix_from_qual_tp_no_trim(resources_dir):
    data = list(pysam.AlignmentFile(pjoin(resources_dir, "chr9.sample.bam")))
    expected = pickle.load(open(pjoin(resources_dir, "matrices.pkl"), "rb"))
    fbrs = [
        fbr.FlowBasedRead.from_sam_record(x, flow_order=DEFAULT_FLOW_ORDER, max_hmer_size=12, spread_edge_probs=False)
        for x in data
    ]

    for i, rec in enumerate(fbrs):
        assert rec.key.sum() == len(rec.record.query_sequence)
        if i < len(expected):
            assert np.allclose(expected[i], rec._flow_matrix)


# test that spread probabilities on the first and last non-zero flow produces flat probabilities
# Since we read hmers 0-20 we expect P(0)=...P(20) = 1/21
def test_matrix_from_trimmed_read(resources_dir):
    data = list(pysam.AlignmentFile(pjoin(resources_dir, "trimmed_read.bam")))
    flow_based_read = fbr.FlowBasedRead.from_sam_record(
        data[0], flow_order=DEFAULT_FLOW_ORDER, max_hmer_size=20, spread_edge_probs=True
    )

    np.testing.assert_array_almost_equal(flow_based_read._flow_matrix[:, 2], np.ones(21) / 21, 0.0001)
    np.testing.assert_array_almost_equal(flow_based_read._flow_matrix[:, -1], np.ones(21) / 21, 0.0001)


@pytest.fixture
def flow_order():
    return "ACGT"


def test_generate_key_from_sequence_standard_nucleotides(flow_order):
    sequence = "AAGGTTCC"
    result = fbr.generate_key_from_sequence(sequence, flow_order)
    expected = np.array([2, 0, 2, 2, 0, 2])
    assert np.array_equal(result, expected)


def test_generate_key_from_sequence_non_standard_nucleotides(flow_order):
    sequence = "AAGGTTCCNN"
    result = fbr.generate_key_from_sequence(sequence, flow_order, non_standard_as_a=True)
    expected = np.array([2, 0, 2, 2, 0, 2, 0, 0, 2])
    assert np.array_equal(result, expected)


def test_generate_key_from_sequence_non_standard_nucleotides_exception(flow_order):
    sequence = "AAGGTTCCNN"
    with pytest.raises(ValueError):
        fbr.generate_key_from_sequence(sequence, flow_order, non_standard_as_a=False)


def test_generate_key_from_sequence_truncate(flow_order):
    sequence = "AAGGTTCC"

    result = fbr.generate_key_from_sequence(sequence, flow_order, truncate=1)
    expected = np.array([1, 0, 1, 1, 0, 1])

    assert np.array_equal(result, expected)


def test_generate_key_from_sequence_empty_sequence(flow_order):
    sequence = ""
    result = fbr.generate_key_from_sequence(sequence, flow_order)
    expected = np.array([])
    assert np.array_equal(result, expected)


def test_generate_key_from_sequence_terminated(flow_order):
    sequence = "AAGGTTCC"
    result = fbr.generate_key_from_sequence(sequence, flow_order, terminated=True)

    assert set(np.unique(result)).issubset({0, 1})
    assert result.sum() == len(sequence)

    expected = np.array([1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0])
    assert np.array_equal(result, expected)


def test_generate_key_from_sequence_terminated_and_truncate_raises(flow_order):
    sequence = "AAGGTTCC"
    with pytest.raises(ValueError):
        fbr.generate_key_from_sequence(sequence, flow_order, truncate=1, terminated=True)


def test_get_flow_matrix_column_for_base(resources_dir):
    data = list(pysam.AlignmentFile(pjoin(resources_dir, "chr9.sample.bam")))
    fbrs = [fbr.FlowBasedRead.from_sam_record(x, flow_order=DEFAULT_FLOW_ORDER, max_hmer_size=12) for x in data]
    for rec in fbrs:
        for i in range(len(str(rec.record.query_sequence))):
            assert rec.get_flow_matrix_column_for_base(i)[0] == str(rec.record.query_sequence)[i]
            if i > 12 and i < len(str(rec.record.query_sequence)) - 12:
                assert (
                    rec.key[rec.base_to_flow_mapping[i]] == np.argmax(rec.get_flow_matrix_column_for_base(i)[1])
                ) or np.max(rec.get_flow_matrix_column_for_base(i)[1]) < 0.9


def test_from_tuple_basic_functionality():
    """Test basic functionality of FlowBasedRead.from_tuple method."""
    # Test data
    read_name = "test_read_001"
    sequence = "ATCGATCGATCG"
    flow_order = DEFAULT_FLOW_ORDER
    max_hmer_size = 12

    # Create FlowBasedRead using from_tuple
    flow_read = fbr.FlowBasedRead.from_tuple(
        read_name=read_name, read=sequence, flow_order=flow_order, max_hmer_size=max_hmer_size
    )

    # Test basic attributes
    assert flow_read.read_name == read_name
    assert flow_read.seq == sequence.upper()
    assert flow_read.is_reverse is False
    assert flow_read.forward_seq == sequence.upper()
    assert flow_read._max_hmer == max_hmer_size
    assert flow_read.flow_order.startswith(flow_order)  # flow_order gets expanded to match key length
    assert flow_read.direction == "synthesis"

    # Test that key is generated correctly
    expected_key = fbr.generate_key_from_sequence(sequence.upper(), flow_order=flow_order)
    assert np.array_equal(flow_read.key, expected_key)

    # Test that flow2base is computed
    assert hasattr(flow_read, "flow2base")
    assert len(flow_read.flow2base) == len(flow_read.key)

    # Test that the read is valid
    assert flow_read.is_valid()

    # Test with different parameters
    custom_flow_order = "ACGT"
    custom_max_hmer = 8

    flow_read_custom = fbr.FlowBasedRead.from_tuple(
        read_name="custom_read",
        read="aaggttcc",  # lowercase to test uppercasing
        flow_order=custom_flow_order,
        max_hmer_size=custom_max_hmer,
    )

    assert flow_read_custom.seq == "AAGGTTCC"
    assert flow_read_custom._max_hmer == custom_max_hmer
    assert flow_read_custom.flow_order.startswith(custom_flow_order)  # flow_order gets expanded to match key length


def _tp_record(qual: str, tp_tag: str | None, mq: str | None = "@", old_tp: list | None = None):
    hd = "@HD\tVN:1.6" + (f"\tmq:{mq}" if mq is not None else "")
    n = len(qual)
    fields = ["r1", "0", "chr1", "1", "60", f"{n}M", "*", "0", "0", "A" * n, qual, "RG:Z:A"]
    if tp_tag is not None:
        fields.append(f"tp:Z:{tp_tag}")
    if old_tp is not None:
        fields.append("tp:B:c," + ",".join(str(x) for x in old_tp))
    sam = f"{hd}\n@SQ\tSN:chr1\tLN:1000\n@RG\tID:A\n" + "\t".join(fields) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".sam") as f:
        f.write(sam)
        f.flush()
        return next(iter(pysam.AlignmentFile(f.name, "r")))


# mq '@' = Q31. QUAL chars: 'D'=35 (>= 31), ':'=25 (< 31), '?'=30 (< 31), '@'=31 (>= 31, boundary)


def test_decode_tp_old_bc_format():
    rec = _tp_record("DDD:", None, mq=None, old_tp=[0, 1, -1, 1])
    assert fbr.decode_tp_tag(rec).tolist() == [0, 1, -1, 1]


def test_decode_tp_sparse_z():
    rec = _tp_record("DDDD:::?@:D:D::", "+--++0++")
    assert fbr.decode_tp_tag(rec).tolist() == [0, 0, 0, 0, 1, -1, -1, 1, 0, 1, 0, 0, 0, 1, 1]


def test_decode_tp_absent_is_zeros():
    rec = _tp_record("DDDD", None)
    assert fbr.decode_tp_tag(rec).tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize("tp_tag", ["+-", "+-+++", "+x+"])
def test_decode_tp_length_mismatch_or_bad_char(tp_tag):
    rec = _tp_record("DD:::", tp_tag)
    with pytest.raises(ValueError):
        fbr.decode_tp_tag(rec)


def test_decode_tp_absent_with_low_qual_raises():
    rec = _tp_record("DD:", None)
    with pytest.raises(ValueError):
        fbr.decode_tp_tag(rec)


def test_decode_tp_no_mq_raises():
    rec = _tp_record("DD:::", "+-+", mq=None)
    with pytest.raises(ValueError):
        fbr.decode_tp_tag(rec)


@pytest.mark.parametrize("mq", ["31", "@@", "\x7f"])
def test_decode_tp_invalid_mq_raises(mq):
    rec = _tp_record("DD:::", "+-+", mq=mq)
    with pytest.raises(ValueError):
        fbr.decode_tp_tag(rec)


def test_decode_tp_other_mq_char():
    # mq '?' = Q30: '?'(30) is not < 30 so it consumes nothing; ':'(25) does
    rec = _tp_record("D?:", "-", mq="?")
    assert fbr.decode_tp_tag(rec).tolist() == [0, 0, -1]


TESTDATA_V3 = "/data/bioin3230/testdata_v3"
REF_V3 = "/data/ref/Homo_sapiens_assembly38.fasta"
_V3_VALID = [
    "old55",
    "binned_mq31",
    "unbinned_mq31",
    "mixed_rg",
    "binned_mq30",
    "binned_mq36",
    "edge",
    "real_5_6_chr20",
]
_V3_INVALID = [
    "invalid_tp_too_short",
    "invalid_tp_leftover",
    "invalid_tp_bad_char",
    "invalid_no_mq",
    "invalid_mq_integer",
]


@pytest.mark.skipif(not os.path.exists(f"{TESTDATA_V3}/real_5_6_chr20.cram"), reason="testdata_v3 not available")
@pytest.mark.parametrize("name", _V3_VALID)
def test_decode_tp_testdata_v3(name):
    expected = {}
    for line in open(f"{TESTDATA_V3}/{name}.expected.tsv"):
        q, _, _, tp = line.rstrip("\n").split("\t")
        expected.setdefault(q, []).append([int(x) for x in tp.split(",")])
    seen = {}
    with pysam.AlignmentFile(f"{TESTDATA_V3}/{name}.cram", "rc", reference_filename=REF_V3) as cr:
        for rec in cr.fetch(until_eof=True):
            k = seen.get(rec.query_name, 0)
            seen[rec.query_name] = k + 1
            assert fbr.decode_tp_tag(rec).tolist() == expected[rec.query_name][k]
    assert sum(seen.values()) == sum(len(v) for v in expected.values())


@pytest.mark.skipif(not os.path.exists(f"{TESTDATA_V3}/real_5_6_chr20.cram"), reason="testdata_v3 not available")
@pytest.mark.parametrize("name", _V3_INVALID)
def test_decode_tp_testdata_v3_invalid_rejected(name):
    with pysam.AlignmentFile(f"{TESTDATA_V3}/{name}.cram", "rc", reference_filename=REF_V3) as cr:
        for rec in cr.fetch(until_eof=True):
            with pytest.raises(ValueError):
                fbr.decode_tp_tag(rec)


# Optional (network) integration: real 5.6 Sammer CRAM, header mq:@, compare tp_oracle.py on a region, e.g.
# s3://ultimagen-pipelines-380827583499-us-east-1-runs-data/jenkins-uploads/3024603388003/integration-main.239/2194/
#   3024603388003-20261214_1637/3024603388003-L13438-Z0145-CATGCTATAGCAATGAT/
#   3024603388003-L13438-Z0145-CATGCTATAGCAATGAT.cram
