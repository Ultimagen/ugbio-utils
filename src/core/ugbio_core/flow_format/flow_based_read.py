# Flow-based read/haplotype class
# This will be a class that would hold a read in flow base
from __future__ import annotations

import copy
import re
from enum import Enum
from itertools import cycle

import numpy as np
import pandas as pd
import pysam
from ugbio_core import array_utils as utils
from ugbio_core import dna_sequence_utils as dnautils
from ugbio_core import math_utils as phred
from ugbio_core.consts import DEFAULT_FLOW_ORDER

MINIMAL_CALL_PROB = 0.1
DEFAULT_FILLER = 0.0001


def get_bam_header(rgid: str | None = None, read_len_in_flows: int | None = None) -> pysam.AlignmentHeader:
    if rgid is None:
        rgid = "1"
    if read_len_in_flows is None:
        read_len_in_flows = 1
    dct = {
        "HD": {"VN": "0.1", "SO": "unsorted"},
        "RG": [{"ID": rgid, "FO": DEFAULT_FLOW_ORDER * read_len_in_flows, "PL": "ULTIMA", "SM": "NA12878"}],
    }

    header = pysam.AlignmentHeader.from_dict(dct)

    return header


def key2base(key: np.ndarray) -> np.ndarray:
    """
    Returns an array that for every flow outputs the last base output at the beginning of the flow

    Parameters
    ----------
    None

    Returns
    -------
    np.ndarray
            Array of the last output base BEFORE each flow (For instance for flows 01021 the output is -1 -1 0 0 2 )

    """

    n_reps_shifted = utils.shiftarray(key, 1, 0)
    flow2base = -1 + np.cumsum(n_reps_shifted)
    return flow2base


def get_flow_base(flow_order: str, desired_length: int) -> np.ndarray:
    """
    Given order of flows - what base corresponds to each flow

    Parameters
    ----------
    flow_order: str
            String of flow orders
    desired_length: int
            Needed length of flows
    Returns
    -------
    np.ndarray
            Array of bases
    """
    flow_order_array = np.tile(np.array(list(flow_order)), int(desired_length / len(flow_order)) + 1)
    flow_order_array = flow_order_array[:desired_length]
    return flow_order_array


def generate_key_from_sequence(
    sequence: str,
    flow_order: str,
    truncate: int | None = None,
    *,
    non_standard_as_a: bool = False,
    terminated: bool = False,
) -> np.ndarray:
    """Converts bases to flow order

    Parameters
    ----------
    sequence : str
        Input sequence (bases)
    flow_order : str
        Flow order
    truncate : int, optional
        maximal hmer to read
    non_standard_as_a: bool, optional
        Replace non-standard nucleotides with A (default: false)
    terminated: bool, optional
        If True, stop counting each hmer after the first base so that the
        maximal value in the output key is 1 (default: false).

    Returns
    -------
    np.ndarray
        sequence in key space

    Raises
    ------
    ValueError
        When  there are non-standard nucleotides, or when both ``truncate`` and
        ``terminated`` are provided.
    """
    if terminated and truncate:
        raise ValueError("`terminated` and `truncate` cannot both be set")

    # sanitize input
    sequence = sequence.upper()
    if bool(re.compile(r"[^ACGT]").search(sequence)):
        if non_standard_as_a:
            sequence = re.sub(r"[^ACGT]", "A", sequence)
        else:
            raise ValueError(
                "Input contains non ACGTacgt characters" + (f":\n{sequence}" if len(sequence) <= 100 else "")  # noqa: PLR2004
            )

    # process
    key: list[int] = []
    if not sequence:
        return np.array(key)
    pos = 0
    for base in cycle(flow_order):
        hcount = 0
        for i in range(pos, len(sequence)):
            if sequence[i] == base:
                hcount += 1
                if terminated:
                    break
            else:
                break
        else:
            key.append(hcount)
            break  # end of sequence

        key.append(hcount)
        pos += hcount
    if truncate:
        return np.clip(np.array(key), 0, truncate)
    return np.array(key)


def generate_sequence_from_key(key, flow_order=None, start=0, *, return_flow_indices=False):
    """
    Convert a list of counts (key) into a sequence of characters based on the specified flow order.

    Parameters
    ----------
    key : list of int
        A list of integers, each indicating how many times a character from the flow order is repeated.

    flow_order : list of str, optional

    start : int, optional
        The starting offset within the flow order. Default is 0.

    return_flow_indices : bool, optional
        If True, the function will return a tuple containing:
          1) The generated sequence (str).
          2) A list of integers (same length as the sequence) where each integer indicates
             the source flow index of the corresponding character in the sequence.
        Default is False.

    Returns
    -------
    str or tuple
        If return_flow_indices is False (default), returns only the generated sequence (str).
        If return_flow_indices is True, returns a tuple of:
          (generated_sequence_str, list_of_flow_indices).
    """
    if flow_order is None:
        flow_order = ["T", "G", "C", "A"]

    seq_chars = []
    flow_indices = []

    for i, count in enumerate(key):
        # Determine the character for this flow position, factoring in the 'start' offset
        current_char = flow_order[(start + i) % len(flow_order)]

        # Extend the sequence by 'count' copies of this character
        seq_chars.extend([current_char] * count)

        # If needed, track the flow index for each character
        if return_flow_indices:
            flow_index = start + i  # % len(flow_order)
            flow_indices.extend([flow_index] * count)

    sequence = "".join(seq_chars)

    if return_flow_indices:
        return sequence, np.array(flow_indices)

    return sequence


def decode_tp_tag(sam_record: pysam.AlignedSegment) -> np.ndarray:
    """Decode the tp tag of a record to a dense per-base int array (values -1, 0, +1).

    Supports the old format (tp:B:c, one value per base, no mq needed) and the sparse format
    (tp:Z). In the sparse format every base whose QUAL (phred) is below ``mq`` - a single
    Phred+33 character declared on the @HD header line (``@HD ... mq:@`` is Q31, ``mq:?`` is Q30) -
    consumes the next tp character:
    '+' -> +1, '-' -> -1, '0' (NaN) -> 0. Bases with QUAL >= mq are 0 and consume no character.
    An absent tp tag means all zeros (the @HD mq is still required).

    Raises
    ------
    ValueError
        If the sparse tp has a wrong number of characters (too short or leftover), contains a
        character other than '+', '-', '0', or the file has no (valid) @HD mq (an mq that is not exactly one
        character, e.g. the integer ``mq:31``, is invalid).
    """
    tp = sam_record.get_tag("tp") if sam_record.has_tag("tp") else None
    if tp is not None and not isinstance(tp, str):
        return np.array(tp, dtype=int)  # old tp:B:c format

    quals = sam_record.query_qualities
    n = len(quals) if quals is not None else 0
    mq_char = _get_header_mq(sam_record)
    if mq_char is None:
        raise ValueError(f"{sam_record.query_name}: sparse/missing tp requires @HD mq, which was not found")
    mq = ord(mq_char) - 33
    tp = tp or ""
    bad = set(tp) - {"+", "-", "0"}
    if bad:
        raise ValueError(f"{sam_record.query_name}: invalid characters in tp: {sorted(bad)}")
    dense = np.zeros(n, dtype=int)
    below = np.asarray(quals, dtype=int) < mq if n else np.zeros(0, dtype=bool)
    if int(below.sum()) != len(tp):
        raise ValueError(
            f"{sam_record.query_name}: tp length {len(tp)} != number of bases with "
            f"QUAL < mq={mq_char} (Q{mq}) ({int(below.sum())})"
        )
    if len(tp):
        chars = np.frombuffer(tp.encode("ascii"), dtype=np.uint8)
        dense[below] = np.where(chars == ord("+"), 1, np.where(chars == ord("-"), -1, 0))
    return dense


def _get_header_mq(sam_record: pysam.AlignedSegment) -> str | None:
    """Return the @HD mq value (file level) as its single Phred+33 character, or None if absent

    Raises ValueError if the value is not exactly one printable character ('!'..'~'), e.g. the integer form.
    """
    if sam_record.header is None:
        return None
    mq = sam_record.header.to_dict().get("HD", {}).get("mq")
    if mq is None:
        return None
    mq = str(mq)
    if len(mq) != 1 or not ("!" <= mq <= "~"):
        raise ValueError(f"{sam_record.query_name}: invalid @HD mq '{mq}': must be exactly one Phred+33 character")
    return mq


class SupportedFormats(Enum):
    CRAM = "cram"


class FlowBasedRead:
    """Class that helps working with flow based reads

    This is the class that allows for comparison between
    reads in flow base, applying error model, outputting uBAM etc.

    Attributes
    ----------
    read_name: str
        Read name
    seq: str
        Original read sequence
    key: np.ndarray
        sequence in flow base
    flow2base: np.ndarray
        position of the last output sequence base _before_ each flow for forward key
    flow_order: str
        sequence of flows
    _motif_size: int
        size of motif (left or right)
    _regressed_signal: np.ndarray
        Regressed signal array **binned relative to the error model**
    _max_hmer: int
        Maximal hmer
    base_to_flow_mapping: np.ndarray
        Map read base to the number of flow it was read
    Methods
    -------
    apply_cigar:
        Returns a new read with cigar applied (takes care of hard clipping and soft clipping)
    """

    key: np.ndarray
    flow_order: str
    cigar: list
    _max_hmer: int
    seq: str
    read_name: str
    is_reverse: bool
    start: int
    end: int
    flow2base: np.ndarray
    _motif_size: int
    _regressed_signal: np.ndarray
    base_to_flow_mapping: np.ndarray
    forward_seq: str
    direction: str
    _flow_matrix: np.ndarray

    def __init__(self, dct: dict):
        """Generic constructor

        Parameters
        ----------
        Receives key-value dictionary and sets the corresponding properties of the object

        Returns
        -------
        None
        """

        for k, v in dct.items():
            setattr(self, k, v)
        if not hasattr(self, "key"):
            raise AttributeError("Something is broken in the constructor, key is not defined")
        if not hasattr(self, "flow_order"):
            raise AttributeError("Something is broken in the constructor, flow_order is not defined")
        self.flow2base = key2base(self.key).astype(int)
        self.flow_order = "".join(get_flow_base(self.flow_order, len(self.key)))

        self._validate_seq()

    @classmethod
    def from_sam_record(
        cls,
        sam_record: pysam.AlignedSegment,
        flow_order: str = DEFAULT_FLOW_ORDER,
        max_hmer_size: int = 12,
        filler: float = DEFAULT_FILLER,
        min_call_prob: float = MINIMAL_CALL_PROB,
        *,
        spread_edge_probs=True,
        validate=False,
    ):
        """Constructor from BAM record using modern tp/t0 format

        Parameters
        ----------
        sam_record: pysam.AlignedSegment
            SAM record with tp/t0 tags
        flow_order: str
            Flow order sequence
        max_hmer_size: int
            Maximal reported hmer size
        filler: float
            The minimal probability to appear in the flow flow_matrix
        min_call_prob: float
            The minimal probability to be placed on the call
        spread_edge_probs: bool
            Should the error probabilities of the edge flows be smoothed (e.g. after trimming). Default - true
        validate: bool
            Will print number of illegal flows (in the tp). Default - false

        Returns
        -------
        FlowBasedRead
            FlowBasedRead object
        """
        dct = {}
        dct["record"] = sam_record
        dct["read_name"] = sam_record.query_name
        dct["seq"] = sam_record.query_sequence
        dct["is_reverse"] = sam_record.is_reverse
        if sam_record.is_reverse:
            dct["forward_seq"] = dnautils.revcomp(dct["seq"])
        else:
            dct["forward_seq"] = dct["seq"]

        # Generate key from sequence
        dct["key"] = generate_key_from_sequence(dct["seq"], flow_order=flow_order)

        dct["_max_hmer"] = max_hmer_size
        dct["flow_order"] = flow_order

        # Use modern tp/t0 format
        if sam_record.has_tag("t0"):
            t0 = sam_record.get_tag("t0")
        else:
            t0 = None
        if validate:
            print(str(sam_record.query_name) + ":", end=" ")
        flow_matrix = cls._matrix_from_qual_tp(
            dct["key"],
            np.array(sam_record.query_qualities, dtype=int),
            tp_tag=decode_tp_tag(sam_record),
            t0_tag=t0,
            fallback_filler=filler,
            min_call_prob=min_call_prob,
            max_hmer_size=max_hmer_size,
            spread_edge_probs=spread_edge_probs,
            validate=validate,
        )
        dct["_flow_matrix"] = flow_matrix

        dct["cigar"] = sam_record.cigartuples
        dct["start"] = sam_record.reference_start
        dct["end"] = sam_record.reference_end
        dct["direction"] = "reference"
        return cls(dct)

    @classmethod
    def _matrix_from_qual_tp(  # NOQA: PLR0915
        cls,
        key: np.ndarray,
        qual: np.ndarray,
        tp_tag: np.ndarray,
        t0_tag: np.ndarray | None = None,
        fallback_filler: float = DEFAULT_FILLER,
        min_call_prob: float = MINIMAL_CALL_PROB,
        max_hmer_size: int = 12,
        *,
        spread_edge_probs: bool = True,
        validate: bool = False,
    ) -> np.ndarray:
        """Fill flow matrix from the CRAM format data. Here is the description

        To fill the probability (P(i,j)) for call i for flow j
        QUAL values of the homopolymer output at flow j correspond to the probabilities
        of the errors that are defined by the tp tag.

        Example:

        Sequence  AAAAA
        QUAL      BCICB
        tp        -1, 1, 0, 1, -1

        This correspond to the probabilities of 4-mer (5-mer -1) and 6-mer (5-mer + 1)
        To calculate:
        P(4) = 2*PhredToProb('B') = 0.001,
        P(6) = 2*PhredToProb('C') = 0.0008,
        P(5) = max(1-sum(P(i)) for i != 5

        The values that are not mentioned are filled with `filler` value

        For the flows where the call is zero all the non-zero probabilities are initialized with filler
        If optional t0 tag is given, for the zero calls the P(1) = min(P_{left}, P_{right} ) where
        P_{left} and P_{right} are the qualities in t0 tag of the two non-zero neighboring flows

        See https://ultimagen.atlassian.net/wiki/spaces/AG/pages/1797324911/SAM+Format for more details.


        Parameters
        ----------
        key : np.ndarray
            Flow-space sequence (starting from the first flow of the flow order)
        qual : np.ndarray
            Quality array of the read
        tp_tag : np.ndarray
            tp tag of the read
        t0_tag : np.ndarray
            T0 tag of the read, optional
        fallback_filler : float
            Value to place as minimal probability, only in cases not being able to be guessed from the read
        min_call_prob: float
            The minimal value to place as the probability of the actual call
        max_hmer_size : int, optional
            Maximum hmer size that has a reported probability
        spread_edge_probs: bool, optional
            Should the error probabilities of the edge bases be smoothed (e.g. after trimming). Default - true
        validate: bool, optional
            Should the function validate the input. Default - false

        Returns
        -------
        np.ndarray
            max_hmer+1 x n_flows flow matrix
        """

        filler = cls._estimate_filler_value(qual, tp_tag, fallback_filler) / max_hmer_size
        flow_matrix = np.ones((max_hmer_size + 1, len(key))) * filler

        probs = phred.unphred(qual)
        if t0_tag is not None:
            # Handle both string and array formats for t0_tag
            if isinstance(t0_tag, str):
                t0_probs = phred.unphred_str(t0_tag)
            else:
                t0_probs = phred.unphred(t0_tag)

        # base_to_flow_index[i] is the flow number which read base i
        base_to_flow_index = np.repeat(np.arange(len(key)), key.astype(int))
        if t0_tag is not None:
            t0_on_flows = np.zeros(len(key))
            t0_on_flows[base_to_flow_index] = t0_probs
            left_neighbor = utils.idx_last_nz(key)
            right_neighbor = utils.idx_next_nz(key)
            left_prob = t0_on_flows[np.clip(left_neighbor, 0, None)]
            left_prob[left_neighbor < 0] = 0
            right_prob = t0_on_flows[np.clip(right_neighbor, None, len(key) - 1)]
            right_prob[right_neighbor >= len(key)] = 0
            flow_matrix[1, key == 0] = np.min(np.vstack((left_prob, right_prob)), axis=0)[key == 0]
            flow_matrix[1, (flow_matrix[1, :] / max_hmer_size <= 3 * filler) & (key == 0)] = filler
        # repeat each value k (hmer-size) k times, e.g [0, 1, 2, 1, 3] -> [1, 2, 2, 1, 3, 3, 3]
        # This results in hmer_sizes in base-space
        # Notice a trimmed hmer will result in the wrong original hmer-size
        hmer_sizes = np.repeat(key, key.astype(int))

        # place_to_locate[i] is the hmer-size which the probability in base[i] refers to
        # This size will be used to locate the probability in the flow-matrix
        place_to_locate = tp_tag + hmer_sizes

        place_to_locate = np.clip(place_to_locate, None, max_hmer_size)
        if spread_edge_probs:
            first_call = key[np.nonzero(key)[0][0]]
            place_to_locate[:first_call] = np.clip(place_to_locate[:first_call], 0, None)
            last_call = key[np.nonzero(key)[0][-1]]
            place_to_locate[last_call - 1 :] = np.clip(place_to_locate[last_call - 1 :], 0, None)
            # place_to_locate[0] = np.clip(place_to_locate[0], 0, None)
            # place_to_locate[-1] = np.clip(place_to_locate[-1], 0, None)

        if not np.all(place_to_locate >= 0):
            raise ValueError("Wrong position to place")
        flat_loc = np.ravel_multi_index((place_to_locate, base_to_flow_index), flow_matrix.shape)
        out = np.bincount(flat_loc, probs)
        flow_matrix.flat[flat_loc] = out[flat_loc]

        flow_matrix[np.clip(key, None, max_hmer_size), np.arange(flow_matrix.shape[1])] = 0
        total = np.sum(flow_matrix, axis=0)

        diff = np.clip(1 - total, min_call_prob, None)
        flow_matrix[np.clip(key, None, max_hmer_size), np.arange(flow_matrix.shape[1])] = diff
        if spread_edge_probs:
            first_call = np.nonzero(key)[0][0]
            flow_matrix[:, first_call] = 1 / (max_hmer_size + 1)
            last_call = np.nonzero(key)[0][-1]
            flow_matrix[:, last_call] = 1 / (max_hmer_size + 1)
        if validate:
            violations_tp = 0
            violations_qual = 0
            start_locations = np.cumsum(key)
            for i in start_locations[1:-2]:
                tp_take = tp_tag[i : i + hmer_sizes[i]]
                violations_tp += (tp_take != tp_take[::-1]).any()
                qual_take = qual[i : i + hmer_sizes[i]]
                violations_qual += (qual_take != qual_take[::-1]).any()

            print(f"Number of tp symmetry violations: {violations_tp}, qual symmetry violations: {violations_qual}")
        return flow_matrix

    @classmethod
    def from_sam_record_flow_matrix(
        cls,
        sam_record: pysam.AlignedSegment,
        flow_matrix=np.ndarray,
        flow_order: str = DEFAULT_FLOW_ORDER,
        max_hmer_size: int = 9,
    ):
        """Constructor from BAM record and error model. Sets `seq`, `r_seq`, `key`,
        `rkey`, `flow_order`, `r_flow_order` and `_flow_matrix` attributes

        Parameters
        ----------
        sam_record: pysam.AlignedSegment
            `The Sam record
        flow_matrix: np.ndarray
            Matrix of probabilities
        flow_order: str, optional
            Flow order - array of chars - base for each flow
        motif_size: int, optional
            Size of the motif
        max_hmer_size: int, optional
            Maximal reported hmer size

        Returns
        -------
        Object
        """
        dct = vars(cls.from_sam_record(sam_record, None, flow_order, max_hmer_size))

        dct["_flow_matrix"] = flow_matrix[:, : len(dct["key"])]
        return cls(dct)

    @classmethod
    def from_tuple(
        cls,
        read_name: str,
        read: str,
        flow_order: str = DEFAULT_FLOW_ORDER,
        max_hmer_size: int = 12,
    ):
        """Constructor from basic read parameters for simulation purposes.

        Creates an unaligned FlowBasedRead object from basic parameters.

        Parameters
        ----------
        read_name : str
            Name of the read
        read : str
            DNA sequence of the read
        flow_order : str, optional
            Flow order sequence, by default DEFAULT_FLOW_ORDER
        max_hmer_size : int, optional
            Maximum hmer size, by default 12

        Returns
        -------
        FlowBasedRead
            FlowBasedRead object constructed from the provided parameters
        """
        dct = {}
        dct["read_name"] = read_name
        dct["seq"] = read.upper()
        dct["is_reverse"] = False
        dct["forward_seq"] = dct["seq"]

        # Generate key from sequence
        dct["key"] = generate_key_from_sequence(dct["forward_seq"], flow_order=flow_order)

        dct["_max_hmer"] = max_hmer_size
        dct["flow_order"] = flow_order
        dct["direction"] = "synthesis"

        return cls(dct)

    def _validate_seq(self) -> None:
        """Validates that there are no hmers longer than _max_hmer

        Parameters
        ----------
        None

        Returns
        -------
        None. Sets attribute _validate
        """
        self._validate = ~np.any(self.key > (self._max_hmer - 1))

    @classmethod
    def _estimate_filler_value(cls, qual: np.ndarray, tp_tag: np.ndarray, fallback_filler: float) -> float:
        """Estimates the maximal reported quality from the read qualities

        Parameters
        ----------
        qual : np.ndarray
            Quality array of the read
        tp_tag : np.ndarray
            tp tag of the read
        fallback_filler : float
            If there are no zero calls, this value will be used

        Returns
        -------
        float
            The estimated filler value
        """
        if np.sum(tp_tag == 0) == 0:
            return fallback_filler
        max_qual: float = np.max(qual[tp_tag == 0])
        return float(phred.unphred(max_qual))

    def is_valid(self) -> bool:
        """Returns if the key is valid"""
        return self._validate

    def _fix_nan(self, flow_matrix: np.ndarray) -> np.ndarray:
        """Fixes cases when there is nan in the flow matrix.
        This is an ugly hack - we assume that nan come from cases when
        there is not enough data - currently we will them by 0.9 for P(R=i|H=i) and
        by 0.1 P(r=i+-1|H=i). The only exception is P(R=i|H=0) these missing data tend to
        come from the fact that such an insertion would require cycle skip that we do not allow

        Parameters
        ----------
        flow_matrix: np.ndarray
            Uncorrected flow matrix

        Returns
        -------
        np.ndarray
            Corrected matrix
        """
        gtr = self.key
        row, col = np.nonzero(np.isnan(flow_matrix))
        take = row == gtr[col]
        zeros = row == 0
        flow_matrix[row[take], col[take]] = 0.9
        flow_matrix[row[~take], col[~take]] = 0.1
        # missing data from P(|H=0) is coming from cycle skips
        flow_matrix[row[zeros], col[zeros]] = 0
        return flow_matrix

    def _get_phred_flow(self) -> np.ndarray:
        """
        Returns Quality of flow in Phred

        Parameters
        ----------
        None

        Returns
        -------
        np.ndarray
            Phred scaled **integer** qualities
        """

        tmp = np.max(self._flow_matrix, axis=0)
        high_conf = tmp == 1
        tmp = -10 * np.log10(1 - tmp)
        tmp[high_conf] = 60
        return tmp.astype(np.int8)

    def _matrix_to_qual_tp(
        self,
        min_qual: int = 2,
        max_qual: int = 60,
        min_call_prob: float = MINIMAL_CALL_PROB,
    ) -> tuple[np.ndarray, np.ndarray, str | None]:
        """Convert flow matrix back to tp/t0 format (reverse of _matrix_from_qual_tp)

        Parameters
        ----------
        min_qual : int, optional
            Minimum quality score to output, by default 2
        max_qual : int, optional
            Maximum quality score to output, by default 60
        min_call_prob : float, optional
            Minimum probability for the actual call, by default MINIMAL_CALL_PROB

        Returns
        -------
        tuple[np.ndarray, np.ndarray, str | None]
            (qual, tp_tag, t0_tag) where:
            - qual: Quality scores for each base
            - tp_tag: tp tag values (error offsets) as byte array
            - t0_tag: t0 tag values for zero flows as phred-encoded string (None if not needed)
        """
        if not hasattr(self, "_flow_matrix"):
            raise ValueError("Flow matrix not available")

        # Get base-to-flow mapping
        base_to_flow_index = np.repeat(np.arange(len(self.key)), self.key.astype(int))
        n_bases = len(base_to_flow_index)

        # Initialize output arrays
        qual = np.zeros(n_bases, dtype=int)
        tp_tag = np.zeros(n_bases, dtype=np.int8)  # byte array

        # Check if we need t0 tag (for zero flows)
        zero_flows = np.where(self.key == 0)[0]
        t0_probs = None
        if len(zero_flows) > 0:
            t0_probs = np.zeros(n_bases, dtype=float)

        # Process each base
        for base_idx in range(n_bases):
            flow_idx = base_to_flow_index[base_idx]
            hmer_size = self.key[flow_idx]

            if hmer_size == 0:
                # Zero flow - use t0 tag if available
                if t0_probs is not None:
                    # Get probability for hmer size 1 in this flow
                    prob_1 = self._flow_matrix[1, flow_idx] if self._flow_matrix.shape[0] > 1 else 1e-6
                    t0_probs[base_idx] = max(prob_1, 1e-6)
                tp_tag[base_idx] = 0
                qual[base_idx] = max_qual  # High quality for zero calls
                continue

            # Find the most probable error (non-call probability)
            flow_probs = self._flow_matrix[:, flow_idx]

            # Exclude the actual call probability
            error_probs = flow_probs.copy()
            if hmer_size < len(error_probs):
                error_probs[hmer_size] = 0

            # Find the most likely error
            max_error_idx = np.argmax(error_probs)
            max_error_prob = error_probs[max_error_idx]

            if max_error_prob > 0:
                # Calculate tp offset and quality
                tp_offset = max_error_idx - hmer_size
                tp_tag[base_idx] = tp_offset

                # Convert probability to quality score
                max_error_prob = np.maximum(max_error_prob, DEFAULT_FILLER)
                error_qual = phred.phred(max_error_prob)
                qual[base_idx] = error_qual
            else:
                # No significant error probability
                tp_tag[base_idx] = 0
                qual[base_idx] = max_qual

        # Convert t0 probabilities to phred-encoded string if needed
        t0_tag = None
        if t0_probs is not None:
            # Convert probabilities to quality scores, clamping to valid range
            t0_quals = np.maximum(t0_probs, DEFAULT_FILLER)
            # Convert quality scores directly to phred string
            t0_tag = phred.phred_str(t0_quals)

        return qual, tp_tag, t0_tag

    def to_record(
        self,
        hdr: pysam.AlignmentHeader | None = None,
    ) -> pysam.AlignedSegment:
        """Converts flowBasedRead into BAM record using modern tp/t0 format

        Parameters
        ----------
        hdr: pysam.AlignmentHeader
            Optional header

        Returns
        -------
        pysam.AlignedSegment
        """
        if hasattr(self, "record"):
            res = self.record
        else:
            res = pysam.AlignedSegment(hdr)
            res.query_sequence = self.seq
            res.query_name = self.read_name

        if hasattr(self, "_flow_matrix"):
            # Use modern tp/t0 format
            qual, tp_tag, t0_tag = self._matrix_to_qual_tp()

            # Set quality scores
            res.query_qualities = qual.tolist()

            # Set tp tag
            res.set_tag("tp", tp_tag.tolist())

            # Set t0 tag if needed
            if t0_tag is not None:
                res.set_tag("t0", t0_tag)  # t0_tag is already a string

        self.record = res
        return res

    def flow_matrix_to_list(self) -> list:
        """Returns flow matrix as a list of tuples

        Parameters
        ----------
        None

        Returns
        -------
        list
            List of tuples ordered by flow index then hmer
        """
        idcs = np.unravel_index(np.arange(self._flow_matrix.size), self._flow_matrix.T.shape)
        tups = [tuple(x) for x in np.vstack((idcs, np.ravel(self._flow_matrix.T))).T]
        return list(tups)

    def _left_clipped_flows(self, cigar: list | None = None) -> tuple:
        """Returns number of flows clipped from the left

        Parameters
        ----------
        cigar: list
            Optional cigar, if None - the object's cigar will be used

        Returns
        -------
        tuple (int, int)
            (fn, n) subtract n from the hmer count of flow fn, trim all flows before fn
        """
        if cigar is None:
            cigar = self.cigar
        if cigar[0][0] != 5:  # noqa: PLR2004
            return (0, 0)
        bases_clipped = cigar[0][1]
        stop_clip = np.argmax(self.flow2base + self.key >= bases_clipped)
        stop_clip_flow = stop_clip
        hmer_clipped = bases_clipped - self.flow2base[stop_clip] - 1

        return (stop_clip_flow, hmer_clipped)

    def _right_clipped_flows(self, cigar: list | None = None) -> tuple:
        """Returns number of flows clipped from the right

        Parameters
        ----------
        cigar: list
            Optional cigar, if None - the object's cigar will be used

        Returns
        -------
        tuple (int, int)
            (fn, n) subtract n from the hmer count of flow -fn-1, trim all flows after -fn-1
        """
        if cigar is None:
            cigar = self.cigar

        if cigar[-1][0] != 5:  # noqa: PLR2004
            return (0, 0)
        bases_clipped = cigar[-1][1]
        reverse_flow2base = key2base(self.key[::-1])

        stop_clip = np.argmax(reverse_flow2base + self.key[::-1] >= bases_clipped)
        hmer_clipped = bases_clipped - reverse_flow2base[stop_clip] - 1
        return (stop_clip, hmer_clipped)

    def apply_alignment(self) -> FlowBasedRead:  # noqa: C901, PLR0912 #TODO: refactor
        """Applies alignment (inversion / hard clipping ) to the flowBasedRead

        Parameters
        ----------
        None

        Returns
        -------
        New FlowBasedRead with
        Modifies `key`, `_flow_matrix`, `flow2base`, `flow_order` attributes
        """
        if not hasattr(self, "cigar"):
            raise AttributeError("Only aligned read can be modified")
        attrs_dict = vars(self)
        other = FlowBasedRead(copy.deepcopy(attrs_dict))
        if other.is_reverse and self.direction != "reference":
            if hasattr(other, "_flow_matrix"):
                other._flow_matrix = other._flow_matrix[:, ::-1]

            other.key = other.key[::-1]
            other.flow2base = key2base(other.key)
            other.flow_order = dnautils.revcomp(other.flow_order)

            if hasattr(other, "_regressed_signal"):
                other._regressed_signal = other._regressed_signal[::-1]

        clip_left, left_hmer_clip = other._left_clipped_flows()
        clip_right, right_hmer_clip = other._right_clipped_flows()

        if not (left_hmer_clip >= 0 and right_hmer_clip >= 0):
            raise ValueError("Some problem with hmer clips")
        original_length = len(other.key)
        other.key[clip_left] -= left_hmer_clip
        if hasattr(other, "_regressed_signal"):
            other._regressed_signal[clip_left] -= left_hmer_clip
        # if no flows left on the left hmer - truncate it too

        shift_left = True
        if clip_left >= 0 or left_hmer_clip >= 0:
            while other.key[clip_left] == 0:
                clip_left += 1
                shift_left = False

        other.key[-1 - clip_right] -= right_hmer_clip
        if hasattr(other, "_regressed_signal"):
            other._regressed_signal[-1 - clip_right] -= left_hmer_clip

        shift_right = True
        if clip_right >= 0 or right_hmer_clip >= 0:
            while other.key[-1 - clip_right] == 0:
                shift_right = False
                clip_right += 1

        other.key = other.key[clip_left : original_length - clip_right]
        if hasattr(other, "_regressed_signal"):
            other._regressed_signal = other._regressed_signal[clip_left : original_length - clip_right]
        other.flow2base = other.flow2base[clip_left : original_length - clip_right]
        other.flow_order = other.flow_order[clip_left : original_length - clip_right]

        if hasattr(other, "_flow_matrix"):
            other._flow_matrix = other._flow_matrix[:, clip_left : original_length - clip_right]

            if shift_left:
                other._flow_matrix[:, 0] = utils.shiftarray(other._flow_matrix[:, 0], -left_hmer_clip, 0)
            if shift_right:
                other._flow_matrix[:, -1] = utils.shiftarray(other._flow_matrix[:, -1], -right_hmer_clip, 0)
        other.direction = "reference"
        return other

    def _key2str(self):
        return "".join(np.repeat(self.flow_order, self.key))

    def haplotype_matching(self, read: FlowBasedRead) -> np.float64:  # noqa: C901 #TODO: refactor. too complex
        """Returns log likelihood for the match of the read and the haplotype.
        Both the haplotype and the read flow matrices should be aligned in the reference direction.
        It is assumed that haplotype does not have probabilities.

        Parameters
        ----------
            read: FlowBasedRead
                flow based read **after `apply_alignment`**.
        Returns
        -------
        np.float64
            Log likelihood of the match
        """
        if not (self.direction == read.direction and self.direction == "reference"):
            raise ValueError("Only reads aligned to the reference please")

        if not (self.start <= read.start and self.end >= read.end):
            raise ValueError("Read alignment should be contained in the haplotype")

        hap_locs = np.array([x[0] for x in self.record.get_aligned_pairs(matches_only=True)])
        ref_locs = np.array([x[1] for x in self.record.get_aligned_pairs(matches_only=True)])
        hap_start_loc = hap_locs[np.searchsorted(ref_locs, read.start)]
        hap_end_loc = hap_locs[np.searchsorted(ref_locs, read.end - 1)]

        left_clip = hap_start_loc
        right_clip = len(self.seq) - hap_end_loc - 1
        right_clip = max(0, right_clip)

        clipping = []
        if left_clip > 0:
            clipping.append((5, left_clip))
        clipping.append((0, len(read.seq)))
        if right_clip > 0:
            clipping.append((5, right_clip))

        if left_clip < 0 or right_clip < 0 or left_clip >= len(self.seq) or right_clip >= len(self.seq):
            return 1

        if self.key.max() >= 9:  # noqa: PLR2004
            return -np.inf

        clip_left, left_hmer_clip = self._left_clipped_flows(clipping)
        clip_right, right_hmer_clip = self._right_clipped_flows(clipping)

        if abs(left_hmer_clip) >= 11 or abs(right_hmer_clip) >= 11:  # noqa: PLR2004
            raise ValueError("Weird hmer_clip")
        if clip_left >= len(self.key) or clip_right >= len(self.key):
            return -np.inf

        if not (left_hmer_clip >= 0 and right_hmer_clip >= 0):
            raise ValueError("Some problem with hmer clips")
        key = self.key.copy()
        original_length = len(key)
        clip_left = max(clip_left - 4, 0)
        clip_right = min(original_length, original_length - clip_right + 4)
        key = key[clip_left:clip_right]
        flow_order = self.flow_order[clip_left:clip_right]
        starting_points = np.nonzero(flow_order == read.flow_order[0])[0]
        starting_points = starting_points[starting_points + len(read.key) <= len(key)]
        best_alignment = -np.inf
        for start_point in starting_points:
            fetch = np.log10(
                read._flow_matrix[
                    np.clip(
                        key[start_point : start_point + len(read.key)],
                        None,
                        read._flow_matrix.shape[0] - 1,
                    ),
                    np.arange(len(read.key)),
                ]
            )[1:-1].sum()
            best_alignment = max(fetch, best_alignment)
        return best_alignment

    def base_to_flow(self, base: int) -> int:
        """Returns the flow at which the read base base is sequenced

        Parameters
         ----------
         base: int
             Number of the read base

         Returns
         -------
         int
             Flow of the base
        """
        if hasattr(self, "base_to_flow_mapping"):
            return self.base_to_flow_mapping[base]
        self.base_to_flow_mapping = np.repeat(np.arange(len(self.key)), self.key.astype(int))
        return self.base_to_flow_mapping[base]

    def get_flow_matrix_column_for_base(self, base: int) -> tuple[str, np.ndarray]:
        """Returns the flow matrix column for the base

        Parameters
        ----------
        base: int
            Number of the read base

        Returns
        -------
        tuple[str,np.ndarray]
            The flow nucleotide and the flow matrix column
        """
        return self.flow_order[self.base_to_flow(base)], self._flow_matrix[:, self.base_to_flow(base)]


def get_haplotype_by_read_matrix(haplotypes: list, reads: list) -> np.ndarray:
    """Matrix of likelihoods of reads from each haplotype

    Parameters
    ----------
    haplotypes: list
        List of haplotypes (n_hap FlowBasedReads)
    reads: list
        List of reads (n_reads FlowBasedReads)

    Returns
    -------
    n_hapxn_reads matrix of likelihood log(P(read|hap)
    """

    n_hap = len(haplotypes)
    n_reads = len(reads)
    result = np.zeros((n_hap, n_reads))
    for i in range(n_hap):
        for j in range(n_reads):
            result[i, j] = haplotypes[i].haplotype_matching(reads[j])
    return result


def _extract_location(block: str) -> str:
    """Extracts locus from the string

    Parameters
    ----------
    block: str
        Whole block extracted by `parse_haplotype_matrix_file`

    Returns
    -------
    str: chrom:start-end
    """

    return block.split("\n", maxsplit=1)[0].strip()


def _parse_active_region(block: str) -> list:
    """Parses single haplotype,read, matrix block and returns a
    list of probability matrices by sample

    Parameters
    ----------
    block: str
        Parses a block from the output of HaplotypeCaller

    Returns
    -------
    list
    """
    haplotype_start = block.index(">> Haplotypes")
    haplotype_end = block.index(">> Sample")
    haplotypes = _parse_haplotypes(block[haplotype_start:haplotype_end])
    sample_starts = [x.start() for x in re.finditer(r">> Sample", block)]
    sample_ends = sample_starts[1:] + [len(block)]
    sample_locs = zip(sample_starts, sample_ends, strict=False)

    return [_parse_sample(block[x[0] : x[1]], haplotypes) for x in sample_locs]


def _parse_haplotypes(haplotype_block: str) -> pd.Series:
    """Parses haplotype block and returns pd.Series

    Parameters
    ----------
    haplotype_block: str
        String starting with `>> Haplotypes`

    Returns
    -------
    pd.Series
        Series named `sequence` with the number of haplotype as  an index
    """
    lines = [x.strip() for x in haplotype_block.split("\n") if x and not x.startswith(">")]
    idx = [int(x.split()[0]) for x in lines]
    seq = [x.split()[1] for x in lines]

    return pd.Series(data=seq, index=idx, name="sequence")


def _parse_sample(sample_block: str, haplotypes: pd.Series) -> pd.DataFrame:
    """Parse sample block and return a single haplotypexread dataframe for the prob. matrix

    Parameters
    ----------
    sample_block: str
        String of a sample block
    haplotypes: pd.Series
        haplotype sequence series

    Returns
    -------
    pd.DataFrame
    """
    reads_start = sample_block.index(">>> Reads")
    reads_end = sample_block.index(">>> Matrix")
    try:
        full_matrix_start = sample_block.index(">>> Read->Haplotype in Full")
    except ValueError:
        full_matrix_start = None

    reads = [x for x in sample_block[reads_start:reads_end].split("\n") if x and not x.startswith(">")]
    read_names = [x.strip().split()[1] for x in reads]
    if full_matrix_start is None:
        matrix = [x for x in sample_block[reads_end:].split("\n") if x and not x.startswith(">")]
    else:
        matrix = [x for x in sample_block[reads_end:full_matrix_start].split("\n") if x and not x.startswith(">")]
    array = np.vstack([np.fromstring(x, dtype=float, sep=" ") for x in matrix])
    result = pd.DataFrame(data=array, index=haplotypes.index, columns=read_names)
    result["sequence"] = haplotypes
    return result


def parse_haplotype_matrix_file(filename: str) -> dict:
    """Parses a file that contains haplotype matrices, return
    dictionary by location of haplotype x read matrix

    Parameters
    ----------
    filename: str
        File name

    Returns
    -------
    dict
    """
    with open(filename, encoding="latin-1") as fid:
        filecontents = fid.read()
    blocks = [x for x in re.split(r"> Location ", filecontents) if x]

    locations = [_extract_location(x) for x in blocks]
    block_dfs = [_parse_active_region(x) for x in blocks]
    return dict(zip(locations, block_dfs, strict=False))
