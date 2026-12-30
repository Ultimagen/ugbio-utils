#!/env/python
# Copyright 2023 Ultima Genomics Inc.
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
# DESCRIPTION
#    Run single read SNV quality recalibration training
# CHANGELOG in reverse chronological order


from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from ugbio_core.logger import logger
from ugbio_featuremap.featuremap_to_dataframe import ALT_ALLELE_CATS, REF_ALLELE_CATS
from ugbio_featuremap.featuremap_utils import FeatureMapFields
from ugbio_featuremap.filter_dataframe import (
    KEY_FILTERS,
    KEY_NAME,
    KEY_TYPE,
    KEY_VALUES,
    METHOD_RANDOM,
    TYPE_DOWNSAMPLE,
    TYPE_FUNNEL,
    TYPE_PASS,
    TYPE_QUALITY,
    TYPE_RAW,
    TYPE_REGION,
)

from ugbio_srsnv.split_manifest import (
    SPLIT_MODE_SINGLE_MODEL_CHROM_VAL,
    SPLIT_MODE_SINGLE_MODEL_READ_HASH,
    assign_single_model_chrom_val_role,
    assign_single_model_read_hash_role,
    build_single_model_chrom_val_manifest,
    build_single_model_read_hash_manifest,
    build_split_manifest,
    load_split_manifest,
    save_split_manifest,
    validate_manifest_against_regions,
)
from ugbio_srsnv.srsnv_utils import (
    MAX_PHRED,
    all_models_predict_proba,
    get_filter_ratio,
    polars_to_pandas_efficient,
    prob_to_phred,
    recalibrate_snvq_kde,
)

FOLD_COL = "fold_id"
LABEL_COL = "label"
# featuremap_to_dataframe adds a per-row importance weight when its downsample drops rows (only the
# downsampled positive set gets it). It is consumed by the DeepSRSNV recalibration, not by this trainer.
SAMPLE_WEIGHT_COL = "sample_weight"
CHROM = FeatureMapFields.CHROM.value
POS = FeatureMapFields.POS.value
REF = FeatureMapFields.REF.value
ALT = FeatureMapFields.ALT.value
X_ALT = FeatureMapFields.X_ALT.value
X_HMER_REF = FeatureMapFields.X_HMER_REF.value
X_HMER_ALT = FeatureMapFields.X_HMER_ALT.value
MQUAL = FeatureMapFields.MQUAL.value
SNVQ = FeatureMapFields.SNVQ.value
SNVQ_RAW = SNVQ + "_RAW"

PROB_ORIG = "prob_orig"
PROB_RECAL = "prob_recal"
PROB_RESCALED = "prob_rescaled"
PROB_TRAIN = "prob_train"
PROB_FOLD_TMPL = "prob_fold_{k}"
SPLIT_ROLE_COL = "split_role"

FILTERS_FULL_OUTPUT = "filters_full_output"
FILTERS_RANDOM_SAMPLE = "filters_random_sample"

EDIT_DIST_FEATURES = [
    FeatureMapFields.EDIST.value,
    FeatureMapFields.HAMDIST.value,
    FeatureMapFields.HAMDIST_FILT.value,
]

pl.enable_string_cache()


# ───────────────────────── parsers ────────────────────────────


def _count_bases_in_interval_list(path: str) -> int:
    """
    Count the total number of bases in an interval_list file.

    Interval_list files use 1-based closed coordinates, so the
    number of bases in each interval is ``end - start + 1``.

    Parameters
    ----------
    path : str
        Path to the interval_list file.

    Returns
    -------
    int
        Total number of bases across all intervals.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    """
    return sum(end - start + 1 for _chrom, start, end in _iter_intervals(path))


def _iter_intervals(path: str):
    """Yield the disjoint union of an interval_list/.bed file as ``(chrom, start, end)`` (1-based closed).

    Overlapping and adjacent intervals are merged (per contig, sorted; contigs in first-appearance order), the
    same normalization ``featuremap_to_dataframe --per-class-counts-regions`` applies to the FP numerators, so
    a repeated or overlapping interval cannot inflate the opportunity denominators (bases, homopolymer runs,
    STR loci) relative to the FP counts. For an already-disjoint, non-adjacent list this yields the input
    intervals unchanged (sorted).
    """
    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for chrom, start, end in _iter_raw_intervals(path):
        if end >= start:
            by_chrom.setdefault(chrom, []).append((start, end))
    for chrom, ivs in by_chrom.items():
        ivs.sort()
        cur_start, cur_end = ivs[0]
        for start, end in ivs[1:]:
            if start <= cur_end + 1:
                cur_end = max(cur_end, end)
            else:
                yield chrom, cur_start, cur_end
                cur_start, cur_end = start, end
        yield chrom, cur_start, cur_end


def _is_interval_list_file(path: str, opener) -> bool:
    """True for a Picard interval_list: ``.interval_list[.gz]`` name or an ``@`` header (header precedes records)."""
    if path.endswith((".interval_list", ".interval_list.gz")):
        return True
    with opener(path, mode="rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("@"):
                return True
            if line.strip() and not line.startswith(("#", "track", "browser")):
                return False
    return False


def _iter_raw_intervals(path: str):
    """Yield ``(chrom, start, end)`` (1-based closed) for each interval line of an interval_list or BED file.

    Format rule (identical to ``featuremap_to_dataframe._load_count_regions``, which counts the FP numerators over
    the same regions): Picard interval_list (1-based closed) when the name ends in ``.interval_list`` /
    ``.interval_list.gz`` or the file has an ``@`` header line; otherwise BED (0-based half-open), normalized to
    1-based closed (start+1). Optional ``.gz``.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    number_of_fields = 3
    opener = gzip.open if path.endswith(".gz") else open
    is_bed = not _is_interval_list_file(path, opener)
    with opener(path, mode="rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(("@", "#", "track", "browser")) or not line.strip():
                continue
            fields = line.rstrip().split("\t")
            if len(fields) < number_of_fields:
                continue
            start = int(fields[1]) + 1 if is_bed else int(fields[1])  # normalize BED to 1-based
            yield fields[0], start, int(fields[2])


_ACGT_CODES = np.frombuffer(b"ACGT", dtype=np.uint8)
_ACGT_SET = frozenset(int(c) for c in _ACGT_CODES)


def _seq_codes(seq: str) -> np.ndarray:
    """Uppercased sequence as a uint8 array (one byte per base)."""
    return np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)


def _run_length_from(flags: np.ndarray) -> np.ndarray:
    """For each position x, the number of consecutive True values in ``flags`` starting at x."""
    m = flags.size
    idx = np.arange(m, dtype=np.int64)
    next_false = np.where(flags, m, idx)
    next_false = np.minimum.accumulate(next_false[::-1])[::-1]
    return next_false - idx


def _homopolymer_runs(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(base code, length) of every maximal run of identical bytes in ``arr``."""
    if arr.size == 0:
        return arr[:0], np.zeros(0, dtype=np.int64)
    starts = np.concatenate(([0], np.flatnonzero(arr[1:] != arr[:-1]) + 1))
    lengths = np.diff(np.concatenate((starts, [arr.size])))
    return arr[starts], lengths


# Opportunity counters process each interval in fixed-size windows so peak memory is bounded by the window,
# not the interval: whole-chromosome intervals (~250 Mb) otherwise need ~15 GB for the STR scan alone.
_OPP_CHUNK_SIZE = 1 << 20
_STR_LOOKAHEAD = 4096  # initial bases past the window end; doubled while a non-hmer repeat reaches the end


def _interval_fetcher(fa, chrom: str, start: int, end: int):
    """``(length, fetch)`` for a 1-based closed interval; ``fetch(s, e)`` returns codes of its bases [s, e)."""
    begin = start - 1  # 0-based
    length = max(min(end, fa.get_reference_length(chrom)) - begin, 0)

    def fetch(s: int, e: int) -> np.ndarray:
        return _seq_codes(fa.fetch(chrom, begin + s, begin + e))

    return length, fetch


def _homopolymer_hist_chunked(fetch, length: int, chunk_size: int = _OPP_CHUNK_SIZE) -> np.ndarray:
    """``np.bincount`` of maximal ACGT homopolymer run lengths over ``fetch(0, length)``, one window at a time.

    The last run of each window is carried into the next one (merged if it continues), so runs spanning a
    window boundary are counted once with their full length.
    """
    counts = np.zeros(1, dtype=np.int64)
    carry_base, carry_len = -1, 0

    def add(lengths: np.ndarray) -> None:
        nonlocal counts
        if lengths.size:
            per = np.bincount(lengths)
            if per.size > counts.size:
                counts = np.pad(counts, (0, per.size - counts.size))
            counts[: per.size] += per

    for c0 in range(0, length, chunk_size):
        bases, lengths = _homopolymer_runs(fetch(c0, min(c0 + chunk_size, length)))
        if bases.size == 0:
            continue
        if carry_len and int(bases[0]) == carry_base:
            lengths[0] += carry_len
        elif carry_len and carry_base in _ACGT_SET:
            add(np.array([carry_len], dtype=np.int64))
        carry_base, carry_len = int(bases[-1]), int(lengths[-1])
        bases, lengths = bases[:-1], lengths[:-1]
        add(lengths[np.isin(bases, _ACGT_CODES)])
    if carry_len and carry_base in _ACGT_SET:
        add(np.array([carry_len], dtype=np.int64))
    return counts


def _same_base_count(fetch, pos: int, step: int, limit: int, base: int) -> int:
    """Number of consecutive bases equal to ``base`` from offset ``pos`` (``step`` +1) or before it (-1), <= limit."""
    n, width = 0, 64
    while n < limit:
        k = min(width, limit - n)
        codes = fetch(pos + n, pos + n + k) if step > 0 else fetch(pos - n - k, pos - n)[::-1]
        if codes.size == 0:
            break
        diff = np.flatnonzero(codes != base)
        if diff.size:
            return n + int(diff[0])
        n += codes.size
        if codes.size < k:
            break
        width *= 2
    return n


def _extend_edge_runs(counts: np.ndarray, fetch, length: int, left_room: int, right_room: int) -> np.ndarray:
    """Re-bin the interval's first / last runs at their full reference length (they may continue past its edges).

    ``left_room`` / ``right_room`` = reference bases available before / after the interval.
    """

    def move(old_len: int, new_len: int) -> None:
        nonlocal counts
        if new_len == old_len:
            return
        if new_len >= counts.size:
            counts = np.pad(counts, (0, new_len + 1 - counts.size))
        counts[old_len] -= 1
        counts[new_len] += 1

    first, last = int(fetch(0, 1)[0]), int(fetch(length - 1, length)[0])
    first_len = _same_base_count(fetch, 0, 1, length, first) if first in _ACGT_SET else 0
    if first_len == length:  # the whole interval is one run
        move(
            length,
            length
            + _same_base_count(fetch, 0, -1, left_room, first)
            + _same_base_count(fetch, length, 1, right_room, first),
        )
        return counts
    if first_len:
        move(first_len, first_len + _same_base_count(fetch, 0, -1, left_room, first))
    if last in _ACGT_SET:
        last_len = _same_base_count(fetch, length, -1, length, last)
        move(last_len, last_len + _same_base_count(fetch, length, 1, right_room, last))
    return counts


def homopolymer_run_length_histogram(path: str, ref_fasta: str, chunk_size: int = _OPP_CHUNK_SIZE) -> dict[int, int]:
    """Histogram ``{run_length: n_runs}`` of maximal homopolymer runs (A/C/G/T) within the intervals.

    A homopolymer-indel error opportunity occurs ~once per homopolymer run (not per base), so per-run-length
    counts are the opportunity denominators of the per-run-length-bin hmer recalibration tables (bins are
    defined on ``X_HMER_RUN``, the reference run length the indel changes). Every run overlapping an interval is
    counted once for it at its FULL reference length: a run crossing an interval edge is binned by its whole length,
    as ``X_HMER_RUN`` bins an in-region FP in it (snvfind places hmer indel records anywhere along the run), not by
    the clipped in-interval part. Vectorized with numpy (run boundaries + bincount) over ``chunk_size`` windows, so
    memory stays bounded for whole-chromosome intervals.
    """
    import pysam  # local import: pysam is heavy and only needed here

    counts = np.zeros(1, dtype=np.int64)
    with pysam.FastaFile(ref_fasta) as fa:
        for chrom, start, end in _iter_intervals(path):
            length, fetch = _interval_fetcher(fa, chrom, start, end)
            per = _homopolymer_hist_chunked(fetch, length, chunk_size)
            if length:
                left_room = start - 1
                per = _extend_edge_runs(
                    per, fetch, length, left_room, fa.get_reference_length(chrom) - left_room - length
                )
            if per.size > counts.size:
                counts = np.pad(counts, (0, per.size - counts.size))
            counts[: per.size] += per
    return {int(length): int(n) for length, n in enumerate(counts) if n}


def count_homopolymer_runs_in_interval_list(path: str, ref_fasta: str, min_run: int = 2) -> int:
    """Count maximal homopolymer runs of length >= ``min_run`` within the intervals (see the histogram)."""
    return sum(n for length, n in homopolymer_run_length_histogram(path, ref_fasta).items() if length >= min_run)


def _str_best_spans(
    arr: np.ndarray, core: int, min_unit: int, max_unit: int, min_copies: int, *, at_end: bool
) -> tuple[np.ndarray, bool]:
    """Longest STR span starting at each of the first ``core`` positions of ``arr`` (0 = none).

    ``arr`` is the window plus lookahead. Returns ``(best[:core], truncated)``; ``truncated`` is True when a
    non-homopolymer period-u match run starting in the core reaches the end of ``arr`` while more sequence
    follows (``at_end`` False), i.e. the lookahead was too short for an exact span.
    """
    n = arr.size
    same_next = _run_length_from(arr[1:] == arr[:-1]) if n > 1 else np.zeros(0, dtype=np.int64)
    same_next = same_next[:core]
    best = np.zeros(core, dtype=np.int64)
    idx = np.arange(core, dtype=np.int64)
    truncated = False
    for u in range(min_unit, max_unit + 1):
        if n <= u:
            continue
        m = min(core, n - u)
        run = _run_length_from(arr[u:] == arr[:-u])[:m]
        copies = np.ones(core, dtype=np.int64)
        copies[:m] += run // u
        # a homopolymer unit (all u bases identical) is an hmer, not an STR: same_next[i] >= u-1
        hmer_unit = np.zeros(core, dtype=bool)
        hmer_unit[: same_next.size] = same_next >= u - 1
        ok = (copies >= min_copies) & ~hmer_unit
        if not at_end and np.any(~hmer_unit[:m] & (idx[:m] + run == n - u)):
            truncated = True
        np.maximum(best, np.where(ok, copies * u, 0), out=best)
    return best, truncated


def _count_str_loci_chunked(
    fetch,
    length: int,
    min_unit: int,
    max_unit: int,
    min_copies: int,
    chunk_size: int = _OPP_CHUNK_SIZE,
    lookahead: int = _STR_LOOKAHEAD,
) -> int:
    """Greedy STR-locus count over ``fetch(0, length)`` in ``chunk_size`` windows (see _str_loci_in_sequence).

    Each window is read with a lookahead (doubled until no repeat starting in the window is cut off), so
    spans match the whole-sequence scan exactly; the greedy "next free position" is carried across windows.
    """
    lookahead = max(lookahead, max_unit + 1)
    n_str = 0
    next_free = 0
    for c0 in range(0, length, chunk_size):
        c1 = min(c0 + chunk_size, length)
        la = lookahead
        while True:
            w_end = min(c1 + la, length)
            best, truncated = _str_best_spans(
                fetch(c0, w_end), c1 - c0, min_unit, max_unit, min_copies, at_end=w_end == length
            )
            if not truncated:
                break
            la *= 2
        candidates = np.flatnonzero(best)
        if candidates.size == 0:
            continue
        spans = best[candidates]
        candidates += c0
        # Greedy walk = follow "next candidate starting at/after this STR's end", starting at the first
        # candidate at/after the previous window's last STR end. Pointers come from one searchsorted.
        nxt = np.searchsorted(candidates, candidates + spans).tolist()
        n_cand = candidates.size
        j = int(np.searchsorted(candidates, next_free))
        last = -1
        while j < n_cand:
            n_str += 1
            last = j
            j = nxt[j]
        if last >= 0:
            next_free = int(candidates[last] + spans[last])
    return n_str


def _str_loci_in_sequence(
    arr: np.ndarray,
    min_unit: int,
    max_unit: int,
    min_copies: int,
    chunk_size: int = _OPP_CHUNK_SIZE,
    lookahead: int = _STR_LOOKAHEAD,
) -> int:
    """Greedy count of maximal STR loci in one sequence (same semantics as the original per-base scan).

    At each position i, take the longest tandem repeat over unit sizes ``min_unit..max_unit`` with at least
    ``min_copies`` copies (units must not be homopolymers; ties keep the smaller unit), count it and jump past
    it; otherwise advance by one base. Copy counts for every (position, unit) come from vectorized period-u
    match runs (per window); only the greedy jump walk is a Python loop, over candidate positions.
    """
    return _count_str_loci_chunked(
        lambda s, e: arr[s:e], arr.size, min_unit, max_unit, min_copies, chunk_size, lookahead
    )


def count_str_loci_in_interval_list(
    path: str,
    ref_fasta: str,
    min_unit: int = 2,
    max_unit: int = 6,
    min_copies: int = 2,
    chunk_size: int = _OPP_CHUNK_SIZE,
) -> int:
    """Count maximal short-tandem-repeat loci (unit 2..6 bp, >= ``min_copies`` copies) in the intervals.

    Non-homopolymer-indel "opportunity" denominator analog of the homopolymer-run count. Non-overlapping
    maximal STRs are counted once each (greedy, left to right, within each interval). Each interval is
    fetched and scanned in ``chunk_size`` windows, so memory stays bounded for whole-chromosome intervals.
    """
    import pysam

    n_str = 0
    with pysam.FastaFile(ref_fasta) as fa:
        for chrom, start, end in _iter_intervals(path):
            length, fetch = _interval_fetcher(fa, chrom, start, end)
            n_str += _count_str_loci_chunked(fetch, length, min_unit, max_unit, min_copies, chunk_size)
    return n_str


def _parse_model_params(mp: str | None) -> dict[str, Any]:
    """
    Accept either a JSON file or a ':'-separated list of key=value tokens.

    Examples
    --------
    --model-params eta=0.1:max_depth=8
    --model-params /path/to/params.json
    """
    if mp is None:
        return {}
    p = Path(mp)
    if p.is_file() and mp.endswith(".json"):
        with p.open(encoding="utf-8") as fh:
            return json.load(fh)

    params: dict[str, Any] = {}
    for token in filter(None, mp.split(":")):  # skip empty segments
        if "=" not in token:
            raise ValueError(f"Invalid model param token '{token}'. Expected key=value.")
        key, val = token.split("=", 1)
        try:
            params[key] = json.loads(val)  # try numeric / bool / null
        except json.JSONDecodeError:
            params[key] = val
    return params


# ───────────────────────── auxiliary functions ──────────────────────────────


def partition_into_folds(series_of_sizes, k_folds, alg="greedy", n_chroms_leave_out=1):
    """Returns a partition of the indices of the series series_of_sizes
    into k_fold groups whose total size is approximately the same.
    Returns a dictionary that maps the indices (keys) of series_of_sizes into
    the corresponding fold number (partition).

    If series_of_sizes is a series, then the list-of-lists partitions below satisfies that:
    [series_of_sizes.loc[partitions[k]].sum() for k in range(k_folds)]
    are approximately equal. Conversely,
    series_of_sizes.groupby(indices_to_folds).sum()
    are approximately equal.

    Arguments:
        - series_of_sizes [pd.Series]: a series of indices and their corresponding sizes.
        - k_folds [int]: the number of folds into which series_of_sizes should be partitioned.
        - alg ['greedy']: the algorithm used. For the time being only the greedy algorithm
          is implemented.
        - n_chroms_leave_out [int]: The n_chroms_leave_out smallest chroms are not assigned to any fold (they are
          excluded from the indices_to_folds dict). These are excluded from training all together, and
          are used for test only.
    Returns:
        - indices_to_folds [dict]: a dictionary that maps indices to the corresponding
          fold numbers.
    """
    if alg != "greedy":
        raise ValueError("Only greedy algorithm implemented at this time")
    series_of_sizes = series_of_sizes.sort_values(ascending=False)
    series_of_sizes = series_of_sizes.iloc[
        : series_of_sizes.shape[0] - n_chroms_leave_out
    ]  # Removing the n_test smallest sizes
    partitions = [[] for _ in range(k_folds)]  # an empty partition
    partition_sums = np.zeros(k_folds)  # The running sum of partitions
    for idx, s in series_of_sizes.items():
        min_fold = partition_sums.argmin()
        partitions[min_fold].append(idx)
        partition_sums[min_fold] += s

    # return partitions
    indices_to_folds = [[i for i, prtn in enumerate(partitions) if idx in prtn][0] for idx in series_of_sizes.index]
    return pd.Series(indices_to_folds, index=series_of_sizes.index).to_dict()


def _probability_recalibration(prob_orig: np.ndarray, y_all: np.ndarray) -> np.ndarray:
    """
    Dummy calibration: identity mapping (y = x).
    Keeps the original probabilities unchanged.
    """
    # Simply return the input probabilities unchanged
    return prob_orig.copy()


def _parse_holdout_chromosomes(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        return None
    return list(dict.fromkeys(tokens))


def _extract_stats_from_unified(unified_stats_path: str | Path) -> tuple[dict, dict]:
    """
    Extract positive and negative stats from unified stats file.

    The unified stats file must contain sections:
    - filters_full_output: Full dataset stats (negative/FP data)
    - filters_random_sample: Random sample stats (positive/TP data)

    Each section contains a 'filters' subsection with the filter data,
    and optionally 'combinations' and 'combinations_total' subsections.

    Args:
        unified_stats_path: Path to the unified stats JSON file

    Returns:
        Tuple of (positive_stats, negative_stats) in legacy format,
        each containing 'filters' list and optionally 'combinations'
        and 'combinations_total'
    """
    # Read the unified stats file directly
    with open(unified_stats_path, encoding="utf-8") as f:
        unified_stats = json.load(f)

    # Validate required sections
    if FILTERS_RANDOM_SAMPLE not in unified_stats:
        raise ValueError(f"Unified stats file missing {FILTERS_RANDOM_SAMPLE} section")

    if FILTERS_FULL_OUTPUT not in unified_stats:
        raise ValueError(f"Unified stats file missing {FILTERS_FULL_OUTPUT} section")

    logger.info(f"Using {FILTERS_RANDOM_SAMPLE} section as positive (true-positive) data")
    logger.info(f"Using {FILTERS_FULL_OUTPUT} section as negative (false-positive) data")

    # Extract filters subsections and convert from dict to list format
    def _convert_filters_dict_to_list(filters_dict: dict) -> list[dict]:
        """Convert filters from dict format to list format."""
        filters_list = []

        # Always add raw filter first if it exists
        if TYPE_RAW in filters_dict:
            raw_filter = {KEY_NAME: TYPE_RAW, KEY_TYPE: TYPE_RAW}
            raw_filter.update(filters_dict[TYPE_RAW])
            filters_list.append(raw_filter)

        # Add other filters
        for filter_name, filter_data in filters_dict.items():
            if filter_name == TYPE_RAW:
                continue  # Already processed

            # Create filter entry with name
            filter_entry = {KEY_NAME: filter_name}
            filter_entry.update(filter_data)
            filters_list.append(filter_entry)

        return filters_list

    positive_stats = {KEY_FILTERS: _convert_filters_dict_to_list(unified_stats[FILTERS_RANDOM_SAMPLE][KEY_FILTERS])}
    negative_stats = {KEY_FILTERS: _convert_filters_dict_to_list(unified_stats[FILTERS_FULL_OUTPUT][KEY_FILTERS])}

    # Preserve combinations data if present
    for section_key, stats_dict in [
        (FILTERS_RANDOM_SAMPLE, positive_stats),
        (FILTERS_FULL_OUTPUT, negative_stats),
    ]:
        section = unified_stats[section_key]
        if "combinations" in section:
            stats_dict["combinations"] = section["combinations"]
        if "combinations_total" in section:
            stats_dict["combinations_total"] = section["combinations_total"]

    return positive_stats, negative_stats


def _validate_quality_region_filters(pos_stats: dict, neg_stats: dict) -> None:
    """Sanity-check that quality/region filters are identical between pos and neg stats."""

    def _quality_region_filters(st):
        filters = []
        for f in st["filters"]:
            if f.get(KEY_TYPE) in {TYPE_QUALITY, TYPE_REGION}:
                filter_def = {k: v for k, v in f.items() if k not in {TYPE_FUNNEL, TYPE_PASS}}
                filters.append(filter_def)
        return filters

    pos_qr = _quality_region_filters(pos_stats)
    neg_qr = _quality_region_filters(neg_stats)
    if pos_qr != neg_qr:
        raise ValueError(
            "Mismatch between quality/region filters of "
            "negative (filters_full_output) and positive "
            "(filters_random_sample) sections in stats-file:\n"
            f" positive={pos_qr}\n negative={neg_qr}"
        )


def _last_non_downsample_funnel(stats: dict) -> int:
    """Return the funnel value of the last non-downsample filter entry."""
    for f in reversed(stats[KEY_FILTERS]):
        if f.get(KEY_TYPE) != TYPE_DOWNSAMPLE:
            return f.get(TYPE_FUNNEL)
    raise ValueError("stats JSON has no non-downsample filter entry")


def _build_new_split_manifest(
    *,
    args: argparse.Namespace,
    single_model_split: bool,
    val_chromosomes: list[str],
    holdout_chromosomes: list[str],
    seed: int,
    k_folds: int,
    val_fraction: float,
    split_hash_key: str,
) -> dict:
    """Build a new split manifest from training regions."""
    logger.info("Building split manifest from training regions")
    if single_model_split and val_chromosomes:
        return build_single_model_chrom_val_manifest(
            training_regions=args.training_regions,
            holdout_chromosomes=holdout_chromosomes or ["chr21", "chr22"],
            val_chromosomes=val_chromosomes,
        )
    if single_model_split:
        return build_single_model_read_hash_manifest(
            training_regions=args.training_regions,
            random_seed=seed,
            holdout_chromosomes=holdout_chromosomes or ["chr21", "chr22"],
            val_fraction=val_fraction,
            hash_key=split_hash_key,
        )
    return build_split_manifest(
        training_regions=args.training_regions,
        k_folds=k_folds,
        random_seed=seed,
        holdout_chromosomes=holdout_chromosomes,
        n_chroms_leave_out=1,
    )


def _configure_xgb_device(model_params: dict, *, use_gpu: bool) -> None:
    """Configure XGBoost model params for GPU or CPU."""
    if use_gpu:
        model_params["device"] = "cuda"
        model_params["sampling_method"] = "gradient_based"
        model_params.pop("nthread", None)
        model_params.pop("n_jobs", None)
    else:
        model_params["device"] = "cpu"
        if "n_jobs" not in model_params:
            model_params["n_jobs"] = -1
        model_params.pop("nthread", None)


def _parse_user_metadata(metadata_tokens: list[str] | None) -> dict[str, str]:
    """Parse --metadata key=value tokens into a dict."""
    result: dict[str, str] = {}
    for token in metadata_tokens or []:
        if token.count("=") != 1:
            raise ValueError(f"--metadata token '{token}' must contain exactly one '=' (key=value)")
        k, v = token.split("=", 1)
        result[k] = v
    return result


# ───────────────────────── core logic ─────────────────────────────────────
def _allele_enum(cats: list[str]) -> pl.Enum:
    return pl.Enum(cats + ([] if "" in cats else [""]))


def _allele_columns_as_enum(df: pl.DataFrame) -> pl.DataFrame:
    """Cast plain-string REF / ALT back to the single-base allele Enums.

    featuremap_to_dataframe writes REF/ALT as strings (multi-base indel alleles), but this XGBoost model is
    SNV-only and needs them categorical. The categories (and order) are the ones featuremap_to_dataframe used
    to emit, so the categorical codes -- and hence the trained model and its encoding metadata -- are unchanged.
    A multi-base allele fails the strict cast (indels are not supported by this trainer).
    """
    casts = [
        pl.col(col).fill_null("").cast(_allele_enum(cats), strict=True).alias(col)
        for col, cats in ((REF, REF_ALLELE_CATS), (ALT, ALT_ALLELE_CATS))
        if col in df.columns and df.schema[col] == pl.Utf8
    ]
    return df.with_columns(casts) if casts else df


class SRSNVTrainer:
    def __init__(self, args: argparse.Namespace):
        logger.debug("Initializing SRSNVTrainer")
        self.args = args
        self.out_dir = Path(args.output)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_qual = self.args.max_qual or MAX_PHRED
        self.eps = 10 ** (-self.max_qual / 10)  # small value to avoid division by zero

        # RNG
        self.seed = args.random_seed if args.random_seed is not None else int(datetime.now().timestamp())
        logger.debug("Using random seed: %d", self.seed)
        self.rng = np.random.default_rng(self.seed)

        # GPU / CPU
        self.use_gpu = self._init_gpu(use_gpu=args.use_gpu)
        self.downcast_float = args.use_float32

        # Stats, coverage, data
        self._init_stats_and_data(args)

        # Folds / split manifest
        self._init_split_manifest(args)
        self._assign_fold_columns()

        # Models
        self._init_models(args)

        # optional user-supplied feature subset
        self.feature_list: list[str] | None = args.features.split(":") if args.features else None
        logger.debug("Feature list from user: %s", self.feature_list)

        # Initialize containers for metadata
        self.categorical_encodings: dict[str, dict[str, int]] = {}
        self.feature_dtypes: dict[str, str] = {}

        # user-supplied metadata
        self.user_metadata = _parse_user_metadata(args.metadata)
        logger.debug("Parsed user metadata: %s", self.user_metadata)

    def _init_gpu(self, *, use_gpu: bool) -> bool:
        """Test GPU availability and return whether to use GPU."""
        if not use_gpu:
            logger.info("Using CPU for XGBoost training")
            return False
        logger.debug("GPU usage requested for training")
        try:
            gpu_test_model = xgb.XGBClassifier(tree_method="hist", device="cuda")
            gpu_test_model.fit(np.array([[0], [1]]), np.array([0, 1]))
            logger.info("Using GPU for XGBoost training")
            return True
        except Exception as e:
            logger.warning(
                "GPU support for XGBoost is not available or not working. Falling back to CPU. Error details: %s",
                str(e),
            )
            return False

    def _init_stats_and_data(self, args: argparse.Namespace) -> None:
        """Load stats JSONs, validate filters, and load training data."""
        self.pos_stats, self.neg_stats = _extract_stats_from_unified(args.stats_file)
        self.mean_coverage = args.mean_coverage
        if self.mean_coverage is None:
            raise ValueError("--mean-coverage is required if not present in stats-file JSON")
        self.n_bases_in_region = _count_bases_in_interval_list(args.training_regions)
        logger.debug("Bases in training regions: %d", self.n_bases_in_region)

        _validate_quality_region_filters(self.pos_stats, self.neg_stats)

        neg_after_filter = _last_non_downsample_funnel(self.neg_stats)
        self.raw_featuremap_size_filtered = neg_after_filter

        logger.debug("Loading data from positive=%s and negative=%s", args.positive, args.negative)
        self.data_frame = self._load_data(args.positive, args.negative)
        logger.debug("Data loaded. Shape: %s", self.data_frame.shape)

        self.n_neg = self.data_frame.filter(~pl.col(LABEL_COL)).height
        self.prior_train_error = self.n_neg / self.data_frame.height

    def _init_split_manifest(self, args: argparse.Namespace) -> None:
        """Build or load the split manifest."""
        self.k_folds = max(1, args.k_folds)
        self.single_model_split = bool(getattr(args, "single_model_split", False))
        self.val_fraction = float(getattr(args, "val_fraction", 0.1))
        self.split_hash_key = getattr(args, "split_hash_key", "RN")

        split_manifest_in = getattr(args, "split_manifest_in", None)
        split_manifest_out = getattr(args, "split_manifest_out", None)
        holdout_chromosomes = _parse_holdout_chromosomes(getattr(args, "holdout_chromosomes", None))
        if self.single_model_split and not holdout_chromosomes:
            holdout_chromosomes = ["chr21", "chr22"]
        val_chromosomes = _parse_holdout_chromosomes(getattr(args, "val_chromosomes", None))

        if split_manifest_in:
            logger.info("Loading split manifest from %s", split_manifest_in)
            self.split_manifest = load_split_manifest(split_manifest_in)
            validate_manifest_against_regions(self.split_manifest, args.training_regions)
        else:
            self.split_manifest = _build_new_split_manifest(
                args=args,
                single_model_split=self.single_model_split,
                val_chromosomes=val_chromosomes,
                holdout_chromosomes=holdout_chromosomes,
                seed=self.seed,
                k_folds=self.k_folds,
                val_fraction=self.val_fraction,
                split_hash_key=self.split_hash_key,
            )
            if split_manifest_out:
                save_split_manifest(self.split_manifest, split_manifest_out)
                logger.info("Saved split manifest to %s", split_manifest_out)

        manifest_mode = self.split_manifest.get("split_mode")
        self.single_model_split = manifest_mode in (
            SPLIT_MODE_SINGLE_MODEL_READ_HASH,
            SPLIT_MODE_SINGLE_MODEL_CHROM_VAL,
        )

    def _assign_fold_columns(self) -> None:
        """Assign fold_id column to data_frame based on split manifest mode."""
        manifest_mode = self.split_manifest.get("split_mode")
        if manifest_mode == SPLIT_MODE_SINGLE_MODEL_CHROM_VAL:
            self._assign_chrom_val_folds()
        elif manifest_mode == SPLIT_MODE_SINGLE_MODEL_READ_HASH:
            self._assign_read_hash_folds()
        else:
            self._assign_kfold_folds()

    def _assign_chrom_val_folds(self) -> None:
        """Assign folds for chrom-val split mode."""
        logger.info(
            "Using single-model chrom-val split (train=%s, val=%s, test=%s)",
            ",".join(self.split_manifest["train_chromosomes"]),
            ",".join(self.split_manifest["val_chromosomes"]),
            ",".join(self.split_manifest["test_chromosomes"]),
        )
        self.chrom_to_fold = {}
        self.k_folds = 1
        manifest_ref = self.split_manifest
        self.data_frame = self.data_frame.with_columns(
            pl.col(CHROM)
            .map_elements(
                lambda c: assign_single_model_chrom_val_role(chrom=str(c), manifest=manifest_ref),
                return_dtype=pl.String,
            )
            .alias(SPLIT_ROLE_COL)
        )
        self.data_frame = self.data_frame.with_columns(
            pl.when(pl.col(SPLIT_ROLE_COL) == "train")
            .then(pl.lit(0))
            .when(pl.col(SPLIT_ROLE_COL) == "val")
            .then(pl.lit(1))
            .otherwise(pl.lit(None))
            .cast(pl.Int64)
            .alias(FOLD_COL)
        )

    def _assign_read_hash_folds(self) -> None:
        """Assign folds for read-hash split mode."""
        if self.split_hash_key not in self.data_frame.columns:
            raise ValueError(f"single-model split requires hash key column '{self.split_hash_key}' in input dataframe")
        logger.info(
            "Using single-model RN-hash split (holdout=%s, val_fraction=%.3f)",
            ",".join(self.split_manifest["test_chromosomes"]),
            float(self.split_manifest["val_fraction"]),
        )
        self.chrom_to_fold = {}
        self.k_folds = 1
        self.data_frame = self.data_frame.with_columns(
            pl.struct([pl.col(CHROM), pl.col(self.split_hash_key)])
            .map_elements(
                lambda s: assign_single_model_read_hash_role(
                    chrom=str(s[CHROM]),
                    rn=str(s[self.split_hash_key]),
                    manifest=self.split_manifest,
                ),
                return_dtype=pl.String,
            )
            .alias(SPLIT_ROLE_COL)
        )
        self.data_frame = self.data_frame.with_columns(
            pl.when(pl.col(SPLIT_ROLE_COL) == "train")
            .then(pl.lit(0))
            .when(pl.col(SPLIT_ROLE_COL) == "val")
            .then(pl.lit(1))
            .otherwise(pl.lit(None))
            .cast(pl.Int64)
            .alias(FOLD_COL)
        )

    def _assign_kfold_folds(self) -> None:
        """Assign folds for standard k-fold split mode."""
        self.chrom_to_fold = {chrom: int(fold) for chrom, fold in self.split_manifest["chrom_to_fold"].items()}
        logger.debug("Assigning folds to data")
        ctf = self.chrom_to_fold
        self.data_frame = self.data_frame.with_columns(
            pl.col(CHROM).map_elements(ctf.get, return_dtype=pl.Int64).alias(FOLD_COL)
        )
        logger.debug("Fold assignment complete")

    def _init_models(self, args: argparse.Namespace) -> None:
        """Parse model params, configure GPU/CPU, and create XGBoost models."""
        logger.debug("Parsing model parameters from: %s", args.model_params)
        self.model_params = _parse_model_params(args.model_params)
        logger.debug(
            "Initializing %d XGBClassifier models with params: %s",
            self.k_folds,
            self.model_params,
        )
        _configure_xgb_device(self.model_params, use_gpu=self.use_gpu)
        if "early_stopping_rounds" not in self.model_params:
            self.model_params["early_stopping_rounds"] = 10
        if "n_estimators" not in self.model_params:
            self.model_params["n_estimators"] = 2000
        self.models = [xgb.XGBClassifier(**self.model_params) for _ in range(self.k_folds)]

    # ─────────────────────── data-loading helpers ───────────────────────
    def _read_positive_df(self, pos_path: str) -> pl.DataFrame:
        """Load and massage the positive parquet."""
        logger.debug("Reading positive examples from %s", pos_path)
        pos_df = pl.read_parquet(pos_path)
        logger.debug("Positive examples shape: %s", pos_df.shape)

        if X_ALT not in pos_df.columns:
            raise ValueError(f"{pos_path} is missing required column 'X_ALT'")

        # Replace REF with X_ALT allele
        ref_enum_dtype = pos_df[REF].dtype
        pos_df = pos_df.with_columns(pl.col(X_ALT).cast(ref_enum_dtype).alias(REF)).drop(X_ALT)

        # Swap homopolymer length features (positive set only)
        if {X_HMER_REF, X_HMER_ALT} <= set(pos_df.columns):
            pos_df = (
                pos_df.with_columns(pl.col(X_HMER_REF).alias("__tmp_hmer_ref__"))
                .with_columns(
                    [
                        pl.col(X_HMER_ALT).alias(X_HMER_REF),
                        pl.col("__tmp_hmer_ref__").alias(X_HMER_ALT),
                    ]
                )
                .drop("__tmp_hmer_ref__")
            )
            logger.debug("Swapped X_HMER_REF and X_HMER_ALT in positive dataframe")

        # Remove rows where EDIST == max(EDIST)
        if FeatureMapFields.EDIST.value in pos_df.columns:
            max_edist = pos_df.select(pl.max(FeatureMapFields.EDIST.value)).item()
            pos_df = pos_df.filter(pl.col(FeatureMapFields.EDIST.value) != max_edist)
            logger.debug(
                "Discarded rows with EDIST == max(EDIST)=%s; new shape: %s",
                max_edist,
                pos_df.shape,
            )

        # Increment edit-distance features
        for feat in EDIT_DIST_FEATURES:
            if feat in pos_df.columns:
                pos_df = pos_df.with_columns((pl.col(feat) + 1).alias(feat))
                logger.debug("Incremented feature '%s' by 1 in positive dataframe", feat)

        # Assign label
        pos_df = pos_df.with_columns(pl.lit(value=True).alias(LABEL_COL))
        return pos_df

    def _read_negative_df(self, neg_path: str) -> pl.DataFrame:
        """Load the negative parquet and attach label column."""
        logger.debug("Reading negative examples from %s", neg_path)
        neg_df = pl.read_parquet(neg_path)
        logger.debug("Negative examples shape: %s", neg_df.shape)
        neg_df = neg_df.with_columns(pl.lit(value=False).alias(LABEL_COL))
        if X_ALT in neg_df.columns:
            # drop X_ALT if it exists in negative set
            neg_df = neg_df.drop(X_ALT)
            logger.debug("Dropped X_ALT column from negative dataframe")
        return neg_df

    # ─────────────────────── data & features ────────────────────────────
    def _load_data(self, pos_path: str, neg_path: str) -> pl.DataFrame:
        """Read, validate and concatenate positive/negative dataframes."""
        pos_df = self._read_positive_df(pos_path)
        neg_df = self._read_negative_df(neg_path)
        pos_df = pos_df.drop(SAMPLE_WEIGHT_COL, strict=False)
        neg_df = neg_df.drop(SAMPLE_WEIGHT_COL, strict=False)
        pos_df, neg_df = _allele_columns_as_enum(pos_df), _allele_columns_as_enum(neg_df)

        # assert that both dataframes have the same columns
        if set(pos_df.columns) != set(neg_df.columns):
            raise ValueError(
                f"Positive and negative dataframes have different columns: {pos_df.columns} vs {neg_df.columns}"
            )
        # assert datatypes are compatible
        if pos_df.dtypes != neg_df.dtypes:
            # raise error on the specific incompatible columns
            incompatible = [c for c in pos_df.columns if pos_df[c].dtype != neg_df[c].dtype]
            dtype_strs = [str(pos_df[c].dtype) for c in incompatible]
            raise ValueError(
                f"Incompatible dtypes between Positive and Negative dataframes for columns: {incompatible}\n"
                f"Dtypes: {dtype_strs}"
            )

        logger.debug("Concatenating positive and negative dataframes")
        combined_df = pl.concat([pos_df, neg_df])
        logger.debug("Combined dataframe shape: %s", combined_df.shape)
        return combined_df

    def _feature_columns(self) -> list[str]:
        exclude = {LABEL_COL, FOLD_COL, CHROM, POS}
        all_feats = [c for c in self.data_frame.columns if c not in exclude]
        logger.debug("Found %d features in dataframe (before filtering)", len(all_feats))

        # if user specified a subset → keep intersection (and sanity-check)
        if self.feature_list:
            missing = [f for f in self.feature_list if f not in all_feats]
            if missing:
                raise ValueError(f"Requested feature(s) absent from data: {missing}")
            features_to_use = [f for f in self.feature_list if f in all_feats]
            logger.debug("Using %d user-specified features", len(features_to_use))
            return features_to_use

        logger.debug("Using all %d features", len(all_feats))
        return all_feats

    def _extract_categorical_encodings(self, pd_df: pd.DataFrame, feat_cols: list[str]) -> None:
        """Extract categorical encodings from pandas DataFrame after conversion to categories."""
        logger.debug("Extracting categorical encodings")
        self.categorical_encodings = {}

        for col in feat_cols:
            if pd_df[col].dtype.name == "category":
                categories = pd_df[col].cat.categories
                # map category string → integer code (code is the index in the categories list)
                encoding = {str(cat): idx for idx, cat in enumerate(categories)}
                self.categorical_encodings[col] = encoding
                logger.debug(
                    "Column '%s' has %d categories: %s",
                    col,
                    len(encoding),
                    list(encoding.keys()),
                )

    def _extract_feature_dtypes(self, pd_df: pd.DataFrame, feat_cols: list[str]) -> None:
        """Extract feature data types from pandas DataFrame."""
        logger.debug("Extracting feature data types")
        self.feature_dtypes = {}

        for col in feat_cols:
            dtype_str = str(pd_df[col].dtype)
            self.feature_dtypes[col] = dtype_str
            logger.debug("Column '%s' has dtype: %s", col, dtype_str)

    def _validate_kde_args(self, transform_mode, mqual_cutoff_type):
        if transform_mode not in {"mqual", "logit"}:
            raise ValueError(f"transform_mode must be one of 'mqual' or 'logit'. Got: {transform_mode}")
        if mqual_cutoff_type not in {"fp", "tp", "mp"}:
            raise ValueError(f"mqual_cutoff_type must be one of 'fp', 'tp', or 'mp'. Got: {mqual_cutoff_type}")

    def _determine_x_lut_max(self, estimator, pd_df, mqual_cutoff_type, mqual_cutoff_quantile):
        if mqual_cutoff_type == "mp":
            kde_metadata = getattr(estimator, "kde_metadata", None)
            false_trunc_idx = kde_metadata["rates"].get("false_truncation_idx", 0) if kde_metadata else 0
            if kde_metadata and false_trunc_idx > 0:
                x_lut_max = estimator.from_grid(false_trunc_idx - 1)
                logger.debug("Using KDE-detected false positive truncation at MQUAL=%.2f", x_lut_max)
            else:
                x_lut_max = pd_df.loc[pd_df[LABEL_COL].astype(int) == 0, MQUAL].quantile(mqual_cutoff_quantile)
                logger.debug(
                    "KDE did not detect false positive truncation, using quantile-based cutoff at MQUAL=%.2f", x_lut_max
                )
        elif mqual_cutoff_type == "tp":
            x_lut_max = pd_df.loc[pd_df[LABEL_COL].astype(int) == 1, MQUAL].quantile(mqual_cutoff_quantile)
            logger.debug("Using original data quantile-based true positive cutoff at MQUAL=%.2f", x_lut_max)
        else:
            x_lut_max = pd_df.loc[pd_df[LABEL_COL].astype(int) == 0, MQUAL].quantile(mqual_cutoff_quantile)
            logger.debug("Using original data quantile-based false positive cutoff at MQUAL=%.2f", x_lut_max)
        return x_lut_max

    def _create_quality_lookup_table_kde(
        self,
        transform_mode: str = "logit",
        mqual_cutoff_quantile=1 - 1e-6,
        mqual_cutoff_type: str = "fp",
        eps=None,
        kde_config_overrides: dict[str, Any] | None = None,
    ) -> None:
        """
        Build an interpolation table that maps MQUAL → SNVQ using adaptive KDE for smoothing.

        Delegates to the shared ``recalibrate_snvq_kde`` utility in ``srsnv_utils``.
        """
        if eps is None:
            eps = self.eps
        if kde_config_overrides is None:
            kde_config_overrides = {}
        self._validate_kde_args(transform_mode, mqual_cutoff_type)

        pd_df = self.data_frame.to_pandas()

        if pd_df[LABEL_COL].sum() == 0 or (~pd_df[LABEL_COL]).sum() == 0:
            logger.warning("Insufficient data for KDE, falling back to counting method")
            self._create_quality_lookup_table_count(mqual_cutoff_quantile, eps)
            return

        try:
            snvq, x_lut, y_lut = recalibrate_snvq_kde(
                pd_df,
                pos_stats=self.pos_stats,
                neg_stats=self.neg_stats,
                raw_stats=self.neg_stats,
                k_folds=self.k_folds,
                mean_coverage=self.mean_coverage,
                n_bases_in_region=self.n_bases_in_region,
                quality_lut_size=getattr(self.args, "quality_lut_size", None),
                transform_mode=transform_mode,
                mqual_cutoff_quantile=mqual_cutoff_quantile,
                mqual_cutoff_type=mqual_cutoff_type,
                eps=eps,
                kde_config_overrides=kde_config_overrides,
            )
        except Exception as e:
            logger.warning("Adaptive KDE failed: %s. Falling back to counting method.", e)
            self._create_quality_lookup_table_count(mqual_cutoff_quantile, eps)
            return

        self.x_lut = x_lut
        self.y_lut = y_lut
        self._calculate_snvq_prefactor()

    def _create_quality_lookup_table_count(self, fp_mqual_cutoff_quantile=1 - 1e-6, eps=None) -> None:
        """
        Build an interpolation table that maps MQUAL → SNVQ.
        """
        if eps is None:
            eps = self.eps
        pd_df = self.data_frame.to_pandas()
        mqual_fp_max = pd_df.loc[pd_df[LABEL_COL].astype(int) == 0, MQUAL].quantile(fp_mqual_cutoff_quantile)

        if self.args.quality_lut_size is not None:
            n_pts = self.args.quality_lut_size
            self.x_lut = np.linspace(0.0, mqual_fp_max, n_pts)
        else:
            max_int = int(np.floor(mqual_fp_max))
            self.x_lut = np.arange(0, max_int + 1, dtype=float)

        mqual_t = pd_df[pd_df[LABEL_COL]][MQUAL]
        mqual_f = pd_df[~pd_df[LABEL_COL]][MQUAL]
        tpr = np.array([(mqual_t >= m_).mean() for m_ in self.x_lut])
        fpr = np.array([(mqual_f >= m_).mean() for m_ in self.x_lut])
        snvq_prefactor = self._calculate_snvq_prefactor()
        self.y_lut = -10 * np.log10(np.clip(snvq_prefactor * (fpr / tpr), eps, 1))

    def _create_quality_lookup_table(
        self,
        eps=None,
        *,
        use_kde=True,
        transform_mode: str = "logit",
        mqual_cutoff_quantile: float = 0.99,
        kde_config_overrides: dict | None = None,
    ) -> None:
        """
        Build an interpolation table that maps MQUAL → SNVQ.

        Parameters
        ----------
        eps : float, optional
            Small value to avoid log(0).
        use_kde : bool, default True
            Use kernel density estimation for smoothing (preferred method).
        transform_mode : str, default "logit"
            Coordinate space for KDE: "mqual" or "logit".
        mqual_cutoff_quantile : float, default 0.99
            Quantile used to determine max MQUAL for lookup table.
        kde_config_overrides : dict, optional
            Override default KDE configuration parameters.
        """
        if use_kde:
            self._create_quality_lookup_table_kde(
                eps=eps,
                transform_mode=transform_mode,
                mqual_cutoff_quantile=mqual_cutoff_quantile,
                kde_config_overrides=kde_config_overrides,
            )
        else:
            self._create_quality_lookup_table_count(eps=eps)

    def _calculate_snvq_prefactor(self) -> float:
        filtering_ratio = get_filter_ratio(self.pos_stats["filters"], numerator_type="label", denominator_type="raw")
        self.effective_bases_covered = self.mean_coverage * self.n_bases_in_region * filtering_ratio
        logger.info(
            f"mean_coverage: {self.mean_coverage}, "
            f"n_bases_in_region: {self.n_bases_in_region}, "
            f"filtering_ratio: {filtering_ratio}"
        )
        logger.info(
            f"raw_featuremap_size_filtered: {self.raw_featuremap_size_filtered}, "
            f"effective bases covered: {self.effective_bases_covered}"
        )
        self.snvq_prefactor = self.raw_featuremap_size_filtered / self.effective_bases_covered
        return self.snvq_prefactor

    # ─────────────────────── training / prediction ──────────────────────
    def train(self) -> None:
        feat_cols = self._feature_columns()
        logger.info(f"Training with {len(feat_cols)} features")
        logger.debug("Feature columns: %s", feat_cols)

        # ---------- convert Polars → Pandas with categories -------------
        logger.debug("Converting Polars DataFrame to Pandas for training")
        cols_for_training = feat_cols + [LABEL_COL, FOLD_COL]
        pd_df = polars_to_pandas_efficient(self.data_frame, cols_for_training, downcast_float=self.downcast_float)
        logger.debug("Pandas DataFrame shape: %s", pd_df.shape)
        for col in feat_cols:
            if pd_df[col].dtype == object:
                raise ValueError(f"Feature column '{col}' has dtype 'object', expected categorical or numeric.")

        # Extract metadata after categorical conversion
        self._extract_categorical_encodings(pd_df, feat_cols)
        self._extract_feature_dtypes(pd_df, feat_cols)

        fold_arr = pd_df[FOLD_COL].to_numpy()
        y_all = pd_df[LABEL_COL].to_numpy()
        # ----------------------------------------------------------------
        for fold_idx in range(self.k_folds):
            logger.debug("Starting training for fold %d (fold #%d of %d)", fold_idx, fold_idx + 1, self.k_folds)
            val_mask = fold_arr == fold_idx
            train_mask = (~val_mask) & ~np.isnan(fold_arr)

            x_train = pd_df.loc[train_mask, feat_cols]
            y_train = y_all[train_mask]
            x_val = pd_df.loc[val_mask, feat_cols]
            y_val = y_all[val_mask]
            logger.debug("Train size: %d, Validation size: %d", len(x_train), len(x_val))

            self.models[fold_idx].fit(
                x_train,
                y_train,
                eval_set=[
                    (x_train, y_train),
                    (x_val, y_val),
                ],
                verbose=10 if self.args.verbose else False,
            )
            eval_result = self.models[fold_idx].evals_result()
            best_iteration = getattr(self.models[fold_idx], "best_iteration", None)
            if best_iteration is None or best_iteration < 0:
                any_metric = next(iter(eval_result.get("validation_0", {}).values()), [])
                best_iteration = len(any_metric) - 1 if any_metric else 0

            def _get_metric(eval_result, eval_set_key, metric, iteration):
                values = eval_result.get(eval_set_key, {}).get(metric, [np.nan])
                return values[min(iteration, len(values) - 1)]

            auc_train = _get_metric(eval_result, "validation_0", "auc", best_iteration)
            auc_val = _get_metric(eval_result, "validation_1", "auc", best_iteration)
            logger.debug(
                "Finished training fold %d (fold #%d of %d), AUC: %.4f (validation) / %.4f (training) at iteration %d",
                fold_idx,
                fold_idx + 1,
                self.k_folds,
                auc_val,
                auc_train,
                best_iteration,
            )

        # ---------- add calibrated quality columns ----------------------
        self._add_quality_columns(pd_df[feat_cols], fold_arr, y_all)

        # ---------- collect training evaluation results -------------------
        logger.debug("Collecting training evaluation results")
        self._save_training_results()

    def _add_quality_columns(self, x_all, fold_arr: np.ndarray, y_all: np.ndarray) -> None:
        """Attach raw / recalibrated probabilities and quality columns."""
        logger.debug("Adding quality columns")
        prob_orig, _, preds_prob = all_models_predict_proba(
            self.models, x_all, fold_arr, max_phred=self.max_qual, return_val_and_train_preds=True
        )
        mqual = prob_to_phred(prob_orig, max_value=self.max_qual)
        logger.debug("Computed original probabilities and MQUAL scores")

        # ------------------------------------------------------------------
        # quality recalibration
        prob_recal = _probability_recalibration(prob_orig, y_all)
        logger.debug("Applied probability recalibration")

        # attach new columns ------------------------------------------------
        logger.debug("Attaching per-fold probabilities and intermediate columns")
        new_cols = [pl.Series(PROB_FOLD_TMPL.format(k=k), preds_prob[k]) for k in range(self.k_folds)] + [
            pl.Series(PROB_ORIG, prob_orig),
            pl.Series(PROB_RECAL, prob_recal),
            pl.Series(MQUAL, mqual),
        ]

        self.data_frame = self.data_frame.with_columns(new_cols)

        # final quality (Phred)
        self._create_quality_lookup_table(use_kde=self.args.use_kde_smoothing)
        logger.debug("Created MQUAL→SNVQ lookup table")
        snvq = np.interp(mqual, self.x_lut, self.y_lut)
        logger.debug("Interpolated SNVQ values from lookup table")
        # ------------------------------------------------------------------

        # attach new column ------------------------------------------------
        new_cols = [pl.Series(SNVQ, snvq)]

        self.data_frame = self.data_frame.with_columns(new_cols)
        logger.debug("Finished adding quality columns")

    def _save_training_results(self) -> None:
        """Save training evaluation results for later use in reporting."""
        self.training_results = []
        for fold_idx, model in enumerate(self.models):
            eval_result = model.evals_result()
            self.training_results.append(eval_result)
            logger.debug("Saved training results for fold %d", fold_idx)

    # ───────────────────────── save outputs ─────────────────────────────
    def save(self) -> None:
        logger.debug("Saving outputs to %s", self.out_dir)
        base = (
            (self.args.basename + ".")
            if self.args.basename and not self.args.basename.endswith(".")
            else self.args.basename
        )
        df_path = self.out_dir / f"{base}featuremap_df.parquet"
        logger.debug("Saving dataframe to %s", df_path)
        self.data_frame.write_parquet(df_path)
        logger.info(f"Saved dataframe → {df_path}")

        # models – JSON, one file per fold
        model_paths: dict[int, str] = {}
        for fold_idx, model in enumerate(self.models):
            path = self.out_dir / f"{base}model_fold_{fold_idx}.json"
            model.save_model(path)
            model_paths[fold_idx] = str(path)
            logger.info("Saved model for fold %d → %s", fold_idx, path)

        # map every chromosome to the model-file basename instead of the fold index
        chrom_to_model_file = {chrom: Path(model_paths[fold]).name for chrom, fold in self.chrom_to_fold.items()}

        metadata_path = self.out_dir / f"{base}srsnv_metadata.json"
        logger.debug("Saving metadata to %s", metadata_path)

        # merge dtype + categorical encoding into one list
        features_meta = []
        for feat, dtype in self.feature_dtypes.items():
            if feat in self.categorical_encodings:
                entry_type = "c"
            else:
                dt = dtype.lower()
                if dt.startswith("int"):
                    entry_type = "int"
                elif dt.startswith("float"):
                    entry_type = "float"
                else:
                    entry_type = dt  # keep as-is for other dtypes

            entry = {KEY_NAME: feat, KEY_TYPE: entry_type}
            if feat in self.categorical_encodings:
                entry[KEY_VALUES] = self.categorical_encodings[feat]
            features_meta.append(entry)

        # quality recalibration table
        quality_recalibration_table = [
            self.x_lut.tolist(),
            self.y_lut.tolist(),
        ]

        # Remove any existing downsample segments and add new ones
        # to ensure exactly one downsample segment per training set
        n_pos = self.data_frame.height - self.n_neg
        downsample_positive = {
            "name": "downsample",
            "funnel": n_pos,
            "pass": n_pos,
            "type": TYPE_DOWNSAMPLE,
            "method": METHOD_RANDOM,
            "seed": self.seed,
        }
        downsample_negative = {
            "name": "downsample",
            "funnel": self.n_neg,
            "pass": self.n_neg,
            "type": TYPE_DOWNSAMPLE,
            "method": METHOD_RANDOM,
            "seed": self.seed,
        }

        # Remove existing downsample segments and append the new ones
        self.pos_stats[KEY_FILTERS] = [f for f in self.pos_stats[KEY_FILTERS] if f.get(KEY_TYPE) != TYPE_DOWNSAMPLE]
        self.pos_stats[KEY_FILTERS].append(downsample_positive)

        self.neg_stats[KEY_FILTERS] = [f for f in self.neg_stats[KEY_FILTERS] if f.get(KEY_TYPE) != TYPE_DOWNSAMPLE]
        self.neg_stats[KEY_FILTERS].append(downsample_negative)

        # stats and priors
        stats = {
            "negative": self.neg_stats,
            "positive": self.pos_stats,
            "prior_train_error": self.prior_train_error,
        }

        # Save comprehensive metadata
        metadata = {
            "model_paths": model_paths,
            "training_results": self.training_results,
            "chrom_to_model": chrom_to_model_file,
            "features": features_meta,
            "quality_recalibration_table": quality_recalibration_table,
            "filtering_stats": stats,
            "model_params": self.model_params,
            "training_parameters": {
                "max_qual": self.max_qual,
                "effective_bases_covered": self.effective_bases_covered,
                "snvq_prefactor": self.snvq_prefactor,
            },
            "metadata": self.user_metadata,
        }

        with metadata_path.open("w") as fh:
            json.dump(metadata, fh, indent=2)
        logger.info(f"Saved metadata → {metadata_path}")
        logger.info(
            "Metadata includes %d chromosome to model mappings and %d features",
            len(self.chrom_to_fold),
            len(features_meta),
        )

    # ───────────────────────── entry point ──────────────────────────────
    def run(self) -> None:
        logger.debug("Starting SRSNVTrainer.run()")
        self.train()
        self.save()
        logger.debug("Finished SRSNVTrainer.run()")


# ───────────────────────── CLI helpers ────────────────────────────────────
def _cli() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train SingleReadSNV classifier", allow_abbrev=True)
    ap.add_argument("--positive", required=True, help="Parquet with label=1 rows")
    ap.add_argument("--negative", required=True, help="Parquet with label=0 rows")
    ap.add_argument(
        "--training-regions",
        required=True,
        help="Interval list file (.interval_list) containing training regions",
    )
    ap.add_argument("--k-folds", type=int, default=1, help="Number of CV folds (≥1)")
    ap.add_argument(
        "--model-params",
        help="XGBoost params as key=value tokens separated by ':' "
        "(e.g. 'eta=0.1:max_depth=8') or a path to a JSON file",
    )
    ap.add_argument("--output", required=True, help="Output directory")
    ap.add_argument("--basename", default="", help="Basename prefix for outputs")
    ap.add_argument(
        "--features",
        help="Colon-separated list of feature columns to use "
        "(e.g. 'X_HMER_REF:X_HMER_ALT:RAW_VAF') – if omitted, use all",
    )
    ap.add_argument("--random-seed", type=int, default=None)
    ap.add_argument("--verbose", action="store_true", help="Enable debug logging")
    ap.add_argument(
        "--max-qual",
        type=float,
        default=100.0,
        help="Maximum Phred score for model quality",
    )
    ap.add_argument(
        "--stats-file",
        required=True,
        help="JSON file with filtering stats containing positive (filters_random_sample),"
        " and negative (filters_full_output). Obtanied from snvfind -S",
    )
    ap.add_argument(
        "--mean-coverage",
        type=float,
        help="Mean coverage of the sample",
    )
    ap.add_argument(
        "--quality-lut-size",
        type=int,
        default=1000,
        help="Number of points in the MQUAL→SNVQ lookup table (default 1000)",
    )
    ap.add_argument(
        "--metadata",
        action="append",
        default=[],
        help="Additional metadata key=value pairs (can be given multiple times)",
    )
    ap.add_argument(
        "--use-gpu",
        action="store_true",
        help="Use GPU for XGBoost training (requires CUDA-enabled XGBoost)",
    )
    ap.add_argument(
        "--use-float32",
        action="store_true",
        help="Downcast features to float32 to reduce memory usage",
    )
    ap.add_argument(
        "--use-kde-smoothing",
        action="store_true",
        help="Use adaptive KDE for quality score smoothing (default: False)",
    )
    ap.add_argument(
        "--single-model-split",
        action="store_true",
        help="Use single-model split (train/val/test) instead of k-fold CV",
    )
    ap.add_argument(
        "--holdout-chromosomes",
        type=str,
        default=None,
        help="Comma-separated list of chromosomes to hold out for testing",
    )
    ap.add_argument(
        "--val-chromosomes",
        type=str,
        default=None,
        help="Comma-separated list of chromosomes for validation (with --single-model-split)",
    )
    ap.add_argument("--val-fraction", type=float, default=0.1, help="Validation fraction for hash-based split")
    ap.add_argument("--split-hash-key", default="RN", help="Column for hash-based train/val split")
    ap.add_argument("--split-manifest-in", default=None, help="Path to input split manifest JSON")
    ap.add_argument("--split-manifest-out", default=None, help="Path to save split manifest JSON")
    return ap.parse_args()


# ───────────────────────── main entry point ──────────────────────────────
def main() -> None:
    args = _cli()
    if args.verbose:
        logger.setLevel(logging.DEBUG)
        for handler in logger.handlers:
            handler.setLevel(logging.DEBUG)
    trainer = SRSNVTrainer(args)
    trainer.run()


if __name__ == "__main__":
    main()
