#!/usr/bin/env python3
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
#    Add additional feature annotations to featuremap, to be used from single-read SNV qual recalibration
# featuremap_to_dataframe.py
# --------------------------

# Convert a *feature-map* VCF (one sample, FORMAT lists = supporting reads)
# to a tidy **per-read** Parquet dataframe.

# Pipeline:

# 1.  **Header parse** via `bcftools view -h`
#     • Collect INFO / FORMAT IDs, Number, Type, enum list `{A,C,G,T}`
# 2.  **Query** necessary columns with `bcftools query`
#     • Streaming to a temporary TSV to keep memory low
# 3.  **Polars ingest**
#     • POS → Int64
#     • INFO scalar casting   (`cast_scalar`)
#     • FORMAT list handling  (`cast_list`)
#       – split, null-replace
#       – numeric cast when appropriate
#       – list columns stay Utf8
# 4.  **Enum padding**
#     • Append stub rows so every categorical column registers all levels
# 5.  **Explode** list columns → one row per read
# 6.  **Write** Parquet

# The whole conversion runs inside a `pl.StringCache()` context so any
# categorical columns created later share the same global dictionary.

# `--filtered-shards` / `--filtered-shards-list` replace steps 1-3 with per-shard outputs of the Rust
# `featuremap-rs filter` (src/featuremap/featuremap-rs). They are re-cut into the same region grid and go through
# the same merge / downsample code, so the result equals `--input` on the concatenated shards (merge_filtered_shards).

from __future__ import annotations

import argparse
import gzip
import json
import logging
import multiprocessing as _mp
import os
import re
import resource
import shutil
import subprocess
import tempfile
import traceback
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
import polars as pl
from ugbio_core.logger import logger as log
from ugbio_core.vcf_utils import get_vcf_sample_names

from ugbio_featuremap.featuremap_utils import (
    CELL_HMER_INDEL,
    CELL_SEP,
    FeatureMapFields,
    cell_key_expr,
    is_hmer_indel_expr,
    is_indel_expr,
    is_non_hmer_indel_expr,
)
from ugbio_featuremap.filter_dataframe import (
    FIELD_GNOMAD_AF,
    FIELD_ID,
    FIELD_UG_HCR,
    KEY_FIELD,
    KEY_FILTERS,
    KEY_NAME,
    KEY_OP,
    KEY_TYPE,
    KEY_VALUE,
    KEY_VALUE_FIELD,
    OP_ANY_OF,
    TYPE_DOWNSAMPLE,
    TYPE_RAW,
    TYPE_REGION,
    TYPE_UNKNOWN,
    TYPE_UNNAMED,
    _create_filter_columns,
    _create_final_filter_column,
    validate_filter_config,
)

# Configuration constants
DEFAULT_JOBS = 0  # 0 means auto-detect CPU cores
CHUNK_BP_DEFAULT = 10_000_000  # 10 Mbp per processing chunk (also the max clamp for adaptive sizing)
MAX_DEBUG_FILES_TO_SHOW = 3  # Number of file paths to show in debug logs

# --- Adaptive genome-window sizing for the VCF→Parquet region parallelism ---------------------
# Each parallel worker streams its whole region into a single *exploded* Polars frame
# (one row per read × ~44 list FORMAT fields), so its peak memory scales with
# records-in-window × reads-per-locus. reads-per-locus is bounded by the pipeline's
# max_coverage filter, so it is enough to bound the *record count* per window to keep any
# single worker's frame bounded — regardless of how dense the featuremap is.
#
# We therefore size each window so it holds ~TARGET_RECORDS_PER_WINDOW records:
#     window_bp = clamp(round(genome_bp * TARGET / max(total_records, 1)), MIN_WINDOW_BP, CHUNK_BP_DEFAULT)
#
# Sanity check (dense whole-genome duplex-hmer featuremap, ~349M records over a ~3.1 Gbp genome):
#     3.1e9 * 300_000 / 3.49e8 ≈ 2.66e6  → ~2.7 Mbp windows (in the target 2-3 Mbp band).
# A sparse featuremap stays at the 10 Mbp cap: the cap kicks in when
#     total_records ≤ genome_bp * TARGET / CHUNK_BP_DEFAULT ≈ 3.1e9 * 300_000 / 1e7 ≈ 9.3e7,
# i.e. below ~93M records genome-wide the window is clamped to 10 Mbp, so existing
# small/sparse-file behavior is unchanged.
TARGET_RECORDS_PER_WINDOW = 300_000  # aim for ~300k VCF records per parallel window
MIN_WINDOW_BP = 250_000  # never go below 250 kbp windows (avoids pathological window explosion)
COL_X_HMER_RUN = "X_HMER_RUN"  # length of the reference homopolymer run an hmer indel changes
COL_X_IC = "X_IC"  # Indel-class column emitted by snvfind: "ins"/"del" for hmer-indels, null for SNVs

# Duplex / consensus per-read tags used to classify a read's molecule type for the duplex oversampling of the
# training set (duplex_pe consensus CRAMs, paired-end):
#   * CS = the molecule id, shared across BOTH strands and BOTH mates -> the ONLY correct molecule key.
#   * dx:i:1 marks a DUPLEX molecule (both strands present); absent (null) otherwise. It is coverage-based (set on
#     every read of the molecule), so it tags a duplex molecule even when only one strand flagged the variant
#     here (the informative case). This is the only duplex marker used (DS is not used for classification).
#   * po = the molecular strand as pair orientation (F1R2 / F2R1); the two strands of a duplex have opposite po.
#   * nf/nr = consensus family sizes keyed by alignment orientation; on paired data the two mates of ONE strand
#     have opposite nf/nr, so nf/nr is NOT the molecular strand (used only for "is this a consensus read").
#   * MI is per-strand, so it must NOT be used to pair the two strands.
COL_NF = "nf"
COL_NR = "nr"
COL_CS = "CS"
COL_DX = "dx"
COL_PO = "po"
COL_X_INDEL_CLASS = "X_INDEL_CLASS"  # "hmer"/"non_hmer" on indel rows; absent -> indels treated as hmer
COL_CHROM = "CHROM"
COL_POS = "POS"

# duplex_group categories (see _add_duplex_group_column). "full" = coverage (dx==1, from the consensus CRAM);
# "both strands flag" is observed agreement in the featuremap (keyed on CS + variant):
#   duplex_pe_full – dx==1: duplex molecule (both strands present)
#   duplex         – no dx but this molecule flags the variant on both strands (both po orientations)
#   ssc            – single-strand consensus (only one strand flags)
#   singleton      – no consensus family (nf==0 and nr==0)
# Only reads that SHOW the variant appear in the featuremap, so a non-dx molecule whose other strand matched
# reference (emitted no row) is not distinguishable from ssc here — that finer split needs the CRAM/tensor.
DUPLEX_GROUP_COL = "duplex_group"
DUPLEX_GROUP_DUPLEX_PE_FULL = "duplex_pe_full"
DUPLEX_GROUP_DUPLEX = "duplex"
DUPLEX_GROUP_SSC = "ssc"
DUPLEX_GROUP_SINGLETON = "singleton"
# Default priority orders (highest first); FP and TP use the same completeness ladder.
DUPLEX_PRIORITY_FP = [
    DUPLEX_GROUP_DUPLEX_PE_FULL,
    DUPLEX_GROUP_DUPLEX,
    DUPLEX_GROUP_SSC,
    DUPLEX_GROUP_SINGLETON,
]


def _validate_duplex_oversample_priority(duplex_oversample_priority: list[str] | None) -> None:
    """Raise ``ValueError`` if ``duplex_oversample_priority`` names anything but a duplex_group tier."""
    if not duplex_oversample_priority:
        return
    unknown = [t for t in duplex_oversample_priority if t not in DUPLEX_PRIORITY_FP]
    if unknown:
        raise ValueError(
            f"Unknown duplex_oversample_priority tier(s) {unknown}; valid tiers: {', '.join(DUPLEX_PRIORITY_FP)}"
        )
    dupes = sorted({t for t in duplex_oversample_priority if duplex_oversample_priority.count(t) > 1})
    if dupes:
        raise ValueError(
            f"duplex_oversample_priority lists tier(s) {dupes} more than once: {duplex_oversample_priority}"
        )


def _validate_unit_fractions(**fractions: float | None) -> None:
    """Raise ``ValueError`` if any given (non-None) fraction option lies outside [0, 1] (or is NaN)."""
    bad = {k: v for k, v in fractions.items() if v is not None and not 0.0 <= float(v) <= 1.0}
    if bad:
        raise ValueError(f"fraction option(s) must be in [0, 1]: {bad}")


def _unit_fraction(text: str) -> float:
    """argparse ``type`` for a fraction in [0, 1]."""
    try:
        value = float(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid float value: {text!r}") from e
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {value}")
    return value


def _configure_logging(log_level: int, *, check_worker_cache: bool = False) -> None:
    """
    Configure logging for the current process.

    Parameters
    ----------
    log_level : int
        Logging level to configure (e.g., logging.INFO, logging.DEBUG)
    check_worker_cache : bool
        If True, check if logging is already configured at this level (for worker processes).
        If False, always reconfigure (for main process).
    """
    # Use function attribute to track configured log level in worker processes
    # This avoids using global variables
    if not hasattr(_configure_logging, "_worker_log_level"):
        _configure_logging._worker_log_level = None  # type: ignore[attr-defined]

    # For worker processes, only configure if not already configured or if level changed
    if check_worker_cache and _configure_logging._worker_log_level == log_level:  # type: ignore[attr-defined]
        return

    # Reconfigure the root logger for this process.
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    root_logger.setLevel(log_level)
    log.setLevel(log_level)
    if log.handlers:
        # Avoid double logging when the shared logger already has handlers.
        log.propagate = False
        for handler in log.handlers:
            handler.setLevel(log_level)

    # Track configured level for worker processes
    if check_worker_cache:
        _configure_logging._worker_log_level = log_level  # type: ignore[attr-defined]


@dataclass
class ColumnConfig:
    """Configuration for column processing."""

    # Metadata dictionaries
    info_meta: dict  # INFO field metadata (e.g. {X_HMER_REF: {"num": "1", "type": "String", "cat": None}})
    fmt_meta: dict  # FORMAT fields metadata (e.g. {DP: {"num": "1", "type": "Integer", "cat": None}})

    # Field names
    info_ids: list[str]  # INFO field names (e.g. X_NEXT1)
    fmt_ids: list[str]  # FORMAT field names (e.g. DP, MQUAL)
    scalar_fmt_ids: list[str]  # FORMAT field names with scalar values (e.g. DP)
    list_fmt_ids: list[str]  # FORMAT field names with list values (e.g. MQUAL)

    # Expand columns
    expand_columns: dict[str, int] | None = None  # columns to expand into multiple columns (e.g. {"AD": 2})
    expand_sizes: list[int] | None = None  # Size of each expand column

    # Indices
    list_indices: list[int] | None = None  # 0-based column indices for list columns
    expand_indices: list[int] | None = None  # 0-based column indices for expand columns


@dataclass
class VCFJobConfig:
    """Static metadata shared by all workers."""

    bcftools_path: str
    awk_script: str
    columns: list[str]
    schema: dict[str, pl.PolarsDataType]
    column_config: ColumnConfig
    sample_list: list[str]
    log_level: int
    read_filters: dict | None = None


# ───────────────── header helpers ────────────────────────────────────────────
# Allow escaped quotes (\") within the Description text
_QUOTED_VALUE = r'"((?:[^"\\]|\\.)*)'

INFO_RE = re.compile(rf"##INFO=<ID=([^,]+),Number=([^,]+),Type=([^,]+),Description={_QUOTED_VALUE}")
FORMAT_RE = re.compile(rf"##FORMAT=<ID=([^,]+),Number=([^,]+),Type=([^,]+),Description={_QUOTED_VALUE}")

# Flag→Utf8: bcftools query outputs "1"/"."; Polars can't parse "1" as Boolean.
# With Utf8, "." becomes null (via null_values) and "1" is non-null — is_null()/is_not_null() works.
_POLARS_DTYPE = {"Integer": pl.Int64, "Float": pl.Float64, "Flag": pl.Utf8}
# VCF column names – imported from FeatureMapFields for consistency
CHROM = FeatureMapFields.CHROM.value
POS = FeatureMapFields.POS.value
REF = FeatureMapFields.REF.value
ALT = FeatureMapFields.ALT.value
QUAL = FeatureMapFields.QUAL.value
FILTER = FeatureMapFields.FILTER.value
ID = FeatureMapFields.ID.value
SAMPLE = FeatureMapFields.SAMPLE.value
X_ALT = FeatureMapFields.X_ALT.value
MQUAL = FeatureMapFields.MQUAL.value
SNVQ = FeatureMapFields.SNVQ.value
# Reserved/fixed VCF columns (cannot be overridden)
RESERVED = {CHROM, POS, REF, ALT, QUAL, FILTER}

# Category dictionaries
ALT_ALLELE_CATS = ["A", "C", "G", "T"]
REF_ALLELE_CATS = ALT_ALLELE_CATS + [
    "R",
    "Y",
    "K",
    "M",
    "S",
    "W",
    "B",
    "D",
    "H",
    "V",
    "N",
]

# Aggregation types and their Polars dtypes for aggregate mode
AGGREGATION_TYPES = [
    ("mean", pl.Float64),
    ("min", pl.Float64),
    ("max", pl.Float64),
    ("count", pl.Int64),
    ("count_zero", pl.Int64),
]


# ───────────────── read filter functions ─────────────────────────────────────


def _load_read_filters(read_filters_json: str | None, read_filter_json_key: str | None = None) -> dict | None:
    """
    Load read filters from JSON file.

    Parameters
    ----------
    read_filters_json : str | None
        Path to JSON file containing read filters
    read_filter_json_key : str | None
        Specific key in the JSON file to extract filters from.
        If None, uses the entire JSON content.

    Returns
    -------
    dict | None
        Filter configuration dictionary or None if no filters provided
    """
    if not read_filters_json:
        log.debug("No read_filters_json provided")
        return None

    log.info(f"Loading read filters from: {read_filters_json}")
    try:
        with open(read_filters_json) as f:
            filter_data = json.load(f)

        if read_filter_json_key:
            log.info(f"Extracting filters from key: '{read_filter_json_key}'")
            if read_filter_json_key not in filter_data:
                raise ValueError(f"Key '{read_filter_json_key}' not found in filter JSON file {read_filters_json}")
            result = filter_data[read_filter_json_key]
        else:
            log.info("Using entire JSON file content as filters")
            result = filter_data

        log.info(f"Loaded filter configuration: {json.dumps(result, indent=2)[:500]}...")
        return result

    except FileNotFoundError as e:
        raise RuntimeError(f"File not found: {read_filters_json}\n{e}") from e
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Failed to load read filters from {read_filters_json}\n{e}") from e


def _prepare_filter_config(read_filters: dict | list | None) -> list[dict]:
    """
    Extract and validate filter configuration from input.

    Returns list of validated filter dictionaries, excluding raw/downsample filters.
    """
    if isinstance(read_filters, list):
        all_filters = read_filters
    else:
        all_filters = read_filters.get(KEY_FILTERS, [])

    filters_to_apply = [f for f in all_filters if f.get(KEY_TYPE) not in {TYPE_RAW, TYPE_DOWNSAMPLE}]

    if not filters_to_apply:
        log.debug("No applicable filters found (only raw/downsample filters present)")
        return []

    log.debug(f"Filters to apply ({len(filters_to_apply)}):")
    for i, f in enumerate(filters_to_apply):
        log.debug(
            f"  {i+1}. {f.get(KEY_NAME, TYPE_UNNAMED)}: {f.get(KEY_FIELD)} {f.get(KEY_OP)} "
            f"{f.get(KEY_VALUE, f.get(KEY_VALUE_FIELD, 'N/A'))}"
        )

    filter_config = {KEY_FILTERS: filters_to_apply}
    try:
        validate_filter_config(filter_config)
    except Exception as e:
        filter_names = [f.get(KEY_NAME, f.get(KEY_TYPE, TYPE_UNNAMED)) for f in filters_to_apply]
        log.error(f"FATAL: Filter validation failed. Filters: {filter_names}")
        log.error(f"Validation error: {e}")
        raise RuntimeError(f"Filter validation failed for filters {filter_names}: {e}") from e

    return filters_to_apply


def _region_null_handled_mask(rule: dict, mask: pl.Expr) -> pl.Expr:
    """Apply the VCF-specific null handling of a region ``rule`` to its boolean ``mask`` expression.

    - gnomAD_AF: null = not in gnomAD = rare (passes)
    - ID == ".": null = "." in VCF = not in dbSNP (passes)
    - UG_HCR != ...: null = not in HCR (fails)
    Other rules return ``mask`` itself (identity), so callers can tell nothing was applied.
    """
    if rule.get(KEY_TYPE) != TYPE_REGION:
        return mask
    field_name = rule.get(KEY_FIELD, "")
    if field_name == FIELD_GNOMAD_AF:
        return mask | pl.col(FIELD_GNOMAD_AF).is_null()
    if field_name == FIELD_ID and rule.get(KEY_OP) == "eq" and rule.get(KEY_VALUE) == ".":
        return mask | pl.col(FIELD_ID).is_null()
    if field_name == FIELD_UG_HCR and rule.get(KEY_OP) == "ne":
        return mask & pl.col(FIELD_UG_HCR).is_not_null()
    return mask


def _apply_null_handling_to_filters(
    lazy_frame: pl.LazyFrame, filters_to_apply: list[dict], filter_cols: list[str]
) -> pl.LazyFrame:
    """
    Apply special null-handling logic for specific fields.

    - gnomAD_AF: null = not in gnomAD = rare (should pass filter)
    - ID: null = "." in VCF = not in dbSNP (special handling)
    - UG_HCR: null = not in HCR (should fail filter)

    ``filter_cols`` must be the list returned by ``_create_filter_columns`` for ``filters_to_apply``: one column
    per rule, in rule order. Rules are paired with their columns positionally, so duplicate rule names (whose
    columns get a ``__<n>`` suffix) and unnamed rules are handled. Composite (``any_of``) rules are handled per
    leaf when their columns are created (see :func:`_region_null_handled_mask` / ``leaf_hook``).
    """
    if len(filters_to_apply) != len(filter_cols):
        raise ValueError(
            f"filter_cols ({len(filter_cols)}) must pair 1:1 with filters_to_apply ({len(filters_to_apply)})"
        )
    for f, col_name in zip(filters_to_apply, filter_cols, strict=True):
        if f.get(KEY_OP) == OP_ANY_OF:
            continue  # handled per leaf inside the composite mask
        col = pl.col(col_name)
        handled = _region_null_handled_mask(f, col)
        if handled is not col:
            log.debug(f"Adding null handling for {f.get(KEY_FIELD)} filter column '{col_name}'")
            lazy_frame = lazy_frame.with_columns(handled.alias(col_name))

    return lazy_frame


def _log_filter_statistics(df_with_filters: pl.DataFrame, filter_cols: list[str]) -> None:
    """Log per-filter and combined statistics showing pass/fail counts."""
    total = df_with_filters.height
    log.debug(f"Filter statistics for region (total rows: {total:,}):")
    for col in filter_cols:
        if col in df_with_filters.columns:
            pass_count = df_with_filters[col].sum()
            fail_count = total - pass_count
            pct = 100.0 * pass_count / total if total > 0 else 0
            log.debug(f"  {col}: {pass_count:,} pass ({pct:.1f}%) / {fail_count:,} fail")

    if "__filter_final" in df_with_filters.columns:
        final_pass = df_with_filters["__filter_final"].sum()
        final_fail = total - final_pass
        pct = 100.0 * final_pass / total if total > 0 else 0
        log.debug(f"  __filter_final (ALL COMBINED): {final_pass:,} pass ({pct:.1f}%) / {final_fail:,} fail")


def _apply_read_filters(frame: pl.DataFrame, read_filters: dict | list | None) -> pl.DataFrame:
    """
    Apply read filters to a dataframe using the existing filter framework.

    Parameters
    ----------
    frame : pl.DataFrame
        Input dataframe to filter
    read_filters : dict | list | None
        Filter configuration in the same format as used by filter_dataframe.py

    Returns
    -------
    pl.DataFrame
        Filtered dataframe containing only reads that pass all filters
    """
    if not read_filters or frame.is_empty():
        if not read_filters:
            log.info("No read filters provided - skipping filter step")
        if frame.is_empty():
            log.debug("Empty dataframe - skipping filter step")
        return frame

    log.info(f"Starting read filter application on {frame.height:,} rows")

    try:
        filters_to_apply = _prepare_filter_config(read_filters)
        if not filters_to_apply:
            log.info("No read filters provided - skipping filter step")
            return frame

        log.debug(f"Applying {len(filters_to_apply)} filters to dataframe with {frame.height:,} rows")

        lazy_frame = frame.lazy()
        lazy_frame, filter_cols = _create_filter_columns(
            lazy_frame, filters_to_apply, leaf_hook=_region_null_handled_mask
        )
        log.debug(f"Created filter columns: {filter_cols}")

        lazy_frame = _apply_null_handling_to_filters(lazy_frame, filters_to_apply, filter_cols)
        lazy_frame = _create_final_filter_column(lazy_frame, filter_cols, None)

        df_final = lazy_frame.collect()
        _log_filter_statistics(df_final, filter_cols)

        filtered_frame = df_final.filter(pl.col("__filter_final")).select(pl.exclude("^__filter_.*$"))

        log.debug(f"Read filtering: {frame.height:,} → {filtered_frame.height:,} reads")
        return filtered_frame

    except Exception as e:
        filter_summary = []
        try:
            all_filters = read_filters if isinstance(read_filters, list) else read_filters.get("filters", [])
            for f in all_filters:
                filter_summary.append(f.get(KEY_NAME, f.get(KEY_TYPE, TYPE_UNNAMED)))
        except Exception:
            filter_summary = ["<error parsing filters>"]

        log.error(f"FATAL: Unexpected error applying read filters. Filters: {filter_summary}")
        log.error(f"Error: {e}")
        raise RuntimeError(f"Unexpected error applying read filters {filter_summary}: {e}") from e


# ───────────────── header helpers ────────────────────────────────────────────


def _enum(desc: str) -> list[str] | None:
    """
    Extract a comma-separated enumeration from an INFO/FORMAT description.

    Example
    -------
    >>> _enum("Reference base {A,C,G,T}")
    ['A', 'C', 'G', 'T']

    Returns
    -------
    list[str] | None
        Ordered list of category strings if a {...} pattern is found,
        otherwise ``None``.
    """
    m = re.search(r"\{([^}]*)}", desc)
    if not m:
        return None
    # Return deterministically-ordered categories
    return sorted(m.group(1).split(","))


def header_meta(vcf: str, bcftools_path: str, threads: int = 0) -> tuple[dict, dict]:
    """
    Parse the VCF header and build dictionaries with tag metadata.

    Parameters
    ----------
    vcf
        Path to input VCF/BCF (bgzipped ok).
    bcftools_path
        Absolute path to the ``bcftools`` executable.
    threads
        Number of threads for bcftools (0 = auto-detect).

    Returns
    -------
    (info_meta, format_meta)
        Two dicts keyed by tag name.  Each value is::

            {
                "num":   str,          # Number= in header
                "type":  str,          # Type= in header
                "cat":   list[str] | None   # enumeration from {_,..._}
            }
    """
    log.debug(f"Parsing VCF header from {vcf}")
    cmd = [bcftools_path, "view", "-h"]
    if threads > 0:
        cmd.extend(["--threads", str(threads)])
    cmd.append(vcf)

    txt = subprocess.check_output(cmd, text=True)
    info, fmt = _header_meta_from_text(txt)
    log.info(f"Parsed header: {len(info)} INFO fields, {len(fmt)} FORMAT fields")
    log.debug(f"INFO fields: {list(info.keys())}")
    log.debug(f"FORMAT fields: {list(fmt.keys())}")
    return info, fmt


def _header_meta_from_text(txt: str) -> tuple[dict, dict]:
    """The ``header_meta`` dictionaries from header text (as printed by ``bcftools view -h``)."""
    info, fmt = {}, {}
    for m in INFO_RE.finditer(txt):
        k, n, t, d = m.groups()
        info[k] = {"num": n, "type": t, "cat": _enum(d)}
    for m in FORMAT_RE.finditer(txt):
        k, n, t, d = m.groups()
        fmt[k] = {"num": n, "type": t, "cat": _enum(d)}
    return info, fmt


def _cast_expr(col: str, meta: dict) -> pl.Expr:
    """
    Build a Polars expression that
    1. normalises "" / "." → null
    2. fills remaining nulls
    3. casts to the final dtype
    """
    base = pl.when(pl.col(col).cast(pl.Utf8).is_in(["", "."])).then(None).otherwise(pl.col(col))

    # ---- categorical handling -------------------------------------------
    if meta["cat"]:
        cats = meta["cat"] + ([] if "" in meta["cat"] else [""])
        return base.fill_null(value="").cast(pl.Enum(cats), strict=True).alias(col)
    elif meta["type"] == "Flag":
        return base.alias(col)
    elif meta["type"] in _POLARS_DTYPE:
        return base.fill_null(value=0).cast(_POLARS_DTYPE[meta["type"]], strict=True).alias(col)

    # ---- default (Utf8) --------------------------------------------------
    return base.alias(col)


def _resolve_bcftools_command() -> str:
    """
    Locate ``bcftools`` on $PATH and return its absolute path.

    Raises
    ------
    RuntimeError
        If the executable is not found.
    """
    path = shutil.which("bcftools")
    if path is None:
        raise RuntimeError("bcftools not found in $PATH")
    return path


def _resolve_bedtools_command() -> str:
    """Locate ``bedtools`` on $PATH."""
    path = shutil.which("bedtools")
    if path is None:
        raise RuntimeError("bedtools not found in $PATH")
    return path


def _parse_vcf_contigs(vcf_path: str, bcftools_path: str) -> list[tuple[str, int]]:
    """
    Parse ``##contig=<ID=...,length=...>`` lines from the VCF header.

    Only IDs that are strictly alphanumeric (letters / digits only) are kept, matching
    the contigs that :func:`_generate_genomic_regions` will actually window over.

    Returns
    -------
    list[tuple[str, int]]
        List of ``(contig_id, length)`` tuples.

    Raises
    ------
    RuntimeError
        If no suitable ``##contig`` lines are found.
    """
    header = subprocess.check_output([bcftools_path, "view", "-h", vcf_path], text=True)
    return _contigs_from_header_text(header)


def _contigs_from_header_text(header: str) -> list[tuple[str, int]]:
    """The alphanumeric ``##contig`` (ID, length) pairs of header text; see :func:`_parse_vcf_contigs`."""
    contig_re = re.compile(r"##contig=<ID=([^,>]+),length=(\d+)")
    contigs: list[tuple[str, int]] = [
        (cid, int(length))
        for cid, length in (m.groups() for m in contig_re.finditer(header))
        if re.fullmatch(r"[A-Za-z0-9]+", cid)
    ]
    if not contigs:
        raise RuntimeError("No suitable ##contig lines found in VCF header")
    return contigs


def _count_vcf_records(vcf_path: str, bcftools_path: str) -> int | None:
    """
    Return the total number of records in a VCF, read cheaply from its index.

    Uses ``bcftools index -n`` which reads the record count from the ``.tbi``/``.csi``
    index without scanning the file body (fast even for whole-genome featuremaps).

    Returns
    -------
    int | None
        The record count, or ``None`` if it cannot be determined (e.g. missing index
        or an unexpected bcftools output). Callers should fall back to a fixed window
        size in that case rather than doing a slow ``bcftools view | wc``.
    """
    try:
        out = subprocess.check_output([bcftools_path, "index", "-n", vcf_path], text=True).strip()
        return int(out)
    except (subprocess.CalledProcessError, ValueError, OSError) as exc:
        log.warning(
            f"Could not determine VCF record count via 'bcftools index -n' ({exc}); "
            "falling back to the fixed default window size for region sizing"
        )
        return None


def _choose_window_bp(
    total_records: int,
    genome_bp: int,
    *,
    target_records_per_window: int = TARGET_RECORDS_PER_WINDOW,
    min_window_bp: int = MIN_WINDOW_BP,
    max_window_bp: int = CHUNK_BP_DEFAULT,
) -> int:
    """
    Choose a genome window size (bp) by variant-record density.

    Sizes windows so each holds roughly ``target_records_per_window`` records, which bounds
    each parallel worker's exploded frame (records × reads-per-locus) regardless of how dense
    the featuremap is::

        window_bp = clamp(round(genome_bp * target / max(total_records, 1)), min_window_bp, max_window_bp)

    The result is monotonic: more records → smaller-or-equal window. A sparse featuremap is
    clamped to ``max_window_bp`` (the historical fixed default), leaving small-file behavior
    unchanged.
    """
    if genome_bp <= 0:
        return max_window_bp
    raw = round(genome_bp * target_records_per_window / max(total_records, 1))
    return int(max(min_window_bp, min(raw, max_window_bp)))


def _generate_genomic_regions(
    vcf_path: str,
    jobs: int,
    bcftools_path: str,
    bedtools_path: str,
    window_size: int,
) -> list[str]:
    """
    Return a *large* list of fixed-size windows (chr:start-end).

    If *window_size* is None it is chosen so that the number of windows is
    ~10× ``jobs``.
    """
    log.debug("Extracting contig information from VCF header")
    contigs = _parse_vcf_contigs(vcf_path, bcftools_path)
    log.debug(f"Found {len(contigs)} contigs: {contigs[:5]}{'...' if len(contigs) > 5 else ''}")  # noqa PLR2004
    return _regions_from_contigs(contigs, bedtools_path, window_size)


def _regions_from_contigs(contigs: list[tuple[str, int]], bedtools_path: str, window_size: int) -> list[str]:
    """Fixed-size ``bedtools makewindows`` windows over ``contigs`` as 1-based ``chr:start-end`` strings."""
    # Write genome.sizes tmp file
    with tempfile.NamedTemporaryFile("w", delete=False) as fh:
        for chrom, length in contigs:
            fh.write(f"{chrom}\t{length}\n")
        genome_sizes_path = fh.name

    try:
        # bedtools makewindows
        log.info(f"Generating genomic regions with window size {window_size:,} bp")
        proc = subprocess.run(
            [
                bedtools_path,
                "makewindows",
                "-g",
                genome_sizes_path,
                "-w",
                str(window_size),
            ],
            check=True,
            text=True,
            capture_output=True,
        )
    finally:
        Path(genome_sizes_path).unlink(missing_ok=True)

    regions: list[str] = []
    for line in proc.stdout.strip().split("\n"):
        chrom, start0, end = line.split("\t")
        regions.append(f"{chrom}:{int(start0)+1}-{end}")  # convert to 1-based inclusive
    return regions


def _sanity_check_format_numbers(
    format_ids: list[str], fmt_meta: dict, expand_columns: dict[str, int] | None = None
) -> None:
    """
    Raise an error if any FORMAT tag has a Number we do not support. (not "1" or ".")
    When in aggregate mode, we allow all Number values for expand columns.
    """
    expand_columns = expand_columns or {}
    for tag in format_ids:
        num = fmt_meta[tag]["num"]
        if num not in {"1", "."}:
            if tag not in expand_columns:
                raise ValueError(
                    f"Unsupported FORMAT field {tag}: Number={num}. "
                    "Only '1' (scalar) or '.' (variable list) are supported. "
                    "Use --drop-format to exclude this tag."
                )


def _split_format_ids(format_ids: list[str], fmt_meta: dict) -> tuple[list[str], list[str]]:
    """Return (scalar_ids, list_ids) according to Number=."""
    scalar = [k for k in format_ids if fmt_meta[k]["num"] == "1"]
    return scalar, [k for k in format_ids if k not in scalar]


def _make_query_string(format_ids: list[str], query_info: list[str]) -> str:
    """Build the bcftools query format string (includes %QUAL and %ID)."""
    bracket = "[" + "\t".join(f"%{t}" for t in format_ids) + "]"
    return (
        "\t".join(
            [
                "%CHROM",
                "%POS",
                "%ID",
                "%QUAL",
                "%REF",
                "%ALT",
                *[f"%INFO/{t}" for t in query_info],
                bracket,
            ]
        )
        + "\n"
    )


def _get_awk_script_path(mode: str = "explode") -> str:
    """Get path to the AWK script for list handling.

    Parameters
    ----------
    mode : str
        Either "explode" or "aggregate" to select the appropriate script.

    Returns
    -------
    str
        Path to the AWK script.
    """
    if mode not in ("explode", "aggregate"):
        raise ValueError(f"Invalid mode: {mode}. Must be 'explode' or 'aggregate'")

    script_name = "explode_lists.awk" if mode == "explode" else "aggregate_lists.awk"

    # First try the standard approach (should work in development and installed package)
    script_dir = Path(__file__).parent
    awk_script = script_dir / script_name
    if awk_script.exists():
        return str(awk_script)

    # Fallback using importlib.resources for robust package resource access
    try:
        import importlib.resources as pkg_resources

        ref = pkg_resources.files("ugbio_featuremap") / script_name
        with pkg_resources.as_file(ref) as awk_path:
            return str(awk_path)
    except ImportError:
        pass

    raise FileNotFoundError(f"AWK script not found: {awk_script}")


def _add_duplex_group_column(frame: pl.DataFrame) -> pl.DataFrame:
    """Annotate each read row with its molecule ``duplex_group`` (see the DUPLEX_GROUP_* constants).

    Classification (per read):
      * ``duplex_pe_full`` – ``dx == 1``: a duplex molecule (both strands present). dx is coverage-based, so this
                             tags the molecule even when only one strand flagged the variant here.
      * ``duplex``         – no dx but this molecule (keyed on ``CS`` + variant) flags the variant on BOTH strands:
                             both ``po`` orientations (F1R2 and F2R1) among its rows. Rows without a valid ``po``
                             carry no strand info and never make a molecule ``duplex`` (nf/nr is alignment
                             orientation on paired data, not the molecular strand).
      * ``ssc``            – single-strand consensus (only one strand flags).
      * ``singleton``      – no consensus family (nf==0 and nr==0).

    Keyed on ``CS`` (never ``MI`` — MI is per-strand). Only reads that SHOW the variant appear in the featuremap, so a
    non-dx molecule whose other strand matched reference (emitted no row) is indistinguishable from ssc here.
    Molecules never span regions, so this is safe per part-file.
    """
    has_nf = COL_NF in frame.columns
    has_nr = COL_NR in frame.columns
    nf = pl.col(COL_NF).cast(pl.Int64, strict=False).fill_null(0) if has_nf else pl.lit(0)
    nr = pl.col(COL_NR).cast(pl.Int64, strict=False).fill_null(0) if has_nr else pl.lit(0)
    dx_full = (
        (pl.col(COL_DX).cast(pl.Int64, strict=False) == 1).fill_null(value=False)
        if COL_DX in frame.columns
        else pl.lit(value=False)
    )
    # Molecular strand = po (F1R2 / F2R1). nf/nr is alignment orientation on paired data, NOT the strand, so it is
    # never used here. A read without a valid po (or a frame without a po column) carries no strand info: it can
    # still be duplex_pe_full (dx), ssc or singleton, but never "duplex" by observed two-strand agreement.
    if COL_PO in frame.columns:
        po = pl.col(COL_PO).cast(pl.Utf8)
        strand_a = (po == "F1R2").fill_null(value=False)
        strand_b = (po == "F2R1").fill_null(value=False)
    else:
        strand_a = strand_b = pl.lit(value=False)
    frame = frame.with_columns(
        strand_a.alias("_is_fwd"),
        strand_b.alias("_is_rev"),
        ((nf > 0) | (nr > 0)).alias("_is_consensus"),
        dx_full.alias("_ds_full"),
    )
    # Molecule key: CS + the variant descriptors (indel descriptors keep an ins and a del at the same anchor
    # from being treated as the same variant). CS spans both strands + both ends; if CS is absent, fall back to
    # per-row scope so behavior degrades to "single observation".
    mol_keys = [
        c for c in (COL_CHROM, COL_POS, "REF", "ALT", COL_X_IC, "X_IL", "X_INDEL_SEQ", COL_CS) if c in frame.columns
    ]
    if COL_CS in frame.columns and mol_keys:
        # A null CS is not a molecule id: polars would window all null-CS rows of a variant together and call
        # unrelated reads with opposite po "duplex". Such rows keep their own per-row observation.
        has_cs = pl.col(COL_CS).is_not_null()
        has_f = pl.when(has_cs).then(pl.col("_is_fwd").any().over(mol_keys)).otherwise(pl.col("_is_fwd"))
        has_r = pl.when(has_cs).then(pl.col("_is_rev").any().over(mol_keys)).otherwise(pl.col("_is_rev"))
    else:  # no molecule key available -> classify each row on its own observation
        has_f, has_r = pl.col("_is_fwd"), pl.col("_is_rev")
    frame = frame.with_columns(
        pl.when(pl.col("_ds_full"))
        .then(pl.lit(DUPLEX_GROUP_DUPLEX_PE_FULL))
        .when(~pl.col("_is_consensus"))
        .then(pl.lit(DUPLEX_GROUP_SINGLETON))
        .when(has_f & has_r)
        .then(pl.lit(DUPLEX_GROUP_DUPLEX))
        .otherwise(pl.lit(DUPLEX_GROUP_SSC))
        .alias(DUPLEX_GROUP_COL)
    )
    return frame.drop("_is_fwd", "_is_rev", "_is_consensus", "_ds_full")


# Multi-ALT hmer FP enrichment (--hmer-multi-alt-min-share): an hmer-indel row whose CS molecule has >= 2 rows
# carrying the same variant (several family reads agree on the error). The featuremap holds only ALT-carrying
# reads, so this is "at least two family reads agree", not "all crossing reads agree" (that needs the CRAM).
HMER_MULTI_ALT_COL = "_hmer_multi_alt"
_ROW_ID_COL = "_row_id"


def _molecule_variant_keys(columns: list[str]) -> list[str]:
    """Molecule + variant key (CS + variant descriptors), as in :func:`_add_duplex_group_column`; [] without CS."""
    if COL_CS not in columns:
        return []
    return [c for c in (COL_CHROM, COL_POS, "REF", "ALT", COL_X_IC, "X_IL", "X_INDEL_SEQ", COL_CS) if c in columns]


def _is_hmer_indel_expr(columns: list[str]) -> pl.Expr:
    """hmer-indel rows: an indel that is not non-hmer (absent/null class -> hmer); see :func:`is_hmer_indel_expr`."""
    return is_hmer_indel_expr(columns)


def _add_hmer_multi_alt_column(frame: pl.DataFrame) -> pl.DataFrame:
    """Flag hmer-indel rows whose CS molecule has >= 2 rows carrying the same variant (per part: molecules never
    span regions). Without CS (column absent, or a null CS on the row) no molecule is known, so the row is not
    flagged: null-CS rows of one variant are unrelated reads, not one multi-read molecule."""
    keys = _molecule_variant_keys(frame.columns)
    is_hmer = _is_hmer_indel_expr(frame.columns)
    flag = (
        (is_hmer & pl.col(COL_CS).is_not_null() & (pl.len().over(keys) >= 2))  # noqa: PLR2004
        if keys
        else pl.lit(value=False)
    )
    return frame.with_columns(flag.fill_null(value=False).alias(HMER_MULTI_ALT_COL))


def _part_seed(seed: int | None, i: int) -> int | None:
    """Per-part-file sampling seed: ``seed + i``, or ``None`` (unseeded / random) when no seed was given."""
    return None if seed is None else seed + i


# numpy's multivariate hypergeometric ("marginals") requires sum(colors) < 1e9.
_MAX_HYPERGEOMETRIC_POOL = 10**9 - 1


def _allocate_across_parts(part_counts: list[int], target: int, rng: np.random.Generator) -> list[int]:
    """Split a uniform without-replacement sample of ``target`` pooled rows into per-part row counts.

    The pool is the concatenation of ``part_counts[i]`` rows from each part; the returned ``k[i]`` are distributed
    exactly as the per-part counts of a global simple random sample (multivariate hypergeometric), so
    ``sum(k) == min(target, sum(part_counts))`` however small the parts are (per-part ``sample(fraction=...)``
    truncates each part's size down and can return 0 rows from many 1-row parts). Memory is O(#parts) for
    pools < 1e9 rows; larger pools fall back to a global index draw (O(pool) memory).
    """
    counts = np.asarray(part_counts, dtype=np.int64)
    total = int(counts.sum())
    if target >= total:
        return counts.tolist()
    if target <= 0:
        return [0] * len(part_counts)
    if total <= _MAX_HYPERGEOMETRIC_POOL:
        return rng.multivariate_hypergeometric(counts, target, method="marginals").tolist()
    picked = np.sort(rng.choice(total, size=target, replace=False))
    bounds = np.concatenate([[0], np.cumsum(counts)])
    return np.diff(np.searchsorted(picked, bounds, side="left")).tolist()


def _take_rows(frame: pl.DataFrame, k: int, rng: np.random.Generator) -> pl.DataFrame:
    """``k`` uniformly chosen rows of ``frame`` (without replacement, input order kept)."""
    if k >= frame.height:
        return frame
    if k <= 0:
        return frame.head(0)
    return frame[np.sort(rng.choice(frame.height, size=k, replace=False))]


def _stratum_rng(seed: int | None, offset: int) -> np.random.Generator:
    """Independent, reproducible RNG per sampling stratum (unseeded / random when ``seed`` is None)."""
    return np.random.default_rng(_part_seed(seed, offset))


def _allocate_capped(total: int, weights: dict[str, int], caps: dict[str, int], order: list[str]) -> dict[str, int]:
    """Split ``total`` over keys proportionally to ``weights`` without exceeding ``caps``; any remainder goes to
    keys with spare capacity in ``order``. The result sums to ``min(total, sum(caps))``."""
    w_sum = sum(weights.get(g, 0) for g in order)
    alloc = {g: min(caps.get(g, 0), (total * weights.get(g, 0)) // w_sum if w_sum else 0) for g in order}
    left = total - sum(alloc.values())
    for g in order:
        if left <= 0:
            break
        add = min(caps.get(g, 0) - alloc[g], left)
        alloc[g] += add
        left -= add
    return alloc


def _enrich_hmer_multi_alt(  # noqa: PLR0913
    merged: pl.DataFrame,
    annotated_files: list[str],
    min_share: float,
    seed: int | None,
    tier_order: list[str],
) -> pl.DataFrame:
    """Raise the multi-ALT share of the selected hmer-indel rows toward ``min_share`` (never lowers it).

    Swaps never cross ``duplex_group`` tiers: within a tier, randomly chosen selected single-ALT hmer rows are
    swapped for the same number of not-yet-selected multi-ALT hmer rows of that tier from the pre-downsample pool
    (``annotated_files``, which carry :data:`HMER_MULTI_ALT_COL`, :data:`_ROW_ID_COL` and the tier column). So
    every tier keeps its row count (the priority fill / ``--duplex-group-min-fraction`` floors are preserved) and
    the hmer-row count is unchanged. The swaps needed are split over tiers by their selected hmer rows, capped by
    what each tier can swap; enrichment is best-effort when those caps (or the multi-ALT supply) prevent the share.
    """
    is_hmer = _is_hmer_indel_expr(merged.columns)
    hma = pl.col(HMER_MULTI_ALT_COL)
    k = merged.filter(is_hmer).height
    have = merged.filter(hma).height
    target = min(round(min_share * k), k)
    need = target - have
    log.info(
        f"hmer multi-ALT enrichment: selected hmer rows={k}, multi-ALT before={have} ({have / max(k, 1):.2%}), "
        f"target share={min_share:.2%} ({target})"
    )
    if need <= 0 or k == 0:
        return merged
    chosen = merged.filter(hma)[_ROW_ID_COL].implode()
    unselected = hma & ~pl.col(_ROW_ID_COL).is_in(chosen)
    # Per tier and part: unselected multi-ALT rows (swap-in supply); per tier: selected single-ALT hmer rows.
    pool_counts: dict[str, list[int]] = {g: [0] * len(annotated_files) for g in tier_order}
    for i, f in enumerate(annotated_files):
        tally = pl.scan_parquet(f).filter(unselected).group_by(DUPLEX_GROUP_COL).len().collect()
        for g, c in tally.iter_rows():
            pool_counts.setdefault(g, [0] * len(annotated_files))[i] = int(c)
    order = [*tier_order, *(g for g in pool_counts if g not in tier_order)]
    single = merged.filter(is_hmer & ~hma)
    single_n = dict(single.group_by(DUPLEX_GROUP_COL).len().iter_rows())
    hmer_n = dict(merged.filter(is_hmer).group_by(DUPLEX_GROUP_COL).len().iter_rows())
    caps = {g: min(single_n.get(g, 0), sum(pool_counts.get(g, []))) for g in order}
    alloc = _allocate_capped(need, hmer_n, caps, order)
    swapped = sum(alloc.values())
    if swapped < need:
        log.warning(
            f"hmer multi-ALT enrichment is best-effort: {swapped}/{need} swaps possible within duplex_group tiers "
            f"(per-tier swap capacity {caps})"
        )
    if swapped == 0:
        return merged

    # Swap-in rows: exact per-tier global sample over the parts (bounded memory: one part at a time).
    tier_idx = {g: j for j, g in enumerate(order)}
    rngs = {g: _stratum_rng(seed, 7919 + tier_idx[g]) for g in order if alloc[g]}
    per_part = {g: _allocate_across_parts(pool_counts[g], alloc[g], rngs[g]) for g in rngs}
    adds = []
    for i, f in enumerate(annotated_files):
        tiers_here = [g for g in rngs if per_part[g][i]]
        if not tiers_here:
            continue
        part = pl.read_parquet(f).filter(unselected)
        for g in tiers_here:
            adds.append(_take_rows(part.filter(pl.col(DUPLEX_GROUP_COL) == g), per_part[g][i], rngs[g]))
    add_df = pl.concat(adds, how="vertical").select(merged.columns)
    drop_ids = pl.concat(
        [
            single.filter(pl.col(DUPLEX_GROUP_COL) == g).sample(n=alloc[g], seed=_part_seed(seed, tier_idx[g]))
            for g in rngs
        ],
        how="vertical",
    )[_ROW_ID_COL].implode()
    out = pl.concat([merged.filter(~pl.col(_ROW_ID_COL).is_in(drop_ids)), add_df], how="vertical")
    after = out.filter(hma).height
    log.info(
        f"hmer multi-ALT enrichment: swapped {swapped} rows within tiers {alloc}; multi-ALT after={after} "
        f"({after / k:.2%})"
    )
    return out


def _priority_preserve_downsample(  # noqa: C901, PLR0912, PLR0913, PLR0917, PLR0915
    parquet_files: list[str],
    output_path: str,
    downsample_reads: int,
    downsample_seed: int | None,
    duplex_oversample_priority: list[str],
    indel_snv_balance_fraction: float | None,
    min_group_fraction: float | None = None,
    hmer_multi_alt_min_share: float | None = None,
) -> None:
    """Downsample to ``downsample_reads`` while preserving reads by ``duplex_group`` priority.

    The size budget is filled top-down in ``duplex_oversample_priority`` order: every row of a higher-priority
    group is kept before any of a lower-priority group. This enriches (e.g.) concordant-duplex reads relative
    to SSC/singletons without duplicating any row. When a balance fraction is set, it is applied within each
    subsampled group so indel FPs are not decimated there.

    ``min_group_fraction`` (0..1, optional) adds a per-``duplex_group`` FLOOR: before the priority fill, every
    present group is guaranteed at least ``min(round(min_group_fraction * budget), its count)`` rows; the
    remaining budget is then distributed top-down by priority (so duplex enrichment still uses the surplus).
    This prevents a flooded high-priority tier (e.g. duplex_pe_full after dropping the dup filter) from
    starving lower tiers such as SSC. A floor whose supply-capped sum over the present groups (of those same
    rounded integer floors) exceeds the budget is infeasible and raises ``ValueError`` (instead of silently
    shrinking the lower-priority floors). With
    ``min_group_fraction`` unset the behavior is the strict top-down fill (a single boundary group is
    subsampled; lower groups dropped).

    Each subsampled group (or, when balancing, each (group, indel/SNV) stratum) is drawn as an exact global
    simple random sample across all part-files (see :func:`_allocate_across_parts`), reading one part at a time.

    ``hmer_multi_alt_min_share`` (0..1, optional): after the selection, raise the share of hmer-indel rows whose
    CS molecule has >= 2 ALT-carrying rows toward this value by swapping selected single-ALT hmer rows for
    unselected multi-ALT ones within the same ``duplex_group`` tier (see :func:`_enrich_hmer_multi_alt`).

    ``downsample_seed`` None means unseeded (random), as on the uniform / stratified paths.
    """
    seed = downsample_seed
    enrich = bool(hmer_multi_alt_min_share)

    # Pass 1: annotate each part with duplex_group (per-part is safe — molecules don't span regions) and
    # tally per-part counts per (group, is_indel) stratum (is_indel only distinguished when balancing).
    balance = indel_snv_balance_fraction is not None
    annotated_files: list[str] = []
    part_strata: list[dict[tuple[str, bool | None], int]] = []
    for f in parquet_files:
        part = _add_duplex_group_column(pl.read_parquet(f))
        if enrich:
            part = _add_hmer_multi_alt_column(part).with_columns(
                pl.concat_str([pl.lit(f"{len(annotated_files)}:"), pl.int_range(pl.len()).cast(pl.Utf8)]).alias(
                    _ROW_ID_COL
                )
            )
        tmp = f + ".dg.parquet"
        part.write_parquet(tmp)
        annotated_files.append(tmp)
        tally: dict[tuple[str, bool | None], int] = {}
        if balance:
            is_indel = _is_indel_expr(part.columns).alias("_is_indel")
            for grp, ind, c in part.group_by(DUPLEX_GROUP_COL, is_indel).len().iter_rows():
                tally[(grp, bool(ind))] = int(c)
        else:
            for grp, c in part.group_by(DUPLEX_GROUP_COL).len().iter_rows():
                tally[(grp, None)] = int(c)
        part_strata.append(tally)

    counts: dict[str, int] = {}
    indel_counts: dict[str, int] = {}
    for tally in part_strata:
        for (grp, ind), c in tally.items():
            counts[grp] = counts.get(grp, 0) + c
            if ind:
                indel_counts[grp] = indel_counts.get(grp, 0) + c

    total = sum(counts.values())
    budget = min(downsample_reads, total)

    # Priority order: configured groups first (in order), then unlisted groups in the default ladder order (not the
    # group_by order, which is not deterministic), then anything else sorted.
    ordered = [g for g in duplex_oversample_priority if g in counts]
    ordered += [g for g in DUPLEX_PRIORITY_FP if g in counts and g not in ordered]
    ordered += sorted(g for g in counts if g not in ordered)

    keep_n: dict[str, int] = dict.fromkeys(ordered, 0)
    remaining = budget
    # Phase 1 (optional): reserve a per-group floor so no present group is starved below the floor.
    if min_group_fraction:
        # Feasibility on exactly the integer floors reserved below: every present group gets
        # min(round(fraction * budget), its count). Checking unrounded floors would let rounding up overshoot the
        # budget and silently starve the last tier(s) (budget 6, 4 tiers, 0.25 -> 2/2/2/0).
        floor = round(min_group_fraction * budget)
        floors = {g: min(floor, counts[g]) for g in ordered}
        reserved = sum(floors.values())
        if reserved > budget:
            for f in annotated_files:
                Path(f).unlink(missing_ok=True)
            raise ValueError(
                f"--duplex-group-min-fraction={min_group_fraction} is infeasible: the supply-capped floors "
                f"(round({min_group_fraction} * {budget}) = {floor} rows, capped at each group's count) of the "
                f"{len(ordered)} present duplex_group(s) need {reserved} rows but the budget is {budget} "
                f"(counts={counts}); lower the fraction to <= {1 / len(ordered):.4g} or raise --downsample-reads"
            )
        for g in ordered:
            keep_n[g] = floors[g]
            remaining -= floors[g]
    # Phase 2: distribute the remaining budget top-down by priority (surplus -> duplex enrichment).
    for g in ordered:
        take = min(counts[g] - keep_n[g], remaining)
        keep_n[g] += take
        remaining -= take

    full_groups = [g for g, n in keep_n.items() if n > 0 and n == counts[g]]
    partial_groups = [g for g, n in keep_n.items() if 0 < n < counts[g]]

    log.info(
        f"Duplex priority-preserve downsample: counts={counts} budget={budget} min_frac={min_group_fraction} "
        f"full_keep={full_groups} partial={partial_groups} keep_n={keep_n}"
    )

    # Exact per-stratum targets for the partial groups. When balancing, a partial group's target is split into
    # (indel, SNV) strata at the balance fraction (deficit refilled from the other stratum).
    stratum_target: dict[tuple[str, bool | None], int] = {}
    for g in partial_groups:
        if balance:
            n_ind = indel_counts.get(g, 0)
            n_snv = counts[g] - n_ind
            want_ind = min(round(indel_snv_balance_fraction * keep_n[g]), n_ind)
            want_snv = min(keep_n[g] - want_ind, n_snv)
            want_ind = min(n_ind, keep_n[g] - want_snv)  # refill if SNV-scarce
            stratum_target[(g, True)] = want_ind
            stratum_target[(g, False)] = want_snv
        else:
            stratum_target[(g, None)] = keep_n[g]
    rngs = {st: _stratum_rng(seed, j * len(annotated_files)) for j, st in enumerate(stratum_target)}
    per_part = {
        st: _allocate_across_parts([t.get(st, 0) for t in part_strata], n, rngs[st]) for st, n in stratum_target.items()
    }

    # Pass 2: collect fully-kept groups in full and the allocated rows of each partial stratum, one part at a time.
    kept: list[pl.DataFrame] = []
    for i, tmp in enumerate(annotated_files):
        part = pl.read_parquet(tmp)
        if full_groups:
            kept.append(part.filter(pl.col(DUPLEX_GROUP_COL).is_in(full_groups)))
        for (g, ind), alloc in per_part.items():
            if not alloc[i]:
                continue
            pred = pl.col(DUPLEX_GROUP_COL) == g
            if ind is not None:
                pred = pred & (_is_indel_expr(part.columns) if ind else ~_is_indel_expr(part.columns))
            kept.append(_take_rows(part.filter(pred), alloc[i], rngs[(g, ind)]))

    if kept:
        merged = pl.concat(kept, how="vertical")
    else:
        merged = _add_duplex_group_column(pl.read_parquet(annotated_files[0])).head(0)

    if enrich:
        merged = _enrich_hmer_multi_alt(merged, annotated_files, float(hmer_multi_alt_min_share), seed, ordered)
        merged = merged.drop(HMER_MULTI_ALT_COL, _ROW_ID_COL)

    # Drop the helper column, shuffle (deterministically when seeded) so groups interleave, write.
    merged = merged.drop(DUPLEX_GROUP_COL).sample(fraction=1.0, shuffle=True, seed=seed)
    realized = merged.height
    log.info(f"Duplex priority-preserve realized: {realized} rows (target {budget})")
    merged.write_parquet(output_path)

    for f in annotated_files:
        Path(f).unlink(missing_ok=True)
    for f in parquet_files:
        Path(f).unlink(missing_ok=True)


def _is_indel_expr(columns: list[str]) -> pl.Expr:
    """Null-safe, case-insensitive indel predicate (``X_IC`` in {ins, del}); see :func:`is_indel_expr`."""
    return is_indel_expr(columns)


def _sample_pool_from_parts(  # noqa: PLR0913
    parquet_files: list[str],
    pool_pred: pl.Expr,
    part_counts: list[int],
    target: int,
    downsample_seed: int | None,
    *,
    seed_offset: int,
) -> pl.DataFrame:
    """Sample exactly ``min(target, sum(part_counts))`` rows matching ``pool_pred`` across part-files.

    ``part_counts[i]`` is the number of pool rows in part ``i``. The rows are a global simple random sample of the
    pool: the per-part counts are drawn jointly (:func:`_allocate_across_parts`), then each part contributes its
    count of uniformly chosen pool rows. Peak memory is one filtered part plus ~``target`` rows. The RNG is seeded
    with ``_part_seed(downsample_seed, seed_offset)`` so different pools draw independent streams (random when
    unseeded). Returns an empty frame with the pool's schema when nothing is kept.
    """
    rng = _stratum_rng(downsample_seed, seed_offset)
    alloc = _allocate_across_parts(part_counts, target, rng)
    parts = [
        _take_rows(pl.read_parquet(f).filter(pool_pred), k, rng)
        for f, k in zip(parquet_files, alloc, strict=True)
        if k > 0
    ]
    if not parts:
        empty = [pl.scan_parquet(f).filter(pool_pred) for f in parquet_files]
        return pl.concat(empty, how="vertical").head(0).collect()
    return pl.concat(parts, how="vertical")


def _stratified_downsample_by_variant_type(
    parquet_files: list[str],
    output_path: str,
    downsample_reads: int,
    downsample_seed: int | None,
    indel_snv_balance_fraction: float,
) -> None:
    """
    Downsample the merged training set to ``downsample_reads`` rows while rebalancing the
    mix of hmer-indel rows (``X_IC`` in {"ins", "del"}) and SNV rows so indels make up
    approximately ``indel_snv_balance_fraction`` of the output.

    This is best-effort and never upsamples/duplicates: if either pool is scarce, the
    realized fraction drifts toward what the data can supply (the deficit is refilled from
    the other pool up to ``downsample_reads``). Each pool is an exact, memory-bounded global
    random sample across the part-files (see :func:`_sample_pool_from_parts`), so memory
    scales with the targets, not with the pool sizes. The combined survivors are fully
    shuffled (deterministically) so types interleave.

    Parameters
    ----------
    parquet_files : list[str]
        Part-files to merge; assumed to share a schema containing the ``X_IC`` column.
    output_path : str
        Output path for the merged, rebalanced parquet file.
    downsample_reads : int
        Target total row count (best-effort upper bound).
    downsample_seed : int | None
        Random seed; all sampling/shuffling is derived from this value only (with the
        per-part ``+ i`` offset convention used by the uniform multi-part path).
    indel_snv_balance_fraction : float
        Target indel fraction of the output.
    """
    # Null-safe predicates: SNV rows carry a null X_IC, and `null.is_in(...)` yields null
    # (not False), so negating the raw predicate would silently drop SNV rows. fill_null(False)
    # makes "not an indel" == "SNV" hold for null/other values (shared, case-insensitive class predicate).
    pred = _is_indel_expr(pl.scan_parquet(parquet_files[0]).collect_schema().names() if parquet_files else [])
    snv_pred = ~pred

    # Count indel vs SNV rows across parts lazily (bounded memory).
    part_indel_counts = [pl.scan_parquet(f).filter(pred).select(pl.len()).collect().item() for f in parquet_files]
    part_total_counts = [pl.scan_parquet(f).select(pl.len()).collect().item() for f in parquet_files]
    n_indel = sum(part_indel_counts)
    n_total = sum(part_total_counts)
    n_snv = n_total - n_indel

    # Best-effort targets (never exceed available supply).
    target_total = min(downsample_reads, n_indel + n_snv)
    want_indel = round(indel_snv_balance_fraction * target_total)
    target_indel = min(want_indel, n_indel)
    target_snv = min(target_total - target_indel, n_snv)
    target_indel = min(n_indel, target_total - target_snv)  # refill if SNV-scarce

    log.info(
        f"Stratified downsample: {n_indel} indel + {n_snv} SNV rows -> "
        f"target {target_indel} indel + {target_snv} SNV "
        f"(target fraction {indel_snv_balance_fraction})"
    )

    # Both pools are sampled exactly with bounded memory (one part at a time). Indels are NOT rare on WGS with hmer
    # indels enabled (e.g. 171M post-filter indel rows at 100X), so they must never be materialized in full.
    # The two pools use independent RNG streams (different seed offsets).
    part_snv_counts = [t - i for t, i in zip(part_total_counts, part_indel_counts, strict=True)]
    indel_df = _sample_pool_from_parts(
        parquet_files, pred, part_indel_counts, target_indel, downsample_seed, seed_offset=len(parquet_files)
    )
    snv_df = _sample_pool_from_parts(
        parquet_files, snv_pred, part_snv_counts, target_snv, downsample_seed, seed_offset=0
    )

    # Combine and deterministically shuffle so indel/SNV rows interleave.
    merged_df = pl.concat([indel_df, snv_df], how="vertical")
    merged_df = merged_df.sample(fraction=1.0, shuffle=True, seed=downsample_seed)

    realized_indel = merged_df.filter(pred).height
    realized_total = merged_df.height
    realized_fraction = (realized_indel / realized_total) if realized_total else 0.0
    log.info(
        f"Stratified downsample realized: {realized_indel} indel + {realized_total - realized_indel} SNV "
        f"= {realized_total} rows (indel fraction {realized_fraction:.4f})"
    )

    merged_df.write_parquet(output_path)

    for f in parquet_files:
        Path(f).unlink(missing_ok=True)


def _load_count_regions(path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-contig sorted, merged 1-based closed intervals ``(starts, ends)`` from a Picard interval_list or BED.

    interval_list (name ends in ``.interval_list`` / ``.interval_list.gz``, or ``@``-header lines): 1-based closed
    ``contig start end ...``. Anything else is BED (0-based half-open), converted to 1-based closed. Optional ``.gz``.
    Overlapping/adjacent intervals merge. The same format rule and merge are used by the srsnv opportunity counters
    (``srsnv_training._iter_intervals``), so numerators and denominators cover identical bases.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    is_interval_list = str(path).endswith((".interval_list", ".interval_list.gz"))
    raw: dict[str, list[tuple[int, int]]] = {}
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("@"):
                is_interval_list = True
                continue
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.split("\t")
            start, end = int(fields[1]), int(fields[2])
            if not is_interval_list:
                start += 1  # BED 0-based half-open -> 1-based closed
            if end >= start:
                raw.setdefault(fields[0], []).append((start, end))
    regions = {}
    for contig, ivs in raw.items():
        ivs.sort()
        merged = [list(ivs[0])]
        for start, end in ivs[1:]:
            if start <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        arr = np.asarray(merged, dtype=np.int64)
        regions[contig] = (arr[:, 0], arr[:, 1])
    return regions


def _in_regions_mask(chrom: np.ndarray, pos: np.ndarray, regions: dict[str, tuple[np.ndarray, np.ndarray]]):
    """Boolean mask: row (CHROM, 1-based POS) falls inside a region of :func:`_load_count_regions`."""
    mask = np.zeros(len(pos), dtype=bool)
    for contig in np.unique(chrom):
        ivs = regions.get(contig)
        if ivs is None:
            continue
        rows = np.flatnonzero(chrom == contig)
        starts, ends = ivs
        idx = np.searchsorted(starts, pos[rows], side="right") - 1
        ok = idx >= 0
        ok[ok] = pos[rows][ok] <= ends[idx[ok]]
        mask[rows] = ok
    return mask


def _scan_in_regions(
    parquet_file: str, region_map: dict[str, tuple[np.ndarray, np.ndarray]], flag_cols: dict[str, pl.Expr]
) -> pl.LazyFrame:
    """The part-file's in-region rows as (CHROM, POS, <flag columns>) -- see :func:`_write_per_class_counts`."""
    located = (
        pl.scan_parquet(parquet_file)
        .select([pl.col(COL_CHROM), pl.col(COL_POS)] + [e.alias(n) for n, e in flag_cols.items()])
        .collect()
    )
    keep = _in_regions_mask(
        located[COL_CHROM].cast(pl.Utf8).to_numpy(), located[COL_POS].cast(pl.Int64).to_numpy(), region_map
    )
    return located.filter(pl.Series(keep)).lazy()


def _write_per_class_counts(parquet_files: list[str], out_json: str, regions: str | None = None) -> dict:
    """Tally post-filter, PRE-downsample row counts per variant class and write them as JSON.

    These are the raw-after-filter counts per class (snv / hmer_indel / non_hmer_indel) used as the
    per-class error numerator for per-class SNVQ recalibration; they must be taken before downsampling
    because the training downsample is class-stratified (indel balance + duplex priority). Lazy per-file
    scans keep this memory-bounded. Class predicate = the shared case-insensitive :func:`is_indel_expr` /
    :func:`is_non_hmer_indel_expr` used by :func:`cell_key_expr` and the samplers: indel iff X_IC in {ins,del};
    non-hmer iff X_INDEL_CLASS=="non_hmer"; else hmer; SNV otherwise.

    ``regions`` (interval_list or BED): count only rows whose (CHROM, POS) lies in these intervals -- the
    recalibration's training intervals, over which it counts the per-class opportunities (bases, homopolymer
    runs, STR loci). Without it every row of the (possibly wider, e.g. genome-wide) FeatureMap is counted.
    """
    schema = pl.scan_parquet(parquet_files[0]).collect_schema().names() if parquet_files else []
    has_ic = COL_X_IC in schema
    indel = is_indel_expr(schema)
    nh = is_non_hmer_indel_expr(schema)
    with_bins = has_ic and COL_X_HMER_RUN in schema
    region_map = _load_count_regions(regions) if regions else None

    # With regions: per part-file, materialize (CHROM, POS) + the class flags, keep the in-region rows, and tally the
    # precomputed flag columns; without regions the lazy scans are unchanged.
    flag_cols = {"_indel": indel, "_nh": nh} if has_ic else {}
    if with_bins:
        flag_cols["_cell"] = cell_key_expr(schema)

    def _pred(expr, name):
        return pl.col(name) if region_map is not None else expr

    total = n_indel = n_nonhmer = 0
    per_cell: dict[str, int] = {}
    for f in parquet_files:
        lf = pl.scan_parquet(f) if region_map is None else _scan_in_regions(f, region_map, flag_cols)
        total += lf.select(pl.len()).collect().item()
        if has_ic:
            n_indel += lf.filter(_pred(indel, "_indel")).select(pl.len()).collect().item()
            n_nonhmer += lf.filter(_pred(nh, "_nh")).select(pl.len()).collect().item()
        # Per hmer run-length bin (cell keys "hmer_indel|<bin>", from X_HMER_RUN): the per-bin error numerators.
        if with_bins:
            cell = _pred(cell_key_expr(schema), "_cell").alias("_cell")
            for key, n in lf.select(cell).group_by("_cell").len().collect().iter_rows():
                if key.startswith(CELL_HMER_INDEL + CELL_SEP):
                    per_cell[key] = per_cell.get(key, 0) + int(n)
    counts = {
        "snv": total - n_indel,
        "hmer_indel": n_indel - n_nonhmer,
        "non_hmer_indel": n_nonhmer,
        "total": total,
    }
    counts.update(dict(sorted(per_cell.items())))
    Path(out_json).write_text(json.dumps(counts, indent=2))
    where = f" (in {regions})" if regions else ""
    log.info(f"Per-class pre-downsample counts{where} -> {out_json}: {counts}")
    return counts


SAMPLE_WEIGHT_COL = "sample_weight"
_STRATUM_COL = "_sampling_stratum"


def _annotate_sampling_strata(
    parquet_files: list[str], *, use_duplex_group: bool, use_hmer_multi_alt: bool = False
) -> dict[str, int]:
    """Tag every pre-downsample row with its sampling stratum (in place) and return the stratum counts.

    The stratum is everything the downsampler conditions on: the recalibration cell (variant class + hmer
    run-length bin, which also covers the indel/SNV balance) and — when the duplex priority ladder runs — the
    molecule-level ``duplex_group``. It must be computed BEFORE downsampling: ``duplex_group`` is a molecule-level
    window that changes once reads are dropped. Within a stratum every sampler is random, so ``n_pre / n_post``
    per stratum is an exact importance weight (finer strata stay unbiased).
    """
    counts: dict[str, int] = {}
    for f in parquet_files:
        part = pl.read_parquet(f)
        parts = [cell_key_expr(part.columns)]
        if use_duplex_group:
            part = _add_duplex_group_column(part)
            parts.append(pl.col(DUPLEX_GROUP_COL))
        if use_hmer_multi_alt:  # the enrichment changes this composition, so weights must condition on it
            part = _add_hmer_multi_alt_column(part)
            parts.append(pl.when(pl.col(HMER_MULTI_ALT_COL)).then(pl.lit("hma")).otherwise(pl.lit("")))
        part = part.with_columns(pl.concat_str(parts, separator="/").alias(_STRATUM_COL))
        if use_duplex_group:
            part = part.drop(DUPLEX_GROUP_COL)
        if use_hmer_multi_alt:
            part = part.drop(HMER_MULTI_ALT_COL)
        for key, n in part.group_by(_STRATUM_COL).len().iter_rows():
            counts[key] = counts.get(key, 0) + int(n)
        part.write_parquet(f)
    return counts


def _attach_sample_weight(output_path: str, pre_counts: dict[str, int]) -> None:
    """Replace the stratum tag in the downsampled output with ``sample_weight = n_pre / n_post`` per stratum."""
    post = pl.scan_parquet(output_path).group_by(_STRATUM_COL).len().collect()
    weights = post.with_columns(
        (pl.col(_STRATUM_COL).replace_strict(pre_counts, return_dtype=pl.Float64) / pl.col("len").cast(pl.Float64))
        .cast(pl.Float32)
        .alias(SAMPLE_WEIGHT_COL)
    ).drop("len")
    log.info(
        "Sampling weights per stratum (n_pre/n_post): "
        + ", ".join(f"{k}={w:.3g}" for k, w in sorted(weights.iter_rows()))
    )
    # Strata the downsample dropped entirely (e.g. a low-priority tier without a floor) cannot be re-weighted:
    # recalibration simply has no rows for them. Report the lost pre-downsample mass so the gap is visible.
    kept = set(weights[_STRATUM_COL].to_list())
    lost = {k: n for k, n in pre_counts.items() if k not in kept}
    if lost:
        n_lost, n_total = sum(lost.values()), sum(pre_counts.values())
        log.warning(
            f"Downsample dropped {len(lost)} sampling strata entirely ({n_lost}/{n_total} = "
            f"{n_lost / n_total:.2%} of pre-downsample rows; not representable by sample_weight): "
            + ", ".join(f"{k}={n}" for k, n in sorted(lost.items(), key=lambda kv: -kv[1])[:20])
        )
    tmp = output_path + ".w.parquet"
    (
        pl.scan_parquet(output_path)
        .join(weights.lazy(), on=_STRATUM_COL, how="left", maintain_order="left")
        .drop(_STRATUM_COL)
        .sink_parquet(tmp)
    )
    shutil.move(tmp, output_path)


_ROW_INDEX_COL = "__fm2df_row_idx"


def _sample_parquet_files_streaming(
    parquet_files: list[str],
    row_counts: list[int],
    output_path: str,
    downsample_reads: int,
    downsample_seed: int | None,
) -> None:
    """
    Uniformly sample ``downsample_reads`` rows from the vertical concatenation of ``parquet_files``.

    Selects the same rows as ``pl.concat([pl.read_parquet(f) for f in parquet_files]).sample(n, seed=seed)``
    but never materialises the full concatenation: peak memory is one part-file, the sample, and a
    row-index buffer of 4 bytes per input row (8 bytes above 2**32 rows).

    The global row indices are drawn with ``Series.sample`` on an index range of the same length,
    which uses the same RNG path as ``DataFrame.sample`` (so the same rows are selected; the index
    dtype does not affect the selection). A bounded-memory sampler (e.g. reservoir) is deliberately
    not used, because it would select different rows than ``DataFrame.sample`` for the same seed.
    Each part-file is then filtered to its selected rows. The sampled rows are written in input
    (row-index) order, so the output does not depend on how a given polars version orders the rows
    returned by ``sample`` (polars 1.42 returns them sorted by index, other versions in random order).
    """
    if downsample_reads == 0:
        pl.scan_parquet(parquet_files[0]).head(0).collect().write_parquet(output_path)
        return

    total_rows = sum(row_counts)
    index_dtype = pl.UInt32 if total_rows < 2**32 else pl.UInt64
    selected_idx = (
        pl.int_range(0, total_rows, dtype=index_dtype, eager=True)
        .sample(n=downsample_reads, seed=downsample_seed)
        .sort()
        .cast(pl.UInt64)
    )

    picked: list[pl.DataFrame] = []
    offset = 0
    for parquet_file, n_rows in zip(parquet_files, row_counts, strict=True):
        lo = selected_idx.search_sorted(offset, side="left")
        hi = selected_idx.search_sorted(offset + n_rows, side="left")
        if hi > lo:
            # Match on the part-local row index (starts at 0) so the global offset never has to fit the
            # polars index dtype (UInt32 in the standard build), even when the total exceeds 2**32 rows.
            local_idx = selected_idx.slice(lo, hi - lo) - offset
            picked.append(
                pl.scan_parquet(parquet_file)
                .with_row_index(_ROW_INDEX_COL)
                .with_columns(pl.col(_ROW_INDEX_COL).cast(pl.UInt64))
                .filter(pl.col(_ROW_INDEX_COL).is_in(local_idx.implode()))
                .collect()
            )
        offset += n_rows

    # part-files are visited in order and filtering preserves row order -> output is in row-index order
    pl.concat(picked, how="vertical").drop(_ROW_INDEX_COL).write_parquet(output_path)


def _merge_parquet_files_lazy(  # noqa: PLR0913
    parquet_files: list[str],
    output_path: str,
    downsample_reads: int | None = None,
    downsample_seed: int | None = None,
    indel_snv_balance_fraction: float | None = None,
    duplex_oversample_priority: list[str] | None = None,
    duplex_group_min_fraction: float | None = None,
    per_class_counts_json: str | None = None,
    hmer_multi_alt_min_share: float | None = None,
    per_class_counts_regions: str | None = None,
) -> None:
    """Merge part-files (optionally downsampling) and record what the downsample kept.

    ``per_class_counts_json``: pre-downsample per-class / per-hmer-bin row counts (recalibration numerators).
    When the downsample actually drops rows, the output gets a per-row ``sample_weight`` (pre/post count of the
    row's sampling stratum) so recalibration can undo the oversampling (duplex priority, indel/SNV balance).
    Sampling itself is unchanged: the stratum tag is an extra column and every sampler selects
    rows by seed, independent of the column set. See :func:`_merge_parquet_files_dispatch` for the strategies.
    """
    if downsample_reads is not None and downsample_reads < 0:
        raise ValueError(f"downsample_reads must be >= 0, got {downsample_reads}")
    _validate_duplex_oversample_priority(duplex_oversample_priority)
    # Before anything annotates or rewrites the part-files.
    _validate_unit_fractions(
        indel_snv_balance_fraction=indel_snv_balance_fraction,
        duplex_group_min_fraction=duplex_group_min_fraction,
        hmer_multi_alt_min_share=hmer_multi_alt_min_share,
    )
    if per_class_counts_json and parquet_files:
        _write_per_class_counts(parquet_files, per_class_counts_json, per_class_counts_regions)

    pre_counts = None
    if downsample_reads is not None and parquet_files:
        total_rows = sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in parquet_files)
        if total_rows > downsample_reads:
            schema_names = pl.scan_parquet(parquet_files[0]).collect_schema().names()
            use_dg = bool(duplex_oversample_priority) and COL_CS in schema_names
            pre_counts = _annotate_sampling_strata(
                parquet_files, use_duplex_group=use_dg, use_hmer_multi_alt=use_dg and bool(hmer_multi_alt_min_share)
            )

    _merge_parquet_files_dispatch(
        parquet_files,
        output_path,
        downsample_reads,
        downsample_seed,
        indel_snv_balance_fraction,
        duplex_oversample_priority,
        duplex_group_min_fraction,
        hmer_multi_alt_min_share,
    )
    if pre_counts is not None:
        _attach_sample_weight(output_path, pre_counts)


def _merge_parquet_files_dispatch(  # noqa: PLR0912, PLR0915, C901
    parquet_files: list[str],
    output_path: str,
    downsample_reads: int | None = None,
    downsample_seed: int | None = None,
    indel_snv_balance_fraction: float | None = None,
    duplex_oversample_priority: list[str] | None = None,
    duplex_group_min_fraction: float | None = None,
    hmer_multi_alt_min_share: float | None = None,
) -> None:
    """
    Merge multiple Parquet files using Polars lazy evaluation for memory efficiency (downsample dispatch).

    Peak memory is a single part-file (plus the sample when downsampling). The only allocation that
    grows with the total number of rows is the downsampling row-index buffer of 4 bytes per input row
    (about 1 GiB per 250M rows), instead of the full rows as before.

    Parameters
    ----------
    parquet_files : list[str]
        List of parquet file paths to merge
    output_path : str
        Output path for merged parquet file
    downsample_reads : int | None
        If specified, downsample to this number of reads. If the total number of reads
        is less than this value, all reads are returned.
    downsample_seed : int | None
        Random seed for downsampling (optional, for reproducibility)
    indel_snv_balance_fraction : float | None
        If specified (and downsampling is active), rebalance the downsampled set so that
        hmer-indel rows (X_IC in {"ins", "del"}) make up this fraction of the output,
        instead of the default uniform downsample. No-op if unset, if the X_IC column is
        absent, if there are no indel rows, or if the dataset fits within downsample_reads.

    Raises
    ------
    ValueError
        If ``downsample_reads`` is negative (part-files are left untouched).
    """
    if downsample_reads is not None and downsample_reads < 0:
        raise ValueError(f"downsample_reads must be >= 0, got {downsample_reads}")
    _validate_unit_fractions(
        indel_snv_balance_fraction=indel_snv_balance_fraction,
        duplex_group_min_fraction=duplex_group_min_fraction,
        hmer_multi_alt_min_share=hmer_multi_alt_min_share,
    )
    # Duplex priority-preserve downsample: opt-in (duplex_oversample_priority set) and only when it can
    # change the result. Short-circuits to the paths below (byte-identical) when: no priority requested,
    # no downsample target, the CS molecule column is absent (non-duplex run), or the dataset already fits.
    if duplex_oversample_priority and downsample_reads is not None and parquet_files:
        try:
            schema_names = pl.scan_parquet(parquet_files[0]).collect_schema().names()
        except Exception:  # noqa: BLE001 - be conservative; fall back on any schema error
            schema_names = []
        if COL_CS in schema_names:
            total_rows = sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in parquet_files)
            if total_rows > downsample_reads:
                _priority_preserve_downsample(
                    parquet_files,
                    output_path,
                    downsample_reads,
                    downsample_seed,
                    duplex_oversample_priority,
                    indel_snv_balance_fraction,
                    duplex_group_min_fraction,
                    hmer_multi_alt_min_share,
                )
                return
    if hmer_multi_alt_min_share:
        log.warning(
            "--hmer-multi-alt-min-share is only applied by the duplex priority-preserve downsample "
            "(needs --duplex-oversample-priority, a CS column and a dataset larger than --downsample-reads); ignored"
        )

    # Stratified (indel/SNV-balanced) downsample: opt-in and only when it can change the
    # result. Any of the following short-circuits back to the byte-identical uniform path:
    #   - no target fraction requested
    #   - no downsample target (downsample_reads is None)
    #   - the X_IC column is absent from the merged schema
    #   - there are 0 indel rows to balance against
    #   - the dataset already fits within downsample_reads (nothing is dropped)
    if indel_snv_balance_fraction is not None and downsample_reads is not None and parquet_files:
        try:
            schema_names = pl.scan_parquet(parquet_files[0]).collect_schema().names()
        except Exception:  # noqa: BLE001 - be conservative; fall back to uniform on any schema error
            schema_names = []
        if COL_X_IC in schema_names:
            pred = _is_indel_expr(schema_names)
            n_indel = sum(pl.scan_parquet(f).filter(pred).select(pl.len()).collect().item() for f in parquet_files)
            total_rows = sum(pl.scan_parquet(f).select(pl.len()).collect().item() for f in parquet_files)
            if n_indel > 0 and total_rows > downsample_reads:
                _stratified_downsample_by_variant_type(
                    parquet_files,
                    output_path,
                    downsample_reads,
                    downsample_seed,
                    indel_snv_balance_fraction,
                )
                return

    if not parquet_files:
        log.warning("No Parquet files to merge - creating empty output file")
        empty_df = pl.DataFrame({"CHROM": [], "POS": [], "REF": [], "ALT": []})
        empty_df.write_parquet(output_path)
        return

    if len(parquet_files) == 1 and downsample_reads is None:
        log.debug(f"Single part file, moving to output: {output_path}")
        shutil.move(parquet_files[0], output_path)
        return

    log.info(f"Merging {len(parquet_files)} Parquet part-file(s) into final output")
    log.debug(
        f"Part-files: {parquet_files[:MAX_DEBUG_FILES_TO_SHOW]}"
        f"{'...' if len(parquet_files) > MAX_DEBUG_FILES_TO_SHOW else ''}"
    )

    if downsample_reads is None:
        # Stream all part-files straight to disk (memory-bounded).
        log.debug(f"Writing merged Parquet to: {output_path}")
        pl.concat([pl.scan_parquet(f) for f in parquet_files], how="vertical").sink_parquet(output_path)
    else:
        # Row counts come from Parquet metadata, no data is read.
        row_counts = [pl.scan_parquet(f).select(pl.len()).collect().item() for f in parquet_files]
        log.debug(f"Individual Parquet file sizes (rows): {', '.join(map(str, row_counts))}")
        total_rows = sum(row_counts)
        if total_rows <= downsample_reads:
            log.info(f"Dataset has {total_rows} rows, which is <= requested {downsample_reads} - keeping all rows")
            if len(parquet_files) == 1:
                shutil.move(parquet_files[0], output_path)
            else:
                pl.concat([pl.scan_parquet(f) for f in parquet_files], how="vertical").sink_parquet(output_path)
        else:
            log.info(f"Sampling {downsample_reads} rows from {total_rows} total rows")
            _sample_parquet_files_streaming(parquet_files, row_counts, output_path, downsample_reads, downsample_seed)

    for f in parquet_files:
        Path(f).unlink(missing_ok=True)

    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2  # ru_maxrss is KiB on Linux
    log.debug(f"Successfully merged {len(parquet_files)} part-file(s) (peak RSS so far: {peak_rss_gib:.1f} GiB)")


def _build_explicit_schema(cols: list[str], info_meta: dict, fmt_meta: dict) -> dict[str, pl.PolarsDataType]:
    """
    Build an explicit Polars schema for the bcftools TSV based on VCF metadata.
    Only scalar columns get strict numeric types; everything else is Utf8.
    """
    schema: dict[str, pl.PolarsDataType] = {}
    meta_lookup = {**info_meta, **fmt_meta}
    for col in cols:
        if col in (CHROM, REF, ALT, FILTER, ID):
            schema[col] = pl.Utf8
        elif col == POS:
            schema[col] = pl.Int64
        elif col == QUAL:
            schema[col] = pl.Float64
        elif col in meta_lookup and meta_lookup[col]["type"] in _POLARS_DTYPE:
            schema[col] = _POLARS_DTYPE[meta_lookup[col]["type"]]
        else:
            schema[col] = pl.Utf8
    return schema


def _transform_cols_and_schema_for_aggregate(  # noqa: C901
    cols: list[str],
    list_fmt_ids: list[str],
    info_meta: dict,
    fmt_meta: dict,
    expand_columns: dict[str, int] | None = None,
) -> tuple[list[str], dict[str, pl.PolarsDataType]]:
    """
    Transform columns and schema for aggregate mode.

    In aggregate mode:
    - Each list column is replaced with aggregation columns:
      {col}_mean, {col}_min, {col}_max, {col}_count, {col}_count_zero
      (defined by AGGREGATION_TYPES)
    - Each expand column is replaced with indexed columns:
      {col}_0, {col}_1, ... (up to size)

    Parameters
    ----------
    cols : list[str]
        Original column names
    list_fmt_ids : list[str]
        List of FORMAT field IDs that are lists
    info_meta : dict
        INFO field metadata
    fmt_meta : dict
        FORMAT field metadata
    expand_columns : dict[str, int] | None
        Mapping of column names to their expand sizes (e.g., {"AD": 2})

    Returns
    -------
    tuple[list[str], dict[str, pl.PolarsDataType]]
        Transformed columns and schema
    """
    transformed_cols: list[str] = []
    expand_columns = expand_columns or {}

    for col in cols:
        if col in expand_columns:
            # Replace expand column with indexed columns
            size = expand_columns[col]
            transformed_cols.extend([f"{col}_{i}" for i in range(size)])
        elif col in list_fmt_ids:
            # Replace list column with aggregation columns
            transformed_cols.extend([f"{col}_{suffix}" for suffix, _ in AGGREGATION_TYPES])
        else:
            # Keep non-list columns as-is
            transformed_cols.append(col)

    # Build schema for transformed columns using existing function
    schema = _build_explicit_schema(transformed_cols, info_meta, fmt_meta)

    # Override schema for aggregation columns (they're not in metadata)
    for col in list_fmt_ids:
        if col not in expand_columns:  # Don't add aggregation schema for expand columns
            for suffix, dtype in AGGREGATION_TYPES:
                schema[f"{col}_{suffix}"] = dtype

    # Override schema for expand columns (determine type from metadata)
    for col, size in expand_columns.items():
        if col in fmt_meta and fmt_meta[col]["type"] in _POLARS_DTYPE:
            col_type = _POLARS_DTYPE[fmt_meta[col]["type"]]
        else:
            col_type = pl.Utf8

        for i in range(size):
            schema[f"{col}_{i}"] = col_type

    return transformed_cols, schema


def _validate_expand_columns(
    expand_columns: dict[str, int] | None,
    list_mode: str,
    fmt_meta: dict[str, dict] | None = None,
) -> None:
    """
    Validate expand_columns parameter.

    Parameters
    ----------
    expand_columns : dict[str, int] | None
        Mapping of column names to their expand sizes
    list_mode : str
        How to handle list format fields: "explode" or "aggregate"
    fmt_meta : dict[str, dict] | None
        FORMAT metadata mapping from header_meta. When provided, validates that expand_columns
        only refers to list-type FORMAT fields present in the header.

    Raises
    ------
    ValueError
        If expand_columns is used in explode mode, if any size is non-positive, or if
        expand_columns contains missing or scalar FORMAT fields.
    """
    if not expand_columns:
        return

    if list_mode == "explode":
        raise ValueError(
            f"expand_columns is not supported in explode mode (got {expand_columns}). "
            "Use list_mode='aggregate' to use expand_columns."
        )

    for col, size in expand_columns.items():
        if size <= 0:
            raise ValueError(
                f"expand_columns size must be positive (got {col}:{size}). "
                "Each expand column must have a size greater than 0."
            )

    if fmt_meta is None:
        return

    missing = [col for col in expand_columns if col not in fmt_meta]
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(
            "expand_columns must refer to FORMAT fields present in the VCF header. " f"Missing: {missing_str}."
        )

    scalar_fields = [col for col in expand_columns if fmt_meta[col]["num"] == "1"]
    if scalar_fields:
        scalar_str = ", ".join(sorted(scalar_fields))
        raise ValueError(
            "expand_columns can only be used with list-type FORMAT fields (Number != 1). "
            f"Scalar fields: {scalar_str}."
        )


def _assert_vcf_index_exists(vcf: str) -> None:
    """
    Ensure the VCF file has an index (.tbi or .csi) present.

    Raises
    ------
    RuntimeError
        If no index is found.
    """
    index_path = f"{vcf}.tbi"
    if not Path(index_path).is_file():
        index_path = f"{vcf}.csi"
        if not Path(index_path).is_file():
            raise RuntimeError(f"VCF index not found: {index_path}")


def _run_region_jobs(
    *,
    regions: list[str],
    vcf_path: str,
    fmt_str: str,
    job_cfg: VCFJobConfig,
    jobs: int,
    tmpdir: str,
    spawn_ctx: _mp.context.BaseContext,
) -> list[str]:
    """Run region conversions in parallel and return created part-files.

    Raises
    ------
    RuntimeError
        If any region fails to convert. The original worker exception is chained
        as the cause.
    """
    part_files: list[str] = []
    completed = 0
    total = len(regions)

    with ProcessPoolExecutor(max_workers=jobs, mp_context=spawn_ctx) as executor:
        futures: dict[Future[str], tuple[str, str]] = {}
        for i, region in enumerate(regions):
            part_path = Path(tmpdir) / f"part_{i:06d}.parquet"
            part_files.append(str(part_path))
            fut = executor.submit(
                _process_region_to_parquet,
                region,
                vcf_path,
                fmt_str,
                job_cfg,
                str(part_path),
            )
            futures[fut] = (region, str(part_path))

        failures: list[tuple[str, str, BaseException]] = []
        for fut in as_completed(futures):
            exc = fut.exception()
            if exc is None:
                completed += 1
                region, part_path = futures[fut]
                log.debug(f"Completed region {region} ({completed}/{total})")
                if completed % max(1, total // 10) == 0 or completed == total:
                    log.info(f"Progress: {completed}/{total} regions processed ({100*completed//total}%)")
            else:
                region, part_path = futures[fut]
                failures.append((region, part_path, exc))
                log.error(
                    "Error processing region %s (part=%s)\n%s",
                    region,
                    part_path,
                    "".join(traceback.format_exception(exc)),
                )

        if failures:
            first_region, first_part, first_exc = failures[0]
            raise RuntimeError(
                f"{len(failures)} region(s) failed during VCF→Parquet conversion; "
                f"first failure: {first_region} (part={first_part})"
            ) from first_exc

    valid_files = [p for p in part_files if Path(p).is_file()]
    log.info(f"Successfully processed {len(valid_files)} region(s) with data")
    return valid_files


def _drop_fields(
    info_meta: dict,
    fmt_meta: dict,
    drop_info: set[str] | None,
    drop_format: set[str] | None,
    expand_columns: dict[str, int] | None = None,
) -> tuple[dict, dict]:
    """
    Drop fields from INFO and FORMAT metadata.
    If expand_columns are provided, any FORMAT fields that are used for expand columns will not be dropped.
    """
    if drop_info:
        dropped_info = [k for k in info_meta.keys() if k in drop_info]
        info_meta = {k: v for k, v in info_meta.items() if k not in drop_info}
        if dropped_info:
            log.info(f"Dropping {len(dropped_info)} INFO field(s): {dropped_info}")
    if drop_format:
        if expand_columns:
            new_drop_format = drop_format - set(expand_columns.keys())
            if new_drop_format != drop_format:
                drop_format = new_drop_format
                log.info(
                    f"One or more FORMAT fields were asked to be dropped, but are used for expand columns. "
                    f"Note they will not be dropped. {drop_format=}, {expand_columns=}"
                )
        dropped_fmt = [k for k in fmt_meta.keys() if k in drop_format]
        fmt_meta = {k: v for k, v in fmt_meta.items() if k not in drop_format}
        if dropped_fmt:
            log.info(f"Dropping {len(dropped_fmt)} FORMAT field(s): {dropped_fmt}")
    return info_meta, fmt_meta


def vcf_to_parquet(  # noqa: PLR0915, C901, PLR0912, PLR0913, PLR0917
    vcf: str,
    out: str,
    drop_info: set[str] | None = None,
    drop_format: set[str] | None = None,
    chunk_bp: int | None = None,
    jobs: int = DEFAULT_JOBS,
    list_mode: str = "explode",
    log_level: int = logging.INFO,
    expand_columns: dict[str, int] | None = None,
    read_filters_json: str | None = None,
    read_filter_json_key: str | None = None,
    downsample_reads: int | None = None,
    downsample_seed: int | None = None,
    indel_snv_balance_fraction: float | None = None,
    duplex_oversample_priority: list[str] | None = None,
    duplex_group_min_fraction: float | None = None,
    per_class_counts_json: str | None = None,
    hmer_multi_alt_min_share: float | None = None,
    per_class_counts_regions: str | None = None,
) -> None:
    """
    Convert VCF to Parquet using region-based parallel processing.

    This implementation uses:
    1. bedtools to split genome into equal-sized regions
    2. bcftools + AWK pipeline per region in parallel
    3. ProcessPoolExecutor for parallel region processing
    4. Lazy merging of Parquet files using Polars streaming

    Parameters
    ----------
    vcf : str
        Path to input VCF file
    out : str
        Path to output Parquet file
    drop_info : set[str] | None
        INFO fields to exclude
    drop_format : set[str] | None
        FORMAT fields to exclude
    chunk_bp : int | None
        Base-pairs per processing chunk (genome window). If None (default), the window is
        sized adaptively by variant-record density (see ``_choose_window_bp``) so each parallel
        worker's exploded frame stays bounded on dense featuremaps, clamped to
        ``CHUNK_BP_DEFAULT`` (10 Mbp) as the maximum. If an explicit value is given, adaptive
        sizing is disabled and that value is used verbatim.
    jobs : int
        Number of parallel jobs (0 = auto-detect CPU cores)
    list_mode : str
        How to handle list format fields: "explode" (one row per list element) or
        "aggregate" (mean, min, max, count, count_zero metrics). Default is "explode".
    log_level : int
        Logging level (e.g., logging.DEBUG, logging.INFO)
    expand_columns : dict[str, int] | None
        Mapping of list-type FORMAT field names to their expand sizes. In aggregate mode,
        these columns are expanded into indexed columns (e.g., {"AD": 2} produces
        AD_0, AD_1) instead of being aggregated. Only used when list_mode="aggregate".
    read_filters_json : str | None
        Path to JSON file containing read filters
    read_filter_json_key : str | None
        Key in JSON file for read filters (uses entire JSON if None)
    downsample_reads : int | None
        If specified, downsample to this number of reads. If the total number of reads
        is less than this value, all reads are returned.
    downsample_seed : int | None
        Random seed for downsampling (optional, for reproducibility)
    indel_snv_balance_fraction : float | None
        If specified, rebalance the downsampled set so hmer-indel rows make up this fraction
        of the output (see `_merge_parquet_files_lazy`). No-op if unset or if there is no
        X_IC column / no indels / the dataset fits within downsample_reads.
    """
    _validate_duplex_oversample_priority(duplex_oversample_priority)
    _validate_unit_fractions(
        indel_snv_balance_fraction=indel_snv_balance_fraction,
        duplex_group_min_fraction=duplex_group_min_fraction,
        hmer_multi_alt_min_share=hmer_multi_alt_min_share,
    )
    log.info(f"Input: {vcf}")
    log.info(f"Output: {out}")
    log.info(f"List mode: {list_mode}")

    _assert_vcf_index_exists(vcf)
    log.debug("VCF index found")

    # Auto-detect optimal job count if not specified
    if jobs == 0:
        jobs = os.cpu_count() or 4

    log.info(f"Using {jobs} parallel job(s) for region processing")

    # Resolve tool paths
    bcftools = _resolve_bcftools_command()
    bedtools = _resolve_bedtools_command()

    # Parse VCF header
    info_meta, fmt_meta = header_meta(vcf, bcftools, threads=1)

    _validate_expand_columns(expand_columns, list_mode, fmt_meta)

    info_meta, fmt_meta = _drop_fields(info_meta, fmt_meta, drop_info, drop_format, expand_columns)

    # Validate FORMAT fields
    format_ids = list(fmt_meta.keys())
    _sanity_check_format_numbers(format_ids, fmt_meta, expand_columns)

    # Split FORMAT fields
    scalar_fmt_ids, list_fmt_ids = _split_format_ids(format_ids, fmt_meta)
    info_ids = list(info_meta.keys())

    # Handle expand columns: remove them from list_fmt_ids for aggregation
    expand_columns = expand_columns or {}
    effective_list_fmt_ids = [col for col in list_fmt_ids if col not in expand_columns]
    expand_ids = [col for col in list_fmt_ids if col in expand_columns]

    if expand_columns:
        log.info(f"Expand columns (will be expanded): {expand_ids}")
    log.info(
        f"Processing {len(scalar_fmt_ids)} scalar FORMAT field(s), {len(effective_list_fmt_ids)} list FORMAT field(s)"
    )
    log.debug(f"Scalar FORMAT fields: {scalar_fmt_ids}")
    log.debug(f"List FORMAT fields: {effective_list_fmt_ids}")

    # Build query string and column names
    fmt_str = _make_query_string(format_ids, info_ids)
    cols = [CHROM, POS, ID, QUAL, REF, ALT] + info_ids + format_ids

    # Find indices of list columns for AWK script (excluding fixed-tuple columns)
    list_fmt_indices = []
    base_cols = [CHROM, POS, ID, QUAL, REF, ALT] + info_ids
    for list_col in effective_list_fmt_ids:
        idx = len(base_cols) + format_ids.index(list_col)
        list_fmt_indices.append(idx)

    # Find indices of expand columns for AWK script
    expand_indices = []
    expand_sizes = []
    for expand_col in expand_ids:
        idx = len(base_cols) + format_ids.index(expand_col)
        expand_indices.append(idx)
        expand_sizes.append(expand_columns[expand_col])

    # Fetch sample list ONCE in main process
    sample_list = _get_sample_list(vcf)
    log.info(f"Found {len(sample_list)} sample(s): {sample_list}")

    if not sample_list:
        raise ValueError(
            f"VCF file '{vcf}' contains no samples. "
            "VCF files without samples cannot be processed as variant data requires sample-specific FORMAT fields."
        )

    # Cache fmt_ids
    fmt_ids = list(fmt_meta.keys())

    # Transform columns and schema for aggregate mode
    if list_mode == "aggregate":
        log.info("Using aggregate mode: list fields will be aggregated (mean, min, max, count, count_zero)")
        cols, schema = _transform_cols_and_schema_for_aggregate(
            cols, effective_list_fmt_ids, info_meta, fmt_meta, expand_columns
        )
    else:
        log.info("Using explode mode: list fields will be expanded to one row per element")
        schema = _build_explicit_schema(cols, info_meta, fmt_meta)

    with pl.StringCache():
        # Load read filters if provided
        read_filters = None
        if read_filters_json:
            read_filters = _load_read_filters(read_filters_json, read_filter_json_key)
            log.info(f"Loaded read filters from {read_filters_json}")
            if isinstance(read_filters, dict) and KEY_FILTERS in read_filters:
                log.info(f"Filter configuration contains {len(read_filters[KEY_FILTERS])} filter rules")

        # Choose the genome window size. If chunk_bp was not explicitly overridden, size it
        # adaptively by variant-record density so each worker's exploded frame stays bounded on
        # dense featuremaps; an explicit chunk_bp disables adaptivity and is used verbatim.
        if chunk_bp is None:
            total_records = _count_vcf_records(vcf, bcftools)
            if total_records is None:
                window_bp = CHUNK_BP_DEFAULT
                log.info(f"Record count unavailable; using fixed window size {window_bp:,} bp")
            else:
                genome_bp = sum(length for _, length in _parse_vcf_contigs(vcf, bcftools))
                window_bp = _choose_window_bp(total_records, genome_bp)
                log.info(
                    f"Adaptive window sizing: total_records={total_records:,}, "
                    f"genome_bp={genome_bp:,}, chosen window={window_bp:,} bp"
                )
        else:
            window_bp = chunk_bp
            log.info(f"Using explicit window size {window_bp:,} bp (adaptive sizing disabled)")

        # Generate genomic regions (fixed windows via bedtools)
        regions = _generate_genomic_regions(
            vcf,
            jobs,
            bcftools,
            bedtools,
            window_size=window_bp,
        )
        log.info(f"Created {len(regions)} regions for parallel processing")
        log.debug(f"First 5 regions: {regions[:5]}{'...' if len(regions) > 5 else ''}")  # noqa PLR2004

        # Build column configuration
        col_cfg = ColumnConfig(
            info_meta=info_meta,
            fmt_meta=fmt_meta,
            info_ids=info_ids,
            fmt_ids=fmt_ids,
            scalar_fmt_ids=scalar_fmt_ids,
            list_fmt_ids=effective_list_fmt_ids,
            expand_columns=expand_columns if list_mode == "aggregate" else None,
            expand_sizes=expand_sizes if list_mode == "aggregate" else None,
            expand_indices=expand_indices if list_mode == "aggregate" else None,
            list_indices=list_fmt_indices,
        )

        job_cfg = VCFJobConfig(
            bcftools_path=bcftools,
            awk_script=_get_awk_script_path(mode=list_mode),
            columns=cols,
            schema=schema,
            column_config=col_cfg,
            sample_list=sample_list,
            log_level=log_level,
            read_filters=read_filters,
        )

        # Temporary directory for ordered part-files
        with tempfile.TemporaryDirectory() as tmpdir:
            spawn_ctx = _mp.get_context("spawn")
            part_files = _run_region_jobs(
                regions=regions,
                vcf_path=vcf,
                fmt_str=fmt_str,
                job_cfg=job_cfg,
                jobs=jobs,
                tmpdir=tmpdir,
                spawn_ctx=spawn_ctx,
            )
            if not part_files:
                log.error(
                    "No Parquet part-files were produced\n"
                    "This could mean:\n"
                    "  1. All regions were empty (no variants in the VCF)\n"
                    "  2. All data was filtered out by read filters\n"
                    "  3. All regions failed to process (check errors above)"
                )
                if read_filters:
                    log.error("")
                    log.error("Read filters were applied. Check if filters are too strict:")
                    if isinstance(read_filters, dict) and KEY_FILTERS in read_filters:
                        for f in read_filters[KEY_FILTERS]:
                            value_display = f.get(KEY_VALUE, f.get(KEY_VALUE_FIELD, "N/A"))
                            log.error(
                                f"  - {f.get(KEY_NAME, TYPE_UNNAMED)}: {f.get(KEY_FIELD)} "
                                f"{f.get(KEY_OP, TYPE_UNKNOWN)} {value_display}"
                            )
                raise RuntimeError(
                    "No Parquet part-files were produced – all regions empty or failed. "
                    "Check log for details. If using read filters, they may be filtering out all data."
                )

            _merge_parquet_files_lazy(
                part_files,
                out,
                downsample_reads,
                downsample_seed,
                indel_snv_balance_fraction,
                duplex_oversample_priority,
                duplex_group_min_fraction,
                per_class_counts_json,
                hmer_multi_alt_min_share,
                per_class_counts_regions,
            )

        final_row_count = pl.scan_parquet(out).select(pl.len()).collect().item()
        log.info(f"Conversion completed: {out} ({final_row_count:,} rows)")


def _process_region_to_parquet(
    region: str,
    vcf_path: str,
    fmt_str: str,
    job_cfg: VCFJobConfig,
    output_file: str,
) -> str:
    """
    Process a single genomic region and write a Parquet part-file.

    This function is designed to be pickle-safe for multiprocessing.
    All arguments are simple types that can be safely pickled.

    Parameters
    ----------
    region : str
        Genomic region in format "chr:start-end" or "chr"
    vcf_path : str
        Path to VCF file
    fmt_str : str
        bcftools query format string
    job_cfg : VCFJobConfig
        Job configuration object with processing metadata
    output_file : str
        Path for output parquet file

    Returns
    -------
    str
        Path to created parquet file, empty string if no data
    """
    # Configure logging once per worker process
    _configure_logging(job_cfg.log_level, check_worker_cache=True)
    try:
        log.debug(f"Processing region {region}")
        with pl.StringCache():
            frame = _stream_region_to_polars(
                region=region,
                vcf_path=vcf_path,
                fmt_str=fmt_str,
                job_cfg=job_cfg,
            )
            if frame.is_empty():
                log.debug(f"Region {region} contains no data, skipping")
                return ""

            rows_after_awk = frame.height
            log.debug(f"Region {region}: {rows_after_awk:,} rows after AWK explosion & type casting")

            # Apply read filters for single-sample VCFs (multi-sample filters
            # are applied per-sample inside _convert_sample_frames_to_polars)
            if job_cfg.read_filters and len(job_cfg.sample_list) == 1:
                rows_before_filter = frame.height
                frame = _apply_read_filters(frame, job_cfg.read_filters)
                rows_after_filter = frame.height
                pct_remaining = (rows_after_filter / rows_before_filter * 100) if rows_before_filter > 0 else 0
                log.info(
                    f"Region {region}: {rows_before_filter:,} -> {rows_after_filter:,} rows after filtering "
                    f"({pct_remaining:.1f}% retained)"
                )
                if frame.is_empty():
                    log.debug(f"Region {region}: all rows filtered out")
                    return ""

            log.debug(f"Region {region}: writing {frame.height} rows to {output_file}")
            frame.write_parquet(output_file)
            return output_file

    except Exception:
        log.exception("Error processing region %s", region)
        raise


def _bcftools_awk_stdout(
    *,
    region: str,
    vcf_path: str,
    fmt_str: str,
    bcftools: str,
    awk_script: str,
    list_indices: list[int],
    sample_name: str,
    expand_indices: list[int] | None = None,
    expand_sizes: list[int] | None = None,
) -> str:
    """Return TSV (string) produced by `bcftools | awk` for a region.

    Parameters
    ----------
    region : str
        Genomic region in format "chr:start-end"
    vcf_path : str
        Path to the VCF file
    fmt_str : str
        bcftools query format string
    bcftools : str
        Path to bcftools executable
    awk_script : str
        Path to the AWK script
    list_indices : list[int]
        0-based column indices for list columns to aggregate
    sample_name : str
        Name of the sample to extract
    expand_indices : list[int] | None
        0-based column indices for expand columns to split
    expand_sizes : list[int] | None
        Size of each expand column (parallel array with expand_indices)

    Returns
    -------
    str
        TSV string output from bcftools | awk pipeline
    """
    bcftools_cmd = [bcftools, "query", "-s", sample_name, "-f", fmt_str, vcf_path]
    if region:
        # --regions-overlap 0: a record belongs to the window containing its POS. The default (1, record overlap)
        # would also emit a multi-base deletion spanning a window boundary from the NEXT window, duplicating it
        # when the parts are concatenated. Identical for 1-bp records (SNVs), whose span is just POS.
        bcftools_cmd[2:2] = ["-r", region, "--regions-overlap", "0"]

    awk_cmd = [
        "awk",
        "-v",
        f"list_indices={','.join(map(str, list_indices))}",
    ]

    # Add expand column parameters if provided
    if expand_indices and expand_sizes:
        awk_cmd.extend(
            [
                "-v",
                f"expand_indices={','.join(map(str, expand_indices))}",
                "-v",
                f"expand_sizes={','.join(map(str, expand_sizes))}",
            ]
        )

    awk_cmd.extend(["-f", awk_script])

    bcftool = subprocess.Popen(bcftools_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    awk = subprocess.Popen(
        awk_cmd,
        stdin=bcftool.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if bcftool.stdout:  # close in parent
        bcftool.stdout.close()

    out, awk_err = awk.communicate()
    bcftool.wait()

    if bcftool.returncode:  # pragma: no cover
        err_msg = bcftool.stderr.read() if bcftool.stderr else ""
        raise subprocess.CalledProcessError(bcftool.returncode, bcftools_cmd, err_msg)
    if awk.returncode:  # pragma: no cover
        raise subprocess.CalledProcessError(awk.returncode, awk_cmd, awk_err)
    return out.strip()


def _frame_from_tsv(tsv: str, *, cols: list[str], schema: dict[str, pl.PolarsDataType]) -> pl.DataFrame:
    """String TSV → Polars DataFrame (empty frame if no rows)."""
    if not tsv:
        return pl.DataFrame({c: [] for c in cols})
    return pl.read_csv(
        StringIO(tsv),
        separator="\t",
        has_header=False,
        new_columns=cols,
        null_values=["."],
        schema=schema,
    )


def _get_sample_list(vcf: str) -> list[str]:
    """
    Get the list of samples in the VCF file.

    Parameters
    ----------
    vcf : str
        Path to input VCF/BCF file

    Returns
    -------
    list[str]
        List of samples in the VCF
    """
    try:
        return get_vcf_sample_names(vcf)
    except Exception as e:
        log.error(f"Could not determine sample list from VCF {vcf}: {e}.")
        raise RuntimeError(f"Could not determine sample list from VCF {vcf}: {e}.") from e


def _convert_sample_frames_to_polars(
    region: str,
    vcf_path: str,
    fmt_str: str,
    job_cfg: VCFJobConfig,
) -> dict[str, pl.DataFrame]:
    """Collect DataFrames for each sample in the region.

    Read filters are applied per-sample before the multi-sample join,
    since FORMAT columns still have their original names (e.g. DP) at this stage.
    After the join, they get sample suffixes (e.g. DP_SAMPLE1).
    """
    frames: dict[str, pl.DataFrame] = {}

    for sample in job_cfg.sample_list:
        log.debug(f"Processing sample {sample} for region {region}")
        single_sample_tsv = _bcftools_awk_stdout(
            region=region,
            vcf_path=vcf_path,
            fmt_str=fmt_str,
            bcftools=job_cfg.bcftools_path,
            awk_script=job_cfg.awk_script,
            list_indices=job_cfg.column_config.list_indices,
            sample_name=sample,
            expand_indices=job_cfg.column_config.expand_indices,
            expand_sizes=job_cfg.column_config.expand_sizes,
        )
        if not single_sample_tsv.strip():
            log.debug(f"Sample {sample} has no data in region {region}")
            continue
        frame = _frame_from_tsv(single_sample_tsv, cols=job_cfg.columns, schema=job_cfg.schema)
        if not frame.is_empty():
            frame = _cast_column_data_types(frame, job_cfg)
            if job_cfg.read_filters and len(job_cfg.sample_list) > 1:
                rows_before = frame.height
                frame = _apply_read_filters(frame, job_cfg.read_filters)
                log.debug(f"Sample {sample}, region {region}: {rows_before:,} -> {frame.height:,} rows after filtering")
            if not frame.is_empty():
                frames[sample] = frame

    return frames


def _join_multi_sample_frames(frames: dict[str, pl.DataFrame], job_cfg: VCFJobConfig) -> pl.DataFrame:
    """Join multiple sample DataFrames, renaming FORMAT columns and dropping duplicates."""
    aggregation_suffixes = {suffix for suffix, _ in AGGREGATION_TYPES}

    # Build set of all columns that need sample suffix (FORMAT + aggregate columns + expand columns)
    cols_to_rename = set(job_cfg.column_config.fmt_ids)
    for list_id in job_cfg.column_config.list_fmt_ids:
        for suffix in aggregation_suffixes:
            cols_to_rename.add(f"{list_id}_{suffix}")

    # Add expand column split columns (e.g., AD_0, AD_1)
    if job_cfg.column_config.expand_columns:
        for col, size in job_cfg.column_config.expand_columns.items():
            for i in range(size):
                cols_to_rename.add(f"{col}_{i}")

    # Rename FORMAT columns and aggregate columns with sample suffix
    for sample, frame in frames.items():
        rename_map = {col: f"{col}_{sample}" for col in frame.columns if col in cols_to_rename}
        frames[sample] = frame.rename(rename_map)

    frame_list = list(frames.values())
    final_frame = frame_list[0]

    # Join keys: CHROM, POS, REF, ALT (genomic coordinates and alleles)
    join_keys = [CHROM, POS, REF, ALT]

    # Columns to drop from subsequent frames (QUAL, INFO) - they're identical across samples
    non_sample_specific_cols = {QUAL} | set(job_cfg.column_config.info_ids)
    cols_to_drop = non_sample_specific_cols - set(join_keys) - set(job_cfg.column_config.fmt_ids)

    # Join remaining frames, dropping duplicate columns
    for frame in frame_list[1:]:
        frame_dropped = frame.drop([col for col in cols_to_drop if col in frame.columns])
        final_frame = final_frame.join(frame_dropped, on=join_keys, how="full", coalesce=True)

    return final_frame


def _stream_region_to_polars(
    region: str,
    vcf_path: str,
    fmt_str: str,
    job_cfg: VCFJobConfig,
) -> pl.DataFrame:
    """
    Run bcftools→awk and return a typed Polars DataFrame for *region*.
    If VCF has multiple samples, create a separate dataframe for each sample and join them on CHROM, POS, REF, ALT.
    The final dataframe will have the same columns as the input VCF, but with the FORMAT column name suffixed with
    the sample name to avoid column name conflicts in the join.

    Parameters
    ----------
    region : str
        Genomic region in format "chr:start-end" or "chr"
    vcf_path : str
        Path to VCF file
    fmt_str : str
        bcftools query format string
    job_cfg : VCFJobConfig
        Job configuration object with processing metadata

    Returns
    -------
    pl.DataFrame
        Typed Polars DataFrame for the region
    """
    frames = _convert_sample_frames_to_polars(region, vcf_path, fmt_str, job_cfg)

    if not frames:
        return pl.DataFrame()

    if len(job_cfg.sample_list) == 1:
        return list(frames.values())[0]

    return _join_multi_sample_frames(frames, job_cfg)


def _cast_ref_alt_columns() -> list[pl.Expr]:
    """
    Return casting expressions for the fixed REF / ALT columns.
    X_ALT is *not* included here because it is already processed via the
    INFO/FORMAT loops; adding it again would create duplicate aliases.
    """
    # REF/ALT are kept as plain strings rather than single-base categorical Enums: homopolymer indels
    # (DeepSRSNV joint mode) produce multi-base alleles (e.g. REF="CC", ALT="C"), on which a strict
    # single-base Enum cast fails. String is consistent across regions (SNV-only files are unaffected).
    return [
        _cast_expr(REF, {"type": "String", "cat": None}),
        _cast_expr(ALT, {"type": "String", "cat": None}),
    ]


def _cast_column_data_types(featuremap_dataframe: pl.DataFrame, job_cfg: VCFJobConfig) -> pl.DataFrame:
    """Apply column casting and categorical processing to a region DataFrame."""
    exprs: list[pl.Expr] = [pl.col(POS).cast(pl.Int64)]

    # build expressions for INFO / FORMAT
    col_cfg = job_cfg.column_config
    exprs.extend(_cast_expr(tag, col_cfg.info_meta[tag]) for tag in col_cfg.info_ids)
    exprs.extend(_cast_expr(tag, col_cfg.fmt_meta[tag]) for tag in col_cfg.scalar_fmt_ids)
    # Only cast list columns if they exist (they're replaced with aggregate columns in aggregate mode)
    exprs.extend(
        _cast_expr(tag, col_cfg.fmt_meta[tag]) for tag in col_cfg.list_fmt_ids if tag in featuremap_dataframe.columns
    )

    # QUAL ─ force Float64 even if all values are missing
    if QUAL in featuremap_dataframe.columns:
        exprs.append(_cast_expr(QUAL, {"type": "Float", "cat": None}))

    # REF / ALT
    exprs.extend(_cast_ref_alt_columns())

    # Single materialisation
    return featuremap_dataframe.with_columns(exprs)


# ─────────────────── filtered-shard merge (featuremap-rs) ───────────────────
# ``featuremap-rs filter`` (src/featuremap/featuremap-rs) runs the per-region stage of this module -- bcftools query |
# awk explode | polars cast | read filters -- on one snvfind shard VCF and writes the kept rows (file order) to
# Parquet; Enum columns are stored as strings. Its key-value metadata (prefix FEATUREMAP_RS_META_PREFIX) carries the
# shard's header text, record count, column schema and the resolved read filters. merge_filtered_shards re-cuts those
# rows into the region grid vcf_to_parquet would use on the concatenated VCF (same window size, same non-empty
# regions in the same order, same rows per region in the same order) and then runs the unchanged merge / downsample
# / per-class-count code on the per-region part files, so the output equals vcf_to_parquet's.
FEATUREMAP_RS_META_PREFIX = "featuremap_rs:"
DEFAULT_DROP_FORMAT = ("GT", "AD", "X_TCM")  # CLI default, same as `featuremap-rs filter`
_REGION_IDX_COL = "__fm2df_region_idx"
_SHARD_READ_CHUNK_ROWS = 2_000_000


def _explode_part_schema(header_text: str, drop_info: set[str] | None, drop_format: set[str] | None) -> pl.Schema:
    """Schema (column order + dtypes) of vcf_to_parquet's explode-mode per-region part files for this header.

    Built by running the Python path's own header parsing and cast expressions on an empty frame, so it cannot drift
    from what :func:`_cast_column_data_types` produces.
    """
    info_meta, fmt_meta = _header_meta_from_text(header_text)
    info_meta, fmt_meta = _drop_fields(info_meta, fmt_meta, drop_info, drop_format)
    format_ids = list(fmt_meta.keys())
    _sanity_check_format_numbers(format_ids, fmt_meta)
    scalar_fmt_ids, list_fmt_ids = _split_format_ids(format_ids, fmt_meta)
    info_ids = list(info_meta.keys())
    cols = [CHROM, POS, ID, QUAL, REF, ALT] + info_ids + format_ids
    schema = _build_explicit_schema(cols, info_meta, fmt_meta)
    job_cfg = VCFJobConfig(
        bcftools_path="",
        awk_script="",
        columns=cols,
        schema=schema,
        column_config=ColumnConfig(
            info_meta=info_meta,
            fmt_meta=fmt_meta,
            info_ids=info_ids,
            fmt_ids=format_ids,
            scalar_fmt_ids=scalar_fmt_ids,
            list_fmt_ids=list_fmt_ids,
        ),
        sample_list=[],
        log_level=logging.INFO,
    )
    return _cast_column_data_types(pl.DataFrame(schema=schema), job_cfg).schema


def _dtype_meta_name(dtype: pl.DataType) -> tuple[str, list[str] | None]:
    """(dtype name, Enum categories) in the form featuremap-rs writes into its schema metadata."""
    if isinstance(dtype, pl.Enum):
        return "Enum", list(dtype.categories)
    if dtype == pl.Int64:
        return "Int64", None
    if dtype == pl.Float64:
        return "Float64", None
    if dtype == pl.String:
        return "String", None
    return str(dtype), None


@dataclass
class _ShardInfo:
    path: str
    meta: dict[str, str]
    n_records: int


def _read_shard_info(path: str) -> _ShardInfo:
    kv = pl.read_parquet_metadata(path)
    meta = {k[len(FEATUREMAP_RS_META_PREFIX) :]: v for k, v in kv.items() if k.startswith(FEATUREMAP_RS_META_PREFIX)}
    required = ("header", "schema", "n_records", "read_filters", "drop_format", "drop_info")
    missing = [k for k in required if k not in meta]
    if missing:
        raise ValueError(f"{path} is not a featuremap-rs filtered shard (missing metadata {missing})")
    return _ShardInfo(path=path, meta=meta, n_records=int(meta["n_records"]))


def _check_shards_consistent(
    shards: list[_ShardInfo],
    read_filters_json: str | None,
    read_filter_json_key: str | None,
    drop_info: set[str] | None,
    drop_format: set[str] | None,
) -> pl.Schema:
    """Validate the shards (same schema / filters / dropped tags, matching the Python path) and return the part
    schema. ``read_filters_json`` / ``drop_*`` given to the merge must match what the shards were filtered with."""
    first = shards[0].meta
    for s in shards[1:]:
        for key in ("schema", "read_filters", "drop_format", "drop_info"):
            if s.meta[key] != first[key]:
                raise ValueError(f"filtered shard {s.path} differs from {shards[0].path} in {key!r}")
    shard_drop_format = set(json.loads(first["drop_format"]))
    shard_drop_info = set(json.loads(first["drop_info"]))
    if drop_format is not None and set(drop_format) != shard_drop_format:
        raise ValueError(f"--drop-format {sorted(drop_format)} != shards' {sorted(shard_drop_format)}")
    if drop_info is not None and set(drop_info) != shard_drop_info:
        raise ValueError(f"--drop-info {sorted(drop_info)} != shards' {sorted(shard_drop_info)}")
    if read_filters_json:
        loaded = _load_read_filters(read_filters_json, read_filter_json_key)
        expected = _prepare_filter_config(loaded) if loaded else []
        got = json.loads(first["read_filters"]) or []
        if json.loads(json.dumps(expected)) != got:
            raise ValueError("the shards were filtered with different read filters than --read-filters-json/-key")

    schema = _explode_part_schema(first["header"], shard_drop_info, shard_drop_format)
    rs_schema = json.loads(first["schema"])
    want = []
    for name, dt in schema.items():
        dtype_name, categories = _dtype_meta_name(dt)
        want.append({"name": name, "dtype": dtype_name, "categories": categories})
    got = [{"name": c["name"], "dtype": c["dtype"], "categories": c.get("categories")} for c in rs_schema]
    if want != got:
        diff = [(w, g) for w, g in zip(want, got, strict=False) if w != g][:5]
        raise ValueError(
            f"featuremap-rs schema does not match the Python part schema ({len(got)} vs {len(want)} columns; "
            f"first differences: {diff})"
        )
    return schema


def merge_filtered_shards(  # noqa: PLR0913, C901, PLR0912, PLR0915
    shard_parquets: list[str],
    out: str,
    *,
    chunk_bp: int | None = None,
    read_filters_json: str | None = None,
    read_filter_json_key: str | None = None,
    drop_info: set[str] | None = None,
    drop_format: set[str] | None = None,
    downsample_reads: int | None = None,
    downsample_seed: int | None = None,
    indel_snv_balance_fraction: float | None = None,
    duplex_oversample_priority: list[str] | None = None,
    duplex_group_min_fraction: float | None = None,
    per_class_counts_json: str | None = None,
    hmer_multi_alt_min_share: float | None = None,
    per_class_counts_regions: str | None = None,
) -> None:
    """Merge featuremap-rs per-shard filtered Parquets into the output :func:`vcf_to_parquet` would write.

    ``shard_parquets`` must be in the order the shard VCFs are concatenated (``bcftools concat -n``) into the
    featuremap this replaces. The window size is chosen from the summed shard record counts (= the concatenated
    VCF's ``bcftools index -n``) unless ``chunk_bp`` is given, exactly as :func:`vcf_to_parquet` chooses it.
    """
    _validate_duplex_oversample_priority(duplex_oversample_priority)
    _validate_unit_fractions(
        indel_snv_balance_fraction=indel_snv_balance_fraction,
        duplex_group_min_fraction=duplex_group_min_fraction,
        hmer_multi_alt_min_share=hmer_multi_alt_min_share,
    )
    if not shard_parquets:
        raise ValueError("no filtered shard Parquets given")
    shards = [_read_shard_info(p) for p in shard_parquets]
    schema = _check_shards_consistent(shards, read_filters_json, read_filter_json_key, drop_info, drop_format)
    region_restricted = [s.path for s in shards if s.meta.get("region")]
    if region_restricted and chunk_bp is None:
        raise ValueError(
            f"shards {region_restricted[:3]} were filtered with --region: their record counts do not cover the "
            "featuremap, so pass --chunk-bp explicitly"
        )
    contigs = _contigs_from_header_text(shards[0].meta["header"])
    if chunk_bp is None:
        total_records = sum(s.n_records for s in shards)
        genome_bp = sum(length for _, length in contigs)
        window_bp = _choose_window_bp(total_records, genome_bp)
        log.info(
            f"Adaptive window sizing: total_records={total_records:,}, genome_bp={genome_bp:,}, "
            f"chosen window={window_bp:,} bp"
        )
    else:
        window_bp = chunk_bp
        log.info(f"Using explicit window size {window_bp:,} bp (adaptive sizing disabled)")
    regions = _regions_from_contigs(contigs, _resolve_bedtools_command(), window_bp)
    log.info(f"Re-cutting {len(shards)} filtered shard(s) into {len(regions)} regions")

    # Region index of (CHROM, POS): a record belongs to the window holding its POS (bcftools -r --regions-overlap 0).
    # makewindows windows are [k*W, (k+1)*W) per contig, so idx = first_window[CHROM] + (POS - 1) // W; rows on
    # contigs outside the grid (non-alphanumeric names) or past the contig end are never queried by the Python path.
    first_idx: dict[str, int] = {}
    n_windows: dict[str, int] = {}
    for i, region in enumerate(regions):
        chrom, span = region.rsplit(":", 1)
        start = int(span.split("-", 1)[0])
        if chrom not in first_idx:
            first_idx[chrom] = i
            n_windows[chrom] = 0
        if start != n_windows[chrom] * window_bp + 1:
            raise RuntimeError(f"unexpected makewindows region {region} (window {window_bp})")
        n_windows[chrom] += 1
    contig_len = {c: n for c, n in contigs if c in first_idx}
    chrom = pl.col(CHROM)
    first_expr = chrom.replace_strict(first_idx, default=None, return_dtype=pl.Int64)
    len_expr = chrom.replace_strict(contig_len, default=None, return_dtype=pl.Int64)
    region_idx_expr = (
        pl.when((pl.col(POS) >= 1) & (pl.col(POS) <= len_expr))
        .then(first_expr + (pl.col(POS) - 1) // window_bp)
        .otherwise(None)
        .alias(_REGION_IDX_COL)
    )

    with pl.StringCache(), tempfile.TemporaryDirectory() as tmpdir:
        fragments: dict[int, list[str]] = {}
        n_in = n_dropped = 0
        for si, shard in enumerate(shards):
            n_rows = pl.scan_parquet(shard.path).select(pl.len()).collect().item()
            for ci, offset in enumerate(range(0, n_rows, _SHARD_READ_CHUNK_ROWS)):
                chunk = pl.scan_parquet(shard.path).slice(offset, _SHARD_READ_CHUNK_ROWS).collect()
                chunk = chunk.select([pl.col(c).cast(dt, strict=True) for c, dt in schema.items()])
                located = chunk.with_columns(region_idx_expr)
                n_in += located.height
                kept = located.filter(pl.col(_REGION_IDX_COL).is_not_null())
                n_dropped += located.height - kept.height
                for (ridx,), frag in kept.partition_by(_REGION_IDX_COL, maintain_order=True, as_dict=True).items():
                    path = str(Path(tmpdir) / f"frag_{ridx:06d}_{si:05d}_{ci:04d}.parquet")
                    frag.drop(_REGION_IDX_COL).write_parquet(path)
                    fragments.setdefault(int(ridx), []).append(path)
        if n_dropped:
            log.warning(f"{n_dropped:,}/{n_in:,} filtered rows lie outside the region grid and are dropped")

        # One part-file per non-empty region, in region order, rows in shard (= concatenation) order.
        part_files: list[str] = []
        for ridx in sorted(fragments):
            part_path = str(Path(tmpdir) / f"part_{ridx:06d}.parquet")
            if len(fragments[ridx]) == 1:  # region inside one shard chunk (the common case): already its part
                Path(fragments[ridx][0]).rename(part_path)
            else:
                pl.concat([pl.read_parquet(f) for f in fragments[ridx]], how="vertical").write_parquet(part_path)
                for f in fragments[ridx]:
                    Path(f).unlink(missing_ok=True)
            part_files.append(part_path)
        log.info(f"Successfully processed {len(part_files)} region(s) with data")
        if not part_files:
            raise RuntimeError(
                "No Parquet part-files were produced – all regions empty or failed. "
                "Check log for details. If using read filters, they may be filtering out all data."
            )
        _merge_parquet_files_lazy(
            part_files,
            out,
            downsample_reads,
            downsample_seed,
            indel_snv_balance_fraction,
            duplex_oversample_priority,
            duplex_group_min_fraction,
            per_class_counts_json,
            hmer_multi_alt_min_share,
            per_class_counts_regions,
        )
    final_row_count = pl.scan_parquet(out).select(pl.len()).collect().item()
    log.info(f"Merge completed: {out} ({final_row_count:,} rows)")


def _read_lines_file(path: str) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


# ────────────────────────────── CLI entry point ─────────────────────────────
def main(argv: list[str] | None = None) -> None:
    """
    Minimal command-line interface, e.g.:

    $ python -m ugbio_featuremap.featuremap_to_dataframe  \
         --in sample.vcf.gz --out sample.parquet --jobs 4 --drop-format GT AD
    """
    parser = argparse.ArgumentParser(description="Convert feature-map VCF → Parquet", allow_abbrev=True)
    # --in / --out are explicit aliases (documented usage, called by MRDFeatureMap): relying on prefix
    # abbreviation breaks as soon as another flag shares the prefix (e.g. --indel-snv-balance-fraction).
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", "--in", dest="input", help="Input VCF/BCF (bgzipped ok)")
    source.add_argument(
        "--filtered-shards",
        nargs="+",
        default=None,
        help=(
            "Instead of --input: per-shard Parquets written by `featuremap-rs filter` from the shard VCFs that are "
            "concatenated (bcftools concat -n, in this order) into the featuremap. They are re-cut into the region "
            "grid --input would use and merged / downsampled exactly like --input (explode mode only)."
        ),
    )
    source.add_argument(
        "--filtered-shards-list", default=None, help="File with one --filtered-shards Parquet path per line, in order"
    )
    parser.add_argument("--output", "--out", dest="output", required=True, help="Output Parquet file")
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help="Parallel jobs (0 = auto)")
    parser.add_argument("--drop-info", nargs="*", default=None, help="INFO tags to drop (default: none)")
    parser.add_argument(
        "--drop-format",
        nargs="*",
        default=None,
        help=f"FORMAT tags to drop (default: {' '.join(DEFAULT_DROP_FORMAT)})",
    )
    parser.add_argument(
        "--chunk-bp",
        type=int,
        default=None,
        help=(
            "Base-pairs per processing chunk (genome window). If omitted, the window is sized "
            f"adaptively by variant-record density, capped at {CHUNK_BP_DEFAULT} bp. Passing an "
            "explicit value disables adaptive sizing and uses that value verbatim."
        ),
    )
    parser.add_argument(
        "--list-mode",
        choices=["explode", "aggregate"],
        default="explode",
        help=(
            "How to handle list format fields: 'explode' (one row per list element) or 'aggregate' "
            "(mean, min, max, count, count_zero metrics). Default is 'explode'."
        ),
    )
    parser.add_argument(
        "--expand-columns",
        nargs="*",
        default=[],
        metavar="COL:SIZE",
        help=(
            "Columns to expand into multiple columns instead of aggregate (only in aggregate mode). "
            "Format: COL:SIZE, e.g., 'AD:2' expands AD into AD_0, AD_1."
        ),
    )
    parser.add_argument(
        "--read-filters-json",
        default=None,
        help="Path to JSON file containing read filters to apply during conversion",
    )
    parser.add_argument(
        "--read-filter-json-key",
        default=None,
        help="Key in read filters JSON file to extract filters from (uses entire JSON if not specified)",
    )
    parser.add_argument(
        "--downsample-reads",
        type=int,
        default=None,
        help="Downsample to this number of reads after conversion (keeps all if fewer)",
    )
    parser.add_argument(
        "--downsample-seed",
        type=int,
        default=None,
        help="Random seed for reproducible downsampling",
    )
    parser.add_argument(
        "--indel-snv-balance-fraction",
        type=_unit_fraction,
        default=None,
        help=(
            "Target hmer-indel fraction of the downsampled training set. If set, the "
            "downsample rebalances indel (X_IC in {ins,del}) vs SNV rows toward this "
            "fraction instead of uniform sampling. No-op if unset or no X_IC column."
        ),
    )
    parser.add_argument(
        "--duplex-oversample-priority",
        default=None,
        help=(
            "Comma-separated ordered list of duplex_group tiers to preserve during downsampling, highest "
            "priority first (e.g. 'duplex_pe_full,duplex,ssc,singleton'). When set, the downsample fills the "
            "--downsample-reads budget top-down by tier (keep-all of a higher tier before any of a lower tier; "
            "only the boundary tier is subsampled), enriching full-PE-duplex / duplex reads over ssc. No-op if "
            "unset, if the CS column is absent (non-duplex run), or if the data already fits the budget. Valid tiers: "
            + ", ".join(DUPLEX_PRIORITY_FP)
            + "."
        ),
    )
    parser.add_argument(
        "--duplex-group-min-fraction",
        type=_unit_fraction,
        default=None,
        help=(
            "Per-duplex_group FLOOR (0..1) applied during the priority-preserve downsample: every present "
            "duplex_group (duplex_pe_full/duplex/ssc/singleton) is guaranteed at least this fraction of the "
            "--downsample-reads budget (capped by its available count) before the remaining budget is filled "
            "top-down by --duplex-oversample-priority. Prevents a flooded high-priority tier from starving "
            "lower tiers (e.g. SSC). No-op unless --duplex-oversample-priority is also set."
        ),
    )
    parser.add_argument(
        "--hmer-multi-alt-min-share",
        type=_unit_fraction,
        default=None,
        help=(
            "Enrich hmer-indel rows whose CS molecule has >= 2 rows carrying the same variant (several family "
            "reads agree) to at least this share (0..1) of the selected hmer-indel rows, by swapping selected "
            "single-ALT hmer rows for unselected multi-ALT ones (hmer-row count unchanged). Applied in the duplex "
            "priority-preserve downsample only (needs --duplex-oversample-priority); sample weights condition on it."
        ),
    )
    parser.add_argument(
        "--per-class-counts-json",
        default=None,
        help=(
            "Write post-filter, PRE-downsample row counts per variant class (snv/hmer_indel/non_hmer_indel) "
            "to this JSON. These raw-after-filter per-class counts are the error numerator for per-class SNVQ "
            "recalibration (must precede the class-stratified training downsample)."
        ),
    )
    parser.add_argument(
        "--per-class-counts-regions",
        default=None,
        help=(
            "Interval list or BED: --per-class-counts-json counts only rows inside these intervals. Pass the "
            "recalibration's training intervals (where it counts per-class opportunities) when the FeatureMap "
            "covers more (e.g. genome-wide scatter, panel training intervals)."
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args(argv)

    duplex_oversample_priority = (
        [t.strip() for t in args.duplex_oversample_priority.split(",") if t.strip()]
        if args.duplex_oversample_priority
        else None
    )
    try:
        _validate_duplex_oversample_priority(duplex_oversample_priority)
    except ValueError as e:
        parser.error(str(e))

    # Parse expand columns
    expand_columns: dict[str, int] | None = None
    if args.expand_columns:
        expand_columns = {}
        for spec in args.expand_columns:
            if ":" not in spec:
                parser.error(f"Invalid expand-columns format: {spec}. Expected COL:SIZE, e.g., 'AD:2'")
            col, size_str = spec.split(":", 1)
            try:
                size = int(size_str)
            except ValueError:
                parser.error(f"Invalid size in expand-columns: {spec}. Size must be an integer.")
            expand_columns[col] = size

    log_level = logging.DEBUG if args.verbose else logging.INFO
    _configure_logging(log_level, check_worker_cache=False)

    if args.input is None:
        if args.list_mode != "explode" or expand_columns:
            parser.error("--filtered-shards/--filtered-shards-list support --list-mode explode only")
        shards = args.filtered_shards or _read_lines_file(args.filtered_shards_list)
        merge_filtered_shards(
            shards,
            args.output,
            chunk_bp=args.chunk_bp,
            read_filters_json=args.read_filters_json,
            read_filter_json_key=args.read_filter_json_key,
            # given -> must match what the shards were filtered with; omitted -> taken from the shards
            drop_info=None if args.drop_info is None else set(args.drop_info),
            drop_format=None if args.drop_format is None else set(args.drop_format),
            downsample_reads=args.downsample_reads,
            downsample_seed=args.downsample_seed,
            indel_snv_balance_fraction=args.indel_snv_balance_fraction,
            duplex_oversample_priority=duplex_oversample_priority,
            duplex_group_min_fraction=args.duplex_group_min_fraction,
            per_class_counts_json=args.per_class_counts_json,
            hmer_multi_alt_min_share=args.hmer_multi_alt_min_share,
            per_class_counts_regions=args.per_class_counts_regions,
        )
        return

    vcf_to_parquet(
        vcf=args.input,
        out=args.output,
        drop_info=set(args.drop_info or []),
        drop_format=set(DEFAULT_DROP_FORMAT if args.drop_format is None else args.drop_format),
        chunk_bp=args.chunk_bp,
        jobs=args.jobs,
        list_mode=args.list_mode,
        log_level=log_level,
        expand_columns=expand_columns,
        read_filters_json=args.read_filters_json,
        read_filter_json_key=args.read_filter_json_key,
        downsample_reads=args.downsample_reads,
        downsample_seed=args.downsample_seed,
        indel_snv_balance_fraction=args.indel_snv_balance_fraction,
        duplex_oversample_priority=duplex_oversample_priority,
        duplex_group_min_fraction=args.duplex_group_min_fraction,
        per_class_counts_json=args.per_class_counts_json,
        hmer_multi_alt_min_share=args.hmer_multi_alt_min_share,
        per_class_counts_regions=args.per_class_counts_regions,
    )


if __name__ == "__main__":
    main()
