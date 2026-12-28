from enum import Enum

import polars as pl
from ugbio_core.consts import (
    ALT,
    CHROM,
    FILTER,
    POS,
    QUAL,
    REF,
)


class FeatureMapFields(Enum):
    CHROM = CHROM.upper()
    POS = POS.upper()
    REF = REF.upper()
    ALT = ALT.upper()
    QUAL = QUAL.upper()
    FILTER = FILTER.upper()
    ID = "ID"
    XGB_PROBA = "XGB_PROBA"
    SAMPLE = "SAMPLE"
    X_ALT = "X_ALT"
    X_PREV1 = "X_PREV1"
    X_PREV2 = "X_PREV2"
    X_PREV3 = "X_PREV3"
    X_NEXT1 = "X_NEXT1"
    X_NEXT2 = "X_NEXT2"
    X_NEXT3 = "X_NEXT3"
    MQUAL = "MQUAL"
    SNVQ = "SNVQ"
    X_HMER_REF = "X_HMER_REF"
    X_HMER_ALT = "X_HMER_ALT"
    X_INDEL_CLASS = "X_INDEL_CLASS"
    X_INDEL_SEQ = "X_INDEL_SEQ"
    READ_COUNT = "X_READ_COUNT"
    FILTERED_COUNT = "X_FILTERED_COUNT"
    ST = "st"
    ET = "et"
    EDIST = "EDIST"
    HAMDIST = "HAMDIST"
    HAMDIST_FILT = "HAMDIST_FILT"
    INDEX = "INDEX"  # position in read
    RL = "RL"  # read length
    DP = "DP"  # depth
    BCSQ = "BCSQ"  # base calling quality
    REV = "REV"  # is reverse strand
    FILT = "FILT"  # is reads in this position pass filters
    DUP = "DUP"  # is duplicate read
    ADJ_REF_DIFF = "ADJ_REF_DIFF"  # difference to reference base
    DP_FILT = "DP_FILT"  # depth of reads that pass filters
    RADJ_REF_D = "RADJ_REF_D"  # mean ADJ_REF_DIFF of reads that pass filters
    RAW_VAF = "RAW_VAF"  # raw variant allele frequency
    VAF = "VAF"  # variant allele frequency after filtering
    DP_MAPQ60 = "DP_MAPQ60"  # depth of reads with mapq>=60
    MAPQ = "MAPQ"  # mapping quality of reads supporting the variant
    SCST = "SCST"  # soft clip start
    SCED = "SCED"  # soft clip end
    AD = "AD"  # allelic depths
    GT = "GT"


class FeatureMapFilters(Enum):
    LOW_QUAL = "LowQual"
    SINGLE_READ = "SingleRead"
    PASS = "PASS"  # noqa: S105
    PRE_FILTERED = "PreFiltered"


# ---------------------------------------------------------------------------
# Recalibration cells: variant class x homopolymer run-length bin
# ---------------------------------------------------------------------------
# SNVQ recalibration builds one MQUAL->SNVQ table per "cell". SNV and non-hmer indels are one cell each; hmer
# indels are split by the length of the reference homopolymer run the indel changes (X_HMER_RUN — NOT X_HMER_REF,
# which is measured at the VCF anchor base). The same cell key is used by data prep (raw counts, sampling weights),
# recalibration (tables + prefactors) and inference (table lookup), so it lives here.
CELL_SNV = "snv"
CELL_HMER_INDEL = "hmer_indel"
CELL_NON_HMER_INDEL = "non_hmer_indel"
CELL_MNV = "mnv"  # multi-nucleotide variant (snvfind --mnv: X_IC == "mnv", X_IL = k substituted bases)
CELL_SEP = "|"
# (label, min_run, max_run) inclusive; run 0 (an insertion creating a new run) is folded into L1.
HMER_RUN_BINS = (("L1", 0, 1), ("L2", 2, 2), ("L3-4", 3, 4), ("L5-6", 5, 6), ("L7-9", 7, 9), ("L10+", 10, None))


def hmer_bin_cell(bin_label: str) -> str:
    """Cell key of an hmer run-length bin, e.g. ``hmer_indel|L3-4``."""
    return f"{CELL_HMER_INDEL}{CELL_SEP}{bin_label}"


def nearest_bin_cell(cell: str, available) -> str | None:
    """Nearest hmer run-length bin cell (in ``HMER_RUN_BINS`` order) that is in ``available``, else None.

    For a bin without its own recalibration table (too sparse at training) the closest run-length bin is a better
    stand-in than the pooled class table, whose count-limited ceiling can sit far above a long-run bin's (e.g.
    L10+ falling back to a pooled 78 while L7-9 tops at 55). Ties go to the shorter-run bin. Returns ``cell`` itself
    when it is available, and None for non-bin cells or when no bin is available.
    """
    labels = [label for label, _, _ in HMER_RUN_BINS]
    prefix = f"{CELL_HMER_INDEL}{CELL_SEP}"
    if not cell.startswith(prefix) or cell[len(prefix) :] not in labels:
        return None
    i = labels.index(cell[len(prefix) :])
    for d in range(len(labels)):
        for j in (i - d, i + d):
            if 0 <= j < len(labels) and hmer_bin_cell(labels[j]) in available:
                return hmer_bin_cell(labels[j])
    return None


def is_indel_expr(columns: list[str] | set[str]) -> pl.Expr:
    """Null-safe indel predicate: ``X_IC`` in {ins, del}, case-insensitive. False for every row without ``X_IC``.

    The ONE class predicate shared by data prep (raw per-class counts, indel/SNV balance, duplex strata,
    sampling weights) and :func:`cell_key_expr` (mirrored in pandas by srsnv_report.compute_variant_type_column),
    so a row is never counted in one class and keyed / sampled in another.
    """
    if "X_IC" not in set(columns):
        return pl.lit(value=False)
    return pl.col("X_IC").cast(pl.Utf8).str.to_lowercase().is_in(["ins", "del"]).fill_null(value=False)


def is_mnv_expr(columns: list[str] | set[str]) -> pl.Expr:
    """Null-safe MNV predicate (snvfind ``--mnv``): ``X_IC == mnv``, case-insensitive. False without ``X_IC``.

    MNV rows are neither indels (:func:`is_indel_expr`) nor SNVs; they form their own recalibration cell.
    """
    if "X_IC" not in set(columns):
        return pl.lit(value=False)
    return (pl.col("X_IC").cast(pl.Utf8).str.to_lowercase() == "mnv").fill_null(value=False)


def is_non_hmer_indel_expr(columns: list[str] | set[str]) -> pl.Expr:
    """Non-hmer indel: an indel (:func:`is_indel_expr`) with ``X_INDEL_CLASS == non_hmer`` (case-insensitive)."""
    if "X_INDEL_CLASS" not in set(columns):
        return pl.lit(value=False)
    is_nh = pl.col("X_INDEL_CLASS").cast(pl.Utf8).str.to_lowercase() == "non_hmer"
    return is_indel_expr(columns) & is_nh.fill_null(value=False)


def is_hmer_indel_expr(columns: list[str] | set[str]) -> pl.Expr:
    """hmer indel: any indel that is not non-hmer (a missing / null ``X_INDEL_CLASS`` counts as hmer)."""
    return is_indel_expr(columns) & ~is_non_hmer_indel_expr(columns)


def cell_key_expr(columns: list[str] | set[str], *, with_bins: bool = True) -> pl.Expr:
    """Polars expression giving each featuremap row its recalibration cell key.

    Class predicate (:func:`is_indel_expr` / :func:`is_non_hmer_indel_expr`, mirrors
    srsnv_report.compute_variant_type_column): indel iff ``X_IC`` in {ins, del}; non-hmer iff
    ``X_INDEL_CLASS == non_hmer``; other indels are hmer (missing X_INDEL_CLASS -> hmer); MNV iff
    ``X_IC == mnv`` (:func:`is_mnv_expr`); else SNV. Case-insensitive.
    With ``with_bins`` and an ``X_HMER_RUN`` column, hmer indels get ``hmer_indel|<bin>``.
    """
    columns = set(columns)
    if "X_IC" not in columns:
        return pl.lit(CELL_SNV)
    is_indel = is_indel_expr(columns)
    is_nh = is_non_hmer_indel_expr(columns)
    hmer = pl.lit(CELL_HMER_INDEL)
    if with_bins and "X_HMER_RUN" in columns:
        run = pl.col("X_HMER_RUN").cast(pl.Int64, strict=False).fill_null(0)
        expr = None
        for label, lo, hi in reversed(HMER_RUN_BINS):
            cond = (run >= lo) & (run <= hi) if hi is not None else run >= lo
            expr = (
                (pl.when(cond).then(pl.lit(hmer_bin_cell(label))))
                if expr is None
                else expr.when(cond).then(pl.lit(hmer_bin_cell(label)))
            )
        hmer = expr.otherwise(pl.lit(hmer_bin_cell(HMER_RUN_BINS[0][0])))
    return (
        pl.when(is_nh)
        .then(pl.lit(CELL_NON_HMER_INDEL))
        .when(is_indel)
        .then(hmer)
        .when(is_mnv_expr(columns))
        .then(pl.lit(CELL_MNV))
        .otherwise(pl.lit(CELL_SNV))
    )
