import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from os.path import join as pjoin
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from ugbio_core.consts import FileExtension
from ugbio_core.logger import logger

import ugbio_mrd.mrd_utils as mrd
from ugbio_mrd.mrd_detection import DEFAULT_ALPHA, DEFAULT_CI_LEVEL, DEFAULT_LOD_FPR, run_detection_analysis
from ugbio_mrd.mrd_report_renderer import render_analysis_report, render_qc_report

RESULTS_HTML_REPORT = ".mrd_analysis_report.html"
QC_HTML_REPORT = ".mrd_qc_report.html"
MATCHED_FINAL_SIGNATURE_VCF = ".matched_signature.final.vcf.gz"
BASE_PATH = Path(__file__).parent  # should be: src/mrd/ugbio_mrd

# Default thresholds for optional locus filters.
# Both filters are enabled by default when using the CLI.
# Pass None explicitly via MrdReportInputs to disable programmatically.
DEFAULT_THRESH_NOISE_LQ_READS: float | None = None
DEFAULT_THRESH_MULTI_READ_PVALUE: float = 0.01
# A signature (matched or control) is exempt from the multi-read filter when its own VAF exceeds this
# AND at least DEFAULT_MULTI_READ_SKIP_MIN_SUPPORTED_FRACTION of its loci have support: at high TF real
# tumour support is far more variable than Poisson and the filter strips true signal, while germline
# loci would have to make up that fraction of the signature to open the gate on their own.
DEFAULT_MULTI_READ_SKIP_MIN_VAF: float = 1e-3
DEFAULT_MULTI_READ_SKIP_MIN_SUPPORTED_FRACTION: float = 0.01
DEFAULT_READ_FILTER_QUERY: str = "filt>0 and snvq>60 and mapq>=60"
DEFAULT_LOD_RECALL: float = 0.95


@dataclass
class MrdReportInputs:
    """Inputs to generate a MRD report"""

    intersected_featuremaps_parquet: list[str]
    matched_signature_vcf: str
    control_signatures_vcf_files: list[str]
    coverage_bed: str
    output_dir: str
    output_basename: str
    featuremap_file: str
    srsnv_metadata_json: str
    db_control_signatures_vcf_files: list[str] = None
    tumor_sample: str = None
    signature_filter_query: str = None
    read_filter_query: str = None
    alpha: float = DEFAULT_ALPHA
    lod_fpr: float = DEFAULT_LOD_FPR
    lod_recall: float = DEFAULT_LOD_RECALL
    ci_level: float = DEFAULT_CI_LEVEL
    thresh_noise_lq_reads: float | None = DEFAULT_THRESH_NOISE_LQ_READS
    thresh_multi_read_pvalue: float | None = DEFAULT_THRESH_MULTI_READ_PVALUE
    multi_read_skip_min_vaf: float | None = DEFAULT_MULTI_READ_SKIP_MIN_VAF
    multi_read_skip_min_supported_fraction: float = DEFAULT_MULTI_READ_SKIP_MIN_SUPPORTED_FRACTION
    filter_funnel_json: str = None


def _multi_read_skip_desc(
    skipped_signatures: list[dict], n_controls: int, min_vaf: float, min_frac: float
) -> tuple[bool, str]:
    """Return ``(matched_skipped, note)`` describing signatures exempted by the high-TF rule.

    The note is empty only when no signature (matched or control) met the rule.
    """
    matched = [s for s in skipped_signatures if s["signature_type"] == "matched"]
    n_ctrl_skipped = len(skipped_signatures) - len(matched)
    if not matched and not n_ctrl_skipped:
        return False, ""
    rule = f"VAF > {min_vaf:.0e} and ≥ {min_frac:.1%} of loci supported"
    if matched:
        note = (
            f"Not applied to matched signature (high TF): VAF {matched[0]['ctdna_vaf']:.2e} > {min_vaf:.0e} "
            f"with {matched[0]['supported_fraction']:.1%} of loci supported ≥ {min_frac:.1%}. "
            f"The same rule is evaluated for each control signature: {n_ctrl_skipped} of {n_controls} met it"
        )
    else:
        note = (
            f"Matched signature filtered normally (high-TF rule not met). The rule ({rule}) exempted "
            f"{n_ctrl_skipped} of {n_controls} control signatures from the filter"
        )
    return bool(matched), note


def _load_wdl_funnel(filter_funnel_json_path: str | None) -> tuple[list[dict], dict]:
    """Load WDL-level signature funnel entries and step descriptions from JSON.

    Handles two formats:
    * WDL intermediate (``signatures`` key): per-signature raw counts produced by
      the ``CollectFilterFunnel`` task — the canonical input when running in the WDL.
    * Report output (``signature_funnel`` key): pre-aggregated funnel rows written by
      a previous ``generate_mrd_report`` run.  Only the 5 WDL-level step names are
      extracted so locally-recomputed Python steps are not duplicated.

    Returns
    -------
    tuple[list[dict], dict]
        ``(signatures, descriptions)`` where ``descriptions`` maps a funnel step
        name to its description string (empty when not provided by the WDL).
    """
    if not filter_funnel_json_path or not Path(filter_funnel_json_path).exists():
        return [], {}
    with open(filter_funnel_json_path) as f:
        data = json.load(f)

    # Report-output format (local / presentation use)
    if "signature_funnel" in data and "signatures" not in data:
        # Re-encode as the raw-count format _wdl_signature_filter_steps expects
        step_to_key = {
            "All candidate signature variants (including filtered calls)": "input",
            "After bcftools extra args": "after_bcftools_extra_args",
            "After include regions": "after_include_regions",
            "After exclude regions": "after_exclude_regions",
            "After exact alt allele filter": "after_exact_alt_allele_filter",
        }
        merged: dict = {}
        descriptions: dict = {}
        for s in data["signature_funnel"]:
            step = s.get("step", "")
            key = step_to_key.get(step)
            if key:
                merged[key] = merged.get(key, 0) + s.get("count", 0)
                # Map JSON step name to new display name (without "After")
                display = (
                    step.replace("After bcftools extra args", "bcftools extra args")
                    .replace("After include regions", "include regions")
                    .replace("After exclude regions", "exclude regions")
                    .replace("After exact alt allele filter", "exact alt allele filter")
                )
                if s.get("desc"):
                    descriptions[display] = s["desc"]
        fake_sig = {k: merged.get(k, 0) for k in step_to_key.values()}
        return [fake_sig] if any(fake_sig.values()) else [], descriptions

    return data.get("signatures", []), data.get("descriptions", {})


# Fallback descriptions rendered as a second line under each WDL-level funnel step
# when the funnel JSON does not carry a "descriptions" entry for that step (the WDL
# populates these from bcftools_extra_args and the include/exclude/exact-alt region
# basenames; these defaults reflect the standard MRDFeatureMap configuration).
_WDL_STEP_DESCRIPTIONS = {
    "All candidate signature variants (including filtered calls)": "unfiltered signature",
    "bcftools extra args": "\"-f PASS --type snps -m2 -M2 -i 'QUAL>10'\"",
    "include regions": "ug_hcr (UG High Confidence Region)",
    "exclude regions": "UG_MRD_blacklist_v0",
    "exact alt allele filter": "dbSNP, GNOMAD_AF_over_1e-3, PON_version1",
}


def _wdl_signature_filter_steps(sigs: list[dict]) -> list[dict]:
    """Aggregate WDL signature filtering counts into funnel rows."""
    funnel = []
    if not sigs:
        return funnel
    totals = {
        "input": sum(s.get("input", 0) for s in sigs),
        "bcftools": sum(s.get("after_bcftools_extra_args", s.get("input", 0)) for s in sigs),
        "include": sum(s.get("after_include_regions", 0) for s in sigs),
        "exclude": sum(s.get("after_exclude_regions", 0) for s in sigs),
        "exact_alt": sum(s.get("after_exact_alt_allele_filter", s.get("after_exclude_regions", 0)) for s in sigs),
    }
    funnel.append({"step": "All candidate signature variants (including filtered calls)", "count": totals["input"]})
    if totals["bcftools"] != totals["input"]:
        funnel.append({"step": "bcftools extra args", "count": totals["bcftools"]})
    if totals["include"] != totals["bcftools"]:
        funnel.append({"step": "include regions", "count": totals["include"]})
    if totals["exclude"] != totals["include"]:
        funnel.append({"step": "exclude regions", "count": totals["exclude"]})
    if totals["exact_alt"] != totals["exclude"]:
        funnel.append({"step": "exact alt allele filter", "count": totals["exact_alt"]})
    return funnel


def _matched_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Return the matched-signature subset of a features/signatures dataframe (or df itself)."""
    if "signature_type" in df.columns:
        return df[df["signature_type"] == "matched"]
    return df


def _write_final_matched_signature(
    mrd_report_inputs: "MrdReportInputs",
    df_final_matched: pd.DataFrame,
    filters: tuple[tuple[str, str], ...],
) -> Path | None:
    """
    Write the matched signature restricted to the records used for detection.

    This is an optional output: any failure is logged as a warning and None is returned,
    so that it never aborts the MRD report. Any output from a previous run, or partial output
    from a failed write, is removed so that a stale VCF is never mistaken for this run's signature.
    """
    final_matched_vcf = Path(mrd_report_inputs.output_dir) / (
        mrd_report_inputs.output_basename + MATCHED_FINAL_SIGNATURE_VCF
    )
    output_files = (final_matched_vcf, Path(f"{final_matched_vcf}.tbi"))
    for f in output_files:
        f.unlink(missing_ok=True)
    try:
        n_final = mrd.write_filtered_signature_vcf(
            mrd_report_inputs.matched_signature_vcf,
            df_final_matched,
            str(final_matched_vcf),
            filters_description="; ".join(f"{name}: {desc}" for name, desc in filters if desc),
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not write final matched signature VCF {final_matched_vcf}: {e}")
        for f in output_files:
            f.unlink(missing_ok=True)
        return None
    logger.info(f"Final matched signature ({n_final} records) saved to {final_matched_vcf}")
    return final_matched_vcf


def _n_loci(df: pd.DataFrame) -> int:
    """Count distinct signature loci (``chrom``/``pos``) in a per-read features dataframe."""
    if df.empty:
        return 0
    return int(df.reset_index().groupby(["chrom", "pos"]).ngroups)


def _reads_in_signature_loci(df_features_filt: pd.DataFrame, df_signatures_filt: pd.DataFrame) -> pd.DataFrame:
    """
    Restrict feature reads to loci present in the filtered signature set.

    Mirrors the inner join in ``get_tf_from_filtered_data`` ("retain only loci that
    are in the signature df"), so the count matches the detection's supporting-reads
    denominator: reads at loci dropped by the signature filter are excluded.
    """
    locus_in_signature = (
        df_signatures_filt.groupby(level=["chrom", "pos"]).size().astype(bool).rename("locus_in_signature")
    )
    return (
        df_features_filt.join(locus_in_signature, how="inner")
        .dropna(subset=["locus_in_signature"])
        .query("locus_in_signature")
        .drop(columns=["locus_in_signature"])
    )


def _compute_funnel_percentages(funnel: list[dict], base: float) -> None:
    """
    Fill ``pct_funnel``/``pct_pass`` on each funnel row in place.

    ``pct_funnel`` is relative to ``base``; ``pct_pass`` is relative to the previous
    row. The first row is the funnel baseline, so its percentages are ``None``.
    """
    for i, row in enumerate(funnel):
        if i == 0:
            row["pct_funnel"] = None
            row["pct_pass"] = None
            continue
        row["pct_funnel"] = (row["count"] / base * 100) if base else 0.0
        prev = funnel[i - 1]["count"]
        row["pct_pass"] = (row["count"] / prev * 100) if prev > 0 else 0.0


def _build_filter_funnel(
    filter_funnel_json_path: str | None,
    df_features: pd.DataFrame,
    df_features_filt: pd.DataFrame,
    df_signatures_filt: pd.DataFrame,
    *,
    read_filter_query: str,
    signature_filter_query: str,
    thresh_noise_lq_reads: float | None = None,
    thresh_multi_read_pvalue: float | None = None,
    locus_filter_descs: dict[str, str] | None = None,
    multi_read_skipped: bool = False,
) -> list[dict]:
    """
    Build the signature filter funnel (variant / loci perspective).

    Structure:
      [WDL pre-processing steps]
      After coverage filter          — signature loci after VCF-level filters
      After LQ-reads locus filter    — subtract loci removed by LQ-read filter
      After multi-read locus filter  — subtract loci removed by Poisson filter
                                       → labelled "final signature"
      Loci supported by cfDNA reads  — final-signature loci with ≥1 raw read
      After read filters             — final-signature loci with ≥1 passing read

    Returns a list of dicts with keys: step, count, desc, pct_funnel, pct_pass.
    ``pct_funnel``/``pct_pass`` are ``None`` for the first row (the funnel baseline).
    """
    locus_filter_descs = locus_filter_descs or {}
    sigs, wdl_step_descriptions = _load_wdl_funnel(filter_funnel_json_path)
    funnel = _wdl_signature_filter_steps(sigs)

    matched_sigs_filt = _matched_subset(df_signatures_filt)
    sig_size = len(matched_sigs_filt)
    noise_active = thresh_noise_lq_reads is not None and "locus_filter_noise" in df_features.columns
    multi_read_active = thresh_multi_read_pvalue is not None

    # ── Loci-level funnel ──────────────────────────────────────────────────────
    funnel.append(
        {
            "step": "Coverage filter",
            "count": sig_size,
            "desc": signature_filter_query,
        }
    )

    # Pre-compute matched intersection data at each loci filter stage.
    df_after_rf = _matched_subset(_reads_in_signature_loci(df_features.query(read_filter_query), matched_sigs_filt))
    df_final = _matched_subset(_reads_in_signature_loci(df_features_filt, matched_sigs_filt))

    lq_excl_idx = df_after_rf.index.unique()[:0]  # empty MultiIndex
    mr_excl_idx = df_after_rf.index.unique()[:0]
    lq_removed = 0
    mr_removed = 0

    if noise_active:
        df_excl_noise = df_after_rf[df_after_rf["locus_filter_noise"]]
        df_kept_noise = df_after_rf[~df_after_rf["locus_filter_noise"]]
        lq_excl_idx = df_excl_noise.index.unique()
        lq_removed = len(lq_excl_idx)
        funnel.append(
            {
                "step": "LQ-reads locus filter",
                "count": sig_size - lq_removed,
                "desc": locus_filter_descs.get("low_quality_read", ""),
            }
        )
        prev_matched = df_kept_noise
    else:
        prev_matched = df_after_rf

    if multi_read_active:
        mr_excl_idx = prev_matched.index.unique().difference(df_final.index.unique())
        mr_removed = len(mr_excl_idx)
        funnel.append(
            {
                "step": (
                    "Multi-read locus filter — NOT APPLIED to matched (final signature)"
                    if multi_read_skipped
                    else "Multi-read locus filter (final signature)"
                ),
                "count": sig_size - lq_removed - mr_removed,
                "desc": locus_filter_descs.get("multi_read_locus", ""),
            }
        )

    # Mark the last loci-filter step as "final signature" when no LQ/multi-read
    # filter is active (the coverage filter itself is the final signature).
    if not noise_active and not multi_read_active:
        funnel[-1]["step"] = funnel[-1]["step"] + " (final signature)"
    elif noise_active and not multi_read_active:
        funnel[-1]["step"] = funnel[-1]["step"] + " (final signature)"

    # Attach WDL-level step descriptions. Prefer those written into the funnel JSON
    # by the WDL (from bcftools_extra_args and include/exclude/exact-alt region
    # basenames); fall back to the standard defaults when absent.
    for row in funnel:
        desc = wdl_step_descriptions.get(row["step"]) or _WDL_STEP_DESCRIPTIONS.get(row["step"], "")
        row.setdefault("desc", desc)

    # Compute percentages. pct_funnel is relative to the "after bcftools extra args"
    # count when WDL counts are present, otherwise the first row.
    base = sum(s.get("after_bcftools_extra_args", s.get("input", 0)) for s in sigs) if sigs else 0
    if not base:
        base = funnel[0]["count"] if funnel and funnel[0]["count"] > 0 else 0
    _compute_funnel_percentages(funnel, base)

    return funnel


def _build_read_funnel(
    df_features: pd.DataFrame,
    df_features_filt: pd.DataFrame,
    df_signatures_filt: pd.DataFrame,
    *,
    read_filter_query: str,
    df_tf_filt: pd.DataFrame | None = None,
    thresh_noise_lq_reads: float | None = None,  # noqa: ARG001 (kept for API compat)
    thresh_multi_read_pvalue: float | None = None,  # noqa: ARG001
    locus_filter_descs: dict[str, str] | None = None,  # noqa: ARG001
) -> list[dict]:
    """
    Build the read filter funnel (plasma read perspective, final-signature loci).

    Three steps, each with ``count`` (reads) and ``loci_count``:
      0. Final signature — corrected coverage (estimated total reads), final sig size
      1. In featuremap intersection — all raw reads at signature loci
      2. After read filters — reads passing quality filter (matches detection.matched_supporting_reads)

    ``pct_funnel`` / ``pct_pass`` are relative to the corrected-coverage count (row 0).
    """
    matched_sigs_filt = _matched_subset(df_signatures_filt)

    # Row 0: final signature — corrected coverage as estimated total reads
    funnel: list[dict] = []
    if df_tf_filt is not None:
        try:
            matched_tf = df_tf_filt.loc["matched"]
            corr_cov = int(
                matched_tf["coverage"].sum() if isinstance(matched_tf, pd.DataFrame) else matched_tf["coverage"]
            )
            n_loci_final = int(
                matched_tf["n_loci"].sum() if isinstance(matched_tf, pd.DataFrame) else matched_tf["n_loci"]
            )
            funnel.append(
                {
                    "step": "Reads covering signature",
                    "count": corr_cov,
                    "loci_count": n_loci_final,
                    "desc": "Total reads covering final-signature loci (sum of depth from coverage BED)",
                }
            )
        except (KeyError, Exception):  # noqa: BLE001
            logger.debug("Could not extract coverage/n_loci from df_tf_filt for read funnel baseline")

    # Row 1: all reads at signature loci in the intersection parquet (before read filter)
    df_intersection = _matched_subset(_reads_in_signature_loci(df_features, matched_sigs_filt))
    funnel.append(
        {
            "step": "Reads matching signature (contain variant)",
            "count": len(df_intersection),
            "loci_count": _n_loci(df_intersection),
            "desc": "All reads at signature loci in the intersection parquet (no quality filter)",
        }
    )

    # Row 2: reads passing quality filter at signature loci
    # Joining df_features_filt with matched_sigs_filt gives the same count as
    # detection.matched_supporting_reads (both restrict to loci in df_signatures_filt).
    df_after_rf = _matched_subset(_reads_in_signature_loci(df_features_filt, matched_sigs_filt))
    funnel.append(
        {
            "step": "Read filters",
            "count": len(df_after_rf),
            "loci_count": _n_loci(df_after_rf),
            "desc": read_filter_query,
        }
    )

    base = funnel[0]["count"] if funnel and funnel[0]["count"] > 0 else 0
    _compute_funnel_percentages(funnel, base)
    # Loci-based percentages
    base_loci = funnel[0]["loci_count"] if funnel else 0
    for i, row in enumerate(funnel):
        if i == 0:
            row["pct_funnel_loci"] = None
            row["pct_pass_loci"] = None
        else:
            row["pct_funnel_loci"] = (row["loci_count"] / base_loci * 100) if base_loci else 0.0
            prev_loci = funnel[i - 1]["loci_count"]
            row["pct_pass_loci"] = (row["loci_count"] / prev_loci * 100) if prev_loci > 0 else 0.0
    return funnel


def generate_mrd_report(mrd_report_inputs: MrdReportInputs) -> tuple[Path, Path]:  # noqa: PLR0915, PLR0912, C901
    """
    Generate both the MRD analysis report (Jinja2 HTML) and the MRD QC report (Jinja2 HTML).

    Returns
    -------
    tuple[Path, Path]
        Paths to the analysis HTML report and the QC HTML report.
    """
    signatures_path, intersection_path = prepare_data_from_mrd_pipeline(mrd_report_inputs)

    results_html_path = Path(mrd_report_inputs.output_dir) / (mrd_report_inputs.output_basename + RESULTS_HTML_REPORT)
    qc_html_path = Path(mrd_report_inputs.output_dir) / (mrd_report_inputs.output_basename + QC_HTML_REPORT)

    # ── Analysis report: compute in Python, render via Jinja2 ──
    logger.info(f"Generating MRD analysis report (Jinja2). {results_html_path=}")

    signature_filter_query = (
        mrd_report_inputs.signature_filter_query or "(norm_coverage <= 2.5) and (norm_coverage >= 0.6)"
    )
    read_filter_query = mrd_report_inputs.read_filter_query or DEFAULT_READ_FILTER_QUERY

    # Normalise optional filter thresholds: 1.0 (noise) and None are both "disabled".
    # Centralise here so applied_filters and QC section both see the canonical value.
    thresh_noise_lq_reads = mrd_report_inputs.thresh_noise_lq_reads
    if thresh_noise_lq_reads is not None and thresh_noise_lq_reads >= 1.0:
        thresh_noise_lq_reads = None

    # 1. Load data
    df_features, df_features_filt, filtering_ratio, excluded_per_sig = mrd.read_and_filter_features_parquet(
        intersection_path,
        read_filter_query,
        thresh_noise_lq_reads=thresh_noise_lq_reads,
    )
    df_signatures, df_signatures_filt = mrd.read_and_filter_signatures_parquet(
        signatures_path, signature_filter_query, filtering_ratio
    )
    snvq_recall, filt_ratio, _ = mrd.calc_tumor_fraction_denominator_ratio(
        mrd_report_inputs.featuremap_file, mrd_report_inputs.srsnv_metadata_json, read_filter_query
    )

    # Fraction of matched-signature reads (before any read filter) with SNVQ == 0. When this is
    # (near) 1.0, the snvq>threshold read filter starves for a data-quality reason (SRSNV scoring
    # failure) rather than a genuine absence of ctDNA signal — run_detection_analysis uses this to
    # force the call to Indeterminate instead of misreporting "Not Detected".
    _matched_all_reads = (
        df_features[df_features["signature_type"] == "matched"]
        if "signature_type" in df_features.columns
        else df_features.iloc[0:0]
    )
    matched_snvq_zero_fraction = (
        float((_matched_all_reads["snvq"] == 0).mean())
        if len(_matched_all_reads) > 0 and "snvq" in _matched_all_reads.columns
        else None
    )
    # Pre-compute snvq_recall for the No-SNVQ-Filter secondary analysis.
    # More reads pass without the SNVQ threshold, so the corrected coverage is larger.
    _no_snvq_q_pre = " and ".join(
        p.strip() for p in re.split(r"\s+and\s+", read_filter_query, flags=re.IGNORECASE) if "snvq" not in p.lower()
    )
    if _no_snvq_q_pre and _no_snvq_q_pre != read_filter_query:
        try:
            snvq_recall_no_snvq, _, _ = mrd.calc_tumor_fraction_denominator_ratio(
                mrd_report_inputs.featuremap_file, mrd_report_inputs.srsnv_metadata_json, _no_snvq_q_pre
            )
        except Exception:  # noqa: BLE001
            snvq_recall_no_snvq = snvq_recall
    else:
        snvq_recall_no_snvq = snvq_recall
    # Track excluded loci per-signature (noise + multi-read) for precise coverage correction.
    # Using a dict[signature_name → (chrom,pos) index] avoids over-correcting coverage for
    # other signatures at the same position when only one was filtered.

    # 1.5. Multi-read locus filter: remove matched loci with unexpectedly many HQ reads
    # (e.g. germline / mosaic variants).
    detection_pre_multi_read = None
    df_tf_pre_multi_read = None
    df_supporting_pre_multi = None
    thresh_multi_read_pvalue = mrd_report_inputs.thresh_multi_read_pvalue
    multi_read_excluded_per_type = None
    multi_read_skipped = False
    multi_read_skipped_desc = ""
    if thresh_multi_read_pvalue is not None:
        # Compute initial TF for QC baseline.
        df_tf_pre_multi_read, df_supporting_pre_multi = mrd.get_tf_from_filtered_data(
            df_features_filt,
            df_signatures_filt,
            plot_results=False,
            title="Filtered reads (before multi-read filter)",
            snvq_recall=snvq_recall,
            excluded_loci=excluded_per_sig,
        )
        detection_pre_multi_read = run_detection_analysis(
            df_tf=df_tf_pre_multi_read,
            df_signatures_filt=df_signatures_filt,
            alpha=mrd_report_inputs.alpha,
            lod_fpr=mrd_report_inputs.lod_fpr,
            lod_recall=mrd_report_inputs.lod_recall,
            df_supporting_reads_per_locus=df_supporting_pre_multi,
            matched_snvq_zero_fraction=matched_snvq_zero_fraction,
            ci_level=mrd_report_inputs.ci_level,
            snvq_recall=snvq_recall,
        )
        logger.info("Multi-read filter: Bonferroni p-value threshold=%.4f", thresh_multi_read_pvalue)
    _multi_read_skip_kwargs = {
        "skip_min_vaf": mrd_report_inputs.multi_read_skip_min_vaf,
        "skip_min_supported_fraction": mrd_report_inputs.multi_read_skip_min_supported_fraction,
    }
    if thresh_multi_read_pvalue is not None:
        df_features_before_multi = df_features_filt
        _excluded_per_sig_noise = dict(excluded_per_sig) if excluded_per_sig else {}

        # Iterative filter: re-estimate TF after each round until convergence.
        # Germline/mosaic loci inflate the TF estimate; removing them lowers λ and
        # may expose additional outliers hidden under the inflated rate.
        _iter = 0
        multi_read_info: dict = {}
        while True:
            _iter += 1
            df_tf_iter, _ = mrd.get_tf_from_filtered_data(
                df_features_filt,
                df_signatures_filt,
                plot_results=False,
                title=f"Filtered reads (multi-read filter iteration {_iter})",
                snvq_recall=snvq_recall,
                excluded_loci=excluded_per_sig,
            )
            df_features_filt_new, multi_read_info = mrd.apply_multi_read_locus_filter(
                df_features_filt,
                df_tf_iter,
                df_signatures_filt,
                thresh_multi_read_pvalue,
                excluded_loci=excluded_per_sig,
                **_multi_read_skip_kwargs,
            )
            if len(df_features_filt_new) == len(df_features_filt):
                logger.info("apply_multi_read_locus_filter: converged after %d iteration(s)", _iter)
                break
            df_features_filt = df_features_filt_new
            # Recompute excluded_per_sig = noise-filter exclusions + all multi-read exclusions so far
            excluded_per_sig = {k: v.copy() for k, v in _excluded_per_sig_noise.items()}
            for _sig_name in df_features_before_multi["signature"].unique():
                _before_idx = df_features_before_multi[
                    df_features_before_multi["signature"] == _sig_name
                ].index.unique()
                _after_idx = df_features_filt[df_features_filt["signature"] == _sig_name].index.unique()
                _excl = _before_idx.difference(_after_idx)
                if len(_excl) > 0:
                    if _sig_name in excluded_per_sig:
                        excluded_per_sig[_sig_name] = excluded_per_sig[_sig_name].union(_excl)
                    else:
                        excluded_per_sig[_sig_name] = _excl

        # Per-type multi-read excluded loci (for the LQ-fraction histogram) — full set
        multi_read_excluded_per_type = {}
        for _sig_type in ("matched", "control", "db_control"):
            _before_idx = df_features_before_multi[
                df_features_before_multi["signature_type"] == _sig_type
            ].index.unique()
            _after_idx = df_features_filt[df_features_filt["signature_type"] == _sig_type].index.unique()
            _excl = _before_idx.difference(_after_idx)
            if len(_excl) > 0:
                multi_read_excluded_per_type[_sig_type] = _excl

        multi_read_skipped, multi_read_skipped_desc = _multi_read_skip_desc(
            multi_read_info.get("skipped_signatures", []),
            n_controls=int((df_tf_pre_multi_read.index.get_level_values("signature_type") != "matched").sum()),
            min_vaf=mrd_report_inputs.multi_read_skip_min_vaf or 0.0,
            min_frac=mrd_report_inputs.multi_read_skip_min_supported_fraction,
        )
        if multi_read_skipped_desc:
            logger.info("Multi-read filter: %s", multi_read_skipped_desc)

    df_tf_filt, df_supporting_reads_per_locus_filt = mrd.get_tf_from_filtered_data(
        df_features_filt,
        df_signatures_filt,
        plot_results=False,
        title="Filtered reads and signatures",
        snvq_recall=snvq_recall,
        excluded_loci=excluded_per_sig,
    )

    # Descriptions for the read-level locus filters, shared by the funnel table.
    low_quality_read_filter_desc = ""
    if thresh_noise_lq_reads is not None:
        low_quality_read_filter_desc = f"lq_fraction > {thresh_noise_lq_reads}"
    multi_read_locus_filter_desc = ""
    if thresh_multi_read_pvalue is not None:
        _dataset_keys = [
            ("matched", "max_reads_per_locus"),
            ("control", "max_reads_per_locus_control"),
            ("db_control", "max_reads_per_locus_db_control"),
        ]
        _max_per_locus = ", ".join(f"{ds}={multi_read_info.get(key, 1)}" for ds, key in _dataset_keys)
        multi_read_locus_filter_desc = (
            f"Poisson outlier test; Bonferroni-corrected p < {thresh_multi_read_pvalue}; "
            f"max reads/locus: {_max_per_locus}"
        )
        if multi_read_skipped_desc:
            multi_read_locus_filter_desc = f"{multi_read_skipped_desc}. {multi_read_locus_filter_desc}"

    # 2. Build filter funnels — only meaningful with a matched signature.
    #    - signature funnel (variant / loci perspective)
    #    - read funnel (plasma read perspective, matched-signature reads)
    # Without a matched signature both funnels are empty, so skip building and
    # writing the funnel JSON entirely (the WDL declares the output optional).
    matched_exists = bool(mrd_report_inputs.matched_signature_vcf)
    filter_funnel: list[dict] = []
    read_funnel: list[dict] = []
    if matched_exists:
        _locus_filter_descs = {
            "low_quality_read": low_quality_read_filter_desc,
            "multi_read_locus": multi_read_locus_filter_desc,
        }
        filter_funnel = _build_filter_funnel(
            mrd_report_inputs.filter_funnel_json,
            df_features=df_features,
            df_features_filt=df_features_filt,
            df_signatures_filt=df_signatures_filt,
            read_filter_query=read_filter_query,
            signature_filter_query=signature_filter_query,
            thresh_noise_lq_reads=thresh_noise_lq_reads,
            thresh_multi_read_pvalue=thresh_multi_read_pvalue,
            locus_filter_descs=_locus_filter_descs,
            multi_read_skipped=multi_read_skipped,
        )
        read_funnel = _build_read_funnel(
            df_features=df_features,
            df_features_filt=df_features_filt,
            df_signatures_filt=df_signatures_filt,
            read_filter_query=read_filter_query,
            df_tf_filt=df_tf_filt,
            thresh_noise_lq_reads=thresh_noise_lq_reads,
            thresh_multi_read_pvalue=thresh_multi_read_pvalue,
            locus_filter_descs=_locus_filter_descs,
        )

        # Save filter funnel JSON (both signature and read funnels)
        funnel_fname = f"{mrd_report_inputs.output_basename}.filter_funnel.json"
        filter_funnel_output_path = Path(mrd_report_inputs.output_dir) / funnel_fname
        with open(filter_funnel_output_path, "w") as f:
            json.dump({"signature_funnel": filter_funnel, "read_funnel": read_funnel}, f, indent=2)
        logger.info(f"Filter funnel saved to {filter_funnel_output_path}")
    else:
        logger.info("No matched signature — skipping filter funnel output")

    # 3. Run detection
    # When the multi-read filter is active it already applied the per-locus check,
    # so we pass None here to have run_detection_analysis skip those checks entirely.
    detection_per_locus = None if thresh_multi_read_pvalue is not None else df_supporting_reads_per_locus_filt
    detection = run_detection_analysis(
        df_tf=df_tf_filt,
        df_signatures_filt=df_signatures_filt,
        alpha=mrd_report_inputs.alpha,
        lod_fpr=mrd_report_inputs.lod_fpr,
        lod_recall=mrd_report_inputs.lod_recall,
        df_supporting_reads_per_locus=detection_per_locus,
        matched_snvq_zero_fraction=matched_snvq_zero_fraction,
        ci_level=mrd_report_inputs.ci_level,
        snvq_recall=snvq_recall,
    )

    # 5. Build applied filters (used by the QC report only; the analysis report shows
    #    these inline in the filter funnel table).
    filter_descriptions = {
        "ug_hcr": "In UG High Confidence Region",
        "giab_hcr": "In GIAB (HG001-007) High Confidence Region",
        "ug_mrd_blacklist": "Not in UG MRD Blacklist",
    }
    all_cols = list(df_signatures_filt.reset_index().columns) + list(df_signatures_filt.columns)
    applied_filters = {k: v for k, v in filter_descriptions.items() if k in all_cols}
    applied_filters["norm_coverage"] = signature_filter_query
    applied_filters["Read filter"] = read_filter_query
    if low_quality_read_filter_desc:
        applied_filters["Noisy loci"] = low_quality_read_filter_desc
    if multi_read_locus_filter_desc:
        applied_filters["Multi-read locus filter"] = multi_read_locus_filter_desc

    # 6. SBS plot helper
    _sbs_colors = ["#1EBFF0", "#050708", "#E62725", "#CBCACB", "#A1C935", "#ECC6C5"]

    def plot_sbs_profile(df_sig, title="", ax=None, query=None):
        df_plot = df_sig if query is None else df_sig.query(query)
        _all_muts = ["C->A", "C->G", "C->T", "T->A", "T->C", "T->G"]
        counts = df_plot["mutation_type"].value_counts(normalize=True).reindex(_all_muts, fill_value=0)
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 2.4))
        bars = ax.barh(range(6), counts.to_numpy()[::-1], color=list(reversed(_sbs_colors)), height=0.65, linewidth=0)
        ax.set_yticks(range(6))
        ax.set_yticklabels([m.replace("->", ">") for m in reversed(_all_muts)], fontsize=9, fontweight="bold")
        for _j, (bar, val) in enumerate(zip(bars, counts.to_numpy()[::-1], strict=False)):
            ax.text(
                val + 0.003, bar.get_y() + bar.get_height() / 2, f"{val:.1%}", va="center", fontsize=8, color="#555"
            )
        ax.set_xlim(0, max(counts.to_numpy()) * 1.25 + 0.02)
        ax.set_xlabel("Fraction", fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.text(
            0.99,
            0.02,
            f"n = {len(df_plot):,}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="#7f8c8d",
        )
        ax.spines[["top", "right"]].set_visible(False)
        return ax

    # 7. Render HTML
    def _fmt_files(files):
        if not files:
            return "—"
        return ", ".join(Path(f).name for f in files)

    try:
        import importlib.metadata
        import os
        import subprocess

        _pkg_version = importlib.metadata.version("ugbio-mrd")
        # Priority: GIT_COMMIT env var → git rev-parse (dev) → UGBIO_IMAGE_TAG
        # (baked into Docker image at build time) → plain package version.
        _commit = os.environ.get("GIT_COMMIT", "")
        if not _commit:
            try:
                _commit = subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
            except Exception:  # noqa: BLE001
                _commit = ""
        if _commit:
            _version_str = f"{_pkg_version} ({_commit})"
        else:
            _image_tag = os.environ.get("UGBIO_IMAGE_TAG", "")
            _version_str = f"{_pkg_version} [{_image_tag}]" if _image_tag and _image_tag != "unknown" else _pkg_version
    except Exception:  # noqa: BLE001
        _version_str = "unknown"

    inputs_info = {
        "Sample": mrd_report_inputs.output_basename or "N/A",
        "ugbio-mrd version": _version_str,
        "Patient signature VCF": Path(mrd_report_inputs.matched_signature_vcf).name
        if mrd_report_inputs.matched_signature_vcf
        else "—",
        "Control signature VCFs": _fmt_files(mrd_report_inputs.control_signatures_vcf_files),
        "Featuremap file": Path(mrd_report_inputs.featuremap_file).name if mrd_report_inputs.featuremap_file else "—",
        "Coverage BED": Path(mrd_report_inputs.coverage_bed).name if mrd_report_inputs.coverage_bed else "—",
        "Signature filter": signature_filter_query,
        "Read filter": read_filter_query,
    }

    html = render_analysis_report(
        detection=detection,
        df_tf=df_tf_filt,
        df_signatures=df_signatures,
        df_signatures_filt=df_signatures_filt,
        df_supporting_reads_per_locus=df_supporting_reads_per_locus_filt,
        basename=mrd_report_inputs.output_basename,
        signature_filter_query=signature_filter_query,
        read_filter_query=read_filter_query,
        snvq_recall=snvq_recall,
        filt_ratio=filt_ratio,
        plot_sbs_fn=plot_sbs_profile,
        plot_af_fn=mrd.plot_signature_allele_fractions,
        df_features=df_features,
        df_features_filt=df_features_filt,
        inputs_info=inputs_info,
        filter_funnel=filter_funnel,
        read_funnel=read_funnel,
        thresh_noise_lq_reads=thresh_noise_lq_reads,
        multi_read_excluded_per_type=multi_read_excluded_per_type,
        df_supporting_pre_multi_read=df_supporting_pre_multi,
        multi_read_skipped_note=multi_read_skipped_desc,
    )
    results_html_path.write_text(html)

    # 6. Save detection JSON
    detection_json = {
        "call": detection.call,
        "detected": detection.detected,
        "warning": detection.warning,
        "p_value": detection.p_value,
        "matched_supporting_reads": detection.matched_supporting_reads,
        "matched_ctdna_vaf": detection.matched_ctdna_vaf,
        "null_median_reads": detection.null_median_reads,
        "null_max_reads": detection.null_max_reads,
        "n_synthetic_controls": detection.n_synthetic_controls,
        "detection_threshold": detection.detection_threshold_vaf,
        "sample_specific_lod": detection.sample_specific_lod,
        "signature_size": detection.signature_size,
        "mean_coverage": detection.mean_coverage,
        "corrected_coverage": detection.corrected_coverage,
        "qc_checks": [
            {"label": c.label, "value": c.value_str, "threshold": c.threshold_str, "passed": c.passed}
            for c in detection.qc_checks
        ],
        "alpha": detection.alpha,
        "matched_ctdna_vaf_ci_low": detection.vaf_ci_low,
        "matched_ctdna_vaf_ci_high": detection.vaf_ci_high,
        "ci_level": detection.ci_level,
    }
    detection_json_path = (
        Path(mrd_report_inputs.output_dir) / f"{mrd_report_inputs.output_basename}.detection_result.json"
    )
    with open(detection_json_path, "w") as f:
        json.dump(detection_json, f, indent=2, default=str)

    # 7. Save HDF5 tables (primary)
    output_h5_file = str(Path(mrd_report_inputs.output_dir) / f"{mrd_report_inputs.output_basename}.ctdna_vaf.h5")
    df_tf_filt.to_hdf(output_h5_file, key="df_ctdna_vaf_filt_signature_filt_featuremap", mode="w")
    df_supporting_reads_per_locus_filt.to_hdf(
        output_h5_file, key="df_supporting_reads_per_locus_filt_signature_filt_featuremap", mode="a"
    )

    # Save detection result as a single-row DataFrame
    detection_record = {
        "call": detection.call,
        "detected": detection.detected,
        "warning": detection.warning,
        "p_value": detection.p_value,
        "matched_supporting_reads": detection.matched_supporting_reads,
        "matched_ctdna_vaf": detection.matched_ctdna_vaf,
        "null_median_reads": detection.null_median_reads,
        "null_max_reads": detection.null_max_reads,
        "n_synthetic_controls": detection.n_synthetic_controls,
        "detection_threshold": detection.detection_threshold_vaf,
        "sample_specific_lod": detection.sample_specific_lod,
        "signature_size": detection.signature_size,
        "mean_coverage": detection.mean_coverage,
        "corrected_coverage": detection.corrected_coverage,
        "noise_rate": detection.noise_rate,
        "n_effective": detection.n_effective,
        "jeffreys_prior_applied": detection.jeffreys_prior_applied,
        "qc_checks": "; ".join(
            f"{c.label}: {c.value_str} ({'PASS' if c.passed else 'FAIL'})" for c in detection.qc_checks
        ),
        "alpha": detection.alpha,
    }
    pd.DataFrame([detection_record]).to_hdf(output_h5_file, key="detection_result", mode="a")

    # Optional output, written after the core detection outputs so a failure here cannot prevent them.
    if matched_exists:
        _write_final_matched_signature(
            mrd_report_inputs,
            df_final_matched=_matched_subset(mrd.get_active_signatures(df_signatures_filt, excluded_per_sig)),
            filters=(
                ("signature_filter_query", signature_filter_query),
                ("noisy_loci", low_quality_read_filter_desc),
                ("multi_read_locus", multi_read_locus_filter_desc),
            ),
        )

    # ── QC report: compute secondary analyses, render via Jinja2 ──
    logger.info(f"Generating MRD QC report (Jinja2). {qc_html_path=}")

    # Secondary analysis 0 (noisy loci filter only): filtered reads without noisy loci filter
    detection_no_noise = None
    df_tf_no_noise = None
    # thresh_noise_lq_reads already normalised (1.0→None) at the top of this function
    if thresh_noise_lq_reads is not None:
        # Reuse df_features (already has n_lq/n_hq columns); apply only read_filter_query
        df_features_filt_no_noise = df_features.query(read_filter_query)
        df_tf_no_noise, _ = mrd.get_tf_from_filtered_data(
            df_features_filt_no_noise,
            df_signatures_filt,
            plot_results=False,
            title="Filtered reads (no noisy loci filter)",
            snvq_recall=snvq_recall,
        )
        # If the multi-read filter is also active, apply it here too so the QC comparison
        # isolates only the noisy-loci filter's impact (both paths have multi-read applied).
        if thresh_multi_read_pvalue is not None:
            # Iterative multi-read filter for the no-noise QC path
            _df_no_noise_before_multi = df_features_filt_no_noise
            _excluded_no_noise: dict = {}
            while True:
                df_features_filt_no_noise_new, _ = mrd.apply_multi_read_locus_filter(
                    df_features_filt_no_noise,
                    df_tf_no_noise,
                    df_signatures_filt,
                    thresh_multi_read_pvalue,
                    excluded_loci=_excluded_no_noise,
                    **_multi_read_skip_kwargs,
                )
                if len(df_features_filt_no_noise_new) == len(df_features_filt_no_noise):
                    break
                df_features_filt_no_noise = df_features_filt_no_noise_new
                for _sig_name in _df_no_noise_before_multi["signature"].unique():
                    _before = _df_no_noise_before_multi[
                        _df_no_noise_before_multi["signature"] == _sig_name
                    ].index.unique()
                    _after = df_features_filt_no_noise[
                        df_features_filt_no_noise["signature"] == _sig_name
                    ].index.unique()
                    _excl = _before.difference(_after)
                    if len(_excl) > 0:
                        if _sig_name in _excluded_no_noise:
                            _excluded_no_noise[_sig_name] = _excluded_no_noise[_sig_name].union(_excl)
                        else:
                            _excluded_no_noise[_sig_name] = _excl
                df_tf_no_noise, _ = mrd.get_tf_from_filtered_data(
                    df_features_filt_no_noise,
                    df_signatures_filt,
                    plot_results=False,
                    title="Filtered reads (no noisy loci filter, with iterative multi-read filter)",
                    snvq_recall=snvq_recall,
                    excluded_loci=_excluded_no_noise,
                )
        detection_no_noise = run_detection_analysis(
            df_tf=df_tf_no_noise,
            df_signatures_filt=df_signatures_filt,
            alpha=mrd_report_inputs.alpha,
            lod_fpr=mrd_report_inputs.lod_fpr,
            lod_recall=mrd_report_inputs.lod_recall,
            matched_snvq_zero_fraction=matched_snvq_zero_fraction,
            ci_level=mrd_report_inputs.ci_level,
            snvq_recall=snvq_recall,
        )

    # Secondary analysis 1: filtered reads + unfiltered signatures
    df_tf_unfilt, df_supporting_reads_per_locus_unfilt = mrd.get_tf_from_filtered_data(
        df_features_filt,
        df_signatures,
        plot_results=False,
        title="Filtered reads, unfiltered signatures",
        snvq_recall=snvq_recall,
    )
    detection_unfilt = run_detection_analysis(
        df_tf=df_tf_unfilt,
        df_signatures_filt=df_signatures,
        alpha=mrd_report_inputs.alpha,
        lod_fpr=mrd_report_inputs.lod_fpr,
        lod_recall=mrd_report_inputs.lod_recall,
        matched_snvq_zero_fraction=matched_snvq_zero_fraction,
        ci_level=mrd_report_inputs.ci_level,
        snvq_recall=snvq_recall,
    )

    # Secondary analysis 2: No SNVQ Filter — derive from the already-loaded df_features.
    # Apply per-read filter (filt>0 + mapq>=60), then re-compute locus filters from scratch.
    _no_snvq_q = " and ".join(
        p.strip() for p in re.split(r"\s+and\s+", read_filter_query, flags=re.IGNORECASE) if "snvq" not in p.lower()
    )
    df_features_no_snvq_filt = df_features.query(_no_snvq_q) if _no_snvq_q else df_features.copy()

    # Re-apply LQ-reads locus filter: loci where LQ fraction (based on _no_snvq_q failures)
    # exceeds the threshold are removed.
    if thresh_noise_lq_reads is not None and _no_snvq_q:
        _is_hq_ns = df_features.eval(_no_snvq_q)
        _n_hq_ns = _is_hq_ns.groupby(level=["chrom", "pos"]).sum()
        _n_total_ns = df_features.groupby(level=["chrom", "pos"]).size()
        _lq_frac_ns = (_n_total_ns - _n_hq_ns) / _n_total_ns.clip(lower=1)
        _noisy_ns = _lq_frac_ns[_lq_frac_ns > thresh_noise_lq_reads].index
        df_features_no_snvq_filt = df_features_no_snvq_filt[~df_features_no_snvq_filt.index.isin(_noisy_ns)]

    # Re-apply multi-read locus filter using TF estimated from no-SNVQ reads.
    if thresh_multi_read_pvalue is not None:
        _df_tf_ns, _ = mrd.get_tf_from_filtered_data(
            df_features_no_snvq_filt,
            df_signatures_filt,
            plot_results=False,
            title="No SNVQ (pre multi-read)",
            snvq_recall=snvq_recall_no_snvq,
        )
        while True:
            _new_ns, _ = mrd.apply_multi_read_locus_filter(
                df_features_no_snvq_filt,
                _df_tf_ns,
                df_signatures_filt,
                thresh_multi_read_pvalue,
                **_multi_read_skip_kwargs,
            )
            if len(_new_ns) == len(df_features_no_snvq_filt):
                break
            df_features_no_snvq_filt = _new_ns
            _df_tf_ns, _ = mrd.get_tf_from_filtered_data(
                df_features_no_snvq_filt,
                df_signatures_filt,
                plot_results=False,
                title="No SNVQ (multi-read iter)",
                snvq_recall=snvq_recall_no_snvq,
            )

    df_tf_unfilt2, df_supporting_reads_per_locus_unfilt2 = mrd.get_tf_from_filtered_data(
        df_features_no_snvq_filt,
        df_signatures_filt,
        plot_results=False,
        title="No SNVQ filter reads, filtered signatures",
        snvq_recall=snvq_recall_no_snvq,
    )
    detection_unfilt2 = run_detection_analysis(
        df_tf=df_tf_unfilt2,
        df_signatures_filt=df_signatures_filt,
        alpha=mrd_report_inputs.alpha,
        lod_fpr=mrd_report_inputs.lod_fpr,
        lod_recall=mrd_report_inputs.lod_recall,
        matched_snvq_zero_fraction=matched_snvq_zero_fraction,
        ci_level=mrd_report_inputs.ci_level,
        snvq_recall=snvq_recall_no_snvq,
    )

    # Save HDF5 tables (secondary)
    for key, val in {
        "df_ctdna_vaf_unfilt_signature_filt_featuremap": df_tf_unfilt,
        "df_ctdna_vaf_filt_signature_unfilt_featuremap": df_tf_unfilt2,
        "df_supporting_reads_per_locus_unfilt_signature_filt_featuremap": df_supporting_reads_per_locus_unfilt,
        "df_supporting_reads_per_locus_filt_signature_unfilt_featuremap": df_supporting_reads_per_locus_unfilt2,
    }.items():
        val.to_hdf(output_h5_file, key=key, mode="a")

    if df_tf_no_noise is not None:
        df_tf_no_noise.to_hdf(output_h5_file, key="df_ctdna_vaf_filt_signature_filt_no_noise_filter", mode="a")

    if df_tf_pre_multi_read is not None:
        df_tf_pre_multi_read.to_hdf(
            output_h5_file, key="df_ctdna_vaf_filt_signature_filt_no_multi_read_filter", mode="a"
        )

    # Render QC HTML
    qc_html = render_qc_report(
        detection=detection,
        detection_unfilt=detection_unfilt,
        detection_unfilt2=detection_unfilt2,
        df_tf_filt=df_tf_filt,
        df_tf_unfilt=df_tf_unfilt,
        df_tf_unfilt2=df_tf_unfilt2,
        df_signatures=df_signatures,
        df_signatures_filt=df_signatures_filt,
        df_features=df_features,
        df_features_filt=df_features_filt,
        df_features_no_snvq_filt=df_features_no_snvq_filt,
        df_supporting_reads_per_locus_unfilt=df_supporting_reads_per_locus_unfilt,
        df_supporting_reads_per_locus_unfilt2=df_supporting_reads_per_locus_unfilt2,
        basename=mrd_report_inputs.output_basename,
        signature_filter_query=signature_filter_query,
        read_filter_query=read_filter_query,
        snvq_recall=snvq_recall,
        filt_ratio=filt_ratio,
        plot_sbs_fn=plot_sbs_profile,
        plot_af_fn=mrd.plot_signature_allele_fractions,
        df_supporting_reads_per_locus_filt=df_supporting_reads_per_locus_filt,
        applied_filters=applied_filters,
        inputs_info=inputs_info,
        detection_no_noise=detection_no_noise,
        df_tf_no_noise=df_tf_no_noise,
        thresh_noise_lq_reads=thresh_noise_lq_reads,
        detection_pre_multi_read=detection_pre_multi_read,
        df_tf_pre_multi_read=df_tf_pre_multi_read,
        thresh_multi_read_pvalue=thresh_multi_read_pvalue,
        multi_read_excluded_per_type=multi_read_excluded_per_type,
        df_supporting_pre_multi_read=df_supporting_pre_multi,
        multi_read_skipped_note=multi_read_skipped_desc,
        multi_read_matched_skipped=multi_read_skipped,
    )
    qc_html_path.write_text(qc_html)

    return results_html_path, qc_html_path


def prepare_data_from_mrd_pipeline(mrd_report_inputs: MrdReportInputs, *, return_dataframes=False):
    """
    mrd_report_inputs contains the following fields:
        intersected_featuremaps_parquet: list[str]
            list of featuremaps intesected with various signatures
        matched_signature_vcf: str
            File name of the matched signature vcf file
        control_signatures_vcf_files: list[str]
            File name or a list of file names, signature vcf files of control signature/s
        db_control_signatures_vcf_files: list[str]
            File name or a list of file names, signature vcf files of db (synthetic) control signature/s
        coverage_csv: str
            Coverage csv file generated with gatk "ExtractCoverageOverVcfFiles", disabled (None) by default
        tumor_sample: str
            sample name in the vcf to take allele fraction (AF) from.
        output_dir: str
            path to which output will be written if not None (default None)
        output_basename: str
            basename of output file (if output_dir is not None must also be not None), default None

    Returns
    -------
    dataframe: pd.DataFrame
        merged data for MRD analysis

    Raises
    -------
    OSError
        in case the file already exists and function executed with no force overwrite
    ValueError
        may be raised
    """
    logger.info(f"Preparing data from MRD pipeline. {mrd_report_inputs=}")
    matched_exists = (
        mrd_report_inputs.matched_signature_vcf is not None and len(mrd_report_inputs.matched_signature_vcf) > 0
    )
    control_exists = (
        mrd_report_inputs.control_signatures_vcf_files is not None
        and len(mrd_report_inputs.control_signatures_vcf_files) > 0
    )
    db_control_exists = (
        mrd_report_inputs.db_control_signatures_vcf_files is not None
        and len(mrd_report_inputs.db_control_signatures_vcf_files) > 0
    )

    if mrd_report_inputs.output_dir is not None and mrd_report_inputs.output_basename is None:
        raise ValueError(f"output_dir is not None ({mrd_report_inputs.output_dir}) but output_basename is")
    if mrd_report_inputs.output_dir is not None:
        os.makedirs(mrd_report_inputs.output_dir, exist_ok=True)
    if not matched_exists and not control_exists and not db_control_exists:
        raise ValueError("No signatures files were provided")

    intersection_dataframe_fname = (
        pjoin(
            mrd_report_inputs.output_dir, f"{mrd_report_inputs.output_basename}.features{FileExtension.PARQUET.value}"
        )
        if mrd_report_inputs.output_dir is not None
        else None
    )
    signatures_dataframe_fname = (
        pjoin(
            mrd_report_inputs.output_dir, f"{mrd_report_inputs.output_basename}.signatures{FileExtension.PARQUET.value}"
        )
        if mrd_report_inputs.output_dir is not None
        else None
    )
    # Remove stale parquets from previous runs so read_signature / read_intersection_dataframes
    # don't crash on concat_to_existing_output_parquet=False.
    for _fname in (signatures_dataframe_fname, intersection_dataframe_fname):
        if _fname and os.path.isfile(_fname):
            logger.info("Removing stale output parquet from previous run: %s", _fname)
            os.remove(_fname)

    if matched_exists:
        signature_dataframe = mrd.read_signature(
            [mrd_report_inputs.matched_signature_vcf],
            coverage_bed=mrd_report_inputs.coverage_bed,
            output_parquet=signatures_dataframe_fname,
            tumor_sample=mrd_report_inputs.tumor_sample,
            signature_type="matched",
            return_dataframes=return_dataframes,
            concat_to_existing_output_parquet=False,
        )
    if control_exists:
        concat_to_existing_output_parquet = bool(matched_exists)
        signature_dataframe = mrd.read_signature(
            mrd_report_inputs.control_signatures_vcf_files,
            coverage_bed=mrd_report_inputs.coverage_bed,
            output_parquet=signatures_dataframe_fname,
            tumor_sample=mrd_report_inputs.tumor_sample,
            signature_type="control",
            concat_to_existing_output_parquet=concat_to_existing_output_parquet,
        )
    if db_control_exists:
        concat_to_existing_output_parquet = bool(matched_exists or control_exists)
        signature_dataframe = mrd.read_signature(
            mrd_report_inputs.db_control_signatures_vcf_files,
            coverage_bed=mrd_report_inputs.coverage_bed,
            output_parquet=signatures_dataframe_fname,
            tumor_sample=mrd_report_inputs.tumor_sample,
            signature_type="db_control",
            return_dataframes=return_dataframes,
            concat_to_existing_output_parquet=concat_to_existing_output_parquet,
        )

    intersection_dataframe = mrd.read_intersection_dataframes(
        mrd_report_inputs.intersected_featuremaps_parquet,
        output_parquet=intersection_dataframe_fname,
        return_dataframes=return_dataframes,
    )

    if return_dataframes:
        return signature_dataframe, intersection_dataframe
    return signatures_dataframe_fname, intersection_dataframe_fname


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="prepare_data", description="Prepare data for MRD report generation")
    parser.add_argument(
        "-f",
        "--intersected-featuremaps",
        nargs="+",
        type=str,
        required=True,
        help="Input signature and featuemaps vcf files",
    )
    parser.add_argument(
        "--matched-signature-vcf",
        type=str,
        default=None,
        help="Input signature vcf file (matched)",
    )
    parser.add_argument(
        "--control-signatures-vcf",
        nargs="+",
        type=str,
        default=None,
        help="Input signature vcf file/s (control)",
    )
    parser.add_argument(
        "--db-control-signatures-vcf",
        nargs="+",
        type=str,
        default=None,
        help="Input signature vcf file/s (db control)",
    )
    parser.add_argument(
        "--coverage-bed",
        type=str,
        default=None,
        required=False,
        help="Coverage bed file generated with mosdepth",
    )
    parser.add_argument(
        "--tumor-sample",
        type=str,
        required=False,
        default=None,
        help=""" sample name in the vcf to take allele fraction (AF) from. Checked with "a in b" so it doesn't have to
    be the full sample name, but does have to return a unique result. Default: None (auto-discovered) """,
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="""Path to which output files will be written.""",
    )
    parser.add_argument(
        "-b",
        "--output-basename",
        type=str,
        default=None,
        help="""Basename of output files that will be created.""",
    )

    parser.add_argument("--signature-filter-query", type=str, default=None, help="Filter query for signatures")
    parser.add_argument("--read-filter-query", type=str, default=None, help="Filter query for reads")
    parser.add_argument("--featuremap-file", type=str, required=True, help="Path to featuremap_df_file")
    parser.add_argument("--srsnv-metadata-json", type=str, required=True, help="Path to srsnv metadata json file")
    parser.add_argument(
        "--thresh-noise-lq-reads",
        type=float,
        nargs="?",
        const=None,
        default=DEFAULT_THRESH_NOISE_LQ_READS,
        help=(
            "Noisy loci filter: remove loci where more than this fraction of reads "
            "fail the read-filter-query. Must be in (0, 1]. "
            f"Default: {DEFAULT_THRESH_NOISE_LQ_READS} (disabled). "
            "Pass e.g. 0.7 to enable. "
        ),
    )
    parser.add_argument(
        "--thresh-multi-read-pvalue",
        type=float,
        nargs="?",
        const=None,
        default=DEFAULT_THRESH_MULTI_READ_PVALUE,
        help=(
            "Multi-read locus filter Bonferroni p-value threshold. "
            f"Default: {DEFAULT_THRESH_MULTI_READ_PVALUE}. Pass 0 or omit a value to disable."
        ),
    )
    parser.add_argument(
        "--multi-read-skip-min-vaf",
        type=float,
        nargs="?",
        const=None,
        default=DEFAULT_MULTI_READ_SKIP_MIN_VAF,
        help=(
            "Skip the multi-read locus filter for a signature (matched or control) when its own pre-filter VAF "
            "exceeds this value and at least --multi-read-skip-min-supported-fraction of its loci have support. "
            f"Default: {DEFAULT_MULTI_READ_SKIP_MIN_VAF}. Omit a value to never skip."
        ),
    )
    parser.add_argument(
        "--multi-read-skip-min-supported-fraction",
        type=float,
        default=DEFAULT_MULTI_READ_SKIP_MIN_SUPPORTED_FRACTION,
        help=(
            "Minimum fraction of a signature's own loci with ≥ 1 supporting read required to skip the "
            f"multi-read filter for that signature. Default: {DEFAULT_MULTI_READ_SKIP_MIN_SUPPORTED_FRACTION}."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=("Significance threshold (alpha) for the MRD detection call. " f"Default: {DEFAULT_ALPHA}."),
    )
    parser.add_argument(
        "--lod-fpr",
        type=float,
        default=DEFAULT_LOD_FPR,
        help=("False-positive rate used for personal LOD estimation. " f"Default: {DEFAULT_LOD_FPR}."),
    )
    parser.add_argument(
        "--lod-recall",
        type=float,
        default=DEFAULT_LOD_RECALL,
        help=("Target recall used for personal LOD estimation. " f"Default: {DEFAULT_LOD_RECALL}."),
    )
    parser.add_argument(
        "--ci-level",
        type=float,
        default=DEFAULT_CI_LEVEL,
        help=("Confidence level of the interval reported on the ctDNA VAF. " f"Default: {DEFAULT_CI_LEVEL}."),
    )
    parser.add_argument("--filter-funnel-json", type=str, default=None, help="Path to filter funnel JSON from WDL")
    args = parser.parse_args(argv[1:])
    if not 0 < args.ci_level < 1:
        parser.error("--ci-level must be in the range (0, 1)")
    if args.thresh_noise_lq_reads is not None and not (0 < args.thresh_noise_lq_reads <= 1):
        parser.error("--thresh-noise-lq-reads must be in the range (0, 1]; use 1.0 or pass without a value to disable")
    # Convert 1.0 → None: threshold of 1.0 can never filter anything; skip the computation
    if args.thresh_noise_lq_reads is not None and args.thresh_noise_lq_reads >= 1.0:
        args.thresh_noise_lq_reads = None
    if args.thresh_multi_read_pvalue is not None and args.thresh_multi_read_pvalue < 0:
        parser.error("--thresh-multi-read-pvalue must be >= 0; pass 0 or omit a value to disable")
    if args.thresh_multi_read_pvalue == 0.0:
        args.thresh_multi_read_pvalue = None
    return args


def main(argv: list[str] | None = None):
    if argv is None:
        argv: list[str] = sys.argv
    args_in = parse_args(argv)

    mrd_report_inputs = MrdReportInputs(
        intersected_featuremaps_parquet=args_in.intersected_featuremaps,
        matched_signature_vcf=args_in.matched_signature_vcf,
        control_signatures_vcf_files=args_in.control_signatures_vcf,
        db_control_signatures_vcf_files=args_in.db_control_signatures_vcf,
        coverage_bed=args_in.coverage_bed,
        tumor_sample=args_in.tumor_sample,
        output_dir=args_in.output_dir,
        output_basename=args_in.output_basename,
        featuremap_file=args_in.featuremap_file,
        srsnv_metadata_json=args_in.srsnv_metadata_json,
        signature_filter_query=args_in.signature_filter_query,
        read_filter_query=args_in.read_filter_query,
        alpha=args_in.alpha,
        lod_fpr=args_in.lod_fpr,
        lod_recall=args_in.lod_recall,
        ci_level=args_in.ci_level,
        thresh_noise_lq_reads=args_in.thresh_noise_lq_reads,
        thresh_multi_read_pvalue=args_in.thresh_multi_read_pvalue,
        multi_read_skip_min_vaf=args_in.multi_read_skip_min_vaf,
        multi_read_skip_min_supported_fraction=args_in.multi_read_skip_min_supported_fraction,
        filter_funnel_json=args_in.filter_funnel_json,
    )

    results_html, qc_html = generate_mrd_report(mrd_report_inputs)
    logger.info(f"Reports generated: {results_html=}, {qc_html=}")


if __name__ == "__main__":
    main()
