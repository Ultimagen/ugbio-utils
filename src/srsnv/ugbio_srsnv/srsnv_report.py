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
#    Create single read SNV quality recalibration training report
# CHANGELOG in reverse chronological order


from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from ugbio_core.logger import logger
from ugbio_core.vcfbed.variant_annotation import get_cycle_skip_dataframe
from ugbio_featuremap.featuremap_utils import FeatureMapFields

from ugbio_srsnv.split_scheme import resolve_scheme_and_add_columns
from ugbio_srsnv.srsnv_plotting_utils import SRSNVReport, create_srsnv_report_html
from ugbio_srsnv.srsnv_utils import (
    ET,
    PE_DUPLEX_GROUP,
    ST,
)

FOLD_COL = "fold_id"
LABEL_COL = "label"
CHROM = FeatureMapFields.CHROM.value
POS = FeatureMapFields.POS.value
REF = FeatureMapFields.REF.value
ALT = FeatureMapFields.ALT.value
X_ALT = FeatureMapFields.X_ALT.value
X_HMER_REF = FeatureMapFields.X_HMER_REF.value
X_HMER_ALT = FeatureMapFields.X_HMER_ALT.value
X_PREV1 = FeatureMapFields.X_PREV1.value
X_NEXT1 = FeatureMapFields.X_NEXT1.value
MQUAL = FeatureMapFields.MQUAL.value
SNVQ = FeatureMapFields.SNVQ.value
SNVQ_RAW = SNVQ + "_RAW"
IS_MIXED = "is_mixed"
IS_MIXED_START = "is_mixed_start"
IS_MIXED_END = "is_mixed_end"

PROB_ORIG = "prob_orig"
PROB_RECAL = "prob_recal"
PROB_TRAIN = "prob_train"
PROB_FOLD_TMPL = "prob_fold_{k}"

SCORE = FeatureMapFields.BCSQ.value
IS_CYCLE_SKIP = "is_cycle_skip"

# Joint SNV + hmer-indel report dimension. snvfind tags homopolymer indels with X_IC (ins/del) and X_IL
# (indel length); X_HMER_REF is the reference homopolymer length used to bin hmer-indel metrics.
X_IC = "X_IC"
X_IL = "X_IL"
X_INDEL_CLASS = "X_INDEL_CLASS"  # snvfind: "hmer" | "non_hmer" -- discriminates the two indel classes
VARIANT_TYPE = "variant_type"
VARIANT_TYPE_SNV = "snv"
VARIANT_TYPE_HMER_INDEL = "hmer_indel"
VARIANT_TYPE_NONHMER_INDEL = "non_hmer_indel"
VARIANT_TYPE_MNV = "mnv"  # snvfind --mnv: >=2 adjacent substitutions on one read, X_IC == "mnv", X_IL = length

EDIT_DIST_FEATURES = ["EDIST", "HAMDIST", "HAMDIST_FILT"]

pl.enable_string_cache()


def compute_is_cycle_skip_column(data_df: pd.DataFrame, flow_order: str = "TGCA") -> pd.Series:
    """
    Compute the is_cycle_skip column for a featuremap dataframe.

    This function calculates whether each variant represents a cycle skip
    based on the reference and alternate motifs (prev1 + ref/alt + next1).

    Parameters
    ----------
    data_df : pd.DataFrame
        DataFrame containing X_PREV1, REF, ALT, and X_NEXT1 columns.
    flow_order : str, optional
        Flow order string (default: "TGCA").

    Returns
    -------
    pd.Series
        Boolean series indicating cycle skip status for each variant.
    """
    logger.info("Computing is_cycle_skip column")

    ref_motif = data_df[X_PREV1].astype(str) + data_df[REF].astype(str) + data_df[X_NEXT1].astype(str)
    alt_motif = data_df[X_PREV1].astype(str) + data_df[ALT].astype(str) + data_df[X_NEXT1].astype(str)

    cycle_skip_df = get_cycle_skip_dataframe(flow_order)[[IS_CYCLE_SKIP]]

    motif_df = pd.DataFrame(
        {"ref_motif": ref_motif, "alt_motif": alt_motif},
        index=data_df.index,
    )

    result = motif_df.merge(
        cycle_skip_df,
        left_on=["ref_motif", "alt_motif"],
        right_index=True,
        how="left",
    )[IS_CYCLE_SKIP]

    result = result.loc[data_df.index]

    return result


def compute_variant_type_column(data_df: pd.DataFrame) -> pd.Series:
    """Label each featuremap row as SNV, homopolymer indel, non-homopolymer indel or MNV (the report's axis).

    In the joint DeepSRSNV mode snvfind emits SNVs plus indels; indels carry ``X_IC`` (``ins``/``del``) and
    an ``X_INDEL_CLASS`` (``hmer``/``non_hmer``) discriminator. With ``snvfind --mnv`` a run of >=2
    adjacent substitutions on one read is a single record with ``X_IC == "mnv"`` -> ``mnv``. Rows without
    ``X_IC`` (SNVs, or any run produced without indel/MNV emission) are labeled ``snv``. Indel rows are
    split by ``X_INDEL_CLASS``: ``non_hmer`` -> ``non_hmer_indel``; anything else (including a missing
    column, for backward compatibility with older hmer-only featuremaps) -> ``hmer_indel``. Returns a
    Series aligned to ``data_df.index``.
    """
    if X_IC not in data_df.columns:
        return pd.Series(VARIANT_TYPE_SNV, index=data_df.index)
    ic = data_df[X_IC].astype(str).str.lower()
    is_indel = ic.isin(["ins", "del"])
    is_mnv = ic == VARIANT_TYPE_MNV
    if X_INDEL_CLASS in data_df.columns:
        is_non_hmer = is_indel & (data_df[X_INDEL_CLASS].astype(str).str.lower() == "non_hmer")
    else:
        is_non_hmer = pd.Series(np.zeros(len(data_df), dtype=bool), index=data_df.index)
    is_hmer_indel = is_indel & ~is_non_hmer
    labels = np.where(
        is_non_hmer,
        VARIANT_TYPE_NONHMER_INDEL,
        np.where(is_hmer_indel, VARIANT_TYPE_HMER_INDEL, np.where(is_mnv, VARIANT_TYPE_MNV, VARIANT_TYPE_SNV)),
    )
    return pd.Series(labels, index=data_df.index)


class _ModelWithTrainingResults:
    """Wrapper that delegates to an XGBoost model but overrides evals_result."""

    def __init__(self, model, training_result=None):
        self.model = model
        self._training_result = training_result or {}
        # Delegate all other attributes to the underlying model
        for attr in dir(model):
            if not attr.startswith("_") and attr != "evals_result" and hasattr(model, attr):
                setattr(self, attr, getattr(model, attr))

    def evals_result(self):
        return self._training_result

    def __getattr__(self, name):
        return getattr(self.model, name)


def _load_models_from_prefix(models_prefix: str) -> list:
    """Load XGBoost models from numbered JSON files matching *prefix*<N>.json."""
    models = []
    fold_idx = 0
    while True:
        model_path = f"{models_prefix}{fold_idx}.json"
        if not os.path.exists(model_path):
            break
        model = xgb.XGBClassifier()
        model.load_model(model_path)
        models.append(model)
        fold_idx += 1
    return models


def _resolve_model_path(orig_model_path: str) -> str:
    """Resolve a model path, falling back to CWD if the original doesn't exist."""
    if os.path.exists(orig_model_path):
        return orig_model_path
    alt_path = os.path.join(os.getcwd(), os.path.basename(orig_model_path))
    logger.debug(
        "Model file not found at '%s'. Trying CWD path '%s'.",
        orig_model_path,
        alt_path,
    )
    if os.path.exists(alt_path):
        return alt_path
    raise FileNotFoundError(
        "Expected model file not found. Looked for: "
        f"'{orig_model_path}' and '{alt_path}'. Neither location contains the model file."
    )


def _load_models_from_metadata(metadata: dict) -> list:
    """Load XGBoost models using paths stored in metadata."""
    models = []
    for orig_model_path in metadata.get("model_paths", {}).values():
        if not orig_model_path:
            continue
        model = xgb.XGBClassifier()
        path_to_load = _resolve_model_path(orig_model_path)
        model.load_model(path_to_load)
        models.append(model)
    return models


def _fallback_dummy_models(metadata: dict) -> list:
    """Create dummy classifiers when no XGBoost models are available."""
    num_folds = max(len(metadata.get("model_paths", {})), 1)
    models = [DummyClassifier(strategy="constant", constant=0) for _ in range(num_folds)]
    for m in models:
        m.fit([[0], [1]], [0, 1])
    logger.warning("No XGBoost models found; using dummy classifiers. SHAP/training plots will be skipped.")
    return models


def _wrap_models_with_training_results(models: list, training_results) -> list:
    """Wrap models with training evaluation results for report consumption."""
    if training_results is not None:
        return [
            _ModelWithTrainingResults(model, training_results[i] if i < len(training_results) else {})
            for i, model in enumerate(models)
        ]
    return [_ModelWithTrainingResults(model) for model in models]


def _build_params(metadata: dict, user_meta: dict, num_models: int) -> dict:
    """Build the params dictionary from metadata features and user settings."""
    categorical_features = [f for f in metadata["features"] if f["type"] == "c"]
    numerical_features = [f for f in metadata["features"] if f["type"] != "c"]

    return {
        "categorical_features_names": [f["name"] for f in categorical_features],
        "categorical_features_dict": {f["name"]: list(f["values"].keys()) for f in categorical_features},
        "numerical_features": [f["name"] for f in numerical_features],
        "fp_regions_bed_file": 1,
        "num_CV_folds": num_models,
        "adapter_version": user_meta.get("adapter_version", None),
        "docker_image": user_meta.get("docker_image", None),
        "pipeline_version": user_meta.get("pipeline_version", None),
        "pre-filter": None,
        "start_tag_col": ST,
        "end_tag_col": ET,
    }


def _make_qual_interpolating_function(quality_table: list):
    """Create a quality interpolation function from the recalibration table."""
    x_values = np.array(quality_table[0])
    y_values = np.array(quality_table[1])

    def _interpolate(x):
        return np.interp(x, x_values, y_values, left=0, right=y_values[-1])

    return _interpolate


def prepare_report(
    featuremap_df: str,  # Path to the featuremap dataframe parquet file
    srsnv_metadata: str,  # Path to the srsnv_metadata JSON file
    report_path: str,
    basename: str = "",
    models_prefix: str | None = None,
    random_seed: int | None = None,
    *,
    use_gpu_for_shap: bool = False,
) -> None:
    """
    Prepare the SNV report based on the provided featuremap dataframe and metadata.

    Args:
        featuremap_df (str): Path to the featuremap dataframe parquet file.
        srsnv_metadata (str): Path to the srsnv_metadata JSON file.
        report_path (str): Path to save the report files.
        basename (str): Basename prefix for output files.
        models_prefix (str | None): Prefix for model JSON files.
        random_seed (int | None): Random seed for reproducibility.
        use_gpu_for_shap (bool): Whether to use GPU for SHAP calculations if available.
    """
    logger.info("Preparing SNV report...")

    # Read featuremap dataframe
    data_df = pd.read_parquet(featuremap_df)

    # Load srsnv_metadata into a dictionary
    with open(srsnv_metadata) as f:
        metadata = json.load(f)
    user_meta = metadata.get("metadata", {})

    # Load models
    if models_prefix is not None:
        models = _load_models_from_prefix(models_prefix)
    else:
        models = _load_models_from_metadata(metadata)

    if not models:
        models = _fallback_dummy_models(metadata)

    # Wrap models with training results
    models = _wrap_models_with_training_results(models, metadata.get("training_results"))

    # Build params dictionary from metadata
    params = _build_params(metadata, user_meta, len(models))

    # Resolve the active split scheme (recipe) from the columns present and add the split columns +
    # ordered read_group it needs. The mode is stored in params so SRSNVReport uses it directly.
    data_df, scheme = resolve_scheme_and_add_columns(
        data_df,
        params["adapter_version"],
        params["categorical_features_names"],
    )
    params["report_mode"] = scheme.mode.value
    data_df[IS_CYCLE_SKIP] = compute_is_cycle_skip_column(data_df)

    # Joint SNV + hmer-indel report dimension (orthogonal to the read-group split scheme above).
    # Auto-detected from the featuremap: hmer-indel rows carry X_IC. When present, the report can break
    # metrics out by variant type and (via X_HMER_REF) by homopolymer length.
    data_df[VARIANT_TYPE] = compute_variant_type_column(data_df)
    params["has_hmer_indels"] = bool((data_df[VARIANT_TYPE] == VARIANT_TYPE_HMER_INDEL).any())
    params["has_non_hmer_indels"] = bool((data_df[VARIANT_TYPE] == VARIANT_TYPE_NONHMER_INDEL).any())
    params["has_mnvs"] = bool((data_df[VARIANT_TYPE] == VARIANT_TYPE_MNV).any())
    # paired-end-duplex use case: the scheme assigned the pe_duplex_group column (CS-family-derived
    # SE/PE split). Gates the duplex-PE CS-concordance table/cell.
    params["has_duplex_pe"] = PE_DUPLEX_GROUP in data_df.columns

    # Handle random seed
    rng = np.random.default_rng(random_seed) if random_seed is not None else None

    # Create quality interpolating function from quality_recalibration_table
    qual_interpolating_function = _make_qual_interpolating_function(metadata["quality_recalibration_table"])

    # Ensure basename has consistent format for the SRSNVReport
    report_base_name = basename
    if len(basename) > 0 and not basename.endswith("."):
        report_base_name += "."

    # Initialize SRSNVReport object
    srsnv_report = SRSNVReport(
        models=models,
        data_df=data_df,
        params=params,
        out_path=report_path,
        base_name=report_base_name,
        lod_filters=None,
        lod_label=None,
        c_lod="LoD",
        df_mrd_simulation=None,
        ml_qual_to_qual_fn=qual_interpolating_function,
        statistics_h5_file=None,
        statistics_json_file=None,
        srsnv_metadata=srsnv_metadata,
        rng=rng,
        use_gpu_for_shap=use_gpu_for_shap,
    )

    # Run the report generation
    srsnv_report.create_report()

    create_srsnv_report_html(
        out_path=report_path,
        out_basename=basename,
        srsnv_metadata_file=srsnv_metadata,
        simple_pipeline=None,
        split_mode=scheme.mode.value,
        display_suffix=scheme.display_suffix,
        has_hmer_indels=params["has_hmer_indels"],
        has_non_hmer_indels=params["has_non_hmer_indels"],
        has_mnvs=params["has_mnvs"],
        has_duplex_pe=params["has_duplex_pe"],
    )


# ───────────────────────── CLI helpers ────────────────────────────────────
def _cli() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Create report of SingleReadSNV classifier training", allow_abbrev=True)
    ap.add_argument("--featuremap-df", required=True, help="Path to the training dataframe parquet file")
    ap.add_argument(
        "--srsnv-metadata",
        required=True,
        help="Path to the srsnv_metadata JSON file created by the srsnv training code",
    )
    ap.add_argument("--report-path", required=True, help="Output directory where report files will be saved")
    ap.add_argument("--basename", default="", help="Basename prefix for outputs")
    ap.add_argument(
        "--models-prefix",
        default=None,
        help="Prefix of the models JSON files (e.g., 'path/to/models.model_fold_'). "
        "If not provided, model paths are read from the srsnv_metadata.json file",
    )
    ap.add_argument("--random-seed", type=int, default=None)
    ap.add_argument("--verbose", action="store_true", help="Enable debug logging")
    ap.add_argument("--use-gpu-for-shap", action="store_true", help="Use GPU for SHAP calculations if available")

    args = ap.parse_args()
    return args


# ───────────────────────── main entry point ──────────────────────────────
def main() -> None:
    args = _cli()
    if args.verbose:
        logger.setLevel(logging.DEBUG)
        for handler in logger.handlers:
            handler.setLevel(logging.DEBUG)

    prepare_report(
        featuremap_df=args.featuremap_df,
        srsnv_metadata=args.srsnv_metadata,
        report_path=args.report_path,
        basename=args.basename,
        models_prefix=args.models_prefix,
        random_seed=args.random_seed,
        use_gpu_for_shap=args.use_gpu_for_shap,
    )


if __name__ == "__main__":
    main()
