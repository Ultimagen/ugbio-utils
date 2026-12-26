import json
from os.path import join as pjoin
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from ugbio_mrd.mrd_utils import (
    calc_tumor_fraction_denominator_ratio,
    generate_synthetic_signatures,
    read_intersection_dataframes,
    read_signature,
)

intersection_file_basename = "MRD_test_subsample.MRD_test_subsample_annotated_AF_vcf_gz_mrd_quality_snvs.intersection"


@pytest.fixture
def resources_dir():
    return Path(__file__).parent.parent / "resources"


def _assert_read_signature(signature, expected_signature, expected_columns=None, possibly_null_columns=None):
    expected_columns = expected_columns or [
        "ref",
        "alt",
        "id",
        "qual",
        "af",
    ]
    possibly_null_columns = possibly_null_columns or [
        "id",
        "qual",
    ]
    for c in expected_columns:
        assert c in signature.columns
        if c not in possibly_null_columns:
            assert not signature[c].isna().all()
            assert (signature[c] == expected_signature[c]).all() or np.allclose(signature[c], expected_signature[c])


def test_read_signature_ug_mutect(tmpdir, resources_dir):
    signature = read_signature(pjoin(resources_dir, "mutect_mrd_signature_test.vcf.gz"), return_dataframes=True)
    signature_no_sample_name = read_signature(
        pjoin(resources_dir, "mutect_mrd_signature_test.no_sample_name.vcf.gz"),
        return_dataframes=True,
        tumor_sample="_10_FFPE",
    )  # make sure we can read the dataframe even if the sample name could not be deduced from the header
    expected_signature = pd.read_hdf(pjoin(resources_dir, "mutect_mrd_signature_test.expected_output.h5"))
    _assert_read_signature(
        signature,
        expected_signature,
        expected_columns=[
            "ref",
            "alt",
            "id",
            "qual",
            "af",
            "depth_tumor_sample",
            "cycle_skip_status",
            "gc_content",
            "left_motif",
            "right_motif",
            "mutation_type",
        ],
    )
    _assert_read_signature(
        signature_no_sample_name,
        expected_signature,
        expected_columns=[
            "ref",
            "alt",
            "id",
            "qual",
            "af",
            "depth_tumor_sample",
            "cycle_skip_status",
            "gc_content",
            "left_motif",
            "right_motif",
            "mutation_type",
        ],
        possibly_null_columns=["id", "qual", "depth_tumor_sample", "af"],
    )


def test_read_signature_ug_dv(tmpdir, resources_dir):
    signature = read_signature(pjoin(resources_dir, "dv_mrd_signature_test.vcf.gz"), return_dataframes=True)
    expected_signature = pd.read_hdf(pjoin(resources_dir, "dv_mrd_signature_test.expected_output.h5"))
    _assert_read_signature(
        signature,
        expected_signature,
        expected_columns=[
            "ref",
            "alt",
            "id",
            "qual",
            "af",
            "depth_tumor_sample",
            "cycle_skip_status",
            "gc_content",
            "left_motif",
            "right_motif",
            "mutation_type",
        ],
    )


def test_read_signature_external(resources_dir):
    signature = read_signature(pjoin(resources_dir, "external_somatic_signature.vcf.gz"), return_dataframes=True)
    expected_signature = pd.read_hdf(pjoin(resources_dir, "external_somatic_signature.expected_output.h5"))

    _assert_read_signature(signature, expected_signature)


def test_read_signature_pileup_featuremap(resources_dir):
    signature = read_signature(
        pjoin(resources_dir, "featuremap_pileup_mrd_signature_test.vcf.gz"), return_dataframes=True
    )
    expected_signature = pd.read_hdf(pjoin(resources_dir, "featuremap_pileup_mrd_signature_test.expected_output.h5"))

    _assert_read_signature(signature, expected_signature)


def test_read_intersection_dataframes(tmpdir, resources_dir):
    parsed_intersection_dataframe = read_intersection_dataframes(
        pjoin(resources_dir, f"{intersection_file_basename}.expected_output.parquet"),
        return_dataframes=True,
    )
    parsed_intersection_dataframe_expected = pd.read_parquet(
        pjoin(resources_dir, f"{intersection_file_basename}.parsed.expected_output.parquet")
    )
    parsed_intersection_dataframe2 = read_intersection_dataframes(
        [pjoin(resources_dir, f"{intersection_file_basename}.expected_output.parquet")],
        return_dataframes=True,
    )
    assert_frame_equal(
        parsed_intersection_dataframe.reset_index(),
        parsed_intersection_dataframe_expected,
    )
    assert_frame_equal(
        parsed_intersection_dataframe2.reset_index(),
        parsed_intersection_dataframe_expected,
    )


def test_read_intersection_dataframes_skips_empty_parquets(tmpdir, resources_dir):
    valid_parquet = pjoin(resources_dir, f"{intersection_file_basename}.expected_output.parquet")
    empty_parquet = str(tmpdir / "sample.sig2.db_control.intersection.parquet")
    open(empty_parquet, "w").close()

    result = read_intersection_dataframes([valid_parquet, empty_parquet], return_dataframes=True)
    assert not result.empty
    assert len(result) > 0


def test_read_intersection_dataframes_all_empty(tmpdir):
    empty1 = str(tmpdir / "sample.sig1.control.intersection.parquet")
    empty2 = str(tmpdir / "sample.sig2.db_control.intersection.parquet")
    open(empty1, "w").close()
    open(empty2, "w").close()

    result = read_intersection_dataframes([empty1, empty2], return_dataframes=True)
    assert result.empty


def test_generate_synthetic_signatures(tmpdir, resources_dir):
    signature_file = pjoin(resources_dir, "mutect_mrd_signature_test.vcf.gz")
    db_file = pjoin(
        resources_dir,
        "pancan_pcawg_2020.mutations_hg38_GNOMAD_dbsnp_beds.sorted.Annotated.HMER_LEN.edited.chr19.vcf.gz",
    )
    synthetic_signature_list = generate_synthetic_signatures(
        signature_vcf=signature_file, db_vcf=db_file, n_synthetic_signatures=1, output_dir=tmpdir
    )
    signature = read_signature(synthetic_signature_list[0], return_dataframes=True)
    expected_signature = read_signature(pjoin(resources_dir, "synthetic_signature_test.vcf.gz"), return_dataframes=True)
    # test that motif distribution is the same (0th order)
    assert (
        signature.groupby(["ref", "alt"]).value_counts() == expected_signature.groupby(["ref", "alt"]).value_counts()
    ).all()


def test_calc_tumor_fraction_denominator_ratio(tmpdir, resources_dir):
    """Test calc_tumor_fraction_denominator_ratio function with real parquet file."""
    featuremap_file = pjoin(resources_dir, "416119_L7402.featuremap_df.10k.parquet")
    metadata_file = pjoin(resources_dir, "416119_L7402.srsnv_metadata.json")

    # Test with a simple query that uses columns from the parquet file
    read_filter_query = "filt>0 and snvq>60"

    # Run the function
    snvq_recall, filt_ratio, read_filter_non_filt = calc_tumor_fraction_denominator_ratio(
        featuremap_df_file=featuremap_file,
        srsnv_metadata_json=metadata_file,
        read_filter_query=read_filter_query,
    )

    # Verify return values are floats
    assert isinstance(snvq_recall, float | np.floating)
    assert isinstance(filt_ratio, float | np.floating)
    assert isinstance(read_filter_non_filt, float | np.floating)

    # Verify values
    assert np.isclose(filt_ratio, 0.7012110035188417)
    assert np.isclose(read_filter_non_filt, 0.658410138248848)
    assert np.isclose(snvq_recall, 0.461684433768454)

    # Verify the calculation: snvq_recall = filt_ratio * read_filter_non_filt
    assert np.isclose(snvq_recall, filt_ratio * read_filter_non_filt)


def test_calc_tumor_fraction_denominator_ratio_rows_metadata(tmpdir, resources_dir):
    """Test calc_tumor_fraction_denominator_ratio supports metadata with rows counts."""
    featuremap_file = pjoin(resources_dir, "416119_L7402.featuremap_df.10k.parquet")
    metadata_file = pjoin(resources_dir, "416119_L7402.srsnv_metadata.json")
    read_filter_query = "filt>0 and snvq>60"

    with open(metadata_file) as f:
        metadata = json.load(f)

    for filter_step in metadata["filtering_stats"]["positive"]["filters"]:
        if "funnel" in filter_step:
            filter_step["rows"] = filter_step.pop("funnel")

    metadata_rows_file = tmpdir / "416119_L7402.srsnv_metadata.rows.json"
    with open(metadata_rows_file, "w") as f:
        json.dump(metadata, f)

    snvq_recall, filt_ratio, read_filter_non_filt = calc_tumor_fraction_denominator_ratio(
        featuremap_df_file=featuremap_file,
        srsnv_metadata_json=str(metadata_rows_file),
        read_filter_query=read_filter_query,
    )

    assert isinstance(snvq_recall, float | np.floating)
    assert isinstance(filt_ratio, float | np.floating)
    assert isinstance(read_filter_non_filt, float | np.floating)

    assert np.isclose(filt_ratio, 0.7012110035188417)
    assert np.isclose(read_filter_non_filt, 0.658410138248848)
    assert np.isclose(snvq_recall, 0.461684433768454)


def test_read_and_filter_features_parquet_noise_filter(tmp_path):
    """
    Verify the noisy loci filter flags/removes the correct loci.

    Scenario (read_filter_query = "filt>0 and snvq>60 and mapq>=60"):
    - Locus A (pos=100): 1 HQ + 2 LQ reads  -> lq_fraction=2/3≈0.667 -> NOISY  (>0.1)
    - Locus B (pos=200): 5 HQ + 1 LQ reads  -> lq_fraction=1/6≈0.167 -> NOISY  (>0.1)
    - Locus C (pos=300): 3 HQ + 0 LQ reads  -> lq_fraction=0.0        -> CLEAN  (not >0.1)
    """
    from ugbio_mrd.mrd_utils import read_and_filter_features_parquet

    read_filter_query = "filt>0 and snvq>60 and mapq>=60"
    loci = [(100, 1, 2), (200, 5, 1), (300, 3, 0)]
    rows = []
    counter = 0
    for pos, n_hq, n_lq in loci:
        for snvq in [80] * n_hq + [40] * n_lq:
            rows.append(
                {
                    "chrom": "chr1",
                    "pos": pos,
                    "signature": "sig1",
                    "signature_type": "matched",
                    "ref": "A",
                    "alt": "T",
                    "filt": 1,
                    "snvq": snvq,
                    "mapq": 60,
                    "ad_a": 100,
                    "ad_c": 5,
                    "ad_g": 3,
                    "ad_t": 10,
                    "dp": 118,
                    "dp_filt": 100,
                    "mi": None,
                    "rn": f"read_{pos}_{counter}",
                    "ad_del": 2,
                    "ad_ins": 1,
                }
            )
            counter += 1

    df_features_raw = pd.DataFrame(rows)
    parquet_path = str(tmp_path / "test_features.parquet")
    df_features_raw.to_parquet(parquet_path, engine="fastparquet", index=False)

    df_features, df_features_filt, _, noise_excluded = read_and_filter_features_parquet(
        parquet_path,
        read_filter_query,
        thresh_noise_lq_reads=0.1,
    )

    assert "locus_filter_noise" in df_features.columns
    assert "n_lq_reads_per_locus" in df_features.columns
    assert "n_total_reads_per_locus" in df_features.columns

    pos_idx = df_features.index.get_level_values("pos")

    assert df_features.loc[pos_idx == 100, "locus_filter_noise"].all(), "Locus A should be noisy"
    assert (df_features.loc[pos_idx == 100, "n_lq_reads_per_locus"] == 2).all()
    assert (df_features.loc[pos_idx == 100, "n_total_reads_per_locus"] == 3).all()
    assert df_features.loc[pos_idx == 200, "locus_filter_noise"].all(), "Locus B should be noisy"
    assert not df_features.loc[pos_idx == 300, "locus_filter_noise"].any(), "Locus C should be clean"

    filt_pos = df_features_filt.index.get_level_values("pos")
    assert 100 not in filt_pos, "Locus A should be removed from df_features_filt"
    assert 200 not in filt_pos, "Locus B should be removed from df_features_filt (noisy, no exemption)"
    assert 300 in filt_pos, "Locus C HQ reads should remain"


def test_read_and_filter_features_parquet_noise_filter_disabled(tmp_path):
    """When thresh_noise_lq_reads=None the noise filter columns must not appear."""
    from ugbio_mrd.mrd_utils import read_and_filter_features_parquet

    read_filter_query = "filt>0 and snvq>60 and mapq>=60"
    df_features_raw = pd.DataFrame(
        [
            {
                "chrom": "chr1",
                "pos": 100,
                "signature": "sig1",
                "signature_type": "matched",
                "ref": "A",
                "alt": "T",
                "filt": 1,
                "snvq": 40,
                "mapq": 60,
                "ad_a": 100,
                "ad_c": 5,
                "ad_g": 3,
                "ad_t": 10,
                "dp": 118,
                "dp_filt": 100,
                "mi": None,
                "rn": "read_0",
                "ad_del": 2,
                "ad_ins": 1,
            }
        ]
    )
    parquet_path = str(tmp_path / "test_features_disabled.parquet")
    df_features_raw.to_parquet(parquet_path, engine="fastparquet", index=False)

    df_features, _, _, noise_excluded = read_and_filter_features_parquet(
        parquet_path, read_filter_query, thresh_noise_lq_reads=None
    )
    assert noise_excluded is None
    assert "locus_filter_noise" not in df_features.columns
    assert "n_lq_reads_per_locus" not in df_features.columns


# ─────────────────────────────────────────────────────────────────────────────
# apply_multi_read_locus_filter
# ─────────────────────────────────────────────────────────────────────────────


def _make_multi_read_test_data():
    """
    Build minimal df_features_filt, df_tf, df_signatures_filt for multi-read
    locus filter tests.

    Loci:
      (chr1, 100) — 100 HQ reads  → "hot" locus (outlier)
      (chr1, 200) — 1 HQ read    → background locus
      (chr1, 300) — 1 HQ read    → background locus
    all_reads = 102, corrected_coverage = 100_000, mean_coverage = 1_000
    → vaf_estimate = 102/100_000 = 0.00102, λ = 1.02
    P(X ≥ 100 | Poisson(1.02)) × 3 ≈ 0   → HOT locus flagged
    P(X ≥ 1   | Poisson(1.02)) × 3 ≈ 1.9 > threshold 0.01 → NOT flagged
    """
    records = []
    for locus_pos, n_reads in [(100, 100), (200, 1), (300, 1)]:
        for i in range(n_reads):
            records.append(  # noqa: PERF401
                {
                    "chrom": "chr1",
                    "pos": locus_pos,
                    "signature": "sig1",
                    "signature_type": "matched",
                }
            )
    df_features_filt = pd.DataFrame(records).set_index(["chrom", "pos"])

    df_tf = pd.DataFrame(
        [{"ctdna_vaf": 0.0001, "supporting_reads": 102, "corrected_coverage": 100_000.0}],
        index=pd.MultiIndex.from_tuples([("matched", "sig1")], names=["signature_type", "signature"]),
    )

    df_signatures_filt = pd.DataFrame(
        [
            {"chrom": "chr1", "pos": 100, "signature": "sig1", "signature_type": "matched", "coverage": 1000.0},
            {"chrom": "chr1", "pos": 200, "signature": "sig1", "signature_type": "matched", "coverage": 1000.0},
            {"chrom": "chr1", "pos": 300, "signature": "sig1", "signature_type": "matched", "coverage": 1000.0},
        ]
    ).set_index(["chrom", "pos"])
    return df_features_filt, df_tf, df_signatures_filt


def test_apply_multi_read_locus_filter_removes_hot_locus():
    """Loci with unexpectedly many reads (Bonferroni Poisson p < threshold) must be removed."""
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    df_features_filt, df_tf, df_signatures_filt = _make_multi_read_test_data()
    df_out, info = apply_multi_read_locus_filter(df_features_filt, df_tf, df_signatures_filt, 0.01)

    # Hot locus (chr1, 100) with 10 reads should be removed
    assert info["n_filtered_loci"] == 1
    assert info["n_filtered_reads"] == 100
    assert len(df_out) == 2  # 102 total - 100 removed = 2

    # Remaining rows must only be from clean loci
    remaining_positions = df_out.index.get_level_values("pos").tolist()
    assert 100 not in remaining_positions
    assert 200 in remaining_positions
    assert 300 in remaining_positions

    # Metadata
    assert info["poisson_lambda"] > 0
    assert info["min_bonferroni_pval"] < 0.01
    assert info["max_reads_per_locus"] == 1  # post-filter max: hot locus removed, remaining have 1 read each


def test_apply_multi_read_locus_filter_no_outliers():
    """When all loci have read counts consistent with lambda, nothing is filtered."""
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    # Use a dataset with uniform low read counts — no hot locus.
    # λ ≈ 3/1000 * 1000 = 3; P(X≥1 | Poi(3)) * 3 ≈ 2.86 > 0.01 → not filtered.
    records = [
        {"chrom": "chr1", "pos": 100, "signature": "sig1", "signature_type": "matched"},
        {"chrom": "chr1", "pos": 200, "signature": "sig1", "signature_type": "matched"},
        {"chrom": "chr1", "pos": 300, "signature": "sig1", "signature_type": "matched"},
    ]
    df_uniform = pd.DataFrame(records).set_index(["chrom", "pos"])
    df_tf_uniform = pd.DataFrame(
        [{"ctdna_vaf": 0.003, "supporting_reads": 3, "corrected_coverage": 1000.0}],
        index=pd.MultiIndex.from_tuples([("matched", "sig1")], names=["signature_type", "signature"]),
    )
    df_sigs_uniform = pd.DataFrame(
        [{"signature": "sig1", "signature_type": "matched", "coverage": 1000.0} for _ in range(3)]
    )
    df_out, info = apply_multi_read_locus_filter(df_uniform, df_tf_uniform, df_sigs_uniform, 0.01)

    assert info["n_filtered_loci"] == 0
    assert info["n_filtered_reads"] == 0
    assert len(df_out) == len(df_uniform)


def test_apply_multi_read_matched_filter_preserves_control_rows():
    """Control-signature rows at the same locus must not be removed."""
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    df_features_filt, df_tf, df_signatures_filt = _make_multi_read_test_data()

    # Add a control row at the hot locus
    control_row = pd.DataFrame(
        [{"chrom": "chr1", "pos": 100, "signature": "ctrl1", "signature_type": "control"}]
    ).set_index(["chrom", "pos"])
    df_features_with_ctrl = pd.concat([df_features_filt, control_row])

    df_out, info = apply_multi_read_locus_filter(df_features_with_ctrl, df_tf, df_signatures_filt, 0.01)

    # Matched reads at locus 100 must be removed, but the control row must survive
    assert info["n_filtered_loci"] == 1
    remaining = df_out.reset_index()
    ctrl_rows = remaining[(remaining["pos"] == 100) & (remaining["signature_type"] == "control")]
    assert len(ctrl_rows) == 1


def test_apply_multi_read_locus_filter_zero_vaf():
    """When matched ctdna_vaf in df_tf is 0, per-signature filtering still runs based on actual reads."""
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    df_features_filt, df_tf, df_signatures_filt = _make_multi_read_test_data()
    df_tf_zero = df_tf.copy()
    df_tf_zero["ctdna_vaf"] = 0.0

    df_out, info = apply_multi_read_locus_filter(df_features_filt, df_tf_zero, df_signatures_filt, 0.01)
    # Per-signature VAF is recomputed from actual reads, so outlier loci are still removed
    assert len(df_out) < len(df_features_filt)


def test_apply_multi_read_locus_filter_no_matched_key():
    """When there is no 'matched' key in df_tf, controls are still filtered per-signature."""
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    df_features_filt, _df_tf, df_signatures_filt = _make_multi_read_test_data()
    df_tf_no_matched = pd.DataFrame(
        [{"ctdna_vaf": 0.001}],
        index=pd.MultiIndex.from_tuples([("control", "ctrl1")], names=["signature_type", "signature"]),
    )

    df_out, info = apply_multi_read_locus_filter(df_features_filt, df_tf_no_matched, df_signatures_filt, 0.01)
    # Filter still runs; matched loci may be filtered based on their own read density
    assert len(df_out) <= len(df_features_filt)


def test_apply_multi_read_locus_filter_skips_db_control_rows():
    """Synthetic (db_control) rows at the same outlier locus must not be removed."""
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    df_features_filt, df_tf, df_signatures_filt = _make_multi_read_test_data()

    # Add a db_control row at the hot locus (pos=100)
    db_ctrl_row = pd.DataFrame(
        [{"chrom": "chr1", "pos": 100, "signature": "syn0", "signature_type": "db_control"}]
    ).set_index(["chrom", "pos"])
    df_features_with_db_ctrl = pd.concat([df_features_filt, db_ctrl_row])

    df_out, info = apply_multi_read_locus_filter(df_features_with_db_ctrl, df_tf, df_signatures_filt, 0.01)

    # Matched reads at locus 100 must be removed
    assert info["n_filtered_loci"] == 1
    remaining = df_out.reset_index()
    # db_control row at the hot locus must survive (only matched rows are filtered by matched-filter)
    db_ctrl_rows = remaining[(remaining["pos"] == 100) & (remaining["signature_type"] == "db_control")]
    assert len(db_ctrl_rows) == 1
    # All matched reads at the hot locus must be gone
    matched_hot = remaining[(remaining["pos"] == 100) & (remaining["signature_type"] == "matched")]
    assert len(matched_hot) == 0


def _make_ctrl_filter_test_data():
    """
    Build df_features_filt, df_tf, df_signatures_filt for control/db_control filter tests.

    Signature loci: (chr1, 100), (chr1, 200), (chr1, 300) — all 1 matched read each.
    matched TF (ctdna_vaf) = 1e-4, corrected_coverage = 1000.

    Control data at same loci (1 cohort control sample + 2 synthetic controls):
      - ctrl0 (cohort):  (chr1, 100) = 10 reads (HOT), (chr1, 200) = 1, (chr1, 300) = 1
        corrected_coverage = 30_000 (large signature), ctdna_vaf ≈ 12/30000 = 4e-4
        → λ_ctrl0 = 4e-4 × 1000 = 0.4  →  P(X≥10 | Poi(0.4)) × 3 ≈ tiny  → OUTLIER
      - syn0 (db_ctrl):  (chr1, 100-300) = 1 read each.  ctdna_vaf = 3/3000 = 1e-3
      - syn1 (db_ctrl):  (chr1, 100-200) = 1 read, (chr1, 300) = 0.  ctdna_vaf = 2/3000
    """
    matched_records = []
    for pos in [100, 200, 300]:
        matched_records.append({"chrom": "chr1", "pos": pos, "signature": "sig1", "signature_type": "matched"})
    ctrl_records = []
    # Cohort control: pos=100 is hot (10 reads), others have 1 read
    for pos, n_reads in [(100, 10), (200, 1), (300, 1)]:
        for _ in range(n_reads):
            ctrl_records.append({"chrom": "chr1", "pos": pos, "signature": "ctrl0", "signature_type": "control"})
    # Two synthetic controls: each 1 read at pos 100, 200 and 0 at 300
    for syn_sig, reads_per_pos in [("syn0", {100: 1, 200: 1, 300: 1}), ("syn1", {100: 1, 200: 1, 300: 0})]:
        for pos, n_reads in reads_per_pos.items():
            for _ in range(n_reads):
                ctrl_records.append({"chrom": "chr1", "pos": pos, "signature": syn_sig, "signature_type": "db_control"})

    all_records = matched_records + ctrl_records
    df_features_filt = pd.DataFrame(all_records).set_index(["chrom", "pos"])

    # df_tf: matched + cohort control + 2 db_control entries.
    # ctrl0 has corrected_coverage=30_000 (large signature) → very low ctdna_vaf → hot locus is a clear outlier.
    index = pd.MultiIndex.from_tuples(
        [("matched", "sig1"), ("control", "ctrl0"), ("db_control", "syn0"), ("db_control", "syn1")],
        names=["signature_type", "signature"],
    )
    df_tf = pd.DataFrame(
        {
            "ctdna_vaf": [1e-4, 12 / 30_000, 3 / 3000, 2 / 3000],
            "supporting_reads": [3, 12, 3, 2],
            "corrected_coverage": [1000.0, 30_000.0, 1000.0, 1000.0],
        },
        index=index,
    )

    sig_entries = []
    for sig, sig_type, positions in [
        ("sig1", "matched", [100, 200, 300]),
        ("ctrl0", "control", [100, 200, 300]),
        ("syn0", "db_control", [100, 200, 300]),
        ("syn1", "db_control", [100, 200]),
    ]:
        for pos in positions:
            sig_entries.append(
                {"chrom": "chr1", "pos": pos, "signature": sig, "signature_type": sig_type, "coverage": 1000.0}
            )

    df_signatures_filt = pd.DataFrame(sig_entries).set_index(["chrom", "pos"])
    return df_features_filt, df_tf, df_signatures_filt


def test_apply_multi_read_locus_filter_removes_outlier_control_loci():
    """Cohort control loci with unexpectedly many reads must be removed."""
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    df_features_filt, df_tf, df_signatures_filt = _make_ctrl_filter_test_data()
    df_out, info = apply_multi_read_locus_filter(df_features_filt, df_tf, df_signatures_filt, 0.01)

    # The hot cohort control locus (chr1, 100) should be removed
    assert info["n_filtered_control_loci"] == 1
    assert info["n_filtered_control_reads"] == 10

    remaining = df_out.reset_index()
    ctrl_hot = remaining[(remaining["pos"] == 100) & (remaining["signature_type"] == "control")]
    assert len(ctrl_hot) == 0, "cohort control reads at hot locus should be removed"

    ctrl_clean = remaining[(remaining["pos"] == 200) & (remaining["signature_type"] == "control")]
    assert len(ctrl_clean) == 1, "cohort control reads at clean locus must remain"

    # Matched reads must be unaffected
    assert info["n_filtered_loci"] == 0


def _make_skip_rule_data(signatures):
    """Build inputs for the high-TF skip rule.

    ``signatures``: list of (sig_type, sig_name, n_loci, n_supported, ctdna_vaf).  Each supported
    locus has 1 read, plus one extra hot locus (100 reads) that the Poisson filter removes
    whenever it runs on that signature.  ``corrected_coverage`` is set so reads / coverage = ctdna_vaf.
    """
    feats, sigs, tf_rows, tf_index = [], [], [], []
    for sig_type, sig_name, n_loci, n_supported, vaf in signatures:
        chrom = f"chr_{sig_name}"
        n_reads = n_supported + 99
        per_locus_cov = n_reads / vaf / n_loci  # snvq recall = 1, so sum(coverage) == corrected_coverage
        sigs += [
            {"chrom": chrom, "pos": i, "signature": sig_name, "signature_type": sig_type, "coverage": per_locus_cov}
            for i in range(n_loci)
        ]
        for i in range(n_supported - 1):
            feats.append({"chrom": chrom, "pos": i, "signature": sig_name, "signature_type": sig_type})
        feats += [{"chrom": chrom, "pos": n_loci - 1, "signature": sig_name, "signature_type": sig_type}] * 100
        tf_index.append((sig_type, sig_name))
        tf_rows.append({"ctdna_vaf": vaf, "supporting_reads": n_reads, "corrected_coverage": n_reads / vaf})
    df_features = pd.DataFrame(feats).set_index(["chrom", "pos"])
    df_signatures = pd.DataFrame(sigs).set_index(["chrom", "pos"])
    df_tf = pd.DataFrame(tf_rows, index=pd.MultiIndex.from_tuples(tf_index, names=["signature_type", "signature"]))
    return df_features, df_tf, df_signatures


def _hot_locus_kept(df_out, sig_name, n_loci):
    rows = df_out[df_out["signature"] == sig_name]
    return (f"chr_{sig_name}", n_loci - 1) in set(rows.index)


@pytest.mark.parametrize(
    "vaf,n_supported,n_loci,expected_skip",
    [
        (1.2e-2, 1200, 30_000, True),  # high TF with broad support: 4% of loci
        (1.2e-2, 100, 30_000, False),  # high VAF driven by few loci (0.3%, e.g. germline contamination)
        (5e-4, 1200, 30_000, False),  # low TF: filter must run
        (9.9e-4, 1200, 30_000, False),  # just below the VAF threshold
        (1.2e-2, 300, 30_000, True),  # supported fraction exactly at threshold (1%)
        (1e-2, 50, 2_000, True),  # same 50 supported loci: 2.5% of a small signature
        (1e-2, 50, 130_000, False),  # ... but 0.04% of a large one
    ],
)
def test_apply_multi_read_locus_filter_high_tf_skip_rule(vaf, n_supported, n_loci, expected_skip):
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    df_features, df_tf, df_signatures = _make_skip_rule_data([("matched", "m", n_loci, n_supported, vaf)])
    df_out, info = apply_multi_read_locus_filter(
        df_features, df_tf, df_signatures, 0.01, skip_min_vaf=1e-3, skip_min_supported_fraction=0.01
    )

    assert _hot_locus_kept(df_out, "m", n_loci) is expected_skip
    assert [s["signature"] for s in info["skipped_signatures"]] == (["m"] if expected_skip else [])
    if expected_skip:
        assert info["skipped_signatures"][0]["supported_fraction"] == pytest.approx(n_supported / n_loci)


def test_apply_multi_read_locus_filter_skip_rule_applied_identically_to_controls():
    """The rule is evaluated per signature: a control meeting it is exempt too; others are filtered."""
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    signatures = [
        ("matched", "m", 30_000, 1200, 1.2e-2),
        ("db_control", "syn_low", 30_000, 3, 1e-5),
        ("db_control", "syn_high", 30_000, 1200, 1.2e-2),
    ]
    df_features, df_tf, df_signatures = _make_skip_rule_data(signatures)
    df_out, info = apply_multi_read_locus_filter(
        df_features, df_tf, df_signatures, 0.01, skip_min_vaf=1e-3, skip_min_supported_fraction=0.01
    )

    assert _hot_locus_kept(df_out, "m", 30_000)
    assert _hot_locus_kept(df_out, "syn_high", 30_000)
    assert not _hot_locus_kept(df_out, "syn_low", 30_000)
    assert {s["signature"] for s in info["skipped_signatures"]} == {"m", "syn_high"}


def test_apply_multi_read_locus_filter_skip_rule_disabled_by_default():
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    df_features, df_tf, df_signatures = _make_skip_rule_data([("matched", "m", 30_000, 1200, 1.2e-2)])
    df_out, info = apply_multi_read_locus_filter(df_features, df_tf, df_signatures, 0.01)

    assert not _hot_locus_kept(df_out, "m", 30_000)
    assert info["skipped_signatures"] == []


def test_apply_multi_read_locus_filter_skip_rule_ignores_reads_at_excluded_loci():
    """Matched reads at a locus excluded for matched (but kept for a control) must not count toward the rule.

    df_tf is built from reads at the union of all signatures' active loci, so such a read would raise
    the supported fraction from 19/1999 (0.95%) to 20/2000 (1%) and wrongly open the gate.
    """
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    n_loci, n_supported, excluded_pos = 2_000, 19, 1_999
    df_signatures = pd.DataFrame(
        [
            {"chrom": "chr1", "pos": i, "signature": "m", "signature_type": "matched", "coverage": 100.0}
            for i in range(n_loci)
        ]
        + [
            {
                "chrom": "chr1",
                "pos": excluded_pos,
                "signature": "syn0",
                "signature_type": "db_control",
                "coverage": 100.0,
            }
        ]
    ).set_index(["chrom", "pos"])
    df_features = pd.DataFrame(
        [{"chrom": "chr1", "pos": i, "signature": "m", "signature_type": "matched"} for i in range(n_supported)]
        + [{"chrom": "chr1", "pos": excluded_pos, "signature": "m", "signature_type": "matched"}]
    ).set_index(["chrom", "pos"])
    corrected_coverage = (n_loci - 1) * 100.0 * 0.01  # active matched loci only; VAF ~ 1e-2
    df_tf = pd.DataFrame(
        [{"ctdna_vaf": 20 / corrected_coverage, "supporting_reads": 20, "corrected_coverage": corrected_coverage}],
        index=pd.MultiIndex.from_tuples([("matched", "m")], names=["signature_type", "signature"]),
    )
    excluded = {"m": pd.MultiIndex.from_tuples([("chr1", excluded_pos)], names=["chrom", "pos"])}

    _, info = apply_multi_read_locus_filter(
        df_features,
        df_tf,
        df_signatures,
        0.01,
        skip_min_vaf=1e-3,
        skip_min_supported_fraction=0.01,
        excluded_loci=excluded,
    )
    assert info["skipped_signatures"] == []

    # Without the exclusion the same data would (wrongly) pass the rule.
    _, info_no_excl = apply_multi_read_locus_filter(
        df_features, df_tf, df_signatures, 0.01, skip_min_vaf=1e-3, skip_min_supported_fraction=0.01
    )
    assert [s["signature"] for s in info_no_excl["skipped_signatures"]] == ["m"]


def test_apply_multi_read_locus_filter_removes_outlier_db_control_loci():
    """Synthetic (db_control) loci with unexpectedly many reads must be removed.

    The no-cap lambda estimation requires the outlier locus to be clearly extreme
    relative to the per-signature mean. Here syn0 has 1 background locus (1 read)
    and 1 hot locus (200 reads): λ ≈ 201/1000*1000 = 201; but the hot locus alone
    contributes ~99% of the read mass, so instead we design a scenario with many
    background loci so the average is low and the outlier stands out.

    syn0: 30 background loci with 1 read each + 1 hot locus with 1000 reads.
    total_reads = 1030, corr_cov = 1_000_000, vaf = 1030/1e6 = 1.03e-3,
    λ = 1.03e-3 * 1000 = 1.03
    P(X ≥ 1000 | Poi(1.03)) * 31 ≈ 0 → locus is an outlier and gets removed.
    """
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    # Build syn0 with many background loci so the hot locus is extreme
    n_background = 30
    hot_reads = 1000
    records = []
    # Matched signature (3 loci, 1 read each)
    for pos in [100, 200, 300]:
        records.append({"chrom": "chr1", "pos": pos, "signature": "sig1", "signature_type": "matched"})
    # syn0 db_control: background loci + hot locus
    for i in range(n_background):
        records.append({"chrom": f"chr{i + 2}", "pos": i, "signature": "syn0", "signature_type": "db_control"})
    for _ in range(hot_reads):
        records.append({"chrom": "chr1", "pos": 999, "signature": "syn0", "signature_type": "db_control"})

    df_features = pd.DataFrame(records).set_index(["chrom", "pos"])

    index = pd.MultiIndex.from_tuples(
        [("matched", "sig1"), ("db_control", "syn0")],
        names=["signature_type", "signature"],
    )
    df_tf = pd.DataFrame(
        {
            "ctdna_vaf": [1e-3, (n_background + hot_reads) / 1_000_000],
            "supporting_reads": [3, n_background + hot_reads],
            "corrected_coverage": [1000.0, 1_000_000.0],
        },
        index=index,
    )
    sig_entries = [
        {"chrom": "chr1", "pos": p, "signature": "sig1", "signature_type": "matched", "coverage": 1000.0}
        for p in [100, 200, 300]
    ]
    for i in range(n_background):
        sig_entries.append(
            {"chrom": f"chr{i + 2}", "pos": i, "signature": "syn0", "signature_type": "db_control", "coverage": 1000.0}
        )
    sig_entries.append(
        {"chrom": "chr1", "pos": 999, "signature": "syn0", "signature_type": "db_control", "coverage": 1000.0}
    )
    df_signatures_filt = pd.DataFrame(sig_entries).set_index(["chrom", "pos"])

    df_out, info = apply_multi_read_locus_filter(df_features, df_tf, df_signatures_filt, 0.01)

    # Outlier db_control locus must be removed
    assert info["n_filtered_db_control_loci"] >= 1
    remaining = df_out.reset_index()
    db_ctrl_hot = remaining[(remaining["pos"] == 999) & (remaining["signature_type"] == "db_control")]
    assert len(db_ctrl_hot) == 0, "db_control reads at hot locus should be removed"
    # Matched reads unaffected
    assert info["n_filtered_loci"] == 0


def test_apply_multi_read_locus_filter_never_removes_single_read_loci():
    """Single-read loci must never be filtered regardless of how low the TF estimate is."""
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    # corrected_coverage=1e8 → vaf=3/1e8=3e-8 → lambda=3e-5.
    # P(X>=1|Poi(3e-5))*1000 ≈ 0.03 < 0.05: single-read loci *would* be flagged
    # without the >=2 guard — confirming the guard is what protects them.
    records = [
        {"chrom": "chr1", "pos": 100, "signature": "sig1", "signature_type": "matched"},
        {"chrom": "chr1", "pos": 200, "signature": "sig1", "signature_type": "matched"},
        {"chrom": "chr1", "pos": 300, "signature": "sig1", "signature_type": "matched"},
    ]
    df_features_filt = pd.DataFrame(records).set_index(["chrom", "pos"])

    df_tf = pd.DataFrame(
        [{"ctdna_vaf": 3e-8, "supporting_reads": 3, "corrected_coverage": 1e8}],
        index=pd.MultiIndex.from_tuples([("matched", "sig1")], names=["signature_type", "signature"]),
    )
    # 1000 signature loci → Bonferroni N=1000; features only cover 3 of them
    df_signatures_filt = pd.DataFrame(
        [
            {"chrom": "chr1", "pos": i, "signature": "sig1", "signature_type": "matched", "coverage": 1000.0}
            for i in range(1000)
        ]
    ).set_index(["chrom", "pos"])

    df_out, info = apply_multi_read_locus_filter(df_features_filt, df_tf, df_signatures_filt, 0.05)

    assert info["n_filtered_loci"] == 0, "Single-read loci must never be removed"
    assert len(df_out) == len(df_features_filt)


# ─────────────────────────────────────────────────────────────────────────────
# All-loci VAF estimation
# ─────────────────────────────────────────────────────────────────────────────


def test_apply_multi_read_filter_all_loci_vaf_estimation():
    """λ is estimated from all loci; a genuine outlier is still flagged.

    Setup: 2 background loci (1 read each) + 1 hot locus (100 reads).
      all_reads = 102, corrected_coverage = 100_000, mean_coverage = 1_000
      → vaf_estimate = 0.00102, λ = 1.02
    P(X ≥ 100 | Poisson(1.02)) × 3 ≈ 0  → flagged
    P(X ≥ 1   | Poisson(1.02)) × 3 ≈ 1.9 > 0.05 → NOT flagged
    """
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    df_features_filt, df_tf, df_signatures_filt = _make_multi_read_test_data()
    df_out, info = apply_multi_read_locus_filter(df_features_filt, df_tf, df_signatures_filt, 0.05)

    assert info["n_filtered_loci"] == 1
    remaining = df_out.index.get_level_values("pos").tolist()
    assert 100 not in remaining
    assert 200 in remaining and 300 in remaining


def test_apply_multi_read_locus_filter_high_tf_germline_outlier_detected():
    """At high TF (≈30%), a single locus with 2× expected reads is correctly removed.

    Setup: 200 background loci with 30 reads each (λ≈30) + 1 hot locus with 60 reads
    (2× the local background — a heterozygous germline SNP level of enrichment).
    Z≈(60-30)/sqrt(30)≈5.5, Bonferroni p≈7e-6 << 0.01 → removed.
    All 200 background loci survive; the local sliding-window model does not raise
    false alarms even though TF is high and the absolute read counts are large.
    """
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    n_loci = 200
    reads_per_locus = 30
    hot_reads = 2 * reads_per_locus  # 60 reads — 2× local background
    mean_cov = 100

    records = []
    for i in range(n_loci):
        for _ in range(reads_per_locus):
            records.append({"chrom": "chr1", "pos": i * 100, "signature": "sig1", "signature_type": "matched"})
    for _ in range(hot_reads):
        records.append({"chrom": "chr1", "pos": 99999, "signature": "sig1", "signature_type": "matched"})
    df_features = pd.DataFrame(records).set_index(["chrom", "pos"])

    corrected_coverage = (n_loci + 1) * float(mean_cov)
    total_reads = n_loci * reads_per_locus + hot_reads
    df_tf = pd.DataFrame(
        [
            {
                "ctdna_vaf": total_reads / corrected_coverage,
                "supporting_reads": total_reads,
                "corrected_coverage": corrected_coverage,
            }
        ],
        index=pd.MultiIndex.from_tuples([("matched", "sig1")], names=["signature_type", "signature"]),
    )
    sig_entries = [
        {"chrom": "chr1", "pos": i * 100, "signature": "sig1", "signature_type": "matched", "coverage": float(mean_cov)}
        for i in range(n_loci)
    ]
    sig_entries.append(
        {"chrom": "chr1", "pos": 99999, "signature": "sig1", "signature_type": "matched", "coverage": float(mean_cov)}
    )
    df_signatures_filt = pd.DataFrame(sig_entries).set_index(["chrom", "pos"])

    df_out, info = apply_multi_read_locus_filter(df_features, df_tf, df_signatures_filt, 0.01)

    assert info["n_filtered_loci"] == 1
    assert info["n_filtered_reads"] == hot_reads
    assert 99999 not in df_out.reset_index()["pos"].to_numpy()
    assert len(df_out) == n_loci * reads_per_locus


def test_apply_multi_read_locus_filter_aneuploid_amplified_region_preserved():
    """Sliding-window local VAF prevents false positives in an amplified chromosomal region.

    A matched signature spans two regions with very different copy numbers:
      - chr1 (diploid,   400 loci): 1 read/locus  → global λ≈11 reads/locus
      - chr2 (amplified,  90 loci): 50 reads/locus → 5× enriched over global background
      - chr2 hot locus (pos=9999):  100 reads      → 2× local background (germline het level)

    With a naive global Poisson(11) model every chr2 locus would be flagged
    (Z≈12.5, Bonferroni p≈0).  The sliding-window local VAF gives inner chr2
    loci λ_local≈50, so P(X≥50 | Poi(50))×491≈245 >> 0.01 — they are preserved.
    The hot locus at 100 reads has Z≈6.5 locally → Bonferroni p≈2e-8 → removed.

    The 10 boundary chr2 loci (positions 0–900) sit in the transition window and
    may be filtered; the assertion allows for up to 12 removals (10 boundary + hot).
    """
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    n_diploid = 400
    n_amplified = 90
    reads_diploid = 1
    reads_amplified = 50
    hot_reads = 2 * reads_amplified  # 100 reads — 2× local amplified background
    hot_pos = 9999
    mean_cov = 100

    records = []
    for i in range(n_diploid):
        records.append({"chrom": "chr1", "pos": i * 100, "signature": "sig1", "signature_type": "matched"})
    for i in range(n_amplified):
        for _ in range(reads_amplified):
            records.append({"chrom": "chr2", "pos": i * 100, "signature": "sig1", "signature_type": "matched"})
    for _ in range(hot_reads):
        records.append({"chrom": "chr2", "pos": hot_pos, "signature": "sig1", "signature_type": "matched"})
    df_features = pd.DataFrame(records).set_index(["chrom", "pos"])

    n_total_loci = n_diploid + n_amplified + 1  # +1 for hot locus
    corrected_coverage = n_total_loci * float(mean_cov)
    total_reads = n_diploid * reads_diploid + n_amplified * reads_amplified + hot_reads
    df_tf = pd.DataFrame(
        [
            {
                "ctdna_vaf": total_reads / corrected_coverage,
                "supporting_reads": total_reads,
                "corrected_coverage": corrected_coverage,
            }
        ],
        index=pd.MultiIndex.from_tuples([("matched", "sig1")], names=["signature_type", "signature"]),
    )
    sig_entries = [
        {"chrom": "chr1", "pos": i * 100, "signature": "sig1", "signature_type": "matched", "coverage": float(mean_cov)}
        for i in range(n_diploid)
    ]
    for i in range(n_amplified):
        sig_entries.append(
            {
                "chrom": "chr2",
                "pos": i * 100,
                "signature": "sig1",
                "signature_type": "matched",
                "coverage": float(mean_cov),
            }
        )
    sig_entries.append(
        {"chrom": "chr2", "pos": hot_pos, "signature": "sig1", "signature_type": "matched", "coverage": float(mean_cov)}
    )
    df_signatures_filt = pd.DataFrame(sig_entries).set_index(["chrom", "pos"])

    df_out, info = apply_multi_read_locus_filter(df_features, df_tf, df_signatures_filt, 0.01)

    remaining = df_out.reset_index()

    # True germline outlier must be removed
    assert hot_pos not in remaining.loc[remaining["chrom"] == "chr2", "pos"].to_numpy()

    # Inner amplified loci (position ≥ 1000, well past the chr1/chr2 boundary window)
    # must all be preserved — these are the loci the sliding-window protects.
    inner_chr2 = remaining[(remaining["chrom"] == "chr2") & (remaining["pos"] >= 1000) & (remaining["pos"] != hot_pos)]
    n_inner_chr2_loci = inner_chr2.groupby("pos").ngroups
    assert n_inner_chr2_loci == 80, f"Expected 80 inner chr2 loci preserved, got {n_inner_chr2_loci}"

    # Total removals: at most 10 boundary chr2 loci + 1 hot locus (global model would remove all 91)
    assert info["n_filtered_loci"] <= 12


@pytest.mark.parametrize(
    "tf,coverage,n_per_region",
    [
        (1e-4, 1000, 100),  # ultra-low TF (cfDNA MRD regime), deep coverage
        (0.20, 100, 50),  # moderate TF, moderate coverage, small signature
        (0.15, 200, 150),  # moderate TF, high coverage, large signature
        (0.15, 100, 100),  # moderate TF / coverage / signature
        (0.30, 50, 50),  # high TF, low coverage, small signature
        (0.30, 200, 150),  # high TF, high coverage, large signature
    ],
)
def test_apply_multi_read_locus_filter_aneuploid_parametric(tf, coverage, n_per_region):
    """Parametric sweep: filter behaviour across (TF, coverage, signature_size).

    Signature layout
    ----------------
    chr1 (diploid,    n_per_region loci): reads_diploid  = round(tf × coverage)
    chr2 (2× amplified, n_per_region loci): reads_amplified = 2 × reads_diploid
    chr2 hot locus (pos=999_999):          reads_hot      = 2 × reads_amplified
                                            (2× its local chr2 background — germline het level)

    Why 2× amplification is safe to NOT filter
    -------------------------------------------
    Global λ ≈ 1.5 × reads_diploid (chr1 and chr2 loci averaged).
    For any chr2 regular locus at reads_amplified = 2 × reads_diploid the
    Z-score against global λ is ≈ 0.5/√1.5 × √reads_diploid ≤ ~2σ, giving a
    Bonferroni p >> 0.01 for all tested n_per_region values — so even the global
    model would not flag them.  The sliding-window local VAF makes this even
    safer by correctly estimating λ_local ≈ reads_amplified for inner chr2 loci.

    Why the hot locus is always detected
    --------------------------------------
    reads_hot = max(2 × reads_amplified, round(0.5 × coverage)).
    At high TF this is 2× the local chr2 background (germline-het-level).
    At ultra-low TF (reads_amplified ≈ floor), the fallback to 0.5 × coverage
    models a realistic heterozygous germline variant (50% AF) which always
    stands out against λ ≈ reads_amplified (Bonferroni p ≈ 0).

    Assertions
    ----------
    1. Hot locus removed.
    2. Every chr2 amplified locus preserved (2× enrichment ≠ germline outlier).
    3. Every chr1 diploid locus preserved.
    4. Exactly 1 locus filtered.
    """
    from ugbio_mrd.mrd_utils import apply_multi_read_locus_filter

    reads_diploid = max(2, round(tf * coverage))
    reads_amplified = 2 * reads_diploid
    # at low TF the 2× local ratio is undetectable; fall back to a realistic germline het (50% AF)
    reads_hot = max(2 * reads_amplified, round(0.5 * coverage))
    hot_pos = 999_999

    records = []
    for i in range(n_per_region):
        for _ in range(reads_diploid):
            records.append({"chrom": "chr1", "pos": i * 100, "signature": "sig1", "signature_type": "matched"})
    for i in range(n_per_region):
        for _ in range(reads_amplified):
            records.append({"chrom": "chr2", "pos": i * 100, "signature": "sig1", "signature_type": "matched"})
    for _ in range(reads_hot):
        records.append({"chrom": "chr2", "pos": hot_pos, "signature": "sig1", "signature_type": "matched"})
    df_features = pd.DataFrame(records).set_index(["chrom", "pos"])

    n_total_loci = 2 * n_per_region + 1
    corrected_coverage = n_total_loci * float(coverage)
    total_reads = n_per_region * reads_diploid + n_per_region * reads_amplified + reads_hot
    df_tf = pd.DataFrame(
        [
            {
                "ctdna_vaf": total_reads / corrected_coverage,
                "supporting_reads": total_reads,
                "corrected_coverage": corrected_coverage,
            }
        ],
        index=pd.MultiIndex.from_tuples([("matched", "sig1")], names=["signature_type", "signature"]),
    )
    sig_entries = [
        {"chrom": "chr1", "pos": i * 100, "signature": "sig1", "signature_type": "matched", "coverage": float(coverage)}
        for i in range(n_per_region)
    ]
    for i in range(n_per_region):
        sig_entries.append(
            {
                "chrom": "chr2",
                "pos": i * 100,
                "signature": "sig1",
                "signature_type": "matched",
                "coverage": float(coverage),
            }
        )
    sig_entries.append(
        {"chrom": "chr2", "pos": hot_pos, "signature": "sig1", "signature_type": "matched", "coverage": float(coverage)}
    )
    df_signatures_filt = pd.DataFrame(sig_entries).set_index(["chrom", "pos"])

    df_out, info = apply_multi_read_locus_filter(df_features, df_tf, df_signatures_filt, 0.01)
    remaining = df_out.reset_index()

    tag = f"tf={tf}, cov={coverage}, n={n_per_region}, reads_dip={reads_diploid}"

    # 1. True outlier removed
    assert (
        hot_pos not in remaining.loc[remaining["chrom"] == "chr2", "pos"].to_numpy()
    ), f"Hot locus not filtered — {tag}"

    # 2. All amplified chr2 regular loci preserved
    chr2_remaining = set(map(int, remaining.loc[remaining["chrom"] == "chr2", "pos"].unique())) - {hot_pos}
    expected_chr2 = {i * 100 for i in range(n_per_region)}
    assert (
        chr2_remaining == expected_chr2
    ), f"Amplified chr2 loci incorrectly filtered — {tag}, missing={expected_chr2 - chr2_remaining}"

    # 3. All diploid chr1 loci preserved
    chr1_remaining = set(map(int, remaining.loc[remaining["chrom"] == "chr1", "pos"].unique()))
    assert chr1_remaining == {i * 100 for i in range(n_per_region)}, f"Diploid chr1 loci incorrectly filtered — {tag}"

    # 4. Exactly 1 locus (the hot one) filtered
    assert info["n_filtered_loci"] == 1, f"Expected 1 filtered locus, got {info['n_filtered_loci']} — {tag}"
    assert (
        info["n_filtered_reads"] == reads_hot
    ), f"Expected {reads_hot} filtered reads, got {info['n_filtered_reads']} — {tag}"


def test_write_filtered_signature_vcf_selects_source_records_and_sorts(tmp_path):
    """
    Records are selected by source-record identity (not by chrom/pos/ref/alt), the output is sorted
    by contig and position even for contigs missing from the header, and a .vcf compressed by
    read_signature is found.
    """
    import pysam
    from ugbio_mrd.mrd_utils import read_signature, write_filtered_signature_vcf

    vcf_lines = [
        "##fileformat=VCFv4.2",
        "##contig=<ID=chr1,length=1000>",  # chr2 is intentionally missing from the header
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
        "chr1\t200\t.\tT\tC\t200\tPASS\t.",
        "chr2\t50\t.\tG\tA\t200\tPASS\t.",
        "chr1\t100\t.\tA\tG\t50\tPASS\t.",
        "chr1\t100\t.\tA\tG\t200\tPASS\t.",
    ]
    input_vcf = tmp_path / "sig.vcf"
    input_vcf.write_text("\n".join(vcf_lines) + "\n")
    # Mimic read_signature's _safe_tabix_index on an unsorted VCF: compressed to .vcf.gz, original removed
    pysam.tabix_compress(str(input_vcf), f"{input_vcf}.gz")
    input_vcf.unlink()

    df_sig = read_signature(f"{input_vcf}.gz", return_dataframes=True)
    df_kept = df_sig.query("qual > 100")  # drops one of the two identical chr1:100 A>G records
    output_vcf = tmp_path / "final.vcf.gz"
    n_written = write_filtered_signature_vcf(str(input_vcf), df_kept, str(output_vcf), filters_description="qual>100")

    with pysam.VariantFile(str(output_vcf)) as vcf:
        records = [(r.chrom, r.pos, r.ref, r.alts[0], r.qual) for r in vcf]
    assert n_written == len(df_kept) == 3
    assert records == [("chr1", 100, "A", "G", 200), ("chr1", 200, "T", "C", 200), ("chr2", 50, "G", "A", 200)]
    assert Path(f"{output_vcf}.tbi").exists()
