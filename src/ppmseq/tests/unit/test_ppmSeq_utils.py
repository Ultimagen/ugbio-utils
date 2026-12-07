import pickle
from os.path import join as pjoin
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysam
import pytest
from ugbio_ppmseq.ppmSeq_utils import (
    ET_TAG,
    MAX_MISSING_ST_WARNINGS,
    SORTER_STATS_KEYS_TO_SHOW,
    SR_TAG,
    ST_TAG,
    TM_TAG,
    PpmseqAdapterVersions,
    PpmseqCategories,
    PpmseqStrandVcfAnnotator,
    adapter_version_has_end_tag,
    add_strand_ratios_and_categories_to_featuremap,
    all_reads_have_sr_tag,
    build_headline_table,
    collect_statistics,
    get_strand_ratio_category_concordance,
    group_trimmer_histogram_by_strand_ratio_category,
    has_sr_tag,
    plot_read_length_overall,
    plot_sr_by_et,
    plot_sr_histogram,
    plot_strand_ratio_category,
    plot_strand_ratio_category_concordnace,
    ppmseq_qc_analysis,
    read_tags_from_subsampled_sam,
    read_trimmer_failure_codes_ppmseq,
)

inputs_dir = Path(__file__).parent.parent / "resources"
subsampled_sam = inputs_dir / "ppmseq_sr_tag" / "Z0263_sample.sam.gz"
subsampled_sam_no_sr = inputs_dir / "ppmseq_sr_tag" / "Z0263_sample_no_sr.sam.gz"
input_featuremap_legacy_v5 = inputs_dir / "333_CRCs_39_legacy_v5.featuremap.single_substitutions.subsample.vcf.gz"
expected_output_featuremap_legacy_v5 = (
    inputs_dir / "333_CRCs_39_legacy_v5.featuremap.single_substitutions.subsample.with_strand_ratios.vcf.gz"
)
trimmer_failure_codes_csv_ppmseq_v1_incl_failed_rsq = (
    inputs_dir / "412884-L6860-Z0293-CATGTGAGCGGTGAT_trimmer-failure_codes.csv"
)
trimmer_failure_codes_csv_ppmseq_plus = (
    inputs_dir / "603411-L16089-Z0375-CATGCTGAATGTGTGAT_ppmSeq_plus_v8_9_trimmer-failure_codes.csv"
)
sorter_stats_csv = inputs_dir / "ppmseq_sr_tag" / "Z0263_sorter_stats.csv"


def _compare_vcfs(vcf_file1, vcf_file2):
    def extract_header(vcf_file):
        with pysam.VariantFile(vcf_file) as vcf:
            return vcf.header

    def extract_records(vcf_file):
        with pysam.VariantFile(vcf_file) as vcf:
            return list(vcf)

    def compare_headers(h1, h2):
        return set(str(h1).split("\n")).symmetric_difference(set(str(h2).split("\n")))

    def compare_records(r1, r2):
        return {str(r) for r in r1}.symmetric_difference({str(r) for r in r2})

    assert not compare_headers(extract_header(vcf_file1), extract_header(vcf_file2))
    assert not compare_records(extract_records(vcf_file1), extract_records(vcf_file2))


def test_read_trimmer_failure_codes_ppmseq():
    df_trimmer_failure_codes, df_metrics = read_trimmer_failure_codes_ppmseq(
        trimmer_failure_codes_csv_ppmseq_v1_incl_failed_rsq
    )
    # sanity: RSQ-failed reads are excluded from the read total before normalization.
    assert df_trimmer_failure_codes["total_read_count"].to_numpy()[0] == 1098118853
    # Regression: normalization of the per-category PCT columns (adapter-dimer fraction
    # is a critical QC metric per the review).
    assert np.isclose(df_metrics.loc["PCT_failed_adapter_dimers", "value"], 0.068886, atol=1e-4)
    # 7 non-RSQ failure rows sum to 7,666,299 of 1,267,433,062 - 169,314,209 RSQ = 1,098,118,853.
    assert df_metrics.loc["PCT_failed_total", "value"] == pytest.approx(100 * 7666299 / 1098118853)
    assert df_metrics.loc["PCT_failed_total", "value"] == pytest.approx(0.698130, abs=1e-6)


def test_read_trimmer_failure_codes_ppmseq_plus_failed_total():
    df_trimmer_failure_codes, df_metrics = read_trimmer_failure_codes_ppmseq(trimmer_failure_codes_csv_ppmseq_plus)
    # The two "no trimming" rows (st-tag continue chain) are not rejections and must not count.
    assert "no trimming" not in set(df_trimmer_failure_codes["format"])
    # Only 200,764 "insert too short" reads rejected, of 95,990,888 - 14,932,854 RSQ = 81,058,034
    # (= sorter PF_Barcode_reads; matches sorter PCT_PF_Unmatched_Barcode_reads 0.2476793355).
    assert df_trimmer_failure_codes.loc[("total", "total"), "failed_read_count"] == 200764
    assert df_trimmer_failure_codes.loc[("total", "total"), "total_read_count"] == 81058034
    assert df_metrics.loc["PCT_failed_total", "value"] == pytest.approx(100 * 200764 / 81058034)
    assert df_metrics.loc["PCT_failed_total", "value"] == pytest.approx(0.2476793355, abs=1e-9)
    assert df_metrics.loc["PCT_failed_adapter_dimers", "value"] == pytest.approx(0.2476793355, abs=1e-9)


def test_read_trimmer_failure_codes_ppmseq_plus_no_rejections(tmp_path):
    # Only RSQ and "no trimming" rows: nothing is rejected, so the total is 0% rather than an IndexError.
    csv = tmp_path / "no_rejections_trimmer-failure_codes.csv"
    csv.write_text(
        "read group,code,format,segment,reason,failed read count,total read count\n"
        "Z0375,10008,ppmSeq_plus_v8_9,insert,rsq file,14932854,95990888\n"
        "Z0375,20006,no trimming,insert,comparison failed,80841040,80857270\n"
    )
    df_trimmer_failure_codes, df_metrics = read_trimmer_failure_codes_ppmseq(str(csv))
    assert df_trimmer_failure_codes.loc[("total", "total"), "failed_read_count"] == 0
    assert df_trimmer_failure_codes.loc[("total", "total"), "total_read_count"] == 95990888 - 14932854
    assert df_metrics.loc["PCT_failed_total", "value"] == 0
    assert df_metrics.loc["PCT_failed_adapter_dimers", "value"] == 0


def test_read_trimmer_failure_codes_ppmseq_plus_continuation_only(tmp_path):
    csv = tmp_path / "continuation_only_trimmer-failure_codes.csv"
    csv.write_text(
        "read group,code,format,segment,reason,failed read count,total read count\n"
        "Z0375,20006,no trimming,insert,comparison failed,80841040,80857270\n"
        "Z0375,30006,no trimming,insert,comparison failed,59111577,80841040\n"
    )
    df_trimmer_failure_codes, df_metrics = read_trimmer_failure_codes_ppmseq(str(csv))
    assert df_trimmer_failure_codes.loc[("total", "total"), "failed_read_count"] == 0
    assert df_trimmer_failure_codes.loc[("total", "total"), "total_read_count"] == 80857270
    assert df_metrics.loc["PCT_failed_total", "value"] == 0


def test_read_tags_from_subsampled_sam():
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    assert len(df_reads) > 0
    assert set(df_reads.columns) >= {
        SR_TAG,
        ST_TAG,
        ET_TAG,
        TM_TAG,
        "count",
        "is_aligned",
        "strand_ratio_category_start",
        "strand_ratio_category_end",
    }
    # Every ppmSeq read produced by the current pipeline carries an st tag; matched reads
    # missing it fall back to UNDETERMINED (see read_tags_from_subsampled_sam), so here we
    # only see valid categories.
    assert df_reads[ST_TAG].isin(["PLUS", "MINUS", "MIXED", "UNDETERMINED"]).all()
    # sr is nominally in [0, 1]; calibration can produce a small out-of-range tail.
    assert df_reads[SR_TAG].between(-1, 2).all()
    assert df_reads[SR_TAG].between(0, 1).mean() > 0.99
    # Fixture contains both aligned and unaligned reads — the new read-length plot
    # relies on this split.
    assert df_reads["is_aligned"].any()
    assert (~df_reads["is_aligned"]).any()


def test_read_tags_is_aligned_column(tmp_path):
    """Build a tiny SAM with one mapped and one unmapped record and assert the is_aligned
    column reflects the flag correctly."""
    sam_content = (
        "@HD\tVN:1.6\n"
        "@SQ\tSN:chr1\tLN:100\n"
        "@RG\tID:test\n"
        # Mapped read (flag 0x00): aligned.
        "r1\t0\tchr1\t1\t60\t4M\t*\t0\t0\tAAAA\t!!!!\tRG:Z:test\tsr:f:0.5\tst:Z:MIXED\n"
        # Unmapped read (flag 0x04): unaligned.
        "r2\t4\t*\t0\t0\t*\t*\t0\t0\tAAAA\t!!!!\tRG:Z:test\tsr:f:0.1\tst:Z:MINUS\n"
    )
    sam_file = tmp_path / "two_reads.sam"
    sam_file.write_text(sam_content)
    df_reads = read_tags_from_subsampled_sam(str(sam_file))
    assert len(df_reads) == 2
    # Preserve the order of records in the SAM.
    assert df_reads.iloc[0]["is_aligned"] is np.True_ or df_reads.iloc[0]["is_aligned"] is True
    assert df_reads.iloc[1]["is_aligned"] is np.False_ or df_reads.iloc[1]["is_aligned"] is False


def test_read_tags_from_subsampled_sam_no_sr():
    """Fixture identical to Z0263_sample.sam.gz but with every sr tag stripped — the reader
    must still succeed, leave sr as NaN, and has_sr_tag() must return False."""
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam_no_sr))
    assert len(df_reads) > 0
    assert df_reads[SR_TAG].isna().all()
    assert not has_sr_tag(df_reads)
    # The non-sr tags should still be populated exactly like the source fixture.
    assert df_reads[ST_TAG].isin(["PLUS", "MINUS", "MIXED", "UNDETERMINED"]).all()


def test_has_sr_tag_true_on_full_fixture():
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    assert has_sr_tag(df_reads)


def test_has_sr_tag_vs_all_reads_have_sr_tag():
    """has_sr_tag == any; all_reads_have_sr_tag == every. A partially-populated sr column
    must return True for the former and False for the latter — that's the whole point of
    splitting the two booleans."""
    df_full = read_tags_from_subsampled_sam(str(subsampled_sam))
    df_none = read_tags_from_subsampled_sam(str(subsampled_sam_no_sr))
    # Build a partial dataframe by zeroing sr on one row.
    df_partial = df_full.copy()
    df_partial.loc[df_partial.index[0], SR_TAG] = float("nan")
    assert has_sr_tag(df_full) and all_reads_have_sr_tag(df_full)
    assert not has_sr_tag(df_none) and not all_reads_have_sr_tag(df_none)
    assert has_sr_tag(df_partial) and not all_reads_have_sr_tag(df_partial)


def test_read_tags_drops_unmatched_reads(tmp_path):
    """Reads with rg=unmatched (Trimmer failures routed to the unmatched read group) must
    be filtered out before any QC is computed. They never received ppmSeq tag calls so
    leaving them in would either raise KeyError on st or skew Section 1 denominators. Note
    the failure read group is the lowercase rg tag set by Trimmer, distinct from the SAM
    RG read group."""
    sam_content = (
        "@HD\tVN:1.6\n"
        "@SQ\tSN:chr1\tLN:100\n"
        "@RG\tID:Z0263\n"
        # Matched read with full tags.
        "r1\t4\t*\t0\t0\t*\t*\t0\t0\tAAAA\t!!!!\tRG:Z:Z0263\trg:Z:Z0263\tsr:f:0.5\tst:Z:MIXED\n"
        # Unmatched read — no ppmSeq tags. Must be skipped, not raise KeyError on st.
        "r2\t4\t*\t0\t0\t*\t*\t0\t0\tAAAA\t!!!!\tRG:Z:Z0263\trg:Z:unmatched\n"
    )
    sam_file = tmp_path / "mixed.sam"
    sam_file.write_text(sam_content)
    df_reads = read_tags_from_subsampled_sam(str(sam_file))
    assert len(df_reads) == 1
    assert df_reads.iloc[0][ST_TAG] == "MIXED"


def test_read_tags_matched_read_missing_st_is_undetermined_not_fatal(tmp_path, caplog):
    """A matched read (RG != unmatched) missing st must NOT abort the report (DATA-9835).
    It is kept with st=UNDETERMINED and a warning is logged."""
    sam_content = (
        "@HD\tVN:1.6\n"
        "@SQ\tSN:chr1\tLN:100\n"
        "@RG\tID:test\n"
        # good read: has sr, st
        "r1\t4\t*\t0\t0\t*\t*\t0\t0\tAAAA\t!!!!\tRG:Z:test\tsr:f:0.5\tst:Z:MIXED\n"
        # anomalous matched read: has sr but no st (DATA-9834 leak)
        "r2\t4\t*\t0\t0\t*\t*\t0\t0\tAAAA\t!!!!\tRG:Z:test\tsr:f:0.7\n"
    )
    sam_file = tmp_path / "missing_st.sam"
    sam_file.write_text(sam_content)
    with caplog.at_level("WARNING"):
        df_reads = read_tags_from_subsampled_sam(str(sam_file))
    # Both reads are kept; the anomalous one becomes UNDETERMINED.
    assert len(df_reads) == 2
    assert sorted(df_reads[ST_TAG]) == ["MIXED", PpmseqCategories.UNDETERMINED.value]
    assert any("missing the st tag" in r.message for r in caplog.records)


def test_read_tags_missing_st_summary_warning_above_cap(tmp_path, caplog):
    """Beyond MAX_MISSING_ST_WARNINGS individual warnings, a single summary warning with the
    total count is emitted (DATA-9835)."""
    header = "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:100\n@RG\tID:test\n"
    n_missing = MAX_MISSING_ST_WARNINGS + 3
    reads = "".join(f"r{i}\t4\t*\t0\t0\t*\t*\t0\t0\tAAAA\t!!!!\tRG:Z:test\tsr:f:0.5\n" for i in range(n_missing))
    sam_file = tmp_path / "many_missing_st.sam"
    sam_file.write_text(header + reads)
    with caplog.at_level("WARNING"):
        df_reads = read_tags_from_subsampled_sam(str(sam_file))
    assert len(df_reads) == n_missing
    assert (df_reads[ST_TAG] == PpmseqCategories.UNDETERMINED.value).all()
    # Exactly MAX_MISSING_ST_WARNINGS per-read warnings + 1 summary warning.
    per_read = [r for r in caplog.records if "is missing the st tag" in r.message]
    summary = [r for r in caplog.records if f"{n_missing} matched reads were missing" in r.message]
    assert len(per_read) == MAX_MISSING_ST_WARNINGS
    assert len(summary) == 1


def test_read_tags_no_missing_st_emits_no_warning(tmp_path, caplog):
    """When every matched read has st, nothing is warned (DATA-9835)."""
    sam_content = (
        "@HD\tVN:1.6\n"
        "@SQ\tSN:chr1\tLN:100\n"
        "@RG\tID:test\n"
        "r1\t4\t*\t0\t0\t*\t*\t0\t0\tAAAA\t!!!!\tRG:Z:test\trg:Z:test\tsr:f:0.5\tst:Z:MIXED\n"
        # unmatched read legitimately has no st — must not trigger a warning
        "r2\t4\t*\t0\t0\t*\t*\t0\t0\tAAAA\t!!!!\tRG:Z:test\trg:Z:unmatched\n"
    )
    sam_file = tmp_path / "all_st.sam"
    sam_file.write_text(sam_content)
    with caplog.at_level("WARNING"):
        read_tags_from_subsampled_sam(str(sam_file))
    assert not any("st tag" in r.message for r in caplog.records)


def test_group_by_strand_ratio_category():
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    grouped = group_trimmer_histogram_by_strand_ratio_category(PpmseqAdapterVersions.V1, df_reads)
    assert "strand_ratio_category_start" in grouped.columns
    assert "strand_ratio_category_end" in grouped.columns
    # Counts across category columns equal the total number of reads.
    assert int(grouped["strand_ratio_category_start"].sum()) == len(df_reads)
    # PLUS/MINUS/MIXED should each contain a non-trivial share of reads.
    for cat in [PpmseqCategories.PLUS.value, PpmseqCategories.MINUS.value, PpmseqCategories.MIXED.value]:
        assert grouped.loc[cat, "strand_ratio_category_start"] > 0


def test_get_concordance_sums_to_one():
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    concordance, _concordance_no_unreached, consensus = get_strand_ratio_category_concordance(
        PpmseqAdapterVersions.V1, df_reads
    )
    # Both concordance and consensus series normalize to 1 across all cells.
    assert concordance.sum() == pytest.approx(1.0, abs=1e-6)
    assert consensus.sum() == pytest.approx(1.0, abs=1e-6)
    assert set(consensus.index) >= {"MIXED", "MINUS", "PLUS"}


def test_plot_sr_histogram(tmp_path):
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    plot_sr_histogram(df_reads, title="test", output_filename=str(tmp_path / "sr.png"))
    assert (tmp_path / "sr.png").exists()


def test_plot_sr_by_et(tmp_path):
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    plot_sr_by_et(df_reads, title="test", output_filename=str(tmp_path / "sr_by_et.png"))
    assert (tmp_path / "sr_by_et.png").exists()


def test_plot_strand_ratio_category(tmp_path):
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    plot_strand_ratio_category(
        PpmseqAdapterVersions.V1,
        df_reads,
        title="test",
        output_filename=str(tmp_path / "cat.png"),
    )
    assert (tmp_path / "cat.png").exists()


@pytest.mark.parametrize(
    ("adapter_version", "expected"),
    [
        ("v1", True),
        ("legacy_v5", True),
        ("Solaris2_ppmSeq", True),
        ("Solaris2_ppmSeq_plus", False),
        (PpmseqAdapterVersions.SOLARIS2_PPMSEQ_PLUS, False),
    ],
)
def test_adapter_version_has_end_tag(adapter_version, expected):
    assert adapter_version_has_end_tag(adapter_version) is expected


def test_adapter_version_has_end_tag_rejects_unknown():
    with pytest.raises(AssertionError):
        adapter_version_has_end_tag("Solaris2_ppmSeq_plus_v8.5")


def _legend_labels(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


@pytest.mark.parametrize(
    ("adapter_version", "expect_end_bars"),
    [("v1", True), ("Solaris2_ppmSeq", True), ("Solaris2_ppmSeq_plus", False)],
)
def test_plot_strand_ratio_category_end_bars_by_adapter_version(adapter_version, expect_end_bars):
    """ppmSeq_plus has no end loop, so the category plot must show the start-tag bars only."""
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    _, ax = plt.subplots()
    plot_strand_ratio_category(adapter_version, df_reads, ax=ax)
    labels = _legend_labels(ax)
    assert "Start tag strand ratio category" in labels
    assert ("End tag strand ratio category" in labels) is expect_end_bars
    plt.close("all")


def _category_bar_xticks(ax):
    """Return the x-axis tick labels actually rendered on a seaborn barplot."""
    return [t.get_text() for t in ax.get_xticklabels()]


def test_plot_strand_ratio_category_sr_present_drops_start_undetermined(tmp_path):
    """When sr is known to be present on every read, the sr cascade only emits
    MIXED/PLUS/MINUS on the start axis, so the start bars for UNDETERMINED should
    be suppressed. We force a row into the fixture where st=UNDETERMINED and
    verify the `sr_present=True` plot drops it."""
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    # Inject a visible UNDETERMINED start row so the suppression is observable.
    df_reads.loc[df_reads.index[0], "strand_ratio_category_start"] = PpmseqCategories.UNDETERMINED.value

    fig, (ax_off, ax_on) = plt.subplots(2, 1, figsize=(12, 6))
    plot_strand_ratio_category(PpmseqAdapterVersions.V1, df_reads, ax=ax_off, sr_present=False)
    plot_strand_ratio_category(PpmseqAdapterVersions.V1, df_reads, ax=ax_on, sr_present=True)
    fig.savefig(tmp_path / "cat_sr.png")

    # sr_present=False: UNDETERMINED still appears somewhere in the rendered bars.
    # sr_present=True: the Start-tag series for UNDETERMINED is masked, so seaborn only
    # draws the end-tag bar on the UNDETERMINED slot. We inspect each hue container directly.
    def _find_container(ax, hue_substring):
        legend = ax.get_legend()
        texts = [t.get_text() for t in legend.get_texts()] if legend is not None else []
        for cont, lbl in zip(ax.containers, texts, strict=False):
            if hue_substring.lower() in lbl.lower():
                return cont
        return None

    start_off = _find_container(ax_off, "Start")
    start_on = _find_container(ax_on, "Start")
    assert start_off is not None and start_on is not None
    # When sr is not claimed to be present, UNDETERMINED on start should be one bar
    # (possibly small but > 0 since we injected one row above).
    assert len(start_off) > len(start_on), (
        f"sr_present=True should drop at least one start-tag bar " f"(got {len(start_off)} off vs {len(start_on)} on)"
    )


def test_plot_strand_ratio_category_concordance_sr_present_drops_start_undetermined(tmp_path):
    """Same idea for the concordance heatmap: the start-axis (row index) UNDETERMINED
    row is dropped when sr_present=True, while the end-axis (column index) keeps it."""
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    # Make sure at least one read has st=UNDETERMINED so the base plot actually has a row
    # to drop.
    df_reads.loc[df_reads.index[0], "strand_ratio_category_start"] = PpmseqCategories.UNDETERMINED.value

    fig, (ax_off_a, ax_off_b, ax_on_a, ax_on_b) = plt.subplots(4, 1, figsize=(10, 20))
    plot_strand_ratio_category_concordnace(
        PpmseqAdapterVersions.V1, df_reads, axs=[ax_off_a, ax_off_b], sr_present=False
    )
    plot_strand_ratio_category_concordnace(PpmseqAdapterVersions.V1, df_reads, axs=[ax_on_a, ax_on_b], sr_present=True)
    fig.savefig(tmp_path / "concord_sr.png")
    # Each heatmap axes has y-tick labels that are the row categories.
    off_rows = [t.get_text() for t in ax_off_a.get_yticklabels()]
    on_rows = [t.get_text() for t in ax_on_a.get_yticklabels()]
    assert PpmseqCategories.UNDETERMINED.value in off_rows
    assert PpmseqCategories.UNDETERMINED.value not in on_rows
    # Columns (end-tag axis) still include UNDETERMINED regardless.
    on_cols = [t.get_text() for t in ax_on_a.get_xticklabels()]
    assert PpmseqCategories.UNDETERMINED.value in on_cols


def test_plot_read_length_overall(tmp_path):
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    out = tmp_path / "rl.png"
    plot_read_length_overall(df_reads, title="test", output_filename=str(out))
    assert out.exists()
    # The file is the two-line aligned/unaligned plot; confirm the PNG isn't empty.
    assert out.stat().st_size > 10000


def test_build_headline_table_contains_expected_rows(tmp_path):
    """End-to-end: collect_statistics writes the h5, build_headline_table assembles the
    row-ordered series with PCT_MIXED_start_tag first, PCT_failed_adapter_dimers next,
    and the sorter rows last (in SORTER_STATS_KEYS_TO_SHOW order)."""
    h5 = tmp_path / "stats.h5"
    collect_statistics(
        PpmseqAdapterVersions.V1,
        subsampled_sam=str(subsampled_sam),
        sorter_stats_csv=str(sorter_stats_csv),
        trimmer_failure_codes_csv=str(trimmer_failure_codes_csv_ppmseq_v1_incl_failed_rsq),
        output_filename=str(h5),
    )
    headline = build_headline_table(str(h5))
    assert headline.index[0] == "PCT_MIXED_start_tag"
    assert headline.index[1] == "PCT_failed_adapter_dimers"
    # Remaining rows are sorter keys, in canonical order (those present in the CSV).
    tail = list(headline.index[2:])
    expected_tail_order = [k for k in SORTER_STATS_KEYS_TO_SHOW if k in tail]
    assert tail == expected_tail_order


def test_plot_strand_ratio_category_concordance(tmp_path):
    df_reads = read_tags_from_subsampled_sam(str(subsampled_sam))
    plot_strand_ratio_category_concordnace(
        PpmseqAdapterVersions.V1,
        df_reads,
        title="test",
        output_filename=str(tmp_path / "concord.png"),
    )
    assert (tmp_path / "concord.png").exists()


def test_collect_statistics(tmp_path):
    out = tmp_path / "stats.h5"
    collect_statistics(
        PpmseqAdapterVersions.V1,
        subsampled_sam=str(subsampled_sam),
        output_filename=str(out),
    )
    with pd.HDFStore(str(out)) as store:
        keys = set(store.keys())
        shortlist = store["stats_shortlist"]
        mixed_reads_stats = store["mixed_reads_stats"]
        concordance = store["strand_ratio_category_concordance"]
    assert "/subsampled_reads" in keys
    assert "/strand_ratio_category_counts" in keys
    assert "/strand_ratio_category_concordance" in keys
    assert "/mixed_reads_stats" in keys
    # /stats_shortlist is the headline "Key metrics" Series — always leads with
    # PCT_MIXED_start_tag (and, when failure codes / sorter CSV are provided, appends
    # PCT_failed_adapter_dimers + the SORTER_STATS_KEYS_TO_SHOW rows).
    assert shortlist.index[0] == "PCT_MIXED_start_tag"
    # /mixed_reads_stats holds the full ppmSeq mixed-read metrics (PCT_MIXED_both_tags etc.),
    # which §7 of the report renders.
    assert "PCT_MIXED_both_tags" in mixed_reads_stats.index
    assert concordance.sum() == pytest.approx(1.0, abs=1e-6)


def test_collect_statistics_with_sorter_stats(tmp_path):
    """Sorter stats must be stored under /sorter_stats. Only the allow-listed keys from
    SORTER_STATS_KEYS_TO_SHOW should appear, in that order. /stats_shortlist is the
    headline Key-metrics Series: PCT_MIXED_start_tag, then the whitelisted sorter rows
    (in canonical order) when a sorter CSV is provided."""
    out = tmp_path / "stats_with_sorter.h5"
    collect_statistics(
        PpmseqAdapterVersions.V1,
        subsampled_sam=str(subsampled_sam),
        sorter_stats_csv=str(sorter_stats_csv),
        output_filename=str(out),
    )
    with pd.HDFStore(str(out)) as store:
        sorter_stats = store["sorter_stats"]
        shortlist = store["stats_shortlist"]
        mixed_reads_stats = store["mixed_reads_stats"]
    assert len(sorter_stats) > 0
    # /stats_shortlist leads with PCT_MIXED_start_tag; the full mixed-reads metrics live
    # in /mixed_reads_stats so §7 can display them without reformatting.
    assert shortlist.index[0] == "PCT_MIXED_start_tag"
    assert "PCT_MIXED_both_tags" in mixed_reads_stats.index
    # Sorter rows DO appear in /stats_shortlist when a sorter CSV is supplied (they are
    # part of the Key-metrics table).
    shortlist_indices = list(shortlist.index)
    for sorter_metric in sorter_stats.index:
        assert sorter_metric in shortlist_indices
    # All rows in sorter_stats are whitelisted keys; any row that isn't in the allow-list
    # must have been dropped.
    assert set(sorter_stats.index).issubset(set(SORTER_STATS_KEYS_TO_SHOW))
    # Rows appear in the order defined in SORTER_STATS_KEYS_TO_SHOW (filtered to those
    # present in the CSV).
    expected_order = [k for k in SORTER_STATS_KEYS_TO_SHOW if k in sorter_stats.index]
    assert list(sorter_stats.index) == expected_order
    # Sorter rows in /stats_shortlist preserve SORTER_STATS_KEYS_TO_SHOW order, after
    # the leading PCT_MIXED_start_tag row.
    sorter_tail = [m for m in shortlist_indices if m in set(SORTER_STATS_KEYS_TO_SHOW)]
    assert sorter_tail == expected_order


def test_ppmseq_qc_analysis(tmp_path):
    ppmseq_qc_analysis(
        PpmseqAdapterVersions.V1,
        subsampled_sam=str(subsampled_sam),
        output_path=str(tmp_path),
        output_basename="TEST_v1",
        generate_report=False,
    )
    assert (tmp_path / "TEST_v1.ppmSeq.applicationQC.h5").exists()


def test_ppmseq_qc_analysis_plus_keeps_hdf5_contents(tmp_path):
    """The ppmSeq_plus change is report-level only: the HDF5 bundle matches v1."""
    for adapter_version in ("v1", "Solaris2_ppmSeq_plus"):
        ppmseq_qc_analysis(
            adapter_version,
            subsampled_sam=str(subsampled_sam),
            output_path=str(tmp_path),
            output_basename=adapter_version,
            generate_report=False,
        )
    h5_v1, h5_plus = (tmp_path / f"{v}.ppmSeq.applicationQC.h5" for v in ("v1", "Solaris2_ppmSeq_plus"))
    with pd.HDFStore(h5_v1, "r") as s_v1, pd.HDFStore(h5_plus, "r") as s_plus:
        assert sorted(s_v1.keys()) == sorted(s_plus.keys())
        for key in s_v1.keys():
            obj_v1, obj_plus = s_v1[key], s_plus[key]
            if isinstance(obj_v1, pd.DataFrame):
                pd.testing.assert_frame_equal(obj_v1, obj_plus)
            else:
                pd.testing.assert_series_equal(obj_v1, obj_plus)


def test_add_strand_ratios_and_categories_to_featuremap(tmp_path):
    tmp_out_path = pjoin(tmp_path, "tmp_out.vcf.gz")
    add_strand_ratios_and_categories_to_featuremap(
        PpmseqAdapterVersions.LEGACY_V5,
        input_featuremap_vcf=input_featuremap_legacy_v5,
        output_featuremap_vcf=tmp_out_path,
    )
    _compare_vcfs(expected_output_featuremap_legacy_v5, tmp_out_path)


def test_pickle_an_annotator(tmp_path):
    annotator = PpmseqStrandVcfAnnotator(adapter_version="legacy_v5")
    with open(pjoin(tmp_path, "annotators_pickle"), "wb") as f:
        pickle.dump(annotator, f)
