"""Report table/figure assembly from a synthetic per-sample metrics table."""

import numpy as np
import pandas as pd
import pytest
from plotly.offline import get_plotlyjs
from ugbio_consensus import consensus_report, duplex_metrics


@pytest.fixture
def metrics_df():
    return pd.DataFrame(
        [
            {
                "sample": "S1",
                "PCT_duplicates": 34.85,
                "Mean_cvg": 19.49,
                "genome_mean_cvg": 10.5,
                "on_target_rate": 0.286,
                "target_mean_cvg": 236.2,
                f"{duplex_metrics.DUPLEX}_avg_family_size": 13.0,
                f"{duplex_metrics.SIMPLEX}_avg_family_size": 6.0,
                f"{duplex_metrics.DUPLEX}_coverage": 12.4,
                f"{duplex_metrics.SIMPLEX}_coverage": 16.9,
                "consensus_PCT_unhandled": 9.8,
                "consensus_PCT_dup_set_members": 90.2,
            },
            {
                "sample": "S2",
                "PCT_duplicates": 36.0,
                "Mean_cvg": 21.0,
                "genome_mean_cvg": 11.0,
                "on_target_rate": 0.30,
                "target_mean_cvg": 250.0,
                f"{duplex_metrics.DUPLEX}_avg_family_size": 14.0,
                f"{duplex_metrics.SIMPLEX}_avg_family_size": 6.5,
                f"{duplex_metrics.DUPLEX}_coverage": 13.0,
                f"{duplex_metrics.SIMPLEX}_coverage": 17.5,
                "consensus_PCT_unhandled": 10.2,
                "consensus_PCT_dup_set_members": 89.8,
            },
        ]
    )


def test_summarize_medians(metrics_df):
    summary = consensus_report.summarize(metrics_df)
    assert summary["PCT_duplicates"] == pytest.approx(35.425)
    assert summary[f"{duplex_metrics.DUPLEX}_avg_family_size"] == pytest.approx(13.5)


def test_generate_report_html(metrics_df, tmp_path):
    out = tmp_path / "report.html"
    result = consensus_report.generate_report(metrics_df, str(out), title="My Consensus Report")
    assert result == str(out)
    content = out.read_text()
    assert "My Consensus Report" in content
    assert "plotly" in content.lower()
    assert "1. Run summary" in content and "2. Per-sample metrics" in content
    assert "Consensus tool performance" in content
    assert "nf:i" in content and "nr:i" in content
    # median-across-samples table is on by default
    assert "Summary (median across samples)" in content


def test_generate_report_no_summary(metrics_df, tmp_path):
    # The input/singletons/consensus comparison has no meaningful cross-sample median,
    # so the summary table is suppressed there.
    out = tmp_path / "report_no_summary.html"
    consensus_report.generate_report(metrics_df, str(out), include_summary=False)
    content = out.read_text()
    assert "Summary (median across samples)" not in content
    assert "Per-sample metrics" in content


def test_sample_block_without_cram_parses(tmp_path):
    # A row that only reports alignment metrics (input / singletons CRAM) omits cram=.
    csv = tmp_path / "stats.csv"
    csv.write_text("metric,value\n")
    js = tmp_path / "stats.json"
    js.write_text("{}\n")
    sample = consensus_report._parse_sample_block(["name=input", f"sorter_stats_csv={csv}", f"sorter_stats_json={js}"])
    assert sample.name == "input"
    assert sample.cram is None
    assert sample.crai_path() is None


def test_sample_block_missing_required_key_raises(tmp_path):
    with pytest.raises(ValueError, match="sorter_stats_json"):
        consensus_report._parse_sample_block(["name=input", "sorter_stats_csv=x.csv"])


def test_consensus_table_absent_without_log(metrics_df):
    without_log = metrics_df.drop(columns=["consensus_PCT_unhandled", "consensus_PCT_dup_set_members"])
    assert consensus_report._consensus_metrics_table(without_log) is None


def test_run_summary_kpis_and_histograms(metrics_df):
    dup, sim, pt = duplex_metrics.DUPLEX, duplex_metrics.SIMPLEX, duplex_metrics.PASSED_THROUGH
    one = metrics_df.iloc[:1].assign(
        **{
            f"{dup}_n_molecules": 25,
            f"{sim}_n_molecules": 70,
            f"{pt}_n_molecules": 5,
            f"{dup}_mean_depth": 3.25,
            f"{sim}_mean_depth": 8.0,
            "consensus_total_reads": 1234567,
            "PF_Barcode_reads": 45678,
            "PCT_PF_Reads_aligned": 99.5,
            "consensus_unhandled": 2345,
            "consensus_dup_set_members": 456780,
            "consensus_single_strand_consensus": 45678,
            f"{dup}_n_reads": 100,
            f"{sim}_n_reads": 140,
            "duplex_scan_bp": 2_500_000,
        }
    )
    one.attrs[consensus_report._HISTOGRAMS_KEY] = {
        "S1": {"family_size": {dup: {4: 10, 6: 15}, sim: {2: 70}}, "depth": {dup: {0: 5, 3: 95}, sim: {8: 100}}}
    }
    page = consensus_report._run_summary_html(one)
    for value in (
        "2.5", "100", "25.0%", "13.0", "6.0", "1,234,567", "456,780", "2,345", "45,678", "10.0", "2.0 / 4.0",
        "3.2x", "8.0x", "99.50%",
    ):  # fmt: skip
        assert f"<b>{value}</b>" in page
    assert "Family size (raw reads of the molecule)" in page
    assert "Molecule depth over the scanned regions" in page

    # older tool versions split consensus reads into per-strand and duplex; a capped scan has no depth
    old = one.assign(consensus_duplex_consensus=4322, **{f"{dup}_mean_depth": np.nan, f"{sim}_mean_depth": np.nan})
    old.attrs[consensus_report._HISTOGRAMS_KEY] = {"S1": {"family_size": {sim: {2: 70}}, "depth": {dup: {}, sim: {}}}}
    page = consensus_report._run_summary_html(old)
    assert "<b>50,000</b>" in page
    assert "<b>-</b>" in page and "<b>-x</b>" not in page
    assert "Molecule depth over the scanned regions" not in page


def test_depth_histogram_is_binned():
    hists = {duplex_metrics.SIMPLEX: dict.fromkeys(range(1000), 1), duplex_metrics.DUPLEX: dict.fromkeys(range(300), 1)}
    fig = consensus_report.build_histogram_figure(hists, "t", "x", "y", percent=True, n_bins=40)
    simplex, duplex = fig.data
    # 99% cap of the simplex = 989 -> 1/2/5 x 10^k width 50 (<= 40 bins), shared by both classes
    assert simplex.width == duplex.width == 50
    assert len(simplex.x) == 20 and len(duplex.x) == 6
    assert sum(simplex.y) == pytest.approx(100)


def test_clip_histogram_folds_the_tail():
    x, counts, cap = consensus_report._clip_histogram({1: 50, 2: 49, 10: 1}, quantile=0.99)
    assert (x, counts, cap) == ([1, 2], [50, 50], 2)
    # uncovered bases (depth 0) are drawn but do not set the cap
    assert consensus_report._clip_histogram({0: 990, 5: 5, 8: 5}) == ([0, 5, 8], [990, 5, 5], 8)


@pytest.fixture
def targets_bed(tmp_path):
    path = tmp_path / "targets.bed"
    path.write_text(
        "track name=targets\nchr1\t100\t200\nchr20\t300\t400\nchr20\t500\t600\n",
        encoding="utf-8",
    )
    return str(path)


def test_bed_intervals_on_chrom_single(targets_bed):
    assert consensus_report.bed_intervals_on_chrom(targets_bed, "chr20") == [
        ("chr20", 300, 400),
        ("chr20", 500, 600),
    ]


def test_bed_intervals_on_chrom_none_keeps_every_contig(targets_bed):
    """``chrom=None`` is how --targets composes with --duplex-chrom all.

    Passing the literal "all" sentinel through would match no contig and silently
    yield an empty scan, so the caller must translate it to None.
    """
    assert consensus_report.bed_intervals_on_chrom(targets_bed, None) == [
        ("chr1", 100, 200),
        ("chr20", 300, 400),
        ("chr20", 500, 600),
    ]
    assert consensus_report.bed_intervals_on_chrom(targets_bed, consensus_report.DUPLEX_CHROM_ALL) == []


def test_report_embeds_plotlyjs_once_without_cdn(metrics_df, tmp_path):
    """The report is self-contained: plotly.js is inlined once and never fetched from a CDN."""
    out = tmp_path / "report.html"
    consensus_report.generate_report(metrics_df, str(out))
    # Read without newline translation: the bundle contains literal carriage returns.
    content = out.read_bytes().decode("utf-8")
    plotlyjs = get_plotlyjs()
    # Bundle header occurs once, and the full bundle is inlined verbatim at that point.
    assert content.count(plotlyjs[:200]) == 1
    start = content.index(plotlyjs[:200])
    embedded_verbatim = content[start : start + len(plotlyjs)] == plotlyjs
    assert embedded_verbatim
    # plotly.js itself mentions cdn.plot.ly (topojson default URL); nothing outside it may.
    outside_bundle = content[:start] + content[start + len(plotlyjs) :]
    assert "cdn.plot.ly" not in outside_bundle
    assert " src=" not in outside_bundle


def test_run_creates_output_parent_with_external_work_dir(metrics_df, tmp_path, monkeypatch):
    """--work-dir elsewhere must not leave the (new) output directory uncreated for the sidecar CSVs."""
    monkeypatch.setattr(consensus_report, "build_metrics_table", lambda *a, **k: metrics_df)
    output = tmp_path / "new" / "reports" / "run.html"
    consensus_report.run(
        [
            "consensus_report",
            "--reference",
            "/dev/null",
            "--cram",
            "s.cram",
            "--sorter-stats-csv",
            "s.csv",
            "--sorter-stats-json",
            "s.json",
            "--work-dir",
            str(tmp_path / "scratch"),
            "--output",
            str(output),
        ]
    )
    assert output.exists()
    assert (tmp_path / "new" / "reports" / "run_per_sample.csv").exists()
    assert (tmp_path / "new" / "reports" / "run_manifest.csv").exists()


def test_run_json_does_not_overwrite_an_input_of_the_same_stem(metrics_df, tmp_path, monkeypatch):
    monkeypatch.setattr(consensus_report, "build_metrics_table", lambda *a, **k: metrics_df)
    stats = tmp_path / "Z0315.json"
    stats.write_text("{}")
    argv = ["consensus_report", "--reference", "/dev/null", "--cram", "s.cram", "--sorter-stats-csv", "s.csv"]
    consensus_report.run([*argv, "--sorter-stats-json", str(stats), "--output", str(tmp_path / "Z0315.html")])
    assert stats.read_text() == "{}"
    assert (tmp_path / "Z0315_summary.json").exists()


def test_default_qc_regions_follow_the_duplex_scan(tmp_path):
    """QC regions default to the targets the duplex scan uses: on --duplex-chrom, or all of them when no target
    is on it or the scan is 'all'; explicit --qc-regions win."""
    from argparse import Namespace

    bed = tmp_path / "t.bed"
    bed.write_text("chr4\t100\t200\nchr12\t300\t400\n")

    def regions(**kw):
        args = Namespace(regions=None, contigs=None, targets=str(bed), duplex_chrom="chr20", reference=None)
        vars(args).update(kw)
        return consensus_report._default_qc_regions(args)

    assert regions() == ([str(bed)], None)
    assert regions(duplex_chrom="chr4") == ([str(bed)], ["chr4"])
    assert regions(duplex_chrom="all") == ([str(bed)], None)
    assert regions(regions=["chr1:1-10"]) == (["chr1:1-10"], None)
    assert regions(targets=None) == (["chr20:30000001-31000000"], None)
