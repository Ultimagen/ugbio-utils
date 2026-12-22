"""
call_cohort_cnvs and build_cohort_counts end to end on the synthetic cohort and sample of
src/cnv/tests/resources/cohort_cnv against the outputs of the R cn.mops paths (expected_*): the single-sample mode,
the cohort mode, and the BED accepted by process_cnvs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pysam
import pytest
from ugbio_cnv import cohort_builder, cohort_cnv_caller, process_cnvs
from ugbio_cnv.cohort_io import bin_table, read_cohort_parquet, write_cohort_parquet

RESOURCES = Path(__file__).parent.parent / "resources" / "cohort_cnv"


def run_call_cohort_cnvs(out_dir, *, mod: bool) -> pd.DataFrame:
    return cohort_cnv_caller.run(
        [
            "call_cohort_cnvs",
            "--bedgraph",
            str(RESOURCES / "sample.bedGraph.gz"),
            "--fasta-index",
            str(RESOURCES / "ref.fa.fai"),
            "--cohort",
            str(RESOURCES / "cohort.parquet"),
            "--ploidy",
            str(RESOURCES / "cohort_plus_sample.ploidy"),
            "--sample-name",
            "TEST",
            "--out-dir",
            str(out_dir),
            "--mod-cnv" if mod else "--no-mod-cnv",
        ]
    )


def read_bed(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None)


def recycled_bins() -> np.ndarray:
    """
    The chrX / chrY bins the R goldens set to 0 and call_cohort_cnvs does not: R applies the autosome index of the
    low-count bins (every sample < 1) to the whole genome, recycled, so the sex chromosome bins at the same positions
    are zeroed too. The chrX / chrY calls and these bins of the coverage BEDs are not compared with R.
    """
    cohort = read_cohort_parquet(str(RESOURCES / "cohort.parquet"))
    sample = pd.read_csv(RESOURCES / "expected_sample.win.bedGraph", sep="\t", header=None)
    x = np.column_stack([cohort.to_numpy(), sample[3].to_numpy()])
    chrom = bin_table(cohort)["chrom"].to_numpy()
    auto = ~np.isin(chrom, ["chrX", "chrY"])
    low = (x[auto] < 1).all(axis=1)
    return ~auto & low[np.arange(len(chrom)) % auto.sum()]


def as_r_calls(calls: pd.DataFrame) -> pd.DataFrame:
    """The calls with the columns of the R cn.mops calls CSVs (the goldens)."""
    return calls.rename(columns={"chrom": "seqnames"}).assign(width=calls["end"] - calls["start"] + 1, strand="*")


def autosomes(calls: pd.DataFrame) -> pd.DataFrame:
    return calls[~calls["seqnames"].isin(["chrX", "chrY"])].reset_index(drop=True)


def assert_cov_bed_matches_r(ours: pd.DataFrame, expected: pd.DataFrame) -> None:
    assert ours[[0, 1, 2, 3, 5]].equals(expected[[0, 1, 2, 3, 5]])
    recycled = recycled_bins()
    assert recycled.any()
    assert (expected.loc[recycled, 4] == 0).all()
    np.testing.assert_allclose(ours.loc[~recycled, 4], expected.loc[~recycled, 4], rtol=1e-12)


@pytest.mark.parametrize("mode", ["mod", "nomod"])
def test_call_cohort_cnvs_matches_r(tmp_path, mode):
    prefix = str(tmp_path / "TEST")
    ours = autosomes(as_r_calls(run_call_cohort_cnvs(tmp_path, mod=mode == "mod")))
    expected = autosomes(pd.read_csv(RESOURCES / f"expected_TEST.{mode}.cnvs.csv"))
    assert len(ours) > 5  # noqa: PLR2004
    cols = ["seqnames", "start", "end", "width", "strand", "sampleName", "CN"]
    assert ours[cols].equals(expected[cols])
    np.testing.assert_allclose(ours[["median", "mean"]], expected[["median", "mean"]], rtol=1e-10, atol=1e-12)

    bed = read_bed(f"{prefix}.cnvs.bed")
    bed = bed[~bed[0].isin(["chrX", "chrY"])]
    assert bed.to_numpy().tolist() == [[r.seqnames, r.start - 1, r.end, r.CN] for r in expected.itertuples()]

    for ours_bed, expected_bed in (
        ("TEST.cov.bed", "expected_TEST.cov.bed"),
        ("cohort.cov.bed", "expected_coverage.cohort.bed"),
    ):
        assert_cov_bed_matches_r(read_bed(tmp_path / ours_bed), read_bed(RESOURCES / expected_bed))
    raw = read_bed(f"{prefix}.raw.cov.bed")
    expected_raw = read_bed(RESOURCES / "expected_sample.win.bedGraph")
    np.testing.assert_array_equal(raw[4], expected_raw[3])  # the values of bedtools map


def test_call_cohort_cnvs_output_to_process_cnvs(tmp_path):
    """The CNV BED and coverage BEDs of call_cohort_cnvs are the process_cnvs inputs of the cn.mops WDL tasks."""
    prefix = str(tmp_path / "TEST")
    run_call_cohort_cnvs(tmp_path, mod=True)
    process_cnvs.run(
        [
            "process_cnvs",
            "--sample_name",
            "TEST",
            "--input_bed_file",
            f"{prefix}.cnvs.bed",
            "--min_cnv_length",
            "0",
            "--out_directory",
            str(tmp_path),
            "--sample_norm_coverage_file",
            f"{prefix}.cov.bed",
            "--cohort_avg_coverage_file",
            str(tmp_path / "cohort.cov.bed"),
            "--fasta_index_file",
            str(RESOURCES / "ref.fa.fai"),
        ]
    )
    vcfs = list(tmp_path.glob("*.vcf.gz"))
    assert len(vcfs) == 1
    with pysam.VariantFile(str(vcfs[0])) as v:
        recs = list(v)
    expected = pd.read_csv(RESOURCES / "expected_TEST.mod.cnvs.csv")
    assert len(recs) == len(expected)
    assert {r.info["SVTYPE"] for r in recs} == {"DEL", "DUP"}


def build_merged_cohort(tmp_path) -> str:
    """build_cohort_counts on the test sample (bins of the test cohort), merged into the cohort (the R merge step)."""
    fai = tmp_path / "ref.fa.fai"  # the cohort's bins end at the chromosome ends
    fai.write_text(
        "".join(
            f"{c}\t{n * 1000}\t0\t60\t61\n" for c, n in (("chr1", 2400), ("chr2", 1200), ("chrX", 1000), ("chrY", 300))
        )
    )
    sample = str(tmp_path / "test.parquet")
    cohort_builder.run(
        [
            "build_cohort_counts",
            "--bedgraphs",
            str(RESOURCES / "sample.bedGraph.gz"),
            "--sample-names",
            "TEST",
            "--fasta-index",
            str(fai),
            "--chromosomes",
            "chr1",
            "chr2",
            "chrX",
            "chrY",
            "--output",
            sample,
        ]
    )
    built = read_cohort_parquet(sample)
    expected = read_bed(RESOURCES / "expected_sample.win.bedGraph")  # bedtools map + convert_bedGraph_to_Granges.R
    bins = bin_table(built)
    assert bins["chrom"].tolist() == expected[0].tolist()
    assert (bins["start"] - 1).tolist() == expected[1].tolist()
    assert bins["end"].tolist() == expected[2].tolist()
    np.testing.assert_array_equal(built["TEST"], expected[3])
    cohort = read_cohort_parquet(str(RESOURCES / "cohort.parquet"))
    path = str(tmp_path / "merged.parquet")
    write_cohort_parquet(cohort.assign(TEST=built["TEST"].to_numpy()), path)
    return path


@pytest.mark.parametrize("mode", ["mod", "nomod"])
@pytest.mark.parametrize("width", [2, 3, 4, 5])
def test_cohort_mode_matches_r(tmp_path, mode, width):
    """Cohort mode (no --bedgraph): the calls of every sample, as cn.mops on the merged cohort in R (-minWidth)."""
    cohort = build_merged_cohort(tmp_path)
    out = tmp_path / "out"
    calls = cohort_cnv_caller.run(
        [
            "call_cohort_cnvs",
            "--cohort",
            cohort,
            "--ploidy",
            str(RESOURCES / "cohort_plus_sample.ploidy"),
            "--out-dir",
            str(out),
            "--mod-cnv" if mode == "mod" else "--no-mod-cnv",
            "--min-width",
            str(width),
        ]
    )
    expected = pd.read_csv(RESOURCES / f"expected_cohort.{mode}{'' if width == 2 else f'.w{width}'}.cnvs.csv")
    ours = as_r_calls(calls)
    key = ["sampleName", "seqnames", "start"]
    ours = autosomes(ours).sort_values(key, ignore_index=True)
    expected = autosomes(expected).sort_values(key, ignore_index=True)
    cols = ["seqnames", "start", "end", "width", "strand", "sampleName", "CN"]
    assert ours[cols].equals(expected[cols])
    np.testing.assert_allclose(ours[["median", "mean"]], expected[["median", "mean"]], rtol=1e-10, atol=1e-12)
    for ours_bed, expected_bed in (
        ("S03.cov.bed", "expected_S03.cov.bed"),
        ("TEST.cov.bed", "expected_TEST.cov.bed"),
        ("cohort.cov.bed", "expected_coverage.cohort.bed"),
    ):
        assert_cov_bed_matches_r(read_bed(out / ours_bed), read_bed(RESOURCES / expected_bed))


def test_call_cohort_cnvs_needs_both_sample_args(tmp_path):
    with pytest.raises(ValueError, match="both the bedgraph and the sample name"):
        cohort_cnv_caller.run(
            [
                "call_cohort_cnvs",
                "--cohort",
                "c.parquet",
                "--ploidy",
                "p",
                "--out-dir",
                str(tmp_path),
                "--sample-name",
                "S",
            ]
        )


def test_build_cohort_counts_checks_names(tmp_path):
    bg = str(RESOURCES / "sample.bedGraph.gz")
    with pytest.raises(ValueError, match="duplicated"):
        cohort_builder.build_cohort_counts([bg, bg], ["A", "A"], str(RESOURCES / "ref.fa.fai"), str(tmp_path / "c.pq"))
    with pytest.raises(ValueError, match="sample names"):
        cohort_builder.build_cohort_counts([bg], ["A", "B"], str(RESOURCES / "ref.fa.fai"), str(tmp_path / "c.pq"))


def test_build_cohort_counts_list_files_two_samples(tmp_path):
    """Two samples from list files, in parallel: each column is that sample's bin means, in the order of the lists."""
    bg_a = str(RESOURCES / "sample.bedGraph.gz")
    bg_b = tmp_path / "chr1_only.bedGraph"  # a different sample: the test sample's chr1 records only
    records = pd.read_csv(bg_a, sep="\t", header=None)
    records[records[0] == "chr1"].to_csv(bg_b, sep="\t", header=False, index=False)
    (tmp_path / "bedgraphs.txt").write_text(f"{bg_b}\n{bg_a}\n\n")  # blank lines ignored
    (tmp_path / "names.txt").write_text("B\nA\n")
    fai = str(RESOURCES / "ref.fa.fai")
    cohort_builder.run(
        ["build_cohort_counts", "--bedgraphs-list", str(tmp_path / "bedgraphs.txt")]
        + ["--sample-names-list", str(tmp_path / "names.txt"), "--fasta-index", fai, "--threads", "4"]
        + ["--chromosomes", "chr1", "chr2", "chrX", "chrY", "--output", str(tmp_path / "cohort.parquet")]
    )
    cohort = read_cohort_parquet(str(tmp_path / "cohort.parquet"))
    one = cohort_builder.build_cohort_counts(
        [bg_a], ["A"], fai, str(tmp_path / "a.parquet"), chromosomes=["chr1", "chr2", "chrX", "chrY"]
    )
    assert cohort.columns.tolist() == ["B", "A"]
    pd.testing.assert_series_equal(cohort["A"], one["A"])
    on_chr1 = bin_table(cohort)["chrom"].eq("chr1").to_numpy()
    np.testing.assert_array_equal(cohort["B"].to_numpy()[on_chr1], one["A"].to_numpy()[on_chr1])
    assert (cohort["B"].to_numpy()[~on_chr1] == 0).all()
    assert (cohort["A"].to_numpy()[~on_chr1] > 0).any()


def test_call_cohort_cnvs_bedgraphs_summed(tmp_path):
    bg = RESOURCES / "sample.bedGraph.gz"
    common = ["--cohort", str(RESOURCES / "cohort.parquet"), "--ploidy", str(RESOURCES / "cohort_plus_sample.ploidy")]
    common += ["--sample-name", "TEST", "--fasta-index", str(RESOURCES / "ref.fa.fai")]
    cohort_cnv_caller.run(["call_cohort_cnvs", *common, "--bedgraph", str(bg), "--out-dir", str(tmp_path / "one")])
    cohort_cnv_caller.run(
        ["call_cohort_cnvs", *common, "--bedgraph", str(bg), str(bg), "--out-dir", str(tmp_path / "two")]
    )
    one, two = (read_bed(tmp_path / d / "TEST.raw.cov.bed")[4] for d in ("one", "two"))
    np.testing.assert_allclose(two, 2 * one)  # the bin means of the two bedGraphs are summed


def test_call_cohort_cnvs_rebins_the_sample_with_the_cohort(tmp_path):
    """With --window-length, the sample's bin means are on the cohort's bins, then summed as the cohort's."""
    bg = RESOURCES / "sample.bedGraph.gz"
    common = ["--cohort", str(RESOURCES / "cohort.parquet"), "--ploidy", str(RESOURCES / "cohort_plus_sample.ploidy")]
    common += ["--sample-name", "TEST", "--bedgraph", str(bg), "--fasta-index", str(RESOURCES / "ref.fa.fai")]
    cohort_cnv_caller.run(["call_cohort_cnvs", *common, "--out-dir", str(tmp_path / "w1")])
    cohort_cnv_caller.run(["call_cohort_cnvs", *common, "--window-length", "2000", "--out-dir", str(tmp_path / "w2")])
    w1, w2 = (read_bed(tmp_path / d / "TEST.raw.cov.bed") for d in ("w1", "w2"))
    w1["pair"] = w1.groupby(0).cumcount() // 2
    expected = w1.groupby([0, "pair"], sort=False)[4].sum().to_numpy()
    np.testing.assert_allclose(w2[4].to_numpy(), expected)


def test_call_cohort_cnvs_bedgraph_needs_fasta_index(tmp_path):
    with pytest.raises(ValueError, match="fasta index"):
        cohort_cnv_caller.call_cohort_cnvs(
            str(RESOURCES / "cohort.parquet"),
            str(RESOURCES / "cohort_plus_sample.ploidy"),
            str(tmp_path),
            bedgraph=str(RESOURCES / "sample.bedGraph.gz"),
            sample_name="TEST",
        )
