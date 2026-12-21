"""The file formats of the cohort CNV caller: bedGraph means per bin (as bedtools map), cohort parquet, BED text."""

import gzip
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ugbio_cnv.cohort_io import (
    bedgraph_bin_means,
    bin_table,
    genome_bins,
    read_cohort_parquet,
    write_cohort_parquet,
)

RESOURCES = Path(__file__).parent.parent / "resources" / "cohort_cnv"

BINS = pd.DataFrame(
    {
        "chrom": ["chr1"] * 5 + ["chr2"] * 3,
        "start": [1, 1001, 2001, 3001, 4001, 1, 1001, 2001],
        "end": [1000, 2000, 3000, 4000, 5000, 1000, 2000, 2500],
    }
)
BEDGRAPH = """\
# a comment
chr1\t0\t10\t3
chr1\t10\t990\t5
chr1\t990\t1010\t7
chr1\t1010\t1500\t0.5
chr1\t2500\t4100\t12
chrUn_x\t0\t100\t99
chr2\t100\t200\t0
chr2\t200\t300\t1.25
chr2\t1999\t2001\t2e1
chr3\t0\t100\t4"""  # no newline at the end
# the reference of BEDGRAPH: its chromosomes in its order, some without bins (chrUn_x, chr3)
FAI = "chr1\t5000\t0\t60\t61\nchrUn_x\t100\t0\t60\t61\nchr2\t2500\t0\t60\t61\nchr3\t100\t0\t60\t61\n"
# bedtools map -a BINS -b BEDGRAPH -c 4 -o mean (records overlapping each bin, not length-weighted), the records with
# value 0 skipped (the 0 record of chr2; the 0.5 record of chr1 is kept)
EXPECTED = [5.0, (7 + 0.5) / 2, 12.0, 12.0, 12.0, 1.25, 20.0, 20.0]


@pytest.fixture
def fai(tmp_path) -> str:
    path = tmp_path / "ref.fa.fai"
    path.write_text(FAI)
    return str(path)


def write_bedgraph(path: Path, text: str, *, compress: str) -> str:
    if compress == "bgzip":
        path.write_text(text)
        subprocess.run(["bgzip", "-f", str(path)], check=True)
        return f"{path}.gz"
    if compress == "gzip":
        with gzip.open(f"{path}.gz", "wt") as f:
            f.write(text)
        return f"{path}.gz"
    path.write_text(text)
    return str(path)


@pytest.mark.parametrize("compress", ["plain", "gzip", "bgzip"])
def test_bedgraph_bin_means(tmp_path, fai, compress):
    if compress == "bgzip" and not shutil.which("bgzip"):
        pytest.skip("no bgzip")
    path = write_bedgraph(tmp_path / "s.bedGraph", BEDGRAPH, compress=compress)
    np.testing.assert_array_equal(bedgraph_bin_means(path, BINS, fai), EXPECTED)


def test_bedgraph_bin_means_unsorted_bins(tmp_path, fai):
    path = write_bedgraph(tmp_path / "s.bedGraph", BEDGRAPH, compress="plain")
    with pytest.raises(ValueError, match="bins must be sorted"):
        bedgraph_bin_means(path, BINS.iloc[[1, 0, 2, 3, 4, 5, 6, 7]], fai)
    with pytest.raises(ValueError, match="bins must be sorted"):
        bedgraph_bin_means(path, BINS.iloc[[0, 1, 5, 2, 3, 4, 6, 7]], fai)  # chr1 split by chr2
    with pytest.raises(ValueError, match="not in the order"):
        bedgraph_bin_means(path, BINS.iloc[[5, 6, 7, 0, 1, 2, 3, 4]], fai)  # chr2 before chr1


def test_bedgraph_bin_means_bins_not_in_fasta_index(tmp_path, fai):
    path = write_bedgraph(tmp_path / "s.bedGraph", BEDGRAPH, compress="plain")
    with pytest.raises(ValueError, match=r"no \['chr4'\]"):
        bedgraph_bin_means(path, pd.concat([BINS, pd.DataFrame({"chrom": ["chr4"], "start": [1], "end": [10]})]), fai)


@pytest.mark.parametrize(
    "text",
    [
        "chr1\t500\t600\t1\nchr1\t100\t200\t1\n",  # starts not sorted
        "chr2\t100\t200\t1\nchr1\t100\t200\t1\n",  # chromosomes not in the order of the fasta index
        "chr1\t100\t200\t1\nchrHLA\t0\t10\t1\n",  # a chromosome not in the fasta index (another reference)
    ],
)
def test_bedgraph_bin_means_unsorted(tmp_path, fai, text):
    path = write_bedgraph(tmp_path / "u.bedGraph", text, compress="plain")
    with pytest.raises(ValueError, match="pipe failed"):
        bedgraph_bin_means(path, BINS, fai)


@pytest.mark.parametrize("compress", ["plain", "bgzip"])
def test_bedgraph_bin_means_stops_after_the_last_bin(tmp_path, fai, compress):
    """Many lines after the last bin's chromosome (chr3): bedtools stops reading early, which is not an error."""
    if compress == "bgzip" and not shutil.which("bgzip"):
        pytest.skip("no bgzip")
    tail = "".join(f"chr3\t{i}\t{i + 1}\t1\n" for i in range(100)) * 3000  # ~5 MB, more than a pipe buffer
    path = write_bedgraph(tmp_path / "s.bedGraph", BEDGRAPH + "\n" + tail, compress=compress)
    np.testing.assert_array_equal(bedgraph_bin_means(path, BINS, fai), EXPECTED)


def test_bedgraph_bin_means_malformed_line(tmp_path, fai):
    """A record bedtools cannot read is an error."""
    bad = write_bedgraph(tmp_path / "b.bedGraph", "chr1\tx\t600\t1\nchr1\t20\t30\t4\n", compress="plain")
    with pytest.raises(ValueError, match="pipe failed"):
        bedgraph_bin_means(bad, BINS, fai)


def test_bedgraph_bin_means_number_forms(tmp_path, fai):
    """Depth written as .5, 5., 5e-1, +2E0 or 0.00 (skipped); header lines and chromosomes without bins skipped."""
    text = "track type=bedGraph\nchr1\t0\t10\t.5\nchr1\t10\t20\t5.\nchr1\t20\t30\t5e-1\nchr1\t30\t40\t0.00\n"
    text += "chr1\t1000\t1010\t+2E0\nchrUn_x\t0\t10\t9\n"
    path = write_bedgraph(tmp_path / "s.bedGraph", text, compress="plain")
    np.testing.assert_allclose(bedgraph_bin_means(path, BINS, fai)[:2], [(0.5 + 5.0 + 0.5) / 3, 2.0])


@pytest.mark.parametrize(
    "text",
    [
        "chr1\t0\t10\t0\n",  # only depth-0 lines
        "chrUn_x\t0\t10\t9\nchr3\t0\t100\t4\n",  # only chromosomes without bins
    ],
)
def test_bedgraph_bin_means_no_record(tmp_path, fai, text):
    """No record with depth > 0 on the chromosomes of the bins: an error, not an all-zero sample."""
    path = write_bedgraph(tmp_path / "s.bedGraph", text, compress="plain")
    with pytest.raises(ValueError, match="no record"):
        bedgraph_bin_means(path, BINS, fai)


def test_read_cohort_parquet():
    """The test cohort parquet holds the values of the R cohort (cohort.csv.gz, the input of the R goldens)."""
    cohort = read_cohort_parquet(str(RESOURCES / "cohort.parquet"))
    expected = pd.read_csv(RESOURCES / "cohort.csv.gz")
    bins = bin_table(cohort)
    assert bins.columns.tolist() == ["chrom", "start", "end"]
    assert (bins["chrom"].to_numpy() == expected["seqnames"].to_numpy()).all()
    assert (bins["start"].to_numpy() == expected["start"].to_numpy()).all()  # 1-based, as the GRanges
    assert (bins["end"].to_numpy() == expected["end"].to_numpy()).all()
    samples = [c for c in expected.columns if c not in ("seqnames", "start", "end", "width", "strand")]
    assert cohort.columns.tolist() == samples
    np.testing.assert_array_equal(cohort.to_numpy(), expected[samples].to_numpy())


def test_cohort_parquet_round_trip(tmp_path):
    cohort = BINS.assign(B=np.linspace(0, 1, len(BINS)), A=[1 / 3] * len(BINS)).set_index(["chrom", "start", "end"])
    path = str(tmp_path / "c.parquet")
    write_cohort_parquet(cohort, path)
    back = read_cohort_parquet(path)
    assert back.columns.tolist() == ["B", "A"]  # the order of the samples is kept
    pd.testing.assert_frame_equal(back, cohort, check_dtype=False, check_index_type=False)
    assert pd.read_parquet(path)["start"].tolist() == (BINS["start"] - 1).tolist()  # 0-based in the file


def test_cohort_parquet_errors(tmp_path):
    path = str(tmp_path / "c.parquet")
    pd.DataFrame({"start": [0], "chrom": ["chr1"], "end": [1000], "A": [1.0]}).to_parquet(path)
    with pytest.raises(ValueError, match="first columns"):
        read_cohort_parquet(path)
    bins = pd.MultiIndex.from_tuples([("chr1", 1, 1000)], names=["chrom", "start", "end"])
    with pytest.raises(ValueError, match="duplicated"):
        write_cohort_parquet(pd.DataFrame([[1.0, 2.0]], index=bins, columns=["A", "A"]), path)
    with pytest.raises(ValueError, match="indexed by"):
        write_cohort_parquet(pd.DataFrame({"chrom": ["chr1"], "start": [1], "end": [1000], "A": [1.0]}), path)


def test_genome_bins(tmp_path):
    fai = tmp_path / "ref.fa.fai"
    fai.write_text("chr1\t2500\t0\t60\t61\nchrUn\t50\t0\t60\t61\nchr2\t1000\t0\t60\t61\n")
    bins = genome_bins(str(fai), 1000, ["chr2", "chr1"])
    assert bins.to_numpy().tolist() == [
        ["chr2", 1, 1000],
        ["chr1", 1, 1000],
        ["chr1", 1001, 2000],
        ["chr1", 2001, 2500],
    ]
    assert genome_bins(str(fai), 1000)["chrom"].tolist() == ["chr1"] * 3 + ["chrUn", "chr2"]  # the fai order
    with pytest.raises(ValueError, match="chrX"):
        genome_bins(str(fai), 1000, ["chr1", "chrX"])
