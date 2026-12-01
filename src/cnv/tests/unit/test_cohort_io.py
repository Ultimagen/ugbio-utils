"""The file formats of the cohort CNV caller: bedGraph means per bin (as bedtools map), cohort parquet, BED text."""

import gzip
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ugbio_cnv import cohort_io
from ugbio_cnv.cohort_cnv_model import _exp
from ugbio_cnv.cohort_io import (
    _format_score,
    bedgraph_bin_means,
    genome_bins,
    read_cohort_parquet,
    write_cohort_parquet,
)
from ugbio_cnv.cohort_normalize import _median_is_zero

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
# bedtools map -a BINS -b BEDGRAPH -c 4 -o mean (records overlapping each bin, not length-weighted), the records with
# value 0 skipped (the 0 record of chr2; the 0.5 record of chr1 is kept)
EXPECTED = [5.0, (7 + 0.5) / 2, 12.0, 12.0, 12.0, 1.25, 20.0, 20.0]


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
def test_bedgraph_bin_means(tmp_path, compress):
    if compress == "bgzip" and not shutil.which("bgzip"):
        pytest.skip("no bgzip")
    path = write_bedgraph(tmp_path / "s.bedGraph", BEDGRAPH, compress=compress)
    np.testing.assert_array_equal(bedgraph_bin_means(path, BINS), EXPECTED)


def test_bedgraph_bin_means_chunk_boundaries(tmp_path, monkeypatch):
    """Lines split across reads give the same means."""
    path = write_bedgraph(tmp_path / "s.bedGraph", BEDGRAPH, compress="plain")
    for chunk in (32, 33, 47, 64):
        monkeypatch.setattr(cohort_io, "_CHUNK", chunk)
        np.testing.assert_array_equal(bedgraph_bin_means(path, BINS), EXPECTED)


def test_bedgraph_bin_means_bin_order(tmp_path):
    """Means are returned in the order of the bins, whatever the chromosome order."""
    path = write_bedgraph(tmp_path / "s.bedGraph", BEDGRAPH, compress="plain")
    order = [5, 6, 7, 0, 1, 2, 3, 4]
    np.testing.assert_array_equal(bedgraph_bin_means(path, BINS.iloc[order]), np.array(EXPECTED)[order])


def test_bedgraph_bin_means_errors(tmp_path):
    unsorted = write_bedgraph(tmp_path / "u.bedGraph", "chr1\t500\t600\t1\nchr1\t100\t200\t1\n", compress="plain")
    with pytest.raises(ValueError, match="not sorted"):
        bedgraph_bin_means(unsorted, BINS)
    bad = write_bedgraph(tmp_path / "b.bedGraph", "chr1\tx\t600\t1\n", compress="plain")
    with pytest.raises(ValueError, match="malformed"):
        bedgraph_bin_means(bad, BINS)
    with pytest.raises(ValueError, match="overlap"):
        bedgraph_bin_means(unsorted, BINS.iloc[[1, 0]])


@pytest.mark.parametrize(
    "line",
    [
        "chr1\t0\t10\n",  # no depth: the next line must not be taken as its depth
        "chr1\t0\t10\tBAD\n",
        "chr1\t0\t10\t\n",
        "chr1\t0\t10\t1e\n",
        "chr1\t0\t10\t1.5garbage\n",
        "chr1\t0\t10\t.\n",
        "chr1\t0\t10\t-\n",
        "chr1\t0 10\t3\n",
        "chr1\t0\n",
        "chr1\n",
    ],
)
def test_bedgraph_bin_means_malformed_line(tmp_path, line):
    bad = write_bedgraph(tmp_path / "b.bedGraph", line + "chr1\t20\t30\t4\n", compress="plain")
    with pytest.raises(ValueError, match="malformed"):
        bedgraph_bin_means(bad, BINS)


def test_bedgraph_bin_means_number_forms(tmp_path):
    """Depth written as .5, 5., 5e-1, with an extra column or with CRLF line ends."""
    text = "chr1\t0\t10\t.5\nchr1\t10\t20\t5.\r\nchr1\t20\t30\t5e-1\tx\nchr1\t1000\t1010\t+2E0\n"
    path = write_bedgraph(tmp_path / "s.bedGraph", text, compress="plain")
    np.testing.assert_allclose(bedgraph_bin_means(path, BINS)[:2], [(0.5 + 5.0 + 0.5) / 3, 2.0])


@pytest.mark.skipif(not shutil.which("bedtools"), reason="no bedtools")
def test_bedgraph_bin_means_match_bedtools(tmp_path):
    """Random records against bedtools map itself, values printed as bedtools prints them."""
    rng = np.random.default_rng(7)
    rows = []
    for chrom in ("chr1", "chr2"):
        pos = 0
        while pos < 5200:  # noqa: PLR2004
            length = int(rng.integers(1, 400))
            value = round(float(rng.uniform(1, 90)), int(rng.integers(0, 4)))  # > 0: the 0 records are skipped
            rows.append(f"{chrom}\t{pos}\t{pos + length}\t{value:g}")
            pos += length + int(rng.integers(0, 50))
    bg = write_bedgraph(tmp_path / "r.bedGraph", "\n".join(rows) + "\n", compress="plain")
    bed = tmp_path / "bins.bed"
    pd.DataFrame({"c": BINS.chrom, "s": BINS.start - 1, "e": BINS.end}).to_csv(bed, sep="\t", header=False, index=False)
    genome = tmp_path / "g.txt"
    genome.write_text("chr1\t10000\nchr2\t10000\n")
    out = subprocess.run(
        ["bedtools", "map", "-g", str(genome), "-a", str(bed), "-b", bg, "-c", "4", "-o", "mean"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    expected = [0.0 if v == "." else float(v) for v in (line.split("\t")[3] for line in out.splitlines())]
    np.testing.assert_array_equal(bedgraph_bin_means(bg, BINS), expected)


def test_read_cohort_parquet():
    """The test cohort parquet holds the values of the R cohort (cohort.csv.gz, the input of the R goldens)."""
    cohort = read_cohort_parquet(str(RESOURCES / "cohort.parquet"))
    expected = pd.read_csv(RESOURCES / "cohort.csv.gz")
    assert cohort.columns[:3].tolist() == ["chrom", "start", "end"]
    assert (cohort["chrom"].to_numpy() == expected["seqnames"].to_numpy()).all()
    assert (cohort["start"].to_numpy() == expected["start"].to_numpy()).all()  # 1-based, as the GRanges
    assert (cohort["end"].to_numpy() == expected["end"].to_numpy()).all()
    samples = [c for c in expected.columns if c not in ("seqnames", "start", "end", "width", "strand")]
    assert cohort.columns[3:].tolist() == samples
    np.testing.assert_array_equal(cohort[samples].to_numpy(), expected[samples].to_numpy())


def test_cohort_parquet_round_trip(tmp_path):
    cohort = BINS.assign(B=np.linspace(0, 1, len(BINS)), A=[1 / 3] * len(BINS))
    path = str(tmp_path / "c.parquet")
    write_cohort_parquet(cohort, path)
    back = read_cohort_parquet(path)
    assert back.columns.tolist() == ["chrom", "start", "end", "B", "A"]  # the order of the samples is kept
    pd.testing.assert_frame_equal(back, cohort, check_dtype=False)
    assert pd.read_parquet(path)["start"].tolist() == (BINS["start"] - 1).tolist()  # 0-based in the file


def test_cohort_parquet_errors(tmp_path):
    path = str(tmp_path / "c.parquet")
    pd.DataFrame({"start": [0], "chrom": ["chr1"], "end": [1000], "A": [1.0]}).to_parquet(path)
    with pytest.raises(ValueError, match="first columns"):
        read_cohort_parquet(path)
    with pytest.raises(ValueError, match="duplicated"):
        write_cohort_parquet(
            pd.DataFrame([["chr1", 1, 1000, 1.0, 2.0]], columns=["chrom", "start", "end", "A", "A"]), path
        )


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
    assert len(genome_bins(str(fai), 1000)) == 5
    with pytest.raises(ValueError, match="chrX"):
        genome_bins(str(fai), 1000, ["chr1", "chrX"])


def test_format_score():
    assert _format_score(np.array([55.0, 0.1, -0.0, np.nan, 1 / 3, 1e15, 2.5e-7])) == [
        "55",
        "0.1",
        "0",
        "NA",
        "0.333333333333333",
        "1e+15",
        "2.5e-07",
    ]


def test_exp_within_two_ulp():
    rng = np.random.default_rng(3)
    a = np.concatenate([rng.uniform(-700, 700, 200000), rng.uniform(-2, 2, 200000), [0.0, -700.0, 700.0]])
    ours = np.array([_exp(v) for v in a])
    # against libm (math.exp), not np.exp: np.exp is not correctly rounded on CPUs with AVX512 (about 1 ulp off)
    ref = np.array([math.exp(v) for v in a])
    assert (np.abs(ours - ref) / np.spacing(ref)).max() <= 2
    assert _exp(-800.0) == _exp(-700.0)  # clamped: the E-step floors those terms anyway


def test_median_is_zero():
    rng = np.random.default_rng(5)
    for _ in range(200):
        v = rng.choice([0.0, 0.0, 1.0, 2.5, np.nan], size=int(rng.integers(1, 30)))
        assert _median_is_zero(v) == bool(np.nanmedian(v) == 0) if (~np.isnan(v)).any() else not _median_is_zero(v)
