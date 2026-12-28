import gzip
import shutil
import subprocess
import sys

import pytest
from ugbio_cnv import sum_depth_tracks

pytestmark = pytest.mark.skipif(not shutil.which("bgzip") or not shutil.which("tabix"), reason="no bgzip / tabix")


def write_track(path, depths, first_start=0):
    lines = [f"chr{c}\t{first_start + i * 100}\t{first_start + (i + 1) * 100}\t{d}\n" for c, i, d in depths]
    path.write_text("".join(lines))
    subprocess.run(["bgzip", "-f", str(path)], check=True)
    return f"{path}.gz"


def test_sum_depth_tracks(tmp_path):
    a = write_track(tmp_path / "a.bed", [(1, 0, "0.10"), (1, 1, "0.00"), (2, 0, "31.07"), (10, 0, "5.00")])
    b = write_track(tmp_path / "b.bed", [(1, 0, "0.20"), (1, 1, "0.00"), (2, 0, "0.93"), (10, 0, "7.25")])
    out = tmp_path / "sum.regions.bed.gz"
    sum_depth_tracks.run(["sum_depth_tracks", "--depth", a, b, a, "--output-bed", str(out)])
    with gzip.open(out, "rt") as f:
        assert f.read().split() == (
            "chr1 0 100 0.40 chr1 100 200 0.00 chr2 0 100 63.07 chr10 0 100 17.25".split()  # as mosdepth writes them
        )
    chr2 = subprocess.run(["tabix", str(out), "chr2"], check=True, capture_output=True, text=True).stdout
    assert chr2 == "chr2\t0\t100\t63.07\n"


def test_sum_depth_tracks_different_bins(tmp_path):
    a = write_track(tmp_path / "a.bed", [(1, 0, "1.00"), (1, 1, "2.00")])
    for name, bad in (("short", [(1, 0, "1.00")]), ("other", [(1, 0, "1.00"), (2, 1, "2.00")])):
        b = write_track(tmp_path / f"{name}.bed", bad)
        with pytest.raises(ValueError, match="same bins"):
            sum_depth_tracks.sum_depth_tracks([a, b], str(tmp_path / "o.bed.gz"))


def test_sum_depth_tracks_truncated_file(tmp_path):
    """An error, and the process ends."""
    a = write_track(tmp_path / "a.bed", [(1, i, f"{i % 37}.{i % 89 + 10}") for i in range(20000)])
    bad = tmp_path / "bad.bed.gz"
    with open(a, "rb") as f:
        bad.write_bytes(f.read()[:-3000])
    command = [sys.executable, "-m", "ugbio_cnv.sum_depth_tracks", "--depth", a, str(bad)]
    done = subprocess.run(
        [*command, "--output-bed", str(tmp_path / "o.bed.gz")], check=False, capture_output=True, text=True, timeout=60
    )
    assert done.returncode != 0
    assert "bad.bed.gz" in done.stderr
