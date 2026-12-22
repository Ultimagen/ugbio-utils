"""Window assignment of bcftools-queried records: a record belongs only to the window containing its POS."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from ugbio_featuremap.featuremap_to_dataframe import _bcftools_awk_stdout, _get_awk_script_path

_VCF = """##fileformat=VCFv4.2
##contig=<ID=chr1,length=1000>
##FORMAT=<ID=DP,Number=1,Type=Integer,Description="depth">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1
chr1\t98\t.\tC\tT\t.\tPASS\t.\tDP\t5
chr1\t99\t.\tCAAAA\tC\t.\tPASS\t.\tDP\t6
chr1\t100\t.\tG\tA\t.\tPASS\t.\tDP\t7
chr1\t101\t.\tA\tG\t.\tPASS\t.\tDP\t8
chr1\t150\t.\tT\tC\t.\tPASS\t.\tDP\t9
"""


def _query(vcf: str, region: str) -> list[str]:
    out = _bcftools_awk_stdout(
        region=region,
        vcf_path=vcf,
        fmt_str="%CHROM\t%POS\t%REF\t%ALT[\t%DP]\n",
        bcftools="bcftools",
        awk_script=_get_awk_script_path("explode"),
        list_indices=[],
        sample_name="S1",
    )
    return [line.split("\t")[1] for line in out.splitlines() if line]


@pytest.mark.skipif(shutil.which("bcftools") is None, reason="bcftools not available")
def test_boundary_deletion_assigned_to_pos_window_only(tmp_path: Path) -> None:
    plain = tmp_path / "w.vcf"
    plain.write_text(_VCF)
    vcf = tmp_path / "w.vcf.gz"
    subprocess.run(["bcftools", "view", str(plain), "-Oz", "-o", str(vcf)], check=True)
    subprocess.run(["bcftools", "index", "-t", str(vcf)], check=True)

    left = _query(str(vcf), "chr1:1-100")
    right = _query(str(vcf), "chr1:101-1000")
    # The 4-bp deletion at POS 99 spans 99-103 (crosses the 100/101 boundary) -> only in the left window.
    assert left == ["98", "99", "100"]
    assert right == ["101", "150"]
    # SNVs: identical to the default (record-overlap) assignment.
    assert sorted(left + right, key=int) == ["98", "99", "100", "101", "150"]


def test_bcftools_query_uses_pos_overlap(monkeypatch) -> None:
    """Command construction: -r <region> --regions-overlap 0 (no -r when region is empty)."""
    seen: list[list[str]] = []

    class _P:
        def __init__(self, cmd, **_kw):
            seen.append(cmd)
            self.stdout = None
            self.stderr = None
            self.returncode = 0

        def communicate(self):
            return "", ""

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", _P)
    for region in ("chr1:1-100", ""):
        _bcftools_awk_stdout(
            region=region,
            vcf_path="x.vcf.gz",
            fmt_str="%POS\n",
            bcftools="bcftools",
            awk_script="x.awk",
            list_indices=[],
            sample_name="S1",
        )
    with_region, without_region = seen[0], seen[2]
    assert with_region[:6] == ["bcftools", "query", "-r", "chr1:1-100", "--regions-overlap", "0"]
    assert "-r" not in without_region
    assert "--regions-overlap" not in without_region
