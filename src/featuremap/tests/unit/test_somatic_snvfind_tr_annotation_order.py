"""BIOIN-3433: tandem-repeat annotation must not depend on the chromosome sort order of the TR BED.

The published hg38 TR BED is sorted lexically (chr1, chr10, ..., chr2, ...) while ``bedtools closest -g``
expects the .fai order (chr1, chr2, ..., chr10, ...). Before the fix this silently produced
TR_DISTANCE=-1 on chr2-chr9 and aborted (empty annotation) for chromosomes after chr19.
"""

import gzip
import subprocess
from pathlib import Path

import polars as pl
import pysam
import pytest
from ugbio_core.exec_utils import print_and_execute
from ugbio_featuremap.somatic_snvfind_classifier import (
    _check_tr_annotation,
    _create_tr_annotation_file,
    _sort_bed_by_genome_index,
)

CHROMS = ["chr1", "chr2", "chr10", "chr20"]  # .fai order; lexical order would be chr1, chr10, chr2, chr20


@pytest.fixture
def genome_fai(tmp_path: Path) -> Path:
    fai = tmp_path / "genome.fa.fai"
    fai.write_text("".join(f"{c}\t1000000\t0\t60\t61\n" for c in CHROMS))
    return fai


@pytest.fixture
def lexical_tr_bed(tmp_path: Path) -> Path:
    """TR BED sorted lexically, one repeat 100bp upstream of each query locus."""
    bed = tmp_path / "tr.lexical.bed"
    rows = [f"{c}\t4890\t4900\t(CT)n\t10\t2\n" for c in sorted(CHROMS)]
    bed.write_text("".join(rows))
    return bed


@pytest.fixture
def query_vcf(tmp_path: Path) -> Path:
    vcf = tmp_path / "q.vcf"
    header = ["##fileformat=VCFv4.2"] + [f"##contig=<ID={c},length=1000000>" for c in CHROMS]
    header.append("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO")
    body = [f"{c}\t5000\t.\tA\tC\t.\tPASS\t." for c in CHROMS]
    vcf.write_text("\n".join(header + body) + "\n")
    gz = tmp_path / "q.vcf.gz"
    pysam.tabix_compress(str(vcf), str(gz), force=True)
    pysam.tabix_index(str(gz), preset="vcf", force=True)
    return gz


def _read_annotation(gz_tsv: Path) -> pl.DataFrame:
    return pl.read_csv(
        gz_tsv,
        separator="\t",
        has_header=False,
        new_columns=["chrom", "pos", "tr_start", "tr_end", "tr_seq", "tr_length", "tr_unit", "tr_distance"],
    )


def test_sort_bed_by_genome_index(tmp_path, genome_fai, lexical_tr_bed):
    out = _sort_bed_by_genome_index(lexical_tr_bed, genome_fai, tmp_path / "sorted.bed")
    assert [line.split("\t")[0] for line in out.read_text().splitlines()] == CHROMS


def test_tr_annotation_correct_on_all_chromosomes_with_lexical_bed(tmp_path, query_vcf, genome_fai, lexical_tr_bed):
    gz_tsv, _ = _create_tr_annotation_file(query_vcf, lexical_tr_bed, genome_fai, tmp_path)
    ann = _read_annotation(gz_tsv)
    assert sorted(ann["chrom"].to_list()) == sorted(CHROMS), "every chromosome must be annotated"
    # Query at POS 5000 (0-based 4999), repeat ends at 4900 -> upstream distance, never "not found" (-1)
    assert (ann["tr_start"] != -1).all(), ann
    assert ann["tr_distance"].n_unique() == 1, "identical layout per chromosome -> identical distance"


def test_tr_annotation_accepts_gzipped_bed(tmp_path, query_vcf, genome_fai, lexical_tr_bed):
    gz_bed = tmp_path / "tr.lexical.bed.gz"
    pysam.tabix_compress(str(lexical_tr_bed), str(gz_bed), force=True)  # BGZF
    gz_tsv, _ = _create_tr_annotation_file(query_vcf, gz_bed, genome_fai, tmp_path)
    ann = _read_annotation(gz_tsv)
    assert sorted(ann["chrom"].to_list()) == sorted(CHROMS)
    assert (ann["tr_start"] != -1).all(), ann


def test_unsorted_bed_is_detected_by_old_command(tmp_path, query_vcf, genome_fai, lexical_tr_bed):
    """Documents the original failure mode: -g with a lexically sorted BED fails (now raised via pipefail)."""
    cmd = (
        f"bcftools query -f '%CHROM\\t%POS0\\t%END\\n' {query_vcf} | "
        f"bedtools closest -D ref -g {genome_fai} -a stdin -b {lexical_tr_bed} | cut -f1,3,5-10"
    )
    with pytest.raises(subprocess.CalledProcessError):
        print_and_execute(cmd, output_file=str(tmp_path / "old.tsv"), pipefail=True)


def test_pipefail_raises_on_failure_inside_pipeline(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        print_and_execute("false | cat", output_file=str(tmp_path / "x"), pipefail=True)
    # Default behaviour (sh, no pipefail) is unchanged
    print_and_execute("false | cat", output_file=str(tmp_path / "y"))


def test_check_tr_annotation_rejects_missing_loci(tmp_path, query_vcf):
    gz_tsv = tmp_path / "partial.tsv.gz"
    with gzip.open(gz_tsv, "wt") as f:
        f.write("chr1\t5000\t4890\t4900\t(CT)n\t10\t2\t-100\n")
    with pytest.raises(RuntimeError, match="incomplete"):
        _check_tr_annotation(gz_tsv, query_vcf)


def _many_loci_vcf(tmp_path: Path, n: int) -> Path:
    vcf = tmp_path / "many.vcf"
    lines = [
        "##fileformat=VCFv4.2",
        "##contig=<ID=chr2,length=1000000>",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]
    lines += [f"chr2\t{1000 + i}\t.\tA\tC\t.\tPASS\t." for i in range(n)]
    vcf.write_text("\n".join(lines) + "\n")
    gz = tmp_path / "many.vcf.gz"
    pysam.tabix_compress(str(vcf), str(gz), force=True)
    return gz


def test_check_tr_annotation_rejects_not_found_chromosome(tmp_path):
    n = 1200
    gz = _many_loci_vcf(tmp_path, n)
    gz_tsv = tmp_path / "notfound.tsv.gz"
    with gzip.open(gz_tsv, "wt") as f:
        f.writelines(f"chr2\t{1000 + i}\t-1\t-1\t.\t-1\t-1\t-1\n" for i in range(n))
    with pytest.raises(RuntimeError, match="no repeat"):
        _check_tr_annotation(gz_tsv, gz)


def test_check_tr_annotation_accepts_adjacent_upstream_repeats(tmp_path):
    """TR_DISTANCE == -1 is also a real repeat ending right before the locus; only TR_START == -1 means no hit."""
    n = 1200
    gz = _many_loci_vcf(tmp_path, n)
    gz_tsv = tmp_path / "adjacent.tsv.gz"
    with gzip.open(gz_tsv, "wt") as f:
        f.writelines(f"chr2\t{1000 + i}\t{980 + i}\t{998 + i}\t(CT)n\t18\t2\t-1\n" for i in range(n))
    _check_tr_annotation(gz_tsv, gz)
