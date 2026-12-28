# ugbio_cnv

This module provides Python scripts and utilities for Copy Number Variation (CNV) analysis in bioinformatics pipelines.

## Overview

The CNV module integrates multiple CNV calling algorithms and provides tools for processing, filtering, combining, annotating, and visualizing CNV calls. It supports both germline and somatic CNV detection workflows.

Apart from the depth CNV caller, the package does not call variants itself: it provides facilities for preparing
data, calling, changing the format and combining callsets.

The package is designed to work with the following CNV callers:

- **Depth CNV caller** (this package) - cohort-free germline read-depth caller, see below
- **Cohort CNV caller** (`call_cohort_cnvs`, `build_cohort_counts`, this package) - cohort read-depth caller, the
  cn.mops method reimplemented in python (replaces the R cn.mops scripts); optional extra candidates for the depth caller
- **ControlFREEC** - Control-FREEC for somatic CNV detection

## Installation

### Using UV (Recommended)

Install the CNV module and its dependencies:

```bash
pip install ugbio-cnv
```

Pre-built docker image can be downloaded from Dockerhub: [`ultimagenomics/ugbio_cnv`](https://hub.docker.com/r/ultimagenomics/ugbio_cnv)


## Available Tools

### CNV Processing

#### `process_cnvs`
Process CNV calls in BED format from cn.mops or ControlFREEC: filter by length and low-complexity regions, annotate, and convert to VCF format.

```bash
process_cnvs \
  --input_bed_file cnv_calls.bed \
  --cnv_lcr_file ug_cnv_lcr.bed \
  --min_cnv_length 10000 \
  --intersection_cutoff 0.5 \
  --out_directory ./output
```

**Key Parameters:**
- `--input_bed_file` - Input CNV BED file
- `--cnv_lcr_file` - UG-CNV-LCR BED file for filtering low-complexity regions (see workflows for the BED)
- `--min_cnv_length` - CNVs below this length will be marked (default: 10000)
- `--intersection_cutoff` - Overlap threshold with the cnv lcr(default: 0.5)

#### `call_cohort_cnvs`
Cohort CNV caller: CNV calls of one sample against the genome's cohort of read counts, or of every sample of a
cohort. Replaces the R scripts of the cn.mops paths (rebin, bedGraph window means, merge into the cohort,
`normalize_reads_count.R` with a ploidy file, `cnv_calling_using_cnmops.R` and the coverage BED exports). The model is
the cn.mops method (Klambauer et al. 2012), reimplemented for the part these paths use
(`ugbio_cnv/cohort_cnv_model.py`: the per-bin EM, the fast segmentation and the integer copy numbers); the calls are
the same as the R package's.

```bash
# one sample against the cohort of the genome
call_cohort_cnvs --cohort solaris_max_pe_66samples_cohort_v1.0.hg38.ReadsCount.parquet \
  --bedgraph S.per-base.bed.gz --sample-name S --fasta-index Homo_sapiens_assembly38.fasta.fai \
  --ploidy solaris_max_pe_66samples_cohort_v1.0.plus_male.ploidy --out-dir out
# every sample of a cohort (cohort mode: no --bedgraph)
call_cohort_cnvs --cohort cohort.parquet --ploidy cohort.ploidy --out-dir out
```

- `--cohort` - the cohort of read counts, a parquet made by `build_cohort_counts` (below)
- `--bedgraph` - per-base depth of the reads with MAPQ >= 1 (mosdepth per-base output; plain or bgzip), sorted, with
  the chromosomes in the order of the reference. Each cohort bin gets the plain mean of the depths on the bedGraph lines
  in the bin (`bedtools map -o mean`: every line counts once, whatever its length), the same values the cohort holds.
  mosdepth's window output (`--by`) is a different number (the mean over the bin's bases), so it can't be used with
  these cohorts. Lines with depth 0 are skipped, so mosdepth's per-base output, which has them, gives the same means
  as the sequencing bedGraphs, which don't. Several bedGraphs of the sample (e.g. per lane): their bin means are summed
- `--fasta-index` - the `.fai` of the reference of the bedGraph (required with `--bedgraph`): every chromosome of the
  bedGraph has to be in it, in its order; the lines on chromosomes the cohort has no bins on (HLA, alt) are skipped
- `--ploidy` - chrX ploidy of the cohort samples and then of the sample (1 male, 2 female), one per line; without it
  the ploidy is estimated from the chrX coverage (as `normalize_reads_count.R` without `--ploidy`)
- `--mod-cnv` / `--no-mod-cnv` - also call moderate CNVs (CN1.5 / CN2.5), default on; `--min-width` (bins, default 2)
- `--threads` - decompression (`bgzip -@`) and the local modeling, default all cores
- Outputs in `--out-dir`, for every called sample `S`: `S.cnvs.bed` (the calls, the `process_cnvs` input), `S.cov.bed` (normalized coverage), `S.raw.cov.bed` (coverage before
  normalization); and `cohort.cov.bed` (mean normalized coverage). The BEDs are as rtracklayer `export.bed` writes
  them: the value is in column 5

#### `build_cohort_counts`
Builds a cohort for `call_cohort_cnvs` from the per-base depth of its samples: the chromosomes of the fasta index tiled
with `--window-length` bins (`bedtools makewindows`), and the mean depth of every sample in every bin (`bedtools map`,
as for `call_cohort_cnvs --bedgraph`; about 15-20 minutes per 40x sample, the samples run in parallel, about two threads
each).

```bash
build_cohort_counts --bedgraphs A.per-base.bed.gz B.per-base.bed.gz --sample-names A B \
  --fasta-index Homo_sapiens_assembly38.fasta.fai --output cohort.parquet
```

The cohort parquet has the columns `chrom`, `start` (0-based), `end`, then one float64 column per sample (zstd).
`--chromosomes` (default chr1-22, X, Y), `--bedgraphs-list` / `--sample-names-list` (one per line), `--threads`.
A cohort is rebinned to larger bins (a multiple of its bin length, counts summed) by `call_cohort_cnvs --window-length`.

#### Differences from the R cn.mops scripts
- In cohort mode, chrY of female samples: the calls can differ from R's. Their chrY bins are nearly all 0, so the
  segmentation threshold is 0 and differences at the 15th digit of the normalized counts (R computes them with BLAS,
  which differs between machines) move the breakpoints.
- chrX / chrY: R's normalization applied the index of the empty autosome bins (every sample < 1 read) to the whole
  genome, recycled, so it also zeroed the sex chromosome bins at the same positions, e.g. chrX:125-143 Mb (the
  position of the chr1 centromere). call_cohort_cnvs only zeroes the autosome bins, so it can call there. On HG002
  613168 this adds 101 chrX calls (95 of them in that region) and removes 2.
- With `--window-length` larger than the cohort's bins, the sample is averaged on the cohort's bins and then summed
  into the larger bins, like the cohort samples (R averaged it over the larger bins directly).

All other calls are the same as R's.

#### `add_cipos_to_vcf`
Add CIPOS (± half the window size) to the calls of a cn.mops VCF.

```bash
add_cipos_to_vcf --input_vcf calls.vcf.gz --window_size 1000 --output_vcf calls.cipos.vcf.gz
```

### Breakpoint evidence and SV merge

#### `analyze_cnv_breakpoint_reads`
Analyze reads at CNV breakpoints to identify supporting evidence for duplications and deletions.
Counts of supporting evidence appear as info tags in the VCF

```bash
analyze_cnv_breakpoint_reads \
  --vcf-file cnv_calls.vcf.gz \
  --bam-file sample.bam \
  --output-file annotated.vcf.gz \
  --cushion 100 \
  --reference-fasta Homo_sapiens_assembly38.fasta
```

Discordant pairs count too, in their own fields: `CNV_DUP_PAIRS` / `CNV_DEL_PAIRS`, `CNV_*_PAIRS_FRAC`
(over `CNV_TOTAL_READS`) and `*_PAIRS_MEDIAN_SPAN`. `CNV_*_READS`, `CNV_*_FRAC` and
`*_READS_MEDIAN_INSERT_SIZE` stay split-read only. Each fragment votes at most once per kind of evidence, so
a fragment with both a split read and a discordant pair counts in both. The pair fields are always written;
on single-end input they are 0. Pairs are classified by `pair_svtype` (FR = deletion, RF = duplication), the rule
`pair_cnv_candidates` uses too.

```bash
analyze_cnv_breakpoint_reads \
  --vcf-file cnv_calls.vcf.gz \
  --bam-file sample.cram \
  --output-file annotated.vcf.gz \
  --cushion 1500 \
  --reference-fasta Homo_sapiens_assembly38.fasta \
  --min-pair-span 800
```

- An everted (RF) pair is DUP evidence and an FR pair DEL evidence, if the pair starts in the start window and ends in the end window.
- A pair must span at least `--min-pair-span` bases (template length, default 800). Its alignment must have MAPQ of at least `--min-pair-mapping-quality` (default 20).
- With `--output-bam`, pair mates get read group `PAIR`, apart from the split reads (`DUP` / `DEL`).

#### `merge_cnv_sv`
Merge CNV calls with SV calls (e.g. GRIDSS) of the same sample.

- SV deletions and duplications in the size range are added.
- Where a CNV and an SV call overlap (truvari collapse), the higher-QUAL call is kept, with the sources and IDs of both.

```bash
merge_cnv_sv \
  --cnv_vcf cnv_calls.vcf.gz \
  --sv_vcf sv_calls.vcf.gz \
  --output_vcf merged.vcf.gz \
  --fasta_index Homo_sapiens_assembly38.fasta.fai \
  --min_sv_length 500
```

### Depth CNV caller (cohort-free germline calling)

Calls germline CNVs (≥ 500 bp) of one sample from its own read depth, without a cohort, with one call per event.

Steps for one sample:

```bash
# once per reference: GC, N and, per BED track, covered fraction per 100 bp bin
# (the caller reads the lowmap and segdup tracks; a missing one counts as 0)
build_depth_annotation --reference-fasta ref.fasta --output ref.depth_annotation.parquet \
  --bed lowmap=GRCh38_lowmappabilityall.bed.gz segdup=GRCh38_segdups.bed.gz

# depth in 100 bp bins, all reads and MAPQ >= 20
mosdepth -n -b 100 -f ref.fasta -Q 0 sample.q0 sample.cram
mosdepth -n -b 100 -f ref.fasta -Q 20 sample.q20 sample.cram

# depth calls: GC correction, weighted change-point segmentation, one call per event
call_depth_cnvs --depth-mq0 sample.q0.regions.bed.gz --depth-mq20 sample.q20.regions.bed.gz \
  --annotation ref.depth_annotation.parquet --sample-name SAMPLE \
  --fasta-index ref.fasta.fai --output-vcf sample.depth.vcf.gz

# adds events from clusters of split reads that the depth misses
split_read_cnv_candidates --alignment sample.cram --reference-fasta ref.fasta --depth-vcf sample.depth.vcf.gz \
  --depth-mq0 sample.q0.regions.bed.gz --depth-mq20 sample.q20.regions.bed.gz \
  --annotation ref.depth_annotation.parquet --output-vcf sample.cand.vcf.gz

# paired-end only: adds events from clusters of discordant pairs
pair_cnv_candidates --alignment sample.cram --reference-fasta ref.fasta --input-vcf sample.cand.vcf.gz \
  --depth-mq0 sample.q0.regions.bed.gz --depth-mq20 sample.q20.regions.bed.gz \
  --annotation ref.depth_annotation.parquet --output-vcf sample.pair_cand.vcf.gz

# optional: adds cn.mops calls (process_cnvs output) the depth caller misses
cnmops_cnv_candidates --input-vcf sample.pair_cand.vcf.gz --cnmops-vcf sample.cnmops.vcf.gz \
  --depth-mq0 sample.q0.regions.bed.gz --depth-mq20 sample.q20.regions.bed.gz \
  --annotation ref.depth_annotation.parquet --output-vcf sample.cnmops_cand.vcf.gz

# split-read and pair evidence at the breakpoints, on the last candidates VCF
# (then samtools sort + index the evidence BAM)
analyze_cnv_breakpoint_reads --bam-file sample.cram --vcf-file sample.cnmops_cand.vcf.gz \
  --reference-fasta ref.fasta --cushion 1500 --output-file sample.ann.vcf.gz --output-bam sample.evidence.bam

# moves the breakpoints to split-read junctions, or shrinks deletions to the discordant-pair interval
refine_cnv_breakpoints --input-vcf sample.ann.vcf.gz --alignment sample.cram --reference-fasta ref.fasta \
  --output-vcf sample.refined.vcf.gz

# drops candidates that are short, inside a depth call, or duplicates
filter_nested_cnv_candidates --input-vcf sample.refined.vcf.gz --output-vcf sample.calls.vcf.gz
```

A sample split over several files (e.g. several sequencing runs): give all of them to `--alignment` / `--bam-file`
(`--alignment run1.cram run2.cram`). The calls are those of the merged file (cn.mops: see below). Run `mosdepth` per
file and sum the depths:

```bash
sum_depth_tracks --depth run1.q0.regions.bed.gz run2.q0.regions.bed.gz --output-bed sample.q0.regions.bed.gz
```

`call_cohort_cnvs --bedgraph` takes the per-base depths of all the files and sums their bin means. These are close to
the bin means of the merged file but not equal to them, so the cn.mops calls can differ slightly.

Sex chromosomes are inferred from the depth (or set with `--karyotype`, e.g. `XX`, `XY`, `XXY`, `X0`: one X makes
chrX haploid, a Y makes chrY haploid, no Y leaves chrY uncalled). For a sample with one X and a Y, pass
`--par-bed` (the `par_regions` genome resource); otherwise the chrX pseudoautosomal regions look like gains. Without a
Y (X0) the PARs stay at one copy.

Filter the calls with `filter_variants_pipeline` and a `cnv` model. Pass the fields in
`ugbio_filtering.transformers.CNV_INFO_FIELDS` as `--custom_annotations` and use `--overwrite_qual_tag`. Without
`--decision_threshold`, the threshold stored with the model is used (28 for `cnv_filtering_model_v2.0.0.pkl`), else 30.

Then merge overlapping PASS calls of the same type into one call (DEL and DUP are never merged, so a position has at
most two PASS calls). A non-PASS call at least half inside a PASS call of either type is dropped; the other non-PASS
calls are kept unchanged:

```bash
collapse_cnv_calls --input-vcf sample.filtered.vcf.gz --output-vcf sample.cnv.vcf.gz
```

### Somatic CNV Tools (ControlFREEC)

#### `annotate_FREEC_segments`
Annotate segments from ControlFREEC output as gain/loss/neutral based on fold-change thresholds.

```bash
annotate_FREEC_segments \
  --input_segments_file segments.txt \
  --gain_cutoff 1.03 \
  --loss_cutoff 0.97 \
  --out_directory ./output
```

### Visualization

#### `plot_cnv_results`
Generate coverage plots along the genome for germline and tumor samples.

```bash
plot_cnv_results \
  --sample_name SAMPLE \
  --germline_coverage germline_coverage.bed \
  --tumor_coverage tumor_coverage.bed \
  --duplication_cnv_calls dup_calls.bed \
  --deletion_cnv_calls del_calls.bed \
  --out_directory ./plots
```

#### `plot_FREEC_neutral_AF`
Generate histogram of allele frequencies at neutral (non-CNV) locations.

```bash
plot_FREEC_neutral_AF \
  --mpileup sample.pileup \
  --cnvs_file sample_CNVs \
  --sample_name SAMPLE \
  --out_directory ./plots
```

## Dependencies

The module depends on:

- **Python 3.11+**
- **ugbio_core** - Core utilities from this workspace
- **Bioinformatics tools**: samtools, bedtools, bcftools

## Notes

- See germline and somatic CNV calling workflows published in GH repository `Ultimagen\healthomics-workflows`
for the reference implementations of the suggested workflows.
- `process_cnvs` (cn.mops, ControlFREEC) can filter calls with the UG-CNV-LCR (low-complexity region) BED
- Consider minimum CNV length thresholds based on your sequencing depth and biological context
- The module supports both GRCh37 and GRCh38 reference genomes
## Key Components

### process_cnvs

Process CNV calls from CN.MOPS or ControlFREEC in BED format: filter by length and UG-CNV-LCR, annotate with coverage statistics, and convert to VCF format.

**Note:** The pipelines run it as the `process_cnvs` CLI; it can also be called from Python.

#### Programmatic Usage

The `process_cnvs` module is typically invoked from other pipeline components. Here are examples:

**Basic usage (minimal filtering):**
```python
from ugbio_cnv import process_cnvs

process_cnvs.run([
    "process_cnvs",
    "--input_bed_file", "cnv_calls.bed",
    "--fasta_index_file", "reference.fasta.fai",
    "--sample_name", "sample_001"
])
```

**With LCR filtering and length thresholds:**
```python
from ugbio_cnv import process_cnvs

process_cnvs.run([
    "process_cnvs",
    "--input_bed_file", "cnv_calls.bed",
    "--cnv_lcr_file", "ug_cnv_lcr.bed",
    "--min_cnv_length", "10000",
    "--intersection_cutoff", "0.5",
    "--fasta_index_file", "reference.fasta.fai",
    "--sample_name", "sample_001",
    "--out_directory", "/path/to/output/"
])
```

**Full pipeline with coverage annotations:**
```python
from ugbio_cnv import process_cnvs

process_cnvs.run([
    "process_cnvs",
    "--input_bed_file", "cnv_calls.bed",
    "--cnv_lcr_file", "ug_cnv_lcr.bed",
    "--min_cnv_length", "10000",
    "--sample_norm_coverage_file", "sample.normalized_coverage.bed",
    "--cohort_avg_coverage_file", "cohort.average_coverage.bed",
    "--fasta_index_file", "reference.fasta.fai",
    "--sample_name", "sample_001",
    "--out_directory", "/path/to/output/",
    "--verbosity", "INFO"
])
```

**Input:** BED file with CNV calls from CN.MOPS or ControlFREEC

**Output:** Filtered and annotated VCF file with CNV calls (`.vcf.gz` and `.vcf.gz.tbi`)
