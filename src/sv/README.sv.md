# ugbio_sv

Structural variant (SV) tools for the Ultima SV pipeline.

`sv_annotate` replaces GRIDSS `AnnotateVariants`. It takes the candidate calls from GRIDSS `IdentifyVariants`, the
assembly BAM with the read support tags written by `sv_rematch`, and the sample CRAMs, and writes a VCF in the GRIDSS
format, so the downstream steps (`link_breakpoints.R`, GRIPSS, `convert_vcf_format.R`) run unchanged. It covers
germline and somatic (tumor/normal) calling, single-end and paired-end reads.

## Tools

| Tool | Purpose |
|---|---|
| `sv_annotate` | Annotate candidate calls with assembly and read support, reference coverage, homology, allele fraction and GRIDSS filters |
| `sv_collect_metrics` | Collect the library metrics `sv_annotate` needs (CIGAR, insert size, read length, chimeric/discordant rates, coverage blacklist) as JSON |

## Installation

```bash
pip install ugbio-sv
```

The SV pipeline runs it from the gridss docker image, which installs this package (Python 3.10 or later; it needs only
pysam, numpy and parasail).

## Usage

```bash
sv_annotate \
    --input_vcf candidates.vcf.gz \
    --assembly sample.assembly.support.bam \
    --input tumor.cram --metrics tumor_metrics/tumor.cram \
    --input normal.cram --metrics normal_metrics/normal.cram \
    --reference Homo_sapiens_assembly38.fasta \
    --blacklist blacklist.bed \
    --processes 8 \
    --output_vcf sample.ann.vcf
```

- `--input` is repeatable, tumor first. Inputs whose read groups have the same sample name share one sample column.
- `--metrics` is given once per `--input`: either the prefix of the GRIDSS `CollectGridssMetrics` files or a JSON
  written by `sv_collect_metrics`.
- `--processes N` splits the genome into chunks and annotates them in parallel. The output is identical to a
  single-process run.
- `--regions` annotates one shard only. A shard owns the events whose lowest breakend starts inside it.
- `--assembly_evidence_only` (experimental) takes support only from the assemblies and the reads rematched to them.
  The reads are still scanned for reference coverage (REF/REFPAIR).

## Compatibility with GRIDSS

The algorithm follows GRIDSS `AnnotateVariants` with the configuration used by the Ultima pipeline. On HG002 whole
genome (single-end) 98.6% of the records are identical to GRIDSS in every field the downstream steps read, and
precision and recall are unchanged.
