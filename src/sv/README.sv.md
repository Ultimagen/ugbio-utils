# ugbio_sv

Structural variant (SV) tools for the Ultima SV pipeline.

`sv_annotate` replaces GRIDSS `AnnotateVariants`. It takes the candidate calls from GRIDSS `IdentifyVariants`, the
assembly BAM with the read support tags written by `sv_rematch`, and the sample CRAMs, and writes a VCF in the GRIDSS
format, so the downstream steps (`link_breakpoints.R`, GRIPSS, `convert_vcf_format.R`) run on it. It covers germline
and somatic (tumor/normal) calling, single-end and paired-end reads.

The support of a call comes only from the assemblies: the reads `sv_rematch` aligned across the break of a contig
give its quality (min of the summed alignment scores and MAPQ x reads), its per-sample support (ASSR/ASRP,
BASSR/BASRP) and its fragment count (VF/BVF). The sample reads are not evidence; they give the reference support
(REF, and REFPAIR for paired-end) and so the allele fraction.

## Tools

| Tool | Purpose |
|---|---|
| `sv_annotate` | Annotate candidate calls with assembly support, reference coverage, homology, allele fraction and GRIDSS filters |
| `sv_collect_metrics` | Collect the library metrics `sv_annotate` needs (insert size, read length) and the chimeric/discordant rates of the QC gate, as JSON |
| `sv_link` | Link breakends into events and apply the final germline filters (Python port of GRIDSS `link_breakpoints.R`) |
| `sv_convert` | Convert a linked (germline) or GRIPSS (somatic) VCF to DEL/INS/DUP/BND records (Python port of `convert_vcf_format.R`) |

## Installation

```bash
pip install ugbio-sv
```

The SV pipeline runs it from the gridss docker image, which installs this package (Python 3.10 or later; it needs only
pysam, numpy and parasail).

## Usage

```bash
sv_collect_metrics --input tumor.cram --reference Homo_sapiens_assembly38.fasta --processes 8 \
    --output tumor.sv_metrics.json --alignment_summary_metrics tumor.alignment_summary_metrics
sv_annotate \
    --input_vcf candidates.vcf.gz \
    --assembly sample.assembly.support.bam \
    --input tumor.cram --metrics tumor.sv_metrics.json \
    --input normal.cram --metrics normal.sv_metrics.json \
    --reference Homo_sapiens_assembly38.fasta \
    --blacklist blacklist.bed \
    --processes 8 \
    --output_vcf sample.ann.vcf
```

- `--input` is repeatable, tumor first. Inputs whose read groups have the same sample name share one sample column.
- `--metrics` is given once per `--input`: either a JSON written by `sv_collect_metrics` or the prefix of the GRIDSS
  `CollectGridssMetrics` files. Paired-end inputs need it (insert size distribution for REFPAIR); single-end inputs
  don't.
- The BAM/CRAM files must be aligned to `--reference` (same contigs in the same order).
- `sv_collect_metrics` gives the same values as GRIDSS `CollectGridssMetrics`. `--processes N` splits the genome into
  chunks; `--alignment_summary_metrics` writes PCT_CHIMERAS in the Picard table format, for the pipeline QC gate.
- `--processes N` splits the genome into chunks and annotates them in parallel. The output is identical to a
  single-process run.
- `--regions` annotates one shard only. A shard owns the events whose lowest breakend starts inside it.

```bash
sv_link --input sample.ann.vcf.gz --fulloutput sample_linked.vcf --ref Homo_sapiens_assembly38.fasta --min_qual 300
sv_convert --input_vcf sample_linked.vcf.bgz --output_vcf sample.vcf --reference Homo_sapiens_assembly38.fasta
```

`sv_link` and `sv_convert` take the arguments of the R scripts and write the same `<output>.bgz` + `.tbi`. Their
output is identical to the R output (records and header), including the known R quirks, which are kept on purpose
and marked "R quirk" in the code. One quirk is fixed: in the ALT of two joined single breakends `sv_link` writes the
contig name, where R writes a number made from it (`chr23` for chrX, chrY and chrM). They need no R or Bioconductor and run in seconds to a few minutes on a WGS sample.

## Output fields

Only the fields the downstream steps read are written:

- INFO: SVTYPE MATEID EVENT CIPOS CIRPOS HOMSEQ HOMLEN IHOMPOS IMPRECISE SB SC BEID BEIDL AS RAS CAS VF BVF ASSR ASRP
  BASSR BASRP REF REFPAIR, and SR IC RP BSC (always 0, there is no direct read evidence).
- FORMAT: GT AF QUAL BQ BAQ VF BVF REF REFPAIR ASSR ASRP BASSR BASRP, and SR IC RP BSC (always 0).
- FILTER: SMALL_EVENT, REF, INSUFFICIENT_SUPPORT, SINGLE_SUPPORT, LOW_QUAL.

## Compatibility with GRIDSS

The record layout, the assembly support and the reference coverage follow GRIDSS `AnnotateVariants` with the
configuration used by the Ultima pipeline. GRIDSS also adds direct read evidence (split reads, soft clips, indels,
read pairs) from the CRAMs; `sv_annotate` does not, so QUAL and VF count the assembly support only.
