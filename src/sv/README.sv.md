# ugbio_sv

Structural variant (SV) tools for the Ultima SV pipeline.

`sv_annotate` replaces GRIDSS `AnnotateVariants`. It takes the candidate calls from GRIDSS `IdentifyVariants`, the
assembly BAM with the read support tags written by `sv_rematch`, and the sample CRAMs, and writes a VCF in the GRIDSS
format, so the downstream steps (`sv_link` or GRIPSS, then `sv_convert`) run on it. It covers germline
and somatic (tumor/normal) calling, single-end and paired-end reads.

The support of a call comes only from the assemblies: the reads `sv_rematch` aligned across the break of a contig
give its quality (the sum of their alignment scores to the contig, `eq` tag, capped at MAPQ x reads for the local
and the remote alignment of the contig), its per-sample support (ASSR/ASRP, BASSR/BASRP) and its fragment count (VF/BVF). The
sample reads are not evidence; they give the reference support (REF, and REFPAIR for paired-end) and so the allele
fraction.

The assemblies of a breakpoint are often anchored on one side only. GRIDSS covers the other side with split reads;
here that side would get QUAL 0, and GRIPSS would drop the whole breakpoint. So the two breakends of a breakpoint
share their support: for each sample, both take the side with the higher FORMAT QUAL (the tumor may be assembled on
one side and the normal on the other). INFO ASSR/ASRP/VF are summed again over the samples, and QUAL is at least the
stronger side's.

## Tools

| Tool | Purpose |
|---|---|
| `sv_annotate` | Annotate candidate calls with assembly support, reference coverage, homology, allele fraction and GRIDSS filters |
| `sv_collect_metrics` | Collect the library metrics `sv_annotate` needs (insert size, read length) and the chimeric read rate of the QC gate, as JSON |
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

- `--input` is repeatable. Each input goes to the candidate VCF sample column named by its read group sample (SM); inputs of one sample share the column.
- `--metrics` is given once per `--input`: the JSON written by `sv_collect_metrics`. Paired-end inputs need it
  (insert size distribution for REFPAIR); single-end inputs don't.
- The BAM/CRAM files must be aligned to `--reference` (same contigs in the same order).
- `--processes N` splits the genome into chunks and annotates them in parallel. A chunk owns the events whose lowest
  breakend starts inside it, so the output is identical to a single-process run.

`sv_collect_metrics` gives the same values as GRIDSS `CollectGridssMetrics`: the pair count, the read lengths, the
concordant fragment size range (the central 99.5% of the insert size histogram) and PCT_CHIMERAS. `--processes N`
splits the genome into chunks and counts each read once.
`--alignment_summary_metrics` writes PCT_CHIMERAS in the Picard table format, for the pipeline QC gate.

```bash
sv_link --input sample.ann.vcf.gz --fulloutput sample_linked.vcf.gz --ref Homo_sapiens_assembly38.fasta --min_qual 300
sv_convert --input_vcf sample_linked.vcf.gz --output_vcf sample.vcf.gz --reference Homo_sapiens_assembly38.fasta
```

`sv_link` links the breakends of a germline annotated VCF and applies the final filters; `sv_convert` converts a
linked (germline) or GRIPSS (somatic) VCF. Their arguments have the names of the R scripts they replace
(`link_breakpoints.R`, `convert_vcf_format.R`). An output name ending in `.vcf.gz` is written bgzip-compressed with
a `.tbi` index; any other name is written as a plain VCF.

On references whose contigs are named `chr...`, their output has the records and values of the R output, apart from
two R bugs that are fixed (marked in the code) and the FILTER definitions `link_breakpoints.R` declares but never
writes on the germline path, which `sv_link` leaves out. The VCFs are written with pysam, so some text differs from
the R output: empty `LOCAL_LINKED_BY` / `REMOTE_LINKED_BY` are left out, an INS END equal to POS is not written,
floats have 6 significant digits, and the input header lines are kept. The FILTER column is written as R writes
it (including `imprecise;PASS` on linked insertions).

They need no R or Bioconductor and run in seconds to a few minutes on a WGS sample.

## Output fields

Only the fields the downstream steps read are written:

- INFO: SVTYPE MATEID EVENT CIPOS CIRPOS HOMSEQ HOMLEN IHOMPOS IMPRECISE SB SC BEID BEIDL AS RAS CAS VF BVF ASSR ASRP
  BASSR BASRP REF REFPAIR.
- FORMAT: GT AF QUAL BQ BAQ VF BVF REF REFPAIR ASSR ASRP BASSR BASRP.

There is no direct read support, so the GRIDSS read fields (SR, IC, RP, BSC) are not written; GRIPSS reads a
missing field as 0.
- FILTER: SMALL_EVENT, REF, INSUFFICIENT_SUPPORT, SINGLE_SUPPORT, LOW_QUAL.

## Compatibility with GRIDSS

The record layout, the assembly support and the reference coverage follow GRIDSS `AnnotateVariants` with the
configuration used by the Ultima pipeline. GRIDSS also adds direct read evidence (split reads, soft clips, indels,
read pairs) from the CRAMs; `sv_annotate` does not, so QUAL and VF count the assembly support only.
