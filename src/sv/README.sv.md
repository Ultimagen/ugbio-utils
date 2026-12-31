# ugbio_sv

Structural variant (SV) tools for the Ultima SV pipeline.

`sv_annotate` replaces GRIDSS `AnnotateVariants`. It takes the candidate calls from GRIDSS `IdentifyVariants`, the
assembly BAM with the read support tags written by `sv_rematch`, and the sample CRAMs, and writes a VCF in the GRIDSS
format, so the downstream steps (`sv_link` or GRIPSS, then `sv_convert`) run on it. It covers germline
and somatic (tumor/normal) calling, single-end and paired-end reads.

The support of a call comes only from the assemblies: the reads `sv_rematch` aligned across the break of a contig
give its quality (the sum of their alignment scores to the contig, `eq` tag, capped at MAPQ x reads for the local
and the remote alignment of the contig), its per-sample support (ASSR/ASRP, BASSR/BASRP) and its fragment count (VF/BVF). The
sample reads are not evidence; they give the fragment depth at the break and so the allele fraction:
REF is the reads across the break and REFPAIR the pairs spanning it, both without the supporting fragments (counted
by read name). AF = VF / (VF + REF + REFPAIR), without REFPAIR for events shorter than 1000 bases. No insert size
distribution is needed.

The assemblies of a breakpoint are often anchored on one side only. GRIDSS covers the other side with split reads;
here that side would get QUAL 0, and GRIPSS would drop the whole breakpoint. So the two breakends of a breakpoint
share their support: for each sample, both take the side with the higher FORMAT QUAL (the tumor may be assembled on
one side and the normal on the other). INFO ASSR/ASRP/VF are summed again over the samples, and QUAL is at least the
stronger side's.

## Tools

| Tool | Purpose |
|---|---|
| `sv_annotate` | Annotate candidate calls with assembly support, reference coverage, homology, allele fraction and GRIDSS filters |
| `sv_check_read_quality` | The chimeric read rate (PCT_CHIMERAS) of a CRAM/BAM, as JSON; fails above `--max_chimeric_rate` (the pipeline's read quality gate) |
| `sv_link` | Link breakends into events and apply the final germline filters (replaces GRIDSS `link_breakpoints.R`) |
| `sv_convert` | Convert a linked (germline) or GRIPSS (somatic) VCF to DEL/INS/DUP/BND records (replaces GRIDSS `convert_vcf_format.R`) |
| `sv_rescue_reads` | Place the unmapped reads of assembled insertions on the reference, for read-to-haplotype matching |

## Installation

```bash
pip install ugbio-sv
```

The SV pipeline runs it from the `ugbio_sv` docker image (Python 3.10 or later; it needs pysam, numpy, parasail,
biopython and mappy).

## Usage

```bash
sv_check_read_quality --input tumor.cram --reference Homo_sapiens_assembly38.fasta --processes 8 \
    --output tumor.read_quality.json --max_chimeric_rate 0.1
sv_annotate \
    --input_vcf candidates.vcf.gz \
    --assembly sample.assembly.support.bam \
    --input tumor.cram \
    --input normal.cram \
    --reference Homo_sapiens_assembly38.fasta \
    --blacklist blacklist.bed \
    --processes 8 \
    --output_vcf sample.ann.vcf.gz
```

- `--input` is repeatable. Each input goes to the candidate VCF sample column named by its read group sample (SM); inputs of one sample share the column.
- The BAM/CRAM files must be aligned to `--reference` (same contigs in the same order).
- `--processes N` splits the genome into chunks and annotates them in parallel. A chunk owns the events whose lowest
  breakend starts inside it, so the output is identical to a single-process run.
- A `.vcf.gz` output is bgzip-compressed and gets a `.tbi` index.

`sv_check_read_quality` computes PCT_CHIMERAS as Picard `CollectAlignmentSummaryMetrics` (duplicates are not counted).
`--processes N` splits the genome into chunks and counts each read once. With `--max_chimeric_rate` it exits with
code 1 when the rate is above that value, after writing the JSON. The pipeline uses 0.10 for paired-end and 0.05
for single-end reads.

```bash
sv_link --input sample.ann.vcf.gz --fulloutput sample_linked.vcf.gz --ref Homo_sapiens_assembly38.fasta --min_qual 300
sv_convert --input_vcf sample_linked.vcf.gz --output_vcf sample.vcf.gz --reference Homo_sapiens_assembly38.fasta
```

`sv_link` links the breakends of a germline annotated VCF and applies the final filters; `sv_convert` converts a
linked (germline) or GRIPSS (somatic) VCF. Their arguments have the names of the R scripts they replace
(`link_breakpoints.R`, `convert_vcf_format.R`). An output name ending in `.vcf.gz` is written bgzip-compressed with
a `.tbi` index; any other name is written as a plain VCF.

Compared with the R scripts, `sv_link` writes each FILTER once and never next to PASS (a linked insertion that R
writes as `imprecise;PASS`, one side passing, is PASS), gives each linked insertion the summed QUAL of its own two
sides, names the contig in the joined ALT of two linked single breakends on chrX/chrY, can number the equivalent
links (`eqv<n>`) in another order and declares only the FILTERs it writes; `sv_convert` writes the same records and
values, except that a deletion-insertion with a net loss, which R writes as an INS with a negative SVLEN, is a DEL
with the deleted bases in REF and the inserted bases in ALT. The VCFs are written with
pysam: empty `LOCAL_LINKED_BY` / `REMOTE_LINKED_BY` are left out, an INS END equal to POS is not written, floats have
6 significant digits, and the input header lines are kept.

They need no R or Bioconductor and run in seconds to a few minutes on a WGS sample.

```bash
sv_rescue_reads --input sample.cram --assembly sample.realigned_assembly.bam \
    --reference Homo_sapiens_assembly38.fasta --output_bam sample.rescued.bam --threads 4
```

`sv_rescue_reads` aligns the unplaced unmapped reads of the input (minimap2, pairs as pairs, cheap long gaps) to the
assembled haplotypes that carry an insertion of at least 50 bases or a soft clip of at least 30 bases. A read whose
primary alignment overlaps a haplotype's novel sequence by at least 30 bases with MAPQ 20 or more is written on the
reference, unpaired, through the haplotype's alignment (the novel bases are an insertion, or a soft clip at a read
end), with the input read group and NM. Of a CRAM it copies only the header and the unplaced containers, by the byte
offsets of the index (`--input_index`, default the input name + `.crai`). `--index_reference` also aligns to the
reference (about 20 GB more memory for hg38). A 40x HG002 WGS: about 2.1 million unmapped reads, 16 thousand rescued,
2 minutes and 1.6 GB.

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
