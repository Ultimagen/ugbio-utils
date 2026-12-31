# ugbio_core

This module includes common python scripts and utils for bioinformatics pipelines.

To install all the optional dependencies in the package run:

`uv sync --package ugbio_core --all-extras`

To install specific optional dependency in the package run:

`uv sync --package ugbio_core --extra <dependency name>`

## Alignment with FASTQ-based aligners

Two tools for aligning Ultima reads with bwameth or bwa-mem2 (used by the TrimAlignSortMeth workflow):

- `split_reads_for_alignment` splits an unaligned BAM/CRAM into shards by a hash of the read name. Mates stay together,
  and trimming failures go to a separate BAM.
- `restore_ug_tags` copies the Ultima tags and header, which these aligners drop, from the unaligned BAM to the aligned
  BAM.

```bash
split_reads_for_alignment --input sample.ucram --reads-per-shard 200000000 --output-prefix sample --threads 16
restore_ug_tags --aligned aligned.bam --input shards/sample.shard_0000.bam --dict ref.dict --output restored.bam --stats stats.tsv --bwameth
```
