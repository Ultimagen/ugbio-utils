# ugbio_featuremap

This module includes featuremap python scripts and utils for bioinformatics pipelines.

## featuremap-rs: per-shard filtering for `featuremap_to_dataframe`

`featuremap-rs/` is a Rust port of the per-region stage of `featuremap_to_dataframe` (bcftools query, awk explode,
polars cast, read filters). It reads one bgzipped single-sample featuremap VCF (e.g. a snvfind shard) and writes
the rows that pass the read filters to Parquet:

```bash
featuremap-rs filter --input shard.vcf.gz --output shard.filtered.parquet \
    --read-filters-json read_filters.json --read-filter-json-key filters_full_output \
    --drop-format GT AD X_TCM --threads 2
```

The per-shard outputs (in the order the shards are concatenated into the featuremap) are merged, downsampled and
counted by the unchanged Python code:

```bash
featuremap_to_dataframe --filtered-shards-list shards.txt --output out.parquet \
    --read-filters-json read_filters.json --read-filter-json-key filters_full_output \
    --downsample-reads N --downsample-seed S --per-class-counts-json out.per_class_counts.json ...
```

The result is identical to `featuremap_to_dataframe --input <concatenated featuremap>` with the same arguments
(explode mode, single-sample input). Inputs or filters whose Python result cannot be reproduced exactly are rejected
with an error. `tests/unit/test_featuremap_rs.py` compares the two paths. Build with
`cargo build --release --locked` in `featuremap-rs/`; it needs cmake and a C compiler, and htslib 1.25 is bundled.
The featuremap Docker image installs the binary into the venv.
