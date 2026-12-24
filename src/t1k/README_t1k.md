# ugbio T1K

A docker for running [T1K](https://github.com/mourisl/T1K) — a fast and accurate tool for genotyping HLA and KIR loci from sequencing data.

The image builds T1K v1.0.9 from [Ultimagen/T1K](https://github.com/Ultimagen/T1K), which adds to `bam-extractor` one-pass extraction for several targets (repeatable `-f`/`-o`) and `--mateBuffer`, which collects the candidates' mates in the same pass.
