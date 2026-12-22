"""Build a small sv_convert regression fixture from a real GRIPSS (somatic) VCF.

Keeps every record of the GRIPSS VCF (a chr9 tumor/normal test, all filters) and moves it onto mini contigs made of
windows around each breakend and its partner, separated by N spacers. The samples are renamed ``normal`` and
``tumor``; header lines that record the producing commands (``##bcftools_*``, with run paths and sample ids) and
unused contigs are dropped. The output is bgzipped as ``fixture.gripss.vcf.gz``.

The R golden was written in the gridss image (``/opt/gridss``), then bgzipped::

    Rscript /opt/gridss/convert_vcf_format.R --input_vcf fixture.gripss.vcf.gz --output_vcf r_converted.vcf \
        --reference fixture_ref.fa

usage: make_fixture.py <gripss.vcf.gz> <reference.fa> <outdir>
"""

import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path

import pysam

vcf, ref_path, outdir = sys.argv[1:4]
out = Path(outdir)
out.mkdir(parents=True, exist_ok=True)
PAD, SPACER = 400, 200
SAMPLES = ("normal", "tumor")  # GRIPSS writes the reference (normal) sample first
BRACKET = re.compile(r"([\[\]])([^:\[\]]+):(\d+)([\[\]])")

header, recs = [], []
for line in gzip.open(vcf, "rt"):
    if line.startswith("#"):
        header.append(line.rstrip("\n"))
    else:
        recs.append(line.rstrip("\n").split("\t"))

intervals = defaultdict(list)
for c in recs:
    intervals[c[0]].append((int(c[1]) - PAD, int(c[1]) + PAD))
    bm = BRACKET.search(c[4])
    if bm:
        intervals[bm.group(2)].append((int(bm.group(3)) - PAD, int(bm.group(3)) + PAD))

ref = pysam.FastaFile(ref_path)
mini, offset = {}, {}
for chrom, iv in intervals.items():
    merged = []
    for s, e in sorted(iv):
        if merged and s <= merged[-1][1] + SPACER:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    seq, offs = "", []
    for s, e in merged:
        seq += "N" * SPACER
        offs.append((s, e, len(seq) - s + 1))  # new = old + shift
        seq += ref.fetch(chrom, s - 1, e)
    seq += "N" * SPACER
    mini[chrom], offset[chrom] = seq, offs


def shift(chrom, p):
    return next(p + d for s, e, d in offset[chrom] if s <= p <= e)


lines = []
for h in header:
    if h.startswith("##bcftools_"):
        continue
    m = re.match(r"##contig=<ID=([^,>]+),length=\d+(.*)$", h)
    if m:
        if m.group(1) in mini:
            lines.append(f"##contig=<ID={m.group(1)},length={len(mini[m.group(1)])}{m.group(2)}")
        continue
    lines.append("\t".join(h.split("\t")[:9] + list(SAMPLES)) if h.startswith("#CHROM") else h)
for c in recs:
    bm = BRACKET.search(c[4])
    if bm:
        np = shift(bm.group(2), int(bm.group(3)))
        c[4] = c[4][: bm.start()] + f"{bm.group(1)}{bm.group(2)}:{np}{bm.group(4)}" + c[4][bm.end() :]
    c[1] = str(shift(c[0], int(c[1])))
    lines.append("\t".join(c))
with open(out / "fixture.gripss.vcf", "w") as f:
    f.write("\n".join(lines) + "\n")
pysam.tabix_compress(str(out / "fixture.gripss.vcf"), str(out / "fixture.gripss.vcf.gz"), force=True)
(out / "fixture.gripss.vcf").unlink()
with open(out / "fixture_ref.fa", "w") as f:
    for chrom, seq in mini.items():
        f.write(f">{chrom}\n")
        for i in range(0, len(seq), 60):
            f.write(seq[i : i + 60] + "\n")
print(len(recs), "records;", {k: len(v) for k, v in mini.items()}, "bp")
