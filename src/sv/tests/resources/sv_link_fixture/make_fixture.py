"""Build a small sv_link/sv_convert regression fixture from real SE windows.

Picks windows around linked calls of every link type (asm, bebeins, bpbeins, dsb, eqv) on chr21, chrX and chrY
from the R linked output, keeps the annotated records inside the windows (and whose mate is inside too), and moves
them onto mini contigs made of the window sequences separated by N spacers.

Header lines that record the producing commands (``##bcftools_*``, with run paths and sample ids) are dropped; the
output is bgzipped as ``fixture.ann.vcf.gz``.

The sv_link goldens (the .tbi indexes are not kept)::

    sv_link --input fixture.ann.vcf.gz --fulloutput expected_linked.vcf.gz --ref fixture_ref.fa --min_qual 300
    sv_link --input fixture.ann.vcf.gz --fulloutput expected_linked_default.vcf.gz --ref fixture_ref.fa

The R goldens of sv_convert were written in the gridss image (``/opt/gridss``), then bgzipped::

    Rscript /opt/gridss/link_breakpoints.R --input fixture.ann.vcf.gz --fulloutput r_linked.vcf \
        --ref fixture_ref.fa --min_qual 300 --scriptdir /opt/gridss/
    Rscript /opt/gridss/convert_vcf_format.R --input_vcf r_linked.vcf.bgz --output_vcf r_converted.vcf \
        --reference fixture_ref.fa

usage: make_fixture.py <ann.vcf.gz> <R linked.vcf.bgz> <reference.fa> <outdir>
"""

import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path

import pysam

ann, linked, ref_path, outdir = sys.argv[1:5]
out = Path(outdir)
out.mkdir(parents=True, exist_ok=True)
CHROMS = ("chr21", "chrX", "chrY")
PER_TYPE = 2
PAD, SPACER = 300, 200

recs = [line.rstrip("\n").split("\t") for line in gzip.open(linked, "rt") if line[0] != "#"]
pos = {c[2]: (c[0], int(c[1])) for c in recs}
members = defaultdict(list)
for c in recs:
    info = dict((kv.split("=", 1) + [""])[:2] for kv in c[7].split(";"))
    for lb in info.get("LOCAL_LINKED_BY", "").split(","):
        if lb:
            members[lb].append(c[2])
mate = {}
for c in recs:
    m = re.search(r"(?:^|;)MATEID=([^;]+)", c[7])
    if m:
        mate[c[2]] = m.group(1)

picked = defaultdict(int)
intervals = defaultdict(list)
for lb, ids in sorted(members.items()):
    kind = "asm" if "/" in lb else re.sub(r"\d+$", "", lb)
    ids_and_mates = ids + [mate[i] for i in ids if i in mate]
    chroms = {pos[i][0] for i in ids_and_mates if i in pos}
    if len(chroms) != 1 or (chrom := chroms.pop()) not in CHROMS or picked[(kind, chrom)] >= PER_TYPE:
        continue
    ps = [pos[i][1] for i in ids_and_mates if i in pos]
    if max(ps) - min(ps) > 2000:
        continue
    picked[(kind, chrom)] += 1
    intervals[chrom].append((min(ps) - PAD, max(ps) + PAD))
print(dict(picked))

# merge intervals, assign offsets on the mini contig
windows = {}
for chrom, iv in intervals.items():
    iv.sort()
    merged = []
    for s, e in iv:
        if merged and s <= merged[-1][1] + SPACER:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    windows[chrom] = merged

ref = pysam.FastaFile(ref_path)
mini, offset = {}, {}
for chrom, ws in windows.items():
    seq, offs = "", []
    for s, e in ws:
        seq += "N" * SPACER
        offs.append((s, e, len(seq) - s + 1))  # new = old + shift
        seq += ref.fetch(chrom, s - 1, e)
    seq += "N" * SPACER
    mini[chrom], offset[chrom] = seq, offs


def shift(chrom, p):
    for s, e, d in offset.get(chrom, []):
        if s <= p <= e:
            return p + d
    return None


header, body = [], []
for line in gzip.open(ann, "rt"):
    if line.startswith("#"):
        header.append(line.rstrip("\n"))
        continue
    c = line.rstrip("\n").split("\t")
    if c[0] not in windows or shift(c[0], int(c[1])) is None:
        continue
    body.append(c)
ids = {c[2] for c in body}
kept = []
for c in body:
    m = re.search(r"(?:^|;)MATEID=([^;]+)", c[7])
    if m and m.group(1) not in ids:
        continue
    alt = c[4]
    bm = re.search(r"([\[\]])([^:\[\]]+):(\d+)([\[\]])", alt)
    if bm:
        np = shift(bm.group(2), int(bm.group(3)))
        if np is None:
            continue
        alt = alt[: bm.start()] + f"{bm.group(1)}{bm.group(2)}:{np}{bm.group(4)}" + alt[bm.end() :]
    c[1], c[4] = str(shift(c[0], int(c[1]))), alt
    kept.append(c)
lines = []
for h in header:
    if h.startswith("##bcftools_"):
        continue
    if re.match(r"##contig=<ID=chr[^,]*_", h):  # alt/decoy contigs: not needed, keeps the fixture small
        continue
    m = re.match(r"##contig=<ID=([^,>]+),length=\d+(.*)$", h)
    if m and m.group(1) in mini:
        lines.append(f"##contig=<ID={m.group(1)},length={len(mini[m.group(1)])}{m.group(2)}")
    else:
        lines.append(h)
with open(out / "fixture.ann.vcf", "w") as f:
    f.write("\n".join(lines) + "\n")
    for c in kept:
        f.write("\t".join(c) + "\n")
pysam.tabix_compress(str(out / "fixture.ann.vcf"), str(out / "fixture.ann.vcf.gz"), force=True)
(out / "fixture.ann.vcf").unlink()
with open(out / "fixture_ref.fa", "w") as f:
    for chrom, seq in mini.items():
        f.write(f">{chrom}\n")
        for i in range(0, len(seq), 60):
            f.write(seq[i : i + 60] + "\n")
print(len(kept), "records;", {k: len(v) for k, v in mini.items()}, "bp")
