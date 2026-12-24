"""
Synthetic inputs of the cohort CNV caller tests (src/cnv/tests/resources/cohort_cnv); the expected_* files are the
outputs of the R cn.mops scripts of ugbio_cnv:1.36.1 on them.

A 1 kb binned cohort (chr1, chr2, chrX, chrY; males and females) as CSV.gz (converted to a GRanges RDS for the
R scripts) and as the cohort parquet, its ploidy file with the test sample (a male) last, a per-base style
bedGraph of the test sample with deletions and duplications, and the .fai.
"""

import gzip
import sys

import numpy as np
import pandas as pd
from ugbio_cnv.cohort_io import write_cohort_parquet

CHROMS = {"chr1": 2400, "chr2": 1200, "chrX": 1000, "chrY": 300}  # bins of 1 kb
N_COHORT = 20
DEPTH = 30.0


def main(out_dir: str) -> None:
    rng = np.random.default_rng(20261125)
    ploidy = np.array([1 if i % 2 else 2 for i in range(N_COHORT)] + [1])  # chrX copies; the test sample is male
    rows = []
    for chrom, nb in CHROMS.items():
        start = np.arange(nb) * 1000 + 1
        rows.append(pd.DataFrame({"seqnames": chrom, "start": start, "end": start + 999}))
    bins = pd.concat(rows, ignore_index=True)
    chrom = bins["seqnames"].to_numpy()
    nbins = len(bins)
    # copy number of every bin and sample: 2 on autosomes, by ploidy on chrX / chrY, N-like gaps with no reads
    cn = np.full((nbins, N_COHORT + 1), 2.0)
    for k, pl in enumerate(ploidy):
        cn[chrom == "chrX", k] = pl
        cn[chrom == "chrY", k] = 1 if pl == 1 else 0
    gap = np.zeros(nbins, dtype=bool)
    for c, lo, hi in (("chr1", 0, 15), ("chr1", 1200, 1230), ("chrX", 0, 10), ("chr2", 1190, 1200)):
        gap[np.flatnonzero(chrom == c)[lo:hi]] = True
    # a few cohort CNVs, and the test sample's events (deletions, a duplication, moderate changes)
    cn[np.flatnonzero(chrom == "chr2")[300:340], 3] = 1
    cn[np.flatnonzero(chrom == "chr1")[1800:1830], 7] = 3
    t = N_COHORT
    c1 = np.flatnonzero(chrom == "chr1")
    cn[c1[400:460], t] = 1
    cn[c1[700:705], t] = 0
    cn[c1[1500:1580], t] = 3
    cn[c1[2000:2100], t] = 1.4
    c2 = np.flatnonzero(chrom == "chr2")
    cn[c2[600:700], t] = 2.6
    cx = np.flatnonzero(chrom == "chrX")
    cn[cx[500:540], t] = 2
    lib = rng.uniform(0.7, 1.4, N_COHORT + 1)  # library sizes
    noise = rng.gamma(40, 1 / 40, (nbins, N_COHORT + 1))
    lam = DEPTH / 2 * cn * lib * noise
    lam[gap] = 0
    counts = rng.poisson(lam).astype(np.float64) / 1.0
    cohort = bins.copy()
    for k in range(N_COHORT):
        cohort[f"S{k:02d}"] = counts[:, k]
    cohort.to_csv(f"{out_dir}/cohort.csv.gz", index=False)  # the input of the R goldens
    write_cohort_parquet(
        cohort.rename(columns={"seqnames": "chrom"}).set_index(["chrom", "start", "end"]), f"{out_dir}/cohort.parquet"
    )
    with open(f"{out_dir}/cohort_plus_sample.ploidy", "w") as f:
        f.write("\n".join(str(p) for p in ploidy) + "\n")
    with open(f"{out_dir}/ref.fa.fai", "w") as f:
        for c, nb in CHROMS.items():
            f.write(f"{c}\t{nb * 1000 + 537}\t0\t60\t61\n")
    # bedGraph of the test sample: a few runs per bin with depth > 0 (like mosdepth per-base with awk $4 > 0)
    with gzip.open(f"{out_dir}/sample.bedGraph.gz", "wt") as f:
        for b in range(nbins):
            if counts[b, t] == 0:
                continue
            s0 = int(bins["start"][b]) - 1
            cuts = np.sort(rng.choice(np.arange(1, 1000), size=3, replace=False))
            edges = [0, *cuts.tolist(), 1000]
            vals = rng.poisson(counts[b, t], len(edges) - 1)
            vals[0] = max(vals[0], 1)
            for (a, e), v in zip(zip(edges[:-1], edges[1:]), vals):
                if v > 0:
                    f.write(f"{chrom[b]}\t{s0 + a}\t{s0 + e}\t{v}\n")
    print(f"{nbins} bins, {N_COHORT} cohort samples + test sample")


if __name__ == "__main__":
    main(sys.argv[1])
