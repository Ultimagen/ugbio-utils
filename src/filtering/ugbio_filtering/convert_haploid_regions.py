"""Convert non-PAR sex-chromosome genotypes to haploid for male samples.
Caller must ensure that the input VCF is of male samples."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile

import pysam

# Floor for normalized probabilities before phred-scaling (avoids log10(0)).
_MIN_PROBABILITY = 1e-300
# Region end that covers any contig when copying whole contigs with tabix
_MAX_CONTIG_LENGTH = 2**31 - 1


def _in_regions(chrom: str, pos: int, regions: list[tuple[str, int, int]], end: int | None = None) -> bool:
    """Return True if the 1-based closed interval [pos, end] overlaps any 0-based half-open region.

    ``end`` defaults to ``pos`` (single position). For gVCF reference blocks pass INFO/END, so a
    block that starts outside a PAR but extends into it counts as PAR and is left unchanged.
    """
    if end is None:
        end = pos
    return any(c == chrom and s < end and pos <= e for c, s, e in regions)


def _read_par_regions(par_regions: str) -> dict[str, list[tuple[str, int, int]]]:
    regions_by_chrom: dict[str, list[tuple[str, int, int]]] = {}
    with open(par_regions) as par_file:
        for line in par_file:
            if not line.strip() or line.startswith("#"):
                continue
            chrom, start, end, *_ = line.rstrip().split("\t")
            regions_by_chrom.setdefault(chrom, []).append((chrom, int(start), int(end)))
    if not regions_by_chrom:
        raise ValueError("PAR regions BED contains no intervals")
    return regions_by_chrom


def _convert_to_haploid(variant: pysam.VariantRecord) -> pysam.VariantRecord:
    call = variant.samples[0]
    pls = call.get("PL")
    if pls is None:
        raise ValueError("PL field is required to convert genotypes to haploid")
    num_alleles = len(variant.alts) + 1
    if len(pls) <= num_alleles:
        return variant

    # Plain Python rather than numpy: arrays have 2-3 elements, so numpy call overhead dominates.
    # round() is round-half-to-even like np.rint, so results match the numpy implementation.
    hom_pls = [pls[i * (i + 3) // 2] for i in range(num_alleles)]
    min_hom_pl = min(hom_pls)
    probabilities = [10 ** (-(pl - min_hom_pl) / 10) for pl in hom_pls]
    total = sum(probabilities)
    haploid_pls = [round(-10 * math.log10(max(p / total, _MIN_PROBABILITY))) for p in probabilities]
    min_pl = min(haploid_pls)
    haploid_pls = [pl - min_pl for pl in haploid_pls]

    # Called allele is the lowest-index allele with PL 0; GQ is the second-smallest PL.
    called = haploid_pls.index(0)
    gq = min((pl for allele, pl in enumerate(haploid_pls) if allele != called), default=0)

    if call["GT"][0] is None:
        called = None
    call["GT"] = (called,)
    call["GQ"] = 0 if called is None else gq
    call["PL"] = haploid_pls
    return variant


def _needs_conversion(variant: pysam.VariantRecord, chrom_regions: list[tuple[str, int, int]] | None) -> bool:
    return chrom_regions is not None and not _in_regions(variant.chrom, variant.pos, chrom_regions, end=variant.stop)


def _convert_all_records(reader: pysam.VariantFile, output_vcf: str, regions_by_chrom: dict) -> None:
    """Fallback for unindexed input: parse every record with pysam."""
    with pysam.VariantFile(output_vcf, mode="wz", header=reader.header) as writer:
        for variant in reader:
            if _needs_conversion(variant, regions_by_chrom.get(variant.chrom)):
                variant = _convert_to_haploid(variant)  # noqa: PLW2901
            writer.write(variant)


def _convert_by_contig(
    reader: pysam.VariantFile, input_vcf: str, output_vcf: str, regions_by_chrom: dict, threads: int
) -> None:
    """Parse only contigs listed in the PAR BED; copy all other contigs as raw text with tabix.

    Everything is streamed, in input contig order, into a single bgzip process.
    """
    contigs = pysam.TabixFile(input_vcf).contigs  # index order == file order
    # Consecutive runs of contigs that are either all copied (False) or all parsed (True)
    groups: list[tuple[bool, list[str]]] = []
    for contig in contigs:
        parse = contig in regions_by_chrom
        if groups and groups[-1][0] == parse:
            groups[-1][1].append(contig)
        else:
            groups.append((parse, [contig]))

    with open(output_vcf, "wb") as out_fh, tempfile.TemporaryDirectory() as tmpdir:
        bgzip = subprocess.Popen(["bgzip", "-@", str(threads), "-c"], stdin=subprocess.PIPE, stdout=out_fh)  # noqa: S603, S607
        try:
            out = bgzip.stdin
            out.write(str(reader.header).encode())
            for group_index, (parse, group_contigs) in enumerate(groups):
                if parse:
                    for contig in group_contigs:
                        chrom_regions = regions_by_chrom[contig]
                        for variant in reader.fetch(contig):
                            if _needs_conversion(variant, chrom_regions):
                                variant = _convert_to_haploid(variant)  # noqa: PLW2901
                            out.write(str(variant).encode())
                else:
                    # Region file instead of region strings: alt contig names may contain ':'
                    regions_bed = os.path.join(tmpdir, f"copy_{group_index}.bed")
                    with open(regions_bed, "w") as bed_fh:
                        bed_fh.writelines(f"{contig}\t0\t{_MAX_CONTIG_LENGTH}\n" for contig in group_contigs)
                    out.flush()
                    subprocess.run(["tabix", "-R", regions_bed, input_vcf], stdout=out, check=True)  # noqa: S603, S607
        finally:
            bgzip.stdin.close()
            if bgzip.wait() != 0:
                raise RuntimeError(f"bgzip failed with exit code {bgzip.returncode}")


def convert_haploid_regions(input_vcf: str, output_vcf: str, par_regions: str, threads: int = 1) -> None:
    """Convert genotypes outside the PAR regions to haploid, on contigs listed in the PAR BED.

    Records on other contigs are copied unchanged. If the input is bgzipped and tabix-indexed,
    they are copied as raw text without being parsed, which is much faster for whole-genome
    (base-pair resolution) gVCFs. ``threads`` is the number of bgzip compression threads.
    """
    with pysam.VariantFile(input_vcf) as reader:
        if len(reader.header.samples) != 1:
            raise ValueError(f"Expected single-sample VCF, found {len(reader.header.samples)} samples")
        regions_by_chrom = _read_par_regions(par_regions)
        if reader.index is not None and reader.compression == "BGZF":
            _convert_by_contig(reader, input_vcf, output_vcf, regions_by_chrom, threads)
        else:
            _convert_all_records(reader, output_vcf, regions_by_chrom)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert non-PAR sex-chromosome genotypes to haploid.",
    )
    parser.add_argument("--input_vcf", required=True)
    parser.add_argument("--output_vcf", required=True)
    parser.add_argument("--par_regions", required=True, help="PAR regions BED file (0-based, half-open)")
    parser.add_argument("--threads", type=int, default=1, help="bgzip compression threads (indexed input only)")
    args = parser.parse_args(argv)
    convert_haploid_regions(args.input_vcf, args.output_vcf, args.par_regions, threads=args.threads)


if __name__ == "__main__":
    main()
