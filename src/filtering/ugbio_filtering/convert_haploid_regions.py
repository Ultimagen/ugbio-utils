"""Convert non-PAR sex-chromosome genotypes to haploid for male samples.
Caller must ensure that the input VCF is of male samples."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile
from itertools import groupby

import pysam
from ugbio_core.logger import logger
from ugbio_core.vcf_utils import VcfUtils

# Same as eevee ug_postproc (MAX_CONFIDENCE in phred_utils.h): floor for normalized probabilities
# before phred-scaling, which caps haploid PLs and GQ at 99.
_MAX_CONFIDENCE = 1.0 - 1.25e-10
_MIN_PROBABILITY = 1.0 - _MAX_CONFIDENCE
_MAX_HAPLOID_PL = round(-10 * math.log10(_MIN_PROBABILITY))
# Region end that covers any contig when copying whole contigs with tabix
_MAX_CONTIG_LENGTH = 2**31 - 1
# Contigs converted to haploid by default (hg38-style and b37-style names)
DEFAULT_SEX_CHROMOSOMES = ("chrX", "chrY", "X", "Y")


def _in_regions(pos: int, end: int, regions: list[tuple[int, int]]) -> bool:
    """Check whether a record overlaps any of the given regions.

    For gVCF reference blocks ``end`` is INFO/END, so a block that starts outside a PAR but
    extends into it overlaps it.

    Parameters
    ----------
    pos : int
        1-based record start (VCF POS).
    end : int
        1-based inclusive record end (``variant.stop``; INFO/END for gVCF blocks).
    regions : list[tuple[int, int]]
        0-based half-open ``(start, end)`` intervals on the record's contig.

    Returns
    -------
    bool
        True if ``[pos, end]`` overlaps at least one region.
    """
    return any(s < end and pos <= e for s, e in regions)


def _split_at_regions(pos: int, end: int, regions: list[tuple[int, int]]) -> list[tuple[int, int, bool]]:
    """Split a record span at region boundaries.

    Parameters
    ----------
    pos : int
        1-based start.
    end : int
        1-based inclusive end.
    regions : list[tuple[int, int]]
        0-based half-open ``(start, end)`` intervals.

    Returns
    -------
    list[tuple[int, int, bool]]
        1-based inclusive ``(start, end, in_region)`` segments covering ``[pos, end]`` in order.
    """
    segments = []
    current = pos
    for start, stop in sorted(regions):
        first, last = max(pos, start + 1), min(end, stop)
        if first > last:
            continue
        if current < first:
            segments.append((current, first - 1, False))
        segments.append((first, last, True))
        current = last + 1
    if current <= end:
        segments.append((current, end, False))
    return segments


def _split_block(
    variant: pysam.VariantRecord, par_regions: list[tuple[int, int]], reference: pysam.FastaFile
) -> list[pysam.VariantRecord]:
    """Split a gVCF block at the PAR boundaries; pieces outside the PARs are converted to haploid.

    Each new piece gets the reference base at its start as REF, so joint calling sees valid blocks.

    Parameters
    ----------
    variant : pysam.VariantRecord
        gVCF reference block (has INFO/END) that overlaps a PAR interval.
    par_regions : list[tuple[int, int]]
        0-based half-open PAR intervals on the block's contig.
    reference : pysam.FastaFile
        Reference genome of the gVCF.

    Returns
    -------
    list[pysam.VariantRecord]
        The pieces, in order.

    Raises
    ------
    ValueError
        If the reference base at the block start does not match its REF (wrong reference).
    """
    ref_base = reference.fetch(variant.chrom, variant.start, variant.start + 1).upper()
    if ref_base != variant.ref.upper():
        raise ValueError(
            f"Reference base {ref_base!r} at {variant.chrom}:{variant.pos} does not match REF {variant.ref!r}"
        )
    pieces = []
    for start, end, in_par in _split_at_regions(variant.pos, variant.stop, par_regions):
        piece = variant.copy()
        if start != variant.pos:
            piece.ref = reference.fetch(variant.chrom, start - 1, start).upper()
            piece.start = start - 1
        piece.stop = end
        pieces.append(piece if in_par else _convert_to_haploid(piece))
    return pieces


def _read_par_regions(par_regions: str) -> dict[str, list[tuple[int, int]]]:
    """Read PAR intervals from a BED file.

    Parameters
    ----------
    par_regions : str
        Path to a BED file (0-based, half-open). Empty lines and ``#`` comments are skipped.

    Returns
    -------
    dict[str, list[tuple[int, int]]]
        Contig -> list of ``(start, end)`` intervals.

    Raises
    ------
    ValueError
        If the BED file contains no intervals.
    """
    regions_by_chrom: dict[str, list[tuple[int, int]]] = {}
    with open(par_regions) as par_file:
        for line in par_file:
            if not line.strip() or line.startswith("#"):
                continue
            chrom, start, end, *_ = line.rstrip().split("\t")
            regions_by_chrom.setdefault(chrom, []).append((int(start), int(end)))
    if not regions_by_chrom:
        raise ValueError("PAR regions BED contains no intervals")
    return regions_by_chrom


def _haploid_pls(hom_pls: list[int]) -> list[int]:
    """Compute haploid PLs from the homozygous diploid PLs.

    The homozygous likelihoods are renormalized, phred-scaled (capped at 99) and shifted so the
    minimum is 0.

    Parameters
    ----------
    hom_pls : list[int]
        Diploid PLs of the homozygous genotypes, one per allele (``PL[i*(i+3)//2]`` for allele ``i``).

    Returns
    -------
    list[int]
        Haploid PLs, one per allele, with minimum 0.
    """
    min_hom_pl = min(hom_pls)
    probabilities = [10 ** (-(pl - min_hom_pl) / 10) for pl in hom_pls]
    total = sum(probabilities)
    haploid_pls = [round(-10 * math.log10(max(p / total, _MIN_PROBABILITY))) for p in probabilities]
    min_pl = min(haploid_pls)
    return [pl - min_pl for pl in haploid_pls]


def _convert_to_haploid(variant: pysam.VariantRecord) -> pysam.VariantRecord:
    """Convert the first sample's diploid GT/GQ/PL to haploid, in place.

    Records with a missing PL value (``PL=.``) or an already haploid PL are returned unchanged.
    The called allele is the one with haploid PL 0; a missing GT stays missing with GQ 0.

    Parameters
    ----------
    variant : pysam.VariantRecord
        Record to convert.

    Returns
    -------
    pysam.VariantRecord
        The same record object, modified in place.

    Raises
    ------
    ValueError
        If the record has no PL field.
    """
    call = variant.samples[0]
    pls = call.get("PL")
    if pls is None:
        raise ValueError("PL field is required to convert genotypes to haploid")
    if pls[0] is None:  # PL=. (missing value): nothing to convert
        return variant
    num_alleles = len(variant.alleles)  # alts is None for ALT=.
    # A haploid PL has one value per allele (a diploid PL has n*(n+1)/2): already haploid
    if len(pls) == num_alleles:
        return variant

    if num_alleles == 2:  # noqa: PLR2004
        # Fast path for biallelic records (most gVCF blocks): same result as _haploid_pls in integer math
        diff = pls[2] - pls[0]
        gq = min(abs(diff), _MAX_HAPLOID_PL)
        called, haploid_pls = (0, [0, gq]) if diff >= 0 else (1, [gq, 0])
    else:
        haploid_pls = _haploid_pls([pls[i * (i + 3) // 2] for i in range(num_alleles)])
        # Called allele is the lowest-index allele with PL 0; GQ is the second-smallest PL.
        called = haploid_pls.index(0)
        gq = sorted(haploid_pls)[1]

    if call["GT"][0] is None:
        called = None
    call["GT"] = (called,)
    call["GQ"] = 0 if called is None else gq
    call["PL"] = haploid_pls
    return variant


def _ensure_tabix_index(input_vcf: str) -> None:
    """Validate the input VCF and create its .tbi index next to it if missing.

    Parameters
    ----------
    input_vcf : str
        Path to the input VCF.

    Raises
    ------
    ValueError
        If the input is not a bgzipped VCF (.vcf.gz) or does not have exactly one sample.
    """
    with pysam.VariantFile(input_vcf) as reader:
        if reader.format != "VCF" or reader.compression != "BGZF":
            raise ValueError(
                f"Expected a bgzipped VCF (.vcf.gz), got {reader.format}/{reader.compression}: {input_vcf}"
            )
        if len(reader.header.samples) != 1:
            raise ValueError(f"Expected single-sample VCF, found {len(reader.header.samples)} samples")
    if not os.path.exists(f"{input_vcf}.tbi"):
        logger.info(f"No .tbi index for {input_vcf}, creating it")
        VcfUtils().index_vcf(input_vcf)


def _write_converted_contig(
    out, reader: pysam.VariantFile, contig: str, par_regions: list[tuple[int, int]], reference: pysam.FastaFile
) -> None:
    """Write the records of a sex chromosome, converting those that do not overlap a PAR interval.

    gVCF blocks that cross a PAR boundary are split there; other records overlapping a PAR are unchanged.

    Parameters
    ----------
    out : BinaryIO
        Uncompressed output stream (stdin of the bgzip process).
    reader : pysam.VariantFile
        Indexed input VCF.
    contig : str
        Sex chromosome to process.
    par_regions : list[tuple[int, int]]
        0-based half-open PAR intervals on ``contig``; empty to convert the whole contig.
    reference : pysam.FastaFile
        Reference genome, for the REF base of split blocks.
    """
    if not par_regions:
        logger.warning(f"No PAR intervals for {contig} in the PAR BED: converting the whole contig to haploid")
    for variant in reader.fetch(contig):
        if not _in_regions(variant.pos, variant.stop, par_regions):
            records = [_convert_to_haploid(variant)]
        elif variant.rlen > len(variant.ref):  # gVCF block (INFO/END past REF); pysam hides END from info
            records = _split_block(variant, par_regions, reference)
        else:
            records = [variant]
        out.write("".join(map(str, records)).encode())


def _copy_contigs(out, input_vcf: str, contigs: list[str], regions_bed: str) -> None:
    """Copy the records of whole contigs as raw text with tabix, without parsing them.

    Parameters
    ----------
    out : BinaryIO
        Uncompressed output stream (stdin of the bgzip process).
    input_vcf : str
        Path to the tabix-indexed input VCF.
    contigs : list[str]
        Contigs to copy, in input file order.
    regions_bed : str
        Path for the temporary regions BED passed to ``tabix -R``.
    """
    # Region file instead of region strings: alt contig names may contain ':'.
    # tabix -R outputs regions in BED order, so writing them in file order keeps the output sorted.
    with open(regions_bed, "w") as bed_fh:
        bed_fh.writelines(f"{contig}\t0\t{_MAX_CONTIG_LENGTH}\n" for contig in contigs)
    out.flush()
    subprocess.run(["tabix", "-R", regions_bed, input_vcf], stdout=out, check=True)  # noqa: S603, S607


def _convert_by_contig(
    input_vcf: str, output_vcf: str, par_by_sex_chromosome: dict[str, list[tuple[int, int]]], reference: str
) -> None:
    """Convert the sex chromosomes and copy all other contigs into a bgzipped output VCF.

    Only the sex chromosomes are parsed; all other contigs are copied as raw text with tabix.
    Everything is streamed, in input contig order, into a single bgzip process.

    Parameters
    ----------
    input_vcf : str
        Path to the tabix-indexed, bgzipped input VCF.
    output_vcf : str
        Path to the bgzipped output VCF.
    par_by_sex_chromosome : dict[str, list[tuple[int, int]]]
        Sex chromosome -> its 0-based half-open PAR intervals (empty list if none).
    reference : str
        Path to the reference FASTA (indexed).

    Raises
    ------
    RuntimeError
        If bgzip exits with a non-zero code.
    """
    with (
        pysam.VariantFile(input_vcf) as reader,
        pysam.FastaFile(reference) as fasta,
        open(output_vcf, "wb") as out_fh,
        tempfile.TemporaryDirectory() as tmpdir,
    ):
        bgzip = subprocess.Popen(["bgzip", "-c"], stdin=subprocess.PIPE, stdout=out_fh)  # noqa: S603, S607
        out = bgzip.stdin
        try:
            out.write(str(reader.header).encode())
            # Index order == file order. Split it into consecutive runs of sex chromosomes (parsed and
            # converted) and other contigs (copied as raw text).
            runs = groupby(reader.index, key=lambda contig: contig in par_by_sex_chromosome)
            for group_index, (sex_chromosome, group) in enumerate(runs):
                if sex_chromosome:
                    for contig in group:
                        _write_converted_contig(out, reader, contig, par_by_sex_chromosome[contig], fasta)
                else:
                    _copy_contigs(out, input_vcf, list(group), os.path.join(tmpdir, f"copy_{group_index}.bed"))
        finally:
            out.close()
            if bgzip.wait() != 0:
                raise RuntimeError(f"bgzip failed with exit code {bgzip.returncode}")


def convert_haploid_regions(
    input_vcf: str,
    output_vcf: str,
    par_regions: str,
    reference: str,
    sex_chromosomes: list[str] | tuple[str, ...] = DEFAULT_SEX_CHROMOSOMES,
) -> None:
    """Convert genotypes on sex chromosomes outside the PAR regions to haploid.

    Records overlapping a PAR interval are left unchanged, except gVCF blocks that cross a PAR boundary:
    they are split at the boundary and the pieces outside the PAR are converted. A sex chromosome
    with no BED intervals is converted in full. Only sex chromosomes are parsed; records on other
    contigs are copied as raw text with tabix, which is much faster for whole-genome (base-pair
    resolution) gVCFs.

    Parameters
    ----------
    input_vcf : str
        Path to a single-sample bgzipped VCF/gVCF (.vcf.gz) of a male sample. If its .tbi index
        is missing, it is created next to the VCF.
    output_vcf : str
        Path to the bgzipped output VCF (not indexed).
    par_regions : str
        PAR regions BED (0-based, half-open; assembly-specific). Every BED contig must be one of
        ``sex_chromosomes``.
    reference : str
        Reference FASTA of the input (with .fai), for the REF base of split gVCF blocks.
    sex_chromosomes : list[str] | tuple[str, ...], optional
        Contigs to convert to haploid outside the PARs, by default ``DEFAULT_SEX_CHROMOSOMES``.

    Raises
    ------
    ValueError
        If the PAR BED is empty or has contigs outside ``sex_chromosomes``, or the input is not a
        single-sample bgzipped VCF, or a split block's REF does not match ``reference``.
    """
    regions_by_chrom = _read_par_regions(par_regions)
    unexpected_contigs = sorted(set(regions_by_chrom) - set(sex_chromosomes))
    if unexpected_contigs:
        raise ValueError(f"PAR BED contigs {unexpected_contigs} are not in sex_chromosomes {list(sex_chromosomes)}")
    par_by_sex_chromosome = {contig: regions_by_chrom.get(contig, []) for contig in sex_chromosomes}

    _ensure_tabix_index(input_vcf)
    _convert_by_contig(input_vcf, output_vcf, par_by_sex_chromosome, reference)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point.

    Parameters
    ----------
    argv : list[str] | None, optional
        Command-line arguments (without the program name), by default ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(
        description="Convert non-PAR sex-chromosome genotypes to haploid.",
    )
    parser.add_argument("--input_vcf", required=True)
    parser.add_argument("--output_vcf", required=True)
    parser.add_argument("--par_regions", required=True, help="PAR regions BED file (0-based, half-open)")
    parser.add_argument("--reference", required=True, help="Reference FASTA (with .fai) of the input VCF")
    parser.add_argument(
        "--sex_chromosomes",
        nargs="+",
        default=list(DEFAULT_SEX_CHROMOSOMES),
        help="Contigs to convert to haploid outside the PARs (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    convert_haploid_regions(
        args.input_vcf, args.output_vcf, args.par_regions, args.reference, sex_chromosomes=args.sex_chromosomes
    )


if __name__ == "__main__":
    main()
