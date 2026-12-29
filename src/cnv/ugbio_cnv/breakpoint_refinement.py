"""
Refine CNV breakpoints to split-read junctions, or shrink deletions with discordant pairs.

For each DEL/DUP call, primary reads (MAPQ >= 20) within +-window of either edge that carry an SA tag on the same
chromosome and strand are split into their two aligned pieces, ordered along the read:
  DEL: piece 1 ends at the left breakpoint L, piece 2 starts at the right breakpoint R (R > L)
  DUP (tandem): piece 1 ends at the duplication end E, piece 2 starts at the duplication start S (S < E)
When the two pieces overlap on the read by h bases (microhomology at the junction: the aligner puts the shared bases
in both pieces), the junction is left-normalized as in VCF: L - h for a deletion, E - h for a duplication.
Junctions are grouped by similar position (+-100 bp) and size (+-10%); the largest group with >= 2 reads replaces the
call's breakpoints (BREAKPOINT_SOURCE=split_read). Calls > 3 kb only accept junctions at least half their size, so
a small indel near a large event cannot shrink it, and no call is refined below min_len (500 bp, the caller's
minimum). Without a junction, DEL calls are shrunk to the interval allowed by FR discordant pairs spanning both edges
(BREAKPOINT_SOURCE=pair), also to no less than min_len. Otherwise the call is unchanged
(BREAKPOINT_SOURCE=depth). The depth breakpoints are kept in DEPTH_START / DEPTH_END; BREAKPOINT_SUPPORT is the
number of reads or pairs used. REF_REPEAT_FRAC is the share of the reference 12-mers in the depth interval that occur
more than once in it (tandem repeats are high), written when the reference is given.
"""

import argparse
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
import pysam
from ugbio_cnv.analyze_cnv_breakpoint_reads import junction_svtype
from ugbio_cnv.cnv_vcf_consts import CNV_INFO_TAGS, CNV_SOURCE_DEPTH, CNV_SOURCE_PAIR, CNV_SOURCE_SPLIT_READ
from ugbio_cnv.multi_alignment_file import MultiAlignmentFile
from ugbio_core.logger import logger

CIGAR_PATTERN = re.compile(r"(\d+)([MIDNSHP=X])")
REPEAT_KMER = 12
REPEAT_MAX_LEN = 20_000  # longer intervals: the first and last REPEAT_MAX_LEN / 2 bases


def reference_repeat_frac(fasta: pysam.FastaFile, chrom: str, start: int, end: int, k: int = REPEAT_KMER) -> float:
    """Share of the reference k-mers in [start, end) (0-based) that occur more than once in it; N k-mers skipped."""
    if end - start > REPEAT_MAX_LEN:
        half = REPEAT_MAX_LEN // 2
        seq = fasta.fetch(chrom, start, start + half).upper() + fasta.fetch(chrom, end - half, end).upper()
    else:
        seq = fasta.fetch(chrom, start, end).upper()
    counts = Counter(seq[i : i + k] for i in range(len(seq) - k + 1))
    counts = {kmer: n for kmer, n in counts.items() if "N" not in kmer}
    total = sum(counts.values())
    return sum(n for n in counts.values() if n > 1) / total if total else 0.0


def _add_ref_repeat_frac(records: list, reference: str | None):
    """REF_REPEAT_FRAC over each call's depth interval (DEPTH_START - DEPTH_END); skipped without a reference (BAM)."""
    if not reference:
        return
    with pysam.FastaFile(reference) as fasta:
        for r in records:
            frac = reference_repeat_frac(fasta, r.chrom, r.info["DEPTH_START"] - 1, r.info["DEPTH_END"])
            r.info["REF_REPEAT_FRAC"] = round(frac, 3)


@dataclass
class RefineParams:
    window: int = 1500  # search reads within +-window of each call edge
    min_reads: int = 2  # split reads (or pairs) needed to move a breakpoint
    min_mapq: int = 20  # primary read MAPQ
    min_sa_mapq: int = 1  # supplementary alignment MAPQ (from the SA tag)
    pos_tol: int = 100  # junctions in one group: start within +-pos_tol ...
    size_tol: float = 0.10  # ... and size within +-size_tol
    min_len: int = 500  # a refined call keeps at least the caller's minimum length; shorter junctions are not used
    small_call: int = 3000  # longer calls need a junction of >= 0.5 x their size
    max_edge_shift: int = 2000  # a junction's start and end must lie within this of the call's start and end


def read_length_from_cigar(cigar: str) -> int:
    """Read length (incl. soft and hard clips) from a CIGAR string."""
    return sum(int(n) for n, op in CIGAR_PATTERN.findall(cigar) if op in "MIS=XH")


def alignment_piece(pos0: int, strand: str, cigar: str, read_len: int) -> tuple[int, int, int, int]:
    """
    One aligned piece of a read.

    Returns
    -------
    tuple[int, int, int, int]
        (query_start, query_end) in read orientation, then (ref_start, ref_end) 0-based half-open.
    """
    ops = [(int(n), op) for n, op in CIGAR_PATTERN.findall(cigar)]
    lead = ops[0][0] if ops[0][1] in "SH" else 0
    qlen = sum(n for n, op in ops if op in "MI=X")
    rlen = sum(n for n, op in ops if op in "MDN=X")
    qs, qe = lead, lead + qlen
    if strand == "-":
        qs, qe = read_len - qe, read_len - qs
    return qs, qe, pos0, pos0 + rlen


def split_read_junctions(
    chrom: str,
    pos0: int,
    cigar: str,
    sa_tag: str,
    *,
    is_reverse: bool,
    min_sa_mapq: int = 1,
) -> list[tuple[int, int, str]]:
    """
    Deletion / tandem-duplication junctions implied by one split read.

    Each SA piece on the same chromosome and strand is ordered with the primary piece along the read. If the second
    piece starts after the first ends on the reference, the junction is a deletion (L, R); if it starts before, a
    tandem duplication (S, E): the rule of discordant pairs too (analyze_cnv_breakpoint_reads.junction_svtype). Bases
    aligned in both pieces (an overlap of h > 0 on the read: microhomology at the junction) are given to the second
    piece, which left-normalizes the junction: (L - h, R) and (S, E - h).

    Returns
    -------
    list[tuple[int, int, str]]
        (start, end, svtype) per junction, 0-based.
    """
    strand = "-" if is_reverse else "+"
    read_len = read_length_from_cigar(cigar)
    primary = alignment_piece(pos0, strand, cigar, read_len)
    out = []
    for sa in sa_tag.rstrip(";").split(";"):
        sa_chrom, sa_pos, sa_strand, sa_cigar, sa_mapq, _ = sa.split(",")
        if sa_chrom != chrom or sa_strand != strand or int(sa_mapq) < min_sa_mapq:
            continue
        other = alignment_piece(int(sa_pos) - 1, sa_strand, sa_cigar, read_len)
        first, second = sorted((primary, other), key=lambda x: x[0])  # along the read
        overlap = max(0, first[1] - second[0])  # read bases aligned in both pieces (microhomology)
        if strand == "-":  # on the minus strand, read order runs right to left on the reference
            first, second = second, first
        svtype = junction_svtype(first[3], second[2])
        if svtype == "DEL":
            out.append((first[3] - overlap, second[2], svtype))
        elif svtype == "DUP":
            out.append((second[2], first[3] - overlap, svtype))
    return out


def edge_junctions(
    aln: pysam.AlignmentFile | MultiAlignmentFile, chrom: str, start: int, end: int, svtype: str, p: RefineParams
) -> list[tuple[int, int]]:
    """Split-read junctions of the call's type from reads near either edge of [start, end)."""
    out, seen = [], set()
    for a, b in ((start - p.window, start + p.window), (end - p.window, end + p.window)):
        for r in aln.fetch(chrom, max(a, 0), b):
            if r.is_secondary or r.is_supplementary or r.mapping_quality < p.min_mapq or not r.has_tag("SA"):
                continue
            if r.query_name in seen:
                continue
            seen.add(r.query_name)
            for js, je, jt in split_read_junctions(
                chrom,
                r.reference_start,
                r.cigarstring,
                r.get_tag("SA"),
                is_reverse=r.is_reverse,
                min_sa_mapq=p.min_sa_mapq,
            ):
                if jt == svtype:
                    out.append((js, je))
    return out


def best_junction_cluster(
    junctions: list[tuple[int, int]], start: int, end: int, p: RefineParams
) -> tuple[int, int, int] | None:
    """
    Largest group of junctions with similar position and size; breakpoints are the group medians.

    Only junctions whose start and end are within max_edge_shift of the call's start and end are used, so a read
    near one edge cannot move the call onto a nearby event.
    """
    call_len = end - start
    # depth cannot resolve events below ~1-2 kb, so only short calls may shrink to a much smaller junction
    min_size = p.min_len if call_len <= p.small_call else max(p.min_len, 0.5 * call_len)
    js = [
        (a, b)
        for a, b in junctions
        if min_size <= b - a and abs(a - start) <= p.max_edge_shift and abs(b - end) <= p.max_edge_shift
    ]
    if len(js) < p.min_reads:
        return None
    js = np.array(js)
    sizes = js[:, 1] - js[:, 0]
    best = None
    for a, b in js:
        size = b - a
        sel = js[(np.abs(js[:, 0] - a) <= p.pos_tol) & (np.abs(sizes - size) <= p.size_tol * size)]
        if best is None or len(sel) > len(best):
            best = sel
    if len(best) < p.min_reads:
        return None
    return int(np.median(best[:, 0])), int(np.median(best[:, 1])), len(best)


def pair_bounds(
    aln: pysam.AlignmentFile | MultiAlignmentFile, chrom: str, start: int, end: int, p: RefineParams
) -> tuple[int, int, int] | None:
    """Interval allowed by FR pairs with one read near the left edge and its mate near the right edge."""
    left_end, right_start = [], []
    for r in aln.fetch(chrom, max(start - p.window, 0), start + p.window):
        if (
            r.is_secondary
            or r.is_supplementary
            or not r.is_paired
            or r.mate_is_unmapped
            or r.is_reverse
            or not r.mate_is_reverse
            or r.next_reference_name != chrom
            or r.mapping_quality < p.min_mapq
        ):
            continue
        if end - p.window <= r.next_reference_start <= end + p.window and r.next_reference_start > r.reference_end:
            left_end.append(r.reference_end)
            right_start.append(r.next_reference_start)
    if len(left_end) < p.min_reads:
        return None
    return int(np.percentile(left_end, 90)), int(np.percentile(right_start, 10)), len(left_end)


def _refine_contig(args: tuple) -> dict:
    vcf, aln_paths, reference, chrom, p = args
    res = {}
    with MultiAlignmentFile(aln_paths, reference) as aln, pysam.VariantFile(vcf) as v:
        if chrom not in aln.references:
            return res
        for rec in v.fetch(chrom):
            svtype, s, e = rec.info["SVTYPE"], rec.start, rec.stop
            hit = best_junction_cluster(edge_junctions(aln, chrom, s, e, svtype, p), s, e, p)
            if hit:
                res[rec.id] = (CNV_SOURCE_SPLIT_READ, hit[0], hit[1], hit[2])
                continue
            if svtype == "DEL":
                pb = pair_bounds(aln, chrom, s, e, p)
                if pb and pb[1] > pb[0]:
                    ns, ne = max(s, pb[0]), min(e, pb[1])
                    if ne - ns >= p.min_len and (ns, ne) != (s, e):
                        res[rec.id] = (CNV_SOURCE_PAIR, ns, ne, pb[2])
    return res


def refine_cnv_breakpoints(
    input_vcf: str,
    alignment: str | list[str],
    reference: str,
    output_vcf: str,
    threads: int = 8,
    params: RefineParams | None = None,
) -> Counter:
    """
    Refine the breakpoints of every call in input_vcf and write output_vcf (bgzipped, indexed).

    Parameters
    ----------
    input_vcf : str
        CNV calls with unique IDs.
    alignment : str | list[str]
        BAM / CRAM of the sample, one or several files.
    reference : str
        Reference FASTA (for CRAM).
    output_vcf : str
        Output .vcf.gz.
    threads : int
        Contigs processed in parallel.
    params : RefineParams, optional
        Refinement parameters.

    Returns
    -------
    Counter
        Number of calls per breakpoint source (split_read, pair).
    """
    p = params or RefineParams()
    tmp = None
    if not any(os.path.exists(input_vcf + ext) for ext in (".tbi", ".csi")):
        # contigs are fetched in parallel, so an index is needed: index a copy, never the caller's file (tabix_index
        # replaces a plain .vcf with .vcf.gz, and the input's folder may be read-only)
        tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(output_vcf)))
        indexed = os.path.join(tmp, "input.vcf.gz")
        with open(input_vcf, "rb") as f:
            gzipped = f.read(2) == b"\x1f\x8b"
        if gzipped:
            shutil.copy(input_vcf, indexed)
        else:
            pysam.tabix_compress(input_vcf, indexed)
        pysam.tabix_index(indexed, preset="vcf", force=True)
        input_vcf = indexed
    with pysam.VariantFile(input_vcf) as v:
        contigs = list(dict.fromkeys(r.chrom for r in v))
    refined = {}
    with Pool(threads) as pool:
        for r in pool.imap_unordered(_refine_contig, [(input_vcf, alignment, reference, c, p) for c in contigs]):
            refined.update(r)
    with pysam.VariantFile(input_vcf) as vin:
        header = vin.header.copy()
        for tag in ("BREAKPOINT_SOURCE", "BREAKPOINT_SUPPORT", "DEPTH_START", "DEPTH_END", "CIEND", "REF_REPEAT_FRAC"):
            if tag not in header.info:
                header.info.add(*CNV_INFO_TAGS[tag][:-1])
        records = []
        for rec in vin:
            source, ns, ne, n_support = refined.get(rec.id, (CNV_SOURCE_DEPTH, rec.start, rec.stop, 0))
            new = rec.copy()
            new.translate(header)
            new.info["DEPTH_START"], new.info["DEPTH_END"] = rec.pos, rec.stop
            new.info["BREAKPOINT_SOURCE"], new.info["BREAKPOINT_SUPPORT"] = source, n_support
            if source != CNV_SOURCE_DEPTH:
                new.start, new.stop = ns, ne
                new.info["SVLEN"] = ne - ns
                ci = (-10, 10) if source == CNV_SOURCE_SPLIT_READ else (-200, 200)
                new.info["CIPOS"], new.info["CIEND"] = ci, ci
            records.append(new)
    _add_ref_repeat_frac(records, reference)
    order = {c: i for i, c in enumerate(header.contigs)}
    records.sort(key=lambda r: (order[r.chrom], r.start))
    with pysam.VariantFile(output_vcf, "wz", header=header) as vout:
        for r in records:
            vout.write(r)
    pysam.tabix_index(output_vcf, preset="vcf", force=True)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    counts = Counter(s[0] for s in refined.values())
    logger.info(f"{output_vcf}: {sum(counts.values())} of {len(records)} calls refined ({dict(counts)})")
    return counts


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="refine_cnv_breakpoints", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input-vcf", required=True, help="CNV calls (unique IDs)")
    parser.add_argument("--alignment", required=True, nargs="+", help="Sample BAM / CRAM, one or several files")
    parser.add_argument("--reference-fasta", required=True, help="Reference FASTA")
    parser.add_argument("--output-vcf", required=True, help="Output .vcf.gz")
    parser.add_argument("--threads", type=int, default=8, help="Contigs processed in parallel")
    return parser.parse_args(argv)


def run(argv: list[str]):
    args = parse_args(argv[1:])
    refine_cnv_breakpoints(args.input_vcf, args.alignment, args.reference_fasta, args.output_vcf, args.threads)


def main():
    run(sys.argv)


if __name__ == "__main__":
    main()
