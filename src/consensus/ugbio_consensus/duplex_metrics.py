"""
Duplex / consensus family metrics from a ReadFuserAlignSort output CRAM.

The consensus tool (``read_fuser``) writes, on each consensus read, a read-name
list plus two scalar integer tags recording how many original reads on each
strand were fused into it::

    rn:Z:<comma-separated list of fused query names>
    nf:i:<n_forward_strand_reads>
    nr:i:<n_reverse_strand_reads>

This lets us classify every consensus read and measure family size *directly*,
without re-grouping reads by their ``MI`` (molecular identifier) tag. Reads are
grouped into **molecules** by their ``CS`` tag (each read is its own molecule
when ``CS`` is absent):

* **duplex** - a molecule with a consensus read on both strands: a read with both
  ``nf`` and ``nr`` > 0, consensus reads of both pair orientations (F1R2 and F2R1,
  from the pair orientation tag or the read flags), or a read marked ``dx:i:1`` by
  ``mark_duplex_consensus`` (reads split by strand before the consensus carry one
  strand each).
* **simplex** - a molecule whose consensus reads are all from one strand.
* **passed_through** - a raw read without ``rn`` (passed through the consensus step
  unchanged); a molecule with no consensus read at all is a passed_through molecule.

**Family size** is a property of the molecule: the sum of ``nf + nr`` over all its
consensus reads, plus 1 for every passed-through read of the molecule - i.e. the
number of raw reads the molecule was sequenced as. A molecule belongs to the
scanned intervals when any of its reads overlaps them, and is counted once.

``nf + nr`` equals the number of names in ``rn``, so the two encodings agree on
family size.

**A consensus read is identified by the presence of ``rn``, never by a strand
tag.** Trimmer already emits ``rs:i`` ("start position in input of segment ...",
see the ``@CO`` lines in the input header) on the *input* reads, which survives
onto the pass-through reads. An earlier version of read_fuser wrote the strand
counts as ``fs``/``rs``, which collided with that tag and made pass-through reads
look like consensus reads; the counts were renamed to ``nf``/``nr`` to break the
collision. Keying off ``rn`` is collision-proof and also handles the fact that
``nf`` is simply *absent* (not zero) on pass-through reads.

The historical MI-tag approach (grouping reads by ``MI`` and inspecting the set
of strands) is kept in :func:`collect_family_metrics_from_mi_tags` for CRAMs
produced without any consensus tags.
"""

from __future__ import annotations

import bisect
from array import array
from collections import defaultdict

import numpy as np
import pandas as pd
import pysam
from ugbio_core.logger import logger

# Family categories, in a fixed order for stable table/column layout.
DUPLEX = "duplex"
SIMPLEX = "simplex"
PASSED_THROUGH = "passed_through"
CATEGORIES = (DUPLEX, SIMPLEX, PASSED_THROUGH)
# Former names, kept for callers of the MI-tag fallback (one-read MI family = singleton).
SINGLE_STRAND = SIMPLEX
SINGLETON = PASSED_THROUGH

# Molecule (CS family) grouping for the strand-tag scan: reads of one molecule lie within a
# few hundred bases, so the scan extends each fetch by MOLECULE_PAD_BP to see all reads of a
# molecule overlapping an interval edge, and closes a molecule once the scan is
# MOLECULE_FLUSH_BP past its last read.
MOLECULE_TAG = "CS"
MOLECULE_PAD_BP = 2_000
MOLECULE_FLUSH_BP = 10_000

# Consensus read tags written by read_fuser. CONSENSUS_TAG is the discriminator:
# only fused consensus reads carry it (see the module docstring on why a strand
# tag must not be used for this).
CONSENSUS_TAG = "rn"
N_FORWARD_TAG = "nf"
N_REVERSE_TAG = "nr"
# Written by mark_duplex_consensus on every consensus read of a CS family that has both pair
# orientations. When the reads were split by strand before the consensus, no single read has
# both nf and nr, so this tag is the only way to see a duplex family.
DUPLEX_TAG = "dx"


def is_consensus_read(read: pysam.AlignedSegment) -> bool:
    """Return whether a read was produced by fusing a duplicate set.

    Keyed on the presence of the ``rn`` read-name-list tag, which only fused
    consensus reads carry. Do not substitute a strand tag here - see the module
    docstring for the trimmer ``rs:i`` collision this avoids.
    """
    return read.has_tag(CONSENSUS_TAG)


def parse_strand_tags(read: pysam.AlignedSegment) -> tuple[int, int] | None:
    """Return ``(n_forward, n_reverse)`` from a consensus read's strand tags.

    read_fuser writes two scalar integer tags on each consensus read:
    ``nf:i:<n_forward>`` and ``nr:i:<n_reverse>``. A read is recognised as a
    consensus read by its ``rn`` tag (:func:`is_consensus_read`), not by these.

    Parameters
    ----------
    read : pysam.AlignedSegment
        A single alignment record.

    Returns
    -------
    tuple[int, int] | None
        ``(n_forward, n_reverse)`` if the read is a consensus read with
        well-formed strand counts, otherwise ``None`` (not a consensus read, or a
        malformed value). A missing ``nf``/``nr`` on a consensus read counts as 0.
    """
    if not is_consensus_read(read):
        return None
    try:
        n_fwd = int(read.get_tag(N_FORWARD_TAG)) if read.has_tag(N_FORWARD_TAG) else 0
        n_rev = int(read.get_tag(N_REVERSE_TAG)) if read.has_tag(N_REVERSE_TAG) else 0
    except (TypeError, ValueError):
        return None
    if n_fwd + n_rev == 0:
        # An rn tag with no usable strand counts: treat as malformed rather than
        # silently classifying a fused read as a singleton.
        return None
    return n_fwd, n_rev


def _rn_cardinality(read: pysam.AlignedSegment) -> int | None:
    """Return the number of query names listed in the ``rn`` tag, or ``None``."""
    if not read.has_tag(CONSENSUS_TAG):
        return None
    try:
        value = str(read.get_tag(CONSENSUS_TAG))
    except (TypeError, ValueError):
        return None
    return len(value.split(",")) if value else None


def classify_family(n_fwd: int, n_rev: int) -> str:
    """Classify a consensus family from its per-strand read counts.

    Parameters
    ----------
    n_fwd : int
        Number of forward-strand reads fused into the consensus read.
    n_rev : int
        Number of reverse-strand reads fused into the consensus read.

    Returns
    -------
    str
        :data:`DUPLEX` if both strands contributed, :data:`SINGLE_STRAND` if only
        one strand did, :data:`SINGLETON` if the total is a single read.
    """
    total = n_fwd + n_rev
    if total <= 1:
        return SINGLETON
    if n_fwd > 0 and n_rev > 0:
        return DUPLEX
    return SINGLE_STRAND


def _merge_intervals(intervals: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Merge overlapping/adjacent ``(chrom, start, end)`` intervals.

    Merging makes them disjoint so a base is never counted twice when summing
    per-category coverage across intervals.
    """
    merged: list[tuple[str, int, int]] = []
    for chrom, start, end in sorted(intervals):
        if merged and merged[-1][0] == chrom and start <= merged[-1][2]:
            prev_chrom, prev_start, prev_end = merged[-1]
            merged[-1] = (prev_chrom, prev_start, max(prev_end, end))
        else:
            merged.append((chrom, start, end))
    return merged


def _segments_in_intervals(read, starts: list[int], intervals: list[tuple[str, int, int]]) -> list[tuple[int, int]]:
    """Return the read's aligned blocks clipped to the merged intervals, as ``(start, end)`` segments."""
    segments = []
    for block_start, block_end in read.get_blocks():
        idx = bisect.bisect_right(starts, block_end) - 1
        while idx >= 0:
            _chrom, i_start, i_end = intervals[idx]
            if i_end <= block_start:
                break
            s, e = max(block_start, i_start), min(block_end, i_end)
            if s < e:
                segments.append((s, e))
            idx -= 1
    return segments


class _DepthSweep:
    """Per-base depth histogram (depth -> bases, depth > 0) of ``[start, end)`` segments of one chromosome.

    Segments are added in any order; :meth:`advance` sweeps the positions before a boundary that no later
    segment can start before, so only the segments still open across it are kept in memory.
    """

    def __init__(self, hist: dict[int, int]):
        self.hist = hist
        self.pos = array("q")
        self.step = array("q")
        self.depth = 0  # depth at self.last, carried over between sweeps
        self.last = 0

    def add(self, start: int, end: int) -> None:
        self.pos.extend((start, end))
        self.step.extend((1, -1))

    def advance(self, boundary: int | None = None) -> None:
        """Sweep the events before ``boundary`` (all with ``None``, which also resets for a new chromosome)."""
        if self.pos:
            pos, step = np.frombuffer(self.pos, np.int64), np.frombuffer(self.step, np.int64)
            order = np.argsort(pos, kind="stable")
            pos, step = pos[order], step[order]
            cut = len(pos) if boundary is None else int(np.searchsorted(pos, boundary, "left"))
            if cut:
                points = np.r_[self.last if self.depth else pos[0], pos[:cut]]
                depth = np.r_[self.depth, self.depth + np.cumsum(step[:cut])]
                lengths, depth = np.diff(points), depth[:-1]
                keep = (lengths > 0) & (depth > 0)
                for d, bp in enumerate(np.bincount(depth[keep], weights=lengths[keep])):
                    if bp:
                        self.hist[d] += int(bp)
                self.last, self.depth = int(points[-1]), int(depth[-1] + step[cut - 1])
            self.pos, self.step = array("q", pos[cut:].tolist()), array("q", step[cut:].tolist())
        if boundary is None:
            self.depth, self.last = 0, 0


def _overlap_with_intervals(read, starts: list[int], intervals: list[tuple[str, int, int]]) -> int:
    """Return the read's aligned bases that fall inside the merged intervals.

    ``starts`` is the sorted list of interval start coordinates (for the read's
    chromosome) enabling a bisect lookup; ``intervals`` are the matching disjoint
    ``(chrom, start, end)`` tuples. Only the read's aligned blocks are counted, so
    CIGAR deletions (``D``) and reference skips (``N``) contribute no covered bases.
    A block may straddle interval boundaries, so we sum its clipped overlap against
    the interval at/just-before the block end and the preceding ones.
    """
    total = 0
    for block_start, block_end in read.get_blocks():
        idx = bisect.bisect_right(starts, block_end) - 1
        # Walk back over the (few) intervals that could overlap this block.
        while idx >= 0:
            _chrom, i_start, i_end = intervals[idx]
            if i_end <= block_start:
                break
            total += max(0, min(block_end, i_end) - max(block_start, i_start))
            idx -= 1
    return total


def _iter_primary_reads_by_chrom(samfile, merged, max_reads, pad=0):
    """Yield ``(chrom_intervals, read)`` for primary reads, one linear fetch per chromosome.

    Rather than a separate ``fetch`` per interval (thousands of tiny CRAM reads
    thrash container decoding), we fetch each chromosome once over its covered
    span and hand back the chromosome's merged intervals for in-memory overlap
    testing. Skips secondary/supplementary/unmapped reads and stops after
    ``max_reads`` primary reads (``None`` = no cap). ``pad`` widens the fetch on
    both sides (reads outside the intervals are yielded; callers test overlap).
    """
    scanned = 0
    by_chrom: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for chrom, start, end in merged:
        by_chrom[chrom].append((chrom, start, end))

    for chrom, chrom_intervals in by_chrom.items():
        span_start = max(0, chrom_intervals[0][1] - pad)
        span_end = chrom_intervals[-1][2] + pad
        for read in samfile.fetch(chrom, span_start, span_end):
            if read.is_secondary or read.is_supplementary or read.is_unmapped:
                continue
            scanned += 1
            yield chrom_intervals, read
            if max_reads is not None and scanned >= max_reads:
                return


def _median_from_histogram(hist: dict[int, int], n_reads: int) -> float:
    """Return the median family size from a ``{size: count}`` histogram.

    Matches :func:`numpy.median` semantics, including averaging the two central
    order statistics for an even ``n_reads``. Used instead of materialising one
    list entry per read: family sizes are small bounded integers, so the
    histogram is a few thousand entries however many billion reads are scanned.
    """
    if n_reads == 0:
        return float("nan")
    # 0-indexed positions of the central order statistic(s).
    targets = [n_reads // 2] if n_reads % 2 else [n_reads // 2 - 1, n_reads // 2]
    values: list[int] = []
    cumulative = 0
    target_idx = 0
    for size in sorted(hist):
        cumulative += hist[size]
        while target_idx < len(targets) and targets[target_idx] < cumulative:
            values.append(size)
            target_idx += 1
        if target_idx == len(targets):
            break
    return sum(values) / len(values)


def _classify_read(read: pysam.AlignedSegment) -> tuple[str, int] | None:
    """Return ``(category, family_size)`` for a read, or ``None`` if unclassifiable.

    A read without the ``rn`` consensus tag is a pass-through singleton. A
    consensus read whose strand counts cannot be parsed yields ``None``
    (malformed, excluded from the family statistics). A consensus read with
    ``dx=1`` is duplex even when its own ``nf``/``nr`` show one strand only:
    its partner orientation is another read of the same CS family.
    """
    strands = parse_strand_tags(read)
    if strands is None:
        if is_consensus_read(read):
            return None  # consensus read with malformed strand counts
        return SINGLETON, 1
    n_fwd, n_rev = strands
    size = max(n_fwd + n_rev, 1)
    if _is_marked_duplex(read):
        return DUPLEX, size
    return classify_family(n_fwd, n_rev), size


def _is_marked_duplex(read: pysam.AlignedSegment) -> bool:
    """Return whether the read carries ``dx:i:1`` (see :data:`DUPLEX_TAG`)."""
    if not read.has_tag(DUPLEX_TAG):
        return False
    try:
        return int(read.get_tag(DUPLEX_TAG)) == 1
    except (TypeError, ValueError):
        return False


def _resolve_scan_intervals(
    samfile, intervals: list[tuple[str, int, int | None]] | None
) -> tuple[list[tuple[str, int, int]], int, dict[str, list[int]]]:
    """Resolve, merge and index the intervals to scan.

    ``intervals=None`` means the whole file (every contig in the header, full
    length); an ``end`` of ``None`` on an individual interval means "to the end of
    the contig" and is resolved from the header. Returns the merged (disjoint)
    intervals, their total base count, and the per-chromosome sorted interval
    starts used by the bisect overlap lookup.
    """
    if intervals is None:
        intervals = [(name, 0, None) for name in samfile.references]
    # Skip contigs absent from the header (e.g. 'chr20' on a b37 CRAM, or alt/chrM
    # rows in a targets BED) rather than failing the whole scan on them.
    known = set(samfile.references)
    missing = sorted({chrom for chrom, _start, _end in intervals if chrom not in known})
    if missing:
        logger.warning("Skipping %d contig(s) not in the alignment header: %s", len(missing), ", ".join(missing))
        intervals = [iv for iv in intervals if iv[0] in known]
    resolved = [
        (chrom, start, samfile.get_reference_length(chrom) if end is None else end) for chrom, start, end in intervals
    ]
    merged = _merge_intervals(resolved)
    total_bp = sum(end - start for _, start, end in merged)
    starts_by_chrom: dict[str, list[int]] = defaultdict(list)
    for chrom, start, _end in merged:
        starts_by_chrom[chrom].append(start)
    return merged, total_bp, starts_by_chrom


def pair_orientation(read: pysam.AlignedSegment, tag: str = "po") -> str:
    """F1R2 / F2R1 (FF / RR for same-strand pairs) from the pair orientation tag, else from the read and mate
    reverse flags of a paired read, as ``unpair_rename_by_strand`` derives it; ``?`` for an unpaired read, or a
    paired read without mate fields (no RNEXT, no 0x20), whose mate strand is unknown."""
    if read.has_tag(tag):
        return read.get_tag(tag)
    if not read.is_paired or (read.next_reference_id < 0 and not read.mate_is_reverse):
        return "?"
    rev1, rev2 = (read.is_reverse, read.mate_is_reverse) if read.is_read1 else (read.mate_is_reverse, read.is_reverse)
    return orientation_from_strands(rev1=rev1, rev2=rev2)


def orientation_from_strands(*, rev1: bool, rev2: bool) -> str:
    """Pair orientation from the reverse flags of R1 and R2."""
    if rev1 == rev2:
        return "RR" if rev1 else "FF"
    return "F2R1" if rev1 else "F1R2"


class _Molecule:
    """Running totals of one molecule (CS family) during the strand-tag scan."""

    __slots__ = (
        "consensus_cov",
        "consensus_reads",
        "duplex",
        "has_consensus",
        "last_start",
        "overlaps",
        "passed_reads",
        "segments",
        "size",
        "first_segment",
        "orientations",
    )

    def __init__(self):
        self.size = 0  # raw reads: sum of nf + nr of the consensus reads, + 1 per passed-through read
        self.has_consensus = False
        self.duplex = False
        self.overlaps = False
        self.consensus_reads = 0  # all consensus reads of the molecule
        self.passed_reads = 0  # all passed-through reads of the molecule
        self.segments = []  # aligned bases of its reads inside the intervals, for the molecule depth
        self.first_segment = None  # leftmost segment start
        self.orientations = set()  # pair orientations of its consensus reads
        self.consensus_cov = 0  # aligned bases of its consensus reads inside the intervals
        self.last_start = 0

    @property
    def category(self) -> str:
        if self.duplex or {"F1R2", "F2R1"} <= self.orientations:
            return DUPLEX
        return SIMPLEX if self.has_consensus else PASSED_THROUGH


def collect_family_metrics_from_strand_tags(  # noqa: C901, PLR0912, PLR0915
    cram_path: str,
    intervals: list[tuple[str, int, int]] | None,
    reference: str,
    *,
    index_path: str | None = None,
    max_reads: int | None = None,
    pair_orientation_tag: str = "po",
) -> dict:
    """Classify molecules and measure family size and coverage over ``intervals``.

    Reads are grouped into molecules by their ``CS`` tag (see the module docstring).
    A molecule is counted once, when any of its reads overlaps the (merged)
    intervals; its family size is the sum of ``nf + nr`` over all its consensus
    reads (+1 per passed-through read), including reads outside the intervals.
    Read counts are per molecule: a counted molecule adds all its consensus reads
    to its category and all its passed-through reads to passed_through, including
    reads outside the intervals. Coverage is per base: each read overlapping the
    intervals adds its aligned bases inside them (CIGAR aligned blocks; deletions
    and skips excluded) to the same category. Depth is per molecule: a base is
    covered once by each counted molecule with a read on it, so ``mean_depth`` is
    the mean number of molecules of the category covering a base of the intervals.

    Parameters
    ----------
    cram_path : str
        Path or ``s3://`` URI of the consensus CRAM.
    intervals : list[tuple[str, int, int | None]] | None
        ``(chrom, start, end)`` regions to analyse (e.g. target-BED rows, or a
        whole chromosome). An ``end`` of ``None`` means "to the end of the
        contig" and is resolved from the CRAM header. Pass ``None`` to scan the
        **whole CRAM** (every contig in the header, full length) with no region
        limitation.
    reference : str
        Path to the reference FASTA (required to decode a CRAM).
    index_path : str | None, optional
        Explicit ``.crai`` path (useful when reading from S3 with a local index).
    max_reads : int | None, optional
        Stop after this many primary reads (for quick sampling). ``None`` = all.
        When the cap is reached, ``coverage`` and the depths are NaN: the scan saw only a prefix
        of the reads, so it cannot be divided by the full interval length.
    pair_orientation_tag : str, optional
        Tag holding the pair orientation of a read (default ``po``); without it, the read flags.

    Returns
    -------
    dict
        Keys: ``per_category`` (DataFrame indexed by category with columns
        ``n_molecules``, ``n_reads``, ``avg_family_size``, ``median_family_size``
        (per molecule), ``covered_bases``, ``coverage``, ``mean_depth``,
        ``median_depth``), ``total_interval_bp``,
        ``n_reads_scanned``, ``n_unclassified`` (reads with malformed strand tags),
        ``n_size_mismatch`` (consensus reads where ``nf + nr`` disagreed with the
        ``rn`` cardinality), and ``family_size_hist`` (dict category ->
        ``{family_size: n_molecules}``) and ``depth_hist`` (dict category ->
        ``{molecule depth: bases}``, including depth 0). Family sizes are kept as a
        histogram so memory does not grow with the number of molecules of a
        whole-CRAM scan.
    """
    family_size_hist: dict[str, dict[int, int]] = {c: defaultdict(int) for c in CATEGORIES}
    n_molecules: dict[str, int] = dict.fromkeys(CATEGORIES, 0)
    size_sum: dict[str, int] = dict.fromkeys(CATEGORIES, 0)
    n_reads: dict[str, int] = dict.fromkeys(CATEGORIES, 0)
    covered_bases: dict[str, int] = dict.fromkeys(CATEGORIES, 0)
    # molecule depth: the bases each counted molecule covers (union of its reads), swept per chromosome
    depth_hist: dict[str, dict[int, int]] = {c: defaultdict(int) for c in CATEGORIES}
    depth = {c: _DepthSweep(depth_hist[c]) for c in CATEGORIES}
    n_reads_scanned = 0
    n_unclassified = 0
    n_size_mismatch = 0
    total_bp = 0
    open_molecules: dict[object, _Molecule] = {}

    def close(molecule: _Molecule) -> None:
        if not molecule.overlaps:
            return
        category = molecule.category
        n_molecules[category] += 1
        size_sum[category] += molecule.size
        family_size_hist[category][molecule.size] += 1
        n_reads[category] += molecule.consensus_reads
        n_reads[PASSED_THROUGH] += molecule.passed_reads
        covered_bases[category] += molecule.consensus_cov
        cur = None
        for s, e in sorted(molecule.segments):
            if cur and s <= cur[1]:
                cur[1] = max(cur[1], e)
                continue
            if cur:
                depth[category].add(*cur)
            cur = [s, e]
        if cur:
            depth[category].add(*cur)

    def flush(before: int | None, read_start: int = 0) -> None:
        done = [k for k, m in open_molecules.items() if before is None or m.last_start < before]
        for k in done:
            close(open_molecules.pop(k))
        if before is None:
            boundary = None
        else:
            # no later segment starts before the current read or an open molecule's first segment
            boundary = min(
                (m.first_segment for m in open_molecules.values() if m.first_segment is not None), default=read_start
            )
            boundary = min(boundary, read_start)
        for c in CATEGORIES:
            depth[c].advance(boundary)

    open_kwargs = {"reference_filename": reference}
    if index_path is not None:
        open_kwargs["index_filename"] = index_path

    with pysam.AlignmentFile(cram_path, "rc", **open_kwargs) as samfile:
        merged, total_bp, starts_by_chrom = _resolve_scan_intervals(samfile, intervals)
        chrom = None
        next_flush = 0
        for chrom_intervals, read in _iter_primary_reads_by_chrom(samfile, merged, max_reads, pad=MOLECULE_PAD_BP):
            n_reads_scanned += 1
            if chrom_intervals[0][0] != chrom:
                flush(None)
                chrom, next_flush = chrom_intervals[0][0], 0
            if read.reference_start >= next_flush:
                flush(read.reference_start - MOLECULE_FLUSH_BP, read.reference_start)
                next_flush = read.reference_start + MOLECULE_FLUSH_BP // 10

            segments = _segments_in_intervals(read, starts_by_chrom[chrom], chrom_intervals)
            overlap = sum(e - s for s, e in segments)
            classified = _classify_read(read)
            if classified is None:
                # Malformed strand tags - excluded from family stats.
                n_unclassified += overlap > 0
                continue
            category, size = classified
            key = read.get_tag(MOLECULE_TAG) if read.has_tag(MOLECULE_TAG) else ("read", n_reads_scanned)
            molecule = open_molecules.get(key)
            if molecule is None:
                molecule = open_molecules[key] = _Molecule()
            molecule.last_start = read.reference_start
            molecule.size += size
            molecule.overlaps |= overlap > 0
            molecule.segments.extend(segments)
            if segments:
                first = min(s for s, _ in segments)
                molecule.first_segment = first if molecule.first_segment is None else min(molecule.first_segment, first)
            if not is_consensus_read(read):
                molecule.passed_reads += 1
                covered_bases[PASSED_THROUGH] += overlap
                continue
            molecule.has_consensus = True
            molecule.duplex |= category == DUPLEX
            molecule.orientations.add(pair_orientation(read, pair_orientation_tag))
            molecule.consensus_reads += 1
            molecule.consensus_cov += overlap
            if overlap > 0:
                # Consistency check: nf + nr must equal the number of names in rn; report a
                # mismatch rather than silently trusting the counts.
                rn_size = _rn_cardinality(read)
                if rn_size is not None and rn_size != size:
                    n_size_mismatch += 1
        flush(None)

    # A capped scan saw only a prefix of the reads but total_bp spans every interval, so the
    # ratio would understate coverage; report it as unknown instead.
    capped = max_reads is not None and n_reads_scanned >= max_reads
    if capped:
        logger.info("Read cap of %d reached; coverage is not reported for a partial scan", max_reads)
    rows = {}
    if capped:
        # the depth of a prefix of the reads is not the region's depth distribution
        depth_hist = {c: {} for c in CATEGORIES}
    for category in CATEGORIES:
        hist = depth_hist[category]
        if not capped:
            hist[0] = total_bp - sum(hist.values())
        n_mol = n_molecules[category]
        rows[category] = {
            "n_molecules": n_mol,
            "n_reads": n_reads[category],
            "avg_family_size": size_sum[category] / n_mol if n_mol else np.nan,
            "median_family_size": _median_from_histogram(family_size_hist[category], n_mol),
            "covered_bases": covered_bases[category],
            "coverage": covered_bases[category] / total_bp if total_bp and not capped else np.nan,
            "mean_depth": sum(d * bp for d, bp in hist.items()) / total_bp if total_bp and not capped else np.nan,
            "median_depth": _median_from_histogram(hist, total_bp) if total_bp and not capped else np.nan,
        }
    per_category = pd.DataFrame.from_dict(rows, orient="index")
    per_category.index.name = "category"

    if n_unclassified:
        logger.warning(
            "%d consensus reads had malformed %s/%s strand counts and were excluded",
            n_unclassified,
            N_FORWARD_TAG,
            N_REVERSE_TAG,
        )
    if n_size_mismatch:
        logger.warning(
            "%d consensus reads had %s + %s disagreeing with the %s read-name count",
            n_size_mismatch,
            N_FORWARD_TAG,
            N_REVERSE_TAG,
            CONSENSUS_TAG,
        )

    return {
        "per_category": per_category,
        "total_interval_bp": total_bp,
        "n_reads_scanned": n_reads_scanned,
        "n_unclassified": n_unclassified,
        "n_size_mismatch": n_size_mismatch,
        "family_size_hist": {c: dict(family_size_hist[c]) for c in CATEGORIES},
        "depth_hist": {c: {d: bp for d, bp in sorted(depth_hist[c].items()) if bp} for c in CATEGORIES},
    }


def _molecule_strand(read) -> str:
    """Strand of the source molecule: the read's own strand, or for a paired read the strand of R1.

    The two mates of one pair align to opposite strands, so their alignment strands alone would make
    every paired-end family look duplex. R1's strand is the pair orientation (F1R2 forward, F2R1 reverse).
    """
    if read.is_paired and read.is_read2:
        return "-" if read.mate_is_reverse else "+"
    return "-" if read.is_reverse else "+"


def collect_family_metrics_from_mi_tags(
    cram_path: str,
    intervals: list[tuple[str, int, int]],
    reference: str,
    *,
    index_path: str | None = None,
) -> dict:
    """Fallback: classify families by grouping reads on the ``MI`` tag.

    Use only for consensus/duplicate-marked CRAMs that lack the ``nf``/``nr`` strand tags. A
    family is *duplex* if its reads span both molecule strands, *single_strand* if all
    reads share one, and *singleton* if it has a single read. A paired read counts with the
    strand of its R1 (see :func:`_molecule_strand`), so the two mates of one pair are one strand. This mirrors
    the historical MI-tag analysis; :func:`collect_family_metrics_from_strand_tags`
    is preferred (exact, per-read, and yields coverage).

    Parameters
    ----------
    cram_path : str
        Path or ``s3://`` URI of the CRAM.
    intervals : list[tuple[str, int, int]]
        ``(chrom, start, end)`` regions to analyse.
    reference : str
        Path to the reference FASTA.
    index_path : str | None, optional
        Explicit ``.crai`` path.

    Returns
    -------
    dict
        Keys: ``per_category`` (DataFrame with ``n_families`` and
        ``avg_family_size`` per category) and ``n_families``.
    """
    mi_strands: dict[object, list[str]] = defaultdict(list)

    open_kwargs = {"reference_filename": reference}
    if index_path is not None:
        open_kwargs["index_filename"] = index_path

    with pysam.AlignmentFile(cram_path, "rc", **open_kwargs) as samfile:
        merged, _total_bp, starts_by_chrom = _resolve_scan_intervals(samfile, intervals)
        # One fetch per chromosome plus overlap filtering, so a read spanning two
        # nearby intervals is counted once (a per-interval fetch would return it twice).
        for chrom_intervals, read in _iter_primary_reads_by_chrom(samfile, merged, None):
            if not read.has_tag("MI"):
                continue
            if _overlap_with_intervals(read, starts_by_chrom[chrom_intervals[0][0]], chrom_intervals) <= 0:
                continue
            mi_strands[read.get_tag("MI")].append(_molecule_strand(read))

    sizes: dict[str, list[int]] = {c: [] for c in CATEGORIES}
    for strands in mi_strands.values():
        if len(strands) == 1:
            sizes[SINGLETON].append(1)
        elif len(set(strands)) == 1:
            sizes[SINGLE_STRAND].append(len(strands))
        else:
            sizes[DUPLEX].append(len(strands))

    rows = {}
    for category in CATEGORIES:
        arr = np.array(sizes[category], dtype=float)
        rows[category] = {
            "n_families": len(arr),
            "avg_family_size": float(np.mean(arr)) if arr.size else np.nan,
        }
    per_category = pd.DataFrame.from_dict(rows, orient="index")
    per_category.index.name = "category"

    return {"per_category": per_category, "n_families": len(mi_strands)}
