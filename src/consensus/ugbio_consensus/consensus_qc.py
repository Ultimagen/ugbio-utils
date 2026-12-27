"""Consensus QC: an interactive HTML report on the output of the DuplicatesConsensus pipeline.

Inputs (local paths or s3:// URIs; s3 objects are streamed with presigned URLs):
  --consensus  aligned consensus CRAM/BAM (consensus_cram/*.consensus.dx.cram)
  --raw        raw reads with UMI groups (mark_duplicates_mi_bam/*.dups.umi.bam)
  --reference  reference FASTA
  --regions    one or more regions (chr:start-end) to analyse

A molecule is the set of reads with the same CS tag. Its strand is the po tag (F1R2 / F2R1)
and the orientation of a read is forward / reverse on the reference. A molecule has four
possible representations: F1R2-F, F1R2-R, F2R1-F, F2R1-R. A simplex molecule (one strand)
should give two consensus reads (the mates), and a duplex molecule four.

Sections of the report:
  1. representations of a molecule seen in the raw reads and in the consensus
  2. mismatch / indel rates of the consensus reads (and of the raw reads) vs the reference, and the hmer
     quality calibration: reported quality vs measured indel rate, by family size, raw vs consensus
  3. disagreement between the mates of a consensus pair
  4. disagreement between the duplex consensus reads (same orientation, opposite strands)
  5. consensus mismatches / indels that are not in the raw reads of the family

Germline variants are masked: positions in --known-sites, and events that are seen in at
least --min-molecules molecules and in at least --min-vaf of the molecules covering them.
The calibration can use a truth set instead (e.g. GIAB for HG002): with --truth-vcf, only positions inside
--hcr (and --targets) and farther than --truth-pad bases from a truth variant are counted, and every
other indel is an error. Recurrent errors are then not masked away.

If kaleido (and Chrome: `plotly_get_chrome`) is installed, every figure also gets a static SVG copy, so the
report renders in viewers that block scripts; otherwise the figures are interactive only.

Example:
  consensus_qc --consensus s3://.../x.consensus.dx.cram --raw s3://.../x.dups.umi.bam \\
      --reference Homo_sapiens_assembly38.fasta --regions chr20:45000000-47000000 \\
      --known-sites dbsnp.vcf.gz --out x.consensus_qc.html
"""

# ruff: noqa: C901, PLR0912, PLR0915, PLR2004
import argparse
import collections
import datetime
import gzip
import html
import json
import re
import sys
import zlib

import boto3
import botocore.exceptions
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import plotly.offline
import pysam
from plotly.subplots import make_subplots

from ugbio_consensus.duplex_metrics import orientation_from_strands, pair_orientation

SLOTS = ["F1R2-F", "F1R2-R", "F2R1-F", "F2R1-R"]
POS_BIN = 10
N_POS_BINS = 60
N = ord("N")
REGION_PATTERN = re.compile(r".+:[\d,]+-[\d,]+")


# ---------------------------------------------------------------- input


def _s3_split(uri):
    bucket, _, key = uri[len("s3://") :].partition("/")
    return bucket, key


def presign(uri):
    bucket, key = _s3_split(uri)
    return boto3.client("s3").generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=86400
    )


def s3_exists(uri):
    bucket, key = _s3_split(uri)
    try:
        boto3.client("s3").head_object(Bucket=bucket, Key=key)
    except botocore.exceptions.ClientError:
        return False
    return True


def open_alignments(path, index, reference):
    # a local file's index is found by pysam (.bai/.csi/.crai, with or without the file suffix); a presigned
    # URL hides the index, so an S3 one is looked up explicitly
    if index is None and path.startswith("s3://"):
        candidates = [path + ".crai"] if path.endswith(".cram") else [path + ".bai", path + ".csi"]
        index = next((c for c in candidates if s3_exists(c)), None)
    if index and index.startswith("s3://"):
        index = presign(index)
    if path.startswith("s3://"):
        path = presign(path)
    return pysam.AlignmentFile(path, index_filename=index, reference_filename=reference)


def read_bytes(path):
    """Content of a local file or an s3:// object, gunzipped when the name ends in .gz (any case)."""
    if path.startswith("s3://"):
        bucket, key = _s3_split(path)
        data = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
    else:
        with open(path, "rb") as f:
            data = f.read()
    return gzip.decompress(data) if path.lower().endswith(".gz") else data


def parse_region(text):
    # contig names may contain colons (hg38 HLA contigs)
    contig, rng = text.rsplit(":", 1)
    start, end = (int(x.replace(",", "")) for x in rng.split("-"))
    return contig, start - 1, end


def lacks_contig(vcf, contig):
    """True if fetch would reject [contig]: the VCF is indexed and neither its header nor its index has it.
    (An unindexed VCF is left to fail in fetch.)"""
    return vcf.index is not None and contig not in vcf.header.contigs and contig not in vcf.index


def known_positions(path, contig, start, end):
    """0-based positions covered by known variants (REF span, plus the anchor before)."""
    out = set()
    if not path:
        return out
    with pysam.VariantFile(path) as vcf:
        if lacks_contig(vcf, contig):
            print(f"warning: no contig {contig} in {path}; no known sites are masked on it", file=sys.stderr)
            return out
        for rec in vcf.fetch(contig, max(0, start), end):
            for p in range(rec.start - 1, rec.start + len(rec.ref) + 1):
                out.add(p)
    return out


def read_bed(path):
    """{contig: sorted, merged (overlapping or adjacent) 0-based half-open intervals} of a BED file (may be gzipped)."""
    d = collections.defaultdict(list)
    for line in read_bytes(path).decode().splitlines():
        if not line.strip() or line.startswith(("#", "track", "browser")):
            continue
        c, s, e = line.split()[:3]
        d[c].append((int(s), int(e)))
    merged = {}
    for c, ivs in d.items():
        out = []
        for s, e in sorted(ivs):
            if out and s <= out[-1][1]:
                out[-1][1] = max(out[-1][1], e)
            else:
                out.append([s, e])
        merged[c] = [tuple(x) for x in out]
    return merged


def expand_regions(regions, contigs=None):
    """chr:start-end strings, with BED files (anything else) expanded into their merged intervals (1-based,
    inclusive). BED intervals are restricted to [contigs] if given."""
    out = []
    for r in regions:
        if not REGION_PATTERN.fullmatch(r):
            for c, ivs in read_bed(r).items():
                if contigs is None or c in contigs:
                    out.extend(f"{c}:{s + 1}-{e}" for s, e in ivs)
        else:
            out.append(r)
    return out


_BED_CACHE = {}


def bed_intervals(path, contig):
    """Intervals of [contig] in a BED file (read once per file)."""
    if path not in _BED_CACHE:
        _BED_CACHE[path] = read_bed(path)
    return _BED_CACHE[path].get(contig, [])


def clean_mask(args, contig, ref0, length):
    """Positions counted for the calibration (section 2): inside --hcr and --targets, and not within
    --truth-pad of a --truth-vcf variant. All True without these options."""
    m = np.ones(length, bool)
    for path in (args.hcr, args.targets):
        if path:
            keep = np.zeros(length, bool)
            for s, e in bed_intervals(path, contig):
                keep[max(s - ref0, 0) : max(e - ref0, 0)] = True
            m &= keep
    if args.truth_vcf:
        with pysam.VariantFile(args.truth_vcf) as vcf:
            if lacks_contig(vcf, contig):
                print(
                    f"warning: no contig {contig} in {args.truth_vcf}; it is left out of the calibration",
                    file=sys.stderr,
                )
                return np.zeros(length, bool)
            for rec in vcf.fetch(contig, ref0, ref0 + length):
                m[max(rec.start - args.truth_pad - ref0, 0) : max(rec.stop + args.truth_pad - ref0, 0)] = False
    return m


# ---------------------------------------------------------------- reads


class Read:
    __slots__ = (
        "name",
        "rev",
        "start",
        "end",
        "blocks",
        "seq",
        "qual",
        "mism",
        "ins",
        "dels",
        "aligned",
        "clip5",
        "clip3",
        "lclip",
        "rclip",
        "length",
        "cs",
        "po",
        "nf",
        "nr",
        "rn",
        "dup",
        "read1",
        "mate",
        "dx",
        "has_qual",
    )

    def five_prime(self, qpos):
        return self.length - 1 - qpos if self.rev else qpos

    @property
    def slot(self):
        return f"{self.po}-{'R' if self.rev else 'F'}"

    @property
    def fam(self):
        return (self.nf or 0) + (self.nr or 0)

    def events(self):
        """(key, refpos, qpos) for every mismatch / insertion / deletion."""
        for p, alt, q in self.mism:
            yield ("X", p, alt), p, q
        for p, s, q in self.ins:
            yield ("I", p, s), p, q
        for p, ln, q in self.dels:
            yield ("D", p, ln), p, q

    def bases_in(self, lo, hi):
        pos, base = [], []
        for r, q, ln in self.blocks:
            a, b = max(r, lo), min(r + ln, hi)
            if a < b:
                pos.append(np.arange(a, b))
                base.append(self.seq[q + a - r : q + b - r])
        if not pos:
            return np.empty(0, int), np.empty(0, np.uint8)
        return np.concatenate(pos), np.concatenate(base)

    def base_at(self, p):
        for r, q, ln in self.blocks:
            if r <= p < r + ln:
                return self.seq[q + p - r]
        return None

    def clipped_base_at(self, p):
        """Soft-clipped base projected on reference position [p] (assuming no indels)."""
        if self.start - self.lclip <= p < self.start:
            return self.seq[self.lclip - (self.start - p)]
        if self.end <= p < self.end + self.rclip:
            return self.seq[self.length - self.rclip + p - self.end]
        return None


def mate_stem(name):
    """QNAME without a /1 or /2 mate suffix, as unpair_rename_by_strand names the reads listed in rn."""
    return name[:-2] if name.endswith(("/1", "/2")) else name


def find_sources(cons_read, raw_by_name):
    """Raw reads listed in the rn tag of a consensus read, from {name stem: {(is_reverse, mate number): read}}
    (the two mates of an FF / RR pair share the name and the strand). An entry is either a raw read name or,
    after unpair_rename_by_strand, the name plus a strand digit (0 forward, 1 reverse). The full name is tried
    first, so a name without the digit is not cut short: a /1 or /2 suffix picks that mate, else the mates are
    told apart by the strands the consensus read fused (nf forward, nr reverse). A source must belong to the
    molecule of the consensus read (unless that read has no CS)."""

    def in_molecule(name):
        reads = raw_by_name.get(name, {}).values()
        return [rd for rd in reads if cons_read.cs.startswith("read:") or rd.cs == cons_read.cs]

    fused = [rev for rev, n in ((False, cons_read.nf), (True, cons_read.nr)) if n] or [False, True]
    found = []
    for name in cons_read.rn:
        stem = mate_stem(name)
        mates = in_molecule(stem)
        if mates:
            if stem != name:
                found.extend(rd for rd in mates if rd.mate in (None, name[-1]))
            else:
                found.extend(rd for rd in mates if rd.rev in fused)
        elif name.endswith(("0", "1")):
            found.extend(rd for rd in in_molecule(name[:-1]) if rd.rev == name.endswith("1"))
    return list(dict.fromkeys(found))


def mate_number(aln):
    """Mate number (1 or 2) from the QNAME suffix or the pair flags; None for an unpaired read without a suffix."""
    if aln.query_name.endswith(("/1", "/2")):
        return aln.query_name[-1]
    if aln.is_paired:
        return "1" if aln.is_read1 else "2"
    return None


def source_keys(name):
    """The (name stem, is_reverse) keys of raw reads that an rn entry can stand for (see find_sources)."""
    keys = [(mate_stem(name), False), (mate_stem(name), True)]
    if name.endswith(("0", "1")):
        keys.append((name[:-1], name.endswith("1")))
    return keys


def parse_read(aln, ref0, ref, po_tag="po"):
    if aln.query_sequence is None or aln.cigartuples is None:
        return None
    if aln.reference_start < ref0 or aln.reference_end > ref0 + len(ref):
        return None
    rd = Read()
    rd.name = aln.query_name
    rd.rev = aln.is_reverse
    rd.read1 = aln.is_read1
    rd.mate = mate_number(aln)
    rd.dup = aln.is_duplicate
    rd.start, rd.end = aln.reference_start, aln.reference_end
    seq = np.frombuffer(aln.query_sequence.encode(), np.uint8)
    rd.seq = seq
    qual = aln.query_qualities
    # without base qualities (QUAL '*') the read is left out of the quality histogram and the calibration
    rd.has_qual = qual is not None
    rd.qual = np.asarray(qual, np.uint8) if rd.has_qual else np.zeros(len(seq), np.uint8)
    rd.length = len(seq)
    rd.blocks, rd.mism, rd.ins, rd.dels = [], [], [], []
    rd.aligned = 0
    lclip = rclip = 0
    r, q = aln.reference_start, 0
    cig = aln.cigartuples
    for i, (op, ln) in enumerate(cig):
        if op in (0, 7, 8):
            a = seq[q : q + ln]
            b = ref[r - ref0 : r - ref0 + ln]
            for k in np.nonzero((a != b) & (a != N) & (b != N))[0]:
                rd.mism.append((r + int(k), chr(a[k]), q + int(k)))
            rd.blocks.append((r, q, ln))
            rd.aligned += ln
            r += ln
            q += ln
        elif op == 1:
            rd.ins.append((r, aln.query_sequence[q : q + ln], q))
            q += ln
        elif op == 2:
            rd.dels.append((r, ln, q))
            r += ln
        elif op == 3:
            r += ln
        elif op == 4:
            if i == 0:
                lclip = ln
            else:
                rclip = ln
            q += ln
    rd.lclip, rd.rclip = lclip, rclip
    rd.clip5, rd.clip3 = (rclip, lclip) if rd.rev else (lclip, rclip)
    tags = dict(aln.get_tags())
    rd.cs = tags.get("CS")
    rd.po = pair_orientation(aln, po_tag)
    rd.dx = tags.get("dx") == 1
    rd.nf = tags.get("nf")
    rd.nr = tags.get("nr")
    rn = tags.get("rn")
    rd.rn = rn.split(",") if rn else []
    return rd


# ---------------------------------------------------------------- statistics


def molecule_class(cons_reads):
    """The duplex scan's rule (duplex_metrics): duplex when the consensus reads cover both strands (both po
    values, a read with nf and nr > 0, or dx:i:1), simplex with consensus reads on one strand only."""
    if not cons_reads:
        return "no consensus"
    if len({r.po for r in cons_reads} & {"F1R2", "F2R1"}) == 2 or any(
        r.dx or ((r.nf or 0) > 0 and (r.nr or 0) > 0) for r in cons_reads
    ):
        return "duplex"
    return "simplex"


def fam_bin(n):
    """Family-size bin of a molecule: n = raw reads of the molecule (sum of nf + nr over its consensus reads)."""
    for hi, label in ((1, "1"), (2, "2"), (4, "3-4"), (9, "5-9"), (19, "10-19")):
        if n <= hi:
            return label
    return "20+"


FAM_BINS = ["1", "2", "3-4", "5-9", "10-19", "20+"]
CALIB_FAM_BINS = FAM_BINS
CALIB_FAM_COLORS = ["#969696", "#fee08b", "#fdae61", "#f46d43", "#d73027", "#a50026"]
CALIB_Q_EDGES = [0, 10, 20, 25, 30, 35, 38, 40, 45, 55, 61, 100]


class HmerCalibration:
    """Hmers and indel errors by family size and reported hmer quality (min base quality over the hmer).
    Only hmers inside the aligned part of the read (not touching a clip / read end) are counted, and only
    where the reference span of the hmer and its two flanking positions is clean."""

    def __init__(self):
        self.hmers = collections.defaultdict(lambda: np.zeros(100, np.int64))
        self.errors = collections.defaultdict(lambda: np.zeros(100, np.int64))

    def add(self, rd, events, fam, clean, ref0, ref):
        if not rd.has_qual:
            return
        seq, qual = rd.seq, rd.qual
        n = len(seq)
        lo, hi = rd.lclip, rd.length - rd.rclip
        if hi - lo < 3:
            return
        starts = np.r_[0, np.flatnonzero(seq[1:] != seq[:-1]) + 1]
        hid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
        hq = np.minimum(np.minimum.reduceat(qual, starts), 99)
        # reference position of each read base; inserted / clipped bases take the previous aligned position
        rpos = np.full(n, -1, np.int64)
        for r, q, ln in rd.blocks:
            rpos[q : q + ln] = np.arange(r, r + ln)
        rpos[:lo] = rd.start
        rpos = np.maximum.accumulate(rpos)
        last = np.r_[starts[1:], n] - 1

        def ok(p0, p1):
            a, b = p0 - ref0, p1 - ref0 + 1
            return a >= 0 and b <= len(clean) and bool(clean[a:b].all())

        h_all, e_all = self.hmers[fam], self.errors[fam]
        # errors are charged only to hmers in the denominator
        eligible = {h for h in range(hid[lo] + 1, hid[hi - 1]) if ok(rpos[starts[h]] - 1, rpos[last[h]] + 1)}
        for h in eligible:
            h_all[hq[h]] += 1
        for (kind, p, val), _, q in events:
            h = None
            if kind == "I" and lo < q < hi - 1 and ok(p - 1, p):
                h = hid[q]
            elif kind == "D" and lo < q < hi and ok(p - 1, p + val):
                b = ref[p - ref0]
                if seq[q - 1] == b:
                    h = hid[q - 1]
                elif seq[q] == b:
                    h = hid[q]
                else:
                    h = hid[q - 1] if hq[hid[q - 1]] <= hq[hid[q]] else hid[q]
            if h in eligible:
                e_all[hq[h]] += 1


class ErrorProfile:
    """Error counts of a group of reads, by distance from the 5' end and by base quality."""

    def __init__(self):
        self.aligned = np.zeros(N_POS_BINS, np.int64)
        self.mism = np.zeros(N_POS_BINS, np.int64)
        self.ins = np.zeros(N_POS_BINS, np.int64)
        self.dels = np.zeros(N_POS_BINS, np.int64)
        self.qual_all = np.zeros(100, np.int64)
        self.qual_err = np.zeros(100, np.int64)

    def add(self, rd, kept):
        idx = np.concatenate([np.arange(q, q + ln) for _, q, ln in rd.blocks]) if rd.blocks else np.empty(0, int)
        five = (rd.length - 1 - idx) if rd.rev else idx
        self.aligned += np.bincount(np.minimum(five // POS_BIN, N_POS_BINS - 1), minlength=N_POS_BINS)
        if rd.has_qual:
            self.qual_all += np.bincount(np.minimum(rd.qual[idx], 99), minlength=100)
        for (kind, _, _), _, q in kept:
            b = min(rd.five_prime(q) // POS_BIN, N_POS_BINS - 1)
            if kind == "X":
                self.mism[b] += 1
                if rd.has_qual:
                    self.qual_err[min(rd.qual[q], 99)] += 1
            elif kind == "I":
                self.ins[b] += 1
            else:
                self.dels[b] += 1


def compare_reads(a, b, shrink=5, window=3):
    """Disagreement between two reads of the same sequence, over their overlap."""
    lo, hi = max(a.start, b.start) + shrink, min(a.end, b.end) - shrink
    if hi <= lo:
        return None
    pa, ba = a.bases_in(lo, hi)
    pb, bb = b.bases_in(lo, hi)
    common, ia, ib = np.intersect1d(pa, pb, return_indices=True)
    x, y = ba[ia], bb[ib]
    diff = np.nonzero((x != y) & (x != N) & (y != N))[0]
    out = {"compared": len(common), "mism": len(diff), "indel": 0, "events": []}
    for k in diff:
        out["events"].append(("X", int(common[k]), f"{chr(x[k])}/{chr(y[k])}"))

    def indels(r):
        ev = [("I", p, len(s), s) for p, s, _ in r.ins if lo <= p < hi]
        ev += [("D", p, ln, "") for p, ln, _ in r.dels if lo <= p < hi]
        return ev

    ea, eb = indels(a), indels(b)
    used = set()
    for e in ea:
        match = next(
            (
                j
                for j, f in enumerate(eb)
                if j not in used and f[0] == e[0] and f[2] == e[2] and abs(f[1] - e[1]) <= window
            ),
            None,
        )
        if match is None:
            out["indel"] += 1
            out["events"].append((e[0], e[1], f"first read only, length {e[2]}"))
        else:
            used.add(match)
    for j, f in enumerate(eb):
        if j not in used:
            out["indel"] += 1
            out["events"].append((f[0], f[1], f"second read only, length {f[2]}"))
    return out


def raw_support(event, rd, window=5):
    """Does raw read [rd] cover / carry the consensus [event]?"""
    (kind, pos, val) = event
    if kind == "X":
        base = rd.base_at(pos)
        if base is None:
            base = rd.clipped_base_at(pos)
        if base is None:
            return False, False
        return True, chr(base) == val
    if not (rd.start + 1 <= pos < rd.end - 1):
        return False, False
    if kind == "I":
        return True, any(len(s) == len(val) and abs(p - pos) <= window for p, s, _ in rd.ins)
    return True, any(ln == val and abs(p - pos) <= window for p, ln, _ in rd.dels)


# ---------------------------------------------------------------- analysis


class Analysis:
    def __init__(self, args):
        self.args = args
        self.mol_rows = []  # one row per molecule (section 1)
        self.read_rows = []  # one row per read (section 2)
        self.profiles = collections.defaultdict(ErrorProfile)
        self.spectrum = collections.Counter()
        self.masked = collections.Counter()
        self.mate_rows = []  # section 3
        self.duplex_rows = []  # section 4
        self.disc_examples = {"mate": [], "duplex": []}
        self.event_rows = []  # section 5
        self.examples = collections.defaultdict(list)
        self.pairing = collections.Counter()
        self.passed_through = 0  # reads in the consensus CRAM without rn (not consensus reads)
        self.calib = {"consensus": HmerCalibration(), "raw": HmerCalibration()}  # section 2
        self.seen = set()  # molecules already analysed (a molecule overlapping two regions counts once)
        self.mol_fam = {}  # CS -> family size (raw reads of the molecule)

    def run_region(self, cons_file, raw_file, fasta, region):
        a = self.args
        contig, start, end = parse_region(region)
        w0, w1 = max(0, start - a.margin), end + a.margin
        ref0 = max(0, w0 - 2000)
        ref = np.frombuffer(fasta.fetch(contig, ref0, w1 + 2000).upper().encode(), np.uint8)
        known = known_positions(a.known_sites, contig, w0, w1)
        print(f"[{region}] {len(known)} known-variant positions", file=sys.stderr)

        # consensus reads
        cons = []
        passed = collections.Counter()  # CS -> passed-through raw reads in the consensus CRAM
        passed_core = set()  # CS of passed-through reads overlapping the region
        for aln in cons_file.fetch(contig, w0, w1):
            if aln.is_secondary or aln.is_supplementary or aln.is_unmapped:
                continue
            rd = parse_read(aln, ref0, ref, a.pair_orientation_tag)
            if rd is None:
                continue
            if not rd.cs:
                # no CS: its own molecule, as in the duplex scan (mates of a QNAME are distinct alignments)
                rd.cs = f"read:{aln.query_name}:{aln.flag & 0xD0}:{aln.reference_id}:{aln.reference_start}"
            if not rd.rn:
                # raw read passed through into the consensus CRAM (e.g. a duplex singleton): not a consensus
                passed[rd.cs] += 1
                if any(s < end and e > start for s, e in aln.get_blocks()):
                    passed_core.add(rd.cs)
                continue
            cons.append(rd)
        print(
            f"[{region}] {len(cons)} consensus reads, {self.passed_through} passed-through raw reads so far",
            file=sys.stderr,
        )

        # germline mask: events seen in many molecules
        ev_mols = collections.defaultdict(set)
        cov = np.zeros(w1 - ref0 + 4000, np.int32)
        mol_blocks = collections.defaultdict(list)
        for rd in cons:
            for key, _, _ in rd.events():
                ev_mols[key].add(rd.cs)
            mol_blocks[rd.cs].extend((r0, r0 + ln) for r0, _, ln in rd.blocks)
            mol_blocks[rd.cs].extend((r0, r0 + ln) for r0, ln, _ in rd.dels)
        # molecules covering a base: the union of the aligned blocks and deletions of the molecule's reads (not
        # the gap between non-overlapping mates)
        for blocks in mol_blocks.values():
            cur = None
            for s, e in sorted(blocks):
                if cur and s <= cur[1]:
                    cur[1] = max(cur[1], e)
                    continue
                if cur:
                    cov[cur[0] - ref0] += 1
                    cov[cur[1] - ref0] -= 1
                cur = [s, e]
            if cur:
                cov[cur[0] - ref0] += 1
                cov[cur[1] - ref0] -= 1
        cov = np.cumsum(cov)
        recurrent = {
            k
            for k, m in ev_mols.items()
            if len(m) >= a.min_molecules and len(m) >= a.min_vaf * max(1, cov[k[1] - ref0])
        }

        def kept_events(rd):
            kept = []
            for ev in rd.events():
                if ev[1] in known:
                    self.masked["known site"] += 1
                elif ev[0] in recurrent:
                    self.masked["recurrent"] += 1
                else:
                    kept.append(ev)
            return kept

        # raw reads that are needed to check consensus events
        need = set()
        cons_kept = []
        for rd in cons:
            kept = kept_events(rd)
            cons_kept.append(kept)
            if kept:
                for n in rd.rn:
                    need.update(source_keys(n))

        # raw reads
        mols = collections.defaultdict(lambda: {"slots": collections.Counter(), "overlap": False})
        raw_by_name = collections.defaultdict(dict)  # see find_sources
        raw_sample = []
        # reads of pairs without the orientation tag or mate fields, oriented by their names after the scan
        by_name = collections.defaultdict(dict)  # stem -> {is_read1: (cs, is_reverse)}
        unoriented = []  # parsed reads of those pairs
        thr = int(a.raw_sample * 1000)
        for aln in raw_file.fetch(contig, w0, w1):
            if aln.is_secondary or aln.is_supplementary or aln.is_unmapped:
                continue
            if not aln.has_tag("CS"):
                continue
            cs, po = aln.get_tag("CS"), pair_orientation(aln, a.pair_orientation_tag)
            m = mols[cs]
            stem = mate_stem(aln.query_name)
            pair_by_name = po == "?" and aln.is_paired
            if pair_by_name:
                by_name[stem][aln.is_read1] = (cs, aln.is_reverse)
            else:
                m["slots"][f"{po}-{'R' if aln.is_reverse else 'F'}"] += 1
            if not m["overlap"]:
                m["overlap"] = any(s < end and e > start for s, e in aln.get_blocks())
            key = (stem, aln.is_reverse)
            sampled = zlib.crc32(stem.encode()) % 1000 < thr
            if key in need or sampled:
                rd = parse_read(aln, ref0, ref, a.pair_orientation_tag)
                if rd is None:
                    continue
                rd.name = stem
                if key in need:
                    raw_by_name[stem][(rd.rev, rd.mate)] = rd
                if sampled:
                    raw_sample.append(rd)
                if pair_by_name:
                    unoriented.append(rd)
        orientations = {}
        for stem, mates in by_name.items():
            po = orientation_from_strands(rev1=mates[True][1], rev2=mates[False][1]) if len(mates) == 2 else "?"
            orientations[stem] = po
            for cs, rev in mates.values():
                mols[cs]["slots"][f"{po}-{'R' if rev else 'F'}"] += 1
        for rd in unoriented:
            rd.po = orientations[rd.name]
        print(
            f"[{region}] {len(mols)} molecules, {len(raw_sample)} sampled raw reads, "
            f"{sum(map(len, raw_by_name.values()))} raw reads of families with events",
            file=sys.stderr,
        )

        # molecules that belong to this region: a consensus read (or, for a molecule without
        # consensus reads, a raw read) overlaps it; each molecule is analysed once
        cons_by_mol = collections.defaultdict(list)
        for rd, kept in zip(cons, cons_kept, strict=True):
            cons_by_mol[rd.cs].append((rd, kept))
        core = set()
        for cs, lst in cons_by_mol.items():
            if any(r0 < end and r0 + ln > start for rd, _ in lst for r0, _, ln in rd.blocks):
                core.add(cs)
        core |= passed_core
        for cs, m in mols.items():
            if cs not in cons_by_mol and cs not in passed and m["overlap"]:
                core.add(cs)
        core -= self.seen
        self.seen |= core
        self.passed_through += sum(passed[cs] for cs in core)
        # family size = raw reads of the molecule: nf + nr summed over its consensus reads,
        # + its passed-through reads; the raw read count for a molecule without consensus reads
        for cs in core:
            lst = cons_by_mol.get(cs)
            if lst or passed[cs]:
                self.mol_fam[cs] = sum(rd.fam for rd, _ in lst or ()) + passed[cs]
            else:
                self.mol_fam[cs] = sum(mols[cs]["slots"].values())
        mfam = {cs: fam_bin(self.mol_fam[cs]) for cs in core}

        mol_class = {cs: molecule_class([r for r, _ in cons_by_mol.get(cs, [])]) for cs in core}

        # 1. representations
        for cs in core:
            m = mols[cs]
            # raw reads per strand, in the orientation with the most reads (what one consensus read can fuse)
            n1, n2 = (max(m["slots"].get(f"{st}-F", 0), m["slots"].get(f"{st}-R", 0)) for st in ("F1R2", "F2R1"))
            reads = cons_by_mol.get(cs, [])
            slots = collections.Counter(r.slot for r, _ in reads)
            names = {}
            for r, _ in reads:
                names.setdefault(r.po, []).append(r.name)
            for nm in names.values():
                if len(nm) == 2:
                    self.pairing["same name" if nm[0] == nm[1] else "different names"] += 1
            self.mol_rows.append(
                {
                    "family": self.mol_fam[cs],
                    "class": mol_class[cs],
                    "raw_reads_F1R2": n1,
                    "raw_reads_F2R1": n2,
                    "raw_slots": sum(1 for s in SLOTS if m["slots"].get(s)),
                    "cons_reads": len(reads),
                    "cons_slots": sum(1 for s in SLOTS if slots.get(s)),
                    "cons_F1R2": sum(v for k, v in slots.items() if k.startswith("F1R2")),
                    "cons_F2R1": sum(v for k, v in slots.items() if k.startswith("F2R1")),
                    "pattern": " ".join(f"{s}x{slots[s]}" if slots[s] > 1 else s for s in SLOTS if slots.get(s))
                    or "(none)",
                }
            )

        # 2. error rates
        def add_read(source, rd, kept, cls, fam):
            self.read_rows.append(
                {
                    "source": source,
                    "class": cls,
                    "orientation": "R" if rd.rev else "F",
                    "strand": rd.po,
                    "family": fam,
                    "length": rd.length,
                    "aligned": rd.aligned,
                    "clip5": rd.clip5,
                    "clip3": rd.clip3,
                    "mism": sum(1 for e in kept if e[0][0] == "X"),
                    "ins": sum(1 for e in kept if e[0][0] == "I"),
                    "dels": sum(1 for e in kept if e[0][0] == "D"),
                    "ins_bases": sum(len(e[0][2]) for e in kept if e[0][0] == "I"),
                    "del_bases": sum(e[0][2] for e in kept if e[0][0] == "D"),
                }
            )
            self.profiles[(source, "R" if rd.rev else "F")].add(rd, kept)
            if source == "consensus":
                for (kind, p, alt), _, _ in kept:
                    if kind == "X":
                        rb, ab = chr(ref[p - ref0]), alt
                        if rd.rev:
                            rb, ab = rb.translate(COMP), ab.translate(COMP)
                        self.spectrum[f"{rb}>{ab}"] += 1

        # hmer calibration (section 2): with a truth set every event in a clean position is an error
        clean = clean_mask(a, contig, ref0, len(ref))
        truth = bool(a.truth_vcf)
        for cs in core:
            for rd, kept in cons_by_mol.get(cs, []):
                add_read("consensus", rd, kept, mol_class[cs], mfam[cs])
                self.calib["consensus"].add(rd, list(rd.events()) if truth else kept, mfam[cs], clean, ref0, ref)
        for rd in raw_sample:
            if rd.cs in core:
                kept = kept_events(rd)
                add_read("raw", rd, kept, "raw", mfam[rd.cs])
                self.calib["raw"].add(rd, list(rd.events()) if truth else kept, mfam[rd.cs], clean, ref0, ref)

        # 3. mates, 4. duplex
        for cs in core:
            groups = collections.defaultdict(list)
            for rd, _ in cons_by_mol.get(cs, []):
                groups[rd.slot].append(rd)
            for po in ("F1R2", "F2R1"):
                f, r = groups.get(po + "-F", []), groups.get(po + "-R", [])
                if len(f) == 1 and len(r) == 1:
                    self._compare("mate", f[0], r[0], mol_class[cs], contig, {"family": mfam[cs]})
            for o in ("F", "R"):
                x, y = groups.get("F1R2-" + o, []), groups.get("F2R1-" + o, [])
                if len(x) == 1 and len(y) == 1:
                    self._compare(
                        "duplex",
                        x[0],
                        y[0],
                        "duplex",
                        contig,
                        {"orientation": o, "family": mfam[cs]},
                    )
        pairs = collections.defaultdict(dict)
        for rd in raw_sample:
            if rd.cs in core:
                pairs[rd.name]["R" if rd.rev else "F"] = rd
        for p in pairs.values():
            if len(p) == 2:
                self._compare("mate", p["F"], p["R"], "raw", contig, {"family": mfam[p["F"].cs]})

        # 5. consensus events that are not in the raw reads
        for cs in core:
            for rd, kept in cons_by_mol.get(cs, []):
                for ev, p, q in kept:
                    found = find_sources(rd, raw_by_name)
                    cover = support = 0
                    for s in found:
                        c, sup = raw_support(ev, s)
                        cover += c
                        support += sup
                    if not found:
                        cat = "raw reads not found"
                    elif cover == 0:
                        cat = "not covered by raw reads"
                    elif support == 0:
                        cat = "in no raw read"
                    elif support * 2 < cover:
                        cat = "in a minority of raw reads"
                    else:
                        cat = "in half or more of raw reads"
                    edge = min(rd.five_prime(q), rd.length - 1 - rd.five_prime(q))
                    row = {
                        "type": {"X": "mismatch", "I": "insertion", "D": "deletion"}[ev[0]],
                        "category": cat,
                        "class": mol_class[cs],
                        "orientation": "R" if rd.rev else "F",
                        "family": mfam[cs],
                        "five_prime": rd.five_prime(q),
                        "three_prime": rd.length - 1 - rd.five_prime(q),
                        "edge": edge,
                        "sources": len(rd.rn),
                        "covering": cover,
                        "supporting": support,
                        "locus": f"{contig}:{p + 1}",
                        "read": rd.name,
                    }
                    self.event_rows.append(row)
                    if len(self.examples[cat]) < 2000:
                        self.examples[cat].append((row, ev, rd, found, contig, ref0, ref))

    def _compare(self, kind, a, b, cls, contig, extra):
        res = compare_reads(a, b)
        if res is None:
            row = {"class": cls, "overlap": False, "compared": 0, "mism": 0, "indel": 0}
        else:
            row = {
                "class": cls,
                "overlap": True,
                "compared": res["compared"],
                "mism": res["mism"],
                "indel": res["indel"],
            }
            if cls != "raw" and len(self.disc_examples[kind]) < 200:
                for e in res["events"]:
                    self.disc_examples[kind].append(
                        {
                            "locus": f"{contig}:{e[1] + 1}",
                            "type": e[0],
                            "detail": e[2],
                            "first read": f"{a.name} {a.slot}",
                            "second read": f"{b.name} {b.slot}",
                            "family": extra.get("family"),
                        }
                    )
        row.update(extra)
        (self.mate_rows if kind == "mate" else self.duplex_rows).append(row)


COMP = str.maketrans("ACGTN", "TGCAN")


# ---------------------------------------------------------------- report


def phred(rate):
    """Phred quality -10 log10(rate) of an error rate (fraction); NaN where the rate is 0."""
    arr = np.asarray(rate, dtype=float)
    q = np.where(arr > 0, -10 * np.log10(np.where(arr > 0, arr, 1)), np.nan)
    return float(q) if q.ndim == 0 else q


def rate_kpi(errors, bases):
    """KPI value for an error rate: percent and Phred Q."""
    if not bases:
        return "-"
    rate = errors / bases
    return f"{100 * rate:.3g}%" + (f" (Q{phred(rate):.1f})" if rate > 0 else "")


def rate_table(df, by):
    g = df.groupby(by, observed=True).agg(
        reads=("aligned", "size"),
        aligned=("aligned", "sum"),
        mism=("mism", "sum"),
        ins=("ins", "sum"),
        dels=("dels", "sum"),
        ins_bases=("ins_bases", "sum"),
        del_bases=("del_bases", "sum"),
        clip5=("clip5", "sum"),
        clip3=("clip3", "sum"),
        length=("length", "sum"),
        reads_clip3=("clip3", lambda x: int((x > 0).sum())),
    )
    out = pd.DataFrame(index=g.index)
    out["reads"] = g["reads"]
    out["aligned bases"] = g["aligned"]
    out["mismatches"] = g["mism"]
    out["indels"] = g["ins"] + g["dels"]
    for name, n in (
        ("mismatch", g["mism"]),
        ("insertion", g["ins"]),
        ("deletion", g["dels"]),
        ("indel", g["ins"] + g["dels"]),
    ):
        out[f"{name} %"] = 100 * n / g["aligned"]
    out["mismatch Q"] = phred(g["mism"] / g["aligned"])
    out["indel Q"] = phred((g["ins"] + g["dels"]) / g["aligned"])
    out["5' soft-clip %"] = 100 * g["clip5"] / g["length"]
    out["3' soft-clip %"] = 100 * g["clip3"] / g["length"]
    out["reads with 3' clip %"] = 100 * g["reads_clip3"] / g["reads"]
    return out.reset_index()


def disc_table(rows, by):
    pairs = pd.DataFrame(rows)
    if pairs.empty:
        return pairs
    g = pairs.groupby(by, observed=True).agg(
        pairs=("overlap", "size"),
        overlapping=("overlap", "sum"),
        compared=("compared", "sum"),
        mism=("mism", "sum"),
        indel=("indel", "sum"),
    )
    g["overlapping %"] = 100 * g["overlapping"] / g["pairs"]
    g["compared bases"] = g["compared"]
    g["mismatch %"] = 100 * g["mism"] / g["compared"]
    g["indel %"] = 100 * g["indel"] / g["compared"]
    g["mismatch Q"] = phred(g["mism"] / g["compared"])
    g["indel Q"] = phred(g["indel"] / g["compared"])
    return (
        g[
            [
                "pairs",
                "overlapping %",
                "compared bases",
                "mism",
                "indel",
                "mismatch %",
                "indel %",
                "mismatch Q",
                "indel Q",
            ]
        ]
        .rename(columns={"pairs": "read pairs compared", "mism": "mismatches", "indel": "indels"})
        .reset_index()
    )


def table_html(table, fmt=None, *, index=False):
    fmt = fmt or {}
    tab = table.copy()
    for c in tab.columns:
        if c in fmt:
            tab[c] = tab[c].map(fmt[c])
        elif pd.api.types.is_float_dtype(tab[c]):
            tab[c] = tab[c].map(lambda v: "" if pd.isna(v) else f"{v:,.4g}" if abs(v) < 1000 else f"{v:,.0f}")
        elif pd.api.types.is_integer_dtype(tab[c]):
            tab[c] = tab[c].map(lambda v: f"{v:,}")
    return tab.to_html(index=index, classes="tbl", border=0, escape=True)


_STATIC_FIGURES = {"enabled": True}


def fig_html(fig):
    fig.update_layout(template="plotly_white", margin={"l": 60, "r": 20, "t": 50, "b": 50})
    interactive = pio.to_html(fig, full_html=False, include_plotlyjs=False)
    if not _STATIC_FIGURES["enabled"]:
        return interactive
    # Static SVG for viewers that block scripts (e.g. the VS Code HTML preview); needs kaleido + Chrome.
    try:
        svg = fig.to_image(format="svg", width=fig.layout.width or 1000, height=fig.layout.height or 450).decode()
        svg = svg[svg.find("<svg") :]
    except Exception as e:
        _STATIC_FIGURES["enabled"] = False
        msg = (str(e).strip().splitlines() or [type(e).__name__])[0]
        print(f"warning: static figure export failed ({msg}); figures are interactive-only", file=sys.stderr)
        return interactive
    return f'<div class="fig-static">{svg}</div><div class="fig-js">{interactive}</div>'


def render_example(row, ev, rd, raws, contig, ref0, ref, flank=20):
    """Multiple alignment of the consensus read and its raw reads around [ev]."""
    kind, pos, val = ev
    # stay inside the fetched reference (contig ends)
    lo, hi = max(pos - flank, ref0), min(pos + flank + 1, ref0 + len(ref))
    hl = set(range(pos, pos + (val if kind == "D" else 1)))
    raws = sorted(raws, key=lambda x: (x.rev, x.start))[:40]
    reads = [rd] + raws
    ins_len = collections.Counter()
    for r in reads:
        for p, sq, _ in r.ins:
            if lo < p < hi:
                ins_len[p] = max(ins_len[p], len(sq))

    def cells(r):
        dels = {p for d, ln, _ in r.dels for p in range(d, d + ln)}
        ins = {p: sq for p, sq, _ in r.ins}
        out = []
        for p in range(lo, hi):
            if ins_len[p]:
                sq = ins.get(p, "")
                inside = r.start < p < r.end
                for k in range(ins_len[p]):
                    if k < len(sq):
                        cls = "ins hl" if (kind == "I" and p == pos) else "ins"
                        out.append(f'<span class="{cls}">{sq[k].lower()}</span>')
                    else:
                        out.append("*" if inside else " ")
            rb = chr(ref[p - ref0])
            b = r.base_at(p)
            cls, ch, title = [], " ", ""
            if b is not None:
                ch = "." if chr(b) == rb else chr(b)
                if ch != ".":
                    cls.append("mm")
                for br, bq, ln in r.blocks:
                    if br <= p < br + ln:
                        title = f"Q{r.qual[bq + p - br]}" if r.has_qual else "no base quality"
            elif p in dels:
                ch, cls = "-", ["del"]
            else:
                c = r.clipped_base_at(p)
                if c is not None:
                    ch, cls, title = chr(c).lower(), ["clip"], "soft-clipped"
            if p in hl:
                cls.append("hl")
            out.append(f'<span class="{" ".join(cls)}" title="{title}">{ch}</span>' if cls or title else ch)
        return "".join(out)

    refrow = []
    for p in range(lo, hi):
        refrow.append("*" * ins_len[p])
        b = chr(ref[p - ref0])
        refrow.append(f'<span class="hl">{b}</span>' if p in hl else b)
    desc = {"X": f"mismatch {chr(ref[pos - ref0])}>{val}", "I": f"insertion of {val}", "D": f"deletion of {val} bases"}[
        kind
    ]
    lines = [
        f'<div class="ex"><div class="exh"><b>{html.escape(contig)}:{pos + 1}</b> {html.escape(desc)} &mdash; '
        f"consensus read {html.escape(rd.name)} ({html.escape(rd.slot)}, nf={rd.nf}, nr={rd.nr}), "
        f"{row['five_prime']} bases from the 5' end, {row['three_prime']} from the 3' end; "
        f"{row['covering']} of {row['sources']} raw reads cover it, {row['supporting']} carry it</div><pre>"
    ]
    w = 34
    lines.append(f"{'reference':<{w}}{''.join(refrow)}")
    lines.append(f"{html.escape('consensus ' + rd.slot):<{w}}{cells(rd)}")
    for r in raws:
        lab = f"{r.name} {'R' if r.rev else 'F'}{' dup' if r.dup else ''}"
        lines.append(f"{html.escape(lab[: w - 1]):<{w}}{cells(r)}")
    lines.append("</pre></div>")
    return "\n".join(lines)


CSS = """
:root{color-scheme:light}
html,body{background:#fff}
html.js .fig-static,html:not(.js) .fig-js{display:none}
.fig-static svg{max-width:100%;height:auto}
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;color:#222}
header{background:#1f3b57;color:#fff;padding:14px 24px}
header h1{margin:0;font-size:22px} header div{font-size:13px;opacity:.85;margin-top:4px}
nav{position:sticky;top:0;background:#eef2f6;padding:8px 24px;z-index:10;border-bottom:1px solid #ccd}
nav a{margin-right:18px;color:#1f3b57;text-decoration:none;font-weight:600}
main{padding:0 24px 40px} section{margin-top:28px}
h2{border-bottom:2px solid #1f3b57;padding-bottom:4px} h3{margin-bottom:6px}
.note{background:#f6f8fa;border-left:4px solid #8aa;padding:8px 12px;font-size:14px;max-width:1100px}
.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}
.kpi{background:#f6f8fa;border:1px solid #dde;border-radius:6px;padding:10px 14px;min-width:170px}
.kpi b{display:block;font-size:22px;color:#1f3b57} .kpi span{font-size:12px;color:#555}
table.tbl{border-collapse:collapse;font-size:13px;margin:8px 0}
table.tbl th{background:#eef2f6;padding:4px 8px;text-align:right}
table.tbl td{padding:3px 8px;text-align:right;border-bottom:1px solid #eee}
table.tbl tr:hover td{background:#fafbd8}
.ex{margin:14px 0;border:1px solid #dde;border-radius:6px}
.exh{background:#f6f8fa;padding:6px 10px;font-size:13px}
.ex pre{margin:0;padding:8px 10px;font-size:12px;line-height:1.25;overflow-x:auto}
.mm{color:#c00;font-weight:bold} .del{color:#06c} .ins{color:#a0f;font-weight:bold} .clip{color:#aaa}
.hl{background:#ffe58a}
details{margin:8px 0} summary{cursor:pointer;color:#1f3b57;font-weight:600}
"""


def kpi(value, label):
    return f'<div class="kpi"><b>{value}</b><span>{html.escape(label)}</span></div>'


QC_SECTIONS = ["Representations", "Error rates", "Mates", "Duplex", "Errors not in raw reads"]
QC_NUMBERS = (1, 2, 3, 4, 5)


def qc_nav(numbers=QC_NUMBERS):
    """Navigation entries [(anchor, label)] of the QC sections, numbered as given (one number per section)."""
    return [(f"s{n}", f"{n}. {name}") for n, name in zip(numbers, QC_SECTIONS, strict=True)]


QC_NAV = qc_nav()


def _empty_qc_sections(an, args, numbers):
    """No consensus read in the regions: a no-data note per section, and a summary of counts only."""
    note = (
        '<div class="note">No consensus reads in the analysed regions '
        f"({html.escape(regions_label(args.regions))}), so there is nothing to show.</div>"
    )
    parts = [
        f'<section id="s{n}"><h2>{n}. {html.escape(name)}</h2>{note}</section>'
        for n, name in zip(numbers, QC_SECTIONS, strict=True)
    ]
    summary = {
        "regions": len(args.regions),
        "molecules": len(an.mol_rows),
        "molecules_with_consensus": 0,
        "duplex_molecules": 0,
        "simplex_molecules": 0,
        "duplex_avg_family_size": None,
        "simplex_avg_family_size": None,
        "consensus_reads": 0,
        "passed_through_raw_reads": an.passed_through,
    }
    return parts, summary


def qc_sections(an, args, numbers=QC_NUMBERS):  # noqa: C901, PLR0915
    """HTML of the 5 QC sections (see QC_SECTIONS, numbered ``numbers``) and the JSON summary of an analysis."""
    n1, n2, n3, n4, n5 = numbers
    parts = []
    mol = pd.DataFrame(an.mol_rows)
    reads = pd.DataFrame(an.read_rows)
    events = pd.DataFrame(an.event_rows)
    if reads.empty or not (reads["source"] == "consensus").any():
        return _empty_qc_sections(an, args, numbers)

    # -------- 1. representations
    # Molecule classes come from the consensus output (as in the error, mate and duplex sections):
    # duplex = consensus reads on both strands, simplex = on one strand. The raw input explains why a
    # molecule ends up in a class.
    def cons_class(r):
        return r["class"]

    def strand_input(n):
        return "absent" if n == 0 else "1 read" if n == 1 else "2+ reads"

    def raw_input(r):
        a, b = sorted(
            [strand_input(r.raw_reads_F1R2), strand_input(r.raw_reads_F2R1)], key=["2+ reads", "1 read", "absent"].index
        )
        if a == "absent":
            return "no raw reads found"
        if b == "absent":
            return f"one strand: {a}"
        return f"both strands: {a} + {b}"

    corder = ["duplex", "simplex", "no consensus"]
    rorder = [
        "both strands: 2+ reads + 2+ reads",
        "both strands: 2+ reads + 1 read",
        "both strands: 1 read + 1 read",
        "one strand: 2+ reads",
        "one strand: 1 read",
        "no raw reads found",
    ]
    mol["consensus class"] = pd.Categorical(mol.apply(cons_class, axis=1), corder)
    mol["raw input"] = pd.Categorical(mol.apply(raw_input, axis=1), rorder)
    mol["consensus pattern"] = mol["pattern"].str.replace(r"x\d+", "", regex=True)
    withc = mol[mol["consensus class"] != "no consensus"]
    simplex = mol[mol["consensus class"] == "simplex"]
    duplex = mol[mol["consensus class"] == "duplex"]

    def pct_of(d, m):
        return f"{100 * m.sum() / max(1, len(d)):.1f}%"

    s = [
        f'<section id="s{n1}"><h2>{n1}. Representations of a molecule</h2>',
        '<div class="note"><b>Counting unit: reads.</b> Every count in this report is in reads, raw or consensus '
        "(a read pair = 2 reads, R1 and R2); pairs are named only where two reads are compared.<br>"
        "<b>Terms.</b> A <b>molecule</b> is one original DNA fragment (CS tag). It has two "
        "<b>strands</b> (po tag F1R2 / F2R1); each strand is sequenced as raw read pairs, i.e. forward and reverse "
        "raw reads (PCR copies give several of each). The consensus tool fuses the forward raw reads of a strand "
        "into a forward consensus read and the reverse ones into a reverse consensus read. So "
        "a molecule has four possible <b>representations</b> (F1R2 or F2R1 &times; forward or reverse read).<br>"
        f"<b>Classes</b> (from the consensus output, as in sections {n2}-{n4}): <b>duplex</b> = consensus reads "
        "on both "
        "strands, expected 4 representations; <b>simplex</b> = consensus reads on one strand only, expected 2. "
        "Each representation is counted once, even if several consensus reads have it. A consensus read needs "
        "2+ raw reads of the strand in its orientation; a lone raw read (e.g. both reads of a strand with a single "
        "raw pair) is passed through unchanged. The tool writes passed-through reads to the singletons BAM, not "
        "the consensus CRAM; some pipeline versions add some of them back (e.g. duplex singletons). They have no "
        "rn tag and are left out of all sections of this report.<br>"
        "<b>Family size</b> = raw reads of the molecule: the sum of nf + nr over all its consensus reads (+1 per "
        "passed-through read), used for every by-family breakdown, for raw and consensus reads alike. Bins: "
        + ", ".join(FAM_BINS)
        + " (1 = only one raw read of a molecule without consensus reads was seen, e.g. its mate is unmapped)"
        + ". A molecule is analysed when any of its consensus reads (or, without consensus reads, any raw read) "
        "overlaps a region; it is counted once.</div>",
        '<div class="kpis">',
        kpi(f"{len(withc):,}", "molecules with consensus reads"),
        kpi(f"{100 * len(duplex) / max(1, len(withc)):.1f}%", "of them duplex"),
        kpi(pct_of(simplex, simplex.cons_slots == 2), "simplex molecules with both representations"),
        kpi(pct_of(duplex, duplex.cons_slots == 4), "duplex molecules with all 4 representations"),
        kpi(
            f"{100 * an.pairing['same name'] / max(1, sum(an.pairing.values())):.1f}%",
            "consensus pairs whose mates have the same name",
        ),
        kpi(f"{an.passed_through:,}", "passed-through raw reads inside the consensus CRAM (excluded)"),
        "</div>",
    ]
    tab = pd.crosstab(withc["consensus class"], withc["cons_slots"]).reindex(index=["duplex", "simplex"], fill_value=0)
    # 0 representations: consensus reads without an F1R2 / F2R1 orientation
    tab = tab.reindex(columns=[0, 1, 2, 3, 4], fill_value=0)
    if not tab[0].any():
        tab = tab.drop(columns=0)
    tab.columns = [
        "0 (unknown orientation)" if c == 0 else f"{c} representation{'s' if c > 1 else ''}" for c in tab.columns
    ]
    pct = tab.div(tab.sum(axis=1).replace(0, 1), axis=0) * 100
    fig = go.Figure()
    for c in pct.columns:
        fig.add_bar(
            name=c,
            y=list(pct.index),
            x=pct[c],
            orientation="h",
            text=[f"{v:.1f}%" if v >= 3 else "" for v in pct[c]],
            textposition="inside",
            customdata=tab[c],
            hovertemplate="%{y}<br>" + c + ": %{x:.2f}% (%{customdata:,})<extra></extra>",
        )
    fig.update_layout(
        barmode="stack",
        title="Representations per molecule (expected: duplex 4, simplex 2)",
        xaxis_title="% of molecules",
        height=280,
        yaxis={"autorange": "reversed"},
    )
    s.append(fig_html(fig))
    t = tab.copy()
    t.insert(0, "molecules", tab.sum(axis=1))
    t.insert(1, "expected", [4, 2])
    s.append("<h3>Molecules by number of representations</h3>" + table_html(t.rename_axis("class").reset_index()))
    pat = (
        withc.groupby(["consensus class", "consensus pattern"], observed=True).size().rename("molecules").reset_index()
    )
    pat["% of class"] = 100 * pat.molecules / pat.groupby("consensus class", observed=True).molecules.transform("sum")
    pat = (
        pat.sort_values(["consensus class", "molecules"], ascending=[True, False])
        .groupby("consensus class", observed=True)
        .head(6)
    )
    s.append(
        "<details><summary>Most common representation patterns per class (strand-orientation)"
        "</summary>" + table_html(pat) + "</details>"
    )

    # why: raw input vs consensus class
    s.append(
        "<h3>Why a molecule is simplex, duplex or has no consensus: raw input vs consensus class</h3>"
        '<div class="note">Raw reads per strand in the raw BAM (mark_duplicates_mi_bam), in the strand\'s '
        "orientation (forward or reverse) with the most reads: <b>1 read</b> = nothing to fuse (e.g. a strand "
        "with one raw pair: 1 forward + 1 reverse read), <b>2+ reads</b> = a consensus read is possible. For "
        'example "both strands: 2+ reads + 1 read" is a molecule seen on both strands, but one strand cannot be '
        "fused, so it can only become simplex. Molecules with 1 read per strand orientation everywhere are the "
        "singletons. <b>No consensus</b> although a strand has 2+ reads means the consensus tool split "
        "them into single-read clusters (flow-space distance to the original read above "
        "--error-rate-threshold, 0.2 by default), so all of them were passed through. <b>No raw reads found</b>: "
        "the raw reads of the consensus molecule are not aligned within the analysed window.</div>"
    )
    why = pd.crosstab(mol["raw input"], mol["consensus class"]).reindex(columns=corder, fill_value=0)
    why.columns.name = None
    whyp = why.div(why.sum(axis=1), axis=0) * 100
    w = why.copy()
    w.insert(0, "molecules", why.sum(axis=1))
    for c in corder:
        w[f"{c} %"] = whyp[c]
    s.append(table_html(w.reset_index()))
    fig = go.Figure()
    colors = {"duplex": "#00cc96", "simplex": "#636efa", "no consensus": "#bbbbbb"}
    for c in corder:
        fig.add_bar(
            name=c,
            y=list(whyp.index),
            x=whyp[c],
            orientation="h",
            marker_color=colors[c],
            text=[f"{v:.1f}%" if v >= 3 else "" for v in whyp[c]],
            textposition="inside",
            customdata=why[c],
            hovertemplate="%{y}<br>" + c + ": %{x:.2f}% (%{customdata:,})<extra></extra>",
        )
    fig.update_layout(
        barmode="stack",
        title="Consensus class by raw input",
        xaxis_title="% of molecules",
        height=380,
        yaxis={"autorange": "reversed"},
    )
    s.append(fig_html(fig))

    # per strand
    def nrep(st):
        return mol["consensus pattern"].str.split().map(lambda v: sum(1 for x in v if x.startswith(st)))

    strands = pd.concat(
        [
            pd.DataFrame({"reads": mol.raw_reads_F1R2, "orientations": nrep("F1R2")}),
            pd.DataFrame({"reads": mol.raw_reads_F2R1, "orientations": nrep("F2R1")}),
        ]
    )
    strands = strands[strands.reads > 0]
    strands["reads"] = strands.reads.clip(upper=10)
    st = pd.crosstab(strands.reads, strands.orientations).reindex(columns=[0, 1, 2], fill_value=0)
    stp = st.div(st.sum(axis=1), axis=0) * 100
    fig = go.Figure(
        go.Heatmap(
            z=stp.values,
            x=[str(c) for c in stp.columns],
            y=[f"{i}{'+' if i == 10 else ''}" for i in stp.index],
            colorscale="Blues",
            text=[[f"{v:.1f}%" for v in row] for row in stp.to_numpy()],
            texttemplate="%{text}",
            customdata=st.values,
            hovertemplate="raw reads %{y}, orientations %{x}: %{z:.2f}% (%{customdata:,})<extra></extra>",
        )
    )
    fig.update_layout(
        title="Per strand: raw reads vs representations (expected: 1 read → 0, 2+ reads → 1-2)",
        xaxis_title="representations (F / R) of the strand",
        yaxis_title="raw reads (orientation with the most)",
        height=460,
        width=700,
    )
    s.append(fig_html(fig))
    s.append("</section>")
    parts.append("\n".join(s))

    # -------- 2. error rates
    cons = reads[reads.source == "consensus"]
    allr = rate_table(reads, ["source"])
    s = [
        f'<section id="s{n2}"><h2>{n2}. Mismatch and indel rates vs the reference</h2>',
        '<div class="note">Error rates are per aligned base, as a percentage and as Phred '
        "Q = &minus;10&middot;log<sub>10</sub>(rate) (Q30 = 1 error in 1,000 bases). "
        "Soft-clipped bases are not counted as errors; their rate is reported separately "
        f"(the aligner clips errors near read ends). Germline variants are masked: "
        f"{an.masked['known site']:,} events at known sites"
        f"{' (' + html.escape(args.known_sites) + ')' if args.known_sites else ''} "
        f"and {an.masked['recurrent']:,} events seen in {args.min_molecules}+ molecules and in "
        f"{100 * args.min_vaf:.0f}%+ of the molecules covering them. Raw reads: a {100 * args.raw_sample:.1f}% "
        "sample of the raw reads (both reads of a pair together).</div>",
    ]
    c = allr[allr.source == "consensus"].iloc[0]
    rr = allr[allr.source == "raw"]
    s.append(
        '<div class="kpis">'
        + kpi(rate_kpi(c["mismatches"], c["aligned bases"]), "consensus mismatch rate")
        + kpi(rate_kpi(c["indels"], c["aligned bases"]), "consensus indel rate")
        + (
            kpi(rate_kpi(rr.iloc[0]["mismatches"], rr.iloc[0]["aligned bases"]), "raw mismatch rate")
            + kpi(rate_kpi(rr.iloc[0]["indels"], rr.iloc[0]["aligned bases"]), "raw indel rate")
            if len(rr)
            else ""
        )
        + kpi("{:.2f}%".format(c["3' soft-clip %"]), "consensus bases soft-clipped at the 3' end")
        + "</div>"
    )
    s.append(table_html(allr))
    s.append("<h3>By molecule class and read orientation</h3>" + table_html(rate_table(cons, ["class", "orientation"])))
    fam = rate_table(cons, ["family"])
    fam["family"] = pd.Categorical(fam["family"], FAM_BINS)
    fam = fam.sort_values("family")
    s.append("<h3>By family size (raw reads of the molecule)</h3>" + table_html(fam))
    fig = make_subplots(rows=1, cols=2, subplot_titles=("mismatch Phred Q", "indel Phred Q"))
    for cls, color in (("simplex", "#636efa"), ("duplex", "#00cc96")):
        t = rate_table(cons[cons["class"] == cls], ["family"])
        t["family"] = pd.Categorical(t["family"], FAM_BINS)
        t = t.sort_values("family")
        fig.add_scatter(
            x=t.family.astype(str),
            y=t["mismatch Q"],
            name=cls,
            mode="lines+markers",
            row=1,
            col=1,
            legendgroup=cls,
            line_color=color,
        )
        fig.add_scatter(
            x=t.family.astype(str),
            y=t["indel Q"],
            name=cls,
            mode="lines+markers",
            row=1,
            col=2,
            legendgroup=cls,
            showlegend=False,
            line_color=color,
        )
    fig.update_xaxes(title="family size (raw reads of the molecule)")
    fig.update_yaxes(title="Phred Q (higher = fewer errors)", col=1)
    fig.update_layout(title="Error rate by family size (Phred Q = -10 log10 rate)", height=400)
    s.append(fig_html(fig))

    fig = make_subplots(rows=1, cols=3, subplot_titles=("mismatch Phred Q", "insertion Phred Q", "deletion Phred Q"))
    x = np.arange(N_POS_BINS) * POS_BIN
    colors = {
        ("consensus", "F"): "#1f77b4",
        ("consensus", "R"): "#d62728",
        ("raw", "F"): "#9ecae1",
        ("raw", "R"): "#fcae91",
    }
    for key, prof in sorted(an.profiles.items()):
        ok = prof.aligned > 200
        for col, arr in enumerate((prof.mism, prof.ins, prof.dels), 1):
            fig.add_scatter(
                x=x[ok],
                y=phred(arr[ok] / prof.aligned[ok]),
                name=f"{key[0]} {key[1]}",
                line={"color": colors.get(key)},
                legendgroup=str(key),
                showlegend=col == 1,
                row=1,
                col=col,
            )
    fig.update_xaxes(title="distance from the 5' end (bases)")
    fig.update_yaxes(title="Phred Q (higher = fewer errors)", col=1)
    fig.update_layout(title="Error rate along the read (5' → 3', Phred Q; gaps = no errors)", height=420)
    s.append(fig_html(fig))

    s.append(calibration_html(an, args))
    if an.spectrum:
        sp = pd.Series(an.spectrum).sort_index()
        fig = go.Figure(go.Bar(x=sp.index, y=sp.values))
        fig.update_layout(title="Consensus substitutions (read orientation)", height=350, width=650)
        s.append(fig_html(fig))
    s.append("</section>")
    parts.append("\n".join(s))

    # -------- 3. mates
    s = [
        f'<section id="s{n3}"><h2>{n3}. Disagreement between mates</h2>',
        '<div class="note">The forward and reverse consensus reads of a strand family (or a raw read pair) '
        "read the same sequence where they overlap. Disagreements are counted over the overlap, without its "
        "5 outermost bases; indels match if they have the same type and length within 3 bases.</div>",
    ]
    mt = disc_table(an.mate_rows, ["class"])
    s.append(table_html(mt))
    mf = disc_table([r for r in an.mate_rows if r["class"] != "raw"], ["family"])
    if not mf.empty:
        mf["family"] = pd.Categorical(mf["family"], FAM_BINS)
        s.append("<h3>Consensus mates by family size</h3>" + table_html(mf.sort_values("family")))
    if an.disc_examples["mate"]:
        s.append(
            "<details><summary>Examples of disagreements between consensus mates</summary>"
            + table_html(pd.DataFrame(an.disc_examples["mate"][:100]))
            + "</details>"
        )
    s.append("</section>")
    parts.append("\n".join(s))

    # -------- 4. duplex
    s = [
        f'<section id="s{n4}"><h2>{n4}. Disagreement between duplex reads</h2>',
        '<div class="note">Consensus reads with the same orientation on the reference from the two strands of '
        "a duplex molecule (F1R2-F vs F2R1-F, and F1R2-R vs F2R1-R). They come from independent original "
        "strands, so disagreements are errors of one of the strand families (or a strand-specific "
        "damage).</div>",
    ]
    s.append(table_html(disc_table(an.duplex_rows, ["orientation"])))
    by_fam = disc_table(an.duplex_rows, ["family"])
    if not by_fam.empty:
        by_fam["family"] = pd.Categorical(by_fam["family"], FAM_BINS)
        s.append("<h3>By family size</h3>" + table_html(by_fam.sort_values("family")))
    if an.disc_examples["duplex"]:
        s.append(
            "<details><summary>Examples of disagreements between duplex reads</summary>"
            + table_html(pd.DataFrame(an.disc_examples["duplex"][:100]))
            + "</details>"
        )
    s.append("</section>")
    parts.append("\n".join(s))

    # -------- 5. events not in the raw reads
    s = [
        f'<section id="s{n5}"><h2>{n5}. Consensus errors that are not in the raw reads</h2>',
        '<div class="note">Every (non-germline) mismatch and indel of a consensus read is checked against the '
        "raw reads listed in its rn tag. A raw read carries an indel if it has an indel of the same type and "
        "length within 5 bases.</div>",
    ]
    if not events.empty:
        cats = [
            "in half or more of raw reads",
            "in a minority of raw reads",
            "in no raw read",
            "not covered by raw reads",
            "raw reads not found",
        ]
        ct = pd.crosstab(events["type"], pd.Categorical(events["category"], cats), dropna=False)
        ct["total"] = ct.sum(axis=1)
        s.append(table_html(ct.reset_index()))
        nr = events[events.category == "in no raw read"]
        s.append(
            '<div class="kpis">'
            + kpi(f"{len(nr):,}", "consensus errors in no raw read")
            + kpi(f"{100 * len(nr) / len(events):.1f}%", "of all consensus errors")
            + kpi(rate_kpi(len(nr), cons.aligned.sum()), "rate per consensus base")
            + kpi(
                f"{100 * (nr.three_prime < 10).mean():.0f}%" if len(nr) else "-",
                "of them within 10 bases of the 3' end",
            )
            + "</div>"
        )
        fig = go.Figure()
        for cat in ("in no raw read", "in a minority of raw reads", "in half or more of raw reads"):
            sub = events[events.category == cat]
            fig.add_histogram(
                x=sub.three_prime.clip(upper=200), name=cat, xbins={"start": 0, "end": 201, "size": 5}, opacity=0.75
            )
        fig.update_layout(
            barmode="overlay",
            title="Distance of consensus errors from the 3' end",
            xaxis_title="bases from the 3' end (200+ = 200)",
            yaxis_title="events",
            height=380,
        )
        s.append(fig_html(fig))
        by = nr.groupby(["type", "orientation", "class"]).size().rename("events").reset_index()
        s.append(
            "<details><summary>Errors in no raw read, by type, orientation and class</summary>"
            + table_html(by)
            + "</details>"
        )
        exs = an.examples["in no raw read"]
        s.append(
            f"<h3>Examples ({min(len(exs), args.max_examples)} of {len(nr):,})</h3>"
            '<div class="note">Columns are reference positions; <span class="mm">X</span> = mismatch, '
            '<span class="del">-</span> = deletion, <span class="ins">acg</span> = inserted bases (* = gap), '
            '<span class="clip">acg</span> = soft-clipped bases; the event is highlighted, hover a base for '
            "its quality. Raw reads: F = forward, R = reverse.</div>"
        )
        ex = select_examples(exs, args.max_examples)
        for e in ex:
            s.append(render_example(*e))
    s.append("</section>")
    parts.append("\n".join(s))

    ctab, ccurve, _ = calib_tables(an)
    summary = {
        "regions": len(args.regions),
        "molecules": len(mol),
        "molecules_with_consensus": len(withc),
        "duplex_molecules": len(duplex),
        "simplex_molecules": len(simplex),
        "duplex_avg_family_size": float(duplex.family.mean()) if len(duplex) else None,
        "simplex_avg_family_size": float(simplex.family.mean()) if len(simplex) else None,
        "consensus_reads": int((reads["source"] == "consensus").sum()) if not reads.empty else 0,
        "passed_through_raw_reads": an.passed_through,
        "simplex_with_2_representations_pct": float(100 * (simplex.cons_slots == 2).mean()) if len(simplex) else None,
        "duplex_with_4_representations_pct": float(100 * (duplex.cons_slots == 4).mean()) if len(duplex) else None,
        "error_rates": allr.to_dict(orient="records"),
        "mates": disc_table(an.mate_rows, ["class"]).to_dict(orient="records"),
        "duplex": disc_table(an.duplex_rows, ["orientation"]).to_dict(orient="records"),
        "events": events.groupby(["type", "category"]).size().rename("n").reset_index().to_dict(orient="records")
        if not events.empty
        else [],
        "hmer_calibration": ctab.to_dict(orient="records"),
        "hmer_calibration_bins": ccurve.to_dict(orient="records"),
    }
    return parts, summary


def json_safe(obj):
    """[obj] with numpy scalars made native and NaN / infinity made None, for strict JSON (allow_nan=False)."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(json_safe(obj), f, indent=1, default=str, allow_nan=False)


def regions_label(regions):
    return ", ".join(regions[:5]) + (f" ... ({len(regions)} regions)" if len(regions) > 5 else "")


def page_html(title, subtitle_html, nav, sections):
    """Self-contained HTML page: header, navigation bar ([(anchor, label)]) and sections."""
    links = "".join(f'<a href="#{a}">{html.escape(label)}</a>' for a, label in nav)
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"<style>{CSS}</style><script>document.documentElement.classList.add('js')</script>"
        f"<script>{plotly.offline.get_plotlyjs()}</script></head><body>"
        f"<header><h1>{html.escape(title)}</h1><div>{subtitle_html}</div></header>"
        f"<nav>{links}</nav><main>" + "\n".join(sections) + "</main></body></html>"
    )


def build_report(an, args, out):
    """Stand-alone QC report (sections 1-5) and its JSON summary."""
    parts, summary = qc_sections(an, args)
    sub = (
        f"regions: {html.escape(regions_label(args.regions))} &nbsp;|&nbsp; consensus: "
        f"{html.escape(args.consensus)}<br>raw: {html.escape(args.raw)} &nbsp;|&nbsp; generated "
        f"{datetime.datetime.now():%Y-%m-%d %H:%M}"
    )
    with open(out, "w") as f:
        f.write(page_html(f"Consensus QC \u2014 {args.sample or ''}", sub, QC_NAV, parts))
    write_json(summary, out.rsplit(".", 1)[0] + ".json")


def calibration_html(an, args):
    """Section 2 figure: reported vs measured hmer quality by family size, raw reads | consensus, with the
    distribution of the reported quality on top."""
    ctab, ccurve, chist = calib_tables(an)
    if ctab.empty:
        if not args.truth_vcf:
            return ""
        return (
            '<div class="note">No hmer calibration: no hmer of the analysed regions qualifies for it with this '
            "truth set (check that the truth VCF, --hcr and --targets cover the regions).</div>"
        )
    if args.truth_vcf:
        mask_note = (
            f"Only hmers whose reference span (plus one base on each side) is inside "
            f"{'the targets and ' if args.targets else ''}"
            f"{'the truth high-confidence regions and ' if args.hcr else ''}"
            f"more than {args.truth_pad} bases from a truth variant are counted, and every indel there is an "
            "error (recurrent errors are not masked)."
        )
    else:
        mask_note = (
            "Germline indels are masked as above (known sites and recurrent events), which also masks "
            "recurrent errors; pass --truth-vcf / --hcr / --targets for a truth-based measurement."
        )
    srcs = [x for x in ("raw", "consensus") if (ctab.source == x).any()]
    titles = {"raw": "raw reads", "consensus": "consensus"}
    # axes reach the highest reported / measured Q shown (at least Q62)
    qmax = float(np.nanmax([62, *ccurve["reported Q"], *ccurve["measured Q"], *(chist.hi if len(chist) else [])])) + 3
    fig = make_subplots(
        rows=2,
        cols=len(srcs),
        subplot_titles=[titles[x] for x in srcs],
        row_heights=[0.25, 0.75],
        vertical_spacing=0.04,
        horizontal_spacing=0.05,
    )
    shown = set()
    for col, src in enumerate(srcs, 1):
        for i, fb in enumerate(CALIB_FAM_BINS):
            color = CALIB_FAM_COLORS[i]
            hh = chist[(chist.source == src) & (chist.family == fb)]
            if hh.empty or hh.hmers.sum() < 1000:
                continue
            fig.add_scatter(
                x=hh.lo.tolist() + [hh.hi.iloc[-1]],
                y=(100 * hh.fraction).tolist() + [100 * hh.fraction.iloc[-1]],
                mode="lines",
                line_shape="hv",
                line={"color": color, "width": 1.5},
                legendgroup=fb,
                showlegend=False,
                customdata=hh.hmers.tolist() + [hh.hmers.iloc[-1]],
                hovertemplate="Q%{x}+: %{y:.1f}% of hmers (%{customdata:,})<extra>family " + fb + "</extra>",
                row=1,
                col=col,
            )
            t = ccurve[(ccurve.source == src) & (ccurve.family == fb)]
            if t.empty:
                continue
            fig.add_scatter(
                x=t["reported Q"],
                y=t["measured Q"],
                mode="lines+markers",
                name=f"family {fb}",
                legendgroup=fb,
                showlegend=fb not in shown,
                line={"color": color},
                marker={
                    "size": 5 + 30 * np.sqrt(t.share),
                    "color": color,
                    "symbol": ["circle-open" if e == 0 else "circle" for e in t.errors],
                    "line": {"color": color, "width": 2},
                },
                text=[
                    f"{100 * r.share:.1f}% of hmers, {r.errors:,} indels / {r.hmers:,}"
                    + (" (no errors: lower bound)" if r.errors == 0 else "")
                    for r in t.itertuples()
                ],
                hovertemplate="reported Q%{x:.1f} &rarr; measured Q%{y:.1f}<br>%{text}<extra>family " + fb + "</extra>",
                row=2,
                col=col,
            )
            shown.add(fb)
        fig.add_scatter(
            x=[0, qmax],
            y=[0, qmax],
            mode="lines",
            line={"dash": "dot", "color": "gray"},
            showlegend=False,
            hoverinfo="skip",
            row=2,
            col=col,
        )
        fig.update_xaxes(range=[0, qmax], title_text="reported Q (min over hmer)", row=2, col=col)
        fig.update_xaxes(range=[0, qmax], showticklabels=False, row=1, col=col)
        fig.update_yaxes(range=[0, 100], row=1, col=col)
        fig.update_yaxes(range=[0, qmax], row=2, col=col)
    fig.update_yaxes(title_text="% of hmers", row=1, col=1)
    fig.update_yaxes(title_text="measured Q (indel errors per hmer)", row=2, col=1)
    fig.update_layout(
        title="Hmer indel calibration by family size (marker size = share of hmers; open = no errors, lower bound)",
        title_font_size=13,
        template="plotly_white",
        width=500 * len(srcs),
        height=800,
    )
    note = (
        '<div class="note">Ultima base qualities describe the hmer length. The reported quality of an hmer is the '
        "minimum base quality over the hmer; an error is an insertion (charged to the hmer of the inserted base) or "
        "a deletion (charged to the neighbouring hmer of the deleted base). Reported Q of a bin or family = "
        "&minus;10&middot;log10(mean reported error probability of its hmers); measured Q = "
        "&minus;10&middot;log10(max(errors, 0.5) / hmers) in reported-Q bins "
        f"{', '.join(f'{a}-{b - 1}' for a, b in zip(CALIB_Q_EDGES[:-1], CALIB_Q_EDGES[1:], strict=True))}; "
        "a bin is shown if it has at least 1,000 hmers and 0.5% of the family's hmers. Family = raw reads of the "
        "molecule (sum of nf + nr over its consensus reads), for raw and consensus reads alike. Raw reads are the "
        f"{100 * args.raw_sample:g}% sample. {mask_note}</div>"
    )
    fmt = {
        "hmers": lambda v: f"{v:,}",
        "errors": lambda v: f"{v:,}",
        "reported Q": lambda v: f"{v:.1f}",
        "measured Q": lambda v: "" if pd.isna(v) else f"{v:.1f}",
        "share": lambda v: f"{100 * v:.1f}%",
    }
    return (
        note
        + fig_html(fig)
        + "<details><summary>Hmer calibration by family</summary>"
        + table_html(ctab, fmt=fmt)
        + "</details><details><summary>Calibration bins</summary>"
        + table_html(ccurve, fmt=fmt)
        + "</details>"
    )


def calib_tables(an, min_hmers=1000, min_share=0.005):
    """Per source x family: hmers, errors, reported / measured quality; the binned calibration curve
    (CALIB_Q_EDGES bins with >= min_hmers hmers and >= min_share of the family's hmers; a bin without
    errors is measured as 0.5 errors, a lower bound); and the 3-Q histogram of the reported quality."""
    rows, curve, hist = [], [], []
    q = np.arange(100)
    edges = CALIB_Q_EDGES
    for src in ("raw", "consensus"):
        cal = an.calib[src]
        for fb in CALIB_FAM_BINS:
            h, e = cal.hmers.get(fb), cal.errors.get(fb, np.zeros(100, np.int64))
            if h is None or h.sum() == 0:
                continue
            rows.append(
                {
                    "source": src,
                    "family": fb,
                    "hmers": int(h.sum()),
                    "errors": int(e.sum()),
                    "reported Q": phred((h * 10 ** (-q / 10)).sum() / h.sum()),
                    "measured Q": phred(e.sum() / h.sum()),
                }
            )
            nz = np.flatnonzero(h)
            for a in range(0, nz[-1] + 1, 3):
                hist.append(
                    {
                        "source": src,
                        "family": fb,
                        "lo": a,
                        "hi": a + 3,
                        "hmers": int(h[a : a + 3].sum()),
                        "fraction": h[a : a + 3].sum() / h.sum(),
                    }
                )
            for a, b in zip(edges[:-1], edges[1:], strict=True):
                hh, ee = h[a:b], e[a:b]
                if hh.sum() >= min_hmers and hh.sum() >= min_share * h.sum():
                    curve.append(
                        {
                            "source": src,
                            "family": fb,
                            "Q bin": f"{a}-{b - 1}",
                            "reported Q": phred((hh * 10 ** (-q[a:b] / 10)).sum() / hh.sum()),
                            "measured Q": phred(max(ee.sum(), 0.5) / hh.sum()),
                            "hmers": int(hh.sum()),
                            "errors": int(ee.sum()),
                            "share": hh.sum() / h.sum(),
                        }
                    )
    cols = ["source", "family", "Q bin", "reported Q", "measured Q", "hmers", "errors", "share"]
    return pd.DataFrame(rows), pd.DataFrame(curve, columns=cols), pd.DataFrame(hist)


def select_examples(examples, n):
    by_type = collections.defaultdict(list)
    for e in examples:
        by_type[e[0]["type"]].append(e)
    for v in by_type.values():
        v.sort(key=lambda e: (-e[0]["covering"], e[0]["locus"]))
    out = []
    while len(out) < n and any(by_type.values()):
        for t in ("mismatch", "insertion", "deletion"):
            if by_type.get(t) and len(out) < n:
                out.append(by_type[t].pop(0))
    return out


def add_qc_arguments(p, *, standalone=True):
    """QC options. Stand-alone, --consensus / --raw / --reference / --regions are required; inside
    consensus_report the consensus CRAM and reference are shared and --raw switches the QC on."""
    if standalone:
        p.add_argument("--consensus", required=True)
        p.add_argument("--consensus-index")
        p.add_argument("--reference", required=True)
    p.add_argument("--raw", required=standalone, help="CS-marked raw BAM (mark_duplicates_mi_bam/*.dups.umi.bam)")
    p.add_argument("--raw-index")
    p.add_argument(
        "--regions" if standalone else "--qc-regions",
        dest="regions",
        nargs="+",
        required=standalone,
        help="regions (chr:start-end) and / or BED files",
    )
    p.add_argument(
        "--contigs" if standalone else "--qc-contigs",
        dest="contigs",
        nargs="+",
        help="use only the intervals of these contigs from BED regions",
    )
    p.add_argument("--known-sites", help="bgzipped, indexed VCF of known variants to mask")
    p.add_argument("--truth-vcf", help="indexed truth VCF of the sample (e.g. GIAB HG002), for the calibration")
    p.add_argument("--hcr", help="BED of the truth high-confidence regions, for the calibration")
    if standalone:
        p.add_argument("--targets", help="BED of the panel targets, for the calibration")
    p.add_argument("--truth-pad", type=int, default=10, help="bases excluded around each truth variant")
    p.add_argument("--min-molecules", type=int, default=2)
    p.add_argument("--min-vaf", type=float, default=0.2)
    p.add_argument("--raw-sample", type=float, default=0.05, help="fraction of raw read pairs for the baseline")
    p.add_argument("--margin", type=int, default=2000)
    p.add_argument(
        "--pair-orientation-tag",
        default="po",
        help="tag with the pair orientation (F1R2/F2R1); without it on a read, the orientation comes from its flags",
    )
    p.add_argument("--max-examples", type=int, default=40)


def run_analysis(args):
    """Expand args.regions and analyse them; returns the Analysis."""
    args.regions = expand_regions(args.regions, set(args.contigs) if args.contigs else None)
    if not args.regions:
        raise ValueError("no regions to analyse (check the regions / contigs)")
    cons = open_alignments(args.consensus, args.consensus_index, args.reference)
    raw = open_alignments(args.raw, args.raw_index, args.reference)
    fasta = pysam.FastaFile(args.reference)
    known = set(cons.references) & set(raw.references) & set(fasta.references)
    missing = [r for r in args.regions if r.rsplit(":", 1)[0] not in known]
    if missing:
        print(f"skipping {len(missing)} region(s) on contigs missing from the inputs: {missing[:5]}", file=sys.stderr)
        args.regions = [r for r in args.regions if r not in missing]
    if not args.regions:
        raise ValueError("no regions on contigs of the alignments and the reference")
    an = Analysis(args)
    for region in args.regions:
        an.run_region(cons, raw, fasta, region)
    return an


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_qc_arguments(p)
    p.add_argument("--sample")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not args.sample:
        args.sample = args.consensus.rsplit("/", 1)[-1].split(".")[0]
    try:
        an = run_analysis(args)
    except ValueError as e:
        p.error(str(e))
    build_report(an, args, args.out)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
