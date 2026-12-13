"""Per-sample library metrics and the assembly support quality.

The annotation needs the read lengths and, for paired-end libraries, the insert size distribution: concordant pairs
give the REFPAIR reference support and the allele fraction leaves REFPAIR out for events shorter than the fragments.
The chimeric and improper pair rates feed the pipeline's read quality gate.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import pysam
from ugbio_sv.geometry import end_clip, start_clip
from ugbio_sv.pairs import record_fragment_size

HQ_MAPQ = 20  # Picard AlignmentSummaryMetricsCollector MAPPING_QUALITY_THRESHOLD
CHIMERA_MAX_INSERT = 100000  # Picard ChimeraUtil.DEFAULT_INSERT_SIZE_LIMIT
# SAM flags
_PAIRED, _PROPER_PAIR, _UNMAPPED, _MATE_UNMAPPED, _READ1 = 0x1, 0x2, 0x4, 0x8, 0x40
_SECONDARY, _QCFAIL, _DUPLICATE, _SUPPLEMENTARY = 0x100, 0x200, 0x400, 0x800


@dataclass
class LibraryMetrics:
    """Counts collected from a sample of reads."""

    # CollectIdsvMetrics
    reads: int = 0
    max_read_length: int = 0
    max_read_mapped_length: int = 0
    read_pairs: int = 0
    min_proper_pair_fragment_length: int | None = None
    max_proper_pair_fragment_length: int | None = None
    # CollectInsertSizeMetrics (FR orientation, trimmed to median + 10 MAD by finalise)
    insert_sizes: dict[int, int] = field(default_factory=dict)
    insert_sizes_trimmed: bool = False
    # CollectAlignmentSummaryMetrics (PCT_CHIMERAS, PCT_PF_READS_IMPROPER_PAIRS) for the QC gate
    pf_reads_aligned: int = 0
    pf_reads_improper_pairs: int = 0
    chimeras: int = 0
    chimeras_denominator: int = 0

    @property
    def pct_chimeras(self) -> float:
        return self.chimeras / self.chimeras_denominator if self.chimeras_denominator else 0.0

    @property
    def pct_improper_pairs(self) -> float:
        return self.pf_reads_improper_pairs / self.pf_reads_aligned if self.pf_reads_aligned else 0.0

    # ------------------------------------------------------------------ collection
    def add_read(self, read: pysam.AlignedSegment) -> None:
        """Accumulate one record with the semantics of the GRIDSS / Picard metric collectors."""
        flag = read.flag
        primary = not flag & (_SECONDARY | _SUPPLEMENTARY)
        unmapped = flag & _UNMAPPED
        if primary and not flag & _QCFAIL and not unmapped:
            self._add_alignment_summary(read, flag)
        if flag & _DUPLICATE:
            return
        # CollectIdsvMetrics
        self.max_read_length = max(self.max_read_length, read.query_length or 0)
        if not unmapped:
            cigar = read.cigartuples
            if cigar:
                span = read.reference_end - read.reference_start + start_clip(cigar) + end_clip(cigar)
                self.max_read_mapped_length = max(self.max_read_mapped_length, span)
        if not primary:
            return
        self.reads += 1
        if flag & _PAIRED:
            self._add_pair(read, flag)

    def _add_pair(self, read: pysam.AlignedSegment, flag: int) -> None:
        """CollectIdsvMetrics pair fields and the CollectInsertSizeMetrics histogram, for a primary paired record."""
        if flag & _PROPER_PAIR:
            fs = abs(record_fragment_size(read))
            if self.max_proper_pair_fragment_length is None or fs > self.max_proper_pair_fragment_length:
                self.max_proper_pair_fragment_length = fs
            if self.min_proper_pair_fragment_length is None or fs < self.min_proper_pair_fragment_length:
                self.min_proper_pair_fragment_length = fs
        if flag & _READ1:
            self.read_pairs += 1
        elif not flag & (_UNMAPPED | _MATE_UNMAPPED) and read.template_length != 0 and _pair_orientation_fr(read):
            # CollectInsertSizeMetrics uses the second of pair; GRIDSS uses the FR histogram
            size = abs(read.template_length)
            self.insert_sizes[size] = self.insert_sizes.get(size, 0) + 1

    def _add_alignment_summary(self, read: pysam.AlignedSegment, flag: int) -> None:
        """CollectAlignmentSummaryMetrics, for a mapped primary PF record."""
        self.pf_reads_aligned += 1
        paired = flag & _PAIRED
        if paired and not flag & _PROPER_PAIR:
            self.pf_reads_improper_pairs += 1
        if paired and not flag & _MATE_UNMAPPED:
            try:
                mate_mq = read.get_tag("MQ")
            except KeyError:
                mate_mq = None
            if mate_mq is None or (mate_mq >= HQ_MAPQ and read.mapping_quality >= HQ_MAPQ):
                self.chimeras_denominator += 1
                if (
                    abs(read.template_length) > CHIMERA_MAX_INSERT
                    or read.reference_id != read.next_reference_id
                    or not _pair_orientation_fr(read)
                    or read.has_tag("SA")
                ):
                    self.chimeras += 1
        elif read.mapping_quality >= HQ_MAPQ:
            self.chimeras_denominator += 1
            if read.has_tag("SA"):
                self.chimeras += 1

    def merge(self, other: LibraryMetrics) -> None:
        """Add the counts of ``other`` (e.g. metrics collected in parallel over disjoint regions)."""
        for key in (
            "reads",
            "read_pairs",
            "pf_reads_aligned",
            "pf_reads_improper_pairs",
            "chimeras",
            "chimeras_denominator",
        ):
            setattr(self, key, getattr(self, key) + getattr(other, key))
        self.max_read_length = max(self.max_read_length, other.max_read_length)
        self.max_read_mapped_length = max(self.max_read_mapped_length, other.max_read_mapped_length)
        for key, pick in (("min_proper_pair_fragment_length", min), ("max_proper_pair_fragment_length", max)):
            vals = [v for v in (getattr(self, key), getattr(other, key)) if v is not None]
            setattr(self, key, pick(vals) if vals else None)
        for size, c in other.insert_sizes.items():
            self.insert_sizes[size] = self.insert_sizes.get(size, 0) + c

    def finalise(self, deviations: float = 10.0) -> None:
        """Trim the insert size histogram to median + deviations * MAD (Picard CollectInsertSizeMetrics output)."""
        if self.insert_sizes and not self.insert_sizes_trimmed:
            median = _histogram_median(self.insert_sizes)
            mad = _histogram_median(_deviation_histogram(self.insert_sizes, median))
            width = int(median + deviations * mad)
            self.insert_sizes = {k: v for k, v in self.insert_sizes.items() if k <= width}
        self.insert_sizes_trimmed = True

    # ------------------------------------------------------------------ io
    def to_json(self, path: str | Path) -> None:
        self.finalise()
        payload = dict(self.__dict__)
        payload["insert_sizes"] = {str(k): v for k, v in self.insert_sizes.items()}
        payload["pct_chimeras"] = self.pct_chimeras
        payload["pct_pf_reads_improper_pairs"] = self.pct_improper_pairs
        Path(path).write_text(json.dumps(payload, indent=1))

    @staticmethod
    def from_json(path: str | Path) -> LibraryMetrics:
        payload = json.loads(Path(path).read_text())
        payload.pop("pct_chimeras", None)
        payload.pop("pct_pf_reads_improper_pairs", None)
        payload["insert_sizes"] = {int(k): v for k, v in payload.get("insert_sizes", {}).items()}
        known = {f.name for f in fields(LibraryMetrics)}
        return LibraryMetrics(**{k: v for k, v in payload.items() if k in known})

    @staticmethod
    def from_gridss_working_dir(prefix: str) -> LibraryMetrics:
        """Load GRIDSS CollectGridssMetrics outputs (``<prefix>.idsv_metrics`` and ``.insert_size_metrics``)."""
        m = LibraryMetrics()
        idsv = _read_picard_table(prefix + ".idsv_metrics")[0]

        def _int(key):
            return int(idsv[key]) if idsv.get(key) not in (None, "") else None

        m.reads = _int("READS") or 0
        m.max_read_length = _int("MAX_READ_LENGTH") or 0
        m.max_read_mapped_length = _int("MAX_READ_MAPPED_LENGTH") or 0
        m.read_pairs = _int("READ_PAIRS") or 0
        m.min_proper_pair_fragment_length = _int("MIN_PROPER_PAIR_FRAGMENT_LENGTH")
        m.max_proper_pair_fragment_length = _int("MAX_PROPER_PAIR_FRAGMENT_LENGTH")
        insert_path = Path(prefix + ".insert_size_metrics")
        if insert_path.exists():
            m.insert_sizes = _read_picard_histogram(insert_path)
        m.insert_sizes_trimmed = True
        return m


def _pair_orientation_fr(read: pysam.AlignedSegment) -> bool:
    """SamPairUtil.getPairOrientation(read) == FR."""
    if read.is_reverse == read.mate_is_reverse:
        return False
    if read.is_reverse:
        positive_five_prime, negative_five_prime = read.next_reference_start + 1, read.reference_end
    else:
        positive_five_prime = read.reference_start + 1
        negative_five_prime = read.reference_start + 1 + read.template_length
    return positive_five_prime < negative_five_prime


def _histogram_median(hist: dict[float, int]) -> float:
    """htsjdk Histogram.getMedian."""
    count = sum(hist.values())
    if count == 0:
        return 0.0
    keys = sorted(hist)
    if count == 1:
        return float(keys[0])
    if count % 2 == 0:
        mid_low = count / 2
        mid_high = mid_low + 1
    else:
        mid_low = mid_high = math.ceil(count / 2)
    total = 0
    low_value = high_value = None
    for k in keys:
        total += hist[k]
        if low_value is None and total >= mid_low:
            low_value = k
        if high_value is None and total >= mid_high:
            high_value = k
            break
    return (low_value + high_value) / 2


def _deviation_histogram(hist: dict[int, int], median: float) -> dict[float, int]:
    dev: dict[float, int] = {}
    for k, v in hist.items():
        d = abs(k - median)
        dev[d] = dev.get(d, 0) + v
    return dev


def _read_picard_table(path: str | Path) -> list[dict[str, str]]:
    lines = [ln.rstrip("\n") for ln in Path(path).read_text().splitlines()]
    rows: list[dict[str, str]] = []
    header = None
    for ln in lines:
        if ln.startswith("## METRICS CLASS"):
            header = None
            continue
        if not ln or ln.startswith("#"):
            if header is not None and not ln:
                break
            continue
        fields = ln.split("\t")
        if header is None:
            header = fields
        else:
            rows.append(dict(zip(header, fields + [""] * (len(header) - len(fields)), strict=False)))
    return rows


def _read_picard_histogram(path: Path) -> dict[int, int]:
    hist: dict[int, int] = {}
    in_hist = False
    for ln in path.read_text().splitlines():
        if ln.startswith("## HISTOGRAM"):
            in_hist = True
            continue
        if in_hist:
            if not ln.strip():
                break
            fields = ln.split("\t")
            if fields[0].isdigit():
                hist[int(fields[0])] = int(fields[1])
    return hist


def assembly_quality(rp: int, rpq: float, sc: int, scq: float, local_mapq: int, remote_mapq: int | None) -> float:
    qual = rpq + scq
    qual = min(local_mapq * (rp + sc), qual)
    if remote_mapq is not None:
        qual = min(remote_mapq * (rp + sc), qual)
    return qual
