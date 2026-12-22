"""Chimeric read rate of a sample (the ``sv_check_read_quality`` JSON), for the pipeline's read quality gate.

PCT_CHIMERAS is computed as Picard CollectAlignmentSummaryMetrics: among the mapped primary PF non-duplicate records
(of high-quality pairs for paired reads), the fraction with a supplementary alignment or, for pairs, with mates on
different contigs, not in FR orientation or more than CHIMERA_MAX_INSERT apart.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import pysam

HQ_MAPQ = 20  # Picard AlignmentSummaryMetricsCollector MAPPING_QUALITY_THRESHOLD
CHIMERA_MAX_INSERT = 100000  # Picard ChimeraUtil.DEFAULT_INSERT_SIZE_LIMIT


@dataclass
class LibraryMetrics:
    """Chimeric read counts collected over the input reads."""

    chimeras: int = 0
    chimeras_denominator: int = 0

    @property
    def pct_chimeras(self) -> float:
        return self.chimeras / self.chimeras_denominator if self.chimeras_denominator else 0.0

    def add_read(self, read: pysam.AlignedSegment) -> None:
        """Count one record: only mapped primary PF non-duplicate records count."""
        if read.is_duplicate or read.is_secondary or read.is_supplementary or read.is_qcfail or read.is_unmapped:
            return
        if read.is_paired and not read.mate_is_unmapped:
            mate_mq = read.get_tag("MQ") if read.has_tag("MQ") else None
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
        """Add the counts of ``other`` (metrics collected in parallel over disjoint regions)."""
        self.chimeras += other.chimeras
        self.chimeras_denominator += other.chimeras_denominator

    def to_json(self, path: str | Path) -> None:
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        payload["pct_chimeras"] = self.pct_chimeras  # read by the pipeline's read quality gate
        Path(path).write_text(json.dumps(payload, indent=1))

    @staticmethod
    def from_json(path: str | Path) -> LibraryMetrics:
        payload = json.loads(Path(path).read_text())
        payload.pop("pct_chimeras", None)  # computed from the counts
        return LibraryMetrics(**payload)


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
