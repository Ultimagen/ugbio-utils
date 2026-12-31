"""Candidate SV calls (GRIDSS breakend notation VCF records) and a sorted-interval lookup over them."""

from __future__ import annotations

import bisect
import functools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pysam
from ugbio_sv.breakpoints import BND_ALT, info
from ugbio_sv.geometry import BWD, FWD, Breakend, Breakpoint

if TYPE_CHECKING:
    from ugbio_sv.evidence import Evidence


@dataclass(eq=False)
class Call:
    """A candidate breakend (``b`` suffix) or one side (``o``/``h``) of a breakpoint."""

    id: str
    mate_id: str | None
    event: str | None
    score: float
    bs: Breakend | Breakpoint
    homology: str = ""  # HOMSEQ of the candidate
    order: int = 0
    support: list[Evidence] = field(default_factory=list)
    owned: bool = True  # False: loaded only as an allocation competitor of the chunk's calls, not written

    @property
    def is_breakpoint(self) -> bool:
        return isinstance(self.bs, Breakpoint)

    @functools.cached_property
    def allocation_key(self) -> tuple:
        """Larger is better: score, then lower position, then event/id (GRIDSS ByScoreAscPositionDesc)."""
        if isinstance(self.bs, Breakpoint):
            low, high = self.bs.low_high_key()
            pos_key = tuple(-x for x in low) + tuple(-x for x in high)
        else:
            pos_key = tuple(-x for x in self.bs.sort_key())
        return (self.score, pos_key, self.event or "", self.id)


def parse_breakend(record: pysam.VariantRecord, tid_of: dict[str, int]) -> Breakend | Breakpoint | None:
    """The single breakend (``A.`` / ``.A``) or breakpoint (breakend notation) of a candidate record, with CIPOS /
    CIRPOS as the intervals; None for other ALTs. Raises for a contig the reference lacks."""
    alt = record.alts[0] if record.alts else ""
    tid = tid_of.get(record.chrom)
    if tid is None:
        raise ValueError(f"{record.id}: contig {record.chrom!r} of the candidate VCF is not in the reference")
    pos = record.pos
    cipos = info(record, "CIPOS")
    start, end = (pos + cipos[0], pos + cipos[1]) if cipos else (pos, pos)
    if alt.startswith("."):
        return Breakend(tid, BWD, pos, start, end)
    if alt.endswith("."):
        return Breakend(tid, FWD, pos, start, end)
    m = BND_ALT.match(alt)
    if m is None:
        return None
    direction = FWD if m.group("pre") else BWD
    remote_dir = FWD if m.group("b1") == "]" else BWD
    remote_tid = tid_of.get(m.group("chrom"))
    if remote_tid is None:
        raise ValueError(f"{record.id}: contig {m.group('chrom')!r} of the candidate VCF is not in the reference")
    rpos = int(m.group("pos"))
    cirpos = info(record, "CIRPOS")
    rstart, rend = (rpos + cirpos[0], rpos + cirpos[1]) if cirpos else (rpos, rpos)
    return Breakpoint(Breakend(tid, direction, pos, start, end), Breakend(remote_tid, remote_dir, rpos, rstart, rend))


class CallIndex:
    """Calls grouped by (tid, direction) of their local breakend, sorted by start."""

    def __init__(self, calls: list[Call]):
        self._groups: dict[tuple[int, str], tuple[list[int], list[Call], int]] = {}
        grouped: dict[tuple[int, str], list[Call]] = {}
        for c in calls:
            loc = c.bs.local
            grouped.setdefault((loc.tid, loc.direction), []).append(c)
        for key, lst in grouped.items():
            lst.sort(key=lambda c: (c.bs.start, c.bs.end))
            width = max(c.bs.end - c.bs.start for c in lst)
            self._groups[key] = ([c.bs.start for c in lst], lst, width)

    def overlapping(self, bs: Breakend | Breakpoint):
        """The calls that overlap ``bs`` (for a breakpoint, at both breakends)."""
        loc = bs.local
        group = self._groups.get((loc.tid, loc.direction))
        if group is None:
            return
        starts, calls, width = group
        i = bisect.bisect_left(starts, loc.start - width)
        n = len(starts)
        while i < n and starts[i] <= loc.end:
            c = calls[i]
            if c.bs.overlaps(bs):
                yield c
            i += 1

    def best_overlapping(self, bs: Breakend | Breakpoint) -> Call | None:
        """The overlapping call with the highest ``allocation_key``; None when no call overlaps."""
        best = None
        best_key = None
        for c in self.overlapping(bs):
            key = c.allocation_key
            if best is None or key > best_key:
                best, best_key = c, key
        return best
