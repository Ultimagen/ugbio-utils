"""Candidate SV calls (GRIDSS breakend notation VCF records) and a sorted-interval lookup over them."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

import pysam
from ugbio_sv.geometry import BWD, FWD, Breakend, Breakpoint

_BND_RE = re.compile(
    r"^(?P<pre>[^\[\]]*)(?P<b1>[\[\]])(?P<chrom>[^\[\]]+):(?P<pos>\d+)(?P<b2>[\[\]])(?P<post>[^\[\]]*)$"
)


@dataclass(eq=False)
class Call:
    """A candidate breakend (``b`` suffix) or one side (``o``/``h``) of a breakpoint."""

    record: pysam.VariantRecord
    id: str
    mate_id: str | None
    event: str | None
    score: float
    bs: Breakend | Breakpoint
    order: int = 0
    support: list = field(default_factory=list)
    owned: bool = True  # False: loaded only as an allocation competitor of the shard's calls, not written

    @property
    def is_breakpoint(self) -> bool:
        return isinstance(self.bs, Breakpoint)

    def allocation_key(self) -> tuple:
        """Larger is better: score, then lower position, then event/id (GRIDSS ByScoreAscPositionDesc)."""
        if isinstance(self.bs, Breakpoint):
            low, high = self.bs.low_high_key()
            pos_key = tuple(-x for x in low) + tuple(-x for x in high)
        else:
            pos_key = tuple(-x for x in self.bs.sort_key())
        return (self.score, pos_key, self.event or "", self.id)


def info_value(record: pysam.VariantRecord, key: str, default=None):
    """INFO value, or ``default`` when the field is absent or not declared in the header."""
    if key not in record.header.info:
        return default
    return record.info.get(key, default)


def parse_breakend(record: pysam.VariantRecord, tid_of: dict[str, int]) -> Breakend | Breakpoint | None:
    alt = record.alts[0] if record.alts else ""
    ref = record.ref
    tid = tid_of[record.chrom]
    pos = record.pos
    cipos = info_value(record, "CIPOS")
    start, end = (pos + cipos[0], pos + cipos[1]) if cipos else (pos, pos)
    if alt.startswith("."):
        return Breakend(tid, BWD, pos, start, end)
    if alt.endswith("."):
        return Breakend(tid, FWD, pos, start, end)
    m = _BND_RE.match(alt)
    if m is None:
        return None
    direction = FWD if m.group("pre") else BWD
    remote_dir = FWD if m.group("b1") == "]" else BWD
    remote_tid = tid_of.get(m.group("chrom"))
    if remote_tid is None:
        return None
    rpos = int(m.group("pos"))
    cirpos = info_value(record, "CIRPOS")
    rstart, rend = (rpos + cirpos[0], rpos + cirpos[1]) if cirpos else (rpos, rpos)
    _ = ref
    return Breakpoint(Breakend(tid, direction, pos, start, end), Breakend(remote_tid, remote_dir, rpos, rstart, rend))


def inserted_sequence(record: pysam.VariantRecord) -> str:
    alt = record.alts[0]
    ref = record.ref
    if alt.startswith("."):
        return alt[1 : len(alt) - len(ref)]
    if alt.endswith("."):
        return alt[len(ref) : -1]
    m = _BND_RE.match(alt)
    if m is None:
        return ""
    if m.group("pre"):
        return m.group("pre")[len(ref) :]
    return m.group("post")[: len(m.group("post")) - len(ref)]


def _local_span(c: Call) -> tuple[int, int]:
    loc = c.bs.local if isinstance(c.bs, Breakpoint) else c.bs
    return loc.start, loc.end


class CallIndex:
    """Calls grouped by (tid, direction) of their local breakend, sorted by start."""

    def __init__(self, calls: list[Call]):
        self._groups: dict[tuple[int, str], tuple[list[int], list[Call], int]] = {}
        grouped: dict[tuple[int, str], list[Call]] = {}
        for c in calls:
            loc = c.bs.local if isinstance(c.bs, Breakpoint) else c.bs
            grouped.setdefault((loc.tid, loc.direction), []).append(c)
        for key, lst in grouped.items():
            lst.sort(key=lambda c: (c.bs.start, c.bs.end))
            width = max(c.bs.end - c.bs.start for c in lst)
            self._groups[key] = ([c.bs.start for c in lst], lst, width)

    def overlapping(self, bs: Breakend | Breakpoint):
        loc = bs.local if isinstance(bs, Breakpoint) else bs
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
        best = None
        best_key = None
        for c in self.overlapping(bs):
            key = c.allocation_key()
            if best is None or key > best_key:
                best, best_key = c, key
        return best

    def best_overlapping_by_position(self, bs: Breakend) -> Call | None:
        """Breakend evidence -> breakpoint calls (GRIDSS RemoteOverlapLookup.findBestOverlapping(BreakendSummary)).

        Each position holds the best call (allocation order) whose local breakend covers it; scanning positions in
        increasing order, the first call with the highest score wins, so equal-score ties go to the leftmost winner.
        """
        cands = list(self.overlapping(bs))
        if len(cands) <= 1:
            return cands[0] if cands else None
        top = max(c.score for c in cands)
        tied = [c for c in cands if c.score == top]
        if len(tied) == 1:
            return tied[0]
        ranked = sorted(cands, key=Call.allocation_key, reverse=True)
        spans = [_local_span(c) for c in ranked]
        best_at, best_pos = None, None
        for i, c in enumerate(ranked):  # a call wins the positions that no better-ranked call covers
            lo, hi = max(spans[i][0], bs.start), min(spans[i][1], bs.end)
            p = lo
            moved = True
            while moved and p <= hi:
                moved = False
                for s_, e in spans[:i]:
                    if s_ <= p <= e:
                        p, moved = e + 1, True
            if p <= hi and c.score == top and (best_pos is None or p < best_pos):
                best_at, best_pos = c, p
        return best_at
