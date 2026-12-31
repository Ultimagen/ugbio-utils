"""Breakend / breakpoint intervals and CIGAR helpers.

Positions are 1-based like VCF. A breakend has a direction: FWD when the anchoring sequence is before the break
(``N[`` / ``N]`` ALT, soft clip at the end of an alignment) and BWD when it is after (``]N`` / ``[N``, soft clip at
the start). ``start``/``end`` bound the possible break position (micro-homology or imprecision), ``nominal`` is the
reported position.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

FWD = "f"
BWD = "b"

# Default --refpair_max_gap, the largest gap between the mates of a normal pair. REFPAIR leaves out the pairs with a
# longer gap: chimeric pairs, and pairs that carry an event. AF leaves out REFPAIR for breakpoints shorter than this: a
# pair spanning a short event looks normal whether or not it carries the variant
REFPAIR_MAX_GAP = 1000

# pysam CIGAR operation codes
M, INS, DEL, REF_SKIP, SOFT, HARD, PAD, EQUAL, DIFF = range(9)
_CIGAR_OP = {c: i for i, c in enumerate("MIDNSHP=X")}
_CIGAR_ELEMENT = re.compile(r"(\d+)([MIDNSHP=X])")
_CONSUMES_READ = {M, INS, SOFT, EQUAL, DIFF}
_CONSUMES_REF = {M, DEL, REF_SKIP, EQUAL, DIFF}
_ALIGNED = {M, EQUAL, DIFF}
_INDEL_OR_SKIP = {INS, DEL, REF_SKIP}


def parse_cigar(cigar: str) -> list[tuple[int, int]]:
    """CIGAR string to (op, length) tuples; the SAM unknown CIGAR ``*`` gives an empty list."""
    if cigar == "*":
        return []
    return [(_CIGAR_OP[op], int(n)) for n, op in _CIGAR_ELEMENT.findall(cigar)]


def ref_length(cigar: list[tuple[int, int]]) -> int:
    return sum(length for op, length in cigar if op in _CONSUMES_REF)


def read_length(cigar: list[tuple[int, int]]) -> int:
    return sum(length for op, length in cigar if op in _CONSUMES_READ)


def read_length_with_hard_clips(cigar: list[tuple[int, int]]) -> int:
    return sum(length for op, length in cigar if op in _CONSUMES_READ or op == HARD)


def start_clip(cigar: list[tuple[int, int]]) -> int:
    """Soft + hard clipped bases at the start of the alignment."""
    n = 0
    for op, length in cigar:
        if op in (SOFT, HARD):
            n += length
        else:
            break
    return n


def end_clip(cigar: list[tuple[int, int]]) -> int:
    """Soft + hard clipped bases at the end of the alignment."""
    n = 0
    for op, length in reversed(cigar):
        if op in (SOFT, HARD):
            n += length
        else:
            break
    return n


def is_indel_or_skip(op: int) -> bool:
    return op in _INDEL_OR_SKIP


def aligned_blocks(pos: int, cigar: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Half-open 1-based reference intervals of M/=/X operations."""
    blocks = []
    for op, length in cigar:
        if op in _ALIGNED:
            blocks.append((pos, pos + length))
        if op in _CONSUMES_REF:
            pos += length
    return blocks


@dataclass(frozen=True, slots=True)
class Breakend:
    tid: int
    direction: str
    nominal: int
    start: int
    end: int

    @staticmethod
    def at(tid: int, direction: str, pos: int) -> Breakend:
        return Breakend(tid, direction, pos, pos, pos)

    @property
    def local(self) -> Breakend:
        """The breakend itself, as ``Breakpoint.local`` is for a breakpoint."""
        return self

    def overlaps(self, other: Breakend | Breakpoint) -> bool:
        """Whether the two intervals overlap on the same contig and direction (for a breakpoint, its local breakend)."""
        other = other.local
        return (
            self.tid == other.tid
            and self.direction == other.direction
            and self.start <= other.end
            and other.start <= self.end
        )

    def expand(self, by: int) -> Breakend:
        """The interval widened by ``by`` bases on each side (narrowed when ``by`` is negative, at most down to its
        centre); the nominal position stays inside it."""
        start = self.start - by
        end = self.end + by
        if start > end:  # a negative ``by`` shrank the interval past its centre
            start = end = _div_toward_zero(start + end, 2)
        return Breakend(self.tid, self.direction, min(max(self.nominal, start), end), start, end)

    def adjust_position(self, into_anchor: int, away_from_anchor: int, *, adjust_nominal: bool) -> Breakend:
        """The interval widened by ``into_anchor`` bases into the anchor side and ``away_from_anchor`` bases away from
        it (homology); with ``adjust_nominal`` the nominal position moves by half the difference."""
        if into_anchor == 0 and away_from_anchor == 0:
            return self
        shift = _div_toward_zero(-into_anchor + away_from_anchor, 2)
        start_adj, end_adj = -into_anchor, away_from_anchor
        if self.direction == BWD:
            start_adj, end_adj = -away_from_anchor, into_anchor
            shift = -shift
        if not adjust_nominal:
            shift = 0
        return Breakend(self.tid, self.direction, self.nominal + shift, self.start + start_adj, self.end + end_adj)

    def advance(self, bases: int) -> Breakend:
        offset = bases if self.direction == FWD else -bases
        return Breakend(self.tid, self.direction, self.nominal + offset, self.start + offset, self.end + offset)

    def clipped(self, contig_length: int) -> Breakend:
        """The interval clipped to 1..``contig_length``; the nominal position stays inside it."""
        if self.start >= 1 and self.end <= contig_length:
            return self
        start = min(max(self.start, 1), contig_length)
        end = min(max(self.end, 1), contig_length)
        return Breakend(self.tid, self.direction, min(max(self.nominal, start), end), start, end)

    def nominal_position(self) -> Breakend:
        return Breakend(self.tid, self.direction, self.nominal, self.nominal, self.nominal)

    def sort_key(self) -> tuple[int, int, int, int]:
        return (self.tid, self.start, self.end, self.nominal)


@dataclass(frozen=True, slots=True)
class Breakpoint:
    local: Breakend
    remote: Breakend

    @property
    def tid(self) -> int:
        return self.local.tid

    @property
    def direction(self) -> str:
        return self.local.direction

    @property
    def nominal(self) -> int:
        return self.local.nominal

    @property
    def start(self) -> int:
        return self.local.start

    @property
    def end(self) -> int:
        return self.local.end

    def overlaps(self, other: Breakend | Breakpoint) -> bool:
        if isinstance(other, Breakpoint):
            return self.local.overlaps(other.local) and self.remote.overlaps(other.remote)
        return self.local.overlaps(other)

    def remote_breakpoint(self) -> Breakpoint:
        return Breakpoint(self.remote, self.local)

    def expand(self, by: int) -> Breakpoint:
        return Breakpoint(self.local.expand(by), self.remote.expand(by))

    def adjust_position(self, into_anchor: int, away_from_anchor: int, *, adjust_nominal: bool) -> Breakpoint:
        return Breakpoint(
            self.local.adjust_position(into_anchor, away_from_anchor, adjust_nominal=adjust_nominal),
            self.remote.adjust_position(away_from_anchor, into_anchor, adjust_nominal=adjust_nominal),
        )

    def clipped(self, local_length: int, remote_length: int) -> Breakpoint:
        return Breakpoint(self.local.clipped(local_length), self.remote.clipped(remote_length))

    def is_high(self) -> bool:
        """The local breakend sorts after the remote one (contig, start, end, nominal)."""
        return self.local.sort_key() > self.remote.sort_key()

    def is_low(self) -> bool:
        """The local breakend sorts before the remote one (contig, start, end)."""
        return self.local.sort_key()[:3] < self.remote.sort_key()[:3]

    def event_size(self) -> int | None:
        """GRIDSS BreakpointSummary.getEventSize: from the confidence interval starts, without inserted bases; also
        sized for inversions. Sets the allele fraction REFPAIR threshold and the inexact homology window."""
        a, b = self.local, self.remote
        if a.tid != b.tid:
            return None
        if a.direction == b.direction:
            return abs(b.start - a.start)
        if (a.start < b.start and a.direction == FWD) or (b.start < a.start and a.direction == BWD):
            return abs(b.start - a.start) - 1
        return abs(b.start - a.start) + 1

    def indel_size(self, untemplated: str) -> int | None:
        """GRIDSS VariantContextDirectedBreakpoint.getEventSize: from the nominal positions, with the inserted bases;
        None for inversions and between contigs. Used by the SMALL_EVENT filter."""
        low, high = (self.local, self.remote) if self.is_low() else (self.remote, self.local)
        if low.tid != high.tid or low.direction == high.direction:
            return None
        adjustment = 1 if (low.direction == BWD and high.direction == FWD) else -1
        return high.nominal - low.nominal + len(untemplated) + adjustment

    def min_size(self) -> int:
        """The smallest distance between the two breakend intervals (0 when they overlap on the same contig and
        direction); sets the allocation margin of small events."""
        a, b = self.local, self.remote
        size = min(abs(a.start - b.end), abs(b.start - a.end))
        if a.tid == b.tid and a.direction == b.direction and a.start <= b.end and b.start <= a.end:
            size = 0
        return size

    def could_be_reference_allele(self, *, is_precise: bool) -> bool:
        """A deletion of size 0 fits the breakpoint (its nominal positions when precise)."""
        bp = self.nominal_position() if is_precise else self
        a, b = bp.local, bp.remote
        if a.tid != b.tid or a.direction == b.direction:
            return False
        fwd, bwd = (a, b) if a.direction == FWD else (b, a)
        return bwd.start - fwd.end - 1 <= 0 <= bwd.end - fwd.start - 1

    def centre_aligned(self) -> Breakpoint:
        """The breakpoint with both nominal positions at the centre of their intervals. For same-direction breakpoints
        (inversions) the two sides round in opposite directions, so they stay mirror images."""
        a, b = self.local, self.remote
        local_floor, local_ceil = (a.start + a.end) // 2, -((-(a.start + a.end)) // 2)
        remote_floor, remote_ceil = (b.start + b.end) // 2, -((-(b.start + b.end)) // 2)
        if a.direction != b.direction:
            local_nominal, remote_nominal = local_floor, remote_floor
        elif self.is_low():
            local_nominal, remote_nominal = local_floor, remote_ceil
        else:
            local_nominal, remote_nominal = local_ceil, remote_floor
        return Breakpoint(
            Breakend(a.tid, a.direction, local_nominal, a.start, a.end),
            Breakend(b.tid, b.direction, remote_nominal, b.start, b.end),
        )

    def nominal_position(self) -> Breakpoint:
        return Breakpoint(self.local.nominal_position(), self.remote.nominal_position())

    def low_high_key(self) -> tuple:
        low, high = (self.local, self.remote) if self.is_low() else (self.remote, self.local)
        return (low.sort_key(), high.sort_key())


def _div_toward_zero(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q
