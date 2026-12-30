"""Merge the `sv_rematch -t` matches of the interval chunks: keep the best match per read, sort by haplotype.

Input and output are tab-separated lines of read name, haplotype name, score, ... (further columns are kept as is).
Each input file is sorted by read name in byte order, as `sv_rematch` writes it. Within a read it is sorted by
assembly area and then score, so the best score of a read may be on any of its lines.
The output is sorted by haplotype name in byte order, as `sv_rematch -S -M` requires.
Memory does not grow with the number of reads: the inputs are streamed and the haplotype sort spills to disk.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import sys
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

MAX_LINES_IN_MEMORY = 1_000_000


def _read_name(line: bytes) -> bytes:
    return line.split(b"\t", 1)[0]


def _best_first(line: bytes) -> tuple[int, bytes]:
    """Order of the matches of one read: highest score, ties by the line itself."""
    return -int(line.split(b"\t", 3)[2]), line


def _haplotype(line: bytes) -> tuple[bytes, bytes]:
    return line.split(b"\t", 2)[1], line


def _read_matches(path: str) -> Iterator[bytes]:
    """Lines of a matches file without the newline, checking that they are sorted by read name."""
    previous = b""
    with open(path, "rb") as handle:
        for raw_line in handle:
            line = raw_line.rstrip(b"\n")
            name = _read_name(line)
            if name < previous:
                raise ValueError(f"{path} is not sorted by read name: {name!r} follows {previous!r}")
            previous = name
            yield line


def best_match_per_read(paths: Iterable[str]) -> Iterator[bytes]:
    """The best scoring line of each read over all the files."""
    merged = heapq.merge(*(_read_matches(path) for path in paths), key=_read_name)
    for _, lines in itertools.groupby(merged, key=_read_name):
        yield min(lines, key=_best_first)


def _write_lines(path: Path, lines: Iterable[bytes]) -> None:
    with open(path, "wb") as handle:
        handle.writelines(line + b"\n" for line in lines)


def _read_lines(path: Path) -> Iterator[bytes]:
    with open(path, "rb") as handle:
        for line in handle:
            yield line.rstrip(b"\n")


def sort_by_haplotype(
    lines: Iterable[bytes], tmp_dir: Path, max_lines_in_memory: int = MAX_LINES_IN_MEMORY
) -> Iterator[bytes]:
    """External merge sort: sorted runs of at most `max_lines_in_memory` lines are written to `tmp_dir`."""
    lines = iter(lines)
    runs: list[Path] = []
    while chunk := list(itertools.islice(lines, max_lines_in_memory)):
        chunk.sort(key=_haplotype)
        if not runs and len(chunk) < max_lines_in_memory:
            yield from chunk
            return
        runs.append(tmp_dir / f"run_{len(runs)}.txt")
        _write_lines(runs[-1], chunk)
        del chunk
    yield from heapq.merge(*(_read_lines(run) for run in runs), key=_haplotype)


def merge_matches(input_paths: list[str], output_path: str, max_lines_in_memory: int = MAX_LINES_IN_MEMORY) -> None:
    """Write the best match of each read in `input_paths` to `output_path`, sorted by haplotype."""
    # temporary files next to the output: the task disk is sized for the data, /tmp may not be
    with tempfile.TemporaryDirectory(dir=Path(output_path).resolve().parent) as tmp_dir:
        best = best_match_per_read(input_paths)
        _write_lines(Path(output_path), sort_by_haplotype(best, Path(tmp_dir), max_lines_in_memory))


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sv_merge_matches", description=__doc__.split("\n", 1)[0])
    parser.add_argument("--input", nargs="+", required=True, help="matches files of `sv_rematch -t`")
    parser.add_argument("--output", required=True, help="merged matches, sorted by haplotype")
    parser.add_argument(
        "--max_lines_in_memory",
        type=int,
        default=MAX_LINES_IN_MEMORY,
        help="lines sorted in memory before spilling to disk (default: %(default)s)",
    )
    return parser


def run(argv: list[str]) -> None:
    args = get_parser().parse_args(argv[1:])
    merge_matches(args.input, args.output, args.max_lines_in_memory)


def main() -> None:
    run(sys.argv)


if __name__ == "__main__":
    main()
