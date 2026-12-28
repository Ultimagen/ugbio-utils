"""
The BAM / CRAM files of one sample, read as one file.

A sample may be split over several coordinate-sorted files (e.g. several sequencing runs). MultiAlignmentFile gives
their reads in position order, as from the merged file.
"""

import heapq
from collections.abc import Iterator, Sequence

import pysam


def alignment_paths(alignments: str | Sequence[str]) -> list[str]:
    """The files of the sample as a list: one path, or several."""
    return [alignments] if isinstance(alignments, str) else list(alignments)


class MultiAlignmentFile:
    """
    The part of pysam.AlignmentFile the CNV tools use (fetch, references, header), over one or several files.

    The files must have the same contigs (names, lengths and order). The header is the first file's.
    """

    def __init__(self, alignments: str | Sequence[str], reference: str | None = None):
        paths = alignment_paths(alignments)
        if not paths:
            raise ValueError("No alignment file given")
        self._files: list[pysam.AlignmentFile] = []
        try:
            for path in paths:
                self._files.append(pysam.AlignmentFile(path, reference_filename=reference))
            first = self._files[0]
            for path, f in zip(paths, self._files, strict=True):
                if (f.references, f.lengths) != (first.references, first.lengths):
                    raise ValueError(f"{path} and {paths[0]} have different contigs: not aligned to the same reference")
        except Exception:
            self.close()
            raise

    @property
    def references(self) -> tuple[str, ...]:
        return self._files[0].references

    @property
    def header(self) -> pysam.AlignmentHeader:
        return self._files[0].header

    def fetch(self, chrom: str, start: int, end: int) -> Iterator[pysam.AlignedSegment]:
        """The reads overlapping [start, end) of all the files, by position. Read it to the end before the next one."""
        if len(self._files) == 1:
            return self._files[0].fetch(chrom, start, end)
        return heapq.merge(*(f.fetch(chrom, start, end) for f in self._files), key=lambda r: r.reference_start)

    def close(self) -> None:
        for f in self._files:
            f.close()

    def __enter__(self) -> "MultiAlignmentFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
