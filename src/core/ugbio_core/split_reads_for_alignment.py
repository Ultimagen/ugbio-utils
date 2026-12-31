#!/usr/bin/env python3
"""
Split an unaligned BAM/CRAM (paired-end: mates adjacent) into shards for alignment.

A record goes to a shard by a hash of its read name (samtools view --subsample), so mates always land in the same shard
and every shard keeps the input order. The trimming failures are not aligned and go to a separate BAM: paired-end, the
records without the paired flag; single-end, the records with rg:Z:unmatched.

The shards are written in one pass by a binary tree of "samtools view --subsample" processes connected by FIFOs. The
process for the shards [low, high) receives the records whose hash is in [low/n, high/n), and sends those below middle/n
to its left child and the rest to its right child.

The step fails when a record is lost or duplicated, when a paired-end shard does not hold whole pairs, when single-end
input has paired records, or when a shard is empty. Empty shards mean that the hashes of the input are not uniform:
reads that were subsampled earlier need a different ``--seed`` here.

Usage:
    split_reads_for_alignment --input trimmed.ucram --reads-per-shard 50000000 --output-prefix sample --threads 16

Output:
    shards/<prefix>.shard_0000.bam, shards/<prefix>.shard_0001.bam, ... and <prefix>.unpaired.bam
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from ugbio_core.logger import logger

DEFAULT_SEED = 42
READER_THREADS = 4
POLL_SECONDS = 0.5


class ReadCounts(NamedTuple):
    total: int
    read1: int
    read2: int


def number_of_shards(records: int, reads_per_shard: int) -> int:
    """Number of shards for a number of records: rounded up, at least one."""
    if reads_per_shard < 1:
        raise ValueError(f"reads per shard must be at least 1, got {reads_per_shard}")
    return max(1, -(-records // reads_per_shard))


def count_records(path: str | Path, threads: int = 1) -> int:
    command = ["samtools", "view", "-c", "-@", str(threads), str(path)]
    return int(subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout)  # noqa: S607


def count_reads(path: str | Path) -> ReadCounts:
    """Total, read 1 and read 2 records of a file (samtools flagstat, QC-failed records included)."""
    command = ["samtools", "flagstat", "-O", "tsv", str(path)]
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout  # noqa: S607
    counts = {}
    for line in output.splitlines():
        passed, failed, category = line.split("\t")
        if category.startswith("total") or category in ("read1", "read2"):
            counts[category.split(" ")[0]] = int(passed) + int(failed)
    return ReadCounts(**counts)


def split_commands(  # noqa: PLR0913
    input_path: str | Path,
    shard_paths: list[Path],
    unpaired_path: Path,
    fifo_dir: Path,
    *,
    paired_end: bool,
    seed: int,
    threads: int,
) -> tuple[list[list[str]], list[Path]]:
    """
    Build the samtools commands that split the input, to be run at the same time.

    Returns
    -------
    tuple[list[list[str]], list[Path]]
        the commands, and the FIFOs that connect them
    """
    n = len(shard_paths)
    aligned_fifo, unpaired_fifo = fifo_dir / "aligned", fifo_dir / "unpaired"
    fifos = [aligned_fifo, unpaired_fifo]
    if paired_end:
        selection = ["-f", "1", "-o", str(aligned_fifo), "-U", str(unpaired_fifo)]
    else:
        # select the failures: records without an rg tag would fail an [rg]!="unmatched" filter
        selection = ["-e", '[rg]=="unmatched"', "-o", str(unpaired_fifo), "-U", str(aligned_fifo)]
    commands = [
        ["samtools", "view", "--no-PG", "-b", "-o", str(unpaired_path), str(unpaired_fifo)],
        ["samtools", "view", "-@", str(READER_THREADS), "-u", *selection, str(input_path)],
    ]
    # with few shards, compressing them is the bottleneck: give them the cpus that the tree doesn't use
    shard_threads = max(0, (threads - READER_THREADS) // n)
    nodes = deque([(0, n, aligned_fifo)])
    while nodes:
        low, high, source = nodes.popleft()
        if high - low == 1:
            output_format = ["--output-fmt", "bam,level=1", "-o", str(shard_paths[low])]
            commands.append(["samtools", "view", "--no-PG", "-@", str(shard_threads), *output_format, str(source)])
            continue
        middle = (low + high) // 2
        left, right = fifo_dir / f"{low}_{middle}", fifo_dir / f"{middle}_{high}"
        fifos += [left, right]
        nodes += [(low, middle, left), (middle, high, right)]
        subsample = ["--subsample", f"{middle / n:.12f}", "--subsample-seed", str(seed)]
        commands.append(
            ["samtools", "view", "--no-PG", "-u", *subsample, "-o", str(left), "-U", str(right), str(source)]
        )
    return commands, fifos


def run_together(commands: list[list[str]]) -> None:
    """
    Run connected commands at the same time, and stop them all as soon as one fails.

    A process that exits before it opens its FIFOs leaves its neighbours blocked in open() forever, so waiting for the
    processes one after the other could hang.
    """
    processes: list[subprocess.Popen] = []
    try:
        for command in commands:
            processes.append(subprocess.Popen(command))
        running = processes
        while running:
            for process in running:
                if process.poll():
                    raise subprocess.CalledProcessError(process.returncode, process.args)
            running = [process for process in running if process.returncode is None]
            if running:
                time.sleep(POLL_SECONDS)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
        for process in processes:
            process.wait()


def check_split(
    records: int, shard_counts: dict[Path, ReadCounts], unpaired_counts: ReadCounts, *, paired_end: bool
) -> None:
    """Raise ValueError unless every record is in exactly one file and the shards hold what the aligner expects."""
    for path, counts in shard_counts.items():
        if paired_end and (counts.read1 != counts.read2 or counts.read1 + counts.read2 != counts.total):
            raise ValueError(f"{path} does not hold whole pairs: {counts}")
        if not paired_end and counts.read1 + counts.read2:
            raise ValueError(f"{path} has paired-end records, but the input was given as single-end: {counts}")
        if len(shard_counts) > 1 and not counts.total:
            raise ValueError(
                f"{path} is empty: the read-name hashes are not uniform (same seed as an upstream subsampling?)"
            )
    written = unpaired_counts.total + sum(counts.total for counts in shard_counts.values())
    if written != records:
        raise ValueError(f"{records} records in, {written} records out")


def split_reads_for_alignment(  # noqa: PLR0913
    input_path: str | Path,
    reads_per_shard: int,
    output_prefix: str,
    output_dir: str | Path = ".",
    *,
    paired_end: bool = True,
    seed: int = DEFAULT_SEED,
    threads: int = 1,
) -> tuple[list[Path], Path]:
    """
    Split an unaligned BAM/CRAM into shards for alignment.

    Parameters
    ----------
    input_path : str | Path
        unaligned BAM/CRAM; paired-end mates must be adjacent
    reads_per_shard : int
        number of records per shard; the number of shards is rounded up
    output_prefix : str
        prefix of the output file names
    output_dir : str | Path, optional
        output directory; the shards go to its ``shards`` subdirectory
    paired_end : bool, optional
        paired-end reads (default) or single-end reads
    seed : int, optional
        seed of the read-name hash; must differ from the seed of an earlier ``samtools view --subsample``
    threads : int, optional
        number of cpus

    Returns
    -------
    tuple[list[Path], Path]
        the shards, and the BAM with the trimming failures

    Raises
    ------
    ValueError
        if the output fails a check
    subprocess.CalledProcessError
        if samtools fails
    """
    output_dir = Path(output_dir)
    shards_dir = output_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    records = count_records(input_path, threads)
    n = number_of_shards(records, reads_per_shard)
    logger.info(f"{input_path}: {records} records -> {n} shards")
    shard_paths = [shards_dir / f"{output_prefix}.shard_{i:04d}.bam" for i in range(n)]
    unpaired_path = output_dir / f"{output_prefix}.unpaired.bam"

    # not a random name: samtools writes it to the @PG lines of the shards, which should not change between runs
    fifo_dir = output_dir / f"fifos_{output_prefix}"
    fifo_dir.mkdir()
    try:
        commands, fifos = split_commands(
            input_path, shard_paths, unpaired_path, fifo_dir, paired_end=paired_end, seed=seed, threads=threads
        )
        for fifo in fifos:
            os.mkfifo(fifo)
        run_together(commands)
    finally:
        shutil.rmtree(fifo_dir)

    with ThreadPoolExecutor(max_workers=max(1, threads)) as executor:
        *shard_counts, unpaired_counts = executor.map(count_reads, [*shard_paths, unpaired_path])
    for path, counts in zip([*shard_paths, unpaired_path], [*shard_counts, unpaired_counts], strict=True):
        logger.info(f"{path}: {counts.total} records, {counts.read1} read1, {counts.read2} read2")
    check_split(records, dict(zip(shard_paths, shard_counts, strict=True)), unpaired_counts, paired_end=paired_end)
    return shard_paths, unpaired_path


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="split_reads_for_alignment", description="Split an unaligned BAM/CRAM into shards for alignment"
    )
    parser.add_argument("--input", required=True, help="unaligned BAM/CRAM; paired-end mates must be adjacent")
    parser.add_argument("--reads-per-shard", type=int, required=True, help="number of records per shard")
    parser.add_argument("--output-prefix", required=True, help="prefix of the output file names")
    parser.add_argument("--output-dir", default=".", help="output directory; the shards go to its shards subdirectory")
    parser.add_argument("--single-end", action="store_true", help="single-end reads (default: paired-end)")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="seed of the read-name hash; must differ from the seed of an earlier samtools view --subsample",
    )
    parser.add_argument("--threads", type=int, default=1, help="number of cpus")
    return parser.parse_args(argv[1:])


def run(argv: list[str]) -> None:
    args = parse_args(argv)
    split_reads_for_alignment(
        args.input,
        args.reads_per_shard,
        args.output_prefix,
        args.output_dir,
        paired_end=not args.single_end,
        seed=args.seed,
        threads=args.threads,
    )


def main() -> None:
    run(sys.argv)


if __name__ == "__main__":
    main()
