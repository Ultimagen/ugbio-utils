import os
import shutil
import subprocess
from pathlib import Path

import pysam
import pytest
from ugbio_core.split_reads_for_alignment import (
    ReadCounts,
    check_split,
    count_reads,
    main,
    number_of_shards,
    run_together,
    split_commands,
    split_reads_for_alignment,
)

HEADER = pysam.AlignmentHeader.from_text("@HD\tVN:1.6\tSO:unknown\n@RG\tID:rg1\tSM:s1\n")


def record(name, flag, rg=None):
    read = pysam.AlignedSegment(HEADER)
    read.query_name = name
    read.flag = flag
    read.query_sequence = "ACGT"
    read.query_qualities = pysam.qualitystring_to_array("IIII")
    if rg:
        read.set_tag("rg", rg)
    return read


def write_bam(path, records):
    with pysam.AlignmentFile(path, "wb", header=HEADER) as output:
        for read in records:
            output.write(read)
    return path


def read_bam(path):
    with pysam.AlignmentFile(path, check_sq=False) as handle:
        return [(read.query_name, read.flag) for read in handle]


@pytest.fixture
def paired_bam(tmp_path):
    """600 pairs, with an unpaired trimming failure after every 10th pair."""
    records = []
    for i in range(600):
        records += [record(f"read{i}", 77), record(f"read{i}", 141)]
        if i % 10 == 0:
            records.append(record(f"failed{i}", 4, "unmatched"))
    return write_bam(tmp_path / "paired.bam", records)


@pytest.fixture
def single_end_bam(tmp_path):
    """1000 single-end reads: every 10th failed trimming, and every 7th of the others has no rg tag."""
    records = [
        record(f"read{i}", 4, "unmatched" if i % 10 == 0 else None if i % 7 == 0 else "matched") for i in range(1000)
    ]
    return write_bam(tmp_path / "single.bam", records)


@pytest.mark.parametrize(("records", "expected"), [(0, 1), (1, 1), (100, 1), (101, 2), (1000, 10)])
def test_number_of_shards(records, expected):
    assert number_of_shards(records, 100) == expected


def test_number_of_shards_needs_a_positive_size():
    with pytest.raises(ValueError, match="at least 1"):
        number_of_shards(10, 0)


@pytest.mark.parametrize(("reads_per_shard", "n_shards"), [(5000, 1), (700, 2), (260, 5), (100, 13)])
def test_paired_end_split(tmp_path, paired_bam, reads_per_shard, n_shards):
    shards, unpaired = split_reads_for_alignment(paired_bam, reads_per_shard, "s", tmp_path / "out", threads=2)

    assert shards == [tmp_path / "out" / "shards" / f"s.shard_{i:04d}.bam" for i in range(n_shards)]
    assert unpaired == tmp_path / "out" / "s.unpaired.bam"
    source = read_bam(paired_bam)
    assert read_bam(unpaired) == [read for read in source if read[1] == 4]
    pairs = [read for read in source if read[1] != 4]
    order = {read: i for i, read in enumerate(pairs)}
    shard_reads = [read_bam(shard) for shard in shards]
    assert sorted((read for reads in shard_reads for read in reads), key=order.get) == pairs
    for reads in shard_reads:
        assert reads == sorted(reads, key=order.get)  # the input order is kept
        assert [name for name, _ in reads[::2]] == [name for name, _ in reads[1::2]]  # mates stay adjacent
    # the FIFOs and other temporary files are gone
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["s.unpaired.bam", "shards"]


def test_split_is_reproducible_and_depends_on_the_seed(tmp_path, paired_bam, monkeypatch):
    def first_shard(name, seed):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        return split_reads_for_alignment(paired_bam, 700, "s", seed=seed)[0][0].resolve()

    first, repeated, other_seed = first_shard("a", 1), first_shard("b", 1), first_shard("c", 2)
    assert first.read_bytes() == repeated.read_bytes()  # including the header
    assert read_bam(first) != read_bam(other_seed)


def test_single_end_split(tmp_path, single_end_bam):
    shards, unpaired = split_reads_for_alignment(single_end_bam, 300, "s", tmp_path / "out", paired_end=False)
    assert len(shards) == 4
    source = read_bam(single_end_bam)
    assert read_bam(unpaired) == source[::10]
    # reads without an rg tag are not failures
    assert sorted(read for shard in shards for read in read_bam(shard)) == sorted(set(source) - set(source[::10]))


def test_paired_reads_in_single_end_mode_fail(tmp_path, paired_bam):
    with pytest.raises(ValueError, match="has paired-end records"):
        split_reads_for_alignment(paired_bam, 5000, "s", tmp_path / "out", paired_end=False)


def test_orphan_mate_fails(tmp_path):
    bam = write_bam(tmp_path / "orphan.bam", [record("a", 77), record("a", 141), record("b", 77)])
    with pytest.raises(ValueError, match="does not hold whole pairs"):
        split_reads_for_alignment(bam, 5000, "s", tmp_path / "out")


def test_seed_of_an_upstream_subsampling_fails(tmp_path, paired_bam):
    """Reads that were kept because their hash is below 0.3 cannot fill the shards of higher hashes."""
    subsampled = tmp_path / "subsampled.bam"
    command = ["samtools", "view", "-b", "--subsample", "0.3", "--subsample-seed", "42", "-o", subsampled, paired_bam]
    subprocess.run(command, check=True)
    with pytest.raises(ValueError, match="same seed as an upstream subsampling"):
        split_reads_for_alignment(subsampled, 100, "s", tmp_path / "same_seed", seed=42)
    split_reads_for_alignment(subsampled, 100, "s", tmp_path / "other_seed", seed=43)


@pytest.mark.parametrize("failing_option", ["--subsample", "-f", "level=1"])
def test_failure_of_one_process_stops_the_others(tmp_path, paired_bam, monkeypatch, failing_option):
    """The other processes wait for the FIFOs of the failed one: they have to be stopped, or the step hangs."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "samtools"
    script.write_text(
        f'#!/bin/bash\n[[ "$*" == *"{failing_option}"* && "$*" == *fifos_* ]] && exit 7\n'
        f'exec {shutil.which("samtools")} "$@"\n'
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(subprocess.CalledProcessError) as error:
        split_reads_for_alignment(paired_bam, 260, "s", tmp_path / "out")
    assert error.value.returncode == 7
    assert not list((tmp_path / "out").glob("fifos*"))


def test_run_together_kills_the_remaining_processes(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    pid_file = tmp_path / "pid"
    waiting = ["bash", "-c", f"echo $$ > {pid_file}; cat {fifo}"]
    failing = ["bash", "-c", f"until [ -s {pid_file} ]; do sleep 0.1; done; exit 3"]
    with pytest.raises(subprocess.CalledProcessError):
        run_together([waiting, failing])
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_missing_input_fails(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        split_reads_for_alignment(tmp_path / "missing.bam", 100, "s", tmp_path / "out")


@pytest.mark.parametrize(("threads", "n_shards", "expected"), [(16, 1, "12"), (16, 5, "2"), (16, 40, "0"), (1, 1, "0")])
def test_spare_cpus_go_to_the_shard_compression(threads, n_shards, expected):
    shards = [Path(f"s{i}.bam") for i in range(n_shards)]
    commands, fifos = split_commands(
        "in.bam", shards, Path("u.bam"), Path("f"), paired_end=True, seed=1, threads=threads
    )
    writers = [command for command in commands if "bam,level=1" in command]
    assert len(writers) == n_shards
    assert {command[command.index("-@") + 1] for command in writers} == {expected}
    assert len(commands) == 2 + n_shards + (n_shards - 1)
    assert len(fifos) == len(set(fifos)) == 2 + 2 * (n_shards - 1)


def test_lost_records_fail():
    counts = {Path("a.bam"): ReadCounts(10, 5, 5), Path("b.bam"): ReadCounts(8, 4, 4)}
    check_split(20, counts, ReadCounts(2, 0, 0), paired_end=True)
    with pytest.raises(ValueError, match="21 records in, 20 records out"):
        check_split(21, counts, ReadCounts(2, 0, 0), paired_end=True)


def test_count_reads_includes_qc_failures(tmp_path):
    bam = write_bam(tmp_path / "x.bam", [record("a", 77), record("a", 141), record("b", 4 + 512)])
    assert count_reads(bam) == ReadCounts(total=3, read1=1, read2=1)


def test_command_line(tmp_path, single_end_bam, monkeypatch):
    monkeypatch.chdir(tmp_path)
    argv = ["split_reads_for_alignment", "--input", str(single_end_bam), "--reads-per-shard", "600"]
    monkeypatch.setattr("sys.argv", [*argv, "--output-prefix", "x", "--single-end", "--seed", "3", "--threads", "2"])
    main()
    assert sorted(path.name for path in Path("shards").iterdir()) == ["x.shard_0000.bam", "x.shard_0001.bam"]
    assert Path("x.unpaired.bam").exists()
