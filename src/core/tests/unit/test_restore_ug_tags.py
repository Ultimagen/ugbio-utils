import array
from collections import Counter

import pysam
import pytest
from ugbio_core.restore_ug_tags import build_header, main, restore_ug_tags, run, strip_converted_contigs

READ1 = "ACGTTGCAAC"
READ2 = "GGATCCTTAG"
CONTIGS = [("chr1", 1000), ("chr2", 500)]
MD5 = {"chr1": "a" * 32, "chr2": "b" * 32}
INPUT_HEADER = (
    "@HD\tVN:1.6\tSO:unknown\n"
    "@RG\tID:rg1\tSM:s1\tPM:V100\ttp:synthesis\n"
    "@PG\tID:trimmer\tPN:trimmer\n"
    "@PG\tID:samtools\tPN:samtools\tPP:trimmer\n"
    "@CO\tinput comment\n"
)
ALIGNED_HEADER = (
    "@SQ\tSN:chr1\tLN:1000\n"
    "@SQ\tSN:chr2\tLN:500\n"
    "@RG\tID:rg1\tSM:s1\n"
    "@PG\tID:bwa-mem2\tPN:bwa-mem2\n"
    "@PG\tID:samtools\tPN:samtools\tPP:bwa-mem2\n"
)


def reverse_complement(sequence):
    return sequence[::-1].translate(str.maketrans("ACGT", "TGCA"))


def record(name, flag, sequence, *, cigar=None, contig=-1, pos=-1, tags=()):
    """A BAM record; the base qualities are 1, 2, 3, ... along the stored sequence."""
    read = pysam.AlignedSegment()
    read.query_name = name
    read.flag = flag
    read.query_sequence = sequence
    read.query_qualities = array.array("B", range(1, len(sequence) + 1))
    read.reference_id = contig
    read.reference_start = pos
    if cigar:
        read.cigarstring = cigar
    for tag, value, value_type in tags:
        read.set_tag(tag, value, value_type=value_type)
    return read


def ug_tags(sequence, *, first=0):
    """The kinds of tags that the trimmer writes: per-base string and array, and per-read."""
    n = len(sequence)
    return [
        ("RG", "rg1", "Z"),
        ("tp", array.array("b", range(first, first + n)), None),
        ("t0", "".join(chr(ord("A") + i) for i in range(n)), "Z"),
        ("rq", 0.5, "f"),
        ("a3", 7, "i"),
    ]


def input_pair(name):
    return [
        record(name, 77, READ1, tags=ug_tags(READ1)),
        record(name, 141, READ2, tags=ug_tags(READ2, first=20)),
    ]


def write_bam(path, header, records):
    with pysam.AlignmentFile(path, "wb", header=pysam.AlignmentHeader.from_text(header)) as output:
        for read in records:
            output.write(read)
    return str(path)


@pytest.fixture
def ref_dict(tmp_path):
    path = tmp_path / "ref.dict"
    lines = [f"@SQ\tSN:{name}\tLN:{length}\tM5:{MD5[name]}\tUR:ref.fa" for name, length in CONTIGS]
    path.write_text("@HD\tVN:1.6\n" + "\n".join(lines) + "\n")
    return str(path)


@pytest.fixture
def restore(tmp_path, ref_dict):
    """Run restore_ug_tags on lists of records. Returns the output records and the counts."""

    def _restore(input_records, aligned_records, **kwargs):
        input_path = write_bam(tmp_path / "input.bam", INPUT_HEADER, input_records)
        aligned_path = write_bam(tmp_path / "aligned.bam", ALIGNED_HEADER, aligned_records)
        output_path = str(tmp_path / "output.bam")
        stats = restore_ug_tags(aligned_path, input_path, ref_dict, output_path, **kwargs)
        with pysam.AlignmentFile(output_path) as output:
            return list(output), stats

    return _restore


class TestTags:
    def test_paired_end_tags_follow_the_read_orientation(self, restore):
        aligned = [
            record("a", 99, READ1, cigar="10M", contig=0, pos=100, tags=[("NM", 0, "i")]),
            record("a", 147, reverse_complement(READ2), cigar="10M", contig=0, pos=200, tags=[("NM", 1, "i")]),
        ]
        (read1, read2), stats = restore(input_pair("a"), aligned)

        assert list(read1.get_tag("tp")) == list(range(10))
        assert read1.get_tag("t0") == "ABCDEFGHIJ"
        assert list(read2.get_tag("tp")) == list(range(29, 19, -1))
        assert read2.get_tag("t0") == "JIHGFEDCBA"
        for read, mismatches in ((read1, 0), (read2, 1)):
            assert read.get_tag("tp").typecode == "b"
            assert read.get_tag("rq", with_value_type=True) == (0.5, "f")
            assert read.get_tag("a3") == 7
            assert read.get_tag("NM") == mismatches
        assert (read1.flag, read1.reference_start, read1.query_sequence) == (99, 100, READ1)
        assert (read2.flag, read2.reference_start) == (147, 200)
        assert stats["templates"] == 1
        assert stats["aligned_records_written"] == 2
        assert stats["records_verified"] == 1

    def test_single_end(self, restore):
        reads = [record(name, 4, READ1, tags=ug_tags(READ1)) for name in ("a", "b")]
        aligned = [
            record("a", 16, reverse_complement(READ1), cigar="10M", contig=0, pos=5),
            record("b", 4, READ1),
        ]
        (read_a, read_b), stats = restore(reads, aligned, paired_end=False)
        assert read_a.get_tag("t0") == "JIHGFEDCBA"
        assert read_b.get_tag("t0") == "ABCDEFGHIJ"
        assert stats["templates"] == stats["input_records"] == 2

    def test_aligner_tags_are_kept_but_the_input_read_group_wins(self, restore):
        reads = [record("a", 4, READ1, tags=ug_tags(READ1))]
        aligned = [record("a", 0, READ1, cigar="10M", contig=0, pos=5, tags=[("RG", "other", "Z"), ("a3", 1, "i")])]
        (read,), _ = restore(reads, aligned, paired_end=False)
        assert read.get_tag("RG") == "rg1"
        assert read.get_tag("a3") == 1

    def test_records_without_all_bases_get_only_the_per_read_tags(self, restore):
        reads = [record("a", 4, READ1, tags=ug_tags(READ1))]
        aligned = [
            record("a", 0, READ1, cigar="6M4S", contig=0, pos=5),
            record("a", 2048, READ1[6:], cigar="6H4M", contig=1, pos=5),
            record("a", 256, READ1, cigar="10M", contig=1, pos=50),
        ]
        output, stats = restore(reads, aligned, paired_end=False)
        assert [read.has_tag("tp") for read in output] == [True, False, False]
        assert [read.has_tag("t0") for read in output] == [True, False, False]
        assert all(read.get_tag("rq") == 0.5 for read in output)
        assert [read.flag for read in output] == [0, 2048, 256]
        assert stats["records_with_per_read_tags_only"] == 2

    def test_per_base_tags_option(self, restore):
        reads = [record("a", 4, READ1, tags=ug_tags(READ1))]
        aligned = [record("a", 16, reverse_complement(READ1), cigar="10M", contig=0, pos=5)]
        (read,), _ = restore(reads, aligned, paired_end=False, per_base_tags=["tp"])
        assert list(read.get_tag("tp")) == list(range(9, -1, -1))
        assert read.get_tag("t0") == "ABCDEFGHIJ"

    def test_unpaired_records_of_paired_end_input_pass_through(self, restore):
        failure = record("bad", 4, READ1, tags=[("rg", "unmatched", "Z")])
        aligned = [record("a", 77, READ1), record("a", 141, READ2)]
        output, stats = restore([failure, *input_pair("a")], aligned)
        assert [(read.query_name, read.flag) for read in output] == [("bad", 4), ("a", 77), ("a", 141)]
        assert output[0].get_tag("rg") == "unmatched"
        assert stats["unpaired_input_records_passed_through"] == 1


class TestBwameth:
    def test_split_hits_become_supplementary(self, restore):
        reads = [record("a", 4, READ1, tags=ug_tags(READ1))]
        aligned = [
            record("a", 0, READ1, cigar="6M4S", contig=0, pos=5, tags=[("SA", "fchr2,6,+,6S4M,60,0;", "Z")]),
            record("a", 256, READ1[6:], cigar="6H4M", contig=1, pos=5, tags=[("SA", "rchr1,6,+,6M4S,60,0;", "Z")]),
            record("a", 256, READ1, cigar="10M", contig=1, pos=50),  # a true secondary alignment has no SA
        ]
        output, stats = restore(reads, aligned, paired_end=False, bwameth=True)
        assert [read.flag for read in output] == [0, 2048, 256]
        assert output[0].get_tag("SA") == "chr2,6,+,6S4M,60,0;"
        assert output[1].get_tag("SA") == "chr1,6,+,6M4S,60,0;"
        assert stats["secondary_split_hits_to_supplementary"] == 1

        output, _ = restore(reads, aligned, paired_end=False)
        assert [read.flag for read in output] == [0, 256, 256]
        assert output[0].get_tag("SA") == "fchr2,6,+,6S4M,60,0;"

    def test_unmapped_reverse_read_gets_the_sequence_that_matches_its_qualities(self, restore):
        aligned = [
            record("a", 89, reverse_complement(READ1), cigar="10M", contig=0, pos=100),
            record("a", 181, READ2, contig=0, pos=100),  # bwameth reverses only QUAL of the unmapped mate
        ]
        output, stats = restore(input_pair("a"), aligned, bwameth=True)
        assert output[1].query_sequence == reverse_complement(READ2)
        assert list(output[1].query_qualities) == list(range(1, 11))
        assert output[1].get_tag("t0") == "JIHGFEDCBA"
        assert stats["unmapped_reverse_seq_fixed"] == 1

    def test_strip_converted_contigs(self):
        stats = Counter()
        contigs = {"chr1", "chr2", "random"}
        value = "fchr1,+5,10M,0;rchr2,-7,10M,1;frandom,+1,10M,0;"
        assert strip_converted_contigs(value, contigs, stats, "XA") == "chr1,+5,10M,0;chr2,-7,10M,1;random,+1,10M,0;"
        assert not stats
        # a name without a prefix is kept, also when it starts with r
        assert strip_converted_contigs("random,+1,10M,0;", contigs, stats, "XA") == "random,+1,10M,0;"
        assert stats == {"unexpected_contig_in_XA": 1}


class TestHeader:
    def test_merged_header(self, ref_dict):
        text, renamed = build_header(ALIGNED_HEADER, INPUT_HEADER, ref_dict, "restore_ug_tags --input\tx")
        lines = text.splitlines()
        assert lines[0] == "@HD\tVN:1.6\tSO:unsorted\tGO:query"
        assert lines[1:3] == [f"@SQ\tSN:{name}\tLN:{length}\tM5:{MD5[name]}\tUR:ref.fa" for name, length in CONTIGS]
        assert lines[3] == "@RG\tID:rg1\tSM:s1\tPM:V100\ttp:reference"
        assert lines[4:8] == [
            "@PG\tID:trimmer\tPN:trimmer",
            "@PG\tID:samtools.in\tPN:samtools\tPP:trimmer",
            "@PG\tID:bwa-mem2\tPN:bwa-mem2",
            "@PG\tID:samtools\tPN:samtools\tPP:bwa-mem2",
        ]
        assert lines[8].startswith("@PG\tID:restore_ug_tags\tPN:restore_ug_tags\tVN:")
        assert lines[8].endswith("\tPP:samtools\tCL:restore_ug_tags --input x")
        assert lines[9:] == ["@CO\tinput comment"]
        assert renamed == {"samtools": "samtools.in"}

    @pytest.mark.parametrize("kept_first", [True, False])
    def test_new_program_id_is_not_another_input_id(self, ref_dict, kept_first):
        programs = ["@PG\tID:samtools.in\tPN:samtools\n", "@PG\tID:samtools\tPN:samtools\tPP:samtools.in\n"]
        input_header = "@RG\tID:rg1\n" + "".join(programs if kept_first else programs[::-1])
        text, renamed = build_header(ALIGNED_HEADER, input_header, ref_dict)
        ids = [line.split("\t")[1] for line in text.splitlines() if line.startswith("@PG")]
        assert len(ids) == len(set(ids))
        assert renamed == {"samtools": "samtools.in1"}
        assert "@PG\tID:samtools.in1\tPN:samtools\tPP:samtools.in\n" in text

    def test_renamed_program_ids_stay_unique(self, ref_dict):
        input_header = (
            "@RG\tID:rg1\n"
            "@PG\tID:samtools\n"
            "@PG\tID:restore_ug_tags\tPP:samtools\n"
            "@PG\tID:samtools.1\tPP:restore_ug_tags\n"
        )
        aligned_header = ALIGNED_HEADER + "@PG\tID:samtools.in\n"
        text, renamed = build_header(aligned_header, input_header, ref_dict)
        assert renamed == {"samtools": "samtools.in1", "restore_ug_tags": "restore_ug_tags.in"}
        assert "@PG\tID:restore_ug_tags.in\tPP:samtools.in1\n@PG\tID:samtools.1\tPP:restore_ug_tags.in\n" in text
        ids = [line.split("\t")[1] for line in text.splitlines() if line.startswith("@PG")]
        assert len(ids) == len(set(ids))

    @pytest.mark.parametrize(
        ("aligned_header", "input_header", "message"),
        [
            (ALIGNED_HEADER.replace("LN:500", "LN:501"), INPUT_HEADER, "differ from the aligned BAM header"),
            (ALIGNED_HEADER, "@HD\tVN:1.6\n", "no @RG line"),
            (ALIGNED_HEADER.replace("ID:rg1", "ID:rg2"), INPUT_HEADER, "rg2"),
        ],
    )
    def test_mismatching_headers_fail(self, ref_dict, aligned_header, input_header, message):
        with pytest.raises(ValueError, match=message):
            build_header(aligned_header, input_header, ref_dict)


class TestMismatchingFiles:
    @pytest.mark.parametrize(
        ("aligned", "message"),
        [
            ([("a", 77, READ1), ("a", 141, READ2)], "ended before input read b"),
            ([("b", 77, READ1), ("b", 141, READ2)], "read name mismatch: input a, aligned b"),
            (
                [(name, flag, seq) for name in "abc" for flag, seq in ((77, READ1), (141, READ2))],
                "records after the input ended: c",
            ),
            ([("a", 77, READ2), ("a", 141, READ2)], "SEQ of aligned record a"),
            ([("a", 4, READ1)], "neither 0x40 nor 0x80"),
        ],
    )
    def test_aligned_records_that_do_not_match_fail(self, restore, aligned, message):
        with pytest.raises(ValueError, match=message):
            restore([*input_pair("a"), *input_pair("b")], [record(*args) for args in aligned])

    @pytest.mark.parametrize(
        ("reads", "paired_end", "message"),
        [
            ([("a", 77, READ1)], True, "not followed by its mate"),
            ([("a", 77, READ1), ("b", 141, READ2)], True, "not followed by its mate"),
            ([("a", 141, READ2), ("a", 77, READ1)], True, "not followed by its mate"),
            ([("a", 256, READ1)], True, "secondary/supplementary"),
            ([("a", 77, READ1), ("a", 141, READ2)], False, "single-end input record a has the paired flag"),
        ],
    )
    def test_unexpected_input_records_fail(self, restore, reads, paired_end, message):
        with pytest.raises(ValueError, match=message):
            restore([record(*args) for args in reads], [], paired_end=paired_end)

    def test_paired_alignment_of_a_single_end_read_fails(self, restore):
        with pytest.raises(ValueError, match="of a single-end read has the paired flag"):
            restore([record("a", 4, READ1)], [record("a", 77, READ1)], paired_end=False)


def test_command_line(tmp_path, ref_dict, monkeypatch):
    aligned = [record("a", 256 + 64 + 1, READ1, cigar="10M", contig=0, pos=5, tags=[("SA", "fchr2,1,+,10M,0,0;", "Z")])]
    argv = [
        "restore_ug_tags",
        *("--aligned", write_bam(tmp_path / "aligned.bam", ALIGNED_HEADER, aligned)),
        *("--input", write_bam(tmp_path / "input.bam", INPUT_HEADER, input_pair("a"))),
        *("--dict", ref_dict, "--output", str(tmp_path / "out.bam"), "--stats", str(tmp_path / "stats.tsv")),
        "--bwameth",
    ]
    monkeypatch.setattr("sys.argv", argv)
    main()
    stats = dict(line.split("\t") for line in (tmp_path / "stats.tsv").read_text().splitlines())
    assert stats["aligned_records_written"] == "1"
    assert stats["secondary_split_hits_to_supplementary"] == "1"
    assert "seconds" in stats
    with pysam.AlignmentFile(str(tmp_path / "out.bam")) as output:
        assert output.header.to_dict()["PG"][-1]["CL"].startswith("restore_ug_tags --aligned ")

    with pytest.raises(ValueError, match="single-end input record"):
        run([*argv, "--single-end"])
