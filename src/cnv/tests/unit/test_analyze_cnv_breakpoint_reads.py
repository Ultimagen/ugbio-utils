"""Tests for analyze_cnv_breakpoint_reads module."""

import os
import tempfile
from pathlib import Path

import pysam
import pytest
from ugbio_cnv import analyze_cnv_breakpoint_reads
from ugbio_cnv.analyze_cnv_breakpoint_reads import (
    MIN_PAIR_MAPPING_QUALITY,
    MIN_PAIR_SPAN,
    MIN_RF_GAP,
    PAIR_READ_GROUP,
    _collect_fragments_from_region,
    _FragmentEvidence,
    _mate_aware_key,
    _summarize_fragments,
    analyze_cnv_breakpoints,
    analyze_interval_breakpoints,
    check_pair_cnv_consistency,
    check_read_cnv_consistency,
    create_bam_header,
    get_parser,
    get_supplementary_alignments,
    junction_svtype,
    pair_svtype,
)


@pytest.fixture
def temp_vcf_file():
    """Create a temporary VCF file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False) as f:
        # Write VCF header matching dummy.fasta (10Kb per chromosome)
        f.write("##fileformat=VCFv4.2\n")
        f.write("##contig=<ID=chr1,length=10000>\n")
        f.write("##contig=<ID=chr2,length=10000>\n")
        f.write('##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of structural variant">\n')
        f.write('##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the variant">\n')
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        # Add three CNV variants (positions within 10Kb chromosome limits)
        f.write("chr1\t1001\t.\tN\t<DUP>\t.\tPASS\tSVTYPE=DUP;END=2000\n")
        f.write("chr1\t5001\t.\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=6000\n")
        f.write("chr2\t3001\t.\tN\t<DUP>\t.\tPASS\tSVTYPE=DUP;END=4000\n")
        temp_path = f.name
    yield temp_path
    Path(temp_path).unlink()


@pytest.fixture
def dummy_fasta_file():
    """Return path to the dummy FASTA file in resources."""
    resources_dir = Path(__file__).parent.parent / "resources"
    return str(resources_dir / "dummy.fasta")


@pytest.fixture
def temp_bam_file():
    """Create a temporary BAM file for testing."""
    with tempfile.NamedTemporaryFile(suffix=".bam", delete=False) as f:
        temp_path = f.name

    # Create a simple BAM file with header matching dummy.fasta (10Kb per chromosome)
    header = {
        "HD": {"VN": "1.0"},
        "SQ": [
            {"SN": "chr1", "LN": 10000},
            {"SN": "chr2", "LN": 10000},
        ],
    }

    with pysam.AlignmentFile(temp_path, "wb", header=header) as outf:
        # Create test reads with split alignments (SA tags)
        # Note: reads must be in sorted order for indexing
        # Interval: 1000-2000, cushion: 100
        # Start region: 900-1100, End region: 1900-2100

        # Read with deletion evidence: first part (right clip) BEFORE second part (left clip)
        # First part at position 950 (start region) with right clip, second part at position 2050
        # (end region) with left clip
        # Write reads in coordinate-sorted order for proper BAM indexing
        # Position 950: read2 (primary) and read1_supp (supplementary)
        # Position 2050: read1 (primary) and read2_supp (supplementary)

        # Read with deletion evidence: first part (right clip) BEFORE second part (left clip)
        # First part at position 950 (start region) with right clip, second part at position 2050
        # (end region) with left clip
        read2 = pysam.AlignedSegment()
        read2.query_name = "read2"
        read2.query_sequence = (
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"  # 80 bases
        )
        read2.reference_id = 0  # chr1
        read2.reference_start = 950
        read2.cigartuples = [(0, 50), (4, 30)]  # 50M30S - right soft clip (first part)
        read2.is_reverse = False
        # SA tag: second part at chr1:2051 (1-based), with left clip (30S50M)
        read2.set_tag("SA", "chr1,2051,+,30S50M,60,0;")
        outf.write(read2)

        # Supplementary alignment for read1 (at position 950)
        read1_supp = pysam.AlignedSegment()
        read1_supp.query_name = "read1"
        read1_supp.query_sequence = (
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"  # 80 bases
        )
        read1_supp.reference_id = 0  # chr1
        read1_supp.reference_start = 950
        read1_supp.cigartuples = [(4, 30), (0, 50)]  # 30S50M - left soft clip (second part)
        read1_supp.is_reverse = False
        read1_supp.is_supplementary = True
        # SA tag: pointing back to primary at chr1:2051 (1-based)
        read1_supp.set_tag("SA", "chr1,2051,+,50M30S,60,0;")
        outf.write(read1_supp)

        # Read with duplication evidence: first part (right clip) AFTER second part (left clip)
        # First part at position 2050 (end region) with right clip, second part at position 950
        # (start region) with left clip
        read1 = pysam.AlignedSegment()
        read1.query_name = "read1"
        read1.query_sequence = (
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"  # 80 bases
        )
        read1.reference_id = 0  # chr1
        read1.reference_start = 2050
        read1.cigartuples = [(0, 50), (4, 30)]  # 50M30S - right soft clip (first part)
        read1.is_reverse = False
        # SA tag: second part at chr1:951 (1-based), with left clip (30S50M)
        read1.set_tag("SA", "chr1,951,+,30S50M,60,0;")
        outf.write(read1)

        # Supplementary alignment for read2 (at position 2050)
        read2_supp = pysam.AlignedSegment()
        read2_supp.query_name = "read2"
        read2_supp.query_sequence = (
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"  # 80 bases
        )
        read2_supp.reference_id = 0  # chr1
        read2_supp.reference_start = 2050
        read2_supp.cigartuples = [(4, 30), (0, 50)]  # 30S50M - left soft clip (second part)
        read2_supp.is_reverse = False
        read2_supp.is_supplementary = True
        # SA tag: pointing back to primary at chr1:951 (1-based)
        read2_supp.set_tag("SA", "chr1,951,+,50M30S,60,0;")
        outf.write(read2_supp)

    # Index the BAM file
    pysam.index(temp_path)

    yield temp_path
    Path(temp_path).unlink()
    Path(temp_path + ".bai").unlink(missing_ok=True)


def test_get_supplementary_alignments(temp_bam_file):
    """Test parsing SA tag."""
    read = pysam.AlignedSegment()
    read.query_name = "test_read"
    read.set_tag("SA", "chr1,1000,+,50M30S,60,0;chr1,2000,-,30S50M,60,0;")

    # Open a real alignment file for the function signature
    supp_alns = get_supplementary_alignments(read)

    assert len(supp_alns) == 2
    # First: 50M means +50 on reference, 30S on right, + strand
    assert supp_alns[0] == ("chr1", 999, 1049, False, True, False)  # 0-based, no left clip, has right clip, forward
    # Second: 30S on left, 50M means +50 on reference, - strand
    assert supp_alns[1] == ("chr1", 1999, 2049, True, False, True)  # 0-based, has left clip, no right clip, reverse


def test_check_read_cnv_consistency_duplication():
    """Test duplication detection logic."""
    # Create a header for the mock read
    header = {
        "HD": {"VN": "1.0"},
        "SQ": [{"SN": "chr1", "LN": 100000}],
    }

    # Create a mock read (primary alignment) - first part with right clip at position 2050
    # Interval: 1000-2000, cushion: 100
    # Start region: 900-1100, End region: 1900-2100
    read = pysam.AlignedSegment(header=pysam.AlignmentHeader.from_dict(header))
    read.query_name = "test_read"
    read.query_sequence = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"  # 80 bases
    read.reference_id = 0  # chr1
    read.reference_start = 2050  # First part at end region (later position)
    read.cigartuples = [(0, 50), (4, 30)]  # 50M30S - right soft clip (first part)
    read.is_reverse = False
    read.is_unmapped = False
    read.is_secondary = False
    read.is_supplementary = False

    # Supplementary alignment - second part with left clip at earlier position in start region
    # Second part (left clip) at earlier position than first part -> duplication
    # Primary is near END (2050), supplementary is near START (950)
    # Same strand (forward) as primary
    supplementary_alns = [("chr1", 950, 1000, True, False, False)]  # has left clip, no right clip, forward

    # First part (2050) > Second part (950) -> duplication
    is_dup, is_del, insert_size = check_read_cnv_consistency(read, 1000, 2000, 100, supplementary_alns)
    assert is_dup is True
    assert is_del is False
    assert insert_size is not None
    assert insert_size > 0


def test_check_read_cnv_consistency_deletion():
    """Test deletion detection logic."""
    # Create a header for the mock read
    header = {
        "HD": {"VN": "1.0"},
        "SQ": [{"SN": "chr1", "LN": 100000}],
    }

    # Create a mock read (primary alignment) - first part with right clip at position 950
    # Interval: 1000-2000, cushion: 100
    # Start region: 900-1100, End region: 1900-2100
    read = pysam.AlignedSegment(header=pysam.AlignmentHeader.from_dict(header))
    read.query_name = "test_read"
    read.query_sequence = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"  # 80 bases
    read.reference_id = 0  # chr1
    read.reference_start = 950  # First part at start region (earlier position)
    read.cigartuples = [(0, 50), (4, 30)]  # 50M30S - right soft clip (first part)
    read.is_reverse = False
    read.is_unmapped = False
    read.is_secondary = False
    read.is_supplementary = False

    # Supplementary alignment - second part with left clip at later position in end region
    # Second part (left clip) at later position than first part -> deletion
    # Primary is near START (950), supplementary is near END (2050)
    # Same strand (forward) as primary
    supplementary_alns = [("chr1", 2050, 2100, True, False, False)]  # has left clip, no right clip, forward

    # First part (950) < Second part (2050) -> deletion
    is_dup, is_del, insert_size = check_read_cnv_consistency(read, 1000, 2000, 100, supplementary_alns)
    assert is_dup is False
    assert is_del is True
    assert insert_size is not None
    assert insert_size > 0


@pytest.mark.parametrize(
    ("is_reverse", "mate_is_reverse", "pos", "mate_pos", "tlen", "expected"),
    [
        (False, True, 1000, 2000, 1150, "DEL"),  # FR
        (True, False, 2000, 1000, -1150, "DEL"),  # FR, seen from the right mate
        (False, True, 1000, 1500, 650, None),  # FR below the span floor
        (True, False, 1000, 2000, 1150, "DUP"),  # RF
        (False, True, 2000, 1000, -1150, "DUP"),  # RF, seen from the right mate
        (False, False, 1000, 2000, 1150, None),  # same strand
        (True, False, 1000, 1000, 150, None),  # mates not orderable
    ],
)
def test_pair_svtype(is_reverse, mate_is_reverse, pos, mate_pos, tlen, expected):
    kw = {"is_reverse": is_reverse, "mate_is_reverse": mate_is_reverse, "pos": pos, "mate_pos": mate_pos}
    assert pair_svtype(**kw, tlen=tlen, min_del_span=800) == expected


def test_junction_svtype():
    assert junction_svtype(1000, 2000) == "DEL"
    assert junction_svtype(2000, 1000) == "DUP"
    assert junction_svtype(1000, 1000) is None


def test_pair_svtype_duplication_floors():
    kw = {"is_reverse": True, "mate_is_reverse": False, "pos": 1000}
    assert pair_svtype(**kw, mate_pos=1040, tlen=190, min_dup_gap=50) is None  # overlapping short fragment
    assert pair_svtype(**kw, mate_pos=1060, tlen=210, min_dup_gap=50) == "DUP"
    assert pair_svtype(**kw, mate_pos=1600, tlen=750, min_dup_span=800) is None
    assert pair_svtype(**kw, mate_pos=1700, tlen=850, min_dup_span=800) == "DUP"


def test_analyze_interval_breakpoints(temp_bam_file):
    """Test interval analysis."""
    with pysam.AlignmentFile(temp_bam_file, "rb") as bam:
        evidence = analyze_interval_breakpoints(bam, "chr1", 1000, 2000, 100)

        assert evidence.chrom == "chr1"
        assert evidence.start == 1000
        assert evidence.end == 2000
        # We expect 2 reads total (one dup, one del)
        assert evidence.total_reads == 2
        assert evidence.duplication_reads == 1
        assert evidence.deletion_reads == 1


def test_analyze_interval_breakpoints_scans_both_breakpoint_windows():
    """Regression test: ensure both breakpoint windows are scanned.

    This catches a pysam iterator bug where chaining two ``fetch`` iterators from
    the same handle can skip the first iterator unless independent iterators are
    requested. The synthetic interval below has CNV-supporting SA evidence only
    in the START breakpoint window.
    """
    with tempfile.NamedTemporaryFile(suffix=".bam", delete=False) as bam_f:
        bam_path = bam_f.name

    header = {
        "HD": {"VN": "1.0"},
        "SQ": [
            {"SN": "chr1", "LN": 10000},
        ],
    }

    try:
        with pysam.AlignmentFile(bam_path, "wb", header=header) as bam_out:
            # START window read with SA evidence into END window.
            split_read = pysam.AlignedSegment()
            split_read.query_name = "split_read"
            split_read.query_sequence = (
                "ACGTACGTACGTACGTACGTACGTACGTACGT" "ACGTACGTACGTACGTACGTACGTACGTACGT" "ACGTACGTACGTACGT"
            )
            split_read.reference_id = 0
            split_read.reference_start = 950  # START window for interval 1000-2000, cushion=100
            split_read.cigartuples = [(0, 50), (4, 30)]  # first part: right soft clip
            split_read.is_reverse = False
            split_read.set_tag("SA", "chr1,2051,+,30S50M,60,0;")
            bam_out.write(split_read)

            # Non-SA read in END window to ensure second window has content.
            end_only_read = pysam.AlignedSegment()
            end_only_read.query_name = "end_only_read"
            end_only_read.query_sequence = "A" * 80
            end_only_read.reference_id = 0
            end_only_read.reference_start = 1950
            end_only_read.cigartuples = [(0, 80)]
            end_only_read.is_reverse = False
            bam_out.write(end_only_read)

        pysam.index(bam_path)

        with pysam.AlignmentFile(bam_path, "rb") as bam_in:
            evidence = analyze_interval_breakpoints(bam_in, "chr1", 1000, 2000, 100)

        assert evidence.total_reads == 2
        assert evidence.duplication_reads == 0
        assert evidence.deletion_reads == 1
    finally:
        Path(bam_path).unlink(missing_ok=True)
        Path(bam_path + ".bai").unlink(missing_ok=True)


def test_collect_fragments_from_region_reads_each_window_before_the_next_fetch(monkeypatch):
    """Both breakpoint windows count, although a new fetch on the same handle invalidates the previous iterator."""

    class FakeAlignmentFile:
        """Fake alignment file whose fetch invalidates prior iterators unless multiple_iterators=True."""

        def __init__(self, start_reads, end_reads):
            self.start_reads = start_reads
            self.end_reads = end_reads
            self._active_state = None

        def fetch(self, chrom, start, end, *, multiple_iterators=False):  # noqa: ARG002
            reads = self.start_reads if start < 1500 else self.end_reads
            if multiple_iterators:
                return iter(reads)

            state = object()
            self._active_state = state

            def _iter_reads():
                if self._active_state is not state:
                    return
                yield from reads

            return _iter_reads()

    start_read = pysam.AlignedSegment()
    start_read.query_name = "start_read"
    start_read.reference_id = 0
    start_read.reference_start = 950
    start_read.cigartuples = [(0, 50), (4, 30)]

    end_read = pysam.AlignedSegment()
    end_read.query_name = "end_read"
    end_read.reference_id = 0
    end_read.reference_start = 1950
    end_read.cigartuples = [(0, 80)]

    fake_alignment_file = FakeAlignmentFile([start_read], [end_read])

    monkeypatch.setattr(
        "ugbio_cnv.analyze_cnv_breakpoint_reads._get_fragment_votes",
        lambda read, interval, min_pair_span, min_pair_mapping_quality: [],  # noqa: ARG005
    )

    evidence = _collect_fragments_from_region(
        fake_alignment_file,
        "chr1",
        1000,
        2000,
        100,
        (900, 1100, 1900, 2100),
        MIN_PAIR_SPAN,
        MIN_PAIR_MAPPING_QUALITY,
    )

    # Both breakpoint windows were read: each read is one (non-voting) fragment
    assert evidence.total_reads == 2


def test_analyze_cnv_breakpoints(temp_bam_file, temp_vcf_file, dummy_fasta_file):
    """Test full analysis workflow with VCF output."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False) as output_f:
        output_vcf_path = output_f.name

    try:
        # Run analysis
        analyze_cnv_breakpoints(
            bam_file=temp_bam_file,
            vcf_file=temp_vcf_file,
            reference_fasta=dummy_fasta_file,
            cushion=100,
            output_file=output_vcf_path,
        )

        # Read and verify output VCF
        vcf = pysam.VariantFile(output_vcf_path)

        # Check that INFO fields are added
        assert "CNV_DUP_READS" in vcf.header.info
        assert "CNV_DEL_READS" in vcf.header.info
        assert "CNV_TOTAL_READS" in vcf.header.info
        assert "CNV_DUP_FRAC" in vcf.header.info
        assert "CNV_DEL_FRAC" in vcf.header.info
        assert "DUP_READS_MEDIAN_INSERT_SIZE" in vcf.header.info
        assert "DEL_READS_MEDIAN_INSERT_SIZE" in vcf.header.info

        # Collect records
        records = list(vcf)
        assert len(records) == 3  # Three variants in the VCF file

        # Check first record (chr1:1001-2000)
        first_record = records[0]
        assert first_record.chrom == "chr1"
        assert first_record.start == 1000  # VCF is 1-based, pysam converts to 0-based
        assert first_record.stop == 2000
        assert "CNV_DUP_READS" in first_record.info
        assert "CNV_DEL_READS" in first_record.info
        assert "CNV_TOTAL_READS" in first_record.info
        assert first_record.info["CNV_TOTAL_READS"] == 2
        assert first_record.info["CNV_DUP_READS"] == 1
        assert first_record.info["CNV_DEL_READS"] == 1

        vcf.close()
    finally:
        Path(output_vcf_path).unlink(missing_ok=True)


def test_analyze_cnv_breakpoints_real_data():
    """Test with real duplication and deletion data from resources."""

    # Get path to resources directory
    resources_dir = Path(__file__).parent.parent / "resources"

    # Test duplication
    dup_bam_file = os.path.join(resources_dir, "duplication.bam")
    dup_bed_file = os.path.join(resources_dir, "duplication.bed")

    # Verify files exist
    assert os.path.exists(dup_bam_file), f"BAM file not found: {dup_bam_file}"
    assert os.path.exists(dup_bed_file), f"BED file not found: {dup_bed_file}"

    # Create a temporary VCF file from the BED file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False) as dup_vcf_f:
        dup_vcf_file = dup_vcf_f.name
        # Write VCF header
        dup_vcf_f.write("##fileformat=VCFv4.2\n")
        dup_vcf_f.write("##contig=<ID=chr2,length=1000000000>\n")
        dup_vcf_f.write('##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of structural variant">\n')
        dup_vcf_f.write('##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the variant">\n')
        dup_vcf_f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")

        # Read BED file and convert to VCF
        with open(dup_bed_file) as bed_f:
            for line in bed_f:
                parts = line.strip().split("\t")
                chrom, start, end = parts[0], int(parts[1]), int(parts[2])
                # VCF is 1-based
                dup_vcf_f.write(f"{chrom}\t{start+1}\t.\tN\t<DUP>\t.\tPASS\tSVTYPE=DUP;END={end}\n")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False) as dup_output_f:
        dup_output_vcf = dup_output_f.name

    # Use Homo_sapiens_assembly38.fasta.fai location to find reference
    # For this test, we use a minimal reference - the BAM contains reference info
    reference_fasta = os.path.join(resources_dir, "chr19.fasta")

    try:
        # Run analysis on duplication
        analyze_cnv_breakpoints(
            bam_file=dup_bam_file,
            vcf_file=dup_vcf_file,
            reference_fasta=reference_fasta,
            cushion=1000,
            output_file=dup_output_vcf,
        )

        # Read output VCF
        dup_vcf = pysam.VariantFile(dup_output_vcf)
        records = list(dup_vcf)
        dup_vcf.close()

        # Should have one interval
        assert len(records) == 1

        # Check the interval
        dup_record = records[0]
        assert dup_record.chrom == "chr2"
        assert dup_record.start == 122526000  # 0-based
        assert dup_record.stop == 122537000

        # Should have at least 10 reads consistent with duplication
        assert (
            dup_record.info["CNV_DUP_READS"] >= 10
        ), f"Expected at least 10 duplication reads, but found {dup_record.info['CNV_DUP_READS']}"

        # Check insert size statistics are present when there are supporting reads
        if dup_record.info["CNV_DUP_READS"] >= 1:
            assert "DUP_READS_MEDIAN_INSERT_SIZE" in dup_record.info

    finally:
        Path(dup_vcf_file).unlink(missing_ok=True)
        Path(dup_output_vcf).unlink(missing_ok=True)

    # Test deletion
    del_bam_file = os.path.join(resources_dir, "deletion.bam")
    del_bed_file = os.path.join(resources_dir, "deletion.bed")

    # Verify files exist
    assert os.path.exists(del_bam_file), f"BAM file not found: {del_bam_file}"
    assert os.path.exists(del_bed_file), f"BED file not found: {del_bed_file}"

    # Create a temporary VCF file from the BED file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False) as del_vcf_f:
        del_vcf_file = del_vcf_f.name
        # Write VCF header
        del_vcf_f.write("##fileformat=VCFv4.2\n")
        del_vcf_f.write("##contig=<ID=chr1,length=1000000000>\n")
        del_vcf_f.write('##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of structural variant">\n')
        del_vcf_f.write('##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the variant">\n')
        del_vcf_f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")

        # Read BED file and convert to VCF
        with open(del_bed_file) as bed_f:
            for line in bed_f:
                parts = line.strip().split("\t")
                chrom, start, end = parts[0], int(parts[1]), int(parts[2])
                # VCF is 1-based
                del_vcf_f.write(f"{chrom}\t{start+1}\t.\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END={end}\n")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False) as del_output_f:
        del_output_vcf = del_output_f.name

    try:
        # Run analysis on deletion
        analyze_cnv_breakpoints(
            bam_file=del_bam_file,
            vcf_file=del_vcf_file,
            reference_fasta=reference_fasta,
            cushion=1000,
            output_file=del_output_vcf,
        )

        # Read output VCF
        del_vcf = pysam.VariantFile(del_output_vcf)
        records = list(del_vcf)
        del_vcf.close()

        # Should have one interval
        assert len(records) == 1

        # Check the interval
        del_record = records[0]
        assert del_record.chrom == "chr1"
        assert del_record.start == 113069000  # 0-based
        assert del_record.stop == 113071000

        # Should have at least 10 reads consistent with deletion
        assert (
            del_record.info["CNV_DEL_READS"] >= 10
        ), f"Expected at least 10 deletion reads, but found {del_record.info['CNV_DEL_READS']}"

        # Check insert size statistics are present when there are supporting reads
        if del_record.info["CNV_DEL_READS"] >= 1:
            assert "DEL_READS_MEDIAN_INSERT_SIZE" in del_record.info

    finally:
        Path(del_vcf_file).unlink(missing_ok=True)
        Path(del_output_vcf).unlink(missing_ok=True)


def test_median_insert_size_none_values(temp_vcf_file, dummy_fasta_file):
    """Test that median insert size fields are set to 0.0 when no supporting reads are found.

    This is a regression test for a bug where missing insert size fields (None values)
    caused downstream filtering to crash with "Data matrix contains null in column 12".
    The fix ensures these fields are always present with 0.0 as the default value.
    """
    # Create a BAM file with NO reads (empty)
    with tempfile.NamedTemporaryFile(suffix=".bam", delete=False) as f:
        empty_bam_path = f.name

    # Create an empty BAM file with header
    header = {
        "HD": {"VN": "1.0"},
        "SQ": [
            {"SN": "chr1", "LN": 10000},
            {"SN": "chr2", "LN": 10000},
        ],
    }

    with pysam.AlignmentFile(empty_bam_path, "wb", header=header):
        pass  # Write header only, no reads

    # Index the empty BAM file
    pysam.index(empty_bam_path)

    # Create output VCF file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False) as output_f:
        output_vcf_path = output_f.name

    try:
        # Run analysis with empty BAM (no supporting reads)
        analyze_cnv_breakpoints(
            bam_file=empty_bam_path,
            vcf_file=temp_vcf_file,
            reference_fasta=dummy_fasta_file,
            cushion=100,
            output_file=output_vcf_path,
        )

        # Read and verify output VCF
        vcf = pysam.VariantFile(output_vcf_path)

        # Check that INFO fields are added to header
        assert "DUP_READS_MEDIAN_INSERT_SIZE" in vcf.header.info
        assert "DEL_READS_MEDIAN_INSERT_SIZE" in vcf.header.info

        # Collect records
        records = list(vcf)
        assert len(records) == 3  # Three variants in the VCF file

        # Check each record has the insert size fields set to 0.0 (not None).
        # Accessing missing keys in record.info will raise KeyError, ensuring
        # the test still fails if the fields are absent.
        for record in records:
            # Values must be 0.0 (not None)
            assert record.info["DUP_READS_MEDIAN_INSERT_SIZE"] == 0.0, (
                "Expected DUP_READS_MEDIAN_INSERT_SIZE=0.0, got " f"{record.info['DUP_READS_MEDIAN_INSERT_SIZE']}"
            )
            assert record.info["DEL_READS_MEDIAN_INSERT_SIZE"] == 0.0, (
                "Expected DEL_READS_MEDIAN_INSERT_SIZE=0.0, got " f"{record.info['DEL_READS_MEDIAN_INSERT_SIZE']}"
            )

        vcf.close()
    finally:
        Path(empty_bam_path).unlink(missing_ok=True)
        Path(empty_bam_path + ".bai").unlink(missing_ok=True)
        Path(output_vcf_path).unlink(missing_ok=True)


def test_analyze_cnv_breakpoints_with_bam_output(temp_bam_file, temp_vcf_file, dummy_fasta_file):
    """Test that split reads BAM output is written correctly with proper read groups."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False) as output_f:
        output_vcf_path = output_f.name

    with tempfile.NamedTemporaryFile(suffix=".bam", delete=False) as bam_f:
        output_bam_path = bam_f.name

    try:
        # Run analysis with BAM output
        analyze_cnv_breakpoints(
            bam_file=temp_bam_file,
            vcf_file=temp_vcf_file,
            reference_fasta=dummy_fasta_file,
            cushion=100,
            output_file=output_vcf_path,
            output_bam=output_bam_path,
        )

        # Read and verify output BAM
        with pysam.AlignmentFile(output_bam_path, "rb") as bam_out:
            # Check that header has read groups
            header_dict = bam_out.header.to_dict()
            assert "RG" in header_dict
            rg_ids = {rg["ID"] for rg in header_dict["RG"]}
            # Should have DUP and DEL read groups at minimum
            assert "DUP" in rg_ids
            assert "DEL" in rg_ids

            # Collect reads and their read groups
            reads = list(bam_out)
            assert len(reads) == 4  # Four reads: 2 primary + 2 supplementary
            assert {read.get_tag("RG") for read in reads} <= rg_ids  # every RG written is declared

            # Group reads by query_name
            reads_by_name = {}
            for read in reads:
                if read.query_name not in reads_by_name:
                    reads_by_name[read.query_name] = []
                reads_by_name[read.query_name].append(read)

            # Verify we have both read1 and read2
            assert "read1" in reads_by_name
            assert "read2" in reads_by_name

            # Verify each read has both primary and supplementary
            assert len(reads_by_name["read1"]) == 2  # Primary + supplementary
            assert len(reads_by_name["read2"]) == 2  # Primary + supplementary

            # Verify read groups and flags for each read
            for read_name, read_list in reads_by_name.items():
                primary_reads = [r for r in read_list if not r.is_supplementary]
                supplementary_reads = [r for r in read_list if r.is_supplementary]

                assert len(primary_reads) == 1, f"Expected 1 primary read for {read_name}"
                assert len(supplementary_reads) == 1, f"Expected 1 supplementary read for {read_name}"

                # Both primary and supplementary should have the same read group
                primary_rg = primary_reads[0].get_tag("RG")
                supp_rg = supplementary_reads[0].get_tag("RG")
                assert primary_rg == supp_rg, f"Read group mismatch for {read_name}"
                assert primary_rg in ("DUP", "DEL"), f"Invalid read group: {primary_rg}"

    finally:
        Path(output_vcf_path).unlink(missing_ok=True)
        Path(output_bam_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Paired-end (discordant read pair) evidence
# ---------------------------------------------------------------------------

PE_HEADER = {"HD": {"VN": "1.0"}, "SQ": [{"SN": "chr1", "LN": 10000}, {"SN": "chr2", "LN": 10000}]}
PE_SEQUENCE = "ACGT" * 20  # 80 bases

# Standard geometry for the paired-end tests: interval chr1:1000-2000 with cushion 100 gives a
# start window of 900-1100 and an end window of 1900-2100. A pair whose leftmost mate starts at
# 950 and whose span is 1050 therefore implies a right end of 2000, inside the end window.
PE_INTERVAL_START = 1000
PE_INTERVAL_END = 2000
PE_CUSHION = 100
PE_LEFT_START = 950
PE_RIGHT_START = 1950
PE_SPAN = 1050

# A longer interval, chr1:1000-6000, for the pair geometry tests
PE_LONG_INTERVAL_END = 6000
PE_OUTSIDE_RIGHT_START = 5950  # just past the end breakpoint


def _make_pe_mate(
    query_name,
    reference_start,
    *,
    is_read1=True,
    is_reverse=False,
    mate_reference_start=PE_RIGHT_START,
    mate_is_reverse=True,
    template_length=PE_SPAN,
    reference_id=0,
    mate_reference_id=0,
    cigartuples=None,
    mapping_quality=60,
    sa_tag=None,
    is_paired=True,
    mate_is_unmapped=False,
    is_supplementary=False,
    read_group="rg1",
):
    """Build one mate of a paired-end fragment as a pysam.AlignedSegment."""
    read = pysam.AlignedSegment(header=pysam.AlignmentHeader.from_dict(PE_HEADER))
    read.query_name = query_name
    read.query_sequence = PE_SEQUENCE
    read.reference_id = reference_id
    read.reference_start = reference_start
    read.cigartuples = cigartuples if cigartuples is not None else [(0, 80)]
    read.mapping_quality = mapping_quality
    read.is_paired = is_paired
    if is_paired:
        read.is_read1 = is_read1
        read.is_read2 = not is_read1
        read.mate_is_reverse = mate_is_reverse
        read.mate_is_unmapped = mate_is_unmapped
        read.next_reference_id = mate_reference_id
        read.next_reference_start = mate_reference_start
        read.template_length = template_length
    read.is_reverse = is_reverse
    read.is_supplementary = is_supplementary
    if sa_tag is not None:
        read.set_tag("SA", sa_tag)
    read.set_tag("RG", read_group, value_type="Z")
    return read


def _make_right_mate(query_name, **overrides):
    """Build the right-hand mate of the standard pair, i.e. the same fragment seen from 1950."""
    defaults = {
        "is_read1": False,
        "is_reverse": True,
        "mate_reference_start": PE_LEFT_START,
        "mate_is_reverse": False,
        "template_length": -PE_SPAN,
    }
    return _make_pe_mate(query_name, PE_RIGHT_START, **{**defaults, **overrides})


@pytest.fixture
def pe_bam_factory():
    """Return a factory that writes reads into an indexed temporary BAM and yields its path."""
    created = []

    def _factory(reads):
        with tempfile.NamedTemporaryFile(suffix=".bam", delete=False) as f:
            temp_path = f.name
        ordered = sorted(reads, key=lambda r: (r.reference_id, r.reference_start))
        with pysam.AlignmentFile(temp_path, "wb", header=PE_HEADER) as outf:
            for read in ordered:
                outf.write(read)
        pysam.index(temp_path)
        created.append(temp_path)
        return temp_path

    yield _factory

    for path in created:
        Path(path).unlink(missing_ok=True)
        Path(path + ".bai").unlink(missing_ok=True)


def _analyze(bam_file, chrom="chr1", start=PE_INTERVAL_START, end=PE_INTERVAL_END, cushion=PE_CUSHION):
    """Run analyze_interval_breakpoints over a BAM path."""
    with pysam.AlignmentFile(bam_file, "rb") as alignment_file:
        return analyze_interval_breakpoints(alignment_file, chrom, start, end, cushion)


def _check_pair(read, min_pair_span=MIN_PAIR_SPAN, start=PE_INTERVAL_START, end=PE_INTERVAL_END, cushion=PE_CUSHION):
    """Run check_pair_cnv_consistency with the standard geometry."""
    return check_pair_cnv_consistency(read, start, end, cushion, min_pair_span)


# --- pair classification ---------------------------------------------------


def test_check_pair_cnv_consistency_deletion():
    """An FR pair whose span is inflated across the interval is deletion evidence."""
    is_dup, is_del, insert_size = _check_pair(_make_pe_mate("frag", PE_LEFT_START))

    assert (is_dup, is_del) == (False, True)
    # The span is reported as-is; no library median is subtracted
    assert insert_size == PE_SPAN


def test_check_pair_cnv_consistency_deletion_from_right_mate():
    """Both mates of one discordant pair classify it identically."""
    is_dup, is_del, insert_size = _check_pair(_make_right_mate("frag"))

    assert (is_dup, is_del) == (False, True)
    assert insert_size == PE_SPAN


def test_check_pair_cnv_consistency_duplication_reports_the_span():
    """An everted (RF) pair is duplication evidence and its span is reported unmodified."""
    read = _make_pe_mate("frag", PE_LEFT_START, is_reverse=True, mate_is_reverse=False)

    is_dup, is_del, insert_size = _check_pair(read)

    assert (is_dup, is_del) == (True, False)
    # For a tandem duplication the everted span already approximates the duplicated length
    assert insert_size == PE_SPAN


def test_check_pair_cnv_consistency_duplication_from_right_mate():
    """The right-hand mate of an everted pair also reports duplication."""
    read = _make_right_mate("frag", is_reverse=False, mate_is_reverse=True)

    is_dup, is_del, insert_size = _check_pair(read)

    assert (is_dup, is_del) == (True, False)
    assert insert_size == PE_SPAN


def test_check_pair_cnv_consistency_ignores_same_strand_mates():
    """Same-strand mates are inversion-like and are not counted."""
    read = _make_pe_mate("frag", PE_LEFT_START, is_reverse=False, mate_is_reverse=False)

    assert _check_pair(read) == (False, False, None)


def test_check_pair_cnv_consistency_deletion_requires_minimum_span():
    """An FR pair with a span below the floor is not deletion evidence."""
    read = _make_pe_mate("frag", PE_LEFT_START)

    assert _check_pair(read, 5000) == (False, False, None)


def test_check_pair_cnv_consistency_duplication_has_no_span_floor():
    """
    An everted pair is duplication evidence whatever its span: it lies inside the duplicated copy, so a short
    duplication has only short everted pairs (the deletion floor would drop all of them).
    """
    read = _make_pe_mate("frag", PE_LEFT_START, is_reverse=True, mate_is_reverse=False)

    assert _check_pair(read, 5000) == (True, False, PE_SPAN)


def test_check_pair_cnv_consistency_short_duplication():
    """Everted pairs of a 600 bp duplication (span ~630 bp, below MIN_PAIR_SPAN) count as duplication evidence."""
    read = _make_pe_mate(
        "frag", PE_LEFT_START, is_reverse=True, mate_is_reverse=False, mate_reference_start=1500, template_length=630
    )

    assert _check_pair(read, end=1600) == (True, False, 630)


def test_check_pair_cnv_consistency_ignores_overlapping_short_fragment():
    """Mates starting within MIN_RF_GAP of each other read RF without a junction (fragment shorter than a read)."""
    read = _make_pe_mate(
        "frag", 1040, is_reverse=True, mate_is_reverse=False, mate_reference_start=1040 + MIN_RF_GAP, template_length=90
    )

    assert _check_pair(read, start=1100, end=1100) == (False, False, None)


def test_pair_span_gate_is_on_the_raw_span():
    """The deletion floor is compared against the template length, with nothing subtracted."""
    read = _make_pe_mate("frag", PE_LEFT_START)

    assert _check_pair(read, PE_SPAN + 1) == (False, False, None)
    assert _check_pair(read, PE_SPAN) == (False, True, PE_SPAN)


def test_pair_span_gate_boundary_at_the_default():
    """At the default floor a deletion pair spanning 799 is rejected and one spanning 800 counts; an everted pair
    spanning 799 is duplication evidence (no floor)."""
    short = {"start": 1000, "end": 1400, "cushion": 1500}
    below = _make_pe_mate("frag", PE_LEFT_START, mate_reference_start=1669, template_length=799)
    at = _make_pe_mate("frag", PE_LEFT_START, mate_reference_start=1670, template_length=800)
    everted = _make_pe_mate(
        "frag", PE_LEFT_START, is_reverse=True, mate_is_reverse=False, mate_reference_start=1669, template_length=799
    )

    assert _check_pair(below, **short) == (False, False, None)
    assert _check_pair(at, **short) == (False, True, 800)
    assert _check_pair(everted, **short) == (True, False, 799)


def test_pair_span_gate_bites_when_the_interval_is_short():
    """
    The floor only matters for intervals short relative to the cushion.

    A 400 bp interval against a 1500 bp cushion, so the floor and not bracketing decides.
    """
    short = {"start": 1000, "end": 1400, "cushion": 1500}

    below = _make_pe_mate("frag", PE_LEFT_START, mate_reference_start=1470, template_length=600)
    assert _check_pair(below, **short) == (False, False, None)

    above = _make_pe_mate("frag", PE_LEFT_START, mate_reference_start=1870, template_length=1000)
    assert _check_pair(above, **short) == (False, True, 1000)


def test_check_pair_cnv_consistency_ignores_pair_starting_outside_start_window():
    """The leftmost mate must start inside the start breakpoint window."""
    read = _make_pe_mate("frag", 500, template_length=1500)

    assert _check_pair(read) == (False, False, None)


def test_check_pair_cnv_consistency_ignores_pair_ending_outside_end_window():
    """The implied right end must land inside the end breakpoint window."""
    read = _make_pe_mate("frag", PE_LEFT_START, template_length=3000)

    assert _check_pair(read) == (False, False, None)


def test_check_pair_cnv_consistency_ignores_cross_contig_pair():
    """A pair whose mates are on different contigs is not DUP/DEL evidence for this interval."""
    read = _make_pe_mate("frag", PE_LEFT_START, mate_reference_id=1)

    assert _check_pair(read) == (False, False, None)


# --- pair geometry --------------------------------------------------------

_LONG = {"end": PE_LONG_INTERVAL_END}


def test_leftmost_mate_ending_past_the_junction_is_still_counted():
    """
    The leftmost mate may end past the start breakpoint; only start positions are tested.

    Mates overlap in 63.5% of proper pairs on production data, so this is the normal look of real evidence.
    """
    read = _make_pe_mate("frag", 1090, mate_reference_start=PE_OUTSIDE_RIGHT_START, template_length=4910)

    assert _check_pair(read, **_LONG) == (False, True, 4910)


def test_pair_with_both_mates_on_the_same_side_is_rejected():
    """A pair sitting entirely at the start breakpoint brackets nothing and is not evidence."""
    read = _make_pe_mate("frag", PE_LEFT_START, mate_reference_start=1000, template_length=130)

    assert _check_pair(read) == (False, False, None)


def test_check_pair_cnv_consistency_ignores_unmapped_mate():
    """A read whose mate is unmapped has no pair geometry."""
    read = _make_pe_mate("frag", PE_LEFT_START, mate_is_unmapped=True)

    assert _check_pair(read) == (False, False, None)


def test_check_pair_cnv_consistency_ignores_unpaired_read():
    """A single-end read never produces pair evidence."""
    read = _make_pe_mate("frag", PE_LEFT_START, is_paired=False)

    assert _check_pair(read) == (False, False, None)


def test_check_pair_cnv_consistency_ignores_zero_template_length():
    """A zero template length means the aligner did not report a fragment span."""
    read = _make_pe_mate("frag", PE_LEFT_START, template_length=0)

    assert _check_pair(read) == (False, False, None)


def test_check_pair_cnv_consistency_ignores_unorderable_mates():
    """Mates starting at the same position cannot be ordered, so orientation is uninterpretable."""
    read = _make_pe_mate("frag", PE_LEFT_START, mate_reference_start=PE_LEFT_START)

    assert _check_pair(read) == (False, False, None)


def test_check_pair_cnv_consistency_honours_mapping_quality_floor():
    """A read below the mapping quality floor contributes no pair evidence."""
    read = _make_pe_mate("frag", PE_LEFT_START, mapping_quality=10)

    assert _check_pair(read) == (False, False, None)


def test_check_pair_cnv_consistency_ignores_mate_mapping_quality_tag():
    """The floor applies to the alignment at hand; a mate MQ tag, if some tool wrote one, is not read."""
    read = _make_pe_mate("frag", PE_LEFT_START)
    read.set_tag("MQ", 5, value_type="i")

    assert _check_pair(read)[1] is True


# --- fragment-level counting ----------------------------------------------


def test_both_discordant_mates_count_as_one_fragment(pe_bam_factory):
    """One fragment casts one pair vote, however many of its alignments are discordant."""
    bam_file = pe_bam_factory([_make_pe_mate("frag", PE_LEFT_START), _make_right_mate("frag")])

    evidence = _analyze(bam_file)

    assert evidence.total_reads == 1
    assert evidence.deletion_pairs == 1
    assert evidence.duplication_pairs == 0
    assert evidence.del_median_pair_span == PE_SPAN
    # Pair evidence stays out of the split-read fields
    assert (evidence.deletion_reads, evidence.duplication_reads) == (0, 0)
    assert evidence.del_median_insert_size is None
    # Both mates enter the evidence BAM, under the pair read group
    assert len(evidence.supporting_reads) == 2
    assert {read_group for _, read_group in evidence.supporting_reads} == {PAIR_READ_GROUP}


def test_conflicting_mates_count_towards_denominator_only(pe_bam_factory):
    """A fragment whose mates disagree is counted in the total but in neither numerator."""
    left = _make_pe_mate("frag", PE_LEFT_START)  # FR from the left mate's view -> DEL
    right = _make_right_mate("frag", is_reverse=False, mate_is_reverse=True)  # everted -> DUP
    bam_file = pe_bam_factory([left, right])

    evidence = _analyze(bam_file)

    assert evidence.total_reads == 1
    assert evidence.deletion_reads == 0
    assert evidence.duplication_reads == 0
    # A fragment that casts no vote writes nothing to the evidence BAM
    assert evidence.supporting_reads == []


def test_fragment_with_split_and_pair_evidence_counts_in_both(pe_bam_factory):
    """A fragment with both kinds of evidence votes once in each; the BAM gets only its split alignment."""
    primary = _make_pe_mate(
        "frag",
        PE_LEFT_START,
        cigartuples=[(0, 50), (4, 30)],  # 50M30S - right clip, first part
        sa_tag="chr1,2051,+,30S50M,60,0;",
    )
    supplementary = _make_pe_mate(
        "frag",
        2050,
        cigartuples=[(4, 30), (0, 50)],
        sa_tag="chr1,951,+,50M30S,60,0;",
        is_supplementary=True,
    )
    bam_file = pe_bam_factory([primary, supplementary, _make_right_mate("frag")])

    evidence = _analyze(bam_file)

    assert evidence.total_reads == 1
    assert evidence.deletion_reads == 1
    assert evidence.deletion_pairs == 1
    assert len(evidence.del_insert_sizes) == 1
    assert evidence.del_pair_spans == [PE_SPAN]
    # Only the split alignment is written, under its label; the pair-supporting mate is not
    assert len(evidence.supporting_reads) == 1
    read, read_group = evidence.supporting_reads[0]
    assert read_group == "DEL"
    assert read.reference_start == PE_LEFT_START


def test_overlapping_breakpoint_windows_count_an_alignment_once(pe_bam_factory):
    """For a CNV shorter than 2*cushion the windows overlap; a read fetched twice votes once."""
    # Windows 900-1100 and 1000-1200 overlap; the primary at 1050-1100 is fetched by both
    primary = _make_pe_mate(
        "frag",
        1050,
        cigartuples=[(0, 50), (4, 30)],  # 50M30S - right clip, first part
        sa_tag="chr1,1001,+,50S30M,60,0;",  # second part before the first part -> DUP
        template_length=0,
    )
    supplementary = _make_pe_mate(
        "frag",
        1000,
        cigartuples=[(4, 50), (0, 30)],
        sa_tag="chr1,1051,+,50M30S,60,0;",
        is_supplementary=True,
        template_length=0,
    )
    bam_file = pe_bam_factory([primary, supplementary])

    evidence = _analyze(bam_file, start=1000, end=1100)

    assert evidence.total_reads == 1
    assert evidence.duplication_reads == 1
    assert evidence.dup_insert_sizes == [100]
    # Without the per-alignment dedup the doubly fetched read would be written twice
    assert len(evidence.supporting_reads) == 1


def test_read_reaching_into_disjoint_end_window_counts_once(pe_bam_factory):
    """A read overlapping both disjoint windows (900-1100, 1200-1400) is fetched twice but counted once."""
    primary = _make_pe_mate(
        "frag",
        1050,
        cigartuples=[(0, 40), (3, 120), (0, 10), (4, 30)],  # 40M120N10M30S - ends at 1220, right clip
        sa_tag="chr1,1301,+,50S30M,60,0;",  # second part after the first part -> DEL
        template_length=0,
    )
    bam_file = pe_bam_factory([primary])

    evidence = _analyze(bam_file, start=1000, end=1300)

    assert evidence.total_reads == 1
    assert evidence.deletion_reads == 1
    assert len(evidence.supporting_reads) == 1


def test_non_voting_fragments_do_not_allocate_evidence(pe_bam_factory, monkeypatch):
    """Only voting fragments allocate a _FragmentEvidence."""
    created = []

    class _CountingFragmentEvidence(_FragmentEvidence):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(analyze_cnv_breakpoint_reads, "_FragmentEvidence", _CountingFragmentEvidence)
    concordant = [
        _make_pe_mate(
            f"concordant{i}", PE_LEFT_START + i, mate_reference_start=PE_LEFT_START + 200 + i, template_length=300
        )
        for i in range(50)
    ]
    bam_file = pe_bam_factory([*concordant, _make_pe_mate("frag", PE_LEFT_START), _make_right_mate("frag")])

    evidence = _analyze(bam_file)

    assert evidence.total_reads == 51
    assert evidence.deletion_pairs == 1
    assert len(created) == 1  # only the discordant fragment, once for both of its mates


def test_late_voting_mate_keeps_fragment_order(pe_bam_factory):
    """A fragment that votes only through its later mate keeps its first-seen position."""
    a_left = _make_pe_mate("a", PE_LEFT_START, template_length=0)  # not analyzable, so "a" votes only via a_right
    a_right = _make_right_mate("a")
    b_left = _make_pe_mate("b", PE_LEFT_START + 10, mate_reference_start=PE_RIGHT_START + 10)
    bam_file = pe_bam_factory([a_left, b_left, a_right])

    evidence = _analyze(bam_file)

    assert evidence.total_reads == 2
    assert evidence.deletion_pairs == 2
    assert [read.query_name for read, _ in evidence.supporting_reads] == ["a", "b"]


# --- regressions for the two paired-end bugs ------------------------------


def test_mate2_split_evidence_is_detected(pe_bam_factory):
    """A fragment whose second mate carries the SA tag is no longer discarded.

    The single-end path keys processed reads on (query_name, read group), which both mates
    share, so the first mate fetched claimed the key and the SA-carrying mate was dropped.
    """
    # template_length is 0 on both mates so that only split-read evidence is exercised
    mate1 = _make_pe_mate("frag", PE_LEFT_START, template_length=0)
    mate2 = _make_pe_mate(
        "frag",
        2050,
        is_read1=False,
        cigartuples=[(0, 50), (4, 30)],
        sa_tag="chr1,951,+,30S50M,60,0;",  # first part after second part -> DUP
        template_length=0,
    )
    bam_file = pe_bam_factory([mate1, mate2])

    pe_evidence = _analyze(bam_file)
    assert pe_evidence.duplication_reads == 1
    assert pe_evidence.total_reads == 1


def test_supplementary_lookup_is_mate_aware(pe_bam_factory):
    """Each mate's supplementary alignments stay in their own bucket, with no cross-mate leakage."""
    mate1 = _make_pe_mate(
        "frag",
        PE_LEFT_START,
        cigartuples=[(0, 50), (4, 30)],
        sa_tag="chr1,2051,+,30S50M,60,0;",
        template_length=0,
    )
    mate1_supp = _make_pe_mate(
        "frag",
        2050,
        cigartuples=[(4, 30), (0, 50)],
        sa_tag="chr1,951,+,50M30S,60,0;",
        is_supplementary=True,
        template_length=0,
    )
    mate2 = _make_pe_mate(
        "frag",
        960,
        is_read1=False,
        cigartuples=[(0, 50), (4, 30)],
        sa_tag="chr1,2061,+,30S50M,60,0;",
        template_length=0,
    )
    mate2_supp = _make_pe_mate(
        "frag",
        2060,
        is_read1=False,
        cigartuples=[(4, 30), (0, 50)],
        sa_tag="chr1,961,+,50M30S,60,0;",
        is_supplementary=True,
        template_length=0,
    )
    bam_file = pe_bam_factory([mate1, mate1_supp, mate2, mate2_supp])

    evidence = _analyze(bam_file)

    assert evidence.total_reads == 1
    assert evidence.deletion_reads == 1
    assert len(evidence.supporting_reads) == 2

    keys = {_mate_aware_key(read) for read, _ in evidence.supporting_reads}
    assert len(keys) == 2, "the two mates must not collapse onto one key"
    assert set(evidence.supplementary_reads) == keys
    for key, supplementaries in evidence.supplementary_reads.items():
        assert len(supplementaries) == 1, f"cross-mate leakage for {key}"

    mate1_key = next(key for key in keys if key[1])
    assert evidence.supplementary_reads[mate1_key][0].reference_start == 2050


# --- median insert size ---------------------------------------------------


def test_summarize_fragments_keeps_split_and_pair_values_apart():
    """Split votes fill the read fields and pair votes the pair fields; neither falls back to the other."""
    split_dup, pair_dup, pair_del = _FragmentEvidence(), _FragmentEvidence(), _FragmentEvidence()
    split_dup.split.add(_make_pe_mate("a", PE_LEFT_START), "DUP", 100)
    pair_dup.pair.add(_make_pe_mate("b", PE_LEFT_START), "DUP", 400)
    pair_del.pair.add(_make_pe_mate("c", PE_LEFT_START), "DEL", 800)
    # None is a non-voting fragment
    fragments = {"a": split_dup, "b": pair_dup, "c": pair_del, "d": None}

    evidence = _summarize_fragments(fragments, ("chr1", 1000, 2000))

    assert evidence.total_reads == 4
    assert (evidence.duplication_reads, evidence.deletion_reads) == (1, 0)
    assert (evidence.duplication_pairs, evidence.deletion_pairs) == (1, 1)
    assert evidence.dup_insert_sizes == [100]
    assert evidence.del_insert_sizes == []  # no split DEL vote, and pair spans are not used as a fallback
    assert (evidence.dup_pair_spans, evidence.del_pair_spans) == ([400], [800])


def _write_evidence_bam(bam_file, fasta_file):
    """Run analyze_cnv_breakpoints on the standard DEL interval; return (read group IDs, BAM reads, INFO)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".vcf", delete=False) as vcf_f:
        vcf_path = vcf_f.name
        vcf_f.write("##fileformat=VCFv4.2\n")
        vcf_f.write("##contig=<ID=chr1,length=10000>\n")
        vcf_f.write('##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of structural variant">\n')
        vcf_f.write('##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the variant">\n')
        vcf_f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        vcf_f.write("chr1\t1001\t.\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=2000\n")

    with tempfile.NamedTemporaryFile(suffix=".vcf", delete=False) as out_f:
        output_vcf_path = out_f.name
    with tempfile.NamedTemporaryFile(suffix=".bam", delete=False) as out_bam_f:
        output_bam_path = out_bam_f.name

    try:
        analyze_cnv_breakpoints(
            bam_file=bam_file,
            vcf_file=vcf_path,
            reference_fasta=fasta_file,
            cushion=PE_CUSHION,
            output_file=output_vcf_path,
            output_bam=output_bam_path,
        )
        with pysam.AlignmentFile(output_bam_path, "rb") as bam_out:
            rg_ids = {rg["ID"] for rg in bam_out.header.to_dict()["RG"]}
            reads = list(bam_out)
        with pysam.VariantFile(output_vcf_path) as vcf_out:
            info = dict(next(iter(vcf_out)).info)
    finally:
        Path(vcf_path).unlink(missing_ok=True)
        Path(output_vcf_path).unlink(missing_ok=True)
        Path(output_bam_path).unlink(missing_ok=True)
    return rg_ids, reads, info


def test_pair_fields_are_written_for_paired_input(pe_bam_factory, dummy_fasta_file):
    """The VCF record carries pair counts, fractions and spans next to the unchanged split-read fields."""
    bam_file = pe_bam_factory([_make_pe_mate("frag", PE_LEFT_START), _make_right_mate("frag")])

    _, _, info = _write_evidence_bam(bam_file, dummy_fasta_file)

    assert (info["CNV_DEL_PAIRS"], info["CNV_DUP_PAIRS"]) == (1, 0)
    assert (info["CNV_DEL_PAIRS_FRAC"], info["CNV_DUP_PAIRS_FRAC"]) == (1.0, 0.0)
    assert (info["DEL_PAIRS_MEDIAN_SPAN"], info["DUP_PAIRS_MEDIAN_SPAN"]) == (PE_SPAN, 0.0)
    assert (info["CNV_DEL_READS"], info["CNV_DEL_FRAC"], info["DEL_READS_MEDIAN_INSERT_SIZE"]) == (0, 0.0, 0.0)


def test_pair_only_support_is_written_under_the_pair_read_group(pe_bam_factory, dummy_fasta_file):
    """Pair-only fragments enter the evidence BAM, but under their own read group, never DUP/DEL.

    Readers of the evidence BAM that select split reads by RG == DUP/DEL would otherwise read breakpoints off the
    mates' incidental soft clips instead of a real junction.
    """
    bam_file = pe_bam_factory([_make_pe_mate("frag", PE_LEFT_START), _make_right_mate("frag")])

    rg_ids, reads, _ = _write_evidence_bam(bam_file, dummy_fasta_file)

    assert {"DUP", "DEL", PAIR_READ_GROUP} <= rg_ids
    assert sorted(read.reference_start for read in reads) == [PE_LEFT_START, PE_RIGHT_START]
    assert all(read.query_name == "frag" for read in reads)
    assert {read.get_tag("RG") for read in reads} == {PAIR_READ_GROUP}


# --- single-end input -----------------------------------------------------


def test_single_end_input_gets_zero_pair_fields(dummy_fasta_file, temp_bam_file, temp_vcf_file):
    """Unpaired reads never count as pair evidence: the pair fields are declared and written as 0."""
    with tempfile.NamedTemporaryFile(suffix=".vcf", delete=False) as f:
        output_path = f.name

    try:
        analyze_cnv_breakpoints(
            bam_file=temp_bam_file,
            vcf_file=temp_vcf_file,
            reference_fasta=dummy_fasta_file,
            cushion=PE_CUSHION,
            output_file=output_path,
        )

        pair_fields = ("CNV_DUP_PAIRS", "CNV_DEL_PAIRS", "CNV_DUP_PAIRS_FRAC", "CNV_DEL_PAIRS_FRAC")
        span_fields = ("DUP_PAIRS_MEDIAN_SPAN", "DEL_PAIRS_MEDIAN_SPAN")
        with pysam.VariantFile(output_path) as vcf:
            assert set(pair_fields + span_fields) <= set(vcf.header.info)
            records = list(vcf)
            assert records
            for record in records:
                assert all(record.info[name] == 0 for name in pair_fields + span_fields)
    finally:
        Path(output_path).unlink(missing_ok=True)


# --- CLI ------------------------------------------------------------------


def test_parser_pair_option_defaults():
    """The pair thresholds default to the module constants."""
    args = get_parser().parse_args(["--bam-file", "in.bam", "--vcf-file", "in.vcf", "--reference-fasta", "ref.fasta"])

    assert args.min_pair_span == MIN_PAIR_SPAN
    assert args.min_pair_mapping_quality == MIN_PAIR_MAPPING_QUALITY


def test_parser_pair_options():
    """The pair threshold flags are parsed as ints."""
    args = get_parser().parse_args(
        [
            "--bam-file",
            "in.bam",
            "--vcf-file",
            "in.vcf",
            "--reference-fasta",
            "ref.fasta",
            "--min-pair-span",
            "900",
            "--min-pair-mapping-quality",
            "30",
        ]
    )

    assert args.min_pair_span == 900
    assert args.min_pair_mapping_quality == 30


def test_analyze_cnv_breakpoints_threads_match_serial(tmp_path):
    """Contigs in parallel give the same annotated records, in the input order, and the same evidence reads."""
    resources_dir = Path(__file__).parent.parent / "resources"
    bam = str(resources_dir / "duplication.bam")
    vcf = tmp_path / "calls.vcf"
    header = (
        "##fileformat=VCFv4.2\n"
        + "".join(f"##contig=<ID={c},length=250000000>\n" for c in ("chr1", "chr2", "chr3"))
        + '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of structural variant">\n'
        + '##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the variant">\n'
        + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    )
    # interleaved contigs: the output must keep this order
    rows = [
        ("chr2", 122526001, 122537000, "DUP"),
        ("chr1", 1000001, 1005000, "DEL"),
        ("chr2", 122530001, 122534000, "DEL"),
        ("chr3", 2000001, 2003000, "DUP"),
        ("chr2", 50000001, 50002000, "DEL"),
    ]
    vcf.write_text(
        header
        + "".join(f"{c}\t{s}\tc{k}\tN\t<{t}>\t.\tPASS\tSVTYPE={t};END={e}\n" for k, (c, s, e, t) in enumerate(rows))
    )
    outputs = {}
    for threads in (1, 3):
        out_vcf, out_bam = str(tmp_path / f"out{threads}.vcf"), str(tmp_path / f"out{threads}.bam")
        analyze_cnv_breakpoints(
            bam_file=bam,
            vcf_file=str(vcf),
            reference_fasta=str(resources_dir / "chr19.fasta"),
            cushion=1000,
            output_file=out_vcf,
            output_bam=out_bam,
            threads=threads,
        )
        with pysam.VariantFile(out_vcf) as v:
            records = [str(r) for r in v]
        with pysam.AlignmentFile(out_bam) as b:
            reads = sorted((r.query_name, r.flag, r.reference_name, r.reference_start, r.get_tag("RG")) for r in b)
        outputs[threads] = (records, reads)
    assert [r.split("\t")[2] for r in outputs[1][0]] == [f"c{k}" for k in range(len(rows))]
    assert outputs[3] == outputs[1]
    assert len(outputs[1][1]) > 0  # the duplication has supporting reads


def test_breakpoint_windows_are_read_from_one_handle(temp_bam_file):
    """Each window is fetched once, without multiple_iterators (which reopens the file and reloads the index)."""
    calls = []

    class RecordingAlignmentFile:
        def __init__(self, alignment_file):
            self.alignment_file = alignment_file

        def fetch(self, chrom, start, end, **kwargs):
            calls.append((start, end, kwargs.get("multiple_iterators", False)))
            return self.alignment_file.fetch(chrom, start, end)

    with pysam.AlignmentFile(temp_bam_file, "rb") as bam:
        evidence = analyze_interval_breakpoints(RecordingAlignmentFile(bam), "chr1", 1000, 2000, 100)
    assert calls == [(900, 1100, False), (1900, 2100, False)]
    assert evidence.supporting_reads
    assert evidence.supplementary_reads  # taken from the same two windows


def test_window_reads_are_not_held_in_memory():
    """Reads are streamed: a pileup of non-supporting reads is never all alive at once."""
    alive, peak = 0, 0

    class CountedRead:
        is_unmapped = is_secondary = is_supplementary = is_duplicate = is_paired = is_read1 = False
        flag, reference_start, reference_end = 0, 950, 1050

        def __init__(self, k):
            nonlocal alive, peak
            self.query_name = f"r{k}"
            alive += 1
            peak = max(peak, alive)

        def __del__(self):
            nonlocal alive
            alive -= 1

        def has_tag(self, tag):  # noqa: ARG002
            return False

    class PileupFile:
        def fetch(self, chrom, start, end):  # noqa: ARG002
            return (CountedRead(k) for k in range(1000))

    evidence = analyze_interval_breakpoints(PileupFile(), "chr1", 1000, 5000, 100)
    assert evidence.total_reads == 1000
    assert peak < 10


@pytest.mark.parametrize(
    ("sa_tag", "expected"),
    [
        ("chr1,951,+,50M50S,60,0;", True),
        ("chr1,801,+,150M50S,60,0;", True),  # starts before the window and reaches into it
        ("chr1,801,+,100M100S,60,0;", False),  # ends where the window starts
        ("chr1,1101,+,100M100S,60,0;", False),  # starts where the window ends
        ("chr2,951,+,50M50S,60,0;", False),
        ("chr1,50001,+,50M50S,60,0;", False),
        ("chr2,951,+,50M50S,60,0;chr1,1951,+,50M50S,60,0;", True),  # any of them may be the primary
        (None, True),
    ],
)
def test_supplementary_is_kept_only_if_its_primary_may_overlap_the_windows(sa_tag, expected):
    read = pysam.AlignedSegment()
    read.set_tag("SA", sa_tag)
    windows = [(900, 1100), (1900, 2100)]
    assert analyze_cnv_breakpoint_reads._primary_may_overlap_windows(read, "chr1", windows) is expected


def test_primary_with_a_long_deletion_overlaps_a_distant_window():
    """The reference span of the alignment counts, however far before the window it starts."""
    read = pysam.AlignedSegment()
    read.set_tag("SA", "chr1,1001,+,50M20000D50M100S,60,0;")  # chr1:1000-21100
    assert analyze_cnv_breakpoint_reads._primary_may_overlap_windows(read, "chr1", [(21_050, 21_200), (90_000, 90_200)])
    assert not analyze_cnv_breakpoint_reads._primary_may_overlap_windows(
        read, "chr1", [(21_100, 21_200), (90_000, 90_200)]
    )


def test_create_bam_header_declares_the_evidence_read_groups():
    """DUP / DEL (split reads) and PAIR (discordant pairs) are added once; the input's read groups are kept."""
    reads_header = pysam.AlignmentHeader.from_dict(
        {"SQ": [{"SN": "chr1", "LN": 1000}], "RG": [{"ID": "orig", "SM": "S1"}, {"ID": "DEL", "SM": "S1"}]}
    )
    rg_ids = [rg["ID"] for rg in create_bam_header(reads_header).to_dict()["RG"]]
    assert sorted(rg_ids) == sorted(["orig", "DEL", "DUP", PAIR_READ_GROUP])
    no_rg = create_bam_header(pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 1000}]}))
    assert sorted(rg["ID"] for rg in no_rg.to_dict()["RG"]) == sorted(["DEL", "DUP", PAIR_READ_GROUP])
