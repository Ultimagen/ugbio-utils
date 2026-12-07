"""End-to-end sv_annotate on a synthetic 200 bp deletion.

The sample has split reads, deletion reads and reference reads; the assembly contig spans the deletion and its
rematched read support lists the split and deletion reads. Support comes from the assembly only.
"""

import random

import pysam
import pytest
from ugbio_sv import annotate

DEL_START, DEL_END = 3001, 3200  # deleted bases (1-based, inclusive)
N_SPLIT, N_INDEL, N_REF = 6, 4, 5
ASM_READ_QUAL, MAPQ = 140.0, 60

# the fields read downstream (link_breakpoints.R, GRIPSS, convert_vcf_format.R); nothing else is written
DOWNSTREAM_INFO = set(
    "SVTYPE MATEID EVENT CIPOS CIRPOS HOMSEQ HOMLEN IHOMPOS IMPRECISE SB SC BEID BEIDL AS RAS CAS VF BVF "
    "ASSR ASRP SR IC RP BASSR BASRP BSC REF REFPAIR".split()
)
DOWNSTREAM_FORMAT = set("GT AF QUAL BQ BAQ VF BVF REF REFPAIR SR IC RP ASSR ASRP BSC BASSR BASRP".split())


def _write_reference(path):
    rng = random.Random(1)
    seq = [rng.choice("ACGT") for _ in range(6000)]
    # no microhomology at the junction, so the breakpoint position is exact
    for keep, deleted in ((DEL_START - 1, DEL_END), (DEL_END + 1, DEL_START)):
        if seq[keep - 1] == seq[deleted - 1]:
            seq[deleted - 1] = {"A": "C", "C": "G", "G": "T", "T": "A"}[seq[deleted - 1]]
    seq = "".join(seq)
    with open(path, "w") as fh:
        fh.write(">chr1\n")
        for i in range(0, len(seq), 60):
            fh.write(seq[i : i + 60] + "\n")
    pysam.faidx(str(path))
    return seq


def _ref(seq, start, end):
    """1-based inclusive slice."""
    return seq[start - 1 : end]


def _record(header, name, flag, pos, cigar, seq, tags=()):
    a = pysam.AlignedSegment(header)
    a.query_name = name
    a.flag = flag
    a.reference_id = 0
    a.reference_start = pos - 1
    a.mapping_quality = 60
    a.cigarstring = cigar
    a.query_sequence = seq
    a.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
    for key, value in tags:
        a.set_tag(key, value)
    return a


def _write_bam(path, header, records):
    unsorted = str(path) + ".unsorted.bam"
    with pysam.AlignmentFile(unsorted, "wb", header=header) as out:
        for r in records:
            out.write(r)
    pysam.sort("-o", str(path), unsorted)
    pysam.index(str(path))


@pytest.fixture
def synthetic(tmp_path):
    fa = tmp_path / "ref.fa"
    seq = _write_reference(fa)
    header = pysam.AlignmentHeader.from_dict(
        {"HD": {"SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}], "RG": [{"ID": "rg", "SM": "sample"}]}
    )
    reads = []
    for i in range(N_SPLIT):
        m, s = 100 - i, 50 + i
        read_seq = _ref(seq, DEL_START - m, DEL_START - 1) + _ref(seq, DEL_END + 1, DEL_END + s)
        name = f"split{i}"
        reads.append(
            _record(
                header, name, 0, DEL_START - m, f"{m}M{s}S", read_seq, [("SA", f"chr1,{DEL_END + 1},+,{m}S{s}M,60,0;")]
            )
        )
        reads.append(
            _record(
                header,
                name,
                2048,
                DEL_END + 1,
                f"{m}H{s}M",
                read_seq[m:],
                [("SA", f"chr1,{DEL_START - m},+,{m}M{s}S,60,0;")],
            )
        )
    for i in range(N_INDEL):
        read_seq = _ref(seq, DEL_START - 50 - i, DEL_START - 1) + _ref(seq, DEL_END + 1, DEL_END + 50)
        reads.append(_record(header, f"indel{i}", 0, DEL_START - 50 - i, f"{50 + i}M200D50M", read_seq))
    for i in range(N_REF):
        reads.append(
            _record(
                header, f"refL{i}", 0, DEL_START - 60 + i, "120M", _ref(seq, DEL_START - 60 + i, DEL_START + 59 + i)
            )
        )
        reads.append(
            _record(header, f"refR{i}", 0, DEL_END - 60 + i, "120M", _ref(seq, DEL_END - 60 + i, DEL_END + 59 + i))
        )
    for i in range(0, 5000, 50):  # background coverage for the library metrics, away from the event
        if DEL_START - 300 < 1 + i < DEL_END + 300:
            continue
        reads.append(_record(header, f"bg{i}", 0, 1 + i, "100M", _ref(seq, 1 + i, 100 + i)))
    reads_bam = tmp_path / "reads.bam"
    _write_bam(reads_bam, header, reads)

    contig = _ref(seq, DEL_START - 200, DEL_START - 1) + _ref(seq, DEL_END + 1, DEL_END + 200)
    names = [f"split{i}" for i in range(N_SPLIT)] + [f"indel{i}" for i in range(N_INDEL)]
    support = [
        ("aa", 1),
        ("ad", "f"),
        ("sb", 0.5),
        ("ez", " ".join(names)),
        ("ef", " ".join(names)),
        ("eq", [ASM_READ_QUAL] * len(names)),
        ("os", [100] * len(names)),
        ("oe", [300] * len(names)),
        ("ec", [0] * len(names)),
        ("et", [0] * len(names)),
    ]
    asm = _record(header, "asm1", 0, DEL_START - 200, "200M200D200M", contig, support)
    asm_bam = tmp_path / "assembly.bam"
    _write_bam(asm_bam, header, [asm])

    vcf = tmp_path / "candidates.vcf"
    lo, hi = DEL_START - 1, DEL_END + 1
    ref_lo, ref_hi = _ref(seq, lo, lo), _ref(seq, hi, hi)
    vcf.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=6000>\n"
        '##INFO=<ID=EVENT,Number=1,Type=String,Description="event">\n'
        '##INFO=<ID=MATEID,Number=.,Type=String,Description="mate">\n'
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="type">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        f"chr1\t{lo}\tev1o\t{ref_lo}\t{ref_lo}[chr1:{hi}[\t500\t.\tEVENT=ev1;MATEID=ev1h;SVTYPE=BND\n"
        f"chr1\t{hi}\tev1h\t{ref_hi}\t]chr1:{lo}]{ref_hi}\t500\t.\tEVENT=ev1;MATEID=ev1o;SVTYPE=BND\n"
    )
    return {"fa": fa, "reads": reads_bam, "asm": asm_bam, "vcf": vcf, "out": tmp_path / "annotated.vcf"}


@pytest.mark.parametrize("processes", [1, 2])
def test_annotate_synthetic_deletion(synthetic, processes):
    s = synthetic
    annotate.main(
        [
            "--processes",
            str(processes),
            "--input_vcf",
            str(s["vcf"]),
            "--assembly",
            str(s["asm"]),
            "--input",
            str(s["reads"]),
            "--reference",
            str(s["fa"]),
            "--output_vcf",
            str(s["out"]),
        ]
    )
    with pysam.VariantFile(str(s["out"])) as vcf:
        records = {r.id: r for r in vcf}
        assert set(vcf.header.info) == DOWNSTREAM_INFO
        assert set(vcf.header.formats) == DOWNSTREAM_FORMAT
    assert set(records) == {"ev1o", "ev1h"}
    lo, hi = records["ev1o"], records["ev1h"]
    assert lo.pos == DEL_START - 1 and hi.pos == DEL_END + 1
    assert lo.info["MATEID"] == ("ev1h",) and hi.info["EVENT"] == "ev1" and lo.info["SVTYPE"] == "BND"
    n_support = N_SPLIT + N_INDEL
    for r in (lo, hi):
        assert set(r.info) <= DOWNSTREAM_INFO and set(r.samples[0]) <= DOWNSTREAM_FORMAT
        assert r.info["VF"] == n_support  # every read rematched to the assembly, once
        assert r.info["ASSR"] == r.samples[0]["ASSR"] == n_support
        assert r.info["AS"] + r.info["RAS"] >= 1  # the assembly supports the breakpoint
        # the sample reads are not evidence
        assert r.info["SR"] == r.info["IC"] == r.info["RP"] == r.info["BSC"] == 0
        # GRIDSS counts every read whose alignment spans the position, so the deletion reads count as reference too
        assert r.info["REF"] == N_REF + N_INDEL
        assert list(r.filter.keys()) == ["PASS"]
        ref = N_REF + N_INDEL
        assert r.samples[0]["AF"][0] == pytest.approx(n_support / (n_support + ref), abs=1e-3)
        # assembly quality: min(sum of the rematched read scores, MAPQ x reads)
        assert r.qual == pytest.approx(min(n_support * ASM_READ_QUAL, n_support * MAPQ))
        assert r.samples[0]["QUAL"] == pytest.approx(r.qual)


def _split_bam(path, parts):
    outs = [str(path).replace(".bam", f".part{i}.bam") for i in range(parts)]
    with pysam.AlignmentFile(str(path)) as bam:
        writers = [pysam.AlignmentFile(o, "wb", template=bam) for o in outs]
        for i, read in enumerate(bam):
            writers[i % parts].write(read)
        for w in writers:
            w.close()
    for o in outs:
        pysam.index(o)
    return outs


def test_inputs_of_one_sample_share_a_column(synthetic):
    s = synthetic
    parts = _split_bam(s["reads"], 2)
    argv = ["--input_vcf", str(s["vcf"]), "--assembly", str(s["asm"]), "--reference", str(s["fa"])]
    annotate.main([*argv, "--input", parts[0], "--input", parts[1], "--output_vcf", str(s["out"])])
    with pysam.VariantFile(str(s["out"])) as vcf:
        assert list(vcf.header.samples) == ["sample"]
        for r in vcf:
            assert r.info["VF"] == N_SPLIT + N_INDEL
            assert r.info["REF"] == r.samples[0]["REF"] == N_REF + N_INDEL
            assert r.samples[0]["ASSR"] == N_SPLIT + N_INDEL
