"""End-to-end sv_annotate on synthetic 200 bp deletions.

The sample has split reads, deletion reads and reference reads; the assembly contig spans the deletion and its
rematched read support lists the split and deletion reads. Support comes from the assembly only. The paired-end
variant adds read pairs that span each breakpoint without covering it (REFPAIR).
REF / REFPAIR count the fragments at the break that do not support the call, so the deletion reads, which span the
break in the reference alignment and support the call, are not in REF.
"""

import random
from pathlib import Path

import pysam
import pytest
from ugbio_sv import annotate

DEL_START, DEL_END = 3001, 3200  # deleted bases of the first event (1-based, inclusive)
EVENT_SPACING = 10_000
N_SPLIT, N_INDEL, N_REF, N_PAIR = 6, 4, 5, 3
ASM_READ_QUAL, MAPQ = 140.0, 60
FRAGMENT = 350  # fragment size of the spanning pairs

# the fields read downstream (sv_link, GRIPSS, sv_convert); nothing else is written
DOWNSTREAM_INFO = set(
    "SVTYPE MATEID EVENT CIPOS CIRPOS HOMSEQ HOMLEN IHOMPOS IMPRECISE SB SC BEID BEIDL AS RAS CAS VF BVF "
    "ASSR ASRP BASSR BASRP REF REFPAIR".split()
)
DOWNSTREAM_FORMAT = set("GT AF QUAL BQ BAQ VF BVF REF REFPAIR ASSR ASRP BASSR BASRP".split())


def _write_reference(path, length, del_starts, homology=0):
    """Random sequence. The junctions of each deletion share exactly ``homology`` bases: the first deleted bases
    equal the bases after the deletion (0: no microhomology, so the breakpoint positions are exact)."""
    rng = random.Random(1)
    seq = [rng.choice("ACGT") for _ in range(length)]
    for start in del_starts:
        end = start + DEL_END - DEL_START
        for i in range(homology):
            seq[start - 1 + i] = seq[end + i]
        for keep, deleted in ((start - 1, end), (end + 1 + homology, start + homology)):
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


def _record(header, name, flag, pos, cigar, seq, tags=(), mate_pos=None):
    a = pysam.AlignedSegment(header)
    a.query_name = name
    a.flag = flag
    a.reference_id = 0
    a.reference_start = pos - 1
    a.mapping_quality = 60
    a.cigarstring = cigar
    a.query_sequence = seq
    a.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
    if mate_pos is not None:
        a.next_reference_id = 0
        a.next_reference_start = mate_pos - 1
        a.template_length = FRAGMENT if pos < mate_pos else -FRAGMENT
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


def _event_reads(header, seq, k, start, end, *, paired, extra_split):
    reads = []
    for i in range(extra_split):
        # split reads that no assembly lists: not evidence, so they change no count
        m, s = 80 - i, 40 + i
        read_seq = _ref(seq, start - m, start - 1) + _ref(seq, end + 1, end + s)
        reads.append(
            _record(
                header,
                f"extra{k}_{i}",
                0,
                start - m,
                f"{m}M{s}S",
                read_seq,
                [("SA", f"chr1,{end + 1},+,{m}S{s}M,60,0;")],
            )
        )
    for i in range(N_SPLIT):
        m, s = 100 - i, 50 + i
        read_seq = _ref(seq, start - m, start - 1) + _ref(seq, end + 1, end + s)
        name = f"split{k}_{i}"
        reads.append(
            _record(header, name, 0, start - m, f"{m}M{s}S", read_seq, [("SA", f"chr1,{end + 1},+,{m}S{s}M,60,0;")])
        )
        reads.append(
            _record(
                header, name, 2048, end + 1, f"{m}H{s}M", read_seq[m:], [("SA", f"chr1,{start - m},+,{m}M{s}S,60,0;")]
            )
        )
    for i in range(N_INDEL):
        read_seq = _ref(seq, start - 50 - i, start - 1) + _ref(seq, end + 1, end + 50)
        reads.append(_record(header, f"indel{k}_{i}", 0, start - 50 - i, f"{50 + i}M200D50M", read_seq))
    for i in range(N_REF):
        reads.append(
            _record(header, f"refL{k}_{i}", 0, start - 60 + i, "120M", _ref(seq, start - 60 + i, start + 59 + i))
        )
        reads.append(_record(header, f"refR{k}_{i}", 0, end - 60 + i, "120M", _ref(seq, end - 60 + i, end + 59 + i)))
    if paired:
        # FR pairs whose reads lie on both sides of a breakpoint without covering it (REFPAIR, not REF)
        for side, first in (("L", start - 200), ("R", end - 150)):
            for i in range(N_PAIR):
                r1, r2 = first + i, first + i + FRAGMENT - 100
                name = f"pair{side}{k}_{i}"
                reads.append(_record(header, name, 1 | 2 | 32 | 64, r1, "100M", _ref(seq, r1, r1 + 99), mate_pos=r2))
                reads.append(_record(header, name, 1 | 2 | 16 | 128, r2, "100M", _ref(seq, r2, r2 + 99), mate_pos=r1))
    return reads


def _assembly(header, seq, k, start, end, *, n_support=None, one_sided=False, soft_clip=False, two_samples=False):
    """The contig of event ``k``: a deletion alignment (both breakends), with ``one_sided`` only the primary of a
    split alignment (the low breakend), or with ``soft_clip`` the low side aligned and the rest soft clipped (no
    SA: a single breakend). It lists the first ``n_support`` split and deletion reads, all in sample 0, or with
    ``two_samples`` the split reads in sample 0 and the deletion reads in sample 1."""
    contig = _ref(seq, start - 200, start - 1) + _ref(seq, end + 1, end + 200)
    names = [f"split{k}_{i}" for i in range(N_SPLIT)] + [f"indel{k}_{i}" for i in range(N_INDEL)]
    names = names[:n_support]
    categories = [1 if two_samples and name.startswith("indel") else 0 for name in names]
    support = [
        ("aa", 1),
        ("ad", "f"),
        ("sb", 0.5),
        ("ez", " ".join(names)),
        ("ef", " ".join(names)),
        ("eq", [ASM_READ_QUAL] * len(names)),
        ("os", [100] * len(names)),
        ("oe", [300] * len(names)),
        ("ec", categories),
        ("et", [0] * len(names)),
    ]
    if one_sided or soft_clip:
        sa = [] if soft_clip else [("SA", f"chr1,{end + 1},+,200S200M,60,0;")]
        return _record(header, f"asm{k}", 0, start - 200, "200M200S", contig, [*support, *sa])
    return _record(header, f"asm{k}", 0, start - 200, "200M200D200M", contig, support)


# INFO/FORMAT/FILTER definitions of a GRIDSS candidate VCF (sv_annotate copies the ones it writes)
with pysam.VariantFile(
    str(Path(__file__).parent.parent / "resources" / "sv_link_fixture" / "fixture.ann.vcf.gz")
) as _f:
    FIELD_DEFINITIONS = "".join(str(r) for r in _f.header.records if r.type in ("INFO", "FORMAT", "FILTER"))


def make_synthetic(  # noqa: PLR0913
    tmp_path, *, n_events=1, paired=False, extra_split=0, samples=("sample",), homology=0, **assembly
):
    """Deletions at DEL_START + k * EVENT_SPACING; returns the input paths. ``samples``: the candidate VCF columns;
    ``homology``: see ``_write_reference``; ``assembly``: see ``_assembly``. With ``soft_clip`` the candidate VCF has
    one single breakend per event (``ev{k}b`` at the low junction) instead of the breakpoint."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    del_starts = [DEL_START + k * EVENT_SPACING for k in range(n_events)]
    length = del_starts[-1] + 3000
    fa = tmp_path / "ref.fa"
    seq = _write_reference(fa, length, del_starts, homology)
    header = pysam.AlignmentHeader.from_dict(
        {"HD": {"SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": length}], "RG": [{"ID": "rg", "SM": "sample"}]}
    )
    reads, contigs, lines = [], [], []
    gt = "\tGT" + "\t." * len(samples)
    for k, start in enumerate(del_starts):
        end = start + DEL_END - DEL_START
        reads += _event_reads(header, seq, k, start, end, paired=paired, extra_split=extra_split)
        contigs.append(_assembly(header, seq, k, start, end, **assembly))
        lo, hi = start - 1, end + 1
        ref_lo, ref_hi = _ref(seq, lo, lo), _ref(seq, hi, hi)
        if assembly.get("soft_clip"):
            lines.append(f"chr1\t{lo}\tev{k}b\t{ref_lo}\t{ref_lo}.\t500\t.\tSVTYPE=BND{gt}\n")
            continue
        lines.append(
            f"chr1\t{lo}\tev{k}o\t{ref_lo}\t{ref_lo}[chr1:{hi}[\t500\t.\tEVENT=ev{k};MATEID=ev{k}h;SVTYPE=BND{gt}\n"
        )
        lines.append(
            f"chr1\t{hi}\tev{k}h\t{ref_hi}\t]chr1:{lo}]{ref_hi}\t500\t.\tEVENT=ev{k};MATEID=ev{k}o;SVTYPE=BND{gt}\n"
        )
    reads_bam, asm_bam = tmp_path / "reads.bam", tmp_path / "assembly.bam"
    _write_bam(reads_bam, header, reads)
    _write_bam(asm_bam, header, contigs)
    vcf = tmp_path / "candidates.vcf"
    vcf.write_text(
        f"##fileformat=VCFv4.2\n##contig=<ID=chr1,length={length}>\n{FIELD_DEFINITIONS}"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples) + "\n" + "".join(lines)
    )
    return {"fa": fa, "reads": reads_bam, "asm": asm_bam, "vcf": vcf, "out": tmp_path / "annotated.vcf"}


@pytest.fixture
def synthetic(tmp_path):
    return make_synthetic(tmp_path)


def _argv(s, *extra):
    return ["--input_vcf", str(s["vcf"]), "--assembly", str(s["asm"]), "--reference", str(s["fa"]), *extra]


@pytest.mark.parametrize("processes", [1, 2])
def test_annotate_synthetic_deletion(synthetic, processes):
    s = synthetic
    annotate.main(_argv(s, "--processes", str(processes), "--input", str(s["reads"]), "--output_vcf", str(s["out"])))
    with pysam.VariantFile(str(s["out"])) as vcf:
        records = {r.id: r for r in vcf}
        assert set(vcf.header.info) == DOWNSTREAM_INFO
        assert set(vcf.header.formats) == DOWNSTREAM_FORMAT
    assert set(records) == {"ev0o", "ev0h"}
    lo, hi = records["ev0o"], records["ev0h"]
    assert lo.pos == DEL_START - 1 and hi.pos == DEL_END + 1
    assert lo.info["MATEID"] == ("ev0h",) and hi.info["EVENT"] == "ev0" and lo.info["SVTYPE"] == "BND"
    # the contig is anchored on the low side (assembly direction f): AS on the low breakend, RAS on the high one
    assert (lo.info["AS"], lo.info["RAS"], hi.info["AS"], hi.info["RAS"]) == (1, 0, 0, 1)
    n_support = N_SPLIT + N_INDEL
    for r in (lo, hi):
        assert set(r.info) <= DOWNSTREAM_INFO and set(r.samples[0]) <= DOWNSTREAM_FORMAT
        assert r.info["VF"] == n_support  # every read rematched to the assembly, once
        assert r.info["ASSR"] == r.samples[0]["ASSR"] == n_support
        # no direct read support fields
        assert not {"SR", "IC", "RP", "BSC"} & (set(r.info) | set(r.samples[0]))
        # the deletion reads span the position but support the call: not in REF
        assert r.info["REF"] == N_REF
        assert r.info["REFPAIR"] == 0  # single-end
        assert list(r.filter.keys()) == ["PASS"]
        ref = N_REF
        assert r.samples[0]["AF"][0] == pytest.approx(n_support / (n_support + ref), abs=1e-3)
        # assembly quality: min(sum of the rematched read scores, MAPQ x reads)
        assert r.qual == pytest.approx(min(n_support * ASM_READ_QUAL, n_support * MAPQ))
        assert r.samples[0]["QUAL"] == pytest.approx(r.qual)


def _records(path):
    with pysam.BGZFile(str(path)) if str(path).endswith(".gz") else open(path, "rb") as fh:
        return [line.decode().rstrip("\n") for line in fh if not line.startswith(b"#")]


@pytest.mark.parametrize("max_calls_per_chunk", [5000, 2])
def test_processes_give_the_single_process_records(tmp_path, monkeypatch, max_calls_per_chunk):
    """Several events in several chunks: the merged records equal a single-process run, in the same order. The number
    of chunks follows the number of calls."""
    monkeypatch.setattr(annotate, "CHUNKS_PER_PROCESS", 1)
    monkeypatch.setattr(annotate, "MAX_CALLS_PER_CHUNK", max_calls_per_chunk)
    s = make_synthetic(tmp_path, n_events=5, paired=True)
    one, two = tmp_path / "one.vcf", tmp_path / "two.vcf"
    annotate.main(_argv(s, "--input", str(s["reads"]), "--output_vcf", str(one)))
    annotate.main(_argv(s, "--input", str(s["reads"]), "--processes", "2", "--output_vcf", str(two)))
    records = _records(one)
    assert len(records) == 10
    assert [r.split("\t")[2] for r in records] == [f"ev{k}{side}" for k in range(5) for side in "oh"]
    assert _records(two) == records


def test_no_calls_gives_a_header_only_vcf(synthetic):
    s = synthetic
    s["vcf"].write_text("".join(x for x in s["vcf"].open() if x.startswith("#")))
    assert _annotate(s, "--processes", "2") == {}


def test_each_window_is_read_once(tmp_path, monkeypatch):
    """The coverage of each window with calls is read once, although only the last window stays in memory."""
    windows = []
    read_window = annotate.SampleCoverage._window

    def spy(self, tid, first, last, fetch_start):
        windows.append((tid, first, last))
        return read_window(self, tid, first, last, fetch_start)

    monkeypatch.setattr(annotate.SampleCoverage, "_window", spy)
    _annotate(make_synthetic(tmp_path, n_events=5))
    assert len(windows) == 5  # both sides of a 200 bp deletion share a window
    assert windows == sorted(set(windows))


@pytest.mark.parametrize("processes", ["1", "3"])
def test_vcf_gz_output_is_compressed_and_indexed(tmp_path, processes):
    """A .vcf.gz output is bgzip-compressed with a .tbi index, with the records of a plain VCF output."""
    s = make_synthetic(tmp_path, n_events=5)
    plain, gz = tmp_path / "plain.vcf", tmp_path / "out.vcf.gz"
    annotate.main(_argv(s, "--input", str(s["reads"]), "--output_vcf", str(plain)))
    annotate.main(_argv(s, "--input", str(s["reads"]), "--processes", processes, "--output_vcf", str(gz)))
    assert (tmp_path / "out.vcf.gz.tbi").exists()
    with pysam.VariantFile(str(gz)) as vcf:
        assert len(list(vcf.fetch("chr1"))) == 10
    assert _records(gz) == _records(plain)


def test_paired_end_reference_pairs(tmp_path):
    """REFPAIR counts the pairs spanning each breakpoint; AF leaves it out for an event this short. Paired-end input
    needs no metrics."""
    s = make_synthetic(tmp_path, paired=True)
    annotate.main(_argv(s, "--input", str(s["reads"]), "--output_vcf", str(s["out"])))
    with pysam.VariantFile(str(s["out"])) as vcf:
        records = list(vcf)
    assert len(records) == 2
    n_support, ref = N_SPLIT + N_INDEL, N_REF
    for r in records:
        assert r.info["REF"] == r.samples[0]["REF"] == ref
        assert r.info["REFPAIR"] == r.samples[0]["REFPAIR"] == N_PAIR
        # the 200 bp deletion is shorter than REFPAIR_MAX_GAP, so REFPAIR is left out of AF
        assert r.samples[0]["AF"][0] == pytest.approx(n_support / (n_support + ref), abs=1e-3)


@pytest.mark.parametrize("gap", [annotate.REFPAIR_MAX_GAP, 1500])
def test_discordant_pairs_are_not_reference_pairs(tmp_path, gap):
    """REFPAIR counts forward-reverse pairs with up to refpair_max_gap between the mates, whatever the size of the
    window they are read in."""
    s = make_synthetic(tmp_path)
    left_end = DEL_START - 50
    with pysam.AlignmentFile(str(s["reads"])) as bam:
        header, reads = bam.header, list(bam)
    reverse, mate_reverse = 16, 32
    for name, strands, mate_pos in (
        ("normal", mate_reverse, left_end + gap),
        ("far", mate_reverse, left_end + gap + 1),
        ("FF", 0, left_end + 200),
        ("RR", reverse | mate_reverse, left_end + 200),
        ("RF", reverse, left_end + 200),
    ):
        reads.append(_record(header, name, 1 | 64 | strands, left_end - 99, "100M", "A" * 100, mate_pos=mate_pos))
    _write_bam(s["reads"], header, reads)
    for pad in (100, 2500):
        windows = annotate.IntervalSet({0: [(DEL_START - pad, DEL_START + pad)]})
        scan = annotate.SampleCoverage(
            str(s["reads"]), str(s["fa"]), ["chr1"], windows, category=0, refpair_max_gap=gap
        )
        _, pairs = scan.spans(0, DEL_START, DEL_START)
        scan.close()
        assert [name for _, _, name in pairs] == ["normal"]


@pytest.mark.parametrize("processes", ["1", "2"])
def test_refpair_max_gap_option(tmp_path, processes):
    """--refpair_max_gap sets which pairs REFPAIR counts and from which event size AF uses it."""
    s = make_synthetic(tmp_path, paired=True)
    support = N_SPLIT + N_INDEL
    for max_gap in (DEL_END - DEL_START - 10, 5000):  # below and above the size of the deletion
        records = _annotate(s, "--processes", processes, "--refpair_max_gap", str(max_gap)).values()
        assert len(records) == 2
        for r in records:
            assert r.info["REFPAIR"] == N_PAIR
            reference = N_REF + (N_PAIR if max_gap < DEL_END - DEL_START else 0)
            assert r.samples[0]["AF"][0] == pytest.approx(support / (support + reference), abs=1e-3)
        with pysam.VariantFile(str(s["out"])) as vcf:
            assert f"at most {max_gap} bases apart" in vcf.header.info["REFPAIR"].description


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
    annotate.main(_argv(s, "--input", parts[0], "--input", parts[1], "--output_vcf", str(s["out"])))
    with pysam.VariantFile(str(s["out"])) as vcf:
        assert list(vcf.header.samples) == ["sample"]
        for r in vcf:
            assert r.info["VF"] == N_SPLIT + N_INDEL
            assert r.info["REF"] == r.samples[0]["REF"] == N_REF
            assert r.samples[0]["ASSR"] == N_SPLIT + N_INDEL


def test_input_sample_must_be_a_vcf_column(synthetic):
    s = synthetic
    other = _with_sample(s["reads"], "other", s["reads"].parent / "other.bam")
    with pytest.raises(ValueError, match=r"samples \['other'\], expected one of the VCF samples \['sample'\]"):
        annotate.main(_argv(s, "--input", other, "--output_vcf", str(s["out"])))


def _annotate(s, *extra):
    annotate.main(_argv(s, "--input", str(s["reads"]), *extra, "--output_vcf", str(s["out"])))
    with pysam.VariantFile(str(s["out"])) as vcf:
        return {r.id: r for r in vcf}


def test_reads_no_assembly_lists_are_not_evidence(tmp_path):
    """Split reads that the contig does not list change no support count (and do not cover the breakpoints)."""
    base = _annotate(make_synthetic(tmp_path / "base"))
    extra = _annotate(make_synthetic(tmp_path / "extra", extra_split=3))
    for rid in ("ev0o", "ev0h"):
        for key in ("VF", "ASSR", "ASRP", "REF"):
            assert extra[rid].info[key] == base[rid].info[key]
        assert extra[rid].qual == base[rid].qual


def test_breakend_without_assembly_takes_the_mate_support(tmp_path):
    """Only the low side is assembled (primary of a split contig): the high side takes its support."""
    records = _annotate(make_synthetic(tmp_path, one_sided=True))
    lo, hi = records["ev0o"], records["ev0h"]
    n_support = N_SPLIT + N_INDEL
    assert (lo.info["AS"], hi.info["AS"], hi.info["RAS"], hi.info["CAS"]) == (
        1,
        0,
        0,
        0,
    )  # no evidence on the high side
    for r in (lo, hi):
        assert r.qual == pytest.approx(n_support * MAPQ)
        assert r.info["VF"] == r.samples[0]["VF"] == n_support
        assert r.info["ASSR"] == r.samples[0]["ASSR"] == n_support
        assert r.samples[0]["QUAL"] == pytest.approx(r.qual)
        assert list(r.filter.keys()) == ["PASS"]


def test_weak_support_is_filtered(tmp_path):
    """One rematched read: QUAL min(140, 60) = 60 is above min_score 50 but below 120, VF 1 is below 2."""
    records = _annotate(make_synthetic(tmp_path, n_support=1))
    for r in records.values():
        assert r.qual == pytest.approx(MAPQ)
        assert list(r.filter.keys()) == ["SINGLE_SUPPORT", "LOW_QUAL"]


def _with_sample(path, sample, out):
    with pysam.AlignmentFile(str(path)) as bam:
        header = bam.header.to_dict()
        header["RG"] = [{"ID": "rg", "SM": sample}]
        with pysam.AlignmentFile(str(out), "wb", header=header) as w:
            for read in bam:
                w.write(read)
    pysam.index(str(out))
    return str(out)


def test_tumor_and_normal_get_their_own_columns(tmp_path):
    """Split reads are tumor (ec 0) and deletion reads normal (ec 1); each sample gets its own support."""
    s = make_synthetic(tmp_path, two_samples=True, samples=("tumor", "normal"))
    tumor = _with_sample(s["reads"], "tumor", tmp_path / "tumor.bam")
    normal = _with_sample(s["reads"], "normal", tmp_path / "normal.bam")
    annotate.main(_argv(s, "--input", tumor, "--input", normal, "--output_vcf", str(s["out"])))
    with pysam.VariantFile(str(s["out"])) as vcf:
        assert list(vcf.header.samples) == ["tumor", "normal"]
        records = list(vcf)
    assert len(records) == 2
    for r in records:
        t, n = r.samples["tumor"], r.samples["normal"]
        assert (t["ASSR"], n["ASSR"], r.info["ASSR"]) == (N_SPLIT, N_INDEL, N_SPLIT + N_INDEL)
        assert (t["VF"], n["VF"], r.info["VF"]) == (N_SPLIT, N_INDEL, N_SPLIT + N_INDEL)
        # both files have all the reads: the deletion reads support the normal only, so they are tumor REF
        assert (t["REF"], n["REF"]) == (N_REF + N_INDEL, N_REF)
        # the call QUAL is shared in proportion to the rematched read scores of each sample
        assert t["QUAL"] == pytest.approx(r.qual * N_SPLIT / (N_SPLIT + N_INDEL), abs=0.01)
        assert n["QUAL"] == pytest.approx(r.qual * N_INDEL / (N_SPLIT + N_INDEL), abs=0.01)


def test_microhomology_sets_homseq_cipos_and_ihompos(tmp_path):
    """The two junctions share 4 bases, so the break can be anywhere in them: both breakends move to the centre of
    the homology, with CIPOS/CIRPOS over it, HOMSEQ/HOMLEN and IHOMPOS (here equal to the exact homology)."""
    homology = 4
    s = make_synthetic(tmp_path, homology=homology)
    with pysam.FastaFile(str(s["fa"])) as fa:
        shared = fa.fetch("chr1", DEL_START - 1, DEL_START - 1 + homology)
        assert shared == fa.fetch("chr1", DEL_END, DEL_END + homology)
    records = _annotate(s)
    lo, hi = records["ev0o"], records["ev0h"]
    assert (lo.pos, hi.pos) == (DEL_START - 1 + homology // 2, DEL_END + 1 + homology // 2)
    for r in (lo, hi):
        assert r.info["HOMSEQ"] == (shared,) and r.info["HOMLEN"] == (homology,)
        assert r.info["CIPOS"] == r.info["CIRPOS"] == (-homology // 2, homology // 2)
        assert r.info["IHOMPOS"] == (-homology // 2, homology // 2)
        assert "IMPRECISE" not in r.info
        assert r.info["VF"] == N_SPLIT + N_INDEL and list(r.filter.keys()) == ["PASS"]


def test_soft_clipped_contig_supports_a_single_breakend(tmp_path):
    """A contig aligned up to the deletion and soft clipped after it (no SA) supports the single breakend at the low
    junction: breakend fields (BASSR/BVF/BQ/BAQ), the clipped bases in ALT, and 0 in the breakpoint fields."""
    s = make_synthetic(tmp_path, soft_clip=True)
    with pysam.FastaFile(str(s["fa"])) as fa:
        anchor, clipped = fa.fetch("chr1", DEL_START - 2, DEL_START - 1), fa.fetch("chr1", DEL_END, DEL_END + 200)
    records = _annotate(s)
    assert set(records) == {"ev0b"}
    r = records["ev0b"]
    n_support, ref = N_SPLIT + N_INDEL, N_REF
    assert r.pos == DEL_START - 1 and r.alts == (f"{anchor}{clipped}.",)
    assert r.info["BASSR"] == r.samples[0]["BASSR"] == n_support
    assert r.info["BVF"] == r.samples[0]["BVF"] == n_support
    assert r.qual == r.samples[0]["BQ"] == r.samples[0]["BAQ"] == pytest.approx(n_support * MAPQ)
    assert r.info["ASSR"] == r.info["VF"] == r.samples[0]["QUAL"] == 0
    assert (r.info["AS"], r.info["RAS"], r.info["CAS"]) == (0, 0, 0)
    assert r.info["REF"] == ref
    assert r.samples[0]["AF"][0] == pytest.approx(n_support / (n_support + ref), abs=1e-3)
    assert list(r.filter.keys()) == ["PASS"]


def test_blacklist_drops_the_evidence_it_overlaps(tmp_path):
    """A BED over the high junction drops the contig's evidence (both IC sides touch it); a BED elsewhere changes
    nothing."""
    s = make_synthetic(tmp_path)
    base = _annotate(s)
    far, junction = tmp_path / "far.bed", tmp_path / "junction.bed"
    far.write_text(f"chr1\t{DEL_END + 1000}\t{DEL_END + 1100}\n")
    junction.write_text(f"chr1\t{DEL_END}\t{DEL_END + 1}\n")  # 0-based: the base after the deletion
    assert {rid: str(r) for rid, r in _annotate(s, "--blacklist", str(far)).items()} == {
        rid: str(r) for rid, r in base.items()
    }
    for r in _annotate(s, "--blacklist", str(junction)).values():
        assert r.qual == 0 and r.info["VF"] == r.info["ASSR"] == 0 and "IMPRECISE" in r.info
        assert list(r.filter.keys()) == ["INSUFFICIENT_SUPPORT", "SINGLE_SUPPORT", "LOW_QUAL"]
