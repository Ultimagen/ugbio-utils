import pysam
import pytest
from ugbio_filtering.convert_haploid_regions import (
    _convert_to_haploid,
    _haploid_pls,
    _in_regions,
    _read_par_regions,
    _split_at_regions,
    convert_haploid_regions,
)

_HG38_PAR = [
    ("chrX", 10000, 2781479),
    ("chrX", 155701383, 156030895),
    ("chrY", 10000, 2781479),
    ("chrY", 56887903, 57217415),
]
_CHRX_PAR = [(start, end) for chrom, start, end in _HG38_PAR if chrom == "chrX"]


def _make_header(samples=("SAMPLE",), contigs=("chrX", "chrY", "chr1")):
    header = pysam.VariantHeader()
    for sample in samples:
        header.add_sample(sample)
    for chrom in contigs:
        header.add_line(f"##contig=<ID={chrom}>")
    header.add_line('##INFO=<ID=END,Number=1,Type=Integer,Description="End position">')
    header.add_line('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
    header.add_line('##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">')
    header.add_line('##FORMAT=<ID=PL,Number=G,Type=Integer,Description="Phred-scaled likelihoods">')
    return header


def _write_vcf(path, records, samples=("SAMPLE",)):
    """Write (chrom, pos, gt, pls[, block_end]) records; bgzip + tabix-index if ``path`` ends with .gz."""
    path = str(path)
    compressed = path.endswith(".gz")
    with pysam.VariantFile(path, "wz" if compressed else "w", header=_make_header(samples)) as vcf:
        for chrom, pos, gt, pls, *block_end in records:
            if block_end:
                # gVCF reference block spanning [pos, END]
                rec = vcf.new_record(contig=chrom, start=pos - 1, stop=block_end[0], alleles=("A", "<*>"))
            else:
                rec = vcf.new_record(contig=chrom, start=pos - 1, stop=pos, alleles=("A", "G"))
            rec.samples[0]["GT"] = gt
            rec.samples[0]["GQ"] = 30
            rec.samples[0]["PL"] = pls
            vcf.write(rec)
    if compressed:
        pysam.tabix_index(path, preset="vcf", force=True)
    return path


def _records(path):
    """(chrom, pos, stop, GT, GQ, PL) for each record."""
    with pysam.VariantFile(str(path)) as reader:
        return [(r.chrom, r.pos, r.stop, r.samples[0]["GT"], r.samples[0]["GQ"], r.samples[0]["PL"]) for r in reader]


def _write_par_bed(tmp_path, intervals=_HG38_PAR):
    par_bed = tmp_path / "par.bed"
    par_bed.write_text("".join(f"{chrom}\t{start}\t{end}\n" for chrom, start, end in intervals))
    return str(par_bed)


@pytest.fixture
def reference(tmp_path):
    """30 kb of 'A' per contig, with 'C' at 10001 and 'G' at 20001 (1-based) to check split-block REFs."""
    seq = ["A"] * 30000
    seq[10000], seq[20000] = "C", "G"
    seq = "".join(seq)
    fasta = tmp_path / "ref.fa"
    fasta.write_text("".join(f">{chrom}\n{seq}\n" for chrom in ("chrX", "chrY", "chr1")))
    pysam.faidx(str(fasta))
    return str(fasta)


class TestInRegions:
    def test_inside_par(self):
        assert _in_regions(50000, 50000, _CHRX_PAR) is True

    def test_outside_par(self):
        assert _in_regions(5000000, 5000000, _CHRX_PAR) is False

    def test_par_start_boundary(self):
        assert _in_regions(10000, 10000, _CHRX_PAR) is False
        assert _in_regions(10001, 10001, _CHRX_PAR) is True

    def test_block_starting_before_par_overlaps(self):
        assert _in_regions(9000, 10001, _CHRX_PAR) is True

    def test_block_ending_at_par_start_does_not_overlap(self):
        assert _in_regions(9000, 10000, _CHRX_PAR) is False

    def test_block_starting_inside_par_overlaps(self):
        assert _in_regions(2781000, 2800000, _CHRX_PAR) is True

    def test_block_spanning_par_overlaps(self):
        assert _in_regions(9000, 3000000, _CHRX_PAR) is True

    def test_no_regions(self):
        assert _in_regions(1000000, 1000000, []) is False

    @pytest.mark.parametrize(
        ("pos", "end", "expected"),
        [
            (9500, 10500, [(9500, 10000, False), (10001, 10500, True)]),
            (15000, 25000, [(15000, 20000, True), (20001, 25000, False)]),
            (5000, 25000, [(5000, 10000, False), (10001, 20000, True), (20001, 25000, False)]),
            (10001, 20000, [(10001, 20000, True)]),
            (25000, 26000, [(25000, 26000, False)]),
        ],
    )
    def test_split_at_regions(self, pos, end, expected):
        assert _split_at_regions(pos, end, [(10000, 20000)]) == expected

    def test_read_par_regions(self, tmp_path):
        par_bed = tmp_path / "par.bed"
        par_bed.write_text("chrX\t10000\t2781479\nchrY\t10000\t2781479\n")
        assert _read_par_regions(str(par_bed)) == {"chrX": [(10000, 2781479)], "chrY": [(10000, 2781479)]}


class TestConvertToHaploid:
    @staticmethod
    def _convert(tmp_path, gt, pls):
        vcf_path = _write_vcf(tmp_path / "test.vcf", [("chrX", 5000000, gt, pls)])
        with pysam.VariantFile(vcf_path) as reader:
            call = _convert_to_haploid(next(reader)).samples[0]
            return call["GT"], call["GQ"], call["PL"]

    def test_diploid_homalt_to_haploid(self, tmp_path):
        gt, _, pls = self._convert(tmp_path, (1, 1), [63, 42, 0])
        assert gt == (1,)
        assert len(pls) == 2

    def test_already_haploid_unchanged(self, tmp_path):
        gt, _, pls = self._convert(tmp_path, (1,), [30, 0])
        assert (gt, pls) == ((1,), (30, 0))

    def test_tied_haploid_pls_select_first_minimum(self, tmp_path):
        assert self._convert(tmp_path, (0, 1), [0, 50, 0]) == ((0,), 0, (0, 0))

    def test_missing_pl_value_unchanged(self, tmp_path):
        vcf_path = tmp_path / "missing_pl.vcf"
        vcf_path.write_text(str(_make_header()) + "chrX\t5000000\t.\tA\t<*>\t0\t.\t.\tGT:PL\t./.:.\n")
        with pysam.VariantFile(str(vcf_path)) as reader:
            call = _convert_to_haploid(next(reader)).samples[0]
        assert call["GT"] == (None, None)
        assert call["PL"] == (None,)

    def test_missing_alt_unchanged(self, tmp_path):
        vcf_path = tmp_path / "no_alt.vcf"
        vcf_path.write_text(str(_make_header()) + "chrX\t5000000\t.\tA\t.\t0\t.\t.\tGT:PL\t0/0:0\n")
        with pysam.VariantFile(str(vcf_path)) as reader:
            call = _convert_to_haploid(next(reader)).samples[0]
        assert (call["GT"], call["PL"]) == ((0, 0), (0,))

    @pytest.mark.parametrize(
        ("pl_ref", "pl_alt"), [(0, 0), (0, 1), (0, 45), (45, 0), (12, 7), (0, 98), (0, 99), (0, 100), (5000, 0)]
    )
    def test_biallelic_fast_path_matches_general(self, tmp_path, pl_ref, pl_alt):
        _, gq, pls = self._convert(tmp_path, (0, 0), [pl_ref, 30, pl_alt])
        expected = _haploid_pls([pl_ref, pl_alt])
        assert list(pls) == expected
        assert gq == sorted(expected)[1]

    def test_multiallelic_general_path(self, tmp_path):
        vcf_path = tmp_path / "multi.vcf"
        vcf_path.write_text(str(_make_header()) + "chrX\t5000000\t.\tA\tG,<*>\t0\t.\t.\tGT:PL\t1/1:60,30,0,90,90,90\n")
        with pysam.VariantFile(str(vcf_path)) as reader:
            call = _convert_to_haploid(next(reader)).samples[0]
        assert call["PL"] == tuple(_haploid_pls([60, 0, 90]))
        assert call["GT"] == (1,)
        assert call["GQ"] == sorted(call["PL"])[1]


class TestConvertHaploidRegions:
    _MIXED_RECORDS = (
        ("chr1", 1000000, (0, 1), [30, 0, 40]),
        ("chr1", 1000100, (0, 0), [0, 30, 300], 1000200),
        ("chrX", 5000, (0, 0), [0, 30, 300], 9000),
        ("chrX", 9500, (0, 0), [0, 30, 300], 10500),
        ("chrX", 5000000, (1, 1), [60, 30, 0]),
        ("chrY", 3000000, (0, 0), [0, 30, 300], 3000100),
    )

    def test_nonpar_converted_par_preserved(self, tmp_path, reference):
        records = [
            ("chr1", 1000000, (0, 1), [30, 0, 40]),
            ("chrX", 15000, (1, 1), [60, 30, 0]),
            ("chrX", 5000000, (1, 1), [60, 30, 0]),
        ]
        input_vcf = _write_vcf(tmp_path / "input.vcf.gz", records)
        output_vcf = tmp_path / "output.vcf.gz"

        convert_haploid_regions(input_vcf, str(output_vcf), _write_par_bed(tmp_path), reference)

        assert [len(r[5]) for r in _records(output_vcf)] == [3, 3, 2]

    def test_gvcf_blocks_split_at_par_boundaries(self, tmp_path, reference):
        records = [
            ("chrX", 5000, (0, 0), [0, 30, 300], 9000),  # ends before the PAR -> converted
            ("chrX", 9500, (0, 0), [0, 30, 300], 10500),  # runs into the PAR -> split
            ("chrX", 15000, (0, 0), [0, 30, 300], 25000),  # runs out of the PAR -> split
            ("chrY", 5000, (0, 0), [0, 30, 300], 25000),  # spans the PAR -> split in three
        ]
        input_vcf = _write_vcf(tmp_path / "input.vcf.gz", records)
        par_bed = _write_par_bed(tmp_path, [("chrX", 10000, 20000), ("chrY", 10000, 20000)])
        output_vcf = tmp_path / "output.vcf.gz"

        convert_haploid_regions(input_vcf, str(output_vcf), par_bed, reference)

        haploid, diploid = ((0,), (0, 99)), ((0, 0), (0, 30, 300))  # haploid PL capped at 99
        expected = [
            ("chrX", 5000, 9000, "A", *haploid),
            ("chrX", 9500, 10000, "A", *haploid),
            ("chrX", 10001, 10500, "C", *diploid),
            ("chrX", 15000, 20000, "A", *diploid),
            ("chrX", 20001, 25000, "G", *haploid),
            ("chrY", 5000, 10000, "A", *haploid),
            ("chrY", 10001, 20000, "C", *diploid),
            ("chrY", 20001, 25000, "G", *haploid),
        ]
        with pysam.VariantFile(str(output_vcf)) as reader:
            actual = [(r.chrom, r.pos, r.stop, r.ref, r.samples[0]["GT"], r.samples[0]["PL"]) for r in reader]
        assert actual == expected

    def test_non_block_record_overlapping_par_unchanged(self, tmp_path, reference):
        vcf_path = tmp_path / "del.vcf"
        vcf_path.write_text(str(_make_header()) + "chrX\t9999\t.\tAAC\tA\t0\t.\t.\tGT:GQ:PL\t1/1:30:60,30,0\n")
        input_vcf = str(vcf_path) + ".gz"
        pysam.tabix_compress(str(vcf_path), input_vcf)
        pysam.tabix_index(input_vcf, preset="vcf")
        output_vcf = tmp_path / "output.vcf.gz"

        convert_haploid_regions(
            input_vcf, str(output_vcf), _write_par_bed(tmp_path, [("chrX", 10000, 20000)]), reference
        )

        assert [(r[3], r[5]) for r in _records(output_vcf)] == [((1, 1), (60, 30, 0))]

    def test_split_block_reference_mismatch_raises(self, tmp_path, reference):
        # REF 'A' at 10001, where the reference has 'C'
        input_vcf = _write_vcf(tmp_path / "input.vcf.gz", [("chrX", 10001, (0, 0), [0, 30, 300], 25000)])
        par_bed = _write_par_bed(tmp_path, [("chrX", 10000, 20000)])

        with pytest.raises(ValueError, match="does not match REF"):
            convert_haploid_regions(input_vcf, str(tmp_path / "out.vcf.gz"), par_bed, reference)

    def test_other_contigs_copied_verbatim(self, tmp_path, reference):
        input_vcf = _write_vcf(tmp_path / "input.vcf.gz", self._MIXED_RECORDS)
        output_vcf = str(tmp_path / "output.vcf.gz")

        convert_haploid_regions(input_vcf, output_vcf, _write_par_bed(tmp_path), reference)

        def body_lines(path):
            with pysam.BGZFile(path) as fh:
                return [line for line in fh.read().decode().splitlines() if not line.startswith("#")]

        assert body_lines(output_vcf)[:2] == body_lines(input_vcf)[:2]  # chr1 copied as raw text
        assert [r[3] for r in _records(output_vcf)] == [(0, 1), (0, 0), (0,), (0,), (0, 0), (1,), (0,)]

    @pytest.mark.parametrize("existing_index", [None, "csi"])
    def test_missing_tbi_is_created_next_to_input(self, tmp_path, existing_index, reference):
        input_vcf = _write_vcf(tmp_path / "input.vcf.gz", self._MIXED_RECORDS)
        par_bed = _write_par_bed(tmp_path)
        expected = tmp_path / "expected.vcf.gz"
        convert_haploid_regions(input_vcf, str(expected), par_bed, reference)

        (tmp_path / "input.vcf.gz.tbi").unlink()
        if existing_index == "csi":
            pysam.tabix_index(input_vcf, preset="vcf", csi=True)
        output_vcf = tmp_path / "output.vcf.gz"
        convert_haploid_regions(input_vcf, str(output_vcf), par_bed, reference)

        assert (tmp_path / "input.vcf.gz.tbi").exists()
        assert _records(output_vcf) == _records(expected)

    def test_uncompressed_vcf_raises(self, tmp_path, reference):
        plain_vcf = _write_vcf(tmp_path / "plain.vcf", self._MIXED_RECORDS)

        with pytest.raises(ValueError, match="Expected a bgzipped VCF"):
            convert_haploid_regions(plain_vcf, str(tmp_path / "out.vcf.gz"), _write_par_bed(tmp_path), reference)

    def test_sex_chromosome_without_par_intervals_converted_in_full(self, tmp_path, reference):
        records = [("chrX", 5000000, (1, 1), [60, 30, 0]), ("chrY", 15000, (1, 1), [60, 30, 0])]
        input_vcf = _write_vcf(tmp_path / "input.vcf.gz", records)
        # no chrY intervals: chrY 15000 is not PAR
        par_bed = _write_par_bed(tmp_path, [("chrX", 10000, 2781479)])
        output_vcf = tmp_path / "output.vcf.gz"

        convert_haploid_regions(input_vcf, str(output_vcf), par_bed, reference)

        assert [(r[0], len(r[5])) for r in _records(output_vcf)] == [("chrX", 2), ("chrY", 2)]

    def test_par_bed_contig_outside_sex_chromosomes_raises(self, tmp_path, reference):
        input_vcf = _write_vcf(tmp_path / "input.vcf.gz", [("chr1", 1000000, (0, 1), [30, 0, 40])])
        par_bed = _write_par_bed(tmp_path, [("chrX", 10000, 2781479), ("chr1", 0, 100)])

        with pytest.raises(ValueError, match=r"PAR BED contigs \['chr1'\]"):
            convert_haploid_regions(input_vcf, str(tmp_path / "out.vcf.gz"), par_bed, reference)

    def test_custom_sex_chromosomes(self, tmp_path, reference):
        records = [("chrX", 5000000, (1, 1), [60, 30, 0]), ("chr1", 1000000, (1, 1), [60, 30, 0])]
        input_vcf = _write_vcf(tmp_path / "input.vcf.gz", records)
        par_bed = _write_par_bed(tmp_path, [("chr1", 0, 100)])
        output_vcf = tmp_path / "output.vcf.gz"

        convert_haploid_regions(input_vcf, str(output_vcf), par_bed, reference, sex_chromosomes=["chr1"])

        assert [(r[0], len(r[5])) for r in _records(output_vcf)] == [("chrX", 3), ("chr1", 2)]

    def test_multi_sample_raises(self, tmp_path, reference):
        vcf_path = _write_vcf(tmp_path / "multi.vcf.gz", [], samples=("SAMPLE1", "SAMPLE2"))

        with pytest.raises(ValueError, match="Expected single-sample VCF"):
            convert_haploid_regions(vcf_path, str(tmp_path / "out.vcf.gz"), _write_par_bed(tmp_path), reference)
