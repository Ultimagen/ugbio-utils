import pysam
import pytest
from ugbio_filtering.convert_haploid_regions import (
    _convert_to_haploid,
    _in_regions,
    _read_par_regions,
    convert_haploid_regions,
)

_HG38_PAR = [
    ("chrX", 10000, 2781479),
    ("chrX", 155701383, 156030895),
    ("chrY", 10000, 2781479),
    ("chrY", 56887903, 57217415),
]


class TestInRegions:
    def test_inside_par(self):
        assert _in_regions("chrX", 50000, _HG38_PAR) is True

    def test_outside_par(self):
        assert _in_regions("chrX", 5000000, _HG38_PAR) is False

    def test_par_start_boundary(self):
        assert _in_regions("chrX", 10000, _HG38_PAR) is False
        assert _in_regions("chrX", 10001, _HG38_PAR) is True

    def test_block_starting_before_par_overlaps(self):
        assert _in_regions("chrX", 9000, _HG38_PAR, end=10001) is True

    def test_block_ending_at_par_start_does_not_overlap(self):
        assert _in_regions("chrX", 9000, _HG38_PAR, end=10000) is False

    def test_block_starting_inside_par_overlaps(self):
        assert _in_regions("chrX", 2781000, _HG38_PAR, end=2800000) is True

    def test_block_spanning_par_overlaps(self):
        assert _in_regions("chrX", 9000, _HG38_PAR, end=3000000) is True

    def test_autosome_not_in_par(self):
        assert _in_regions("chr1", 1000000, _HG38_PAR) is False

    def test_read_par_regions(self, tmp_path):
        par_bed = tmp_path / "par.bed"
        par_bed.write_text("chrX\t10000\t2781479\nchrY\t10000\t2781479\n")
        assert _read_par_regions(str(par_bed)) == {
            "chrX": [("chrX", 10000, 2781479)],
            "chrY": [("chrY", 10000, 2781479)],
        }


class TestConvertToHaploid:
    def _make_vcf_with_variant(self, tmp_path, gt, pls, chrom="chrX", pos=5000000):
        vcf_path = str(tmp_path / "test.vcf")
        header = pysam.VariantHeader()
        header.add_sample("SAMPLE")
        header.add_line(f"##contig=<ID={chrom}>")
        header.add_line('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
        header.add_line('##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">')
        header.add_line('##FORMAT=<ID=PL,Number=G,Type=Integer,Description="Phred-scaled likelihoods">')
        vcf = pysam.VariantFile(vcf_path, "w", header=header)
        rec = vcf.new_record(contig=chrom, start=pos - 1, stop=pos, alleles=("A", "G"))
        rec.samples["SAMPLE"]["GT"] = gt
        rec.samples["SAMPLE"]["GQ"] = min(pls) if min(pls) > 0 else sorted(pls)[1] if len(pls) > 1 else 0
        rec.samples["SAMPLE"]["PL"] = pls
        vcf.write(rec)
        vcf.close()
        return vcf_path

    def test_diploid_homalt_to_haploid(self, tmp_path):
        vcf_path = self._make_vcf_with_variant(tmp_path, (1, 1), [63, 42, 0])
        reader = pysam.VariantFile(vcf_path)
        variant = next(reader)
        result = _convert_to_haploid(variant)
        assert len(result.samples[0]["PL"]) == 2
        assert result.samples[0]["GT"] == (1,)

    def test_already_haploid_unchanged(self, tmp_path):
        vcf_path = self._make_vcf_with_variant(tmp_path, (1,), [30, 0])
        reader = pysam.VariantFile(vcf_path)
        variant = next(reader)
        result = _convert_to_haploid(variant)
        assert result.samples[0]["PL"] == (30, 0)
        assert result.samples[0]["GT"] == (1,)

    def test_tied_haploid_pls_select_first_minimum(self, tmp_path):
        vcf_path = self._make_vcf_with_variant(tmp_path, (0, 1), [0, 50, 0])
        reader = pysam.VariantFile(vcf_path)
        variant = next(reader)
        result = _convert_to_haploid(variant)
        assert result.samples[0]["PL"] == (0, 0)
        assert result.samples[0]["GT"] == (0,)
        assert result.samples[0]["GQ"] == 0


class TestConvertHaploidRegions:
    @staticmethod
    def _write_par_bed(tmp_path):
        par_bed = tmp_path / "par.bed"
        par_bed.write_text("".join(f"{chrom}\t{start}\t{end}\n" for chrom, start, end in _HG38_PAR))
        return str(par_bed)

    def _make_test_vcf(self, tmp_path, records):
        vcf_path = str(tmp_path / "input.vcf.gz")
        header = pysam.VariantHeader()
        header.add_sample("SAMPLE")
        for chrom in ("chrX", "chrY", "chr1"):
            header.add_line(f"##contig=<ID={chrom}>")
        header.add_line('##INFO=<ID=END,Number=1,Type=Integer,Description="End position">')
        header.add_line('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
        header.add_line('##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">')
        header.add_line('##FORMAT=<ID=PL,Number=G,Type=Integer,Description="Phred-scaled likelihoods">')
        vcf = pysam.VariantFile(vcf_path, "wz", header=header)
        for chrom, pos, gt, pls, *block_end in records:
            if block_end:
                # gVCF reference block spanning [pos, END]
                rec = vcf.new_record(contig=chrom, start=pos - 1, stop=block_end[0], alleles=("A", "<*>"))
            else:
                rec = vcf.new_record(contig=chrom, start=pos - 1, stop=pos, alleles=("A", "G"))
            rec.samples["SAMPLE"]["GT"] = gt
            rec.samples["SAMPLE"]["GQ"] = 30
            rec.samples["SAMPLE"]["PL"] = pls
            vcf.write(rec)
        vcf.close()
        pysam.tabix_index(vcf_path, preset="vcf", force=True)
        return vcf_path

    def test_nonpar_converted_par_preserved(self, tmp_path):
        records = [
            ("chr1", 1000000, (0, 1), [30, 0, 40]),
            ("chrX", 15000, (1, 1), [60, 30, 0]),
            ("chrX", 5000000, (1, 1), [60, 30, 0]),
        ]
        input_vcf = self._make_test_vcf(tmp_path, records)
        output_vcf = str(tmp_path / "output.vcf.gz")

        convert_haploid_regions(input_vcf, output_vcf, self._write_par_bed(tmp_path))

        reader = pysam.VariantFile(output_vcf)
        results = list(reader)

        assert len(results[0].samples[0]["PL"]) == 3
        assert len(results[1].samples[0]["PL"]) == 3
        assert len(results[2].samples[0]["PL"]) == 2

    def test_gvcf_blocks_overlapping_par_preserved(self, tmp_path):
        records = [
            ("chrX", 5000, (0, 0), [0, 30, 300], 9000),  # ends before PAR1 -> converted
            ("chrX", 9500, (0, 0), [0, 30, 300], 10500),  # starts before PAR1, ends inside -> preserved
            ("chrX", 2781000, (0, 0), [0, 30, 300], 2782000),  # starts inside PAR1, ends after -> preserved
            ("chrX", 2782000, (0, 0), [0, 30, 300], 2783000),  # after PAR1 -> converted
            ("chrX", 155700000, (0, 0), [0, 30, 300], 155800000),  # runs into PAR2 -> preserved
        ]
        input_vcf = self._make_test_vcf(tmp_path, records)
        output_vcf = str(tmp_path / "output.vcf.gz")

        convert_haploid_regions(input_vcf, output_vcf, self._write_par_bed(tmp_path))

        with pysam.VariantFile(output_vcf) as reader:
            results = [(rec.stop, rec.samples[0]["GT"], rec.samples[0]["PL"]) for rec in reader]

        assert [stop for stop, _, _ in results] == [r[4] for r in records]
        assert results[0][1:] == ((0,), (0, 300))
        assert results[1][1:] == ((0, 0), (0, 30, 300))
        assert results[2][1:] == ((0, 0), (0, 30, 300))
        assert results[3][1:] == ((0,), (0, 300))
        assert results[4][1:] == ((0, 0), (0, 30, 300))

    _MIXED_RECORDS = (
        ("chr1", 1000000, (0, 1), [30, 0, 40]),
        ("chr1", 1000100, (0, 0), [0, 30, 300], 1000200),
        ("chrX", 5000, (0, 0), [0, 30, 300], 9000),
        ("chrX", 9500, (0, 0), [0, 30, 300], 10500),
        ("chrX", 5000000, (1, 1), [60, 30, 0]),
        ("chrY", 3000000, (0, 0), [0, 30, 300], 3000100),
    )

    def test_indexed_input_copies_other_contigs_verbatim(self, tmp_path):
        input_vcf = self._make_test_vcf(tmp_path, self._MIXED_RECORDS)
        output_vcf = str(tmp_path / "output.vcf.gz")

        convert_haploid_regions(input_vcf, output_vcf, self._write_par_bed(tmp_path), threads=2)

        def body_lines(path):
            with pysam.BGZFile(path) as fh:
                return [line for line in fh.read().decode().splitlines() if not line.startswith("#")]

        in_lines, out_lines = body_lines(input_vcf), body_lines(output_vcf)
        assert out_lines[:2] == in_lines[:2]  # chr1 copied as raw text
        with pysam.VariantFile(output_vcf) as reader:
            gts = [rec.samples[0]["GT"] for rec in reader]
        assert gts == [(0, 1), (0, 0), (0,), (0, 0), (1,), (0,)]

    def test_indexed_and_unindexed_inputs_give_same_genotypes(self, tmp_path):
        indexed_vcf = self._make_test_vcf(tmp_path, self._MIXED_RECORDS)
        plain_vcf = str(tmp_path / "input.vcf")
        with pysam.BGZFile(indexed_vcf) as src, open(plain_vcf, "wb") as dst:
            dst.write(src.read())
        par_bed = self._write_par_bed(tmp_path)

        results = []
        for name, input_vcf in (("indexed", indexed_vcf), ("plain", plain_vcf)):
            output_vcf = str(tmp_path / f"{name}.out.vcf.gz")
            convert_haploid_regions(input_vcf, output_vcf, par_bed)
            with pysam.VariantFile(output_vcf) as reader:
                results.append(
                    [
                        (r.chrom, r.pos, r.stop, r.samples[0]["GT"], r.samples[0]["GQ"], r.samples[0]["PL"])
                        for r in reader
                    ]
                )
        assert results[0] == results[1]
        assert len(results[0]) == len(self._MIXED_RECORDS)

    def test_par_bed_defines_sex_chromosomes(self, tmp_path):
        records = [("chrX", 5000000, (1, 1), [60, 30, 0])]
        input_vcf = self._make_test_vcf(tmp_path, records)
        output_vcf = str(tmp_path / "output.vcf.gz")

        convert_haploid_regions(input_vcf, output_vcf, self._write_par_bed(tmp_path))

        reader = pysam.VariantFile(output_vcf)
        result = next(reader)
        assert len(result.samples[0]["PL"]) == 2

    def test_multi_sample_raises(self, tmp_path):
        vcf_path = str(tmp_path / "multi.vcf.gz")
        header = pysam.VariantHeader()
        header.add_sample("SAMPLE1")
        header.add_sample("SAMPLE2")
        header.add_line("##contig=<ID=chrX>")
        header.add_line('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
        header.add_line('##FORMAT=<ID=PL,Number=G,Type=Integer,Description="Phred-scaled likelihoods">')
        vcf = pysam.VariantFile(vcf_path, "wz", header=header)
        vcf.close()

        with pytest.raises(ValueError, match="Expected single-sample VCF"):
            convert_haploid_regions(vcf_path, str(tmp_path / "out.vcf.gz"), self._write_par_bed(tmp_path))
