from pathlib import Path

import pysam
import pytest
from ugbio_cnv.merge_cnv_sv import merge_cnv_sv_vcfs


@pytest.fixture
def fasta_index():
    """Path to dummy FASTA index file."""
    return str(Path(__file__).parent.parent / "resources" / "dummy.fasta.fai")


def make_cnv_record(
    vcf,
    contig,
    pos,
    stop,
    record_id,
    svtype="DEL",
    svlen=None,
    qual=50.0,
    filter_val="PASS",
    cnv_source=None,
    **info,
):
    """Create a simple CNV-style record for merge tests."""
    record = vcf.new_record()
    record.contig = contig
    record.pos = pos
    record.stop = stop
    record.id = record_id
    record.alleles = ("N", f"<{svtype}>")
    record.info["SVTYPE"] = svtype
    record.info["SVLEN"] = (svlen if svlen is not None else stop - pos,)
    record.info["CIPOS"] = (-250, 251)
    if cnv_source is not None:
        record.info["CNV_SOURCE"] = (cnv_source,)
    record.qual = qual
    if filter_val:
        record.filter.add(filter_val)
    record.samples["test_sample"]["GT"] = (0, 1)

    for key, value in info.items():
        record.info[key] = value

    return record


class TestMergeCnvSvVcfs:
    """Tests for merge_cnv_sv_vcfs."""

    @pytest.fixture
    def cnv_vcf_header(self):
        """Create VCF header with required fields."""
        header = pysam.VariantHeader()
        header.add_line("##fileformat=VCFv4.2")
        header.add_line("##contig=<ID=chr1,length=248956422>")
        header.add_line('##INFO=<ID=END,Number=1,Type=Integer,Description="End position">')
        header.add_line('##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of SV">')
        header.add_line('##INFO=<ID=SVLEN,Number=.,Type=Integer,Description="SV length">')
        header.add_line('##INFO=<ID=CIPOS,Number=2,Type=Integer,Description="Confidence interval around POS">')
        header.add_line('##INFO=<ID=CNV_SOURCE,Number=.,Type=String,Description="CNV caller source">')
        header.add_line('##FILTER=<ID=PASS,Description="Passed all filters">')
        header.add_line('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
        header.add_sample("test_sample")
        return header

    @pytest.fixture
    def simple_cnv_vcf(self, tmp_path, cnv_vcf_header):
        """Create simple CNV VCF with non-overlapping variants."""
        vcf_path = tmp_path / "test_cnv.vcf.gz"
        with pysam.VariantFile(str(vcf_path), "w", header=cnv_vcf_header) as vcf:
            vcf.write(make_cnv_record(vcf, "chr1", 1000, 2000, "CNV1", "DEL", qual=35.0, cnv_source="depth"))
            vcf.write(make_cnv_record(vcf, "chr1", 8000, 9000, "CNV2", "DUP", qual=38.0, cnv_source="depth"))
            vcf.write(make_cnv_record(vcf, "chr1", 10000, 15000, "CNV3", "DEL", qual=32.0, cnv_source="depth"))
        pysam.tabix_index(str(vcf_path), preset="vcf", force=True)
        return vcf_path

    @pytest.fixture
    def simple_sv_vcf(self, tmp_path, cnv_vcf_header):
        """Create SV VCF with variants at different length and quality thresholds."""
        vcf_path = tmp_path / "test_sv.vcf.gz"
        with pysam.VariantFile(str(vcf_path), "w", header=cnv_vcf_header) as vcf:
            vcf.write(make_cnv_record(vcf, "chr1", 1000, 1800, "SV1", "DEL", qual=700.0))
            vcf.write(make_cnv_record(vcf, "chr1", 3000, 4500, "SV2", "DEL", qual=500.0))
            vcf.write(make_cnv_record(vcf, "chr1", 5000, 7000, "SV3", "DUP", qual=800.0))
            vcf.write(make_cnv_record(vcf, "chr1", 20000000, 26000000, "SV4", "DEL", qual=900.0))
        pysam.tabix_index(str(vcf_path), preset="vcf", force=True)
        return vcf_path

    def test_parameter_filtering(self, tmp_path, simple_cnv_vcf, simple_sv_vcf, fasta_index):
        """Verify min_sv_length, max_sv_length, and min_sv_qual filtering."""
        output_vcf = tmp_path / "merged_output.vcf.gz"

        result_vcf = merge_cnv_sv_vcfs(
            cnv_vcf=str(simple_cnv_vcf),
            sv_vcf=str(simple_sv_vcf),
            output_vcf=str(output_vcf),
            fasta_index=fasta_index,
            min_sv_length=1000,
            max_sv_length=5000000,
            min_sv_qual=600,
            distance=0,
            pctsize=0.5,
        )

        assert Path(result_vcf).exists()

        with pysam.VariantFile(result_vcf) as vcf:
            records = list(vcf)
            record_ids = [record.id for record in records]

            # CNV records should all be present
            assert "CNV1" in record_ids
            assert "CNV2" in record_ids
            assert "CNV3" in record_ids

            # SV3 passes all filters (qual >= 600, size OK) - participates in merge
            assert "SV3" in record_ids

            # SV1 is PASS but too short (800bp < 1000bp min) - included as small DEL/DUP
            assert "SV1" in record_ids, "SV1 should be in output (PASS but below size threshold)"

            # SV2 is PASS, size OK (1500bp >= 1000bp) but low quality (qual=500 < 600) - NOT included
            assert "SV2" not in record_ids, "SV2 should NOT be in output (meets size but not quality threshold)"

            # SV4 filtered by max_sv_length (6Mb > 5Mb) and no CNV overlap - still excluded
            assert "SV4" not in record_ids, "SV4 should not be in output (too large, no CNV overlap)"

            # Total: 3 CNVs + 2 SVs (SV1, SV3) = 5 variants
            assert len(records) == 5

    def test_large_sv_with_cnv_overlap(self, tmp_path, cnv_vcf_header, fasta_index):
        """Test that large SVs are kept if they overlap with CNV calls."""
        # Create CNV VCF with a variant that will overlap with large SV
        cnv_vcf_path = tmp_path / "cnv_with_large_region.vcf.gz"
        with pysam.VariantFile(str(cnv_vcf_path), "w", header=cnv_vcf_header) as vcf:
            # Write in sorted order (by position)
            # Another non-overlapping CNV
            vcf.write(make_cnv_record(vcf, "chr1", 10000, 15000, "CNV_SMALL", "DUP", qual=38.0, cnv_source="depth"))
            # Large CNV (5Mb) that will overlap substantially with the large SV
            # This ensures >50% reciprocal overlap for collapse to occur
            vcf.write(make_cnv_record(vcf, "chr1", 1000000, 6000000, "CNV_LARGE", "DEL", qual=35.0, cnv_source="depth"))
        pysam.tabix_index(str(cnv_vcf_path), preset="vcf", force=True)

        # Create SV VCF with a large SV (7Mb) that overlaps with CNV_LARGE
        sv_vcf_path = tmp_path / "sv_with_large.vcf.gz"
        with pysam.VariantFile(str(sv_vcf_path), "w", header=cnv_vcf_header) as vcf:
            # Write in sorted order (by position)
            # Regular SV that should pass filters
            vcf.write(make_cnv_record(vcf, "chr1", 10500, 12500, "SV_SMALL", "DUP", qual=850.0))
            # Large SV (7Mb) that overlaps substantially with CNV_LARGE (1M-6M)
            # Overlap: 1M-6M = 5Mb out of 7Mb = 71% of SV, 100% of CNV
            vcf.write(make_cnv_record(vcf, "chr1", 1000000, 8000000, "SV_LARGE", "DEL", qual=800.0))
        pysam.tabix_index(str(sv_vcf_path), preset="vcf", force=True)

        output_vcf = tmp_path / "merged_large_sv.vcf.gz"

        result_vcf = merge_cnv_sv_vcfs(
            cnv_vcf=str(cnv_vcf_path),
            sv_vcf=str(sv_vcf_path),
            output_vcf=str(output_vcf),
            fasta_index=fasta_index,
            min_sv_length=1000,
            max_sv_length=5000000,  # 5Mb limit
            min_sv_qual=0,
            pctsize=0.5,
            distance=0,
        )

        assert Path(result_vcf).exists()

        with pysam.VariantFile(result_vcf) as vcf:
            records = list(vcf)
            record_ids = [record.id for record in records]

            # Large SV should be kept because it overlaps with CNV_LARGE
            assert "SV_LARGE" in record_ids, "Large SV with CNV overlap should be kept"

            # Regular SV should be kept (within size limits)
            assert "SV_SMALL" in record_ids

            # Check that the large SV has CNV_SOURCE indicating merge
            large_sv_record = next(r for r in records if r.id == "SV_LARGE")
            cnv_sources = large_sv_record.info.get("CNV_SOURCE", [])
            # Should have both gridss (SV source) and CNV source
            assert len(cnv_sources) > 1, "Large SV should have multiple CNV_SOURCE entries"
            assert any(src != "gridss" for src in cnv_sources), "Large SV should have non-gridss CNV_SOURCE"

    def test_large_sv_without_cnv_overlap(self, tmp_path, cnv_vcf_header, fasta_index):
        """Test that large SVs without CNV overlap are filtered out."""
        # Create CNV VCF with variants that DON'T overlap with large SV
        cnv_vcf_path = tmp_path / "cnv_no_overlap.vcf.gz"
        with pysam.VariantFile(str(cnv_vcf_path), "w", header=cnv_vcf_header) as vcf:
            vcf.write(make_cnv_record(vcf, "chr1", 1000, 2000, "CNV1", "DEL", qual=35.0, cnv_source="depth"))
            vcf.write(make_cnv_record(vcf, "chr1", 10000, 15000, "CNV2", "DUP", qual=38.0, cnv_source="depth"))
        pysam.tabix_index(str(cnv_vcf_path), preset="vcf", force=True)

        # Create SV VCF with a large SV (7Mb) that does NOT overlap with any CNV
        sv_vcf_path = tmp_path / "sv_no_overlap.vcf.gz"
        with pysam.VariantFile(str(sv_vcf_path), "w", header=cnv_vcf_header) as vcf:
            # Write in sorted order (by position)
            # Regular SV that should pass filters
            vcf.write(make_cnv_record(vcf, "chr1", 5000, 7000, "SV_REGULAR", "DUP", qual=800.0))
            # Large SV (7Mb) at a location with no CNV overlap
            vcf.write(make_cnv_record(vcf, "chr1", 20000000, 27000000, "SV_LARGE_NO_OVERLAP", "DEL", qual=900.0))
        pysam.tabix_index(str(sv_vcf_path), preset="vcf", force=True)

        output_vcf = tmp_path / "merged_no_overlap.vcf.gz"

        result_vcf = merge_cnv_sv_vcfs(
            cnv_vcf=str(cnv_vcf_path),
            sv_vcf=str(sv_vcf_path),
            output_vcf=str(output_vcf),
            fasta_index=fasta_index,
            min_sv_length=1000,
            max_sv_length=5000000,  # 5Mb limit
            min_sv_qual=0,
            pctsize=0.5,
            distance=0,
        )

        assert Path(result_vcf).exists()

        with pysam.VariantFile(result_vcf) as vcf:
            records = list(vcf)
            record_ids = [record.id for record in records]

            # Large SV without CNV overlap should be filtered out
            assert "SV_LARGE_NO_OVERLAP" not in record_ids, "Large SV without CNV overlap should be filtered"

            # Regular SV should be kept (within size limits)
            assert "SV_REGULAR" in record_ids

            # CNVs should still be present
            assert "CNV1" in record_ids
            assert "CNV2" in record_ids

    def test_excluded_svs_in_output(self, tmp_path, cnv_vcf_header, fasta_index):
        """Test that excluded SVs (non-DEL/DUP incl. BND, non-PASS DEL/DUP, small PASS DEL/DUP) are in output."""
        # Create CNV VCF (non-overlapping with SV_DEL_PASS)
        cnv_vcf_path = tmp_path / "test_cnv_excluded.vcf.gz"
        with pysam.VariantFile(str(cnv_vcf_path), "w", header=cnv_vcf_header) as vcf:
            vcf.write(make_cnv_record(vcf, "chr1", 25000, 26000, "CNV1", "DEL", qual=35.0, cnv_source="depth"))
        pysam.tabix_index(str(cnv_vcf_path), preset="vcf", force=True)

        # Create SV VCF with mixed SV types and filter statuses
        sv_vcf_header = cnv_vcf_header.copy()
        sv_vcf_header.filters.add("LowQual", None, None, "Low quality")

        sv_vcf_path = tmp_path / "test_sv_mixed.vcf.gz"
        with pysam.VariantFile(str(sv_vcf_path), "w", header=sv_vcf_header) as vcf:
            # Write in sorted order by position
            # PASS DEL - should be merged (not overlapping with CNV1)
            vcf.write(make_cnv_record(vcf, "chr1", 1200, 3200, "SV_DEL_PASS", "DEL", qual=700.0))

            # INV type - should be excluded from merge but included in output
            inv_rec = make_cnv_record(vcf, "chr1", 5000, 7000, "SV_INV", "INV", qual=800.0)
            inv_rec.info["SVTYPE"] = "INV"
            vcf.write(inv_rec)

            # BND type - should be excluded from merge but included in output
            bnd_rec = make_cnv_record(vcf, "chr1", 10000, 12000, "SV_BND", "BND", qual=750.0)
            bnd_rec.info["SVTYPE"] = "BND"
            vcf.write(bnd_rec)

            # DEL with failed filter - should be excluded from merge but included in output
            low_qual_del = make_cnv_record(
                vcf, "chr1", 15000, 17000, "SV_DEL_LOWQUAL", "DEL", qual=300.0, filter_val="LowQual"
            )
            vcf.write(low_qual_del)

            # Short PASS DEL below min_sv_length - should be included as small PASS DEL/DUP
            short_del = make_cnv_record(vcf, "chr1", 20000, 20500, "SV_DEL_SHORT", "DEL", qual=700.0)
            vcf.write(short_del)
        pysam.tabix_index(str(sv_vcf_path), preset="vcf", force=True)

        output_vcf = tmp_path / "merged_with_excluded.vcf.gz"

        result_vcf = merge_cnv_sv_vcfs(
            cnv_vcf=str(cnv_vcf_path),
            sv_vcf=str(sv_vcf_path),
            output_vcf=str(output_vcf),
            fasta_index=fasta_index,
            min_sv_length=1000,
            min_sv_qual=600,
            pctsize=0.5,
            distance=0,
        )

        assert Path(result_vcf).exists()

        with pysam.VariantFile(result_vcf) as vcf:
            records = list(vcf)
            record_ids = [record.id for record in records]

            # CNV should be present
            assert "CNV1" in record_ids

            # PASS DEL should be present (merged)
            assert "SV_DEL_PASS" in record_ids

            # INV should be present (excluded but added back)
            assert "SV_INV" in record_ids, "INV should be in output"

            # BND should be present (excluded but added back)
            assert "SV_BND" in record_ids, "BND should be in output"

            # Failed filter DEL should be present (excluded but added back)
            assert "SV_DEL_LOWQUAL" in record_ids, "Non-PASS DEL should be in output"

            # Short PASS DEL should be present (small PASS DEL/DUP added back)
            assert "SV_DEL_SHORT" in record_ids, "Small PASS DEL should be in output"

            # Verify filter values are preserved
            for record in records:
                if record.id == "SV_DEL_LOWQUAL":
                    assert "LowQual" in record.filter, "Filter value should be preserved"
                if record.id in ["SV_INV", "SV_DEL_SHORT"]:
                    assert "PASS" in record.filter, "PASS filter should be preserved"

    def test_breakend_pairs_in_output(self, tmp_path, cnv_vcf_header, fasta_index):
        """Both breakends of a BND pair are added back to the output unchanged."""
        cnv_vcf_path = tmp_path / "test_cnv_bnd.vcf.gz"
        with pysam.VariantFile(str(cnv_vcf_path), "w", header=cnv_vcf_header) as vcf:
            vcf.write(make_cnv_record(vcf, "chr1", 50000, 60000, "CNV1", "DEL", qual=35.0, cnv_source="depth"))
        pysam.tabix_index(str(cnv_vcf_path), preset="vcf", force=True)

        sv_vcf_header = cnv_vcf_header.copy()
        sv_vcf_header.add_line('##INFO=<ID=MATEID,Number=.,Type=String,Description="ID of mate breakend">')
        sv_vcf_path = tmp_path / "test_sv_bnd.vcf.gz"
        # Inversion-type breakend pair as written by the GRIDSS converter (no END or SVLEN)
        breakends = [
            ("BND_1o", 10000, "T", "T]chr1:30000]", "BND_1h"),
            ("BND_1h", 30000, "G", "G]chr1:10000]", "BND_1o"),
        ]
        with pysam.VariantFile(str(sv_vcf_path), "w", header=sv_vcf_header) as vcf:
            vcf.write(make_cnv_record(vcf, "chr1", 5000, 5500, "SV_DEL_SHORT", "DEL", qual=700.0))
            for record_id, pos, ref, alt, mate_id in breakends:
                record = vcf.new_record(contig="chr1", start=pos - 1, alleles=(ref, alt), id=record_id, qual=2000.0)
                record.info["SVTYPE"] = "BND"
                record.info["MATEID"] = (mate_id,)
                record.filter.add("PASS")
                record.samples["test_sample"]["GT"] = (1, 1)
                vcf.write(record)
        pysam.tabix_index(str(sv_vcf_path), preset="vcf", force=True)

        output_vcf = tmp_path / "merged_with_bnd.vcf.gz"
        merge_cnv_sv_vcfs(
            cnv_vcf=str(cnv_vcf_path),
            sv_vcf=str(sv_vcf_path),
            output_vcf=str(output_vcf),
            fasta_index=fasta_index,
            min_sv_length=1000,
            min_sv_qual=600,
        )

        with pysam.VariantFile(str(output_vcf)) as vcf:
            records = {record.id: record for record in vcf}
            assert {"CNV1", "SV_DEL_SHORT", "BND_1o", "BND_1h"} <= set(records)
            for record_id, pos, _, alt, mate_id in breakends:
                record = records[record_id]
                assert record.pos == pos
                assert record.alts == (alt,)
                assert record.info["MATEID"] == (mate_id,)
                assert "END" not in record.info
                assert "SVLEN" not in record.info
                assert record.stop == pos
                assert record.filter.keys() == ["PASS"]

    def test_excluded_cnvs_lack_merge_metadata(self, tmp_path, cnv_vcf_header, fasta_index):
        """Verify excluded (non-PASS) CNVs have CNV_SOURCE but lack CNV_ID.

        Non-PASS CNVs pass through the combine step (so they get CNV_SOURCE)
        but don't participate in collapse/merge (so they lack CNV_ID).
        """
        # Add LowQual filter to header
        cnv_header_with_filter = cnv_vcf_header.copy()
        cnv_header_with_filter.filters.add("LowQual", None, None, "Low quality CNV")

        # Create CNV VCF with PASS and non-PASS variants
        cnv_vcf_path = tmp_path / "cnv_mixed_filters.vcf.gz"
        with pysam.VariantFile(str(cnv_vcf_path), "w", header=cnv_header_with_filter) as vcf:
            # PASS CNV - will participate in merge
            vcf.write(
                make_cnv_record(
                    vcf, "chr1", 1000, 3000, "CNV_PASS", "DEL", qual=40.0, filter_val="PASS", cnv_source="depth"
                )
            )
            # Non-PASS CNV - will be excluded from merge
            vcf.write(
                make_cnv_record(
                    vcf,
                    "chr1",
                    5000,
                    7000,
                    "CNV_LOWQUAL",
                    "DEL",
                    qual=25.0,
                    filter_val="LowQual",
                    cnv_source="depth",
                )
            )
            # Another PASS CNV - non-overlapping
            vcf.write(
                make_cnv_record(
                    vcf, "chr1", 10000, 12000, "CNV_PASS2", "DUP", qual=45.0, filter_val="PASS", cnv_source="depth"
                )
            )
        pysam.tabix_index(str(cnv_vcf_path), preset="vcf", force=True)

        # Create SV VCF with variants
        sv_vcf_path = tmp_path / "sv_simple.vcf.gz"
        with pysam.VariantFile(str(sv_vcf_path), "w", header=cnv_vcf_header) as vcf:
            # Overlaps CNV_PASS - will merge
            vcf.write(make_cnv_record(vcf, "chr1", 1500, 2500, "SV_OVERLAP", "DEL", qual=800.0))
            # Non-overlapping - regular variant
            vcf.write(make_cnv_record(vcf, "chr1", 20000, 22000, "SV_NO_OVERLAP", "DUP", qual=750.0))
        pysam.tabix_index(str(sv_vcf_path), preset="vcf", force=True)

        output_vcf = tmp_path / "merged_test_excluded_cnv.vcf.gz"

        result_vcf = merge_cnv_sv_vcfs(
            cnv_vcf=str(cnv_vcf_path),
            sv_vcf=str(sv_vcf_path),
            output_vcf=str(output_vcf),
            fasta_index=fasta_index,
            min_sv_length=1000,
            min_sv_qual=0,
            pctsize=0.5,
            distance=0,
        )

        assert Path(result_vcf).exists()

        with pysam.VariantFile(result_vcf) as vcf:
            records = list(vcf)
            record_dict = {r.id: r for r in records}

            # Verify excluded CNV is present
            assert "CNV_LOWQUAL" in record_dict, "Non-PASS CNV should be in output"

            # Verify excluded CNV HAS CNV_SOURCE (from combine step) but LACKS CNV_ID
            excluded_cnv = record_dict["CNV_LOWQUAL"]
            assert "CNV_SOURCE" in excluded_cnv.info, "Non-PASS CNV should have CNV_SOURCE (went through combine step)"
            assert (
                "CNV_ID" not in excluded_cnv.info
            ), "Non-PASS CNV should NOT have CNV_ID (didn't participate in collapse/merge)"

            # Verify filter is preserved
            assert "LowQual" in excluded_cnv.filter, "Filter should be preserved"

            # Verify merged variant HAS CNV_SOURCE and CNV_ID (positive control)
            merged_sv = record_dict["SV_OVERLAP"]
            cnv_sources = merged_sv.info.get("CNV_SOURCE", [])
            assert len(cnv_sources) > 1, "Merged SV should have multiple CNV_SOURCE entries"
            assert "CNV_ID" in merged_sv.info, "Merged SV should have CNV_ID from collapse"

            # Verify non-merged PASS CNV has CNV_SOURCE but no CNV_ID
            pass_cnv = record_dict["CNV_PASS2"]
            assert "CNV_SOURCE" in pass_cnv.info, "PASS CNV should have CNV_SOURCE from combine"
            assert "CNV_ID" not in pass_cnv.info, "Non-merged PASS CNV should not have CNV_ID"

    @staticmethod
    def _merge_one_pair(tmp_path, header, fasta_index, cnv, sv, **kwargs):
        """Merge one CNV (start, end, QUAL) with one SV of the same type; returns the output records by ID."""
        paths = {}
        for record_id, (start, end, qual), source in (("CNV", cnv, "depth"), ("SV", sv, None)):
            paths[record_id] = str(tmp_path / f"{record_id}.vcf.gz")
            with pysam.VariantFile(paths[record_id], "w", header=header) as vcf:
                vcf.write(make_cnv_record(vcf, "chr1", start, end, record_id, qual=qual, cnv_source=source))
            pysam.tabix_index(paths[record_id], preset="vcf", force=True)
        merged = merge_cnv_sv_vcfs(
            paths["CNV"], paths["SV"], str(tmp_path / "merged.vcf.gz"), fasta_index=fasta_index, **kwargs
        )
        with pysam.VariantFile(merged) as vcf:
            records = list(vcf)
        assert [r.start for r in records] == sorted(r.start for r in records)
        assert len({r.id for r in records}) == len(records)
        return {r.id: r for r in records}

    def test_cnv_longer_than_the_kept_sv_is_not_lost(self, tmp_path, cnv_vcf_header, fasta_index):
        """An SV inside a CNV call of up to twice its size merges with it, but the CNV call stays in the output."""
        records = self._merge_one_pair(
            tmp_path, cnv_vcf_header, fasta_index, cnv=(20560801, 26670900, 24), sv=(23485236, 26670938, 1146)
        )
        assert set(records) == {"CNV", "SV"}
        cnv, sv = records["CNV"], records["SV"]
        assert (cnv.pos, cnv.stop, cnv.qual, cnv.filter.keys()) == (20560801, 26670900, 24, ["PASS"])
        assert cnv.info["CNV_SOURCE"] == ("depth",)
        assert not {"MatchId", "CollapseId", "NumCollapsed", "NumConsolidated", "CNV_ID"} & set(cnv.info)
        assert (sv.pos, sv.stop) == (23485236, 26670938)
        assert sv.info["CNV_SOURCE"] == ("depth", "gridss")
        assert sv.info["CNV_ID"] == ("CNV",)

    @pytest.mark.parametrize(
        ("sv_start", "expected"),
        [
            (100999, {"SV"}),  # 999 bases of the CNV call are outside the SV call
            (101000, {"SV", "CNV"}),  # 1000 bases
            (90000, {"SV"}),  # the CNV call is inside the SV call
        ],
    )
    def test_uncovered_length_threshold(self, tmp_path, cnv_vcf_header, fasta_index, sv_start, expected):
        """The CNV call is kept next to the SV call from min_uncovered_length uncovered bases."""
        records = self._merge_one_pair(
            tmp_path, cnv_vcf_header, fasta_index, cnv=(100000, 120000, 24), sv=(sv_start, 120000, 1146)
        )
        assert set(records) == expected
        assert records["SV"].info["CNV_ID"] == ("CNV",)

    @pytest.mark.parametrize(
        ("cnv_start", "expected"),
        [(100999, {"CNV"}), (101000, {"CNV", "SV"})],  # 999 and 1000 bases of the SV call are outside the CNV call
    )
    def test_sv_longer_than_the_kept_cnv_is_not_lost(self, tmp_path, cnv_vcf_header, fasta_index, cnv_start, expected):
        """An SV call merged into a higher-QUAL CNV call is written back like a CNV call, with the sources of both."""
        records = self._merge_one_pair(
            tmp_path, cnv_vcf_header, fasta_index, cnv=(cnv_start, 120000, 90), sv=(100000, 120000, 50)
        )
        assert set(records) == expected
        assert {r.info["CNV_SOURCE"] for r in records.values()} == {("depth", "gridss")}
        assert records["CNV"].info["CNV_ID"] == ("SV",)
        if "SV" in records:
            sv = records["SV"]
            assert (sv.pos, sv.stop, sv.qual, sv.filter.keys()) == (100000, 120000, 50, ["PASS"])
            assert not {"MatchId", "CollapseId", "NumCollapsed", "NumConsolidated", "CNV_ID"} & set(sv.info)

    def test_large_sv_longer_than_the_kept_cnv_is_not_lost(self, tmp_path, cnv_vcf_header, fasta_index):
        """The SV call that is written back merged with a CNV call, so max_sv_length does not remove it."""
        calls = {"cnv": (22000000, 27000000, 90), "sv": (20000000, 27000000, 50)}
        records = self._merge_one_pair(tmp_path, cnv_vcf_header, fasta_index, max_sv_length=5000000, **calls)
        assert set(records) == {"CNV", "SV"}

    @pytest.mark.parametrize("merged_type", ["CNV", "SV"])
    def test_two_calls_of_one_caller_leave_only_the_kept_one(self, tmp_path, cnv_vcf_header, fasta_index, merged_type):
        """Of two matching CNV calls, or SV calls, only the higher-QUAL one stays, whatever it leaves uncovered."""
        paths = {}
        for call_type, source in (("CNV", "depth"), ("SV", None)):
            paths[call_type] = str(tmp_path / f"{call_type}.vcf.gz")
            with pysam.VariantFile(paths[call_type], "w", header=cnv_vcf_header) as vcf:
                if call_type == merged_type:
                    vcf.write(make_cnv_record(vcf, "chr1", 100000, 120000, "LOW", qual=50, cnv_source=source))
                    vcf.write(make_cnv_record(vcf, "chr1", 103000, 120000, "HIGH", qual=90, cnv_source=source))
                else:
                    vcf.write(make_cnv_record(vcf, "chr1", 500000, 520000, "OTHER", qual=50, cnv_source=source))
            pysam.tabix_index(paths[call_type], preset="vcf", force=True)

        merged = merge_cnv_sv_vcfs(paths["CNV"], paths["SV"], str(tmp_path / "merged.vcf.gz"), fasta_index=fasta_index)

        with pysam.VariantFile(merged) as vcf:
            assert {r.id: r.info.get("CNV_ID") for r in vcf} == {"HIGH": ("LOW",), "OTHER": None}

    def test_similar_size_calls_with_small_overlap_do_not_merge(self, tmp_path, cnv_vcf_header, fasta_index):
        """Two calls of the same size that share 1% of their length are two events."""
        calls = {"cnv": (20000000, 21000000, 24), "sv": (20990000, 21990000, 1146)}
        records = self._merge_one_pair(tmp_path, cnv_vcf_header, fasta_index, **calls)
        assert set(records) == {"CNV", "SV"}
        assert records["SV"].info["CNV_SOURCE"] == ("gridss",)
        assert "CNV_ID" not in records["SV"].info

        merged = self._merge_one_pair(tmp_path, cnv_vcf_header, fasta_index, pctovl=0, **calls)
        assert merged["SV"].info["CNV_SOURCE"] == ("depth", "gridss")

    def test_many_merges_in_one_region_keep_their_own_metadata(self, tmp_path, cnv_vcf_header, fasta_index):
        """Truvari's match IDs of one region run 0.1 .. 0.10 ..; merges 1 and 10 must not be mixed up."""
        starts = [100000 + 20000 * i for i in range(12)]
        cnv_vcf, sv_vcf = str(tmp_path / "cnv.vcf.gz"), str(tmp_path / "sv.vcf.gz")
        with pysam.VariantFile(cnv_vcf, "w", header=cnv_vcf_header) as vcf:
            for i, start in enumerate(starts):
                vcf.write(make_cnv_record(vcf, "chr1", start, start + 10000, f"CNV{i}", qual=20, cnv_source="depth"))
        with pysam.VariantFile(sv_vcf, "w", header=cnv_vcf_header) as vcf:
            # a duplication over all the deletions puts them in one truvari chunk
            vcf.write(make_cnv_record(vcf, "chr1", 90000, 400000, "SV_DUP", "DUP", qual=2000))
            for i, start in enumerate(starts):
                vcf.write(make_cnv_record(vcf, "chr1", start, start + 10000, f"SV{i}", qual=1000 - i))
        for path in (cnv_vcf, sv_vcf):
            pysam.tabix_index(path, preset="vcf", force=True)

        merged = merge_cnv_sv_vcfs(cnv_vcf, sv_vcf, str(tmp_path / "merged.vcf.gz"), fasta_index=fasta_index)

        with pysam.VariantFile(merged) as vcf:
            cnv_ids = {r.id: r.info.get("CNV_ID") for r in vcf}
        assert cnv_ids == {"SV_DUP": None} | {f"SV{i}": (f"CNV{i}",) for i in range(12)}

    def test_sv_matching_only_through_a_cnv_is_not_lost(self, tmp_path, cnv_vcf_header, fasta_index):
        """Two SVs that both match one CNV but share only 20% with each other are not merged through it."""
        cnv_vcf, sv_vcf = str(tmp_path / "cnv.vcf.gz"), str(tmp_path / "sv.vcf.gz")
        with pysam.VariantFile(cnv_vcf, "w", header=cnv_vcf_header) as vcf:
            vcf.write(make_cnv_record(vcf, "chr1", 108000, 128000, "CNV", qual=24, cnv_source="depth"))
        with pysam.VariantFile(sv_vcf, "w", header=cnv_vcf_header) as vcf:
            vcf.write(make_cnv_record(vcf, "chr1", 100000, 120000, "SV1", qual=1146))
            vcf.write(make_cnv_record(vcf, "chr1", 116000, 136000, "SV2", qual=900))
        for path in (cnv_vcf, sv_vcf):
            pysam.tabix_index(path, preset="vcf", force=True)

        merged = merge_cnv_sv_vcfs(cnv_vcf, sv_vcf, str(tmp_path / "merged.vcf.gz"), fasta_index=fasta_index)

        with pysam.VariantFile(merged) as vcf:
            records = {r.id: (r.info["CNV_SOURCE"], r.info.get("CNV_ID")) for r in vcf}
        assert records == {
            "SV1": (("depth", "gridss"), ("CNV",)),
            "CNV": (("depth",), None),  # 8 kb of it are outside SV1
            "SV2": (("gridss",), None),
        }
