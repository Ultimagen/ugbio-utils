from pathlib import Path

import numpy as np
import pandas as pd
import pysam
import pytest
from ugbio_cnv import cnv_candidate_utils as cu
from ugbio_cnv import collapse_cnv_calls
from ugbio_cnv import split_read_candidates as src
from ugbio_cnv.cnv_vcf_consts import CNV_SOURCE_CNMOPS, CNV_SOURCE_PAIR
from ugbio_cnv.depth_cnv_caller import Params, SexChromosomes, write_depth_calls


@pytest.fixture
def fasta_index():
    return str(Path(__file__).parent.parent / "resources" / "dummy.fasta.fai")


def depth_calls(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "chrom": c,
                "start": s,
                "end": e,
                "direction": t,
                "low_conf": False,
                "cn_mean": 1.0,
                "baseline": 2.0,
                "z": -10.0,
                "n_merged": 1,
                "segdup": 0.0,
                "uniq_frac": 1.0,
            }
            for c, s, e, t in rows
        ]
    )


def candidates(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "chrom": c,
                "start": s,
                "end": e,
                "svtype": t,
                "n_reads": n,
                "cn_mean": 1.0,
                "baseline": 2.0,
                "z": -8.0,
                "segdup": 0.0,
                "uniq_frac": 1.0,
            }
            for c, s, e, t, n in rows
        ]
    )


def _split_read_bam(path: str, reads: list[tuple]) -> str:
    """BAM of split reads (name, ((start, cigar) of the primary alignment, (start, cigar) of the supplementary))."""
    header = pysam.AlignmentHeader.from_dict({"HD": {"SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 5_000_000}]})
    records = []
    for name, primary, supplementary in reads:
        for (start, cigar), flag in ((primary, 0), (supplementary, 0x800)):
            r = pysam.AlignedSegment(header)
            r.query_name, r.flag, r.reference_id, r.reference_start = name, flag, 0, start
            r.mapping_quality, r.cigarstring, r.query_sequence = 60, cigar, "A" * 200
            records.append(r)
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for r in sorted(records, key=lambda x: x.reference_start):
            out.write(r)
    pysam.index(path)
    return path


class TestStreamJunctions:
    def test_windows_give_the_same_junctions_as_the_whole_contig(self, tmp_path, monkeypatch):
        """Each junction is found once, whichever windows its two pieces are in."""
        fasta = tmp_path / "ref.fa"
        fasta.write_text(">chr1\n" + "A" * 100 + "\n")
        bam = _split_read_bam(
            str(tmp_path / "s.bam"),
            [
                (name, (first, "100M100S"), (second, "100S100M"))
                for name, first, second in (
                    ("same_window", 10_000, 12_000),
                    ("supp_overlaps_window_edge", 95_000, 99_950),
                    ("next_window", 199_000, 201_000),
                    ("dup_across_windows", 420_000, 310_000),
                    ("many_windows_apart", 1_000_000, 1_990_000),
                    ("too_long", 1_000_000, 2_100_101),
                    ("too_short", 50_000, 50_300),
                )
            ],
        )
        expected = [
            ("chr1", 10_100, 12_000, "DEL"),
            ("chr1", 95_100, 99_950, "DEL"),
            ("chr1", 199_100, 201_000, "DEL"),
            ("chr1", 310_000, 420_100, "DUP"),
            ("chr1", 1_000_100, 1_990_000, "DEL"),
        ]
        for window in (100_000, 10_000_000):
            monkeypatch.setattr(src, "WINDOW_SIZE", window)
            j = src.stream_junctions(bam, str(fasta), ["chr1"], cu.CandidateParams(), threads=2)
            assert sorted(j[["chrom", "start", "end", "svtype"]].itertuples(index=False, name=None)) == expected
            assert (j["len"] == j["end"] - j["start"]).all()

    @pytest.mark.parametrize(
        ("primary", "supplementary", "junction"),
        [
            # the supplementary alignment starts in the first window and ends 20 kb into the second one
            ((1_119_998, "100S100M"), (99_999, "50M20000D50M100S"), (120_099, 1_119_998, "DEL")),
            # the primary alignment starts 1.02 Mb before the supplementary one, and ends 1 Mb before it
            ((1_000_000, "50M20000D50M100S"), (2_020_000, "100S100M"), (1_020_100, 2_020_000, "DEL")),
        ],
    )
    def test_alignment_with_a_long_deletion(self, tmp_path, monkeypatch, primary, supplementary, junction):
        """A junction of almost max_len is found although one of its alignments spans 20 kb of the reference."""
        fasta = tmp_path / "ref.fa"
        fasta.write_text(">chr1\n" + "A" * 100 + "\n")
        bam = _split_read_bam(str(tmp_path / "s.bam"), [("r", primary, supplementary)])
        for window in (100_000, 10_000_000):
            monkeypatch.setattr(src, "WINDOW_SIZE", window)
            j = src.stream_junctions(bam, str(fasta), ["chr1"], cu.CandidateParams(), threads=1)
            assert list(j[["start", "end", "svtype"]].itertuples(index=False, name=None)) == [junction]


class TestClustering:
    def test_cluster_and_minimum_reads(self):
        j = pd.DataFrame(
            [
                ("chr1", 1000, 3000, "DEL"),
                ("chr1", 1010, 3005, "DEL"),
                ("chr1", 990, 2995, "DEL"),
                ("chr1", 50000, 52000, "DEL"),
                ("chr1", 1000, 3000, "DUP"),
                ("chr1", 1005, 3000, "DUP"),
            ],
            columns=["chrom", "start", "end", "svtype"],
        )
        c = src.cluster_junctions(j, cu.CandidateParams()).sort_values("svtype")
        assert list(map(tuple, c.to_numpy())) == [("chr1", 1000, 3000, "DEL", 3), ("chr1", 1002, 3000, "DUP", 2)]

    def test_dedup_keeps_best_supported(self):
        c = pd.DataFrame(
            [("chr1", 1000, 5000, "DEL", 3), ("chr1", 1200, 5100, "DEL", 8), ("chr1", 20000, 25000, "DEL", 2)],
            columns=["chrom", "start", "end", "svtype", "n_reads"],
        )
        out = cu.dedup_clusters(c, cu.CandidateParams())
        assert sorted(out["n_reads"]) == [2, 8]


class TestMergeWithDepthCalls:
    def test_already_called_candidates_are_not_added(self, tmp_path, fasta_index):
        dvcf = str(tmp_path / "depth.vcf.gz")
        write_depth_calls(depth_calls([("chr1", 10000, 20000, "DEL")]), dvcf, "S1", fasta_index)
        cand = candidates(
            [("chr1", 10200, 19900, "DEL", 5), ("chr1", 50000, 51500, "DEL", 4), ("chr1", 10200, 19900, "DUP", 3)]
        )
        out = str(tmp_path / "cand.vcf.gz")
        assert cu.add_candidates_to_calls(dvcf, cand, out, cu.CandidateParams()) == 2
        with pysam.VariantFile(out) as v:
            recs = [(r.start, r.stop, r.info["SVTYPE"], r.info["CNV_SOURCE"], r.info.get("CLUSTER_SUPPORT")) for r in v]
            gts = [r.samples["S1"]["GT"] for r in pysam.VariantFile(out)]
        assert recs == [
            (10000, 20000, "DEL", ("depth",), None),
            (10200, 19900, "DUP", ("split_read",), 3),
            (50000, 51500, "DEL", ("split_read",), 4),
        ]
        assert gts == [(0, 1), (None, 1), (0, 1)]


class TestNestedFilter:
    def test_nested_and_short_candidates_dropped(self, tmp_path, fasta_index):
        dvcf = str(tmp_path / "depth.vcf.gz")
        write_depth_calls(depth_calls([("chr1", 100_000, 900_000, "DEL")]), dvcf, "S1", fasta_index)
        cand = candidates(
            [
                ("chr1", 400_000, 402_000, "DEL", 6),  # inside the depth deletion
                ("chr1", 400_000, 402_000, "DUP", 6),  # inside, but the other type: kept
                ("chr1", 950_000, 950_400, "DEL", 3),  # 400 bp: too short
                ("chr1", 970_000, 975_000, "DEL", 3),  # independent: kept
            ]
        )
        cvcf, out = str(tmp_path / "cand.vcf.gz"), str(tmp_path / "filtered.vcf.gz")
        cu.add_candidates_to_calls(dvcf, cand, cvcf, cu.CandidateParams())
        dropped = collapse_cnv_calls.filter_nested_cnv_candidates(cvcf, out)
        assert dropped == {"nested": 1, "short": 1, "duplicate": 0}
        with pysam.VariantFile(out) as v:
            kept = [(r.start, r.info["SVTYPE"]) for r in v]
        assert kept == [(100_000, "DEL"), (400_000, "DUP"), (970_000, "DEL")]

    def test_cnmops_candidates_are_kept_after_pair_candidates(self, tmp_path, fasta_index):
        dvcf = str(tmp_path / "depth.vcf.gz")
        write_depth_calls(depth_calls([("chr1", 10_000, 12_000, "DEL")]), dvcf, "S1", fasta_index)
        p = cu.CandidateParams(min_overlap=1.1)  # add all of them
        cm = str(tmp_path / "cnmops.vcf.gz")
        cnmops = candidates([("chr1", 300_000, 320_000, "DEL", 0), ("chr1", 400_000, 420_000, "DUP", 0)])
        cu.add_candidates_to_calls(dvcf, cnmops, cm, p, source=CNV_SOURCE_CNMOPS, id_prefix="CNMOPS", count_tag=None)
        cvcf, out = str(tmp_path / "cand.vcf.gz"), str(tmp_path / "filtered.vcf.gz")
        pairs = candidates([("chr1", 300_500, 320_500, "DEL", 3)])  # same event as the cn.mops DEL
        cu.add_candidates_to_calls(
            cm, pairs, cvcf, p, source=CNV_SOURCE_PAIR, id_prefix="PAIR", count_tag="CLUSTER_SUPPORT"
        )
        assert collapse_cnv_calls.filter_nested_cnv_candidates(cvcf, out) == {"nested": 0, "short": 0, "duplicate": 1}
        with pysam.VariantFile(out) as v:
            kept = [(r.start, r.info["SVTYPE"], r.info["CNV_SOURCE"]) for r in v]
        assert kept == [(10_000, "DEL", ("depth",)), (300_500, "DEL", ("pair",)), (400_000, "DUP", ("cn.mops",))]

    def test_duplicate_candidates_dropped(self, tmp_path, fasta_index):
        """Candidates refined onto the same event: split-read kept first, then the pair candidate with most pairs."""
        dvcf = str(tmp_path / "depth.vcf.gz")
        write_depth_calls(depth_calls([("chr1", 10_000, 12_000, "DEL")]), dvcf, "S1", fasta_index)
        sr = str(tmp_path / "sr.vcf.gz")
        cu.add_candidates_to_calls(dvcf, candidates([("chr1", 200_000, 210_000, "DEL", 2)]), sr, cu.CandidateParams())
        pairs = candidates(
            [
                ("chr1", 200_100, 210_050, "DEL", 9),  # same event as the split-read candidate: dropped
                ("chr1", 300_000, 320_000, "DEL", 3),  # same event as the next one, fewer pairs: dropped
                ("chr1", 300_500, 320_500, "DEL", 8),
                ("chr1", 300_000, 320_000, "DUP", 3),  # the other type: kept
                ("chr1", 305_000, 309_000, "DEL", 4),  # inside the 20 kb candidate, but not >= 50% of it: kept
            ]
        )
        cvcf, out = str(tmp_path / "cand.vcf.gz"), str(tmp_path / "filtered.vcf.gz")
        p = cu.CandidateParams(min_overlap=1.1)  # add all of them (the "already called" check is not tested here)
        cu.add_candidates_to_calls(
            sr, pairs, cvcf, p, source=CNV_SOURCE_PAIR, id_prefix="PAIR", count_tag="CLUSTER_SUPPORT"
        )
        dropped = collapse_cnv_calls.filter_nested_cnv_candidates(cvcf, out)
        assert dropped == {"nested": 0, "short": 0, "duplicate": 2}
        with pysam.VariantFile(out) as v:
            kept = [(r.start, r.info["SVTYPE"], r.info["CNV_SOURCE"]) for r in v]
        assert kept == [
            (10_000, "DEL", ("depth",)),
            (200_000, "DEL", ("split_read",)),
            (300_000, "DUP", ("pair",)),
            (300_500, "DEL", ("pair",)),
            (305_000, "DEL", ("pair",)),
        ]


class TestScoreWithDepth:
    """Male chrX: 1 copy (depth 30) up to 40 kb, then a PAR (2 copies, depth 60) to the end, like PAR2."""

    PAR = (40_000, 100_000)

    def files(self, tmp_path):
        rng = np.random.default_rng(3)
        starts = np.arange(0, 100_000, 100)
        depth = np.where(starts >= self.PAR[0], 60.0, 30.0) * rng.normal(1, 0.02, len(starts))
        bed = tmp_path / "d.regions.bed"
        bed.write_text("".join(f"chrX\t{s}\t{s + 100}\t{d:.2f}\n" for s, d in zip(starts, depth, strict=True)))
        depth_file = pysam.tabix_index(str(bed), preset="bed", csi=True, force=True)
        ann = tmp_path / "ann.parquet"
        pd.DataFrame(
            {"chrom": "chrX", "start": starts, "gc": 0.4, "n_frac": 0.0, "lowmap": 0.0, "segdup": 0.0}
        ).to_parquet(ann)
        return depth_file, str(ann)

    def score(self, tmp_path, sex, *, require_change=True):
        depth_file, ann = self.files(tmp_path)
        cand = pd.DataFrame([{"chrom": "chrX", "start": 34_000, "end": 90_000, "svtype": "DUP", "n_reads": 5}])
        return cu.score_with_depth(
            cand, depth_file, depth_file, ann, sex, cu.CandidateParams(), require_change=require_change
        )

    def test_candidate_across_a_par_edge_is_not_a_gain(self, tmp_path):
        male_par = SexChromosomes({"chrX"}, set(), "XY", [("chrX", *self.PAR)])
        assert self.score(tmp_path, male_par).empty  # one copy per expected copy: no change, dropped
        r = self.score(tmp_path, male_par, require_change=False).iloc[0]
        assert r.cn_mean == pytest.approx(r.baseline, rel=0.05)
        assert r.baseline == pytest.approx((6 * 1 + 50 * 2) / 56, rel=0.01)  # 6 kb haploid + 50 kb PAR

    def test_candidate_outside_the_annotated_regions_is_dropped(self, tmp_path):
        # the annotation covers only chrX:0-30 kb (as when built with --regions): a candidate beyond it is not scored
        depth_file, ann = self.files(tmp_path)
        a = pd.read_parquet(ann)
        a[a.start < 30_000].to_parquet(ann)
        cand = pd.DataFrame([{"chrom": "chrX", "start": 50_000, "end": 60_000, "svtype": "DEL", "n_reads": 5}])
        sex = SexChromosomes({"chrX"}, set(), "XY")
        out = cu.score_with_depth(cand, depth_file, depth_file, ann, sex, cu.CandidateParams(), require_change=False)
        assert out.empty

    def n_run(self, tmp_path, n_start, n_end, length=100_000):
        """Depth 30 on chrX:0-length, with N in the reference and so no reads over [n_start, n_end)."""
        starts = np.arange(0, length, 100)
        in_n = (starts >= n_start) & (starts < n_end)
        bed = tmp_path / "n.regions.bed"
        bed.write_text("".join(f"chrX\t{s}\t{s + 100}\t{0 if n else 30}\n" for s, n in zip(starts, in_n, strict=True)))
        ann = tmp_path / "n_ann.parquet"
        pd.DataFrame(
            {"chrom": "chrX", "start": starts, "gc": 0.4, "n_frac": in_n.astype(float), "lowmap": 0.0, "segdup": 0.0}
        ).to_parquet(ann)
        return pysam.tabix_index(str(bed), preset="bed", csi=True, force=True), str(ann)

    def score_n(self, depth_file, ann, start, end):
        cand = pd.DataFrame([{"chrom": "chrX", "start": start, "end": end, "svtype": "DEL", "n_reads": 5}])
        sex = SexChromosomes(set(), set(), "XX")
        return cu.score_with_depth(cand, depth_file, depth_file, ann, sex, cu.CandidateParams(), require_change=False)

    def test_n_bins_are_not_deletion_evidence(self, tmp_path):
        # a 10 kb candidate with 2 kb of N inside: no reads there whatever the copy number, so no loss
        depth_file, ann = self.n_run(tmp_path, 54_000, 56_000)
        r = self.score_n(depth_file, ann, 50_000, 60_000).iloc[0]
        assert r.cn_mean == pytest.approx(2.0)  # not 1.6, as with the N bins counted as 0
        assert r.uniq_frac == pytest.approx(1.0)

    def test_candidate_across_an_assembly_gap_is_dropped(self, tmp_path):
        gap = (20_000, 20_000 + Params().gap_break_bp)  # a run of N as long as the caller's gap_break_bp
        depth_file, ann = self.n_run(tmp_path, *gap, length=200_000)
        assert len(self.score_n(depth_file, ann, 10_000, 15_000)) == 1  # next to the gap
        assert self.score_n(depth_file, ann, 15_000, 30_000).empty  # into the gap
        assert self.score_n(depth_file, ann, 15_000, 130_000).empty  # across it

    def test_without_the_par_the_edge_looks_like_a_gain(self, tmp_path):
        r = self.score(tmp_path, SexChromosomes({"chrX"}, set(), "XY")).iloc[0]  # the false gain at PAR2
        assert r.baseline == 1
        assert r.cn_mean > 1.15  # noqa: PLR2004
