import pickle

import numpy as np
import pandas as pd
import pysam
import pytest
from ugbio_filtering import train_models_pipeline
from ugbio_filtering import training_prep_cnv_pipeline as tp

CONTIGS = {"chr1": 5_000_000, "chr2": 5_000_000}
INFO = [
    ("SVTYPE", "1", "String"),
    ("SVLEN", "1", "Integer"),
    ("END", "1", "Integer"),
    ("CN_MEAN", "1", "Float"),
    ("BASE_CN", "1", "Integer"),
    ("Z", "1", "Float"),
    ("N_MERGED", "1", "Integer"),
    ("SEGDUP_FRAC", "1", "Float"),
    ("UNIQ_FRAC", "1", "Float"),
    ("LOW_CONF", "0", "Flag"),
    ("CNV_SOURCE", ".", "String"),
    ("CLUSTER_SUPPORT", "1", "Integer"),
    ("BREAKPOINT_SOURCE", "1", "String"),
    ("BREAKPOINT_SUPPORT", "1", "Integer"),
    ("DEPTH_START", "1", "Integer"),
    ("DEPTH_END", "1", "Integer"),
    ("CNV_DEL_READS", "1", "Integer"),
    ("CNV_DUP_READS", "1", "Integer"),
    ("CNV_TOTAL_READS", "1", "Integer"),
    ("CNV_DEL_FRAC", "1", "Float"),
    ("CNV_DUP_FRAC", "1", "Float"),
    ("CNV_DEL_PAIRS", "1", "Integer"),
    ("CNV_DUP_PAIRS", "1", "Integer"),
    ("CNV_DEL_PAIRS_FRAC", "1", "Float"),
    ("CNV_DUP_PAIRS_FRAC", "1", "Float"),
    ("DEL_READS_MEDIAN_INSERT_SIZE", "1", "Float"),
    ("DUP_READS_MEDIAN_INSERT_SIZE", "1", "Float"),
    ("DEL_PAIRS_MEDIAN_SPAN", "1", "Float"),
    ("DUP_PAIRS_MEDIAN_SPAN", "1", "Float"),
]


def header() -> pysam.VariantHeader:
    h = pysam.VariantHeader()
    for c, n in CONTIGS.items():
        h.contigs.add(c, length=n)
    for tag, number, kind in INFO:
        h.info.add(tag, number, kind, tag)
    h.add_line('##ALT=<ID=DEL,Description="Deletion">')
    h.formats.add("GT", 1, "String", "Genotype")
    h.add_sample("S")
    return h


def write_vcf(path, records):
    with pysam.VariantFile(path, "wz", header=header()) as out:
        for k, (chrom, start, end, extra) in enumerate(records):
            r = out.new_record(contig=chrom, start=start, stop=end, alleles=("N", "<DEL>"), id=f"C{k}")
            r.filter.add("PASS")
            r.info["SVTYPE"], r.info["SVLEN"] = "DEL", -(end - start)
            for tag, value in extra.items():
                r.info[tag] = value
            r.samples["S"]["GT"] = (0, 1)
            out.write(r)
    pysam.tabix_index(path, preset="vcf", force=True)
    return path


@pytest.fixture
def inputs(tmp_path):
    rng = np.random.default_rng(0)
    truth, calls = [], []
    for chrom in CONTIGS:
        for k in range(30):
            start = 100_000 + k * 100_000
            end = start + int(rng.integers(1000, 20000))
            real = k % 2 == 0
            if real:
                truth.append((chrom, start, end, {}))
            calls.append(
                (
                    chrom,
                    start,
                    end,
                    {
                        "CN_MEAN": 1.0 if real else 1.7,
                        "BASE_CN": 2,
                        "Z": -15.0 if real else -5.5,
                        "N_MERGED": 1,
                        "SEGDUP_FRAC": 0.0,
                        "UNIQ_FRAC": 0.95,
                        "CNV_SOURCE": ("depth",),
                        "BREAKPOINT_SOURCE": "split_read" if real else "depth",
                        "BREAKPOINT_SUPPORT": 8 if real else 0,
                        "DEPTH_START": start + 1,
                        "DEPTH_END": end,
                        "CNV_DEL_READS": int(rng.integers(5, 15)) if real else 0,
                        "CNV_DUP_READS": 0,
                        "CNV_TOTAL_READS": 500,
                        "CNV_DEL_FRAC": 0.02 if real else 0.0,
                        "CNV_DUP_FRAC": 0.0,
                        "CNV_DEL_PAIRS": int(rng.integers(3, 10)) if real else 0,
                        "CNV_DUP_PAIRS": 0,
                        "CNV_DEL_PAIRS_FRAC": 0.01 if real else 0.0,
                        "CNV_DUP_PAIRS_FRAC": 0.0,
                    },
                )
            )
    bed = tmp_path / "benchmark.bed"
    bed.write_text("".join(f"{c}\t0\t{n}\n" for c, n in CONTIGS.items()))
    return {
        "calls": write_vcf(str(tmp_path / "calls.vcf.gz"), calls),
        "truth": write_vcf(str(tmp_path / "truth.vcf.gz"), truth),
        "bed": str(bed),
    }


def test_labels_split_and_train(inputs, tmp_path):
    prefix = str(tmp_path / "depth_cnv")
    train, test = tp.training_prep_cnv(inputs["calls"], inputs["truth"], inputs["bed"], ["chr1"], prefix)
    assert len(train) == 30 and len(test) == 30  # chr1 / chr2
    assert set(train["chrom"]) == {"chr1"} and set(test["chrom"]) == {"chr2"}
    assert train["label"].sum() == 15  # every second call matches the truth
    assert (train.set_index("pos")["label"] == (train.set_index("pos")["cnv_del_reads"] > 0).astype(int)).all()
    assert pd.read_hdf(f"{prefix}.train.h5").shape[0] == 30

    out = str(tmp_path / "model")
    train_models_pipeline.run(
        ["train_models_pipeline", "--train_dfs", f"{prefix}.train.h5", "--test_dfs", f"{prefix}.test.h5",
         "--output_file_prefix", out, "--vcf_type", "cnv", "--gt_type", "approximate"]
    )  # fmt: skip
    with open(f"{out}.pkl", "rb") as f:
        model = pickle.load(f)
    assert {"xgb", "transformer", "decision_threshold"} <= set(model)
    assert isinstance(model["decision_threshold"], int)
    scores = model["xgb"].predict_proba(model["transformer"].transform(test))[:, 1]
    assert ((scores > 0.5) == test["label"].astype(bool)).mean() >= 0.9


def test_pieces_label_against_their_own_truth(inputs, tmp_path):
    """Pieces of known events are true by construction: with themselves as truth, every one is labelled 1."""
    bed = tmp_path / "events.bed"
    bed.write_text("chr2\t50000\t450000\n")  # the event, as split_cnv_into_pieces writes it
    pieces_prefix = str(tmp_path / "pieces")
    pieces, _ = tp.training_prep_cnv(inputs["calls"], inputs["calls"], str(bed), ["chr2"], pieces_prefix)
    assert len(pieces) == 4 and set(pieces["label"]) == {1}  # the four calls starting at 100-400 kb

    # the pieces table is passed to train_models_pipeline next to the truth table
    prefix = str(tmp_path / "truth")
    tp.training_prep_cnv(inputs["calls"], inputs["truth"], inputs["bed"], ["chr1"], prefix)

    # a given decision threshold is stored instead of the out-of-bag F1 one
    out26 = str(tmp_path / "model26")
    train_models_pipeline.run(
        ["train_models_pipeline", "--train_dfs", f"{prefix}.train.h5", f"{pieces_prefix}.train.h5",
         "--test_dfs", f"{prefix}.test.h5", "--output_file_prefix", out26,
         "--vcf_type", "cnv", "--gt_type", "approximate",
         "--decision_threshold", "26"]
    )  # fmt: skip
    with open(f"{out26}.pkl", "rb") as f:
        assert pickle.load(f)["decision_threshold"] == 26


def test_calls_sharing_a_start_keep_their_own_end(tmp_path):
    calls = write_vcf(str(tmp_path / "calls.vcf.gz"), [("chr1", 100_000, 105_000, {}), ("chr1", 100_000, 160_000, {})])
    read = tp.read_calls(calls).sort_values("id")
    assert list(read["id"]) == ["C0", "C1"] and list(read["end"]) == [105_000, 160_000]


def write_dups(path, dups):
    h = header()
    h.add_line('##ALT=<ID=DUP,Description="Duplication">')
    with pysam.VariantFile(path, "wz", header=h) as out:
        for k, (start, length) in enumerate(dups):
            r = out.new_record(contig="chr1", start=start, stop=start + length, alleles=("N", "<DUP>"), id=f"D{k}")
            r.info["SVTYPE"], r.info["SVLEN"], r.info["CN_MEAN"], r.info["BASE_CN"] = "DUP", length, 3.0, 2
            r.samples["S"]["GT"] = (0, 1)
            out.write(r)
    pysam.tabix_index(path, preset="vcf", force=True)
    return path


def write_insertions(path, insertions):
    with pysam.VariantFile(path, "wz", header=header()) as out:
        for k, (pos, length) in enumerate(insertions):
            r = out.new_record(contig="chr1", start=pos - 1, alleles=("A", "A" + "C" * length), id=f"I{k}")
            r.info["SVTYPE"], r.info["SVLEN"] = "INS", length
            r.samples["S"]["GT"] = (0, 1)
            out.write(r)
    pysam.tabix_index(path, preset="vcf", force=True)
    return path


def test_duplication_matches_a_longer_insertion_in_the_repeat(tmp_path):
    """A repeat expansion written as an insertion 2.5x the call in the middle of it matches (no overlap check, size
    within 10x). An insertion 12x the call and no insertion: 0."""
    calls = write_dups(str(tmp_path / "dups.vcf.gz"), [(200_000, 1000), (400_000, 1000), (600_000, 1000)])
    truth = write_insertions(str(tmp_path / "ins.vcf.gz"), [(200_500, 2500), (400_500, 12_000)])
    bed = tmp_path / "benchmark.bed"
    bed.write_text("chr1\t0\t5000000\n")
    train, _ = tp.training_prep_cnv(calls, truth, str(bed), ["chr1"], str(tmp_path / "dups"))
    assert dict(zip(train["id"], train["label"], strict=True)) == {"D0": 1, "D1": 0, "D2": 0}


def test_insertion_outside_the_benchmark_regions_does_not_match(tmp_path):
    """The duplication is inside the benchmark BED, the insertion 300 bp past its end is not: no match."""
    calls = write_dups(str(tmp_path / "dups.vcf.gz"), [(200_000, 2000)])
    truth = write_insertions(str(tmp_path / "ins.vcf.gz"), [(202_300, 1600)])
    for end, label in ((202_100, 0), (5_000_000, 1)):
        bed = tmp_path / "benchmark.bed"
        bed.write_text(f"chr1\t0\t{end}\n")
        train, _ = tp.training_prep_cnv(calls, truth, str(bed), ["chr1"], str(tmp_path / f"dups{end}"))
        assert dict(zip(train["id"], train["label"], strict=True)) == {"D0": label}


def test_deletion_matches_a_truth_deletion_within_10x(tmp_path):
    """1 kb deletion calls on a 3 kb truth deletion (within 10x): 1; on a 12 kb one: 0."""
    calls = write_vcf(str(tmp_path / "calls.vcf.gz"), [("chr1", 200_000, 201_000, {}), ("chr1", 400_000, 401_000, {})])
    truth = write_vcf(str(tmp_path / "truth.vcf.gz"), [("chr1", 200_000, 203_000, {}), ("chr1", 400_000, 412_000, {})])
    bed = tmp_path / "benchmark.bed"
    bed.write_text("chr1\t0\t5000000\n")
    train, _ = tp.training_prep_cnv(calls, truth, str(bed), ["chr1"], str(tmp_path / "dels"))
    assert list(train.sort_values("pos")["label"]) == [1, 0]
