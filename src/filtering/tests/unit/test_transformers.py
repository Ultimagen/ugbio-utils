import numpy as np
import pandas as pd
import pytest
from ugbio_filtering.tprep_constants import VcfType
from ugbio_filtering.transformers import (
    HMER_INDEL_BIAS_FEATURES,
    allele_encode,
    encode_labels,
    get_needed_features,
    gt_encode,
    hmer_indel_bias_features,
    ins_del_encode,
    modify_features_based_on_vcf_type,
    motif_encode_left,
    motif_encode_right,
    region_annotation_encode,
    tuple_break,
    tuple_break_second,
    tuple_break_third,
)


class TestTransformers:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.sample_tuple = (1, 2, 3)
        self.sample_motif = "ATGC"
        self.sample_base = "A"
        self.sample_vtype = "single_sample"
        self.sample_df = pd.DataFrame(
            {
                "sor": [1, 2, 3],
                "dp": [4, 5, 6],
                "alleles": ["A", "T", "G"],
                "x_hin": [(1, "A"), (2, "T"), (3, "G")],
                "x_hil": [(4, 5), (6, 7), (8, 9)],
                "x_il": [(10, 11), (12, 13), (14, 15)],
                "indel": ["ins", "del", "NA"],
                "x_ic": [(16, 17), (18, 19), (20, 21)],
                "x_lm": ["ATG", "CGT", "GCA"],
                "x_rm": ["TGC", "GTA", "ATC"],
                "x_css": [(22, 23), (24, 25), (26, 27)],
                "x_gcc": [28, 29, 30],
            }
        )

    def test_tuple_break(self):
        result = tuple_break(self.sample_tuple)
        assert result == 1

    def test_tuple_break_second(self):
        result = tuple_break_second(self.sample_tuple)
        assert result == 2

    def test_tuple_break_third(self):
        result = tuple_break_third(self.sample_tuple)
        assert result == 3

    def test_motif_encode_left(self):
        result = motif_encode_left(self.sample_motif)
        assert result == 4321

    def test_motif_encode_right(self):
        result = motif_encode_right(self.sample_motif)
        assert result == 1234

    def test_allele_encode(self):
        result = allele_encode(self.sample_base)
        assert result == 1

    def test_gt_encode(self):
        result = gt_encode((1, 1))
        assert result == 1
        result = gt_encode((1, 0))
        assert result == 0

    def test_ins_del_encode(self):
        result = ins_del_encode("ins")
        assert result == -1
        result = ins_del_encode("del")
        assert result == 1
        result = ins_del_encode("NA")
        assert result == 0

    def test_encode_labels(self):
        labels = [(0, 1), (0, 0), (1, 0), (1, 1)]
        encoded_labels = encode_labels(labels)
        expected_result = [1, 0, 1, 2]
        assert encoded_labels == expected_result
        with pytest.raises(ValueError):
            encode_labels([(0, 1, 2), (0, 0, 1)])  # type: ignore
        with pytest.raises(ValueError):
            encode_labels([(0, 2), (1, 2)])

    def test_region_annotation_encode(self):
        # Test with a tuple of region annotations
        result = region_annotation_encode(("Telomere_Centromere", "Clusters"))
        assert result > 0
        # Test with empty tuple
        result = region_annotation_encode(())
        assert result > 0
        # Test with unknown annotation
        with pytest.raises(KeyError):
            region_annotation_encode(("Unknown",))

    def test_hmer_indel_bias_features(self):
        calls = pd.DataFrame(
            {
                # insertion: REF reads leaning up look like ALT; ALT reads leaning down look like REF
                # deletion: the reverse; third row: no annotation (non-hmer indel)
                "x_hib_down": [(2, 30), (6, 1), np.nan],
                "x_hib_up": [(8, 10), (4, 9), np.nan],
                "x_ic": [("ins",), ("del",), ("ins",)],
            },
            index=[10, 20, 30],
        )
        result = hmer_indel_bias_features(calls)
        assert list(result.columns) == HMER_INDEL_BIAS_FEATURES
        assert list(result.index) == [10, 20, 30]
        expected = {
            10: [8, 2, 30, 10, 0.8, 0.75],
            20: [6, 4, 9, 1, 0.6, 0.9],
        }
        for idx, values in expected.items():
            np.testing.assert_allclose(result.loc[idx].to_numpy(), values)
        np.testing.assert_allclose(result.loc[30].to_numpy(), [0, 0, 0, 0, -1, -1])
        assert not result.isna().any().any()

    def test_hmer_indel_bias_features_zero_and_missing_columns(self):
        calls = pd.DataFrame({"x_hib_down": [(0, 0)], "x_hib_up": [(0, 0)], "x_ic": [("del",)]})
        result = hmer_indel_bias_features(calls)
        np.testing.assert_allclose(result.iloc[0, :4].to_numpy(), [0, 0, 0, 0])
        np.testing.assert_allclose(result.iloc[0, 4:].to_numpy(), [-1, -1])  # no leaning reads
        # callsets without the HmerIndelBias annotation: zero counts, missing fractions
        result = hmer_indel_bias_features(pd.DataFrame({"x_ic": [("ins",), ("del",)]}))
        assert result.shape == (2, len(HMER_INDEL_BIAS_FEATURES))
        np.testing.assert_allclose(result.to_numpy(), [[0, 0, 0, 0, -1, -1]] * 2)

    def test_hmer_indel_bias_in_single_sample_features(self):
        features = get_needed_features(VcfType.SINGLE_SAMPLE)
        assert "x_hib_down" in features
        assert "x_hib_up" in features
        assert "x_hib" not in features
        _, transform_list, _ = modify_features_based_on_vcf_type(VcfType.SINGLE_SAMPLE)
        assert "x_hib" in [t[0] for t in transform_list]
