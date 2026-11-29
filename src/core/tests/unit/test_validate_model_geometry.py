import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper
from ugbio_core.validate_model_geometry import (
    FAIL,
    METADATA_KEY,
    PASS,
    SKIP,
    WARN,
    parse_extra_args,
    read_model,
    run,
    run_checks,
    tool_settings,
)

CASES = Path(__file__).resolve().parents[1] / "resources" / "make_examples_geometry_cases.json"
HAPS8 = (
    "--input a.cram --optimal-coverages 1000 --add-ins-size-channel --max-ins-size 50 "
    "--exp-pangenome-haps h.cram --haps-height 16"
)
DEFAULT_CHANNELS = "hmer_deletion_quality,hmer_insertion_quality,non_hmer_insertion_quality"


def meta_from_flags(flags, reference_rows=5, **overrides):
    settings = tool_settings(parse_extra_args(flags))
    metadata = {
        "schema_version": 2,
        "image": {
            "height": settings["image_height"],
            "width": settings["image_width"],
            "num_channels": settings["channels"]["count"],
        },
        "bands": settings["bands"],
        "sample_heights": settings["sample_heights"],
        "channels": settings["channels"],
        "reference_rows": reference_rows,
        "optimal_coverages": settings["optimal_coverages"],
        "cap_at_optimal_coverage": settings["cap_at_optimal_coverage"],
        "prioritize_alt_supporting_reads": settings["prioritize_alt_supporting_reads"],
        "max_ins_size": settings["max_ins_size"],
        "haps_height": settings["haps_height"],
        "paired_end_mode": settings["paired_end_mode"],
        "exp_double_image": settings["exp_double_image"],
        "make_examples_docker": "make_examples:3.4.1",
        "make_examples_commands": [],
    }
    metadata.update(overrides)
    return metadata, settings


def make_model(path, shape, metadata=None):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, list(shape))
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, list(shape))
    graph = helper.make_graph([helper.make_node("Identity", ["input"], ["output"])], "g", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    if metadata is not None:
        model.metadata_props.add(key=METADATA_KEY, value=json.dumps(metadata))
    onnx.save(model, str(path))
    return str(path)


def statuses(results):
    return {r.name: r.status for r in results}


def status_list(results, name):
    return [r.status for r in results if r.name == name]


def haps8_run(**overrides):
    run_settings = {
        "run_settings_version": 2,
        "num_input_samples": 1,
        "haplotypes": True,
        "haps_height": 16,
        "image_flags": {
            "optimal_coverages": [1000],
            "cap_at_optimal_coverage": False,
            "prioritize_alt_supporting_reads": False,
            "add_ins_size_channel": True,
        },
        "make_examples_extra_args": "--max-ins-size 50",
        "ensemble_reference_rows": 5,
        "call_variants_sample_heights": [100, 21],
    }
    run_settings.update(overrides)
    return run_settings


def test_geometry_cases_match_training_vectors():
    cases = json.loads(CASES.read_text())
    assert len(cases) >= 16
    for case in cases:
        assert tool_settings(parse_extra_args(case["flags"])) == case["expected"], case["name"]


def test_read_model(tmp_path):
    metadata, _settings = meta_from_flags(HAPS8)
    shape, got = read_model(make_model(tmp_path / "m.onnx", ["batch", 121, 221, 9], metadata))
    assert shape == ["batch", 121, 221, 9]
    assert got["schema_version"] == 2
    assert read_model(make_model(tmp_path / "legacy.onnx", ["batch", 121, 221, 9]))[1] is None


def test_haps8_all_pass():
    metadata, settings = meta_from_flags(HAPS8)
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    result = statuses(run_checks(shape, metadata, haps8_run()))
    assert set(result.values()) == {PASS}


def test_reference_rows_warn_when_wdl_heights_stay_fixed():
    metadata, settings = meta_from_flags(HAPS8)
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    result = statuses(run_checks(shape, metadata, haps8_run(ensemble_reference_rows=7)))
    assert result["dimensions"] == PASS
    assert result["channel_count"] == PASS
    assert result["band_layout"] == PASS
    assert result["channels"] == PASS
    assert result["call_variants_bands"] == PASS
    assert result["reference_rows"] == WARN


def test_paired_end_model_against_two_sample_run_fails_band_layout():
    metadata, settings = meta_from_flags("--input a.cram --paired-end-mode")
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    run_settings = {
        "run_settings_version": 2,
        "num_input_samples": 2,
        "haplotypes": False,
        "haps_height": None,
        "image_flags": {"optimal_coverages": [], "cap_at_optimal_coverage": False,
                        "prioritize_alt_supporting_reads": False, "add_ins_size_channel": False},
        "make_examples_extra_args": "",
        "ensemble_reference_rows": 5,
        "call_variants_sample_heights": [100, 100],
    }
    result = statuses(run_checks(shape, metadata, run_settings))
    assert result["band_layout"] == FAIL
    assert result["dimensions"] == PASS
    assert result["call_variants_bands"] == PASS


def test_double_image_in_extra_args_fails_height_and_call_variants():
    metadata, settings = meta_from_flags("--input a.cram")
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    run_settings = {
        "run_settings_version": 2,
        "num_input_samples": 1,
        "haplotypes": False,
        "haps_height": None,
        "image_flags": {"add_ins_size_channel": False},
        "make_examples_extra_args": "--exp-double-image",
        "ensemble_reference_rows": 5,
        "call_variants_sample_heights": [100],
    }
    result = statuses(run_checks(shape, metadata, run_settings))
    assert result["dimensions"] == FAIL
    assert result["call_variants_bands"] == FAIL


def test_explicit_default_channels_match():
    metadata, settings = meta_from_flags("--input a.cram")
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    run_settings = {
        "run_settings_version": 2,
        "num_input_samples": 1,
        "haplotypes": False,
        "haps_height": None,
        "image_flags": {},
        "make_examples_extra_args": f"--channels {DEFAULT_CHANNELS}",
        "ensemble_reference_rows": 5,
        "call_variants_sample_heights": [100],
    }
    result = statuses(run_checks(shape, metadata, run_settings))
    assert result["channel_count"] == PASS
    assert result["channels"] == PASS


def test_soft_clips_fails_channel_count_and_spec():
    metadata, settings = meta_from_flags("--input a.cram")
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    run_settings = {
        "run_settings_version": 2,
        "num_input_samples": 1,
        "haplotypes": False,
        "haps_height": None,
        "image_flags": {},
        "make_examples_extra_args": f"--channels {DEFAULT_CHANNELS},soft_clips",
        "ensemble_reference_rows": 5,
        "call_variants_sample_heights": [100],
    }
    result = statuses(run_checks(shape, metadata, run_settings))
    assert result["channel_count"] == FAIL
    assert result["channels"] == FAIL


def test_model_without_metadata_checks_shape_only():
    run_settings = {
        "run_settings_version": 2,
        "num_input_samples": 1,
        "haplotypes": False,
        "haps_height": None,
        "image_flags": {"add_ins_size_channel": True, "optimal_coverages": [40]},
        "make_examples_extra_args": "--paired-end-mode --max-ins-size 50",
        "ensemble_reference_rows": 5,
        "call_variants_sample_heights": [100, 100],
    }
    result = statuses(run_checks(["batch", 200, 221, 9], None, run_settings))
    assert result["dimensions"] == PASS
    assert result["channel_count"] == PASS
    assert result["call_variants_bands"] == PASS
    assert result["metadata"] == SKIP
    assert result["band_layout"] == SKIP
    assert result["coverage"] == SKIP


def test_v1_metadata_warns_and_skips_metadata_checks():
    metadata, _settings = meta_from_flags(HAPS8)
    metadata["schema_version"] = 1
    shape = ["batch", 121, 221, 9]
    result = statuses(run_checks(shape, metadata, haps8_run()))
    assert result["metadata"] == WARN
    assert result["dimensions"] == PASS
    assert result["channel_count"] == PASS
    assert result["call_variants_bands"] == PASS
    assert result["band_layout"] == SKIP
    assert result["channels"] == SKIP
    strict = statuses(run_checks(shape, metadata, haps8_run(), strict=True))
    assert strict["metadata"] == WARN


def test_equals_form_width_fails_dimensions():
    metadata, settings = meta_from_flags("--input a.cram")
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    run_settings = {
        "run_settings_version": 2,
        "num_input_samples": 1,
        "haplotypes": False,
        "haps_height": None,
        "image_flags": {},
        "make_examples_extra_args": "--image-width=151",
        "ensemble_reference_rows": 5,
        "call_variants_sample_heights": [100],
    }
    assert statuses(run_checks(shape, metadata, run_settings))["dimensions"] == FAIL


def test_max_ins_size_warns_and_fails_when_strict():
    metadata, settings = meta_from_flags(HAPS8)
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    run_settings = haps8_run(make_examples_extra_args="--max-ins-size 10")
    assert statuses(run_checks(shape, metadata, run_settings))["max_ins_size"] == WARN
    assert statuses(run_checks(shape, metadata, run_settings, strict=True))["max_ins_size"] == FAIL


def test_strict_does_not_flip_second_pass_warning():
    flags = "--input 'a.cram;b.cram' --optimal-coverages 1000 --exp-pangenome-haps h.cram --haps-height 16"
    metadata, settings = meta_from_flags(flags)
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    run_settings = {
        "run_settings_version": 2,
        "num_input_samples": 2,
        "haplotypes": True,
        "haps_height": 16,
        "image_flags": {"optimal_coverages": [40], "add_ins_size_channel": False},
        "make_examples_extra_args": "",
        "ensemble_reference_rows": 5,
        "call_variants_sample_heights": [100, 100, 21],
    }
    loose = run_checks(shape, metadata, run_settings)
    strict = run_checks(shape, metadata, run_settings, strict=True)
    assert statuses(loose)["coverage"] == WARN
    assert statuses(strict)["coverage"] == FAIL
    assert status_list(loose, "call_variants_bands") == [PASS, WARN]
    assert status_list(strict, "call_variants_bands") == [PASS, WARN]


def test_symbolic_dim_is_not_checked():
    metadata, _settings = meta_from_flags("--input a.cram")
    result = run_checks(["batch", "H", 221, 8], metadata, {
        "run_settings_version": 2,
        "num_input_samples": 1,
        "haplotypes": False,
        "haps_height": None,
        "image_flags": {},
        "make_examples_extra_args": "",
        "ensemble_reference_rows": 5,
        "call_variants_sample_heights": [100],
    })
    dimensions = next(r for r in result if r.name == "dimensions")
    assert dimensions.status == WARN
    assert "not checked" in dimensions.message


def test_run_cli_exit_codes(tmp_path):
    metadata, settings = meta_from_flags(HAPS8)
    shape = ["batch", settings["image_height"], settings["image_width"], settings["channels"]["count"]]
    model = make_model(tmp_path / "m.onnx", shape, metadata)
    settings_path = tmp_path / "run.json"
    report = tmp_path / "report.json"
    settings_path.write_text(json.dumps(haps8_run()))
    args = ["validate_model_geometry", "--model", model, "--run-settings", str(settings_path),
            "--output-json", str(report)]
    assert run(args) == 0
    assert json.loads(report.read_text())["passed"] is True

    settings_path.write_text(json.dumps(haps8_run(make_examples_extra_args="--max-ins-size 10")))
    assert run(args) == 0
    assert run([*args, "--strict"]) == 1
    assert json.loads(report.read_text())["passed"] is False

    settings_path.write_text(json.dumps({"sample_heights": [100]}))
    assert run(args) == 2
    settings_path.write_text("not json")
    assert run(args) == 2


def test_inconsistent_metadata_fails_check_zero():
    metadata, settings = meta_from_flags(HAPS8)
    metadata["image"]["num_channels"] = 8
    shape = ["batch", settings["image_height"], settings["image_width"], 9]
    assert statuses(run_checks(shape, metadata, haps8_run()))["metadata"] == FAIL
