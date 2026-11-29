"""Check a DeepVariant ONNX model against the make_examples settings of a variant-calling run.

The model input shape is (batch, height, width, channels). Models exported by
deepvariant-training carry a ``metadata_props`` entry ``ultima_make_examples``
(JSON, schema_version 2) with the pileup geometry they were trained on.

The run JSON does not contain derived geometry. This checker rebuilds the
UGMakeExamples tool command from the run inputs and applies the same flag rules
as ``training/make_examples_info.py``. The two copies are pinned by
``make_examples_geometry_cases.json``.

Exit code is 0 when no check FAILs, 1 when any check FAILs, and 2 when the
inputs cannot be read.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import asdict, dataclass

import onnx

METADATA_KEY = "ultima_make_examples"
SUPPORTED_SCHEMA_VERSION = 2
RUN_SETTINGS_VERSION = 2
NHWC_RANK = 4

DEFAULT_IMAGE_HEIGHT = 100
DEFAULT_IMAGE_WIDTH = 221
TOOL_REFERENCE_BAND_ROWS = 5
BASE_CHANNELS = 5
DEFAULT_EXTRA_CHANNELS = (
    "hmer_deletion_quality",
    "hmer_insertion_quality",
    "non_hmer_insertion_quality",
)
DEFAULT_MAX_INS_SIZE = 10
_CHANNELS_TO_FLAG = {
    "insert_seq": "ins_seq",
    "insert_qual_ins": "ins_qual_ins",
    "insert_qual_p": "ins_qual_ins",
    "insert_qual_del": "ins_qual_del",
    "insert_qual_m": "ins_qual_del",
    "insert_qual_t0": "ins_qual_t0",
}
_FLAG_CHANNEL_BY_OPTION = (
    ("--add-allele-frequency-channel", "allele_frequency"),
    ("--add-coverage-ratio-channel", "coverage_ratio"),
    ("--add-ins-size-channel", "ins_size"),
    ("--add-ins-seq-channel", "ins_seq"),
    ("--add-ins-qual-ins-channel", "ins_qual_ins"),
    ("--add-ins-qual-del-channel", "ins_qual_del"),
    ("--add-ins-qual-t0-channel", "ins_qual_t0"),
)
_BOOLEAN_FLAGS = frozenset({
    "--exp-double-image",
    "--paired-end-mode",
    "--cap-at-optimal-coverage",
    "--prioritize-alt-supporting-reads",
    "--keep-duplicates",
    "--htslib",
    "--somatic",
    "--gvcf",
    "--progress",
    "--realigned-sam",
    "--single-strand-filter",
    "--trim-soft-clips",
    "--prioritize-high-quality-reads",
    "--normalize-strand-bias",
    *(flag for flag, _name in _FLAG_CHANNEL_BY_OPTION),
})

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
# Checks that need a supported metadata document. Check 0 (metadata) is reported on its own.
METADATA_CHECKS = (
    "band_layout",
    "channels",
    "coverage",
    "prioritize_alt",
    "max_ins_size",
    "reference_rows",
)
STRICT_CHECKS = frozenset({"coverage", "prioritize_alt", "max_ins_size", "reference_rows"})


@dataclass
class CheckResult:
    name: str
    status: str
    message: str


def parse_tokens(tokens: list[str]) -> dict:
    """{flag: value-or-True}. Last valued flag wins. A boolean flag in any form counts as set."""
    out: dict = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            if "=" in tok[2:]:
                flag, value = tok.split("=", 1)
                out[flag] = True if flag in _BOOLEAN_FLAGS else value
                i += 1
                continue
            if tok in _BOOLEAN_FLAGS or i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
                out[tok] = True
                i += 1
                continue
            out[tok] = tokens[i + 1]
            i += 2
            continue
        i += 1
    return out


def parse_extra_args(extra_args: str | None) -> dict:
    """Split make_examples extra args into {flag: value-or-True}."""
    return parse_tokens(shlex.split(extra_args or ""))


def _number(value: str):
    parsed = float(value)
    return int(parsed) if parsed.is_integer() else parsed


def resolve_channels(flags: dict) -> dict:
    """Channel spec the tool would write. An explicit default ``--channels`` matches no flag."""
    flag_channels = {name for flag, name in _FLAG_CHANNEL_BY_OPTION if flag in flags}
    raw = flags.get("--channels")
    if isinstance(raw, str):
        extra: list[str] = []
        for name in (part.strip() for part in raw.split(",")):
            if not name:
                continue
            mapped = _CHANNELS_TO_FLAG.get(name)
            if mapped:
                flag_channels.add(mapped)
            else:
                extra.append(name)
    else:
        extra = list(DEFAULT_EXTRA_CHANNELS)
    ordered = [name for _flag, name in _FLAG_CHANNEL_BY_OPTION if name in flag_channels]
    return {
        "base": BASE_CHANNELS,
        "flag_channels": ordered,
        "extra_channels": extra,
        "count": BASE_CHANNELS + len(ordered) + len(extra),
    }


def tool_settings(flags: dict) -> dict:
    """Image geometry from make_examples tool flags, with tool defaults filled in.

    Band order follows tool_cgp.cpp: for each sample, reads, then mate (paired-end),
    then reads_double, and the haplotype band last. The haplotype band is
    ``--haps-height + TOOL_REFERENCE_BAND_ROWS``, or the image height when the flag is absent.
    """
    height = int(flags.get("--image-height", DEFAULT_IMAGE_HEIGHT))
    inputs = flags.get("--input")
    n_samples = len(inputs.split(";")) if isinstance(inputs, str) and inputs else 1
    paired = "--paired-end-mode" in flags
    double = "--exp-double-image" in flags
    bands = []
    for sample in range(n_samples):
        bands.append({"role": "reads", "sample": sample, "height": height})
        if paired:
            bands.append({"role": "mate", "sample": sample, "height": height})
        if double:
            bands.append({"role": "reads_double", "sample": sample, "height": height})
    haps_raw = flags.get("--haps-height")
    haps_height = int(haps_raw) if isinstance(haps_raw, str) and haps_raw else 0
    if "--exp-pangenome-haps" in flags:
        hap_height = haps_height + TOOL_REFERENCE_BAND_ROWS if haps_height else height
        bands.append({"role": "haplotypes", "sample": None, "height": hap_height})
    sample_heights = [band["height"] for band in bands]
    coverages = flags.get("--optimal-coverages")
    channels = resolve_channels(flags)
    has_ins_size = "ins_size" in channels["flag_channels"]
    max_ins_raw = flags.get("--max-ins-size")
    if isinstance(max_ins_raw, str) and max_ins_raw:
        max_ins_size = int(max_ins_raw)
    elif has_ins_size:
        max_ins_size = DEFAULT_MAX_INS_SIZE
    else:
        max_ins_size = None
    return {
        "image_height": sum(sample_heights),
        "image_width": int(flags.get("--image-width", DEFAULT_IMAGE_WIDTH)),
        "sample_heights": sample_heights,
        "bands": bands,
        "reference_rows": TOOL_REFERENCE_BAND_ROWS,
        "channels": channels,
        "optimal_coverages": [_number(c) for c in coverages.split(";")] if isinstance(coverages, str) else None,
        "cap_at_optimal_coverage": "--cap-at-optimal-coverage" in flags,
        "prioritize_alt_supporting_reads": "--prioritize-alt-supporting-reads" in flags,
        "add_ins_size_channel": "--add-ins-size-channel" in flags,
        "max_ins_size": max_ins_size,
        "haps_height": haps_height or None,
        "paired_end_mode": paired,
        "exp_double_image": double,
    }


def command_tokens(run: dict) -> list[str]:
    """UGMakeExamples flag order: named inputs, extra args, then haplotype flags.

    Extra args therefore override named valued inputs. ``--haps-height`` from the
    named input overrides extra args. A boolean that is true cannot be switched off.
    """
    flags = run["image_flags"]
    n_samples = int(run["num_input_samples"])
    if n_samples < 1:
        message = f"num_input_samples must be positive, got {n_samples}"
        raise ValueError(message)
    tokens = ["--input", ";".join(f"sample{i}.cram" for i in range(n_samples))]
    coverages = flags.get("optimal_coverages") or []
    if coverages:
        tokens += ["--optimal-coverages", ";".join(str(c) for c in coverages)]
    if flags.get("cap_at_optimal_coverage"):
        tokens.append("--cap-at-optimal-coverage")
    if flags.get("prioritize_alt_supporting_reads"):
        tokens.append("--prioritize-alt-supporting-reads")
    if flags.get("add_ins_size_channel"):
        tokens.append("--add-ins-size-channel")
    tokens += shlex.split(run.get("make_examples_extra_args") or "")
    if run.get("haplotypes"):
        tokens += ["--exp-pangenome-haps", "haps.cram"]
    if run.get("haps_height") is not None:
        tokens += ["--haps-height", str(int(run["haps_height"]))]
    return tokens


def derive_run(run: dict) -> dict:
    """Geometry of the pileup this run's UGMakeExamples command would write."""
    return tool_settings(parse_tokens(command_tokens(run)))


def read_model(model_path: str) -> tuple[list, dict | None]:
    """Return (first input shape, ultima_make_examples metadata or None)."""
    model = onnx.load(model_path, load_external_data=False)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    shape = [d.dim_value if d.HasField("dim_value") else (d.dim_param or None) for d in dims]
    metadata = None
    for prop in model.metadata_props:
        if prop.key == METADATA_KEY:
            metadata = json.loads(prop.value)
    return shape, metadata


def _fixed(dim) -> bool:
    return isinstance(dim, int) and dim > 0


def _compare(name: str, model_value, run_value, label: str, *, status_if_diff: str) -> CheckResult:
    if model_value == run_value:
        return CheckResult(name, PASS, f"{label}: {run_value}")
    return CheckResult(name, status_if_diff, f"{label}: model {model_value}, run {run_value}")


def _check_axis(shape_dim, derived, label: str) -> tuple[str | None, str | None]:
    """Return (failure, warning) for one ONNX axis. A non-fixed dim is not checked."""
    if not _fixed(shape_dim):
        return None, f"{label} not fixed in the ONNX input; not checked"
    if shape_dim != derived:
        return f"model {label} {shape_dim} != derived {derived}", None
    return None, None


def _finish_axis(name: str, problems: list[str], warnings: list[str], ok: str) -> CheckResult:
    if problems:
        return CheckResult(name, FAIL, "; ".join(problems))
    if warnings:
        return CheckResult(name, WARN, "; ".join(warnings))
    return CheckResult(name, PASS, ok)


def _check_dimensions(shape: list, derived: dict) -> CheckResult:
    if len(shape) != NHWC_RANK:
        return CheckResult("dimensions", FAIL, f"expected a 4D (batch, height, width, channels) input: {shape}")
    height_fail, height_warn = _check_axis(shape[1], derived["image_height"], "height")
    width_fail, width_warn = _check_axis(shape[2], derived["image_width"], "width")
    problems = [item for item in (height_fail, width_fail) if item]
    warnings = [item for item in (height_warn, width_warn) if item]
    return _finish_axis(
        "dimensions", problems, warnings, f"height {derived['image_height']}, width {derived['image_width']}"
    )


def _check_channel_count(shape: list, derived: dict) -> CheckResult:
    if len(shape) != NHWC_RANK:
        return CheckResult("channel_count", FAIL, f"expected a 4D input: {shape}")
    count = derived["channels"]["count"]
    problem, warning = _check_axis(shape[3], count, "channels")
    return _finish_axis(
        "channel_count",
        [problem] if problem else [],
        [warning] if warning else [],
        f"{count} channels",
    )


def _metadata_consistency(shape: list, metadata: dict) -> str | None:
    """None when schema-2 metadata agrees with itself and the fixed ONNX dims."""
    image = metadata.get("image") or {}
    bands = metadata.get("bands") or []
    channels = metadata.get("channels") or {}
    height = image.get("height")
    if sum(band.get("height", 0) for band in bands) != height:
        return f"bands do not sum to image height {height}"
    if channels.get("count") != image.get("num_channels"):
        return f"channels.count {channels.get('count')} != image.num_channels {image.get('num_channels')}"
    if len(shape) != NHWC_RANK:
        return f"expected a 4D input: {shape}"
    expected = (height, image.get("width"), image.get("num_channels"))
    for name, want, got in zip(("height", "width", "channels"), expected, shape[1:], strict=False):
        if _fixed(got) and got != want:
            return f"model input {name} is {got} but metadata says {want}"
    return None


def _channels_equal(left: dict, right: dict) -> bool:
    return (
        left.get("base") == right.get("base")
        and set(left.get("flag_channels") or []) == set(right.get("flag_channels") or [])
        and list(left.get("extra_channels") or []) == list(right.get("extra_channels") or [])
        and left.get("count") == right.get("count")
    )


def _has_ins_size(spec: dict | None) -> bool:
    return "ins_size" in ((spec or {}).get("flag_channels") or [])


def _diff_status(name: str, *, strict: bool) -> str:
    if strict and name in STRICT_CHECKS:
        return FAIL
    return WARN


def _metadata_comparisons(metadata: dict, derived: dict, run: dict, *, strict: bool) -> list[CheckResult]:
    results = []
    if metadata.get("bands") == derived["bands"]:
        results.append(CheckResult("band_layout", PASS, f"bands: {derived['sample_heights']}"))
    else:
        results.append(CheckResult(
            "band_layout", FAIL, f"bands: model {metadata.get('bands')}, run {derived['bands']}"
        ))
    if _channels_equal(metadata.get("channels") or {}, derived["channels"]):
        results.append(CheckResult("channels", PASS, f"channels: {derived['channels']}"))
    else:
        results.append(CheckResult(
            "channels", FAIL, f"channels: model {metadata.get('channels')}, run {derived['channels']}"
        ))
    warn = _diff_status("coverage", strict=strict)
    results.append(_compare(
        "coverage",
        [metadata.get("optimal_coverages"), bool(metadata.get("cap_at_optimal_coverage"))],
        [derived["optimal_coverages"], derived["cap_at_optimal_coverage"]],
        "[optimal_coverages, cap_at_optimal_coverage]",
        status_if_diff=warn,
    ))
    results.append(_compare(
        "prioritize_alt",
        bool(metadata.get("prioritize_alt_supporting_reads")),
        derived["prioritize_alt_supporting_reads"],
        "prioritize_alt_supporting_reads",
        status_if_diff=_diff_status("prioritize_alt", strict=strict),
    ))
    if _has_ins_size(metadata.get("channels")) and _has_ins_size(derived["channels"]):
        results.append(_compare(
            "max_ins_size",
            metadata.get("max_ins_size"),
            derived["max_ins_size"],
            "max_ins_size",
            status_if_diff=_diff_status("max_ins_size", strict=strict),
        ))
    else:
        results.append(CheckResult(
            "max_ins_size", SKIP, "insert-size channel is not present on both sides; channels covers that"
        ))
    results.append(_compare(
        "reference_rows",
        metadata.get("reference_rows"),
        run.get("ensemble_reference_rows"),
        "reference rows",
        status_if_diff=_diff_status("reference_rows", strict=strict),
    ))
    return results


def run_checks(shape: list, metadata: dict | None, run: dict, *, strict: bool = False) -> list[CheckResult]:
    """Compare an ONNX input and optional metadata with geometry derived from the run JSON."""
    derived = derive_run(run)
    results: list[CheckResult] = []
    usable = metadata
    if metadata is None:
        results.append(CheckResult("metadata", SKIP, f"model has no {METADATA_KEY} metadata"))
        usable = None
    elif metadata.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        results.append(CheckResult(
            "metadata",
            WARN,
            f"{METADATA_KEY} schema_version {metadata.get('schema_version')} is not supported; "
            "metadata checks skipped",
        ))
        usable = None
    else:
        problem = _metadata_consistency(shape, metadata)
        if problem:
            results.append(CheckResult("metadata", FAIL, problem))
        else:
            results.append(CheckResult("metadata", PASS, "metadata matches the ONNX shape"))

    results.append(_check_dimensions(shape, derived))
    results.append(_check_channel_count(shape, derived))
    if usable is None:
        results.extend(
            CheckResult(name, SKIP, f"model has no supported {METADATA_KEY} metadata") for name in METADATA_CHECKS
        )
    else:
        results.extend(_metadata_comparisons(usable, derived, run, strict=strict))

    given = [int(h) for h in run["call_variants_sample_heights"]]
    results.append(_compare(
        "call_variants_bands", given, derived["sample_heights"], "call_variants sample_heights", status_if_diff=FAIL
    ))
    if len(derived["bands"]) > 2:  # noqa: PLR2004
        results.append(CheckResult(
            "call_variants_bands",
            WARN,
            "second_pass_bands shuffles only bands 0 and 1; "
            f"{len(derived['bands'])} bands were derived",
        ))
    return results


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_model_geometry", description=__doc__)
    parser.add_argument("--model", required=True, help="ONNX model")
    parser.add_argument("--run-settings", required=True, help="JSON with run_settings_version 2")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="turn coverage, prioritize, max_ins_size and reference_rows warnings into failures",
    )
    parser.add_argument("--output-json", help="write the check report here")
    return parser.parse_args(argv[1:])


def _load_run(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or raw.get("run_settings_version") != RUN_SETTINGS_VERSION:
        message = "run JSON must be an object with run_settings_version 2"
        raise ValueError(message)
    return raw


def _report(shape, metadata, run, derived, results, *, strict: bool, output_json: str | None) -> int:
    print(f"Model input shape: {shape}")
    print(f"Model {METADATA_KEY}: {json.dumps(metadata, sort_keys=True) if metadata else 'none'}")
    print(f"Derived bands: {json.dumps(derived['bands'])}")
    print(
        "Derived flags: "
        + json.dumps({
            "image_width": derived["image_width"],
            "channels": derived["channels"],
            "optimal_coverages": derived["optimal_coverages"],
            "cap_at_optimal_coverage": derived["cap_at_optimal_coverage"],
            "prioritize_alt_supporting_reads": derived["prioritize_alt_supporting_reads"],
            "max_ins_size": derived["max_ins_size"],
        })
    )
    for result in results:
        print(f"{result.status:4}  {result.name:22} {result.message}")
    failed = [result.name for result in results if result.status == FAIL]
    if output_json:
        with open(output_json, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "model_input_shape": shape,
                    "model_metadata": metadata,
                    "run_settings": run,
                    "derived": derived,
                    "strict": strict,
                    "passed": not failed,
                    "checks": [asdict(result) for result in results],
                },
                handle,
                indent=2,
            )
    if failed:
        print(f"ERROR: model does not match the run settings ({', '.join(failed)})", file=sys.stderr)
        return 1
    return 0


def run(argv: list[str]) -> int:
    """Check an ONNX model against a run. Returns 0, 1, or 2."""
    args = parse_args(argv)
    try:
        settings = _load_run(args.run_settings)
        shape, metadata = read_model(args.model)
        derived = derive_run(settings)
        results = run_checks(shape, metadata, settings, strict=args.strict)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return _report(shape, metadata, settings, derived, results, strict=args.strict, output_json=args.output_json)


def main():
    sys.exit(run(sys.argv))


if __name__ == "__main__":
    main()
