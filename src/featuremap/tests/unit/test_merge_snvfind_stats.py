"""Unit tests for merge_snvfind_stats module."""

import json

import pytest
from ugbio_featuremap.merge_snvfind_stats import merge_snvfind_stats, merge_trinuc_freq


@pytest.fixture
def simple_stats_shard_1(tmp_path):
    data = {
        "filters": {
            "raw": {"funnel": 100000},
            "coverage_ge_min": {
                "name": "coverage_ge_min",
                "type": "region",
                "field": "DP",
                "op": "ge",
                "value": 20,
                "funnel": 80000,
                "pass": 80000,
            },
            "mapq_ge_60": {
                "name": "mapq_ge_60",
                "type": "mapping",
                "field": "MAPQ",
                "op": "ge",
                "value": 60,
                "funnel": 70000,
                "pass": 90000,
            },
        },
        "combinations": {"000": 5000, "001": 3000, "010": 2000, "011": 10000, "100": 1000, "111": 70000},
        "combinations_total": 100000,
    }
    path = tmp_path / "shard1.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def simple_stats_shard_2(tmp_path):
    data = {
        "filters": {
            "raw": {"funnel": 50000},
            "coverage_ge_min": {
                "name": "coverage_ge_min",
                "type": "region",
                "field": "DP",
                "op": "ge",
                "value": 20,
                "funnel": 40000,
                "pass": 40000,
            },
            "mapq_ge_60": {
                "name": "mapq_ge_60",
                "type": "mapping",
                "field": "MAPQ",
                "op": "ge",
                "value": 60,
                "funnel": 35000,
                "pass": 45000,
            },
        },
        "combinations": {"000": 2500, "001": 1500, "010": 1000, "011": 5000, "100": 500, "111": 35000},
        "combinations_total": 50000,
    }
    path = tmp_path / "shard2.json"
    path.write_text(json.dumps(data))
    return path


def test_merge_two_simple_shards(tmp_path, simple_stats_shard_1, simple_stats_shard_2):
    output = tmp_path / "merged.json"
    merge_snvfind_stats([simple_stats_shard_1, simple_stats_shard_2], output)

    result = json.loads(output.read_text())

    assert result["filters"]["raw"]["funnel"] == 150000
    assert result["filters"]["coverage_ge_min"]["funnel"] == 120000
    assert result["filters"]["coverage_ge_min"]["pass"] == 120000
    assert result["filters"]["mapq_ge_60"]["funnel"] == 105000
    assert result["filters"]["mapq_ge_60"]["pass"] == 135000

    assert result["combinations"]["000"] == 7500
    assert result["combinations"]["111"] == 105000
    assert result["combinations_total"] == 150000

    assert result["filters"]["coverage_ge_min"]["name"] == "coverage_ge_min"
    assert result["filters"]["coverage_ge_min"]["value"] == 20


def test_merge_single_input(tmp_path, simple_stats_shard_1):
    output = tmp_path / "merged.json"
    merge_snvfind_stats([simple_stats_shard_1], output)

    result = json.loads(output.read_text())
    original = json.loads(simple_stats_shard_1.read_text())

    assert result["filters"]["raw"]["funnel"] == original["filters"]["raw"]["funnel"]
    assert result["combinations_total"] == original["combinations_total"]


def test_merge_unified_format(tmp_path):
    shard_data = {
        "filters_full_output": {
            "filters": {
                "raw": {"funnel": 62000000},
                "coverage_ge_min": {
                    "name": "coverage_ge_min",
                    "type": "region",
                    "field": "DP",
                    "op": "ge",
                    "value": 20,
                    "funnel": 44000000,
                    "pass": 44000000,
                },
            },
            "combinations": {"00": 18000000, "01": 0, "10": 0, "11": 44000000},
            "combinations_total": 62000000,
        },
        "filters_random_sample": {
            "filters": {
                "raw": {"funnel": 2700},
                "coverage_ge_min": {
                    "name": "coverage_ge_min",
                    "type": "region",
                    "field": "DP",
                    "op": "ge",
                    "value": 20,
                    "funnel": 1900,
                    "pass": 1900,
                },
            },
            "combinations": {"00": 800, "01": 0, "10": 0, "11": 1900},
            "combinations_total": 2700,
        },
    }

    shard1 = tmp_path / "shard1.json"
    shard1.write_text(json.dumps(shard_data))

    shard2_data = {
        "filters_full_output": {
            "filters": {
                "raw": {"funnel": 30000000},
                "coverage_ge_min": {
                    "name": "coverage_ge_min",
                    "type": "region",
                    "field": "DP",
                    "op": "ge",
                    "value": 20,
                    "funnel": 22000000,
                    "pass": 22000000,
                },
            },
            "combinations": {"00": 8000000, "01": 0, "10": 0, "11": 22000000},
            "combinations_total": 30000000,
        },
        "filters_random_sample": {
            "filters": {
                "raw": {"funnel": 1300},
                "coverage_ge_min": {
                    "name": "coverage_ge_min",
                    "type": "region",
                    "field": "DP",
                    "op": "ge",
                    "value": 20,
                    "funnel": 900,
                    "pass": 900,
                },
            },
            "combinations": {"00": 400, "01": 0, "10": 0, "11": 900},
            "combinations_total": 1300,
        },
    }
    shard2 = tmp_path / "shard2.json"
    shard2.write_text(json.dumps(shard2_data))

    output = tmp_path / "merged.json"
    merge_snvfind_stats([shard1, shard2], output)

    result = json.loads(output.read_text())

    assert result["filters_full_output"]["filters"]["raw"]["funnel"] == 92000000
    assert result["filters_full_output"]["filters"]["coverage_ge_min"]["funnel"] == 66000000
    assert result["filters_full_output"]["combinations_total"] == 92000000
    assert result["filters_full_output"]["combinations"]["11"] == 66000000

    assert result["filters_random_sample"]["filters"]["raw"]["funnel"] == 4000
    assert result["filters_random_sample"]["filters"]["coverage_ge_min"]["funnel"] == 2800
    assert result["filters_random_sample"]["combinations_total"] == 4000


def test_merge_mismatched_filters_raises(tmp_path):
    shard1 = tmp_path / "shard1.json"
    shard1.write_text(
        json.dumps(
            {
                "filters": {
                    "raw": {"funnel": 100},
                    "filter_a": {
                        "name": "filter_a",
                        "type": "region",
                        "field": "X",
                        "op": "ge",
                        "value": 1,
                        "funnel": 50,
                        "pass": 50,
                    },
                },
                "combinations": {},
                "combinations_total": 100,
            }
        )
    )

    shard2 = tmp_path / "shard2.json"
    shard2.write_text(
        json.dumps(
            {
                "filters": {
                    "raw": {"funnel": 100},
                    "filter_b": {
                        "name": "filter_b",
                        "type": "region",
                        "field": "Y",
                        "op": "ge",
                        "value": 1,
                        "funnel": 50,
                        "pass": 50,
                    },
                },
                "combinations": {},
                "combinations_total": 100,
            }
        )
    )

    output = tmp_path / "merged.json"
    with pytest.raises(ValueError, match="Filter mismatch"):
        merge_snvfind_stats([shard1, shard2], output)


def test_merge_empty_input_raises(tmp_path):
    output = tmp_path / "merged.json"
    with pytest.raises(ValueError, match="No input files"):
        merge_snvfind_stats([], output)


def test_merge_three_shards(tmp_path):
    shards = []
    for i in range(3):
        data = {
            "filters": {
                "raw": {"funnel": 10000 * (i + 1)},
                "cov": {
                    "name": "cov",
                    "type": "region",
                    "field": "DP",
                    "op": "ge",
                    "value": 20,
                    "funnel": 8000 * (i + 1),
                    "pass": 8000 * (i + 1),
                },
            },
            "combinations": {"00": 2000 * (i + 1), "11": 8000 * (i + 1)},
            "combinations_total": 10000 * (i + 1),
        }
        path = tmp_path / f"shard{i}.json"
        path.write_text(json.dumps(data))
        shards.append(path)

    output = tmp_path / "merged.json"
    merge_snvfind_stats(shards, output)

    result = json.loads(output.read_text())
    # 10000 + 20000 + 30000 = 60000
    assert result["filters"]["raw"]["funnel"] == 60000
    # 8000 + 16000 + 24000 = 48000
    assert result["filters"]["cov"]["funnel"] == 48000
    assert result["combinations_total"] == 60000


def test_merge_combinations_with_new_keys(tmp_path):
    shard1 = tmp_path / "shard1.json"
    shard1.write_text(
        json.dumps(
            {
                "filters": {"raw": {"funnel": 100}},
                "combinations": {"00": 50, "01": 30, "10": 20},
                "combinations_total": 100,
            }
        )
    )

    shard2 = tmp_path / "shard2.json"
    shard2.write_text(
        json.dumps(
            {
                "filters": {"raw": {"funnel": 80}},
                "combinations": {"00": 40, "11": 40},
                "combinations_total": 80,
            }
        )
    )

    output = tmp_path / "merged.json"
    merge_snvfind_stats([shard1, shard2], output)

    result = json.loads(output.read_text())
    assert result["combinations"]["00"] == 90
    assert result["combinations"]["01"] == 30
    assert result["combinations"]["10"] == 20
    assert result["combinations"]["11"] == 40
    assert result["combinations_total"] == 180


def test_merge_trinuc_freq(tmp_path):
    shard1 = tmp_path / "shard1.csv"
    shard1.write_text(
        "A[A>C]A\t0.0121235971\t4383\t0.0091489761\t0.7546420497\n"
        "A[A>G]A\t0.0121235971\t5176\t0.0108042666\t0.8911766482\n"
        "A[A>T]A\t0.0121235971\t3736\t0.0077984428\t0.6432449686\n"
    )

    shard2 = tmp_path / "shard2.csv"
    shard2.write_text(
        "A[A>C]A\t0.0121235971\t4000\t0.0090000000\t0.7400000000\n"
        "A[A>G]A\t0.0121235971\t5000\t0.0110000000\t0.9000000000\n"
        "A[A>T]A\t0.0121235971\t3500\t0.0080000000\t0.6500000000\n"
    )

    output = tmp_path / "merged.csv"
    merge_trinuc_freq([shard1, shard2], output)

    lines = output.read_text().strip().split("\n")
    assert len(lines) == 3

    parts = lines[0].split("\t")
    assert parts[0] == "A[A>C]A"
    assert int(parts[2]) == 8383  # 4383 + 4000
    total = 8383 + 10176 + 7236  # sum of all counts
    expected_freq = 8383 / total
    assert abs(float(parts[3]) - expected_freq) < 1e-6


def test_merge_trinuc_freq_single_shard(tmp_path):
    shard1 = tmp_path / "shard1.csv"
    shard1.write_text("A[A>C]A\t0.0121235971\t4383\t0.0091489761\t0.7546420497\n")

    output = tmp_path / "merged.csv"
    merge_trinuc_freq([shard1], output)

    lines = output.read_text().strip().split("\n")
    assert len(lines) == 1
    parts = lines[0].split("\t")
    assert parts[0] == "A[A>C]A"
    assert int(parts[2]) == 4383
    assert abs(float(parts[3]) - 1.0) < 1e-6  # single trinuc = freq 1.0


def _unified_shard(seed, n_filters=6):
    """Unified-format shard with all 2^n_filters combination patterns."""
    filters = {"raw": {"name": "raw", "type": "raw", "funnel": 1000 + seed}}
    for i in range(n_filters):
        entry = {"name": f"f{i}", "type": "quality", "field": f"F{i}", "op": "ge", "value": i, "funnel": 900 - i + seed}
        entry["pass"] = 950 - i + seed
        filters[f"f{i}"] = entry
    combos = {format(k, f"0{n_filters}b"): k + seed for k in range(2**n_filters)}
    section = {"filters": filters, "combinations": combos, "combinations_total": sum(combos.values())}
    return {"filters_full_output": section, "filters_random_sample": json.loads(json.dumps(section))}


def test_merge_pass_only_in_later_shard(tmp_path):
    shard1 = tmp_path / "shard1.json"
    shard1.write_text(json.dumps({"filters": {"cov": {"name": "cov", "funnel": 10}}, "combinations_total": 10}))
    shard2 = tmp_path / "shard2.json"
    shard2.write_text(
        json.dumps({"filters": {"cov": {"name": "cov", "funnel": 5, "pass": 7}}, "combinations_total": 5})
    )

    output = tmp_path / "merged.json"
    merge_snvfind_stats([shard1, shard2], output)

    result = json.loads(output.read_text())
    assert result["filters"]["cov"] == {"name": "cov", "funnel": 15, "pass": 7}
    assert result["combinations"] == {}
    assert result["combinations_total"] == 15


def test_merge_many_unified_shards_sums_exactly(tmp_path):
    n_shards, n_filters = 50, 6
    paths = []
    for i in range(n_shards):
        path = tmp_path / f"shard{i}.json"
        path.write_text(json.dumps(_unified_shard(i, n_filters)))
        paths.append(path)

    output = tmp_path / "merged.json"
    merge_snvfind_stats(paths, output)
    result = json.loads(output.read_text())

    seeds = sum(range(n_shards))
    for key in ("filters_full_output", "filters_random_sample"):
        section = result[key]
        assert section["filters"]["raw"]["funnel"] == 1000 * n_shards + seeds
        assert section["filters"]["f2"]["funnel"] == (900 - 2) * n_shards + seeds
        assert section["filters"]["f2"]["pass"] == (950 - 2) * n_shards + seeds
        assert section["filters"]["f2"]["field"] == "F2"
        assert list(section["combinations"]) == [format(k, f"0{n_filters}b") for k in range(2**n_filters)]
        assert section["combinations"]["000101"] == 5 * n_shards + seeds
        assert section["combinations_total"] == sum(section["combinations"].values())


def _sparse(shard: dict, n_filters: int) -> dict:
    """snvfind --sparse-stats layout of a dense unified shard: zero patterns dropped + combinations_n_filters."""
    out = json.loads(json.dumps(shard))
    for section in out.values():
        section["combinations"] = {k: v for k, v in section["combinations"].items() if v}
        section["combinations_n_filters"] = n_filters
    return out


@pytest.mark.parametrize("mode", ["sparse", "mixed"])
def test_merge_sparse_shards_equals_dense(tmp_path, mode):
    n_shards, n_filters = 5, 6
    dense_paths, other_paths = [], []
    for i in range(n_shards):
        shard = _unified_shard(i, n_filters)
        for section in shard.values():  # some all-zero patterns so the sparse layout really drops keys
            for k in list(section["combinations"])[::3]:
                section["combinations_total"] -= section["combinations"][k]
                section["combinations"][k] = 0
        dense = tmp_path / f"dense{i}.json"
        dense.write_text(json.dumps(shard))
        dense_paths.append(dense)
        other = tmp_path / f"other{i}.json"
        other.write_text(json.dumps(shard if (mode == "mixed" and i % 2) else _sparse(shard, n_filters)))
        other_paths.append(other)

    merge_snvfind_stats(dense_paths, tmp_path / "dense.json")
    merge_snvfind_stats(other_paths, tmp_path / "other.json")
    assert (tmp_path / "other.json").read_bytes() == (tmp_path / "dense.json").read_bytes()


def test_merge_sparse_width_mismatch_raises(tmp_path):
    paths = []
    for i, n in enumerate((6, 5)):
        path = tmp_path / f"s{i}.json"
        path.write_text(json.dumps(_sparse(_unified_shard(i, 6), n)))
        paths.append(path)
    with pytest.raises(ValueError, match="width mismatch"):
        merge_snvfind_stats(paths, tmp_path / "out.json")
