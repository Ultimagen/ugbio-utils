"""Merge per-shard snvfind stats JSON files into a single unified stats file."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ugbio_core.logger import logger

from ugbio_featuremap.filter_dataframe import KEY_FILTERS, TYPE_FUNNEL, TYPE_PASS

KEY_COMBINATIONS = "combinations"
KEY_COMBINATIONS_TOTAL = "combinations_total"
KEY_COMBINATIONS_N_FILTERS = "combinations_n_filters"  # snvfind --sparse-stats: zero patterns omitted


class _SectionAccumulator:
    """
    Running sum of stats sections (filters funnel/pass, combinations, combinations_total).

    Shards are added one at a time so memory stays bounded by one shard plus the merged result,
    independent of the number of shards. The merged output is identical to summing all shards at once:
    filter metadata comes from the first shard, a filter gets a ``pass`` count if any shard has one, and
    combination patterns keep first-seen order.
    """

    def __init__(self) -> None:
        self.filter_names: list[str] | None = None
        self.filters: dict[str, dict[str, Any]] = {}
        self.combinations: dict[str, int] = {}
        self.combinations_total = 0
        self.sparse_n_filters: int | None = None

    def add(self, section: dict[str, Any]) -> None:
        section_filters = section[KEY_FILTERS]
        if self.filter_names is None:
            self.filter_names = list(section_filters.keys())
            for name in self.filter_names:
                entry = dict(section_filters[name])
                entry[TYPE_FUNNEL] = 0
                if TYPE_PASS in entry:
                    entry[TYPE_PASS] = 0
                self.filters[name] = entry
        elif list(section_filters.keys()) != self.filter_names:
            raise ValueError(
                f"Filter mismatch across shards: expected {self.filter_names}, got {list(section_filters.keys())}"
            )

        for name in self.filter_names:
            merged = self.filters[name]
            shard_filter = section_filters[name]
            merged[TYPE_FUNNEL] += shard_filter[TYPE_FUNNEL]
            if TYPE_PASS in shard_filter:
                merged[TYPE_PASS] = merged.get(TYPE_PASS, 0) + shard_filter[TYPE_PASS]

        n_filters = section.get(KEY_COMBINATIONS_N_FILTERS)
        if n_filters is not None:
            if self.sparse_n_filters not in (None, n_filters):
                raise ValueError(f"Combination width mismatch across shards: {self.sparse_n_filters} vs {n_filters}")
            self.sparse_n_filters = n_filters
        for pattern, count in section.get(KEY_COMBINATIONS, {}).items():
            self.combinations[pattern] = self.combinations.get(pattern, 0) + count
        self.combinations_total += section.get(KEY_COMBINATIONS_TOTAL, 0)

    def result(self) -> dict[str, Any]:
        if self.filter_names is None:
            raise ValueError("No sections to merge")
        if self.sparse_n_filters is not None:
            # densify: all 2^n patterns in snvfind's dense order (pattern i = n-bit binary of i, MSB first)
            n = self.sparse_n_filters
            dense = {format(i, f"0{n}b"): 0 for i in range(1 << n)}
            for pattern, count in self.combinations.items():
                if pattern not in dense:
                    raise ValueError(f"Combination pattern {pattern!r} is not {n} filter bits")
                dense[pattern] += count
            self.combinations = dense
        return {
            KEY_FILTERS: self.filters,
            KEY_COMBINATIONS: self.combinations,
            KEY_COMBINATIONS_TOTAL: self.combinations_total,
        }


def merge_snvfind_stats(input_files: list[str | Path], output_file: str | Path) -> None:
    """
    Merge multiple snvfind stats JSON files into one.

    Handles the unified format (with filters_full_output/filters_random_sample sections)
    and the simple format (section directly at top level). Files are read and summed one at a
    time, so memory does not grow with the number of shards (deep samples have ~800+ shards,
    each with up to 2^n_filters combination patterns per section).

    Parameters
    ----------
    input_files
        Paths to per-shard stats JSON files
    output_file
        Path to write merged JSON
    """
    if not input_files:
        raise ValueError("No input files provided")

    is_unified: bool | None = None
    accumulators: dict[str, _SectionAccumulator] = {}
    for f in input_files:
        with open(f, encoding="utf-8") as fh:
            data = json.load(fh)
        if is_unified is None:
            is_unified = "filters_full_output" in data
            keys = ["filters_full_output", "filters_random_sample"] if is_unified else [""]
            accumulators = {k: _SectionAccumulator() for k in keys}
        for key, acc in accumulators.items():
            acc.add(data[key] if key else data)
        del data

    if is_unified:
        merged = {key: acc.result() for key, acc in accumulators.items()}
    else:
        merged = accumulators[""].result()

    output_path = Path(output_file)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2)

    logger.info("Merged %d stats files into %s", len(input_files), output_path)


def merge_trinuc_freq(input_files: list[str | Path], output_file: str | Path) -> None:
    """
    Merge per-shard trinucleotide frequency CSVs.

    Each CSV is tab-separated with columns: trinuc_context, ref_freq, count, observed_freq, ratio.
    Merge sums the count column and recomputes observed_freq and ratio.

    Parameters
    ----------
    input_files
        Paths to per-shard trinuc freq CSV files
    output_file
        Path to write merged CSV
    """
    counts: dict[str, int] = defaultdict(int)
    ref_freqs: dict[str, float] = {}

    for f in input_files:
        with open(f, encoding="utf-8") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parts = stripped.split("\t")
                trinuc = parts[0]
                ref_freq = float(parts[1])
                count = int(parts[2])
                counts[trinuc] += count
                ref_freqs[trinuc] = ref_freq

    total_count = sum(counts.values())
    output_path = Path(output_file)
    with output_path.open("w", encoding="utf-8") as fh:
        for trinuc, ref_freq in ref_freqs.items():
            count = counts[trinuc]
            observed_freq = count / total_count if total_count > 0 else 0.0
            ratio = observed_freq / ref_freq if ref_freq > 0 else 0.0
            fh.write(f"{trinuc}\t{ref_freq:.10f}\t{count}\t{observed_freq:.10f}\t{ratio:.10f}\n")

    logger.info("Merged %d trinuc freq files into %s", len(input_files), output_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge per-shard snvfind stats JSONs and trinuc freq CSVs")
    parser.add_argument(
        "--input",
        required=True,
        action="append",
        dest="inputs",
        help="Input stats JSON file (repeat for each shard)",
    )
    parser.add_argument("--output", required=True, help="Output merged JSON file path")
    parser.add_argument(
        "--trinuc-freq-input",
        action="append",
        dest="trinuc_freq_inputs",
        help="Input trinuc freq CSV file (repeat for each shard, optional)",
    )
    parser.add_argument("--trinuc-freq-output", dest="trinuc_freq_output", help="Output merged trinuc freq CSV path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    merge_snvfind_stats(args.inputs, args.output)
    if args.trinuc_freq_inputs and args.trinuc_freq_output:
        merge_trinuc_freq(args.trinuc_freq_inputs, args.trinuc_freq_output)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
