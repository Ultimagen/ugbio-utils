"""
ReadFuserAlignSort (consensus tool) performance & duplex HTML report.

Generates a self-contained HTML report summarising, for one or more samples of a
ReadFuserAlignSort run, the performance of the consensus tool and its duplex
behaviour. All inputs are **local files** supplied by the user (no S3/DB access).

Per sample the report covers:

* **Sorter QC** - alignment / duplication / coverage metrics parsed from the
  local ``sorter_stats_csv`` (post-consensus).
* **Duplex family metrics** - molecules (CS families) overlapping the scanned
  regions, classified duplex / simplex / passed_through, with their family size
  (raw reads of the molecule = sum of ``nf + nr`` over its consensus reads) and
  covered depth - see :mod:`ugbio_consensus.duplex_metrics`.
* **On-target metrics (optional)** - when a ``--targets`` BED is supplied
  (e.g. an exome capture BED), on-target rate and on-target mean coverage from
  the local coverage bedGraph; otherwise genome-wide coverage only.

* **Read-level QC (optional, with --raw)** - sections 1-5 of
  :mod:`ugbio_consensus.consensus_qc`: representations of a molecule, error rates
  and hmer quality calibration by family size, mate / duplex disagreement, and
  consensus errors not in the raw reads, measured against the CS-marked raw BAM.
  QC regions default to the targets on ``--duplex-chrom`` (the same molecules as
  the duplex scan), or ``<duplex-chrom>:30000001-31000000`` without targets.

The report is target-agnostic: the Quotient exome case is just the run where a
targets BED happens to be provided. Besides the HTML it writes
``<output>_per_sample.csv`` and ``<output>.json`` (per-sample metrics and the QC
summary).

CLI
---
Single sample::

    consensus_report \\
        --cram Z0315.cram --sorter-stats-csv Z0315.csv \\
        --sorter-stats-json Z0315.json --bedgraph Z0315_0.bedGraph.gz \\
        --reference Homo_sapiens_assembly38.fasta \\
        --targets exome.bed --output report.html

Multiple samples (one ``--sample`` block per sample)::

    consensus_report \\
        --sample name=Z0315 cram=Z0315.cram sorter_stats_csv=Z0315.csv \\
            sorter_stats_json=Z0315.json bedgraph=Z0315_0.bedGraph.gz \\
        --sample name=Z0316 cram=Z0316.cram sorter_stats_csv=Z0316.csv \\
            sorter_stats_json=Z0316.json bedgraph=Z0316_0.bedGraph.gz \\
        --reference ref.fasta --targets exome.bed --output run_report.html

Comparing one run's three read populations - the pipeline input, the
pass-through singletons, and the fused consensus reads - as three rows. Only the
consensus CRAM carries ``rn``/``nf``/``nr``, so it is the only block given a
``cram=`` (the others contribute alignment metrics alone); ``--no-summary`` drops
the median row, which is meaningless across populations::

    consensus_report \\
        --sample name=Z0315.input      sorter_stats_csv=input.csv      sorter_stats_json=input.json \\
        --sample name=Z0315.singletons sorter_stats_csv=singletons.csv sorter_stats_json=singletons.json \\
        --sample name=Z0315.consensus  cram=consensus.cram \\
            sorter_stats_csv=consensus.csv sorter_stats_json=consensus.json \\
        --reference ref.fasta --no-summary --output compare_report.html
"""

from __future__ import annotations

import html
import json
import os
import sys
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pysam
from ugbio_core.bed_utils import BedUtils
from ugbio_core.logger import logger
from ugbio_core.sorter_utils import read_sorter_statistics_csv

from ugbio_consensus import consensus_qc, duplex_metrics
from ugbio_consensus.consensus_log import parse_consensus_log
from ugbio_consensus.on_target import compute_coverage_from_bedgraph

# Sorter-stats metrics surfaced in the QC table (present in RFAS output CSVs).
DEFAULT_QC_METRICS = [
    "PF_Barcode_reads",
    "PCT_PF_Reads_aligned",
    "PCT_SOFTCLIPPED_bases",
    "Mean_Read_Length",
    "Mismatch_Rate",
    "Indel_Rate",
    "PCT_Chimeras",
    "Mean_cvg",
    "PCT_duplicates",
]

# Chromosome scanned for the strand-tag (nf/nr) duplex analysis. One whole chromosome gives a
# stable, representative family-size / duplex estimate without reading the whole
# (very large) CRAM. chr20 is a common QC-representative autosome; override with
# --duplex-chrom (e.g. "20" for a b37 reference). When a targets BED is provided,
# the scan is restricted to the parts of this chromosome inside the targets.
DEFAULT_DUPLEX_CHROM = "chr20"

# Sentinel value for --duplex-chrom meaning "scan the whole CRAM, no region limit"
# (every contig, full length). Useful for small inputs where reading the whole
# file is cheap and the report should count every consensus read.
DUPLEX_CHROM_ALL = "all"

# Record / DataFrame-attrs key of the per-sample histograms (kept out of the flat table).
_HISTOGRAMS_KEY = "histograms"

_CATEGORY_LABEL = {
    duplex_metrics.DUPLEX: "Duplex",
    duplex_metrics.SIMPLEX: "Simplex",
    duplex_metrics.PASSED_THROUGH: "Passed-through raw reads",
}
# Same colors as the read-level QC sections.
_CATEGORY_COLOR = {
    duplex_metrics.DUPLEX: "#00cc96",
    duplex_metrics.SIMPLEX: "#636efa",
    duplex_metrics.PASSED_THROUGH: "#bdbdbd",
}

# Table row labels that need their source / definition spelled out.
_METRIC_LABELS = {
    "PF_Barcode_reads": "PF_Barcode_reads (sorter: all reads of the file)",
    "Mismatch_Rate": "Mismatch_Rate (sorter, %: all reads, no germline mask)",
    "Indel_Rate": "Indel_Rate (sorter, %: all reads, no germline mask)",
    # consensus tool table (its rows drop the consensus_ prefix)
    "duplex_consensus": "duplex_consensus (always 0: consensus is per strand, see dx)",
    "single_strand_consensus": "single_strand_consensus (per-strand consensus reads)",
    "total_reads": "total_reads (raw reads into the tool)",
    "dup_set_members": "dup_set_members (raw reads fused into consensus reads)",
    "unhandled": "unhandled (raw reads passed through unfused, to the singletons BAM)",
    "passed_through_n_molecules": "passed_through_n_molecules (in the consensus CRAM)",
    "duplex_scan_reads": "duplex_scan_reads (reads read by the scan)",
    "duplex_scan_bp": "duplex_scan_bp (scanned region size)",
}


@dataclass
class SampleInputs:
    """Local input files for a single sample.

    Attributes
    ----------
    name : str
        Sample name used as the row/label (e.g. ``Z0315``).
    cram : str | None
        Local path to the consensus CRAM (indexed; ``.crai`` alongside or via
        ``crai``). Optional: the CRAM is read *only* for the ``nf``/``nr`` duplex
        family scan, so pass ``None`` for a sample whose reads carry no consensus
        tags (e.g. the pipeline's input CRAM or its pass-through singleton CRAM).
        Such a sample still contributes its full set of sorter alignment metrics;
        only the duplex columns are left empty.
    sorter_stats_csv : str
        Local path to the sorter stats CSV.
    sorter_stats_json : str
        Local path to the sorter stats JSON.
    bedgraph : str | None
        Local path to the MAPQ>=0 coverage bedGraph (needed for coverage /
        on-target metrics). ``None`` to skip coverage.
    consensus_log : str | None
        Local path to the consensus tool stdout log (``consensus_stdout``), for
        consensus-tool performance metrics. ``None`` to skip.
    crai : str | None
        Explicit ``.crai`` path (defaults to ``<cram>.crai``).
    """

    name: str
    sorter_stats_csv: str
    sorter_stats_json: str
    cram: str | None = None
    bedgraph: str | None = None
    consensus_log: str | None = None
    crai: str | None = None

    def crai_path(self) -> str | None:
        if self.crai:
            return self.crai
        if not self.cram:
            return None
        default = self.cram + ".crai"
        return default if os.path.exists(default) else None


def genome_size_from_sorter_json(sorter_stats_json: str) -> int:
    """Return the callable genome size (bp) from a sorter JSON coverage histogram.

    ``base_coverage["Genome"]`` is a histogram of depth -> #bases; its sum is the
    number of callable bases, used as the denominator for genome-wide mean depth.

    Parameters
    ----------
    sorter_stats_json : str
        Local path to the sorter stats JSON.

    Returns
    -------
    int
        Callable genome size in bp.
    """
    with open(sorter_stats_json, encoding="utf-8") as fh:
        stats = json.load(fh)
    return int(sum(stats["base_coverage"]["Genome"]))


def read_targets_bed(targets_bed: str, tmp_dir: str) -> tuple[str, int]:
    """Prepare a sorted, merged targets BED and return ``(sorted_bed_path, target_size_bp)``.

    The same disjoint union is used for the on-target intersection and the target
    size, so overlapping target rows are neither double counted nor inconsistent.

    Parameters
    ----------
    targets_bed : str
        Path to the targets BED.
    tmp_dir : str
        Scratch directory for the sorted copy.

    Returns
    -------
    tuple[str, int]
        Sorted, merged BED path and merged target size in bp.
    """
    os.makedirs(tmp_dir, exist_ok=True)
    bed_utils = BedUtils()
    sorted_path = bed_utils.sort_and_merge_bed(targets_bed, os.path.join(tmp_dir, "targets_sorted.bed"))
    return sorted_path, bed_utils.merged_bed_size(sorted_path)


def bed_intervals_on_chrom(bed_path: str, chrom: str | None) -> list[tuple[str, int, int]]:
    """Read the BED intervals that lie on ``chrom`` as ``(chrom, start, end)`` tuples.

    Used to restrict the duplex scan to the parts of a single chromosome that are
    inside the targets BED.

    Parameters
    ----------
    bed_path : str
        Path to the targets BED.
    chrom : str | None
        Chromosome to keep (e.g. ``chr20``); ``None`` keeps every contig in the
        BED, which is how ``--targets`` composes with ``--duplex-chrom all``.
        Note that no BED contig is ever literally named ``all``, so the sentinel
        must be translated to ``None`` by the caller rather than passed through -
        otherwise the filter matches nothing and the duplex scan silently reports
        zero reads.

    Returns
    -------
    list[tuple[str, int, int]]
        BED intervals on ``chrom`` (may be empty if the chromosome is not targeted).
    """
    intervals = []
    with open(bed_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.split("\t")
            if chrom is None or fields[0] == chrom:
                intervals.append((fields[0], int(fields[1]), int(fields[2])))
    return intervals


def analyze_sample(  # noqa: PLR0913
    sample: SampleInputs,
    reference: str,
    *,
    targets_sorted_bed: str | None = None,
    target_size: int | None = None,
    duplex_intervals: list[tuple[str, int | None, int | None]],
    max_duplex_reads: int | None = None,
    pair_orientation_tag: str = "po",
) -> dict:
    """Compute the full metric set for one sample from its local inputs.

    Parameters
    ----------
    sample : SampleInputs
        Local input paths for the sample.
    reference : str
        Reference FASTA path (to decode the CRAM).
    targets_sorted_bed : str | None, optional
        Sorted targets BED; enables on-target metrics.
    target_size : int | None, optional
        Merged target size in bp (required with ``targets_sorted_bed``).
    duplex_intervals : list[tuple[str, int, int | None]]
        Regions to scan for the strand-tag (nf/nr) duplex analysis (an ``end`` of ``None``
        means "to the end of the contig"). Built by :func:`build_metrics_table`:
        the whole duplex chromosome, or its intersection with the targets BED.
    max_duplex_reads : int | None, optional
        Cap on reads scanned for duplex metrics (sampling large targets).
    pair_orientation_tag : str, optional
        Pair orientation tag of the consensus reads (default ``po``).

    Returns
    -------
    dict
        Flat metric record for the sample (QC + duplex + coverage). A scanned sample also has
        ``_HISTOGRAMS_KEY``: its family-size and molecule-depth histograms per category.
    """
    logger.info("Analyzing sample %s", sample.name)
    record: dict = {"sample": sample.name}

    # --- Sorter QC metrics (post-consensus) ---
    qc = read_sorter_statistics_csv(sample.sorter_stats_csv)
    for metric in DEFAULT_QC_METRICS:
        record[metric] = qc.get(metric)

    # --- Coverage (genome-wide, and on-target if a targets BED was given) ---
    genome_size = genome_size_from_sorter_json(sample.sorter_stats_json)
    if sample.bedgraph:
        cov = compute_coverage_from_bedgraph(
            sample.bedgraph,
            genome_size,
            targets_bed_sorted=targets_sorted_bed,
            target_size=target_size,
        )
        record["genome_mean_cvg"] = cov.genome_mean_cvg
        record["on_target_rate"] = cov.on_target_rate
        record["target_mean_cvg"] = cov.target_mean_cvg
    else:
        record["genome_mean_cvg"] = None
        record["on_target_rate"] = None
        record["target_mean_cvg"] = None

    # --- Duplex / consensus family metrics from the nf/nr strand tags ---
    # Only meaningful for a CRAM whose reads carry the consensus tags. Samples
    # given without a CRAM (the input CRAM, the pass-through singleton CRAM) get
    # empty duplex columns but keep their alignment metrics above.
    if sample.cram:
        fam = duplex_metrics.collect_family_metrics_from_strand_tags(
            sample.cram,
            duplex_intervals,
            reference,
            index_path=sample.crai_path(),
            max_reads=max_duplex_reads,
            pair_orientation_tag=pair_orientation_tag,
        )
        per_cat = fam["per_category"]
        for category in duplex_metrics.CATEGORIES:
            record[f"{category}_n_molecules"] = per_cat.loc[category, "n_molecules"]
            record[f"{category}_avg_family_size"] = per_cat.loc[category, "avg_family_size"]
            record[f"{category}_median_family_size"] = per_cat.loc[category, "median_family_size"]
            record[f"{category}_coverage"] = per_cat.loc[category, "coverage"]
            record[f"{category}_mean_depth"] = per_cat.loc[category, "mean_depth"]
            record[f"{category}_median_depth"] = per_cat.loc[category, "median_depth"]
            record[f"{category}_n_reads"] = per_cat.loc[category, "n_reads"]
        record["duplex_scan_reads"] = fam["n_reads_scanned"]
        record["duplex_scan_bp"] = fam["total_interval_bp"]
        record[_HISTOGRAMS_KEY] = {"family_size": fam["family_size_hist"], "depth": fam["depth_hist"]}
    else:
        logger.info("Sample %s has no CRAM; skipping the duplex family scan", sample.name)
        for category in duplex_metrics.CATEGORIES:
            record[f"{category}_n_molecules"] = None
            record[f"{category}_avg_family_size"] = None
            record[f"{category}_median_family_size"] = None
            record[f"{category}_coverage"] = None
            record[f"{category}_mean_depth"] = None
            record[f"{category}_median_depth"] = None
            record[f"{category}_n_reads"] = None
        record["duplex_scan_reads"] = None
        record["duplex_scan_bp"] = None

    # --- Consensus-tool performance metrics from the stdout log (optional) ---
    if sample.consensus_log:
        for key, value in parse_consensus_log(sample.consensus_log).items():
            record[f"consensus_{key}"] = value

    return record


def build_metrics_table(  # noqa: PLR0913
    samples: list[SampleInputs],
    reference: str,
    *,
    work_dir: str,
    targets_bed: str | None = None,
    duplex_chrom: str = DEFAULT_DUPLEX_CHROM,
    max_duplex_reads: int | None = None,
    pair_orientation_tag: str = "po",
) -> pd.DataFrame:
    """Analyze every sample and return a tidy per-sample metrics table.

    Parameters
    ----------
    samples : list[SampleInputs]
        Local sample inputs.
    reference : str
        Reference FASTA path.
    work_dir : str
        Scratch directory (for the sorted targets BED).
    targets_bed : str | None, optional
        Optional targets BED enabling on-target metrics. When given, the duplex
        scan is restricted to the parts of ``duplex_chrom`` inside the targets.
    duplex_chrom : str, optional
        Chromosome scanned for the strand-tag (nf/nr) duplex analysis (default
        :data:`DEFAULT_DUPLEX_CHROM`). Without a targets BED the whole chromosome
        is scanned; with one, only its targeted intervals. Pass
        :data:`DUPLEX_CHROM_ALL` (``"all"``) to scan the whole CRAM (every contig,
        no region limit).
    max_duplex_reads : int | None, optional
        Cap on reads scanned per sample for duplex metrics.
    pair_orientation_tag : str, optional
        Pair orientation tag of the consensus reads (default ``po``).

    Returns
    -------
    pd.DataFrame
        One row per sample, in the order the samples were given. ``df.attrs[_HISTOGRAMS_KEY]``
        holds the family-size and molecule-depth histograms of the scanned samples.
    """
    scan_all = duplex_chrom == DUPLEX_CHROM_ALL
    targets_sorted, target_size = (None, None)
    if targets_bed:
        targets_sorted, target_size = read_targets_bed(targets_bed, os.path.join(work_dir, "targets"))
        logger.info("Targets BED: %s (%.1f Mb)", targets_bed, target_size / 1e6)
        # Restrict the duplex scan to the targeted intervals on duplex_chrom, or to
        # every targeted interval when duplex_chrom is the "all" sentinel (which is
        # not a contig name, so it must not reach the per-contig filter).
        scan_chrom = None if scan_all else duplex_chrom
        duplex_intervals = bed_intervals_on_chrom(targets_bed, scan_chrom)
        if not duplex_intervals:
            logger.warning("No targets on %s; scanning the targets on all contigs", duplex_chrom)
            duplex_intervals = bed_intervals_on_chrom(targets_bed, None)
        logger.info(
            "Duplex scan: %d targeted intervals on %s",
            len(duplex_intervals),
            "all contigs" if scan_all else duplex_chrom,
        )
    elif scan_all:
        # Whole CRAM: every contig, no region limitation (intervals=None).
        duplex_intervals = None
        logger.info("Duplex scan: whole CRAM (all contigs)")
    else:
        # Whole chromosome (end=None -> resolved to contig length from the CRAM header).
        duplex_intervals = [(duplex_chrom, 0, None)]
        logger.info("Duplex scan: whole chromosome %s", duplex_chrom)

    records = [
        analyze_sample(
            s,
            reference,
            targets_sorted_bed=targets_sorted,
            target_size=target_size,
            duplex_intervals=duplex_intervals,
            max_duplex_reads=max_duplex_reads,
            pair_orientation_tag=pair_orientation_tag,
        )
        for s in samples
    ]
    histograms = {r["sample"]: r.pop(_HISTOGRAMS_KEY) for r in records if _HISTOGRAMS_KEY in r}
    # Keep the caller's sample order: for the input / singletons / consensus comparison
    # that order is the reading order of the table, which sorting by name would scramble.
    metrics = pd.DataFrame(records).reset_index(drop=True)
    metrics.attrs[_HISTOGRAMS_KEY] = histograms
    return metrics


def summarize(df: pd.DataFrame) -> pd.Series:
    """Median across samples for the headline consensus/duplex metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Per-sample table from :func:`build_metrics_table`.

    Returns
    -------
    pd.Series
        Median of the key metrics (family sizes, coverages, on-target rate, dup %).
    """
    cols = [
        "PCT_duplicates",
        "Mean_cvg",
        "on_target_rate",
        "target_mean_cvg",
        f"{duplex_metrics.DUPLEX}_avg_family_size",
        f"{duplex_metrics.SIMPLEX}_avg_family_size",
        f"{duplex_metrics.DUPLEX}_coverage",
        f"{duplex_metrics.SIMPLEX}_coverage",
    ]
    present = [c for c in cols if c in df.columns]
    return df[present].median(numeric_only=True)


# --------------------------------------------------------------------------- #
# HTML report assembly
# --------------------------------------------------------------------------- #
def _clip_histogram(hist: dict, quantile: float = 0.99) -> tuple[list[int], list[float], int]:
    """Histogram bins up to the ``quantile`` of the non-zero values; the tail is summed into the last bin.

    Zero (e.g. uncovered bases of a depth histogram) is kept as a bin but left out of the quantile, so a mostly
    uncovered region does not fold every covered base into one bar. Returns ``(x, counts, cap)``; ``cap`` is the
    last bin (shown as "cap+").
    """
    items = sorted((int(k), v) for k, v in hist.items() if v)
    if not items:
        return [], [], 0
    positive = [(k, v) for k, v in items if k > 0]
    total = sum(v for _, v in positive)
    cum, cap = 0, items[-1][0]
    for k, v in positive:
        cum += v
        if cum >= quantile * total:
            cap = k
            break
    x = [k for k, _ in items if k < cap] + [cap]
    counts = [v for k, v in items if k < cap] + [sum(v for k, v in items if k >= cap)]
    return x, counts, cap


def _bin_width(span: int, n_bins: int) -> int:
    """Smallest 1/2/5 x 10^k width that covers ``span`` in at most ``n_bins`` bins."""
    width = 1
    while True:
        for step in (1, 2, 5):
            if span / (width * step) <= n_bins:
                return width * step
        width *= 10


def build_histogram_figure(  # noqa: PLR0913
    hists: dict, title: str, xaxis: str, yaxis: str, *, percent: bool = False, n_bins: int | None = None
) -> go.Figure:
    """Simplex vs duplex histogram (category -> {value: count}); the top 1% tail is folded into the last bin.

    With ``n_bins``, values are grouped into at most that many equal-width bins (shared by both classes).
    """
    clipped = {c: _clip_histogram(hists.get(c) or {}) for c in (duplex_metrics.SIMPLEX, duplex_metrics.DUPLEX)}
    caps = [cap for x, _, cap in clipped.values() if x]
    width = _bin_width(max(caps), n_bins) if n_bins and caps else 1
    fig = go.Figure()
    for category, (x, counts, _cap) in clipped.items():
        if not x:
            continue
        binned: dict[int, float] = defaultdict(float)
        for value, count in zip(x, counts, strict=True):
            binned[value // width * width] += count
        starts = sorted(binned)
        total = sum(counts)
        y = [100 * binned[s] / total if percent else binned[s] for s in starts]
        # the last bar holds the folded tail: an open range
        labels = [f"{s}-{s + width - 1}" if width > 1 else str(s) for s in starts[:-1]] + [f"{starts[-1]}+"]
        fig.add_bar(
            x=[s + (width - 1) / 2 for s in starts],
            y=y,
            width=width,
            customdata=labels,
            hovertemplate="%{customdata}: %{y:,.4g}<extra>" + _CATEGORY_LABEL[category] + "</extra>",
            name=_CATEGORY_LABEL[category],
            marker_color=_CATEGORY_COLOR[category],
            opacity=0.75,
        )
    if caps:
        title += f" (last bars include the top 1%: {' / '.join(f'{c}+' for c in caps)})"
    fig.update_layout(
        title=title,
        xaxis_title=xaxis,
        yaxis_title=yaxis,
        barmode="overlay",
        bargap=0.05,
        height=400,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 1, "xanchor": "right"},
    )
    return fig


def _consensus_metrics_table(df: pd.DataFrame) -> pd.DataFrame | None:
    """Extract the ``consensus_*`` columns into a samples-as-rows table.

    Returns ``None`` when no consensus stdout log was provided for any sample.
    """
    cols = [c for c in df.columns if c.startswith("consensus_")]
    if not cols:
        return None
    out = df[["sample", *cols]].copy()
    out.columns = ["sample", *[c.removeprefix("consensus_") for c in cols]]
    return out


_SCIENTIFIC_NOTATION_THRESHOLD = 1e6


def _fmt(value: object) -> str:
    """Format a scalar for the HTML table."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    if isinstance(value, float):
        if abs(value) >= _SCIENTIFIC_NOTATION_THRESHOLD:
            return f"{value:.3e}"
        if 0 < abs(value) < 1:
            return f"{value:.3f}"
        return f"{value:.2f}"
    return html.escape(str(value))


def _build_table_html(df: pd.DataFrame, title: str) -> str:
    """Render a DataFrame as a styled, vertical HTML table.

    Metric names run down the first column and each sample is its own value
    column (the frame is transposed on its ``sample`` column). A frame without a
    ``sample`` column (e.g. the summary metric/value table) is already vertical
    and is rendered as-is.
    """
    if "sample" in df.columns:
        table = df.set_index("sample").T
        table.index.name = "metric"
        col_headers = list(table.columns)
        row_labels = list(table.index)
        value_rows = [list(table.loc[label]) for label in row_labels]
        header = "<th style='padding:6px 10px;text-align:left'>metric</th>" + "".join(
            f"<th style='padding:6px 10px;text-align:left'>{html.escape(str(c))}</th>" for c in col_headers
        )
    else:
        # Already-vertical frame (e.g. metric / median): first column is the label.
        row_labels = list(df.iloc[:, 0])
        value_rows = [list(row) for row in df.iloc[:, 1:].to_numpy()]
        header = "".join(f"<th style='padding:6px 10px;text-align:left'>{html.escape(str(c))}</th>" for c in df.columns)

    rows = ""
    for label, values in zip(row_labels, value_rows, strict=True):
        cells = "".join(f"<td style='padding:6px 10px;border-top:1px solid #eee'>{_fmt(v)}</td>" for v in values)
        rows += (
            f"<tr><th style='padding:6px 10px;text-align:left;border-top:1px solid #eee;"
            f"background:#fafafa'>{html.escape(_METRIC_LABELS.get(str(label), str(label)))}</th>{cells}</tr>"
        )
    return (
        f"<h2 style='font-size:22px;color:#000000'>{html.escape(title)}</h2>"
        "<table style='border-collapse:collapse;font-size:13px;margin-bottom:24px'>"
        f"<thead style='background:#f3f3f3'><tr>{header}</tr></thead><tbody>{rows}</tbody></table>"
    )


def _sources_note(error_section: int | None) -> str:
    masked = f"the masked rates of section {error_section}" if error_section else "germline-masked rates"
    return (
        "<div class='note'><b>Counting unit: reads</b> (raw or consensus; a read pair = 2 reads). "
        "<b>Sources.</b> Sorter metrics (PF_Barcode_reads, Mismatch_Rate, Indel_Rate, "
        "PCT_duplicates, coverage) cover <b>every read of the file</b>, all contigs, without a germline mask - so "
        f"their error rates are higher than {masked}. The duplex columns come from a scan of the consensus CRAM over "
        "the scanned regions (duplex_scan_bp): reads are grouped into <b>molecules</b> by their <code>CS</code> tag; "
        "a molecule is counted once when any of its reads overlaps a region. A molecule is <b>duplex</b> when it has "
        "consensus reads on both strands (a read with both <code>nf:i</code> and <code>nr:i</code> &gt; 0, or marked "
        "<code>dx:i:1</code>), <b>simplex</b> when all its consensus reads are from one strand, "
        "<b>passed_through</b> when it has only raw reads passed through without a consensus (no <code>rn</code> "
        "tag; the tool writes passed-through reads to the singletons BAM, so these are only the ones the pipeline "
        "adds back, e.g. duplex singletons; the consensus-tool <i>unhandled</i> counter has them all). "
        "<b>Family size</b> = raw reads of the molecule = the sum of <code>nf + nr</code> over all its "
        "consensus reads (+1 per passed-through read); <i>_n_reads</i> counts all reads of the counted molecules, "
        "<i>_coverage</i> their aligned bases inside the regions per region base, and <i>_mean_depth</i> / "
        "<i>_median_depth</i> the number of molecules covering a region base (a molecule counts once per base, "
        "however many of its reads cover it). The consensus-tool counters come from its stdout log for the whole "
        "run: the tool builds one consensus per strand, so <i>duplex_consensus</i> is always 0 - duplex molecules "
        "are found afterwards (<code>dx</code>).</div>"
    )


def _num(value: object, fmt: str, suffix: str = "") -> str:
    return "-" if value is None or pd.isna(value) else format(value, fmt) + suffix


def _consensus_reads(r: pd.Series) -> float | None:
    """Consensus reads written by the tool: per-strand + duplex consensus (older versions), else merged sets."""
    parts = [r.get(f"consensus_{k}") for k in ("single_strand_consensus", "duplex_consensus")]
    parts = [p for p in parts if p is not None and not pd.isna(p)]
    if parts:
        return sum(parts)
    merged = r.get("consensus_dup_sets_merged")
    return None if merged is None or pd.isna(merged) else merged


def _ratio(num: object, den: object) -> float | None:
    if num is None or den is None or pd.isna(num) or pd.isna(den) or not den:
        return None
    return num / den


def _run_summary_html(df: pd.DataFrame) -> str:
    """KPIs, family-size and molecule-depth histograms of every sample with a duplex scan."""
    histograms = df.attrs.get(_HISTOGRAMS_KEY, {})
    dup, sim, pt = duplex_metrics.DUPLEX, duplex_metrics.SIMPLEX, duplex_metrics.PASSED_THROUGH
    blocks = []
    scanned = df[df[f"{dup}_n_molecules"].notna()] if f"{dup}_n_molecules" in df.columns else df.iloc[:0]
    for _, r in scanned.iterrows():
        molecules = sum(r.get(f"{c}_n_molecules") or 0 for c in (dup, sim, pt))
        has_log = not pd.isna(r.get("consensus_total_reads", np.nan))
        fused = r.get("consensus_dup_set_members") if has_log else None
        consensus_reads = _consensus_reads(r) if has_log else None
        if consensus_reads is None:
            consensus_reads = r.get("PF_Barcode_reads")
        aligned = r.get("PCT_PF_Reads_aligned")
        scan_bp = r.get("duplex_scan_bp")
        region_mb = (
            "-"
            if scan_bp is None or pd.isna(scan_bp)
            else np.format_float_positional(scan_bp / 1e6, precision=3, fractional=False, trim="-")
        )
        reads_kpis = [
            consensus_qc.kpi(_num(r.get("consensus_total_reads") if has_log else None, ",.0f"), "total raw reads"),
            consensus_qc.kpi(_num(fused, ",.0f"), "raw reads fused into consensus reads"),
            consensus_qc.kpi(
                _num(r.get("consensus_unhandled") if has_log else None, ",.0f"),
                "raw reads passed through unfused (to the singletons BAM)",
            ),
            consensus_qc.kpi(_num(consensus_reads, ",.0f"), "consensus reads"),
            consensus_qc.kpi(_num(_ratio(fused, consensus_reads), ".1f"), "raw reads per consensus read"),
            consensus_qc.kpi(_num(aligned, ".2f", "%"), "consensus reads aligned"),
        ]
        molecule_kpis = [
            consensus_qc.kpi(region_mb, "analysis regions (Mbp)"),
            consensus_qc.kpi(f"{molecules:,.0f}", "molecules (CS families)"),
            consensus_qc.kpi(
                f"{100 * r[f'{dup}_n_molecules'] / molecules:.1f}%" if molecules else "-",
                "duplex rate (duplex / molecules)",
            ),
            consensus_qc.kpi(
                _num(_ratio(r.get(f"{sim}_n_reads"), r.get(f"{sim}_n_molecules")), ".1f")
                + " / "
                + _num(_ratio(r.get(f"{dup}_n_reads"), r.get(f"{dup}_n_molecules")), ".1f"),
                "consensus reads per molecule - simplex / duplex",
            ),
            consensus_qc.kpi(
                _num(r.get(f"{sim}_avg_family_size"), ".1f"), "family size - simplex (raw reads per molecule)"
            ),
            consensus_qc.kpi(
                _num(r.get(f"{dup}_avg_family_size"), ".1f"), "family size - duplex (raw reads per molecule)"
            ),
            consensus_qc.kpi(_num(r.get(f"{dup}_mean_depth"), ",.1f", "x"), "duplex depth (molecules per base)"),
            consensus_qc.kpi(_num(r.get(f"{sim}_mean_depth"), ",.1f", "x"), "simplex depth (molecules per base)"),
        ]
        block = []
        if len(scanned) > 1:
            block.append(f"<h3>{html.escape(str(r['sample']))}</h3>")
        block.append("<h4>Reads (whole run, consensus tool log)</h4>")
        block.append('<div class="kpis">' + "".join(reads_kpis) + "</div>")
        block.append("<h4>Molecules (consensus CRAM over the analysis regions)</h4>")
        block.append('<div class="kpis">' + "".join(molecule_kpis) + "</div>")
        hists = histograms.get(r["sample"])
        if hists:
            block.append(
                consensus_qc.fig_html(
                    build_histogram_figure(
                        hists["family_size"],
                        "Family size (raw reads of the molecule)",
                        "family size (sum of nf + nr over the CS family)",
                        "molecules",
                    )
                )
            )
        # a read-capped scan has no depth distribution
        if hists and any(hists.get("depth", {}).values()):
            block.append(
                consensus_qc.fig_html(
                    build_histogram_figure(
                        hists["depth"],
                        "Molecule depth over the scanned regions",
                        "depth (molecules covering the base)",
                        "% of region bases",
                        percent=True,
                        n_bins=40,
                    )
                )
            )
        blocks.append("\n".join(block))
    if not blocks:
        return '<div class="note">No sample has a consensus CRAM: no duplex scan to summarise.</div>'
    note = (
        '<div class="note"><b>Counting unit: reads</b> (raw or consensus; a read pair = 2 reads, R1 and R2). '
        "<b>Reads</b>: total raw reads = raw reads fused + raw reads passed through unfused (written to the "
        "singletons BAM, not the consensus CRAM); raw reads fused = consensus reads &times; raw reads per consensus "
        "read (the <code>nf + nr</code> of a consensus read). "
        "<b>Molecules</b> are grouped by their <code>CS</code> tag over the analysis regions; a molecule has a "
        "forward and a reverse consensus read per strand, so 2 consensus reads when simplex and 4 when duplex. "
        "<b>Family size</b> = raw reads of the molecule = consensus reads per molecule &times; raw reads per "
        "consensus read (the sum of <code>nf + nr</code> over its consensus reads). "
        "<b>Depth</b> = molecules of the class covering a region base, each molecule counted once per base.</div>"
    )
    return note + "\n".join(blocks)


def _assemble_html(
    title: str,
    summary_html: str,
    tables_html: list[str],
    qc_parts: list[str] | None = None,
    subtitle: str = "",
) -> str:
    """Assemble the self-contained HTML report.

    Section 1 is the run summary (KPIs and histograms). With the read-level QC sections of
    :mod:`ugbio_consensus.consensus_qc` they follow as 2-5 (representations, error rates, mates,
    duplex), then the per-sample tables (6) and the errors not in the raw reads (7); without them
    the tables are section 2.
    """
    tables_num = 6 if qc_parts else 2
    tables = [
        f'<section id="s{tables_num}"><h2>{tables_num}. Per-sample metrics and consensus tool performance</h2>',
        _sources_note(_QC_NUMBERS[1] if qc_parts else None),
        *tables_html,
        "</section>",
    ]
    sections = ['<section id="s1"><h2>1. Run summary</h2>' + summary_html + "</section>"]
    nav = [("s1", "1. Run summary")]
    if qc_parts:
        qc_nav = consensus_qc.qc_nav(_QC_NUMBERS)
        sections += [*qc_parts[:4], "\n".join(tables), qc_parts[4]]
        nav += [*qc_nav[:4], (f"s{tables_num}", f"{tables_num}. Per-sample metrics"), qc_nav[4]]
    else:
        sections.append("\n".join(tables))
        nav.append((f"s{tables_num}", f"{tables_num}. Per-sample metrics"))
    return consensus_qc.page_html(title, subtitle, nav, sections)


# Section numbers of the read-level QC sections in the merged report (see _assemble_html).
_QC_NUMBERS = (2, 3, 4, 5, 7)


def generate_report(
    df: pd.DataFrame,
    output_html: str,
    *,
    title: str = "Consensus Tool Report",
    include_summary: bool = True,
    qc_parts: list[str] | None = None,
    subtitle: str = "",
) -> str:
    """Build the HTML report from a per-sample metrics table.

    Parameters
    ----------
    df : pd.DataFrame
        Per-sample table from :func:`build_metrics_table` (its ``attrs`` carry the histograms).
    output_html : str
        Output HTML path.
    title : str, optional
        Report title.
    include_summary : bool, optional
        Whether to emit the "median across samples" summary table. Set ``False``
        when the rows are not comparable replicates - e.g. the RFAS
        input/singletons/consensus comparison, where a median across the three
        populations is meaningless.
    qc_parts : list[str] | None, optional
        HTML of the read-level QC sections, numbered :data:`_QC_NUMBERS`
        (:func:`ugbio_consensus.consensus_qc.qc_sections`).
    subtitle : str, optional
        HTML shown under the title (inputs, regions).

    Returns
    -------
    str
        Path to the written HTML report.
    """
    # consensus_* metrics get their own table below; drop them from the per-sample
    # table so they are not shown twice.
    per_sample_df = df[[c for c in df.columns if not c.startswith("consensus_")]]
    tables = []
    if include_summary:
        summary = summarize(df).rename("median (all samples)").to_frame().reset_index()
        summary.columns = ["metric", "median (all samples)"]
        tables.append(_build_table_html(summary, "Summary (median across samples)"))
    tables.append(_build_table_html(per_sample_df, "Per-sample metrics"))
    consensus_table = _consensus_metrics_table(df)
    if consensus_table is not None:
        tables.append(_build_table_html(consensus_table, "Consensus tool performance (from stdout log)"))
    html = _assemble_html(title, _run_summary_html(df), tables, qc_parts, subtitle)
    Path(output_html).parent.mkdir(parents=True, exist_ok=True)
    Path(output_html).write_text(html, encoding="utf-8")
    logger.info("Report written to %s", output_html)
    return output_html


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_sample_block(tokens: list[str]) -> SampleInputs:
    """Parse a ``--sample key=value ...`` block into a :class:`SampleInputs`."""
    kv = {}
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"--sample expects key=value tokens, got '{token}'")
        key, value = token.split("=", 1)
        kv[key.strip()] = value.strip()
    # `cram` is optional: it is only needed for the duplex scan, so a sample can
    # contribute alignment metrics alone (see SampleInputs.cram).
    missing = {"name", "sorter_stats_csv", "sorter_stats_json"} - kv.keys()
    if missing:
        raise ValueError(f"--sample block missing required keys: {sorted(missing)}")
    return SampleInputs(
        name=kv["name"],
        cram=kv.get("cram"),
        sorter_stats_csv=kv["sorter_stats_csv"],
        sorter_stats_json=kv["sorter_stats_json"],
        bedgraph=kv.get("bedgraph"),
        consensus_log=kv.get("consensus_log"),
        crai=kv.get("crai"),
    )


def _samples_from_args(args: Namespace) -> list[SampleInputs]:
    """Build the sample list from either the single-sample flags or --sample blocks."""
    if args.sample:
        return [_parse_sample_block(block) for block in args.sample]
    if not (args.cram and args.sorter_stats_csv and args.sorter_stats_json):
        raise SystemExit(
            "Provide either --sample blocks, or --cram/--sorter-stats-csv/--sorter-stats-json for one sample."
        )
    name = args.name or Path(args.cram).stem
    return [
        SampleInputs(
            name=name,
            cram=args.cram,
            sorter_stats_csv=args.sorter_stats_csv,
            sorter_stats_json=args.sorter_stats_json,
            bedgraph=args.bedgraph,
            consensus_log=args.consensus_log,
            crai=args.crai,
        )
    ]


def parse_args(argv: list[str]) -> Namespace:
    ap = ArgumentParser(description="ReadFuserAlignSort consensus performance & duplex HTML report (local inputs)")
    ap.add_argument("--reference", required=True, help="Reference FASTA (to decode the CRAM)")
    ap.add_argument("--output", required=True, help="Output HTML report path")
    ap.add_argument("--targets", help="Optional targets BED for on-target metrics (e.g. exome)")
    ap.add_argument(
        "--duplex-chrom",
        dest="duplex_chrom",
        default=DEFAULT_DUPLEX_CHROM,
        help=(
            f"Chromosome scanned for duplex/MI-family metrics (default {DEFAULT_DUPLEX_CHROM}; "
            f"e.g. '20' for b37). Use '{DUPLEX_CHROM_ALL}' to scan the whole CRAM (all contigs, "
            "no region limit). With --targets, restricted to its targeted intervals on this chromosome."
        ),
    )
    ap.add_argument("--max-duplex-reads", type=int, help="Cap reads scanned per sample for duplex metrics")
    ap.add_argument("--title", default="Consensus Tool Report", help="Report title")
    ap.add_argument("--work-dir", help="Scratch dir (default: alongside --output)")
    ap.add_argument(
        "--no-summary",
        dest="summary",
        action="store_false",
        help=(
            "Omit the 'median across samples' summary table. Use when the samples are not "
            "comparable replicates, e.g. comparing a run's input / singletons / consensus CRAMs."
        ),
    )

    # Single-sample flags
    ap.add_argument("--name", help="Sample name (single-sample mode; default: CRAM stem)")
    ap.add_argument("--cram", help="Consensus CRAM (single-sample mode)")
    ap.add_argument("--sorter-stats-csv", dest="sorter_stats_csv", help="Sorter stats CSV (single-sample mode)")
    ap.add_argument("--sorter-stats-json", dest="sorter_stats_json", help="Sorter stats JSON (single-sample mode)")
    ap.add_argument("--bedgraph", help="Coverage bedGraph, MAPQ>=0 (single-sample mode)")
    ap.add_argument("--consensus-log", dest="consensus_log", help="Consensus tool stdout log (single-sample mode)")
    ap.add_argument("--crai", help="Explicit .crai index (single-sample mode)")

    # Multi-sample: repeatable key=value block
    ap.add_argument(
        "--sample",
        nargs="+",
        action="append",
        metavar="key=value",
        help=(
            "Repeatable sample block: name= sorter_stats_csv= sorter_stats_json= "
            "[cram=] [bedgraph=] [consensus_log=] [crai=]. Omit cram= to report alignment "
            "metrics only, skipping the duplex scan (for CRAMs without consensus tags)."
        ),
    )

    qc = ap.add_argument_group(
        "read-level QC (sections 1-5; on with --raw)",
        "Run on the sample with a CRAM (the last one, if several). --targets also restricts the hmer calibration. "
        "Default regions: the --targets intervals on --duplex-chrom (all targets if none / 'all'), else "
        "<duplex-chrom>:30000001-31000000 (chr20 / 20 for 'all').",
    )
    consensus_qc.add_qc_arguments(qc, standalone=False)
    return ap.parse_args(argv)


def _default_qc_regions(args: Namespace) -> tuple[list[str], list[str] | None]:
    """QC regions and contig filter: the targets on --duplex-chrom (as the duplex scan), else a 1 Mb window."""
    if args.regions:
        return args.regions, args.contigs
    if args.targets:
        if args.contigs or args.duplex_chrom == DUPLEX_CHROM_ALL:
            return [args.targets], args.contigs
        if bed_intervals_on_chrom(args.targets, args.duplex_chrom):
            return [args.targets], [args.duplex_chrom]
        return [args.targets], None
    chrom = args.duplex_chrom
    if chrom == DUPLEX_CHROM_ALL:
        with pysam.FastaFile(args.reference) as fasta:
            names = fasta.references
        chrom = next((c for c in ("chr20", "20") if c in names), names[0])
    return [f"{chrom}:30000001-31000000"], None


def run_qc(args: Namespace, samples: list[SampleInputs]) -> tuple[list[str], dict, str]:
    """Read-level QC of the consensus sample: (HTML sections, JSON summary, subtitle HTML)."""
    sample = [s for s in samples if s.cram][-1]
    qc_args = Namespace(**vars(args))
    qc_args.consensus, qc_args.consensus_index = sample.cram, sample.crai
    qc_args.sample = sample.name
    qc_args.regions, qc_args.contigs = _default_qc_regions(args)
    # the targets restrict the hmer calibration only with a truth set, as in consensus_qc
    qc_args.targets = args.targets if args.truth_vcf else None
    an = consensus_qc.run_analysis(qc_args)
    parts, summary = consensus_qc.qc_sections(an, qc_args, _QC_NUMBERS)
    summary["sample"] = sample.name
    summary["region_list"] = qc_args.regions
    subtitle = (
        f"QC sections 1-5: {html.escape(sample.name)} &nbsp;|&nbsp; regions: "
        f"{html.escape(consensus_qc.regions_label(qc_args.regions))} &nbsp;|&nbsp; raw: {html.escape(args.raw)}"
    )
    return parts, summary, subtitle


def run(argv: list[str]) -> pd.DataFrame:
    args = parse_args(argv[1:])
    samples = _samples_from_args(args)
    # the report writes <output stem>.json, which must not replace an input (checked before the slow scan)
    json_path = os.path.splitext(args.output)[0] + ".json"
    if os.path.realpath(json_path) in {os.path.realpath(s.sorter_stats_json) for s in samples if s.sorter_stats_json}:
        raise SystemExit(f"--output {args.output} would overwrite the input {json_path}; choose another output name")
    logger.info("Analyzing %d sample(s)", len(samples))

    work_dir = args.work_dir or os.path.join(os.path.dirname(os.path.abspath(args.output)), "consensus_report_work")
    os.makedirs(work_dir, exist_ok=True)

    metrics = build_metrics_table(
        samples,
        args.reference,
        work_dir=work_dir,
        targets_bed=args.targets,
        duplex_chrom=args.duplex_chrom,
        max_duplex_reads=args.max_duplex_reads,
        pair_orientation_tag=args.pair_orientation_tag,
    )

    # Write the per-sample table as a sidecar CSV, plus the manifest, for provenance.
    # The output's parent may not exist yet when --work-dir points elsewhere.
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    csv_path = os.path.splitext(args.output)[0] + "_per_sample.csv"
    metrics.to_csv(csv_path, index=False)
    pd.DataFrame([asdict(s) for s in samples]).to_csv(os.path.splitext(args.output)[0] + "_manifest.csv", index=False)

    qc_parts, qc_summary, subtitle = None, None, ""
    if args.raw:
        if not any(s.cram for s in samples):
            raise SystemExit("--raw needs a sample with a consensus CRAM")
        qc_parts, qc_summary, subtitle = run_qc(args, samples)
    consensus_qc.write_json(
        {
            "samples": metrics.to_dict(orient="records"),
            "histograms": metrics.attrs.get(_HISTOGRAMS_KEY, {}),
            "qc": qc_summary,
        },
        os.path.splitext(args.output)[0] + ".json",
    )

    generate_report(
        metrics, args.output, title=args.title, include_summary=args.summary, qc_parts=qc_parts, subtitle=subtitle
    )
    if args.summary:
        logger.info("Summary (median across %d samples):\n%s", len(metrics), summarize(metrics).to_string())
    return metrics


def main():
    run(sys.argv)


if __name__ == "__main__":
    main()
