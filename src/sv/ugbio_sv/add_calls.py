"""Add the calls of a second converted SV VCF (e.g. the assembly-free svassembly --sv-direct calls, linked and converted
like the main calls) where the main VCF has no call.

A call of ``--calls`` is added when it passes (FILTER PASS), has QUAL >= ``--min_qual``, a selector-model probability
>= ``--min_prob`` (``--model``; the default model is fitted on svassembly --sv-direct-calls of HG002 40x paired-end
whole-genome data against the T2T-Q100 truth; ``--model none``: QUAL only), its SVTYPE is one of
``--types`` and no passing call of ``--input_vcf`` (any call with ``--any_filter``) lies within ``--distance`` bp
of it: a filtered main call at the site does not prevent the addition (the added call then stands for it). A call
of at most ``--replace_max_size`` bp with a probability >= ``--replace_min_prob`` may also replace the passing main
calls near it when every one of them is a partial call of it: of the same SVTYPE, its span within the call's span
(``--replace_slack`` bp on each side) and its size at most ``--replace_max_size_ratio`` of the call's (e.g. one piece
of a fragmented delins). The replaced calls get the filter ``replaced``. Added calls get the INFO flag ADDED_CALL.
INFO and FORMAT fields of the added calls missing from the main header are added to it; the samples of the two VCFs
must be the same.
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from importlib import resources

import pysam
from ugbio_sv.breakpoints import write_vcf

logger = logging.getLogger("sv_add_calls")

ADDED_FLAG = ("ADDED_CALL", "0", "Flag", "Call added from a second call set (no main call within the distance)")
REPLACED_FILTER = ("replaced", "A partial call of a larger call added from a second call set (ADDED_CALL)")


DEFAULT_MODEL = "default"


class Selector:
    """Gradient-boosted trees (JSON: baseline, trees of [feature, threshold, left, right, value] nodes, features) giving
    the probability that an added call is a true SV."""

    def __init__(self, path: str):
        if path == DEFAULT_MODEL:
            text = resources.files("ugbio_sv").joinpath("models/add_calls_model.json").read_text()
        else:
            with open(path) as f:
                text = f.read()
        model = json.loads(text)
        self.features: list[str] = model["features"]
        self.baseline: float = model["baseline"]
        self.trees: list[list[list[float]]] = model["trees"]

    def probability(self, rec: pysam.VariantRecord) -> float:
        x = features(rec)
        z = self.baseline
        for tree in self.trees:
            i = 0
            while tree[i][0] >= 0:
                i = int(tree[i][2]) if x[int(tree[i][0])] <= tree[i][1] else int(tree[i][3])
            z += tree[i][4]
        return 1 / (1 + math.exp(-z))


def _number(rec: pysam.VariantRecord, key: str, default: float = 0.0) -> float:
    if key not in rec.header.info or key not in rec.info:
        return default
    v = rec.info[key]
    if isinstance(v, tuple):
        v = v[0] if v else default
    return default if v is None else float(v)


def features(rec: pysam.VariantRecord) -> list[float]:
    """Selector features of a converted read-evidence call (the order of the model's ``features``)."""
    svtype = rec.info.get("SVTYPE")
    svlen = abs(_number(rec, "SVLEN"))
    vf = _number(rec, "VF")
    taf = rec.info.get("TAF") if "TAF" in rec.header.info else None
    taf = list(taf) if isinstance(taf, tuple) else ([taf] if taf is not None else [0.0])
    taf = [float(v) for v in taf] + [0.0]
    depth = _number(rec, "PDP")
    depth_good = _number(rec, "PDPQ")
    return [
        math.log1p(rec.qual or 0.0),
        math.log1p(svlen),
        float(svtype == "DEL"),
        float(svtype == "INS"),
        float(svtype == "DUP"),
        float("SGLINS" in rec.header.info and "SGLINS" in rec.info),
        math.log1p(vf),
        math.log1p(_number(rec, "REF")),
        taf[0],
        taf[1],
        _number(rec, "MQ"),
        _number(rec, "MQN"),
        math.log1p(depth),
        1 - depth_good / max(depth, 1.0),
        abs(_number(rec, "SB", 0.5) - 0.5),
        _number(rec, "IC") / max(vf, 1.0),
        _number(rec, "RP") / max(vf, 1.0),
    ]


def span(rec: pysam.VariantRecord) -> tuple[int, int]:
    """Reference span of a call: POS to END (or the deleted bases of a sequence-resolved deletion)."""
    end = rec.stop
    end_info = rec.info.get("END") if "END" in rec.header.info else None
    if end_info is not None:
        end = max(end, int(end_info))
    return rec.pos, max(rec.pos, end)


class Positions:
    """The start and end positions of calls per contig, for 'calls within d bp' queries."""

    def __init__(self, records: list[pysam.VariantRecord]):
        self.by_contig: dict[str, list[tuple[int, int]]] = defaultdict(list)  # (position, record index)
        self.spans: dict[str, list[tuple[int, int, int]]] = defaultdict(list)  # (start, end, record index)
        for index, rec in enumerate(records):
            start, end = span(rec)
            self.by_contig[rec.chrom].extend(((start, index), (end, index)))
            self.spans[rec.chrom].append((start, end, index))
        for v in self.by_contig.values():
            v.sort()

    def near(self, contig: str, start: int, end: int, distance: int) -> bool:
        return bool(self.near_indices(contig, start, end, distance))

    def near_indices(self, contig: str, start: int, end: int, distance: int) -> set[int]:
        """Indices of the records with a start or end within ``distance`` bp of [start, end], or that contain it."""
        v = self.by_contig.get(contig, [])
        out = set()
        for i in range(bisect.bisect_left(v, (start - distance, -1)), len(v)):
            if v[i][0] > end + distance:
                break
            out.add(v[i][1])
        # a call enclosing the window has no start or end in it; only a call longer than the window can enclose it
        width = end - start + 2 * distance
        out.update(
            index
            for span_start, span_end, index in self.spans.get(contig, [])
            if span_end - span_start > width and span_start < start - distance and span_end > end + distance
        )
        return out


def _size(rec: pysam.VariantRecord) -> int:
    svlen = _number(rec, "SVLEN", 0.0)
    if svlen:
        return abs(int(svlen))
    return abs(len(rec.alts[0]) - len(rec.ref)) if rec.alts and not rec.alts[0].startswith("<") else 0


def is_partial_call(part: pysam.VariantRecord, whole: pysam.VariantRecord, slack: int, max_size_ratio: float) -> bool:
    """``part`` has the SVTYPE of ``whole``, lies within its span (``slack`` bp on each side) and is at most
    ``max_size_ratio`` of its size (or of its span, when larger)."""
    if part.chrom != whole.chrom or part.info.get("SVTYPE") != whole.info.get("SVTYPE"):
        return False
    part_start, part_end = span(part)
    whole_start, whole_end = span(whole)
    if part_start < whole_start - slack or part_end > whole_end + slack:
        return False
    # a delins removes more reference bases than its net size: its pieces are compared with the bases it spans
    whole_size = max(_size(whole), whole_end - whole_start)
    return whole_size > 0 and _size(part) <= max_size_ratio * whole_size


@dataclass
class ReplaceRule:
    """When an added call replaces the passing main calls near it (all partial calls of it, see is_partial_call)."""

    min_prob: float = 0.9
    slack: int = 10
    max_size_ratio: float = 0.7
    max_size: int = 1000


def select(
    main: list[pysam.VariantRecord],
    calls: list[pysam.VariantRecord],
    min_qual: float,
    distance: int,
    types: set[str],
    *,
    any_filter: bool = False,
    selector: Selector | None = None,
    min_prob: float = 0.0,
    replace: ReplaceRule | None = None,
) -> tuple[list[pysam.VariantRecord], set[int]]:
    """The records of ``calls`` to add to ``main``, and the indices of the main records they replace (``replace``;
    None: no replacement)."""
    blocking = [i for i, r in enumerate(main) if any_filter or _passes(r)]
    positions = Positions([main[i] for i in blocking])
    out = []
    replaced: set[int] = set()
    for rec in calls:
        if not _passes(rec) or rec.qual is None or rec.qual < min_qual:
            continue
        if rec.info.get("SVTYPE") not in types:
            continue
        start, end = span(rec)
        near = [blocking[i] for i in positions.near_indices(rec.chrom, start, end, distance)]
        if near and replace is None:
            continue
        probability = selector.probability(rec) if selector is not None else 1.0
        if probability < min_prob:
            continue
        if near:
            # the passing main calls near it are partial calls of it: it replaces them (filtered calls never block)
            if (
                probability < replace.min_prob
                or _size(rec) > replace.max_size
                or not all(
                    _passes(main[i]) and is_partial_call(main[i], rec, replace.slack, replace.max_size_ratio)
                    for i in near
                )
            ):
                continue
            replaced.update(near)
        out.append(rec)
    return out, replaced


def _passes(rec: pysam.VariantRecord) -> bool:
    return list(rec.filter.keys()) in ([], ["PASS"])


def _add_missing_declarations(header: pysam.VariantHeader, calls: pysam.VariantHeader) -> None:
    for key, meta in calls.info.items():
        if key not in header.info:
            header.info.add(key, meta.number, meta.type, meta.description)
    for key, meta in calls.formats.items():
        if key not in header.formats:
            header.formats.add(key, meta.number, meta.type, meta.description)
    for key in calls.filters:
        if key not in header.filters:
            header.filters.add(key, None, None, calls.filters[key].description)
    for name, contig in calls.contigs.items():
        if name not in header.contigs:
            header.contigs.add(name, length=contig.length)


def merged_header(main: pysam.VariantHeader, calls: pysam.VariantHeader) -> pysam.VariantHeader:
    if list(main.samples) != list(calls.samples):
        raise ValueError(f"samples differ: {list(main.samples)} vs {list(calls.samples)}")
    header = main.copy()
    _add_missing_declarations(header, calls)
    if ADDED_FLAG[0] not in header.info:
        header.info.add(*ADDED_FLAG)
    if REPLACED_FILTER[0] not in header.filters:
        header.filters.add(REPLACED_FILTER[0], None, None, REPLACED_FILTER[1])
    return header


def run(args: argparse.Namespace) -> str:
    with pysam.VariantFile(args.input_vcf) as vcf:
        main_header, main = vcf.header, list(vcf)
    with pysam.VariantFile(args.calls) as vcf:
        calls_header, calls = vcf.header, list(vcf)
    header = merged_header(main_header, calls_header)
    selector = None if args.model == "none" else Selector(args.model)
    added, replaced = select(
        main,
        calls,
        args.min_qual,
        args.distance,
        set(args.types.split(",")),
        any_filter=args.any_filter,
        selector=selector,
        min_prob=args.min_prob,
        replace=None
        if args.replace_min_prob > 1
        else ReplaceRule(args.replace_min_prob, args.replace_slack, args.replace_max_size_ratio, args.replace_max_size),
    )
    out = []
    for index, rec in enumerate(main):
        rec.translate(header)
        if index in replaced:
            rec.filter.clear()
            rec.filter.add(REPLACED_FILTER[0])
        out.append(rec)
    for rec in added:
        rec.translate(header)
        rec.info["ADDED_CALL"] = True
        out.append(rec)
    path = write_vcf(args.output_vcf, header, out)
    logger.info(
        "%d of %d calls added to %d calls (%d of them replaced) in %s",
        len(added),
        len(calls),
        len(main),
        len(replaced),
        path,
    )
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="sv_add_calls", description=__doc__.split("\n\n")[0])
    p.add_argument("--input_vcf", required=True, help="Main converted SV VCF (sv_convert output)")
    p.add_argument("--calls", required=True, help="Converted SV VCF whose calls are added where the main VCF has none")
    p.add_argument("--output_vcf", required=True, help="Output VCF (.vcf.gz: bgzip-compressed, with a .tbi index)")
    p.add_argument("--min_qual", type=float, default=300, help="Minimum QUAL of an added call (default 300)")
    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Selector model JSON ('default': the packaged model; 'none': no model, QUAL only)",
    )
    p.add_argument("--min_prob", type=float, default=0.2, help="Minimum selector probability (default 0.2)")
    p.add_argument("--distance", type=int, default=500, help="No main call within this many bp (default 500)")
    p.add_argument("--types", default="DEL,INS,DUP", help="SVTYPEs that may be added (default DEL,INS,DUP)")
    p.add_argument("--any_filter", action="store_true", help="Filtered main calls also prevent an addition nearby")
    p.add_argument(
        "--replace_min_prob",
        type=float,
        default=0.9,
        help="Minimum selector probability of a call that replaces the partial main calls near it (default 0.9; "
        "above 1: never)",
    )
    p.add_argument(
        "--replace_slack", type=int, default=10, help="A replaced call lies within the call's span +- this (default 10)"
    )
    p.add_argument(
        "--replace_max_size_ratio",
        type=float,
        default=0.7,
        help="A replaced call is at most this fraction of the call's size (default 0.7)",
    )
    p.add_argument(
        "--replace_max_size", type=int, default=1000, help="Maximum size of a call that replaces others (default 1000)"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
