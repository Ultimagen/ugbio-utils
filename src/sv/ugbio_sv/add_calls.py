"""Add the calls of a second converted SV VCF (e.g. the assembly-free svassembly --sv-direct calls, linked and converted
like the main calls) where the main VCF has no call.

A call of ``--calls`` is added when it passes (FILTER PASS), has QUAL >= ``--min_qual``, a selector-model probability
>= ``--min_prob`` (``--model``; the default model is fitted on svassembly --sv-direct-calls of HG002 40x paired-end
whole-genome data against the T2T-Q100 truth; ``--model none``: QUAL only), its SVTYPE is one of
``--types`` and no passing call of ``--input_vcf`` (any call with ``--any_filter``) lies within ``--distance`` bp
of it: a filtered main call at the site does not prevent the addition (the added call then stands for it). Added
calls get the INFO flag ADDED_CALL. INFO and FORMAT fields of the added calls missing from the main header are added
to it; the samples of the two VCFs must be the same.
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import math
import sys
from collections import defaultdict
from importlib import resources

import pysam
from ugbio_sv.breakpoints import write_vcf

logger = logging.getLogger("sv_add_calls")

ADDED_FLAG = ("ADDED_CALL", "0", "Flag", "Call added from a second call set (no main call within the distance)")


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
    """The start and end positions of calls per contig, for 'any call within d bp' queries."""

    def __init__(self, records: list[pysam.VariantRecord]):
        self.by_contig: dict[str, list[int]] = defaultdict(list)
        for rec in records:
            start, end = span(rec)
            self.by_contig[rec.chrom].extend((start, end))
        for v in self.by_contig.values():
            v.sort()

    def near(self, contig: str, start: int, end: int, distance: int) -> bool:
        v = self.by_contig.get(contig, [])
        i = bisect.bisect_left(v, start - distance)
        return i < len(v) and v[i] <= end + distance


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
) -> list[pysam.VariantRecord]:
    """The records of ``calls`` to add to ``main``."""
    positions = Positions([r for r in main if any_filter or _passes(r)])
    out = []
    for rec in calls:
        if not _passes(rec) or rec.qual is None or rec.qual < min_qual:
            continue
        if rec.info.get("SVTYPE") not in types:
            continue
        start, end = span(rec)
        if positions.near(rec.chrom, start, end, distance):
            continue
        if selector is not None and selector.probability(rec) < min_prob:
            continue
        out.append(rec)
    return out


def _passes(rec: pysam.VariantRecord) -> bool:
    return list(rec.filter.keys()) in ([], ["PASS"])


def merged_header(main: pysam.VariantHeader, calls: pysam.VariantHeader) -> pysam.VariantHeader:
    if list(main.samples) != list(calls.samples):
        raise ValueError(f"samples differ: {list(main.samples)} vs {list(calls.samples)}")
    header = main.copy()
    for key, meta in calls.info.items():
        if key not in header.info:
            header.info.add(key, meta.number, meta.type, meta.description)
    for key, meta in calls.formats.items():
        if key not in header.formats:
            header.formats.add(key, meta.number, meta.type, meta.description)
    for key in calls.filters:
        if key not in header.filters:
            header.filters.add(key, None, None, calls.filters[key].description)
    if ADDED_FLAG[0] not in header.info:
        header.info.add(*ADDED_FLAG)
    return header


def run(args: argparse.Namespace) -> str:
    with pysam.VariantFile(args.input_vcf) as vcf:
        main_header, main = vcf.header, list(vcf)
    with pysam.VariantFile(args.calls) as vcf:
        calls_header, calls = vcf.header, list(vcf)
    header = merged_header(main_header, calls_header)
    selector = None if args.model == "none" else Selector(args.model)
    added = select(
        main,
        calls,
        args.min_qual,
        args.distance,
        set(args.types.split(",")),
        any_filter=args.any_filter,
        selector=selector,
        min_prob=args.min_prob,
    )
    out = []
    for rec in main:
        rec.translate(header)
        out.append(rec)
    for rec in added:
        rec.translate(header)
        rec.info["ADDED_CALL"] = True
        out.append(rec)
    path = write_vcf(args.output_vcf, header, out)
    logger.info("%d of %d calls added to %d calls in %s", len(added), len(calls), len(main), path)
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
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
