"""Text-level VCF reading and writing that reproduces R VariantAnnotation ``readVcf`` + ``writeVcf``.

sv_link and sv_convert replace R scripts whose output is read by other tools, so they must write what the R
scripts write. Records are kept as text; only the values that the R scripts change are rebuilt. On writing,
the rules of VariantAnnotation 1.58 ``writeVcf`` are applied:

- INFO keys come in the order of the header INFO lines; keys missing from the header are dropped.
- An INFO key with no value is kept only for Flag fields; a numeric value ``.`` (NA) is dropped, a String ``.`` kept.
  An empty string set by the R code (``EMPTY``) is written as ``KEY=``.
- QUAL and Float INFO values are written as R does (``300000`` -> ``3e+05``, or ``300000`` with a large
  ``scipen``, which convert_vcf_format.R sets).
- FORMAT keys: GT first, then header order; a key other than GT that is missing (``.``) in every sample is dropped
  from the record. Float FORMAT values are written with htslib ``kputd`` ``%g`` (``htslib_g``);
  other FORMAT values as read.
"""

from __future__ import annotations

import datetime
import gzip
import math
import os
import re
from dataclasses import dataclass, field

import pysam

# An empty string assigned in R is written as "KEY="; an empty value read from a file is dropped
EMPTY = "\0"
_FIELD_DEF = re.compile(r"^##(INFO|FORMAT|FILTER)=<ID=([^,>]+)(?:,Number=([^,>]+))?(?:,Type=([^,>]+))?")


def r_double(x: float, scipen: int = 0) -> str:
    """Format a double like R does when writing (15 significant digits, fixed unless scientific is shorter by
    more than ``scipen`` characters; the R option of the same name)."""
    if math.isnan(x):
        return "NA"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == 0:
        return "0"
    mantissa, exp_str = f"{x:.14e}".split("e")
    digits = mantissa.replace("-", "").replace(".", "").rstrip("0") or "0"
    nsig = len(digits)
    exp = int(exp_str)
    sign = "-" if x < 0 else ""
    sci_mantissa = digits[0] + ("." + digits[1:] if nsig > 1 else "")
    sci = f"{sign}{sci_mantissa}e{'-' if exp < 0 else '+'}{abs(exp):02d}"
    decimals = max(0, nsig - 1 - exp)
    fixed = f"{x:.{decimals}f}"
    return fixed if len(fixed) <= len(sci) + scipen else sci


def r_number(value: str, scipen: int = 0) -> str:
    """Re-format a numeric VCF value read by R as a double."""
    if value in (".", ""):
        return value
    try:
        return r_double(float(value), scipen)
    except ValueError:
        return value


@dataclass
class FieldDef:
    number: str
    type: str


@dataclass
class Header:
    lines: list[str]  # all ## lines, in order
    samples: list[str]
    info: dict[str, FieldDef] = field(default_factory=dict)
    fmt: dict[str, FieldDef] = field(default_factory=dict)
    filters: list[str] = field(default_factory=list)

    @classmethod
    def from_lines(cls, lines: list[str], chrom_line: str) -> Header:
        header = cls(lines=list(lines), samples=chrom_line.rstrip("\n").split("\t")[9:])
        header._index()
        return header

    def _index(self) -> None:
        self.info, self.fmt, self.filters = {}, {}, []
        for line in self.lines:
            m = _FIELD_DEF.match(line)
            if not m:
                continue
            kind, key, number, typ = m.groups()
            if kind == "INFO":
                self.info[key] = FieldDef(number or ".", typ or "String")
            elif kind == "FORMAT":
                self.fmt[key] = FieldDef(number or ".", typ or "String")
            else:
                self.filters.append(key)

    def add_info(self, key: str, number: str, typ: str, description: str) -> None:
        """Add an INFO definition after the last INFO line (or at the end)."""
        if key in self.info:
            return
        line = f'##INFO=<ID={key},Number={number},Type={typ},Description="{description}">'
        last = max((i for i, s in enumerate(self.lines) if s.startswith("##INFO=")), default=len(self.lines) - 1)
        self.lines.insert(last + 1, line)
        self._index()

    def add_filter(self, key: str, description: str) -> None:
        if key in self.filters:
            return
        line = f'##FILTER=<ID={key},Description="{description}">'
        last = max((i for i, s in enumerate(self.lines) if s.startswith("##FILTER=")), default=len(self.lines) - 1)
        self.lines.insert(last + 1, line)
        self._index()

    def has_info(self, key: str) -> bool:
        return key in self.info

    @property
    def contigs(self) -> list[str]:
        """Contig IDs in header order (the R seqlevels)."""
        return [m.group(1) for line in self.lines if (m := re.match(r"^##contig=<ID=([^,>]+)", line))]

    def r_lines(self, *, filter_last: bool = False, today: str | None = None) -> list[str]:  # noqa: C901
        """The ## lines in the order R ``readVcf`` + ``writeVcf`` writes them.

        - ``fileformat`` first. ``fileDate`` is today's date: right after ``fileformat`` when the input has none,
          else at its sorted place.
        - Other ``key=value`` lines sorted by key (C locale). Keys that are not alphanumeric (``bcftools_viewCommand``)
          are dropped; a repeated key gets ``.1``, ``.2`` (R ``make.unique``).
        - Then FILTER (PASS first; added when missing), then the other ``##KEY=<...>`` groups in order of first
          appearance. FORMAT lines start with GT.
        - ``filter_last``: R ``fixed(header(vcf))$FILTER <- ...`` (link_breakpoints.R) moves FILTER and ALT to the end.
        """
        today = today or datetime.date.today().strftime("%Y%m%d")
        fileformat = None
        simple: dict[str, str] = {}
        groups: dict[str, list[str]] = {"FILTER": []}
        for line in self.lines:
            m = re.match(r"^##([^=]+)=(.*)$", line)
            if not m:
                continue
            key, value = m.groups()
            if value.startswith("<"):
                groups.setdefault(key, []).append(line)
            elif key == "fileformat":
                fileformat = fileformat or line
            elif re.fullmatch(r"[A-Za-z0-9]+", key):
                unique, n = key, 0
                while unique in simple:
                    n += 1
                    unique = f"{key}.{n}"
                simple[unique] = today if key == "fileDate" else value
        out = [fileformat] if fileformat else []
        if "fileDate" not in simple:
            out.append(f"##fileDate={today}")
        out += [f"##{k}={simple[k]}" for k in sorted(simple)]
        pass_line = [s for s in groups["FILTER"] if s.startswith("##FILTER=<ID=PASS,")]
        groups["FILTER"] = (pass_line or ['##FILTER=<ID=PASS,Description="All filters passed">']) + [
            s for s in groups["FILTER"] if not s.startswith("##FILTER=<ID=PASS,")
        ]
        if "FORMAT" in groups:
            groups["FORMAT"] = sorted(groups["FORMAT"], key=lambda s: not s.startswith("##FORMAT=<ID=GT,"))
        order = list(groups)
        if filter_last:
            order = [g for g in order if g not in ("FILTER", "ALT")] + [g for g in ("FILTER", "ALT") if g in groups]
        for g in order:
            out += groups[g]
        return out


@dataclass
class Record:
    chrom: str
    pos: int
    id: str
    ref: str
    alt: str
    qual: str
    filter: str
    info: dict[str, str | None]  # ordered; None = key without value
    fmt_keys: list[str]
    samples: list[dict[str, str]]

    @classmethod
    def parse(cls, line: str) -> Record:
        cols = line.rstrip("\n").split("\t")
        info: dict[str, str | None] = {}
        if cols[7] != ".":
            for item in cols[7].split(";"):
                key, eq, value = item.partition("=")
                info[key] = value if eq else None
        fmt_keys = cols[8].split(":") if len(cols) > 8 else []  # noqa: PLR2004
        samples = []
        for col in cols[9:]:
            values = col.split(":")
            samples.append({k: (values[i] if i < len(values) else ".") for i, k in enumerate(fmt_keys)})
        return cls(cols[0], int(cols[1]), cols[2], cols[3], cols[4], cols[5], cols[6], info, fmt_keys, samples)

    # --- INFO access with R readVcf semantics ---
    def info_str(self, key: str) -> str | None:
        """First value of an INFO field, None when absent or NA."""
        value = self.info.get(key)
        if value is None or value in ("", "."):
            return None
        return value.split(",")[0]

    def info_values(self, key: str) -> list[str]:
        value = self.info.get(key)
        if value is None or value in ("", "."):
            return []
        return value.split(",")

    def info_int(self, key: str, index: int = 0) -> int | None:
        values = self.info_values(key)
        if len(values) <= index or values[index] == ".":
            return None
        return int(values[index])

    def info_float(self, key: str, index: int = 0) -> float | None:
        values = self.info_values(key)
        if len(values) <= index or values[index] == ".":
            return None
        return float(values[index])

    def info_flag(self, key: str) -> bool:
        return key in self.info

    @property
    def mate_id(self) -> str | None:
        return self.info_str("MATEID")

    def qual_value(self) -> float | None:
        return None if self.qual == "." else float(self.qual)


def _keep_info(key: str, value: str | None, header: Header) -> bool:
    definition = header.info.get(key)
    if definition is None:
        return False
    if definition.type == "Flag":
        return True
    if value == EMPTY:
        return True
    if value is None or value == "":
        return False
    if value == "." and definition.type in ("Integer", "Float"):
        return False
    return True


def _info_text(key: str, value: str | None, header: Header, scipen: int) -> str:
    definition = header.info[key]
    if definition.type == "Flag":
        return key
    if value == EMPTY:
        return f"{key}="
    if definition.type == "Float":
        value = ",".join(r_number(v, scipen) for v in value.split(","))
    return f"{key}={value}"


_KPUTD_ROUND = (
    (0.001, 5),
    (0.01, 50),
    (0.1, 500),
    (1, 5000),
    (10, 50000),
    (100, 500000),
    (1000, 5000000),
    (10000, 50000000),
    (100000, 500000000),
)


def htslib_g(d: float) -> str:
    """``ksprintf("%g", d)`` of htslib 1.18 (Rhtslib), which VariantAnnotation uses for Float FORMAT values.

    Between 0.0001 and 999999 htslib does not call printf: it truncates ``d * 1e10`` to an integer and adds half a
    unit of the 6th significant digit, so it rounds differently from C ``%g`` (0.1234565 -> 0.123457, not 0.123456).
    """
    if d == 0:
        return "-0" if math.copysign(1, d) < 0 else "0"
    sign = ""
    if d < 0:
        sign, d = "-", -d
    if not (0.0001 <= d <= 999999):  # noqa: PLR2004
        return sign + f"{d:g}"
    i = int(d * 10000000000)
    i += next((add for limit, add in _KPUTD_ROUND if d < limit), 5000000000)
    digits = str(i)
    p = len(digits)
    if p <= 10:  # noqa: PLR2004  d < 1
        s = "0." + "0" * (10 - p) + digits[:6]
        ep = len(s) - 1
    else:
        s = (digits[: p - 10] + "." + digits[p - 10 :])[:7]
        ep = 6
        if s[6:7] == ".":
            s = s[:6]
    while ep < len(s) and ep > 0 and s[ep] == "0":
        ep -= 1
    if ep < len(s):
        dot = s.rfind(".", 1, ep + 1)
        if dot > 0:
            s = s[:ep] if s[ep] == "." else s[: ep + 1]
    return sign + s


def _format_value(value: str, *, is_float: bool) -> str:
    """FORMAT values: R writes Float values with htslib ``%g`` (6 significant digits), others as read."""
    if not is_float or value == ".":
        return value
    return ",".join(v if v == "." else htslib_g(float(v)) for v in value.split(","))


def format_record(rec: Record, header: Header, info_order: list[str] | None = None, scipen: int = 0) -> str:
    """One VCF line as R writeVcf writes it. ``info_order`` overrides the header order of INFO keys."""
    order = info_order if info_order is not None else list(header.info)
    info_items = [
        _info_text(k, rec.info[k], header, scipen)
        for k in order
        if k in rec.info and _keep_info(k, rec.info[k], header)
    ]
    cols = [
        rec.chrom,
        str(rec.pos),
        rec.id,
        rec.ref,
        rec.alt,
        r_number(rec.qual, scipen),
        rec.filter,
        ";".join(info_items) if info_items else ".",
    ]
    if header.samples:
        keys = [k for k in rec.fmt_keys if k in header.fmt]
        keys = (["GT"] if "GT" in keys else []) + [k for k in header.fmt if k in keys and k != "GT"]
        keys = [k for k in keys if k == "GT" or any(s.get(k, ".") not in (".", "") for s in rec.samples)]
        if not keys:
            keys = ["GT"]
        cols.append(":".join(keys))
        floats = {k for k in keys if header.fmt[k].type == "Float"}
        cols.extend(
            ":".join(_format_value(s.get(k, ".") or ".", is_float=k in floats) for k in keys) for s in rec.samples
        )
    return "\t".join(cols)


def read_vcf(path: str) -> tuple[Header, list[Record]]:
    opener = gzip.open if path.endswith((".gz", ".bgz")) else open
    meta: list[str] = []
    records: list[Record] = []
    chrom_line = ""
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("##"):
                meta.append(line.rstrip("\n"))
            elif line.startswith("#"):
                chrom_line = line
            elif line.strip():
                records.append(Record.parse(line))
    return Header.from_lines(meta, chrom_line), records


def sort_like_r(header: Header, records: list[Record], widths: dict[int, int] | None = None) -> list[Record]:
    """R ``sort(VCF)``: by contig (header order, then unknown contigs by appearance), start, end; stable.

    The range width is the REF length, or ``widths[id(record)]`` (R keeps the ranges read from the input when
    ``ref(vcf)`` is replaced)."""
    order = {c: i for i, c in enumerate(header.contigs)}
    for rec in records:
        order.setdefault(rec.chrom, len(order))
    widths = widths or {}
    return sorted(records, key=lambda r: (order[r.chrom], r.pos, r.pos + widths.get(id(r), len(r.ref)) - 1))


def write_vcf(
    path: str,
    header: Header,
    records: list[Record],
    *,
    info_order: list[str] | None = None,
    index: bool = True,
    scipen: int = 0,
    filter_last: bool = False,
    widths: dict[int, int] | None = None,
) -> str:
    """Write the VCF text like R ``writeVcf``. Returns ``path``.

    A ``path`` ending in ``.gz`` or ``.bgz`` is bgzip-compressed; with ``index`` it also gets a ``.tbi``.
    ``filter_last``: see ``Header.r_lines``. With ``index``, records are sorted first, as R
    ``writeVcf(index=TRUE)`` does (``widths``: see ``sort_like_r``)."""
    if index:
        records = sort_like_r(header, records, widths)
    compressed = path.endswith((".gz", ".bgz"))
    plain = path + ".tmp" if compressed else path
    with open(plain, "w") as out:
        for line in header.r_lines(filter_last=filter_last):
            out.write(line + "\n")
        columns = ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"]
        out.write("\t".join(columns + (["FORMAT", *header.samples] if header.samples else [])))
        out.write("\n")
        for rec in records:
            out.write(format_record(rec, header, info_order, scipen) + "\n")
    if compressed:
        pysam.tabix_compress(plain, path, force=True)
        os.remove(plain)
        if index:
            pysam.tabix_index(path, preset="vcf", force=True)
    return path
