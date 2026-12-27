from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl

try:
    from ugbio_core.logger import logger
except ImportError:
    # Fallback to standard logging if ugbio_core is not available
    logger = logging.getLogger(__name__)
pl.enable_string_cache()
# ───────────────────────────── constants ──────────────────────────────────
# Configuration keys
KEY_FIELD = "field"
KEY_OP = "op"
KEY_TYPE = "type"
KEY_VALUE = "value"
KEY_VALUES = "values"
KEY_VALUE_FIELD = "value_field"
KEY_NAME = "name"
KEY_FILTERS = "filters"
KEY_DOWNSAMPLE = "downsample"
KEY_SIZE = "size"
KEY_METHOD = "method"
KEY_SEED = "seed"
KEY_PRESERVE_FIELD = "preserve_field"
KEY_NULL_VALUE = "null_value"
KEY_FIELDS = "fields"

# Operators
OP_IS_NULL = "is_null"
OP_IS_NOT_NULL = "is_not_null"
OP_ANY_NOT_NULL = "any_not_null"
OP_ANY_OF = "any_of"  # composite OR of sub-rules (each a standard rule dict under KEY_FILTERS)

# Filter types
TYPE_QUALITY = "quality"
TYPE_REGION = "region"
TYPE_LABEL = "label"
TYPE_MAPPING = "mapping"
TYPE_DOWNSAMPLE = "downsample"
TYPE_RAW = "raw"
TYPE_FUNNEL = "funnel"
TYPE_PASS = "pass"  # noqa: S105
TYPE_UNKNOWN = "unknown"
TYPE_UNNAMED = "unnamed"

# Annotation fields
FIELD_GNOMAD_AF = "gnomAD_AF"
FIELD_ID = "ID"
FIELD_UG_HCR = "UG_HCR"


# Downsample methods
METHOD_HEAD = "head"
METHOD_RANDOM = "random"

# Column prefixes
COL_PREFIX_FILTER = "__filter_"
COL_FILTER_FINAL = "__filter_final"
COL_ROW_NUM_FILTERED = "__row_num_filtered"
COL_FILTER_DOWNSAMPLE = "__filter_downsample"

# Statistics keys
STAT_RAW = "raw"
STAT_DOWNSAMPLE = "downsample"
STAT_PATTERN = "pattern"
STAT_COUNT = "count"
STAT_ROWS = "rows"

# Skip combination stats when there are "too many" filters
MAX_COMBINATION_FILTERS = 20  # default threshold

# CLI parsing constants
CLI_FILTER_MIN_PARTS = 4  # minimum required parts for CLI filter
CLI_DOWNSAMPLE_MIN_PARTS = 2  # method:size
CLI_DOWNSAMPLE_MAX_PARTS = 3  # method:size:seed
BETWEEN_VALUE_PARTS = 2  # min,max

# ───────────────────────────── utilities ──────────────────────────────────
_OPS = {
    "eq": lambda c, v: c == v,
    "ne": lambda c, v: c != v,
    "lt": lambda c, v: c < v,
    "le": lambda c, v: c <= v,
    "gt": lambda c, v: c > v,
    "ge": lambda c, v: c >= v,
    "in": lambda c, v: c.is_in(v),
    "not_in": lambda c, v: ~c.is_in(v),
    OP_IS_NULL: lambda c, v: c.is_null(),
    OP_IS_NOT_NULL: lambda c, v: c.is_not_null(),
}

_UNARY_OPS = {OP_IS_NULL, OP_IS_NOT_NULL, OP_ANY_NOT_NULL}
# Composite ops carry a nested KEY_FILTERS list of sub-rules instead of a scalar RHS.
_COMPOSITE_OPS = {OP_ANY_OF}


def _get_filter_name(rule: dict[str, Any]) -> str:
    """Derive a filter name from a rule, falling back to field/op if no explicit name.

    An unnamed composite (``any_of``) rule has no ``field``; its fallback name is built from its sub-rules
    (e.g. ``any_of(nf_gt|nr_gt)``) so two different unnamed composites do not collide on ``_any_of``.
    """
    if rule.get(KEY_NAME):
        return rule[KEY_NAME]
    if rule[KEY_OP] in _COMPOSITE_OPS and isinstance(rule.get(KEY_FILTERS), list):
        subs = "|".join(_get_filter_name(sub) for sub in rule[KEY_FILTERS] if isinstance(sub, dict) and KEY_OP in sub)
        return f"{rule[KEY_OP]}({subs})"
    return f"{rule.get(KEY_FIELD, '_'.join(rule.get(KEY_FIELDS, [])))}_{rule[KEY_OP]}"


def _validate_filter_op(rule: dict[str, Any], index: int) -> None:
    """Validate operator and its required value keys."""
    op = rule[KEY_OP]
    all_ops = {*_OPS, *_UNARY_OPS, *_COMPOSITE_OPS}
    if op not in all_ops:
        raise ValueError(f"Filter {index} has unsupported operator: {op}")
    # Composite ops (e.g. any_of) carry a nested filters list, and unary ops need no RHS.
    if op not in _UNARY_OPS and op not in _COMPOSITE_OPS:
        if KEY_VALUE not in rule and KEY_VALUES not in rule and KEY_VALUE_FIELD not in rule:
            raise ValueError(f"Filter {index} must have either '{KEY_VALUE}', '{KEY_VALUES}', or '{KEY_VALUE_FIELD}'")


def _validate_any_of(rule: dict[str, Any], index: int) -> None:
    """Validate an ``any_of`` composite rule and its ORed sub-rules.

    Sub-rules need ``op`` + ``field``/``fields`` (validated by ``_validate_filter_op``) but not
    their own ``type`` — the composite rule carries the ``type``.
    """
    sub_rules = rule.get(KEY_FILTERS)
    if not isinstance(sub_rules, list) or len(sub_rules) == 0:
        raise ValueError(f"Filter {index} with '{OP_ANY_OF}' op requires a non-empty '{KEY_FILTERS}' list")
    for j, sub in enumerate(sub_rules):
        if not isinstance(sub, dict):
            raise ValueError(f"Filter {index} '{OP_ANY_OF}' sub-rule {j} must be a dictionary")
        if KEY_OP not in sub:
            raise ValueError(f"Filter {index} '{OP_ANY_OF}' sub-rule {j} missing required '{KEY_OP}' key")
        if sub[KEY_OP] in _COMPOSITE_OPS:
            # Nested composite (any_of inside any_of): it has no field; validate its own sub-rules recursively.
            _validate_any_of(sub, index)
            continue
        if sub[KEY_OP] == OP_ANY_NOT_NULL:
            if not isinstance(sub.get(KEY_FIELDS), list) or len(sub[KEY_FIELDS]) == 0:
                raise ValueError(
                    f"Filter {index} '{OP_ANY_OF}' sub-rule {j} with '{OP_ANY_NOT_NULL}' op requires a non-empty "
                    f"'{KEY_FIELDS}' list"
                )
        elif KEY_FIELD not in sub:
            raise ValueError(f"Filter {index} '{OP_ANY_OF}' sub-rule {j} missing required '{KEY_FIELD}' key")
        _validate_filter_op(sub, index)


def _validate_filter(rule: dict[str, Any], index: int) -> None:
    """Validate a single filter rule."""
    if not isinstance(rule, dict):
        raise ValueError(f"Filter {index} must be a dictionary")
    if KEY_OP not in rule:
        raise ValueError(f"Filter {index} missing required '{KEY_OP}' key")
    if KEY_TYPE not in rule:
        raise ValueError(f"Filter {index} missing required '{KEY_TYPE}' key")

    valid_types = {TYPE_QUALITY, TYPE_REGION, TYPE_MAPPING, TYPE_LABEL}
    if rule[KEY_TYPE] not in valid_types:
        raise ValueError(f"Filter {index} has invalid type '{rule[KEY_TYPE]}'. Must be one of: {valid_types}")

    if rule[KEY_OP] == OP_ANY_OF:
        _validate_any_of(rule, index)
    elif rule[KEY_OP] == OP_ANY_NOT_NULL:
        if KEY_FIELDS not in rule or not isinstance(rule[KEY_FIELDS], list) or len(rule[KEY_FIELDS]) == 0:
            raise ValueError(f"Filter {index} with '{OP_ANY_NOT_NULL}' op requires a non-empty '{KEY_FIELDS}' list")
    elif KEY_FIELD not in rule:
        raise ValueError(f"Filter {index} missing required '{KEY_FIELD}' key")

    _validate_filter_op(rule, index)


def _validate_downsample(ds: dict[str, Any]) -> None:
    """Validate downsample configuration."""
    if not isinstance(ds, dict):
        raise ValueError(f"'{KEY_DOWNSAMPLE}' must be a dictionary")
    if KEY_SIZE not in ds:
        raise ValueError(f"'{KEY_DOWNSAMPLE}' must have '{KEY_SIZE}' key")
    if not isinstance(ds[KEY_SIZE], int) or ds[KEY_SIZE] <= 0:
        raise ValueError(f"'{KEY_DOWNSAMPLE}.{KEY_SIZE}' must be a positive integer")

    method = ds.get(KEY_METHOD, METHOD_RANDOM)
    if method not in {METHOD_HEAD, METHOD_RANDOM}:
        raise ValueError(f"Invalid downsample method: {method}. Must be '{METHOD_HEAD}' or '{METHOD_RANDOM}'")

    preserve_field = ds.get(KEY_PRESERVE_FIELD)
    if preserve_field is not None and not isinstance(preserve_field, str):
        raise ValueError(f"'{KEY_DOWNSAMPLE}.{KEY_PRESERVE_FIELD}' must be a string column name")


def _try_to_convert_to_number_or_boolean(value: str) -> Any:
    """Try to convert a string to a boolean, int, or float, otherwise return the original string."""
    # Handle boolean literals
    if value in {"true", "True", "TRUE"}:
        return True
    if value in {"false", "False", "FALSE"}:
        return False
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _parse_value_based_on_operation(value_str: str, op: str) -> Any:
    """Parse value string based on the operation type."""
    # Handle in/not_in
    if op in ["in", "not_in"]:
        # For list operations, split on comma
        return [_try_to_convert_to_number_or_boolean(value) for value in value_str.split(",")]
    # Handle single values
    else:
        # Try to convert to number, otherwise keep as string
        return _try_to_convert_to_number_or_boolean(value_str)


def _parse_cli_filter(filter_spec: str) -> dict[str, Any]:
    """Parse a CLI filter specification into a filter dictionary.

    Format: name=value:field=value:op=value:value=value:type=value
    or:     name=value:field=value:op=value:value_field=value:type=value
    """
    parts = filter_spec.split(":")
    if len(parts) < CLI_FILTER_MIN_PARTS:
        raise ValueError(
            f"Filter specification must have at least {CLI_FILTER_MIN_PARTS} parts separated by ':'. Got: {filter_spec}"
        )

    # Parse key=value pairs
    parsed = {}
    for part in parts:
        if "=" not in part:
            raise ValueError(f"Each part must be in key=value format. Invalid part: '{part}'")
        key, value = part.split("=", 1)
        parsed[key] = value

    # Validate required keys
    required_keys = {KEY_NAME, KEY_FIELD, KEY_OP, KEY_TYPE}
    missing_keys = required_keys - parsed.keys()
    if missing_keys:
        raise ValueError(f"Missing required keys: {missing_keys}")

    # Validate that we have either 'value' or 'value_field'
    if KEY_VALUE not in parsed and KEY_VALUE_FIELD not in parsed:
        raise ValueError(f"Must specify either '{KEY_VALUE}' or '{KEY_VALUE_FIELD}'")

    # Build the filter dictionary
    filter_dict = {
        KEY_NAME: parsed[KEY_NAME],
        KEY_FIELD: parsed[KEY_FIELD],
        KEY_OP: parsed[KEY_OP],
        KEY_TYPE: parsed[KEY_TYPE],
    }

    # Handle value or value_field
    if KEY_VALUE_FIELD in parsed:
        filter_dict[KEY_VALUE_FIELD] = parsed[KEY_VALUE_FIELD]
    else:
        filter_dict[KEY_VALUE] = _parse_value_based_on_operation(parsed[KEY_VALUE], parsed[KEY_OP])

    return filter_dict


def _parse_cli_downsample(downsample_spec: str) -> dict[str, Any]:
    """Parse a CLI downsample specification into a downsample dictionary.

    Format: method:size:seed (seed is optional for random method)
    """
    parts = downsample_spec.split(":")
    if len(parts) < CLI_DOWNSAMPLE_MIN_PARTS or len(parts) > CLI_DOWNSAMPLE_MAX_PARTS:
        raise ValueError(
            f"Downsample specification must have {CLI_DOWNSAMPLE_MIN_PARTS}-{CLI_DOWNSAMPLE_MAX_PARTS} "
            f"parts separated by ':'. Got: {downsample_spec}"
        )

    method, size_str = parts[0], parts[1]

    try:
        size = int(size_str)
    except ValueError as err:
        raise ValueError(f"Downsample size must be an integer. Got: {size_str}") from err

    downsample_config = {
        KEY_METHOD: method,
        KEY_SIZE: size,
    }

    # Add seed if provided
    if len(parts) == CLI_DOWNSAMPLE_MAX_PARTS:
        try:
            seed = int(parts[2])
            downsample_config[KEY_SEED] = seed
        except ValueError as err:
            raise ValueError(f"Downsample seed must be an integer. Got: {parts[2]}") from err

    return downsample_config


def _merge_config_and_cli(
    config_path: str | None, cli_filters: list[str] | None, cli_downsample: str | None
) -> dict[str, Any]:
    """Merge JSON config with CLI arguments to create final configuration."""
    # Start with config from file if provided
    cfg = {}
    if config_path:
        with open(config_path) as f:
            cfg = json.load(f)

    # Initialize filters list if not present
    if KEY_FILTERS not in cfg:
        cfg[KEY_FILTERS] = []

    # Add CLI filters
    if cli_filters:
        for filter_spec in cli_filters:
            filter_dict = _parse_cli_filter(filter_spec)
            cfg[KEY_FILTERS].append(filter_dict)

    # Override downsample if provided via CLI
    if cli_downsample:
        cfg[KEY_DOWNSAMPLE] = _parse_cli_downsample(cli_downsample)

    return cfg


def validate_filter_config(cfg: dict[str, Any]) -> None:
    """
    Validate the filter configuration JSON structure.

    Parameters
    ----------
    cfg : dict
        The configuration dictionary loaded from JSON

    Raises
    ------
    ValueError
        If the configuration is invalid
    """
    if KEY_FILTERS not in cfg:
        raise ValueError(f"Configuration must contain '{KEY_FILTERS}' key")

    if not isinstance(cfg[KEY_FILTERS], list):
        raise ValueError(f"'{KEY_FILTERS}' must be a list")

    for i, rule in enumerate(cfg[KEY_FILTERS]):
        _validate_filter(rule, i)

    # Validate downsample if present
    if KEY_DOWNSAMPLE in cfg:
        _validate_downsample(cfg[KEY_DOWNSAMPLE])


def _mask_for_any_of(
    rule: dict[str, Any],
    leaf_hook: Callable[[dict[str, Any], pl.Expr], pl.Expr] | None,
) -> pl.Expr:
    """OR-combine the sub-rule masks of an ``any_of`` rule (see :func:`_mask_for_rule` for ``leaf_hook``).

    Recurses so any existing op works inside the OR. fill_null(False): a row null under every sub-rule does not
    pass (matches AND-mask semantics). Sub-rules without their own ``type`` inherit the composite's.
    """
    composite_type = rule.get(KEY_TYPE)

    def _sub_mask(sub: dict[str, Any]) -> pl.Expr:
        if composite_type is not None and KEY_TYPE not in sub:
            sub = {**sub, KEY_TYPE: composite_type}
        sub_expr = _mask_for_rule(sub, leaf_hook)
        if leaf_hook is not None and sub[KEY_OP] not in _COMPOSITE_OPS:
            sub_expr = leaf_hook(sub, sub_expr)
        return sub_expr

    sub_rules = rule[KEY_FILTERS]
    expr = _sub_mask(sub_rules[0])
    for sub in sub_rules[1:]:
        expr = expr | _sub_mask(sub)
    return expr.fill_null(value=False)


def _mask_for_rule(
    rule: dict[str, Any],
    leaf_hook: Callable[[dict[str, Any], pl.Expr], pl.Expr] | None = None,
) -> pl.Expr:
    """Return a boolean expression for a single rule.

    ``leaf_hook`` (optional) is applied to the mask of every leaf rule nested inside a composite (``any_of``)
    BEFORE the leaves are combined, as ``leaf_hook(leaf_rule, leaf_mask)``. The leaf rule passed to the hook
    inherits the composite's ``type`` when it has none of its own. Callers use it for column-specific null
    handling (e.g. a missing gnomAD_AF counts as rare), which cannot be patched onto the combined mask afterwards.
    Top-level (non-composite) rules are returned unchanged; callers post-process their columns themselves.
    """
    op = rule[KEY_OP]

    if op == OP_ANY_OF:
        return _mask_for_any_of(rule, leaf_hook)

    if op == OP_ANY_NOT_NULL:
        fields = rule[KEY_FIELDS]
        expr = pl.col(fields[0]).is_not_null()
        for f in fields[1:]:
            expr = expr | pl.col(f).is_not_null()
        return expr

    field = rule[KEY_FIELD]

    if op in _UNARY_OPS:
        return _OPS[op](pl.col(field), None)

    if op not in _OPS:
        raise ValueError(f"Unsupported op: {op}")

    # Extract RHS without relying on truthiness (0, "", [] must be accepted)
    if KEY_VALUE_FIELD in rule:
        # When we compare two *columns* (value_field) and either side may be
        # Categorical/Enum, cast both to Utf8 first to avoid StringCacheMismatchError.
        lhs = pl.col(field).cast(pl.Utf8)
        rhs = pl.col(rule[KEY_VALUE_FIELD]).cast(pl.Utf8)
    elif KEY_VALUE in rule:
        lhs = pl.col(field)
        rhs = rule[KEY_VALUE]
    elif KEY_VALUES in rule:
        lhs = pl.col(field)
        rhs = rule[KEY_VALUES]
    else:  # Should never happen – config is already validated
        raise ValueError(
            f"Filter rule for field '{field}' is missing a comparison target "
            f"(expected one of '{KEY_VALUE}', '{KEY_VALUES}', or '{KEY_VALUE_FIELD}')."
        )

    return _OPS[op](lhs, rhs)


def _create_filter_columns(
    featuremap_dataframe: pl.LazyFrame,
    filters: list[dict[str, Any]],
    leaf_hook: Callable[[dict[str, Any], pl.Expr], pl.Expr] | None = None,
) -> tuple[pl.LazyFrame, list[str]]:
    """Create binary columns for each filter.

    Returns the frame and the mask column names, one per rule and in rule order (duplicate names get a
    ``__<n>`` suffix), so callers must pair rules with columns positionally. ``leaf_hook`` is forwarded to
    :func:`_mask_for_rule` (applied to leaves nested in composite rules).
    """
    filter_cols = []
    used_cols: set[str] = set()

    logger.debug(f"Creating binary columns for {len(filters)} filters")

    for i, rule in enumerate(filters):
        name = _get_filter_name(rule)
        base_col = f"{COL_PREFIX_FILTER}{name}"
        col_name = base_col
        # Two rules resolving to the same name (e.g. two unnamed rules with the same field+op) must not share
        # a mask column: the second with_columns would overwrite the first and the final AND would drop it.
        # Keep suffixing until unique: a generated suffix can itself match an explicit name (cut, cut__2, cut).
        suffix = i
        while col_name in used_cols:
            col_name = f"{base_col}__{suffix}"
            suffix += 1
        used_cols.add(col_name)
        filter_cols.append(col_name)

        mask_expr = _mask_for_rule(rule, leaf_hook)
        featuremap_dataframe = featuremap_dataframe.with_columns(mask_expr.alias(col_name))

        logger.debug(f"Created filter column: {col_name} (type: {rule.get(KEY_TYPE, 'unknown')})")

    return featuremap_dataframe, filter_cols


def _create_downsample_column(
    featuremap_dataframe: pl.LazyFrame,
    filter_cols: list[str],
    cfg: dict[str, Any],
) -> tuple[pl.LazyFrame, str | None]:
    """Create downsample column for rows passing all filters."""
    if KEY_DOWNSAMPLE not in cfg:
        return featuremap_dataframe, None

    logger.debug("Creating downsample column")

    # Create combined filter mask
    all_filters_mask = pl.all_horizontal(filter_cols)

    # Stratified keep-all: rows passing all filters whose `preserve_field` is non-null bypass
    # downsampling entirely (kept in full); the size budget applies only to the remaining rows.
    # Used to retain rare classes (e.g. hmer-indel FPs, X_IC non-null) that a uniform random
    # downsample would otherwise decimate at their pool fraction.
    preserve_field = cfg[KEY_DOWNSAMPLE].get(KEY_PRESERVE_FIELD)
    if preserve_field is not None and preserve_field in featuremap_dataframe.collect_schema().names():
        preserved_mask = all_filters_mask & pl.col(preserve_field).is_not_null()
        downsamplable_mask = all_filters_mask & pl.col(preserve_field).is_null()
        logger.debug(f"Downsample preserve_field={preserve_field}: rows with non-null value bypass downsampling")
    else:
        if preserve_field is not None:
            logger.warning(f"Downsample preserve_field '{preserve_field}' not in dataframe; ignoring stratification")
        preserved_mask = pl.lit(value=False)
        downsamplable_mask = all_filters_mask

    # Build cumulative index over the rows subject to downsampling only
    row_idx_expr = (pl.when(downsamplable_mask).then(1).otherwise(0)).cum_sum() - 1

    featuremap_dataframe = featuremap_dataframe.with_columns(
        pl.when(downsamplable_mask).then(row_idx_expr).otherwise(None).alias(COL_ROW_NUM_FILTERED)
    )

    # Create downsample mask
    size = cfg[KEY_DOWNSAMPLE][KEY_SIZE]
    method = cfg[KEY_DOWNSAMPLE].get(KEY_METHOD, METHOD_RANDOM)

    if method == METHOD_HEAD:
        downsample_expr = pl.col(COL_ROW_NUM_FILTERED) < size
        tmp_cols = [COL_ROW_NUM_FILTERED]
    else:  # METHOD_RANDOM
        seed = cfg[KEY_DOWNSAMPLE].get(KEY_SEED, 0)
        col_rand = "__rand_val"
        col_rank = "__rand_rank"

        # Assign a deterministic pseudo-random value to each row that passed all filters
        featuremap_dataframe = featuremap_dataframe.with_columns(
            pl.when(pl.col(COL_ROW_NUM_FILTERED).is_not_null())
            .then(pl.col(COL_ROW_NUM_FILTERED).hash(seed=seed))
            .otherwise(None)
            .alias(col_rand)
        ).with_columns(pl.col(col_rand).rank(method="dense").alias(col_rank))

        # Keep the first `size` rows in that random order
        downsample_expr = (pl.col(col_rank) - 1) < size
        tmp_cols = [COL_ROW_NUM_FILTERED, col_rand, col_rank]

    downsample_col = COL_FILTER_DOWNSAMPLE
    featuremap_dataframe = featuremap_dataframe.with_columns(
        pl.when(preserved_mask)
        .then(pl.lit(value=True))
        .when(downsamplable_mask)
        .then(downsample_expr)
        .otherwise(None)
        .alias(downsample_col)
    ).drop(tmp_cols)

    logger.debug(f"Created downsample column: {downsample_col}")

    return featuremap_dataframe, downsample_col


def _create_final_filter_column(
    featuremap_dataframe: pl.LazyFrame,
    filter_cols: list[str],
    downsample_col: str | None,
) -> pl.LazyFrame:
    """Create final AND column combining all filters."""
    logger.debug("Creating final filter column combining all filters")

    # For the final column, treat None in downsample as True if downsample doesn't exist
    if downsample_col:
        final_expr = pl.all_horizontal(filter_cols) & pl.col(downsample_col).fill_null(value=False)
    else:
        final_expr = pl.all_horizontal(filter_cols)

    return featuremap_dataframe.with_columns(final_expr.alias(COL_FILTER_FINAL))


def _downsample_final_count(
    featuremap_dataframe: pl.LazyFrame,
    filter_cols: list[str],
    cfg: dict[str, Any],
    filtered_count: int,
) -> int:
    """Post-downsample row count for the funnel, accounting for stratified `preserve_field`."""
    downsample_size = cfg[KEY_DOWNSAMPLE][KEY_SIZE]
    preserve_field = cfg[KEY_DOWNSAMPLE].get(KEY_PRESERVE_FIELD)
    if preserve_field is not None and preserve_field in featuremap_dataframe.collect_schema().names():
        # Preserved (non-null preserve_field) rows bypass downsampling; the size budget
        # applies only to the remaining rows.
        all_mask = pl.all_horizontal(filter_cols)
        preserved_count = (
            featuremap_dataframe.select((all_mask & pl.col(preserve_field).is_not_null()).sum()).collect().item()
        )
        downsamplable_count = filtered_count - preserved_count
        return min(downsamplable_count, downsample_size) + preserved_count
    return min(filtered_count, downsample_size)


def _calculate_statistics(
    featuremap_dataframe: pl.LazyFrame,
    filter_cols: list[str],
    downsample_col: str | None,
    filters: list[dict[str, Any]],
    total_rows: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Calculate filter statistics using binary columns."""
    logger.debug("Calculating filter statistics")

    # Per-filter stat names: the (de-duplicated) mask column name without its prefix. This equals
    # _get_filter_name(rule) unless two rules share a name, in which case the later one carries the same
    # "__<n>" suffix as its mask column, so its funnel entry and single_effect count are not merged with
    # (or labelled as) the earlier rule's.
    names = [
        col.removeprefix(COL_PREFIX_FILTER) if col.startswith(COL_PREFIX_FILTER) else _get_filter_name(rule)
        for col, rule in zip(filter_cols, filters, strict=False)
    ]

    # Funnel statistics: (name, rows, rule)
    funnel: list[tuple[str, int, dict[str, Any] | None]] = [(STAT_RAW, total_rows, None)]

    # Calculate cumulative filter effects
    cumulative_mask = pl.lit(value=True)
    for col, name, rule in zip(filter_cols, names, filters, strict=False):
        cumulative_mask = cumulative_mask & pl.col(col)
        count = featuremap_dataframe.select(cumulative_mask.sum()).collect().item()
        funnel.append((name, count, rule))

    # Add downsample to funnel if present
    if KEY_DOWNSAMPLE in cfg:
        # Get the count after all filters
        filtered_count = funnel[-1][1]
        final_count = _downsample_final_count(featuremap_dataframe, filter_cols, cfg, filtered_count)
        funnel.append((STAT_DOWNSAMPLE, final_count, None))

    # Single effect statistics
    single_effect = {}
    for col, name in zip(filter_cols, names, strict=False):
        count = featuremap_dataframe.select(pl.col(col).sum()).collect().item()
        single_effect[name] = count

    # Combination statistics
    logger.debug("Calculating combination statistics")

    if len(filter_cols) == 0:
        combos: dict[str, int] = {}
    elif len(filter_cols) > MAX_COMBINATION_FILTERS:
        logger.debug(
            "Skipping combination statistics: %d filters > %d",
            len(filter_cols),
            MAX_COMBINATION_FILTERS,
        )
        combos = {}
    else:
        combo_expr = pl.concat_str(
            [pl.when(pl.col(col)).then(pl.lit("1")).otherwise(pl.lit("0")) for col in filter_cols]
        )

        combos_df = (
            featuremap_dataframe.group_by(combo_expr.alias(STAT_PATTERN)).agg(pl.len().alias(STAT_COUNT)).collect()
        )

        # Map existing patterns to counts
        combos = {row[STAT_PATTERN]: row[STAT_COUNT] for row in combos_df.to_dicts()}

        # Ensure every possible pattern appears (even if count == 0)
        num_patterns = 1 << len(filter_cols)  # 2 ** n
        width = len(filter_cols)
        for i in range(num_patterns):
            pattern = format(i, f"0{width}b")
            combos.setdefault(pattern, 0)

    # Add filter types to the statistics
    filters_with_types = []
    for name, rows, rule in funnel:
        if rule is None and name == STAT_RAW:
            filters_with_types.append({KEY_NAME: name, STAT_ROWS: rows, KEY_TYPE: TYPE_RAW})
        elif rule is None:  # downsample
            # include method / seed from the downsample section
            ds_cfg = cfg.get(KEY_DOWNSAMPLE, {})
            entry = {
                KEY_NAME: name,
                STAT_ROWS: rows,
                KEY_TYPE: TYPE_DOWNSAMPLE,
                KEY_METHOD: ds_cfg.get(KEY_METHOD),
                KEY_SEED: ds_cfg.get(KEY_SEED),
            }
            entry = {k: v for k, v in entry.items() if v is not None}
            filters_with_types.append(entry)
        else:
            entry = {
                KEY_NAME: name,
                STAT_ROWS: rows,
                KEY_TYPE: rule.get(KEY_TYPE),
                KEY_FIELD: rule.get(KEY_FIELD),
                KEY_OP: rule.get(KEY_OP),
                KEY_VALUE: rule.get(KEY_VALUE, rule.get(KEY_VALUES)),
                KEY_VALUE_FIELD: rule.get(KEY_VALUE_FIELD),
                # multi-field / composite rules: without these the stats cannot be replayed as read filters
                KEY_FIELDS: rule.get(KEY_FIELDS),
                KEY_FILTERS: rule.get(KEY_FILTERS),
            }
            # drop keys whose value is None
            entry = {k: v for k, v in entry.items() if v is not None}
            filters_with_types.append(entry)

    return {
        KEY_FILTERS: filters_with_types,
        "single_effect": single_effect,
        "combinations": combos,
    }


def filter_parquet(
    in_path: str,
    out_path: str | None,
    out_path_full: str | None,
    cfg_path: str | None,
    stats_path: str,
    cli_filters: list[str] | None = None,
    cli_downsample: str | None = None,
) -> None:
    """
    Filter a parquet file based on configuration and generate statistics.

    This function applies a series of filters to a parquet file according to a JSON
    configuration, optionally downsamples the results, and generates comprehensive
    statistics about the filtering process.

    Parameters
    ----------
    in_path : str
        Path to the input parquet file containing the data to be filtered.

    out_path : str | None
        Path for the output parquet file containing only the rows that pass all filters.
        If downsampling is configured, the output will be downsampled to the specified size.
        If None, no filtered output file is created.

    out_path_full : str | None
        Path for the output parquet file containing all original rows plus additional
        binary columns indicating which filters each row passes/fails.
        If None, no full output file is created.

    cfg_path : str | None
        Path to the JSON configuration file that defines the filters and optional
        downsampling. If None, only CLI filters will be used. The configuration should have the following structure:
        {
            "filters": [
                {
                    "field": "column_name",
                    "op": "operator",  # eq, ne, lt, le, gt, ge, in, not_in
                    "type": "filter_type",  # quality, region, or label
                    "value": "value_to_compare",  # or "values" for list, or "value_field" for column
                    "name": "optional_filter_name"  # optional custom name
                }
            ],
            "downsample": {  # optional
                "size": 1000,  # number of rows to keep
                "method": "head" or "random",  # default: "random"
                "seed": 42  # optional, for reproducible random sampling
            }
        }

    stats_path : str
        Path for the output JSON file containing detailed statistics about the filtering
        process, including:
        - Funnel statistics showing cumulative effect of filters
        - Single effect statistics for each filter independently
        - Combination statistics showing all unique filter pass/fail patterns

    cli_filters : list[str] | None, optional
        List of CLI filter specifications in the format "name=value:field=value:op=value:value=value:type=value".
        These filters are appended to any filters specified in the config file.

    cli_downsample : str | None, optional
        CLI downsample specification in the format "method:size:seed" (seed optional).
        This overrides any downsampling specified in the config file.

    Raises
    ------
    ValueError
        If the configuration is invalid or if neither out_path nor out_path_full is specified.

    Notes
    -----
    - At least one of out_path or out_path_full must be specified.
    - All filters are applied with AND logic - a row must pass ALL filters to be included
      in the output. The order of filters in the configuration only affects the funnel
      statistics reporting, not the filtering results.
    - The statistics file provides insights into how each filter affects the data:
      * Funnel statistics show the cumulative effect of filters in the order specified
      * Single effect statistics show each filter's impact independently
      * Combination statistics show all unique pass/fail patterns across filters
    - Binary filter columns in out_path_full are prefixed with "__filter_".
    """
    logger.debug(f"Starting filter_parquet: input={in_path}")

    # Merge config from file and CLI arguments
    cfg = _merge_config_and_cli(cfg_path, cli_filters, cli_downsample)

    validate_filter_config(cfg)
    logger.debug(f"Configuration has {len(cfg[KEY_FILTERS])} filters")

    # Create lazy frame for efficient processing
    featuremap_dataframe = pl.scan_parquet(in_path)

    # Get total row count from lazy frame
    total_rows = featuremap_dataframe.select(pl.len()).collect().item()
    logger.debug(f"Total rows in input: {total_rows:,}")

    # Create filter columns
    featuremap_dataframe, filter_cols = _create_filter_columns(featuremap_dataframe, cfg[KEY_FILTERS])

    # Create downsample column if needed
    featuremap_dataframe, downsample_col = _create_downsample_column(featuremap_dataframe, filter_cols, cfg)

    # Create final filter column
    featuremap_dataframe = _create_final_filter_column(featuremap_dataframe, filter_cols, downsample_col)

    # Calculate statistics
    stats = _calculate_statistics(featuremap_dataframe, filter_cols, downsample_col, cfg[KEY_FILTERS], total_rows, cfg)

    # Write outputs
    if out_path:
        pl.Config.set_streaming_chunk_size(100_000)
        logger.debug(f"Writing filtered output to {out_path}")
        (
            featuremap_dataframe.filter(pl.col(COL_FILTER_FINAL))
            .select(pl.exclude(f"^{COL_PREFIX_FILTER}.*$"))
            .sink_parquet(out_path, row_group_size=100_000)
        )

        # Get row count for logging
        written_rows = pl.scan_parquet(out_path).select(pl.len()).collect().item()
        logger.debug(f"Wrote filtered data: {written_rows:,} rows ({out_path})")

    if out_path_full:
        logger.debug(f"Writing full output with filter columns to {out_path_full}")
        featuremap_dataframe.sink_parquet(out_path_full)
        logger.debug(f"Wrote full data with filters to {out_path_full}")

    # Write statistics
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    logger.debug(f"Wrote statistics to {stats_path}")


def _build_cli() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Filter / down-sample featuremap Parquet")
    ap.add_argument("--in", dest="inp", required=True, help="input parquet")
    ap.add_argument("--out", help="output parquet with filtered rows (optional)")
    ap.add_argument("--out-full", help="output parquet with all rows and filter columns (optional)")
    ap.add_argument("--config", help="JSON with filters + downsample (optional)")
    ap.add_argument("--stats", required=True, help="output JSON with statistics")
    ap.add_argument(
        "--filter",
        action="append",
        dest="filters",
        help=(
            "Filter specification: name=value:field=value:op=value:value=value:type=value (can be used multiple times)"
        ),
    )
    ap.add_argument("--downsample", help="Downsample specification: method:size:seed (optional seed for random method)")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap


def main() -> None:
    args = _build_cli().parse_args()

    # Configure logging
    if args.verbose:
        logger.setLevel(logging.DEBUG)
        # Also set the handler level
        for handler in logger.handlers:
            handler.setLevel(logging.DEBUG)

    # Validate that at least one output is specified
    if not args.out and not args.out_full:
        logger.error("At least one of --out or --out-full must be specified")
        raise ValueError("No output file specified")

    # Validate that either config file or CLI filters are provided
    if not args.config and not args.filters:
        logger.error("Either --config or --filter must be specified")
        raise ValueError("No filters specified")

    filter_parquet(args.inp, args.out, args.out_full, args.config, args.stats, args.filters, args.downsample)


if __name__ == "__main__":
    # Minimal logging configuration so that messages appear when executed directly
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()


# -------------- internal helper -------------------------------------------
def _validate_stats_dict(data: dict, where: str) -> None:  # noqa C901
    """Raise ValueError if *data* is not a well-formed filtering-stats dict."""
    # ---------- basic keys -------------------------------------------------
    required_keys = {"filters", "single_effect", "combinations"}
    if missing := required_keys - data.keys():
        raise ValueError(f"stats JSON{where}: missing key(s): {sorted(missing)}")

    # ---------- filters ----------------------------------------------------
    filters = data["filters"]
    if not isinstance(filters, list) or not filters:
        raise ValueError(f"stats JSON{where}: 'filters' must be a non-empty list")

    for idx, f in enumerate(filters):
        if not isinstance(f, dict):
            raise ValueError(f"stats JSON{where}: filters[{idx}] is not an object")
        if {"name", "rows"} - f.keys():
            raise ValueError(f"stats JSON{where}: filters[{idx}] missing 'name' or 'rows'")
        if not isinstance(f["rows"], int) or f["rows"] < 0:
            raise ValueError(f"stats JSON{where}: filters[{idx}]['rows'] must be a non-negative integer")

    if filters[0]["name"] != "raw":
        raise ValueError(f"stats JSON{where}: first filter must have name 'raw'")

    # ---------- single_effect ---------------------------------------------
    se = data["single_effect"]
    if not isinstance(se, dict):
        raise ValueError(f"stats JSON{where}: 'single_effect' must be an object")
    if not all(isinstance(v, int) and v >= 0 for v in se.values()):
        raise ValueError(f"stats JSON{where}: all 'single_effect' values must be non-negative integers")

    # ---------- combinations ----------------------------------------------
    if (
        "combinations" in data
        and isinstance(combos := data["combinations"], dict)
        and not all(isinstance(v, int) and v >= 0 for v in combos.values())
    ):
        raise ValueError(f"stats JSON{where}: all 'combinations' values must be non-negative integers")


# -------------- public loader ---------------------------------------------
def read_filtering_stats_json(path: str | Path) -> dict:
    """
    Read a statistics JSON written by `filter_parquet --stats`.

    The file is validated; any structural problem raises ValueError.
    On success the parsed dictionary is returned.
    """
    p = Path(path)
    with p.open(encoding="utf-8") as fh:
        data = json.load(fh)

    _validate_stats_dict(data, where=f" ({p})")
    return data
