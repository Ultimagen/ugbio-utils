//! Read-filter engine with the semantics of `featuremap_to_dataframe._apply_read_filters` (polars expressions
//! built by `filter_dataframe._create_filter_columns` / `_mask_for_rule`, null handling by
//! `_region_null_handled_mask`, final AND by `_create_final_filter_column`, rows kept iff the AND is True).
//!
//! Comparison semantics follow polars (verified against polars 2.1, see the Python test-suite):
//! * Int64 column vs int / float / bool literal: numeric (bool = 0/1; float literal compares as f64).
//! * Float64 column: numeric; NaN sorts above everything and NaN != any literal (total order).
//! * String column vs str: byte-wise; vs bool: compared with the strings "true" / "false".
//! * Enum column vs str: eq/ne by category (an unknown category is simply unequal); lt/le/gt/ge by category
//!   order ("" is the last category) and an unknown category is an error.
//! * Null literal -> null; null column values -> null (Kleene logic), so a null rule result drops the row.
//! * is_in: list element type must match the column (Int list for Int64, a list whose first non-null element is
//!   a float for Float64, str list for String / Enum); nulls in the list never match; empty / all-null lists match
//!   nothing.
//! * value_field: both sides cast to String (Int64 -> decimal, Enum -> category) and compared byte-wise.
//!
//! Combinations polars rejects (or that would need polars' float->string formatting) are errors here too.
use anyhow::{anyhow, bail, Result};
use serde_json::Value;

use crate::extract::{Cell, Extractor};
use crate::header::{Col, Kind};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Op {
    fn parse(s: &str) -> Option<Op> {
        Some(match s {
            "eq" => Op::Eq,
            "ne" => Op::Ne,
            "lt" => Op::Lt,
            "le" => Op::Le,
            "gt" => Op::Gt,
            "ge" => Op::Ge,
            _ => return None,
        })
    }

    #[inline]
    fn on_ord(self, o: std::cmp::Ordering) -> bool {
        use std::cmp::Ordering::*;
        match self {
            Op::Eq => o == Equal,
            Op::Ne => o != Equal,
            Op::Lt => o == Less,
            Op::Le => o != Greater,
            Op::Gt => o == Greater,
            Op::Ge => o != Less,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Node {
    Const(Option<bool>),
    IntCmp { col: usize, op: Op, rhs: i64 },
    IntFCmp { col: usize, op: Op, rhs: f64 },
    FloatCmp { col: usize, op: Op, rhs: f64 },
    StrCmp { col: usize, op: Op, rhs: Vec<u8> },
    EnumCmp { col: usize, op: Op, rhs: u32 },
    /// eq/ne against a category the Enum does not have: a constant (Enum values are never null)
    EnumMiss { value: bool },
    IntIn { col: usize, set: Vec<i64>, neg: bool },
    FloatIn { col: usize, set: Vec<f64>, neg: bool },
    StrIn { col: usize, set: Vec<Vec<u8>>, neg: bool },
    EnumIn { col: usize, member: Vec<bool>, neg: bool },
    /// is_in an empty / all-null list: false for non-null rows, null for null rows (negated: true / null)
    NoneIn { col: usize, neg: bool },
    IsNull { col: usize, neg: bool },
    AnyNotNull { cols: Vec<usize> },
    /// value_field: cast both to String and compare
    ColCmp { a: usize, b: usize, op: Op },
    /// any_of: Kleene OR of the sub-masks, then fill_null(False)
    AnyOf(Vec<Node>),
    /// `mask | col.is_null()` (gnomAD_AF / ID null handling)
    OrIsNull(Box<Node>, usize),
    /// `mask & col.is_not_null()` (UG_HCR null handling)
    AndIsNotNull(Box<Node>, usize),
}

const KEY_FIELD: &str = "field";
const KEY_FIELDS: &str = "fields";
const KEY_OP: &str = "op";
const KEY_TYPE: &str = "type";
const KEY_VALUE: &str = "value";
const KEY_VALUES: &str = "values";
const KEY_VALUE_FIELD: &str = "value_field";
const KEY_FILTERS: &str = "filters";

const BINARY_OPS: &[&str] = &["eq", "ne", "lt", "le", "gt", "ge", "in", "not_in"];
const UNARY_OPS: &[&str] = &["is_null", "is_not_null", "any_not_null"];

/// The compiled filter: one node per (non raw/downsample) rule; a row is kept iff every node is True.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    pub rules: Vec<Node>,
    /// rule indices that only reference non-list columns (evaluated once per record)
    pub record_rules: Vec<usize>,
    pub row_rules: Vec<usize>,
    /// columns referenced by any rule
    pub cols: Vec<usize>,
}

/// `_load_read_filters` + `_prepare_filter_config`: the rules to apply (raw/downsample removed), validated.
pub fn load_rules(json_text: &str, key: Option<&str>) -> Result<Vec<Value>> {
    let data: Value = serde_json::from_str(json_text).map_err(|e| anyhow!("failed to parse the read filters JSON: {e}"))?;
    let sel = match key {
        Some(k) => data.get(k).cloned().ok_or_else(|| anyhow!("Key '{k}' not found in filter JSON file"))?,
        None => data,
    };
    if is_falsy(&sel) {
        return Ok(Vec::new()); // `if not read_filters`: no filtering at all
    }
    let all: Vec<Value> = match &sel {
        Value::Array(a) => a.clone(),
        Value::Object(o) => match o.get(KEY_FILTERS) {
            None => Vec::new(),
            Some(Value::Array(a)) => a.clone(),
            Some(_) => bail!("'filters' must be a list"),
        },
        _ => bail!("read filters must be a list or an object with a 'filters' list"),
    };
    let rules: Vec<Value> = all
        .into_iter()
        .filter(|f| {
            let t = f.get(KEY_TYPE).and_then(Value::as_str);
            !(t == Some("raw") || t == Some("downsample"))
        })
        .collect();
    for (i, r) in rules.iter().enumerate() {
        validate_rule(r, i)?;
    }
    Ok(rules)
}

fn is_falsy(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        Value::String(s) => s.is_empty(),
        Value::Number(n) => n.as_f64() == Some(0.0),
    }
}

fn validate_op(rule: &Value, index: usize) -> Result<()> {
    let op = rule.get(KEY_OP).and_then(Value::as_str).unwrap_or("");
    if !BINARY_OPS.contains(&op) && !UNARY_OPS.contains(&op) && op != "any_of" {
        bail!("Filter {index} has unsupported operator: {op}");
    }
    if !UNARY_OPS.contains(&op) && op != "any_of" {
        let has = |k| rule.get(k).is_some();
        if !has(KEY_VALUE) && !has(KEY_VALUES) && !has(KEY_VALUE_FIELD) {
            bail!("Filter {index} must have either 'value', 'values', or 'value_field'");
        }
    }
    Ok(())
}

fn validate_any_of(rule: &Value, index: usize) -> Result<()> {
    let subs = match rule.get(KEY_FILTERS) {
        Some(Value::Array(a)) if !a.is_empty() => a,
        _ => bail!("Filter {index} with 'any_of' op requires a non-empty 'filters' list"),
    };
    for (j, sub) in subs.iter().enumerate() {
        if !sub.is_object() {
            bail!("Filter {index} 'any_of' sub-rule {j} must be a dictionary");
        }
        let op = sub.get(KEY_OP).ok_or_else(|| anyhow!("Filter {index} 'any_of' sub-rule {j} missing required 'op' key"))?;
        let op = op.as_str().unwrap_or("");
        if op == "any_of" {
            validate_any_of(sub, index)?;
            continue;
        }
        if op == "any_not_null" {
            match sub.get(KEY_FIELDS) {
                Some(Value::Array(a)) if !a.is_empty() => {}
                _ => bail!("Filter {index} 'any_of' sub-rule {j} with 'any_not_null' op requires a non-empty 'fields' list"),
            }
        } else if sub.get(KEY_FIELD).is_none() {
            bail!("Filter {index} 'any_of' sub-rule {j} missing required 'field' key");
        }
        validate_op(sub, index)?;
    }
    Ok(())
}

/// `filter_dataframe._validate_filter`
fn validate_rule(rule: &Value, index: usize) -> Result<()> {
    if !rule.is_object() {
        bail!("Filter {index} must be a dictionary");
    }
    let op = rule.get(KEY_OP).ok_or_else(|| anyhow!("Filter {index} missing required 'op' key"))?;
    let typ = rule.get(KEY_TYPE).ok_or_else(|| anyhow!("Filter {index} missing required 'type' key"))?;
    let typ = typ.as_str().unwrap_or("");
    if !["quality", "region", "mapping", "label"].contains(&typ) {
        bail!("Filter {index} has invalid type '{typ}'");
    }
    match op.as_str().unwrap_or("") {
        "any_of" => validate_any_of(rule, index)?,
        "any_not_null" => match rule.get(KEY_FIELDS) {
            Some(Value::Array(a)) if !a.is_empty() => {}
            _ => bail!("Filter {index} with 'any_not_null' op requires a non-empty 'fields' list"),
        },
        _ => {
            if rule.get(KEY_FIELD).is_none() {
                bail!("Filter {index} missing required 'field' key");
            }
        }
    }
    validate_op(rule, index)
}

struct Compiler<'a> {
    cols: &'a [Col],
    ex: &'a Extractor,
    used: Vec<usize>,
}

impl<'a> Compiler<'a> {
    fn col(&mut self, v: Option<&Value>) -> Result<usize> {
        let name = v.and_then(Value::as_str).ok_or_else(|| anyhow!("filter field must be a string: {v:?}"))?;
        let i = self
            .cols
            .iter()
            .position(|c| c.name == name)
            .ok_or_else(|| anyhow!("filter references column {name:?} which is not in the featuremap (ColumnNotFound)"))?;
        if !self.used.contains(&i) {
            self.used.push(i);
        }
        Ok(i)
    }

    /// `_region_null_handled_mask(rule, mask)`
    fn null_hook(&mut self, rule: &Value, mask: Node) -> Result<Node> {
        if rule.get(KEY_TYPE).and_then(Value::as_str) != Some("region") {
            return Ok(mask);
        }
        let field = rule.get(KEY_FIELD).and_then(Value::as_str).unwrap_or("");
        let op = rule.get(KEY_OP).and_then(Value::as_str);
        if field == "gnomAD_AF" {
            let c = self.col(Some(&Value::String("gnomAD_AF".into())))?;
            return Ok(Node::OrIsNull(Box::new(mask), c));
        }
        if field == "ID" && op == Some("eq") && rule.get(KEY_VALUE) == Some(&Value::String(".".into())) {
            let c = self.col(Some(&Value::String("ID".into())))?;
            return Ok(Node::OrIsNull(Box::new(mask), c));
        }
        if field == "UG_HCR" && op == Some("ne") {
            let c = self.col(Some(&Value::String("UG_HCR".into())))?;
            return Ok(Node::AndIsNotNull(Box::new(mask), c));
        }
        Ok(mask)
    }

    /// `_mask_for_any_of`: sub-rules inherit the composite's type; the hook is applied per leaf.
    fn any_of(&mut self, rule: &Value) -> Result<Node> {
        let ctype = rule.get(KEY_TYPE).cloned();
        let subs = rule.get(KEY_FILTERS).and_then(Value::as_array).cloned().unwrap_or_default();
        let mut nodes = Vec::new();
        for sub in subs {
            let mut sub = sub;
            if let (Some(t), Some(obj)) = (&ctype, sub.as_object_mut()) {
                if !obj.contains_key(KEY_TYPE) {
                    obj.insert(KEY_TYPE.into(), t.clone());
                }
            }
            let mut n = self.mask(&sub)?;
            if sub.get(KEY_OP).and_then(Value::as_str) != Some("any_of") {
                n = self.null_hook(&sub, n)?;
            }
            nodes.push(n);
        }
        Ok(Node::AnyOf(nodes))
    }

    /// `_mask_for_rule` (top-level null handling is added by the caller).
    fn mask(&mut self, rule: &Value) -> Result<Node> {
        let op = rule.get(KEY_OP).and_then(Value::as_str).unwrap_or("");
        match op {
            "any_of" => return self.any_of(rule),
            "any_not_null" => {
                let fields = rule.get(KEY_FIELDS).and_then(Value::as_array).cloned().unwrap_or_default();
                let mut cols = Vec::new();
                for f in &fields {
                    cols.push(self.col(Some(f))?);
                }
                return Ok(Node::AnyNotNull { cols });
            }
            "is_null" | "is_not_null" => {
                let c = self.col(rule.get(KEY_FIELD))?;
                return Ok(Node::IsNull { col: c, neg: op == "is_not_null" });
            }
            _ => {}
        }
        let c = self.col(rule.get(KEY_FIELD))?;
        if let Some(vf) = rule.get(KEY_VALUE_FIELD) {
            let b = self.col(Some(vf))?;
            let op = Op::parse(op).ok_or_else(|| anyhow!("value_field with op {op:?} is not supported by featuremap-rs"))?;
            for &x in &[c, b] {
                if self.cols[x].kind == Kind::Float {
                    bail!(
                        "value_field comparison on Float64 column {} needs polars' float->string formatting \
                         (not supported by featuremap-rs)",
                        self.cols[x].name
                    );
                }
            }
            return Ok(Node::ColCmp { a: c, b, op });
        }
        let rhs = rule.get(KEY_VALUE).or_else(|| rule.get(KEY_VALUES)).cloned().unwrap_or(Value::Null);
        if op == "in" || op == "not_in" {
            return self.is_in(c, &rhs, op == "not_in");
        }
        let op = Op::parse(op).ok_or_else(|| anyhow!("unsupported op {op}"))?;
        self.compare(c, op, &rhs)
    }

    fn compare(&mut self, c: usize, op: Op, rhs: &Value) -> Result<Node> {
        let col = &self.cols[c];
        let name = &col.name;
        if rhs.is_null() {
            return Ok(Node::Const(None)); // comparisons with None are always null
        }
        Ok(match (&col.kind, rhs) {
            (Kind::Int, Value::Bool(b)) => Node::IntCmp { col: c, op, rhs: *b as i64 },
            (Kind::Int, Value::Number(n)) => {
                if let Some(i) = n.as_i64() {
                    Node::IntCmp { col: c, op, rhs: i }
                } else if n.is_f64() {
                    Node::IntFCmp { col: c, op, rhs: n.as_f64().unwrap() }
                } else {
                    bail!("filter on {name}: integer literal {n} outside the Int64 range is not supported")
                }
            }
            (Kind::Float, Value::Bool(b)) => Node::FloatCmp { col: c, op, rhs: *b as i64 as f64 },
            (Kind::Float, Value::Number(n)) => {
                if n.as_i64().is_none() && !n.is_f64() {
                    bail!("filter on {name}: integer literal {n} outside the Int64 range is not supported");
                }
                Node::FloatCmp { col: c, op, rhs: n.as_f64().unwrap() }
            }
            (Kind::Str, Value::String(s)) => Node::StrCmp { col: c, op, rhs: s.as_bytes().to_vec() },
            (Kind::Str, Value::Bool(b)) => Node::StrCmp { col: c, op, rhs: if *b { b"true".to_vec() } else { b"false".to_vec() } },
            (Kind::Enum(_), Value::String(s)) => match self.ex.category_index(c, s) {
                Some(i) => Node::EnumCmp { col: c, op, rhs: i },
                None => match op {
                    Op::Eq => Node::EnumMiss { value: false },
                    Op::Ne => Node::EnumMiss { value: true },
                    _ => bail!("filter on {name}: conversion from `str` to `enum` failed for value {s:?}"),
                },
            },
            (k, v) => bail!("filter on {name}: cannot compare a {k:?} column with {v} (polars raises here too)"),
        })
    }

    fn is_in(&mut self, c: usize, rhs: &Value, neg: bool) -> Result<Node> {
        let name = self.cols[c].name.clone();
        let list = rhs.as_array().ok_or_else(|| anyhow!("filter on {name}: 'in'/'not_in' needs a list value"))?;
        let non_null: Vec<&Value> = list.iter().filter(|v| !v.is_null()).collect();
        let Some(first) = non_null.first() else {
            return Ok(Node::NoneIn { col: c, neg });
        };
        // polars builds the Series from the first non-null element's type
        enum LT {
            I(Vec<i64>),
            F(Vec<f64>),
            S(Vec<Vec<u8>>),
        }
        let lt = match first {
            Value::Number(n) if n.as_i64().is_some() && !n.is_f64() => {
                let mut v = Vec::new();
                for x in &non_null {
                    match x.as_i64() {
                        Some(i) if !x.as_number().unwrap().is_f64() => v.push(i),
                        _ => bail!("filter on {name}: mixed / out-of-range list {rhs} (polars TypeError)"),
                    }
                }
                LT::I(v)
            }
            Value::Number(n) if n.is_f64() => {
                let mut v = Vec::new();
                for x in &non_null {
                    match x {
                        Value::Number(m) if m.is_f64() || m.as_i64().is_some() => v.push(m.as_f64().unwrap()),
                        _ => bail!("filter on {name}: mixed list {rhs} (polars TypeError)"),
                    }
                }
                LT::F(v)
            }
            Value::String(_) => {
                let mut v = Vec::new();
                for x in &non_null {
                    match x {
                        Value::String(s) => v.push(s.as_bytes().to_vec()),
                        _ => bail!("filter on {name}: mixed list {rhs} (polars TypeError)"),
                    }
                }
                LT::S(v)
            }
            _ => bail!("filter on {name}: list {rhs} is not supported (polars rejects bool/large-int lists here)"),
        };
        Ok(match (&self.cols[c].kind, lt) {
            (Kind::Int, LT::I(set)) => Node::IntIn { col: c, set, neg },
            (Kind::Float, LT::F(set)) => Node::FloatIn { col: c, set, neg },
            (Kind::Str, LT::S(set)) => Node::StrIn { col: c, set, neg },
            (Kind::Enum(cats), LT::S(set)) => {
                let member = cats.iter().map(|cat| set.iter().any(|s| s.as_slice() == cat.as_bytes())).collect();
                Node::EnumIn { col: c, member, neg }
            }
            (k, _) => bail!("filter on {name}: 'is_in' cannot check {k:?} values in list {rhs} (polars raises here too)"),
        })
    }
}

/// Compile the rules for `cols` (Enum category lookups go through the extractor).
pub fn compile(rules: &[Value], cols: &[Col], ex: &Extractor) -> Result<Filter> {
    let mut comp = Compiler { cols, ex, used: Vec::new() };
    let mut f = Filter::default();
    for rule in rules {
        let before = comp.used.len();
        let _ = before;
        let mut sub = Compiler { cols, ex, used: Vec::new() };
        let mut node = sub.mask(rule)?;
        if rule.get(KEY_OP).and_then(Value::as_str) != Some("any_of") {
            node = sub.null_hook(rule, node)?; // _apply_null_handling_to_filters
        }
        let is_record_level = sub.used.iter().all(|&c| !cols[c].is_list());
        if is_record_level {
            f.record_rules.push(f.rules.len());
        } else {
            f.row_rules.push(f.rules.len());
        }
        for c in sub.used {
            if !comp.used.contains(&c) {
                comp.used.push(c);
            }
        }
        f.rules.push(node);
    }
    f.cols = comp.used;
    Ok(f)
}

#[inline]
fn kleene_or(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), Some(false)) => Some(false),
        _ => None,
    }
}

#[inline]
fn kleene_and(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

#[inline]
fn f64_cmp(v: f64, op: Op, r: f64) -> bool {
    // polars total order: NaN is greater than every number and unequal to any (non-NaN) literal
    if v.is_nan() {
        return matches!(op, Op::Ne | Op::Gt | Op::Ge);
    }
    match op {
        Op::Eq => v == r,
        Op::Ne => v != r,
        Op::Lt => v < r,
        Op::Le => v <= r,
        Op::Gt => v > r,
        Op::Ge => v >= r,
    }
}

/// The String a value_field operand is cast to (None = null).
fn cast_str<'b>(ex: &'b Extractor, c: usize, cell: Cell, buf: &'b mut Vec<u8>) -> Option<&'b [u8]> {
    match cell {
        Cell::Null => None,
        Cell::S(o, l) => Some(ex.bytes(o, l)),
        Cell::E(i) => Some(ex.category(c, i)),
        Cell::I(i) => {
            buf.clear();
            buf.extend_from_slice(i.to_string().as_bytes());
            Some(buf.as_slice())
        }
        Cell::F(_) => unreachable!("rejected at compile time"),
    }
}

pub fn eval(node: &Node, ex: &Extractor, r: usize) -> Option<bool> {
    match node {
        Node::Const(v) => *v,
        Node::IntCmp { col, op, rhs } => match ex.get(*col, r) {
            Cell::I(v) => Some(op.on_ord(v.cmp(rhs))),
            _ => None,
        },
        Node::IntFCmp { col, op, rhs } => match ex.get(*col, r) {
            Cell::I(v) => Some(f64_cmp(v as f64, *op, *rhs)),
            _ => None,
        },
        Node::FloatCmp { col, op, rhs } => match ex.get(*col, r) {
            Cell::F(v) => Some(f64_cmp(v, *op, *rhs)),
            _ => None,
        },
        Node::StrCmp { col, op, rhs } => match ex.get(*col, r) {
            Cell::S(o, l) => Some(op.on_ord(ex.bytes(o, l).cmp(rhs.as_slice()))),
            _ => None,
        },
        Node::EnumCmp { col, op, rhs } => match ex.get(*col, r) {
            Cell::E(v) => Some(op.on_ord(v.cmp(rhs))),
            _ => None,
        },
        Node::EnumMiss { value } => Some(*value),
        Node::IntIn { col, set, neg } => match ex.get(*col, r) {
            Cell::I(v) => Some(set.contains(&v) != *neg),
            _ => None,
        },
        Node::FloatIn { col, set, neg } => match ex.get(*col, r) {
            Cell::F(v) => Some(set.iter().any(|x| *x == v) != *neg),
            _ => None,
        },
        Node::StrIn { col, set, neg } => match ex.get(*col, r) {
            Cell::S(o, l) => {
                let b = ex.bytes(o, l);
                Some(set.iter().any(|x| x.as_slice() == b) != *neg)
            }
            _ => None,
        },
        Node::EnumIn { col, member, neg } => match ex.get(*col, r) {
            Cell::E(v) => Some(member[v as usize] != *neg),
            _ => None,
        },
        Node::NoneIn { col, neg } => match ex.get(*col, r) {
            Cell::Null => None,
            _ => Some(*neg),
        },
        Node::IsNull { col, neg } => Some((ex.get(*col, r) == Cell::Null) != *neg),
        Node::AnyNotNull { cols } => Some(cols.iter().any(|c| ex.get(*c, r) != Cell::Null)),
        Node::ColCmp { a, b, op } => {
            let (mut ba, mut bb) = (Vec::new(), Vec::new());
            let sa = cast_str(ex, *a, ex.get(*a, r), &mut ba);
            let sb = cast_str(ex, *b, ex.get(*b, r), &mut bb);
            match (sa, sb) {
                (Some(x), Some(y)) => Some(op.on_ord(x.cmp(y))),
                _ => None,
            }
        }
        Node::AnyOf(nodes) => {
            let mut acc = Some(false);
            for (i, n) in nodes.iter().enumerate() {
                let v = eval(n, ex, r);
                acc = if i == 0 { v } else { kleene_or(acc, v) };
                if acc == Some(true) {
                    return Some(true);
                }
            }
            Some(acc.unwrap_or(false)) // fill_null(False)
        }
        Node::OrIsNull(inner, c) => kleene_or(eval(inner, ex, r), Some(ex.get(*c, r) == Cell::Null)),
        Node::AndIsNotNull(inner, c) => kleene_and(eval(inner, ex, r), Some(ex.get(*c, r) != Cell::Null)),
    }
}
