//! Header parsing and output-schema derivation, mirroring `featuremap_to_dataframe.py`:
//! `header_meta` (INFO_RE / FORMAT_RE / `_enum`), `_drop_fields`, `_sanity_check_format_numbers`,
//! `_split_format_ids`, `_build_explicit_schema` + `_cast_expr` / `_cast_column_data_types`.
use std::collections::HashMap;

use anyhow::{bail, Result};
use regex::Regex;

use crate::hts::{Header, BCF_HL_FMT, BCF_HL_INFO};

/// One `##INFO` / `##FORMAT` entry as `header_meta` sees it.
#[derive(Clone, Debug)]
pub struct FieldMeta {
    pub num: String,
    pub typ: String,
    pub cat: Option<Vec<String>>,
}

/// An insertion-ordered map with Python-dict semantics (re-assigning a key keeps its first position).
#[derive(Default, Debug)]
pub struct OrderedMeta {
    pub keys: Vec<String>,
    pub vals: HashMap<String, FieldMeta>,
}

impl OrderedMeta {
    fn insert(&mut self, k: String, v: FieldMeta) {
        if !self.vals.contains_key(&k) {
            self.keys.push(k.clone());
        }
        self.vals.insert(k, v);
    }

    fn retain(&mut self, drop: &[String]) {
        self.keys.retain(|k| !drop.contains(k));
        self.vals.retain(|k, _| !drop.contains(k));
    }
}

const QUOTED_VALUE: &str = r#""((?:[^"\\]|\\.)*)"#;

/// `_enum(desc)`: sorted categories of the first `{...}` group, or None.
fn enum_cats(desc: &str) -> Option<Vec<String>> {
    let re = Regex::new(r"\{([^}]*)\}").unwrap();
    re.captures(desc).map(|c| {
        let mut v: Vec<String> = c[1].split(',').map(|s| s.to_string()).collect();
        v.sort();
        v
    })
}

/// `header_meta(vcf)` on the header text: (info_meta, fmt_meta).
pub fn header_meta(text: &str) -> (OrderedMeta, OrderedMeta) {
    let info_re = Regex::new(&format!(r"##INFO=<ID=([^,]+),Number=([^,]+),Type=([^,]+),Description={QUOTED_VALUE}")).unwrap();
    let fmt_re = Regex::new(&format!(r"##FORMAT=<ID=([^,]+),Number=([^,]+),Type=([^,]+),Description={QUOTED_VALUE}")).unwrap();
    let mut info = OrderedMeta::default();
    let mut fmt = OrderedMeta::default();
    for (re, out) in [(&info_re, &mut info), (&fmt_re, &mut fmt)] {
        for c in re.captures_iter(text) {
            out.insert(
                c[1].to_string(),
                FieldMeta {
                    num: c[2].to_string(),
                    typ: c[3].to_string(),
                    cat: enum_cats(&c[4]),
                },
            );
        }
    }
    (info, fmt)
}

/// Where a column's value comes from in the record (the `bcftools query` format token).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Src {
    Chrom,
    Pos,
    Id,
    Qual,
    Ref,
    Alt,
    /// `%INFO/TAG` (header dictionary id)
    Info(i32),
    /// `[%TAG]` (header dictionary id); `list` = Number=. (exploded by the awk script)
    Fmt { id: i32, list: bool },
}

/// Final (post-`_cast_expr`) column type.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// Int64, nulls filled with 0
    Int,
    /// Float64, nulls filled with 0.0
    Float,
    /// String (Utf8), nullable ("." / "" -> null); also Flag ("1" / null)
    Str,
    /// Enum(categories): the sorted `{...}` categories plus a trailing "" (nulls -> "")
    Enum(Vec<String>),
}

#[derive(Clone, Debug)]
pub struct Col {
    pub name: String,
    pub src: Src,
    pub kind: Kind,
}

impl Col {
    pub fn is_list(&self) -> bool {
        matches!(self.src, Src::Fmt { list: true, .. })
    }

    /// The polars dtype name written into the schema metadata (checked by the Python merge).
    pub fn dtype_name(&self) -> &'static str {
        match self.kind {
            Kind::Int => "Int64",
            Kind::Float => "Float64",
            Kind::Str => "String",
            Kind::Enum(_) => "Enum",
        }
    }
}

/// Names `bcftools query` gives a special meaning inside `[...]` (they would not print the FORMAT tag).
const BRACKET_SPECIAL: &[&str] = &["SAMPLE", "GT", "TGT", "TBCSQ", "IUPACGT", "INFO", "PBINOM", "N_PASS"];

fn check_query_token(name: &str, what: &str) -> Result<()> {
    // bcftools' parse_tag reads [A-Za-z0-9_.]+ after '%'; anything else would split the tag.
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') {
        bail!("{what} tag {name:?} cannot be queried by bcftools (unsupported name)");
    }
    Ok(())
}

/// Build the output columns exactly as `vcf_to_parquet` (explode mode, single sample) would.
pub fn build_columns(hdr: &Header, text: &str, drop_info: &[String], drop_format: &[String]) -> Result<Vec<Col>> {
    let (mut info, mut fmt) = header_meta(text);
    info.retain(drop_info);
    fmt.retain(drop_format);

    // _sanity_check_format_numbers
    for k in &fmt.keys {
        let num = &fmt.vals[k].num;
        if num != "1" && num != "." {
            bail!(
                "Unsupported FORMAT field {k}: Number={num}. Only '1' (scalar) or '.' (variable list) are supported. \
                 Use --drop-format to exclude this tag."
            );
        }
    }

    let mut cols = vec![
        Col { name: "CHROM".into(), src: Src::Chrom, kind: Kind::Str },
        Col { name: "POS".into(), src: Src::Pos, kind: Kind::Int },
        Col { name: "ID".into(), src: Src::Id, kind: Kind::Str },
        Col { name: "QUAL".into(), src: Src::Qual, kind: Kind::Float },
        Col { name: "REF".into(), src: Src::Ref, kind: Kind::Str },
        Col { name: "ALT".into(), src: Src::Alt, kind: Kind::Str },
    ];

    let kind_of = |name: &str, m: &FieldMeta| -> Result<Kind> {
        if let Some(cat) = &m.cat {
            // Enum categories on a non-String field (e.g. Integer + "{...}" in the description) go through an odd
            // int->str fill in polars; not reproduced (never seen in featuremaps).
            if m.typ != "String" && m.typ != "Character" {
                bail!("column {name}: '{{...}}' categories on Type={} are not supported by featuremap-rs", m.typ);
            }
            let mut cats = cat.clone();
            if !cats.iter().any(|c| c.is_empty()) {
                cats.push(String::new());
            }
            return Ok(Kind::Enum(cats));
        }
        Ok(match m.typ.as_str() {
            "Integer" => Kind::Int,
            "Float" => Kind::Float,
            _ => Kind::Str, // Flag / String / Character / anything else -> Utf8
        })
    };

    for k in &info.keys {
        check_query_token(k, "INFO")?;
        let id = hdr.tag_id(k);
        if !hdr.idinfo_exists(BCF_HL_INFO, id) {
            bail!("INFO tag {k} matched the header regex but htslib does not define it");
        }
        let kind = kind_of(k, &info.vals[k])?;
        check_htslib_type(hdr, BCF_HL_INFO, id, k, &info.vals[k])?;
        cols.push(Col { name: k.clone(), src: Src::Info(id), kind });
    }
    for k in &fmt.keys {
        check_query_token(k, "FORMAT")?;
        if BRACKET_SPECIAL.contains(&k.as_str()) {
            bail!("FORMAT tag {k} has a special meaning in bcftools query (drop it with --drop-format)");
        }
        let id = hdr.tag_id(k);
        if !hdr.idinfo_exists(BCF_HL_FMT, id) {
            bail!("FORMAT tag {k} matched the header regex but htslib does not define it");
        }
        let m = &fmt.vals[k];
        let kind = kind_of(k, m)?;
        check_htslib_type(hdr, BCF_HL_FMT, id, k, m)?;
        cols.push(Col { name: k.clone(), src: Src::Fmt { id, list: m.num != "1" }, kind });
    }

    // polars read_csv(new_columns=...) rejects duplicate names; so does the Python path.
    let mut seen = std::collections::HashSet::new();
    for c in &cols {
        if !seen.insert(c.name.clone()) {
            bail!("duplicate column name {} (an INFO/FORMAT tag clashes with another column)", c.name);
        }
    }
    Ok(cols)
}

/// The regex-derived Type and htslib's own type must agree (otherwise the value decoding below is ambiguous).
fn check_htslib_type(hdr: &Header, hl: usize, id: i32, name: &str, m: &FieldMeta) -> Result<()> {
    let t = hdr.id2type(hl, id);
    let expect = match m.typ.as_str() {
        "Flag" => 0,
        "Integer" => 1,
        "Float" => 2,
        "String" | "Character" => 3,
        other => bail!("tag {name}: unsupported Type={other}"),
    };
    if t != expect {
        bail!("tag {name}: header regex says Type={} but htslib stores type code {t}", m.typ);
    }
    Ok(())
}

/// `##contig=<ID=...,length=...>` lines with alphanumeric IDs (as `_parse_vcf_contigs`).
#[allow(dead_code)]
pub fn contigs(text: &str) -> Vec<(String, u64)> {
    let re = Regex::new(r"##contig=<ID=([^,>]+),length=(\d+)").unwrap();
    let ok = Regex::new(r"^[A-Za-z0-9]+$").unwrap();
    re.captures_iter(text)
        .filter(|c| ok.is_match(&c[1]))
        .map(|c| (c[1].to_string(), c[2].parse().unwrap_or(0)))
        .collect()
}
