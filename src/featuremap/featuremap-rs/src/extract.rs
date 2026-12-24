//! Per-record value extraction, reproducing the Python reference pipeline value-for-value:
//!
//! 1. `bcftools query -f '%CHROM\t%POS\t%ID\t%QUAL\t%REF\t%ALT\t%INFO/..\t[%FMT\t..]'` text of each field
//!    (convert.c `process_*` + htslib `bcf_fmt_array` / `kputd` / `kputw`);
//! 2. `explode_lists.awk`: list (Number=.) FORMAT fields split on ',' into one row per element, rows =
//!    max(1, max element count), shorter lists padded (with "." or "", both null downstream);
//!    non-list fields repeated;
//! 3. `pl.read_csv(null_values=["."], schema=...)` + `_cast_expr`: "." / "" -> null; Int64 / Float64 parsed then
//!    null -> 0; Enum null -> ""; String / Flag stay nullable.
//!
//! Inputs the reference path would mangle (an empty field, whitespace, which awk's default FS re-splits; a '"',
//! which polars' CSV reader treats as a quote; non-UTF-8 text) are rejected with an error instead of guessed at.
use std::ffi::CStr;

use anyhow::{bail, Result};
use hts_sys as h;

use crate::header::{Col, Kind, Src};
use crate::hts::{
    kputd, Header, KString, BCF_BT_CHAR, BCF_BT_FLOAT, BCF_BT_INT16, BCF_BT_INT32, BCF_BT_INT8, FLOAT_MISSING_BITS,
    FLOAT_VECTOR_END_BITS,
};

/// One typed value after `_cast_expr`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cell {
    Null,
    I(i64),
    F(f64),
    /// (offset, len) into the record arena
    S(u32, u32),
    /// Enum category index
    E(u32),
}

/// A raw (pre-split) numeric element: None = missing (".").
enum Raw {
    Int(Option<i64>),
    Float(Option<f32>),
}

pub struct Extractor {
    pub cols: Vec<Col>,
    /// per column: Enum categories as bytes (empty for other kinds) and the index of "" (the null fill)
    cats: Vec<Vec<Vec<u8>>>,
    empty_cat: Vec<u32>,
    /// per column: (start, len) in `cells`, or None if not extracted for the current record
    span: Vec<Option<(u32, u32)>>,
    pub cells: Vec<Cell>,
    pub arena: Vec<u8>,
    list_cols: Vec<usize>,
    /// exploded row count of the current record
    pub n_rows: usize,
    fbuf: KString,
    raw: Vec<Raw>,
}

fn check_text(name: &str, t: &[u8]) -> Result<()> {
    if t.is_empty() {
        bail!(
            "column {name}: empty bcftools field; the reference awk explode (default FS) would shift the columns \
             (unsupported input)"
        );
    }
    for &b in t {
        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
            bail!("column {name}: whitespace in value {:?} (awk would re-split the row; unsupported input)", String::from_utf8_lossy(t));
        }
        if b == b'"' {
            bail!("column {name}: '\"' in value {:?} (polars CSV quoting; unsupported input)", String::from_utf8_lossy(t));
        }
    }
    Ok(())
}

impl Extractor {
    pub fn new(cols: Vec<Col>) -> Self {
        let mut cats = Vec::with_capacity(cols.len());
        let mut empty_cat = Vec::with_capacity(cols.len());
        for c in &cols {
            match &c.kind {
                Kind::Enum(v) => {
                    cats.push(v.iter().map(|s| s.as_bytes().to_vec()).collect());
                    empty_cat.push(v.iter().position(|s| s.is_empty()).expect("enum has an empty category") as u32);
                }
                _ => {
                    cats.push(Vec::new());
                    empty_cat.push(0);
                }
            }
        }
        let list_cols = cols.iter().enumerate().filter(|(_, c)| c.is_list()).map(|(i, _)| i).collect();
        let n = cols.len();
        Extractor {
            cols,
            cats,
            empty_cat,
            span: vec![None; n],
            cells: Vec::with_capacity(4096),
            arena: Vec::with_capacity(1 << 16),
            list_cols,
            n_rows: 0,
            fbuf: KString::new(),
            raw: Vec::with_capacity(256),
        }
    }

    pub fn category(&self, col: usize, idx: u32) -> &[u8] {
        &self.cats[col][idx as usize]
    }

    pub fn category_index(&self, col: usize, value: &str) -> Option<u32> {
        self.cats[col].iter().position(|c| c == value.as_bytes()).map(|i| i as u32)
    }

    pub fn bytes(&self, off: u32, len: u32) -> &[u8] {
        &self.arena[off as usize..(off + len) as usize]
    }

    /// Start a new record: compute the exploded row count (needs every list column's element count).
    pub fn begin(&mut self, rec: *mut h::bcf1_t) -> Result<()> {
        self.cells.clear();
        self.arena.clear();
        for s in self.span.iter_mut() {
            *s = None;
        }
        let mut max_len = 1usize;
        for i in 0..self.list_cols.len() {
            let c = self.list_cols[i];
            let n = self.list_count(rec, c)?;
            if n > max_len {
                max_len = n;
            }
        }
        self.n_rows = max_len;
        Ok(())
    }

    /// Value of column `c` at exploded row `r` (column must have been extracted).
    #[inline]
    pub fn get(&self, c: usize, r: usize) -> Cell {
        let (start, len) = self.span[c].expect("column not extracted");
        if self.cols[c].is_list() {
            if r < len as usize {
                self.cells[start as usize + r]
            } else {
                self.pad(c)
            }
        } else {
            self.cells[start as usize]
        }
    }

    /// The value a padded (missing) list element takes after the cast.
    fn pad(&self, c: usize) -> Cell {
        match self.cols[c].kind {
            Kind::Int => Cell::I(0),
            Kind::Float => Cell::F(0.0),
            Kind::Str => Cell::Null,
            Kind::Enum(_) => Cell::E(self.empty_cat[c]),
        }
    }

    pub fn ensure(&mut self, hdr: &Header, rec: *mut h::bcf1_t, c: usize) -> Result<()> {
        if self.span[c].is_some() {
            return Ok(());
        }
        let start = self.cells.len() as u32;
        self.extract(hdr, rec, c)?;
        let len = self.cells.len() as u32 - start;
        self.span[c] = Some((start, len));
        Ok(())
    }

    /// Number of elements the awk script splits list column `c` into.
    fn list_count(&mut self, rec: *mut h::bcf1_t, c: usize) -> Result<usize> {
        let Src::Fmt { id, .. } = self.cols[c].src else { unreachable!() };
        // SAFETY: rec is unpacked; fmt/p are valid for n*size bytes (single sample).
        unsafe {
            let fmt = h::bcf_get_fmt_id(rec, id);
            if fmt.is_null() {
                return Ok(1); // "."
            }
            let (n, size, typ, p) = ((*fmt).n as usize, (*fmt).size as usize, (*fmt).type_, (*fmt).p);
            if n == 0 {
                return Ok(1); // "."
            }
            match typ {
                BCF_BT_CHAR => {
                    let s = std::slice::from_raw_parts(p, size.min(n));
                    let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
                    if end == 0 {
                        check_text(&self.cols[c].name, &[])?;
                    }
                    Ok(1 + s[..end].iter().filter(|&&b| b == b',').count())
                }
                _ => {
                    let k = count_numeric(typ, p, n)?;
                    if k == 0 {
                        check_text(&self.cols[c].name, &[])?;
                    }
                    Ok(k)
                }
            }
        }
    }

    /// Append the column's cells (1 for scalar columns, the element list for list columns).
    fn extract(&mut self, hdr: &Header, rec: *mut h::bcf1_t, c: usize) -> Result<()> {
        let src = self.cols[c].src;
        // SAFETY: rec is a parsed + unpacked record of `hdr`.
        unsafe {
            match src {
                Src::Chrom => {
                    let name = hdr.contig_name((*rec).rid).to_vec();
                    self.push_text(c, &name)?;
                }
                Src::Pos => {
                    let pos = (*rec).pos + 1;
                    if pos > i32::MAX as i64 {
                        bail!("POS {pos} exceeds the int range bcftools query prints");
                    }
                    self.cells.push(Cell::I(pos));
                }
                Src::Id => {
                    let id = CStr::from_ptr((*rec).d.id).to_bytes().to_vec();
                    self.push_text(c, &id)?;
                }
                Src::Qual => {
                    let q = (*rec).qual;
                    let v = if q.to_bits() == FLOAT_MISSING_BITS { None } else { Some(q) };
                    self.push_raw(c, Raw::Float(v))?;
                }
                Src::Ref => {
                    let r = CStr::from_ptr(*(*rec).d.allele).to_bytes().to_vec();
                    self.push_text(c, &r)?;
                }
                Src::Alt => {
                    let n_allele = (*rec).n_allele() as usize;
                    if n_allele == 1 {
                        self.push_text(c, b".")?;
                    } else {
                        let mut t = Vec::new();
                        for i in 1..n_allele {
                            if i > 1 {
                                t.push(b',');
                            }
                            t.extend_from_slice(CStr::from_ptr(*(*rec).d.allele.add(i)).to_bytes());
                        }
                        self.push_text(c, &t)?;
                    }
                }
                Src::Info(id) => self.extract_info(rec, c, id)?,
                Src::Fmt { id, list } => self.extract_fmt(rec, c, id, list)?,
            }
        }
        Ok(())
    }

    /// convert.c `process_info` for one tag.
    unsafe fn extract_info(&mut self, rec: *mut h::bcf1_t, c: usize, id: i32) -> Result<()> {
        let info = h::bcf_get_info_id(rec, id);
        if info.is_null() {
            return self.push_text(c, b".");
        }
        let info = &*info;
        if info.len <= 0 {
            return self.push_text(c, b"1"); // flag
        }
        if info.len == 1 {
            return match info.type_ {
                BCF_BT_INT8 | BCF_BT_INT16 | BCF_BT_INT32 => {
                    let v = info.v1.i;
                    let missing = match info.type_ {
                        BCF_BT_INT8 => v == i8::MIN as i64,
                        BCF_BT_INT16 => v == i16::MIN as i64,
                        _ => v == i32::MIN as i64,
                    };
                    self.push_raw(c, Raw::Int(if missing { None } else { Some(v) }))
                }
                BCF_BT_FLOAT => {
                    let f = info.v1.f;
                    self.push_raw(c, Raw::Float(if f.to_bits() == FLOAT_MISSING_BITS { None } else { Some(f) }))
                }
                BCF_BT_CHAR => {
                    let ch = [info.v1.i as u8];
                    self.push_text(c, &ch)
                }
                t => bail!("INFO {}: unexpected BCF type {t}", self.cols[c].name),
            };
        }
        // len > 1: bcf_fmt_array of the whole vector, never split (non-list column)
        let (n, typ, p) = (info.len as usize, info.type_, info.vptr);
        if typ == BCF_BT_CHAR {
            let s = std::slice::from_raw_parts(p, n);
            let end = s.iter().position(|&b| b == 0).unwrap_or(n);
            let t = s[..end].to_vec();
            return self.push_text(c, &t);
        }
        self.scalar_numeric(c, typ, p, n)
    }

    /// convert.c `process_format` (sample 0) + the awk split for list columns.
    unsafe fn extract_fmt(&mut self, rec: *mut h::bcf1_t, c: usize, id: i32, list: bool) -> Result<()> {
        let fmt = h::bcf_get_fmt_id(rec, id);
        if fmt.is_null() {
            return self.push_text(c, b".");
        }
        let (n, size, typ, p) = ((*fmt).n as usize, (*fmt).size as usize, (*fmt).type_, (*fmt).p);
        if n == 0 {
            return self.push_text(c, b".");
        }
        if typ == BCF_BT_CHAR {
            let s = std::slice::from_raw_parts(p, size.min(n));
            let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
            let t = s[..end].to_vec();
            check_text(&self.cols[c].name, &t)?;
            if !list {
                return self.push_text(c, &t);
            }
            for elem in t.split(|&b| b == b',') {
                self.push_elem_text(c, elem)?;
            }
            return Ok(());
        }
        if !list {
            return self.scalar_numeric(c, typ, p, n);
        }
        self.raw.clear();
        read_numeric(typ, p, n, &mut self.raw)?;
        if self.raw.is_empty() {
            check_text(&self.cols[c].name, &[])?;
        }
        let raw = std::mem::take(&mut self.raw);
        for r in raw.iter() {
            self.push_raw_ref(c, r)?;
        }
        self.raw = raw;
        Ok(())
    }

    /// A numeric vector printed whole into a non-list column: one value parses, several cannot.
    unsafe fn scalar_numeric(&mut self, c: usize, typ: i32, p: *const u8, n: usize) -> Result<()> {
        self.raw.clear();
        read_numeric(typ, p, n, &mut self.raw)?;
        match self.raw.len() {
            0 => check_text(&self.cols[c].name, &[]),
            1 => {
                let r = std::mem::take(&mut self.raw);
                let out = self.push_raw_ref(c, &r[0]);
                self.raw = r;
                out
            }
            k => {
                // text "a,b,.." in a scalar column: polars parses it only as a string
                if self.cols[c].kind == Kind::Str {
                    let mut t = Vec::new();
                    let r = std::mem::take(&mut self.raw);
                    for (i, v) in r.iter().enumerate() {
                        if i > 0 {
                            t.push(b',');
                        }
                        self.fmt_raw(v, &mut t);
                    }
                    self.raw = r;
                    self.push_text(c, &t)
                } else {
                    bail!(
                        "column {}: {k} values in a scalar (Number=1 / INFO) field cannot be parsed as {} \
                         (the reference path fails here too)",
                        self.cols[c].name,
                        self.cols[c].dtype_name()
                    )
                }
            }
        }
    }

    fn fmt_raw(&mut self, v: &Raw, out: &mut Vec<u8>) {
        match v {
            Raw::Int(None) | Raw::Float(None) => out.push(b'.'),
            Raw::Int(Some(i)) => out.extend_from_slice(i.to_string().as_bytes()),
            Raw::Float(Some(f)) => {
                kputd(*f as f64, &mut self.fbuf);
                out.extend_from_slice(self.fbuf.as_bytes());
            }
        }
    }

    fn push_raw(&mut self, c: usize, v: Raw) -> Result<()> {
        self.push_raw_ref(c, &v)
    }

    /// A numeric element (decoded from BCF) into the column's final type.
    fn push_raw_ref(&mut self, c: usize, v: &Raw) -> Result<()> {
        let cell = match (&self.cols[c].kind, v) {
            (Kind::Int, Raw::Int(Some(i))) => Cell::I(*i),
            (Kind::Int, Raw::Int(None)) | (Kind::Int, Raw::Float(None)) => Cell::I(0),
            (Kind::Float, Raw::Float(None)) | (Kind::Float, Raw::Int(None)) => Cell::F(0.0),
            (Kind::Float, Raw::Float(Some(f))) => Cell::F(self.kputd_parse(*f)?),
            (Kind::Float, Raw::Int(Some(i))) => Cell::F(*i as f64),
            (Kind::Int, Raw::Float(Some(_))) => {
                bail!("column {}: Float value in an Int64 column", self.cols[c].name)
            }
            (Kind::Str, _) | (Kind::Enum(_), _) => {
                let mut t = Vec::new();
                self.fmt_raw(v, &mut t);
                return self.push_elem_text(c, &t);
            }
        };
        self.cells.push(cell);
        Ok(())
    }

    /// `kputd` text of a float32 value parsed back to f64 (what polars reads from the bcftools TSV).
    fn kputd_parse(&mut self, f: f32) -> Result<f64> {
        kputd(f as f64, &mut self.fbuf);
        let t = self.fbuf.as_bytes();
        parse_polars_f64(t)
    }

    /// A whole (unsplit) field text.
    fn push_text(&mut self, c: usize, t: &[u8]) -> Result<()> {
        check_text(&self.cols[c].name, t)?;
        self.push_elem_text(c, t)
    }

    /// One field / list element text -> typed cell ("." and "" are null before the fill).
    fn push_elem_text(&mut self, c: usize, t: &[u8]) -> Result<()> {
        let is_null = t.is_empty() || t == b".";
        let cell = match &self.cols[c].kind {
            Kind::Int => {
                if is_null {
                    Cell::I(0)
                } else {
                    Cell::I(parse_polars_i64(t).ok_or_else(|| {
                        anyhow::anyhow!("column {}: cannot parse {:?} as Int64", self.cols[c].name, String::from_utf8_lossy(t))
                    })?)
                }
            }
            Kind::Float => {
                if is_null {
                    Cell::F(0.0)
                } else {
                    Cell::F(parse_polars_f64(t)?)
                }
            }
            Kind::Str => {
                if is_null {
                    Cell::Null
                } else {
                    if std::str::from_utf8(t).is_err() {
                        bail!("column {}: value is not valid UTF-8", self.cols[c].name);
                    }
                    let off = self.arena.len() as u32;
                    self.arena.extend_from_slice(t);
                    Cell::S(off, t.len() as u32)
                }
            }
            Kind::Enum(_) => {
                if is_null {
                    Cell::E(self.empty_cat[c])
                } else {
                    match self.cats[c].iter().position(|x| x.as_slice() == t) {
                        Some(i) => Cell::E(i as u32),
                        None => bail!(
                            "column {}: value {:?} is not one of the header categories (strict Enum cast fails in \
                             the reference path too)",
                            self.cols[c].name,
                            String::from_utf8_lossy(t)
                        ),
                    }
                }
            }
        };
        self.cells.push(cell);
        Ok(())
    }
}

/// Decode a BCF numeric vector the way `bcf_fmt_array` prints it: stop at vector_end; missing -> None.
unsafe fn read_numeric(typ: i32, p: *const u8, n: usize, out: &mut Vec<Raw>) -> Result<()> {
    match typ {
        BCF_BT_INT8 => {
            for j in 0..n {
                let v = *(p.add(j) as *const i8);
                if v == i8::MIN + 1 {
                    break;
                }
                out.push(Raw::Int(if v == i8::MIN { None } else { Some(v as i64) }));
            }
        }
        BCF_BT_INT16 => {
            for j in 0..n {
                let v = (p.add(2 * j) as *const i16).read_unaligned();
                if v == i16::MIN + 1 {
                    break;
                }
                out.push(Raw::Int(if v == i16::MIN { None } else { Some(v as i64) }));
            }
        }
        BCF_BT_INT32 => {
            for j in 0..n {
                let v = (p.add(4 * j) as *const i32).read_unaligned();
                if v == i32::MIN + 1 {
                    break;
                }
                out.push(Raw::Int(if v == i32::MIN { None } else { Some(v as i64) }));
            }
        }
        BCF_BT_FLOAT => {
            for j in 0..n {
                let bits = (p.add(4 * j) as *const u32).read_unaligned();
                if bits == FLOAT_VECTOR_END_BITS {
                    break;
                }
                out.push(Raw::Float(if bits == FLOAT_MISSING_BITS { None } else { Some(f32::from_bits(bits)) }));
            }
        }
        t => bail!("unexpected BCF type {t} (bcftools query cannot print it)"),
    }
    Ok(())
}

unsafe fn count_numeric(typ: i32, p: *const u8, n: usize) -> Result<usize> {
    let mut k = 0usize;
    match typ {
        BCF_BT_INT8 => {
            while k < n && *(p.add(k) as *const i8) != i8::MIN + 1 {
                k += 1;
            }
        }
        BCF_BT_INT16 => {
            while k < n && (p.add(2 * k) as *const i16).read_unaligned() != i16::MIN + 1 {
                k += 1;
            }
        }
        BCF_BT_INT32 => {
            while k < n && (p.add(4 * k) as *const i32).read_unaligned() != i32::MIN + 1 {
                k += 1;
            }
        }
        BCF_BT_FLOAT => {
            while k < n && (p.add(4 * k) as *const u32).read_unaligned() != FLOAT_VECTOR_END_BITS {
                k += 1;
            }
        }
        t => bail!("unexpected BCF type {t} (bcftools query cannot print it)"),
    }
    Ok(k)
}

/// polars' CSV Int64 parse of the decimal text bcftools prints (`kputw`): optional '-', digits.
fn parse_polars_i64(t: &[u8]) -> Option<i64> {
    std::str::from_utf8(t).ok()?.parse::<i64>().ok()
}

/// polars' CSV Float64 parse (correctly rounded, like Rust's). bcftools/`kputd` prints plain decimals, `%g`
/// exponent forms and glibc's "inf"/"nan"/"-nan".
pub fn parse_polars_f64(t: &[u8]) -> Result<f64> {
    let s = std::str::from_utf8(t)?;
    if let Ok(v) = s.parse::<f64>() {
        return Ok(v);
    }
    match s.to_ascii_lowercase().as_str() {
        "nan" | "-nan" | "+nan" => Ok(f64::NAN),
        _ => bail!("cannot parse {s:?} as Float64"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kputd_roundtrip_examples() {
        let mut ks = KString::new();
        for (v, want) in [
            (0.0022831f32, "0.0022831"),
            (0.05f32, "0.05"),
            (1.0f32, "1"),
            (0.0f32, "0"),
            (1e-5f32, "1e-05"),
            (123456.7f32, "123457"),
        ] {
            kputd(v as f64, &mut ks);
            assert_eq!(std::str::from_utf8(ks.as_bytes()).unwrap(), want, "{v}");
        }
        assert!(parse_polars_f64(b"nan").unwrap().is_nan());
        assert!(parse_polars_f64(b"-nan").unwrap().is_nan());
        assert_eq!(parse_polars_f64(b"inf").unwrap(), f64::INFINITY);
        assert_eq!(parse_polars_f64(b"-0").unwrap().to_bits(), (-0.0f64).to_bits());
    }
}
