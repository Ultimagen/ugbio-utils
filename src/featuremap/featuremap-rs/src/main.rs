//! featuremap-rs: per-shard FeatureMap VCF -> filtered per-read Parquet.
//!
//! A drop-in for the per-region stage of `featuremap_to_dataframe` (bcftools query | awk explode | polars cast |
//! read filters): it reads one bgzipped single-sample featuremap VCF (a snvfind shard), explodes the per-read
//! FORMAT lists, casts every column exactly like the Python path and keeps the rows passing the read filters.
//! The output Parquet holds the rows in file order with the Python column order; Enum columns are written as
//! strings (the Python merge casts them back with the categories recorded in the file metadata).
//! `featuremap_to_dataframe --filtered-shards ...` re-cuts the shard outputs into the Python region grid and runs the
//! unchanged merge / downsample / per-class-count code.
mod extract;
mod filter;
mod header;
mod hts;

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use arrow_array::builder::{Float64Builder, Int64Builder, StringBuilder};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use clap::{Parser, Subcommand};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use parquet::file::metadata::KeyValue;
use serde_json::{json, Value};

use crate::extract::{Cell, Extractor};
use crate::filter::{compile, eval, load_rules, Filter};
use crate::header::{build_columns, contigs, Col, Kind};
use crate::hts::{KString, Record, VcfReader};

const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const META_PREFIX: &str = "featuremap_rs:";

#[derive(Parser)]
#[command(name = "featuremap-rs", version, about = "FeatureMap VCF shard -> filtered per-read Parquet")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Explode + cast + read-filter one featuremap VCF into a Parquet file (rows in file order).
    Filter(FilterArgs),
}

#[derive(clap::Args, Clone)]
struct FilterArgs {
    /// Input bgzipped single-sample featuremap VCF (a snvfind shard or a whole featuremap)
    #[arg(long = "input", alias = "in")]
    input: String,
    /// Output Parquet
    #[arg(long = "output", alias = "out")]
    output: String,
    /// Read filters JSON (same format / semantics as featuremap_to_dataframe --read-filters-json)
    #[arg(long)]
    read_filters_json: Option<String>,
    /// Key in the read filters JSON (whole JSON if omitted)
    #[arg(long)]
    read_filter_json_key: Option<String>,
    /// FORMAT tags to drop (default as featuremap_to_dataframe: GT AD X_TCM)
    #[arg(long, num_args = 0.., default_values_t = vec!["GT".to_string(), "AD".to_string(), "X_TCM".to_string()])]
    drop_format: Vec<String>,
    /// INFO tags to drop
    #[arg(long, num_args = 0..)]
    drop_info: Vec<String>,
    /// Only records whose POS lies in this region (chr, chr:start or chr:start-end; 1-based inclusive; needs an index)
    #[arg(long)]
    region: Option<String>,
    /// Parse/filter worker threads
    #[arg(long, default_value_t = 2)]
    threads: usize,
    /// Extra BGZF decompression threads (htslib thread pool; 0 = decompress on the reading thread)
    #[arg(long, default_value_t = 1)]
    io_threads: usize,
    /// VCF lines per work batch
    #[arg(long, default_value_t = 2048)]
    batch_lines: usize,
    /// Parquet row-group size (rows)
    #[arg(long, default_value_t = 262_144)]
    row_group_size: usize,
}

/// A region restriction with `bcftools query -r ... --regions-overlap 0` semantics (POS within [start, end]).
#[derive(Clone, Debug)]
struct Region {
    contig: Vec<u8>,
    beg0: i64, // 0-based inclusive
    end0: i64, // 0-based inclusive
}

fn parse_region(s: &str) -> Result<Region> {
    let (name, range) = match s.rfind(':') {
        Some(i) => (&s[..i], Some(&s[i + 1..])),
        None => (s, None),
    };
    let num = |x: &str| -> Result<i64> { x.replace(',', "").parse::<i64>().map_err(|e| anyhow!("bad region {s:?}: {e}")) };
    let (beg0, end0) = match range {
        None => (0, i64::MAX),
        Some(r) => match r.split_once('-') {
            Some((a, b)) => (num(a)? - 1, if b.is_empty() { i64::MAX } else { num(b)? - 1 }),
            None => (num(r)? - 1, i64::MAX),
        },
    };
    Ok(Region { contig: name.as_bytes().to_vec(), beg0, end0 })
}

/// Column builders for one output batch.
enum Builder {
    I(Int64Builder),
    F(Float64Builder),
    S(StringBuilder),
}

struct Batch {
    builders: Vec<Builder>,
    rows: usize,
}

impl Batch {
    fn new(cols: &[Col]) -> Batch {
        let builders = cols
            .iter()
            .map(|c| match c.kind {
                Kind::Int => Builder::I(Int64Builder::with_capacity(1024)),
                Kind::Float => Builder::F(Float64Builder::with_capacity(1024)),
                Kind::Str | Kind::Enum(_) => Builder::S(StringBuilder::with_capacity(1024, 16 * 1024)),
            })
            .collect();
        Batch { builders, rows: 0 }
    }

    fn push(&mut self, ex: &Extractor, c: usize, cell: Cell) {
        match (&mut self.builders[c], cell) {
            (Builder::I(b), Cell::I(v)) => b.append_value(v),
            (Builder::F(b), Cell::F(v)) => b.append_value(v),
            (Builder::S(b), Cell::S(o, l)) => {
                // SAFETY: validated UTF-8 at extraction
                b.append_value(unsafe { std::str::from_utf8_unchecked(ex.bytes(o, l)) })
            }
            (Builder::S(b), Cell::E(i)) => b.append_value(unsafe { std::str::from_utf8_unchecked(ex.category(c, i)) }),
            (Builder::S(b), Cell::Null) => b.append_null(),
            (_, cell) => panic!("cell {cell:?} does not match column {}", ex.cols[c].name),
        }
    }

    fn finish(self, schema: &SchemaRef) -> Result<RecordBatch> {
        let arrays: Vec<ArrayRef> = self
            .builders
            .into_iter()
            .map(|b| -> ArrayRef {
                match b {
                    Builder::I(mut b) => Arc::new(b.finish()),
                    Builder::F(mut b) => Arc::new(b.finish()),
                    Builder::S(mut b) => Arc::new(b.finish()),
                }
            })
            .collect();
        Ok(RecordBatch::try_new(schema.clone(), arrays)?)
    }
}

#[derive(Default, Clone, Copy)]
struct Counts {
    records: u64,
    exploded_rows: u64,
    kept_rows: u64,
    outside_grid: u64,
}

struct Worker {
    hdr: hts::Header,
    rec: Record,
    line: KString,
    ex: Extractor,
    filter: Filter,
    region: Option<Region>,
    keep: Vec<bool>,
    /// Contigs featuremap_to_dataframe windows over (alphanumeric `##contig` IDs with a length) -> length.
    grid: Arc<HashMap<Vec<u8>, i64>>,
    grid_cache: (i32, Option<i64>),
}

impl Worker {
    /// Process one VCF text line, appending the kept rows to `out`.
    fn line(&mut self, bytes: &[u8], out: &mut Batch, counts: &mut Counts) -> Result<()> {
        self.line.set(bytes);
        self.rec.parse(&mut self.line, &self.hdr)?;
        let rec = self.rec.rec;
        if let Some(reg) = &self.region {
            // SAFETY: parsed record.
            let (rid, pos) = unsafe { ((*rec).rid, (*rec).pos) };
            if self.hdr.contig_name(rid) != reg.contig.as_slice() || pos < reg.beg0 || pos > reg.end0 {
                return Ok(());
            }
        }
        counts.records += 1;
        // The Python path only queries windows over the grid contigs (1..=length): it never reads (or fails on)
        // other records, so skip them before any value is looked at.
        // SAFETY: parsed record.
        let (rid, pos) = unsafe { ((*rec).rid, (*rec).pos) };
        if self.grid_cache.0 != rid {
            self.grid_cache = (rid, self.grid.get(self.hdr.contig_name(rid)).copied());
        }
        match self.grid_cache.1 {
            Some(len) if pos < len => {}
            _ => {
                counts.outside_grid += 1;
                return Ok(());
            }
        }
        let ex = &mut self.ex;
        ex.begin(rec)?;
        let n_rows = ex.n_rows;
        counts.exploded_rows += n_rows as u64;

        // Python casts every column of every row it reads before filtering, so a value it cannot cast fails the
        // run even on a row the filters drop: extract (= validate) every column before evaluating any rule.
        for c in 0..ex.cols.len() {
            ex.ensure(&self.hdr, rec, c)?;
        }
        // Record-level rules (only non-list columns): one evaluation decides every exploded row.
        for &ri in &self.filter.record_rules {
            if eval(&self.filter.rules[ri], ex, 0) != Some(true) {
                return Ok(());
            }
        }
        self.keep.clear();
        let mut any = false;
        for r in 0..n_rows {
            let mut k = true;
            for &ri in &self.filter.row_rules {
                if eval(&self.filter.rules[ri], ex, r) != Some(true) {
                    k = false;
                    break;
                }
            }
            any |= k;
            self.keep.push(k);
        }
        if !any {
            return Ok(());
        }
        for r in 0..n_rows {
            if !self.keep[r] {
                continue;
            }
            for c in 0..ex.cols.len() {
                let cell = ex.get(c, r);
                out.push(ex, c, cell);
            }
            out.rows += 1;
            counts.kept_rows += 1;
        }
        Ok(())
    }
}

struct WorkItem {
    seq: u64,
    data: Vec<u8>,
    ends: Vec<usize>,
}

fn run_filter(args: FilterArgs) -> Result<()> {
    let t0 = Instant::now();
    let mut reader = VcfReader::open(&args.input, args.io_threads)?;
    let text = reader.header.text()?;
    let samples = reader.header.sample_names();
    if samples.is_empty() {
        bail!("VCF file '{}' contains no samples", args.input);
    }
    if samples.len() > 1 {
        bail!("featuremap-rs supports single-sample featuremaps only ({} samples)", samples.len());
    }
    let cols = build_columns(&reader.header, &text, &args.drop_info, &args.drop_format)?;

    let (rules, filters_json) = match &args.read_filters_json {
        Some(p) => {
            let txt = std::fs::read_to_string(p).with_context(|| format!("File not found: {p}"))?;
            let rules = load_rules(&txt, args.read_filter_json_key.as_deref())?;
            (rules.clone(), Value::Array(rules))
        }
        None => (Vec::new(), Value::Null),
    };
    let probe = Extractor::new(cols.clone());
    let filter = compile(&rules, &cols, &probe)?;
    drop(probe);
    eprintln!(
        "featuremap-rs {VERSION}: {} columns, {} read-filter rule(s) ({} record-level), input {}",
        cols.len(),
        filter.rules.len(),
        filter.record_rules.len(),
        args.input
    );

    let grid: Arc<HashMap<Vec<u8>, i64>> =
        Arc::new(contigs(&text).into_iter().map(|(name, len)| (name.into_bytes(), len as i64)).collect());
    if grid.is_empty() {
        bail!("No suitable ##contig lines found in VCF header");
    }
    let region = match &args.region {
        Some(r) => {
            reader.set_region(&args.input, r)?;
            Some(parse_region(r)?)
        }
        None => None,
    };

    // Arrow schema: Python column order; Enum columns as strings.
    let fields: Vec<Field> = cols
        .iter()
        .map(|c| {
            let dt = match c.kind {
                Kind::Int => DataType::Int64,
                Kind::Float => DataType::Float64,
                Kind::Str | Kind::Enum(_) => DataType::Utf8,
            };
            Field::new(&c.name, dt, true)
        })
        .collect();
    let schema: SchemaRef = Arc::new(Schema::new(fields));

    let n_workers = args.threads.max(1);
    let (work_tx, work_rx) = crossbeam_channel::bounded::<WorkItem>(n_workers * 4);
    let (res_tx, res_rx) = crossbeam_channel::bounded::<(u64, Result<(RecordBatch, Counts)>)>(n_workers * 4);

    let mut handles = Vec::new();
    for _ in 0..n_workers {
        let mut w = Worker {
            hdr: reader.header.dup()?,
            rec: Record::new()?,
            line: KString::new(),
            ex: Extractor::new(cols.clone()),
            filter: filter.clone(),
            region: region.clone(),
            keep: Vec::new(),
            grid: grid.clone(),
            grid_cache: (-1, None),
        };
        let rx = work_rx.clone();
        let tx = res_tx.clone();
        let cols_w = cols.clone();
        let schema_w = schema.clone();
        handles.push(std::thread::spawn(move || {
            for item in rx.iter() {
                let mut batch = Batch::new(&cols_w);
                let mut counts = Counts::default();
                let mut start = 0usize;
                let mut res = Ok(());
                for &end in &item.ends {
                    if let Err(e) = w.line(&item.data[start..end], &mut batch, &mut counts) {
                        let line = String::from_utf8_lossy(&item.data[start..end.min(start + 200)]).into_owned();
                        res = Err(e.context(format!("while processing record: {line}")));
                        break;
                    }
                    start = end;
                }
                let out = res.and_then(|_| batch.finish(&schema_w)).map(|b| (b, counts));
                if tx.send((item.seq, out)).is_err() {
                    break;
                }
            }
        }));
    }
    drop(res_tx);

    // Writer thread: re-orders batches by sequence number so the output keeps the file order.
    let out_path = args.output.clone();
    let schema_wr = schema.clone();
    let row_group = args.row_group_size;
    let writer = std::thread::spawn(move || -> Result<(ArrowWriter<File>, Counts)> {
        let file = File::create(&out_path).with_context(|| format!("cannot create {out_path}"))?;
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(1)?))
            .set_max_row_group_size(row_group)
            .build();
        let mut w = ArrowWriter::try_new(file, schema_wr, Some(props))?;
        let mut pending: BTreeMap<u64, (RecordBatch, Counts)> = BTreeMap::new();
        let mut next = 0u64;
        let mut total = Counts::default();
        let mut first_err: Option<anyhow::Error> = None;
        for (seq, res) in res_rx.iter() {
            match res {
                Ok(v) => {
                    pending.insert(seq, v);
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    continue;
                }
            }
            while let Some((b, c)) = pending.remove(&next) {
                if b.num_rows() > 0 {
                    w.write(&b)?;
                }
                total.records += c.records;
                total.exploded_rows += c.exploded_rows;
                total.kept_rows += c.kept_rows;
                total.outside_grid += c.outside_grid;
                next += 1;
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        if !pending.is_empty() {
            bail!("internal error: {} batches were never written", pending.len());
        }
        Ok((w, total))
    });

    // Reader (this thread): batches of raw lines.
    let mut ks = KString::new();
    let mut seq = 0u64;
    let mut data = Vec::with_capacity(1 << 22);
    let mut ends = Vec::with_capacity(args.batch_lines);
    let mut send_err = false;
    loop {
        let more = reader.next_line(&mut ks)?;
        if more {
            let b = ks.as_bytes();
            if b.first() == Some(&b'#') {
                continue;
            }
            data.extend_from_slice(b);
            ends.push(data.len());
        }
        if (!more && !ends.is_empty()) || ends.len() >= args.batch_lines || data.len() >= (8 << 20) {
            let item = WorkItem { seq, data: std::mem::replace(&mut data, Vec::with_capacity(1 << 22)), ends: std::mem::take(&mut ends) };
            seq += 1;
            if work_tx.send(item).is_err() {
                send_err = true;
                break;
            }
        }
        if !more {
            break;
        }
    }
    drop(work_tx);
    for h in handles {
        h.join().map_err(|_| anyhow!("worker thread panicked"))?;
    }
    let (mut w, total) = writer.join().map_err(|_| anyhow!("writer thread panicked"))??;
    if send_err {
        bail!("workers stopped early");
    }

    let schema_meta: Vec<Value> = cols
        .iter()
        .map(|c| {
            let mut o = json!({"name": c.name, "dtype": c.dtype_name()});
            if let Kind::Enum(cats) = &c.kind {
                o["categories"] = json!(cats);
            }
            o
        })
        .collect();
    let meta = vec![
        ("version", VERSION.to_string()),
        ("input", args.input.clone()),
        ("header", text),
        ("schema", Value::Array(schema_meta).to_string()),
        ("n_records", total.records.to_string()),
        ("n_exploded_rows", total.exploded_rows.to_string()),
        ("n_kept_rows", total.kept_rows.to_string()),
        ("n_records_outside_grid", total.outside_grid.to_string()),
        ("region", args.region.clone().unwrap_or_default()),
        ("read_filters", filters_json.to_string()),
        ("read_filter_json_key", args.read_filter_json_key.clone().unwrap_or_default()),
        ("drop_format", json!(args.drop_format).to_string()),
        ("drop_info", json!(args.drop_info).to_string()),
    ];
    for (k, v) in meta {
        w.append_key_value_metadata(KeyValue::new(format!("{META_PREFIX}{k}"), v));
    }
    w.close()?;
    eprintln!(
        "featuremap-rs: {} records ({} outside the region grid), {} exploded rows -> {} kept rows ({:.2}%) in {:.1}s -> {}",
        total.records,
        total.outside_grid,
        total.exploded_rows,
        total.kept_rows,
        100.0 * total.kept_rows as f64 / (total.exploded_rows.max(1) as f64),
        t0.elapsed().as_secs_f64(),
        args.output
    );
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Filter(a) => run_filter(a),
    };
    if let Err(e) = res {
        eprintln!("featuremap-rs: error: {e:#}");
        std::process::exit(1);
    }
}
