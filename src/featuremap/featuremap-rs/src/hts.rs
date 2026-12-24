//! Thin wrappers over the htslib C API (via `hts-sys`).
//!
//! htslib is used (rather than a pure-Rust VCF parser) on purpose: the Python reference path reads the VCF with
//! `bcftools query`, so the values it sees are the ones htslib parses (its own `hts_str2dbl`, float32 storage) and
//! formats back to text (`kputd`). Linking the same htslib code makes those conversions identical by construction.
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;

use anyhow::{anyhow, bail, Context, Result};
use hts_sys as h;

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn realloc(p: *mut c_void, size: usize) -> *mut c_void;
    fn free(p: *mut c_void);
}

pub const BCF_DT_ID: usize = 0;
pub const BCF_DT_CTG: usize = 1;
pub const BCF_DT_SAMPLE: usize = 2;
pub const BCF_HL_INFO: usize = 1;
pub const BCF_HL_FMT: usize = 2;
pub const BCF_UN_ALL: c_int = 15;

pub const BCF_BT_INT8: c_int = 1;
pub const BCF_BT_INT16: c_int = 2;
pub const BCF_BT_INT32: c_int = 3;
pub const BCF_BT_FLOAT: c_int = 5;
pub const BCF_BT_CHAR: c_int = 7;

pub const FLOAT_MISSING_BITS: u32 = 0x7F80_0001;
pub const FLOAT_VECTOR_END_BITS: u32 = 0x7F80_0002;

/// A malloc-backed `kstring_t` (htslib may realloc/free its buffer).
pub struct KString {
    pub ks: h::kstring_t,
}

// SAFETY: the buffer is exclusively owned.
unsafe impl Send for KString {}

impl KString {
    pub fn new() -> Self {
        KString {
            ks: h::kstring_t {
                l: 0,
                m: 0,
                s: ptr::null_mut(),
            },
        }
    }

    pub fn clear(&mut self) {
        self.ks.l = 0;
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.ks.s.is_null() {
            return &[];
        }
        // SAFETY: htslib keeps l <= m and s valid for m bytes.
        unsafe { std::slice::from_raw_parts(self.ks.s as *const u8, self.ks.l) }
    }

    /// Replace the content with `bytes` (NUL terminated, as kputsn would leave it).
    pub fn set(&mut self, bytes: &[u8]) {
        let need = bytes.len() + 1;
        if self.ks.m < need {
            let new_m = need.next_power_of_two().max(256);
            // SAFETY: realloc of a malloc-ed (or null) pointer.
            let p = unsafe { realloc(self.ks.s as *mut c_void, new_m) } as *mut c_char;
            assert!(!p.is_null(), "out of memory");
            self.ks.s = p;
            self.ks.m = new_m;
        }
        // SAFETY: buffer has room for len + 1 bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.ks.s as *mut u8, bytes.len());
            *self.ks.s.add(bytes.len()) = 0;
        }
        self.ks.l = bytes.len();
    }
}

impl Drop for KString {
    fn drop(&mut self) {
        if !self.ks.s.is_null() {
            // SAFETY: malloc-ed by us or by htslib.
            unsafe { free(self.ks.s as *mut c_void) };
            self.ks.s = ptr::null_mut();
        }
    }
}

/// Format a double exactly as htslib's `kputd` does (what `bcftools query` prints for Float values).
pub fn kputd(d: f64, ks: &mut KString) {
    ks.clear();
    // SAFETY: valid kstring.
    unsafe {
        h::kputd(d, &mut ks.ks);
    }
}

/// An owned header pointer.
pub struct Header {
    pub hdr: *mut h::bcf_hdr_t,
}

// SAFETY: each worker owns its own duplicated header; it is only read (vcf_parse does not modify a header that
// already defines every tag/contig, and per-worker copies make even that case safe).
unsafe impl Send for Header {}

impl Header {
    pub fn dup(&self) -> Result<Header> {
        // SAFETY: valid header.
        let p = unsafe { h::bcf_hdr_dup(self.hdr) };
        if p.is_null() {
            bail!("bcf_hdr_dup failed");
        }
        Ok(Header { hdr: p })
    }

    /// The header as htslib formats it (what `bcftools view -h` prints, minus its own version lines).
    pub fn text(&self) -> Result<String> {
        let mut ks = KString::new();
        // SAFETY: valid header + kstring.
        let ret = unsafe { h::bcf_hdr_format(self.hdr, 0, &mut ks.ks) };
        if ret < 0 {
            bail!("bcf_hdr_format failed");
        }
        String::from_utf8(ks.as_bytes().to_vec()).context("VCF header is not valid UTF-8")
    }

    pub fn nsamples(&self) -> i32 {
        // SAFETY: valid header.
        unsafe { (*self.hdr).n[BCF_DT_SAMPLE] }
    }

    pub fn sample_names(&self) -> Vec<String> {
        let n = self.nsamples();
        let mut out = Vec::with_capacity(n.max(0) as usize);
        for i in 0..n {
            // SAFETY: samples has n entries.
            let s = unsafe { CStr::from_ptr(*(*self.hdr).samples.add(i as usize)) };
            out.push(s.to_string_lossy().into_owned());
        }
        out
    }

    /// Header dictionary id of a tag (`BCF_DT_ID`), -1 if unknown.
    pub fn tag_id(&self, name: &str) -> i32 {
        let c = CString::new(name).expect("tag name with NUL");
        // SAFETY: valid header + C string.
        unsafe { h::bcf_hdr_id2int(self.hdr, BCF_DT_ID as c_int, c.as_ptr()) }
    }

    /// `bcf_hdr_idinfo_exists(hdr, hl, id)`.
    pub fn idinfo_exists(&self, hl: usize, id: i32) -> bool {
        if id < 0 {
            return false;
        }
        // SAFETY: id < n[BCF_DT_ID] for ids returned by bcf_hdr_id2int.
        unsafe {
            let n = (*self.hdr).n[BCF_DT_ID];
            if id >= n {
                return false;
            }
            let pair = (*self.hdr).id[BCF_DT_ID].add(id as usize);
            let val = (*pair).val;
            if val.is_null() {
                return false;
            }
            !(*val).hrec[hl].is_null()
        }
    }

    /// The BCF value type htslib stores for a tag (`bcf_hdr_id2type`): 0=Flag, 1=Integer, 2=Float, 3=String.
    pub fn id2type(&self, hl: usize, id: i32) -> u32 {
        // SAFETY: id validated by idinfo_exists by the caller.
        unsafe {
            let pair = (*self.hdr).id[BCF_DT_ID].add(id as usize);
            (((*(*pair).val).info[hl] >> 4) & 0xf) as u32
        }
    }

    pub fn contig_name(&self, rid: i32) -> &[u8] {
        // SAFETY: rid comes from a parsed record.
        unsafe {
            let pair = (*self.hdr).id[BCF_DT_CTG].add(rid as usize);
            CStr::from_ptr((*pair).key).to_bytes()
        }
    }
}

impl Drop for Header {
    fn drop(&mut self) {
        if !self.hdr.is_null() {
            // SAFETY: owned header.
            unsafe { h::bcf_hdr_destroy(self.hdr) };
        }
    }
}

/// An owned `bcf1_t`.
pub struct Record {
    pub rec: *mut h::bcf1_t,
}

// SAFETY: exclusively owned by one worker.
unsafe impl Send for Record {}

impl Record {
    pub fn new() -> Result<Record> {
        // SAFETY: plain allocation.
        let p = unsafe { h::bcf_init() };
        if p.is_null() {
            bail!("bcf_init failed");
        }
        Ok(Record { rec: p })
    }

    /// Parse one VCF text line (as `bcftools query` would read it) and unpack everything.
    pub fn parse(&mut self, line: &mut KString, hdr: &Header) -> Result<()> {
        // SAFETY: valid pointers; vcf_parse tokenises `line` in place.
        unsafe {
            (*self.rec).max_unpack = 0;
            let ret = h::vcf_parse(&mut line.ks, hdr.hdr, self.rec);
            if ret < 0 || (*self.rec).errcode != 0 {
                bail!("htslib failed to parse a VCF record (vcf_parse={ret}, errcode={})", (*self.rec).errcode);
            }
            if h::bcf_unpack(self.rec, BCF_UN_ALL) < 0 {
                bail!("bcf_unpack failed");
            }
        }
        Ok(())
    }
}

impl Drop for Record {
    fn drop(&mut self) {
        if !self.rec.is_null() {
            // SAFETY: owned record.
            unsafe { h::bcf_destroy(self.rec) };
        }
    }
}

/// A bgzipped VCF opened for sequential (or index-restricted) line reading.
pub struct VcfReader {
    fp: *mut h::htsFile,
    pub header: Header,
    tbx: *mut h::tbx_t,
    itr: *mut h::hts_itr_t,
}

impl VcfReader {
    pub fn open(path: &str, io_threads: usize) -> Result<VcfReader> {
        let cpath = CString::new(path)?;
        let mode = CString::new("r")?;
        // SAFETY: valid C strings.
        let fp = unsafe { h::hts_open(cpath.as_ptr(), mode.as_ptr()) };
        if fp.is_null() {
            bail!("failed to open {path}");
        }
        if io_threads > 0 {
            // SAFETY: valid file.
            unsafe { h::hts_set_threads(fp, io_threads as c_int) };
        }
        // SAFETY: valid file.
        let hdr = unsafe { h::bcf_hdr_read(fp) };
        if hdr.is_null() {
            // SAFETY: valid file.
            unsafe { h::hts_close(fp) };
            bail!("failed to read the VCF header of {path}");
        }
        Ok(VcfReader {
            fp,
            header: Header { hdr },
            tbx: ptr::null_mut(),
            itr: ptr::null_mut(),
        })
    }

    /// Restrict reading to the records the tabix/CSI index returns for `region` (htslib region syntax).
    /// The caller still has to apply the POS-in-region test (`bcftools query -r ... --regions-overlap 0`).
    pub fn set_region(&mut self, path: &str, region: &str) -> Result<()> {
        let cpath = CString::new(path)?;
        let creg = CString::new(region)?;
        // SAFETY: valid C strings; tbx/itr owned by self.
        unsafe {
            self.tbx = h::tbx_index_load(cpath.as_ptr());
            if self.tbx.is_null() {
                bail!("could not load a tabix/CSI index for {path} (needed for --region)");
            }
            self.itr = h::hts_itr_querys(
                (*self.tbx).idx,
                creg.as_ptr(),
                Some(tbx_name2id_cb),
                self.tbx as *mut c_void,
                Some(h::hts_itr_query),
                Some(h::tbx_readrec),
            );
        }
        // A contig absent from the index yields no iterator: bcftools then emits nothing for the region.
        Ok(())
    }

    /// Read the next record line into `ks`. Returns false at EOF.
    pub fn next_line(&mut self, ks: &mut KString) -> Result<bool> {
        // SAFETY: valid file/iterator/kstring.
        let ret = unsafe {
            if !self.tbx.is_null() {
                if self.itr.is_null() {
                    return Ok(false);
                }
                let bgzf = h::hts_get_bgzfp(self.fp);
                h::hts_itr_next(bgzf, self.itr, &mut ks.ks as *mut h::kstring_t as *mut c_void, self.tbx as *mut c_void)
            } else {
                h::hts_getline(self.fp, 2 /* KS_SEP_LINE */, &mut ks.ks)
            }
        };
        if ret >= 0 {
            return Ok(true);
        }
        if ret == -1 {
            return Ok(false);
        }
        Err(anyhow!("error reading the VCF (htslib return code {ret})"))
    }
}

unsafe extern "C" fn tbx_name2id_cb(tbx: *mut c_void, ss: *const c_char) -> c_int {
    h::tbx_name2id(tbx as *mut h::tbx_t, ss)
}

impl Drop for VcfReader {
    fn drop(&mut self) {
        // SAFETY: owned handles.
        unsafe {
            if !self.itr.is_null() {
                h::hts_itr_destroy(self.itr);
            }
            if !self.tbx.is_null() {
                h::tbx_destroy(self.tbx);
            }
            if !self.fp.is_null() {
                h::hts_close(self.fp);
            }
        }
        // header dropped by its own Drop (after the file, which does not own it)
    }
}

/// Allocate a malloc-backed buffer (kept for symmetry with htslib's own allocations).
#[allow(dead_code)]
pub fn alloc_bytes(n: usize) -> *mut u8 {
    // SAFETY: plain malloc.
    unsafe { malloc(n) as *mut u8 }
}
