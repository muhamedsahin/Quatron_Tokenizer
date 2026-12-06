//! `quatron_tokenizer._quatron`: PyO3 bağlayıcısı (`abi3`, Python >= 3.11).
//!
//! * Büyük diziler sıfır kopya [`Buffer`] nesneleri olarak döner (`numpy.asarray(buf)` kopyalamaz).
//! * Toplu kodlama, vektörleme ve korpus işlemleri `py.detach(...)` ile GIL serbest çalışır.

use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};
use quatron_core::channels::{registry_hash, CHANNELS, UNCH};
use quatron_core::control::{
    BOS, CHAT_ASSISTANT, CHAT_SYSTEM, CHAT_USER, CLS, EOS, EOT, EXTRA_7, FIM_MIDDLE, FIM_PAD,
    FIM_PREFIX, FIM_SUFFIX, MASK, PAD, SEP, UNK,
};
use quatron_core::router::{DomainHint, Route};
use quatron_core::shard::{self, CorpusConfig, ShardSampler as CoreSampler};
use quatron_core::stream::{Stream as CoreStream, StreamOptions};
use quatron_core::tokenizer::{Doc, QuatronTokenizer as CoreTok, VectorOptions};
use quatron_core::unified::{UnifiedVocab as CoreVocab, TARGETS};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Sıfır kopya salt-okunur sayısal tampon (Python Buffer Protocol)
// ---------------------------------------------------------------------------

enum Data {
    U8(Vec<u8>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    Bool(Vec<u8>),
}

/// Salt okunur, sıfır kopyalı sayısal tampon (`numpy.asarray(buf)` doğrudan bellek görünümü açar).
#[pyclass(module = "quatron_tokenizer._quatron", frozen)]
pub struct Buffer {
    data: Data,
    shape: Box<[isize]>,
    strides: Box<[isize]>,
}

impl Buffer {
    fn new(data: Data, shape: &[usize]) -> Buffer {
        let item = match &data {
            Data::U8(_) | Data::Bool(_) => 1,
            Data::U32(_) => 4,
            Data::U64(_) => 8,
        } as isize;
        let mut strides = vec![0isize; shape.len()];
        let mut acc = item;
        for i in (0..shape.len()).rev() {
            strides[i] = acc;
            acc *= shape[i] as isize;
        }
        Buffer {
            data,
            shape: shape.iter().map(|&x| x as isize).collect(),
            strides: strides.into(),
        }
    }

    fn u8(v: Vec<u8>, shape: &[usize]) -> Buffer {
        Buffer::new(Data::U8(v), shape)
    }

    fn u32_1d(v: Vec<u32>) -> Buffer {
        let n = v.len();
        Buffer::new(Data::U32(v), &[n])
    }

    fn u32_nd(v: Vec<u32>, shape: &[usize]) -> Buffer {
        Buffer::new(Data::U32(v), shape)
    }

    fn u64_1d(v: Vec<u64>) -> Buffer {
        let n = v.len();
        Buffer::new(Data::U64(v), &[n])
    }

    fn bools(v: Vec<u8>) -> Buffer {
        let n = v.len();
        Buffer::new(Data::Bool(v), &[n])
    }

    fn raw(&self) -> (*const c_void, usize, isize, &'static CStr) {
        match &self.data {
            Data::U8(v) => (v.as_ptr() as _, v.len(), 1, c"B"),
            Data::U32(v) => (v.as_ptr() as _, v.len() * 4, 4, c"I"),
            Data::U64(v) => (v.as_ptr() as _, v.len() * 8, 8, c"Q"),
            Data::Bool(v) => (v.as_ptr() as _, v.len(), 1, c"?"),
        }
    }
}

#[pymethods]
impl Buffer {
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("görünüm boş"));
        }
        if (flags & ffi::PyBUF_WRITABLE) == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("tampon salt okunur"));
        }
        let me = slf.get();
        let (ptr, len, item, fmt) = me.raw();
        unsafe {
            (*view).buf = ptr as *mut c_void;
            (*view).len = len as isize;
            (*view).readonly = 1;
            (*view).itemsize = item;
            (*view).format = if (flags & ffi::PyBUF_FORMAT) == ffi::PyBUF_FORMAT {
                fmt.as_ptr() as *mut c_char
            } else {
                std::ptr::null_mut()
            };
            if (flags & ffi::PyBUF_ND) == ffi::PyBUF_ND {
                (*view).ndim = me.shape.len() as c_int;
                (*view).shape = me.shape.as_ptr() as *mut isize;
            } else {
                (*view).ndim = 1;
                (*view).shape = std::ptr::null_mut();
            }
            (*view).strides = if (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES {
                me.strides.as_ptr() as *mut isize
            } else {
                std::ptr::null_mut()
            };
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
            (*view).obj = slf.into_any().into_ptr();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {}

    fn __len__(&self) -> usize {
        self.shape.first().copied().unwrap_or(0) as usize
    }

    #[getter]
    fn shape(&self) -> Vec<isize> {
        self.shape.to_vec()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        match self.data {
            Data::U8(_) => "uint8",
            Data::U32(_) => "uint32",
            Data::U64(_) => "uint64",
            Data::Bool(_) => "bool",
        }
    }

    fn tolist(&self) -> Vec<i64> {
        match &self.data {
            Data::U8(v) | Data::Bool(v) => v.iter().map(|&x| x as i64).collect(),
            Data::U32(v) => v.iter().map(|&x| x as i64).collect(),
            Data::U64(v) => v.iter().map(|&x| x as i64).collect(),
        }
    }

    fn __repr__(&self) -> String {
        format!("Buffer(dtype={}, shape={:?})", self.dtype(), self.shape)
    }
}

// ---------------------------------------------------------------------------
// Yardımcılar
// ---------------------------------------------------------------------------

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn input_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(s.to_str()?.as_bytes().to_vec());
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(b.as_bytes().to_vec());
    }
    obj.extract::<Vec<u8>>()
        .map_err(|_| PyValueError::new_err("str ya da bytes bekleniyor"))
}

fn parse_hint(domain: Option<&str>) -> PyResult<DomainHint> {
    match domain {
        None | Some("auto") => Ok(DomainHint::Auto),
        Some(s) => DomainHint::parse(s).ok_or_else(|| PyValueError::new_err(format!("bilinmeyen alan '{s}'"))),
    }
}

fn parse_route(route: Option<&str>) -> PyResult<Route> {
    match route {
        None | Some("en") => Ok(Route::En),
        Some("tr") => Ok(Route::Tr),
        Some("math") => Ok(Route::Math),
        Some("think_open") => Ok(Route::ThinkOpen),
        Some("think_close") => Ok(Route::ThinkClose),
        Some(s) => {
            let l = codex_core::Lang::from_name(s)
                .ok_or_else(|| PyValueError::new_err(format!("bilinmeyen rota '{s}'")))?;
            Ok(Route::Code(l))
        }
    }
}

// ---------------------------------------------------------------------------
// UnifiedVocab
// ---------------------------------------------------------------------------

/// Birleşik çok-alanlı sözlük (`65,536` / `81,920` / `97,920`, `128` hizalı).
#[pyclass(module = "quatron_tokenizer._quatron", frozen)]
pub struct UnifiedVocab {
    inner: Arc<CoreVocab>,
}

#[pymethods]
impl UnifiedVocab {
    /// Gömülü üç sözlükten seçilen hedef boyutta (`65536 | 81920 | 97920`) birleşik sözlük kurar.
    #[staticmethod]
    #[pyo3(signature = (target=81920))]
    fn build_builtin(py: Python<'_>, target: u32) -> PyResult<Self> {
        let (uv, _) = py.detach(|| CoreVocab::build_builtin(target)).map_err(err)?;
        Ok(UnifiedVocab { inner: Arc::new(uv) })
    }

    /// JSON dosyasından birleşik sözlük yükler.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let uv = CoreVocab::load(Path::new(path)).map_err(err)?;
        Ok(UnifiedVocab { inner: Arc::new(uv) })
    }

    /// JSON dosyasına kaydeder.
    fn save(&self, path: &str) -> PyResult<()> {
        self.inner.save(Path::new(path)).map_err(err)
    }

    /// Yedek (`reserved`) yuvalar için `True` olan sıfır kopya `bool` maskesi.
    fn reserved_mask(&self) -> Buffer {
        Buffer::bools(self.inner.reserved_mask())
    }

    fn decode<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
        let out = self.inner.decode(&ids).map_err(err)?;
        Ok(PyBytes::new(py, &out))
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    fn token_bytes<'py>(&self, py: Python<'py>, id: u32) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.inner.surface(id))
    }

    #[getter]
    fn size(&self) -> u32 {
        self.inner.size
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn hash(&self) -> String {
        self.inner.hash.clone()
    }

    #[getter]
    fn think_open_id(&self) -> Option<u32> {
        self.inner.think_open_id()
    }

    #[getter]
    fn think_close_id(&self) -> Option<u32> {
        self.inner.think_close_id()
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let s = self.inner.stats();
        d.set_item("size", s.size)?;
        d.set_item("content_rows", s.content_rows)?;
        d.set_item("introduced", s.introduced.to_vec())?;
        d.set_item("reserved", s.reserved.to_vec())?;
        d.set_item("shared_rows", s.shared_rows)?;
        d.set_item("used_by", s.used_by.to_vec())?;
        Ok(d)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        let s = self.inner.stats();
        format!(
            "UnifiedVocab(name='{}', size={}, shared={}, hash='{}')",
            self.inner.name,
            self.inner.size,
            s.shared_rows,
            &self.inner.hash[..12]
        )
    }
}

// ---------------------------------------------------------------------------
// QuatronTokenizer
// ---------------------------------------------------------------------------

/// Tek çatı QuatronTokenizer (KoktenV2 TR + Codex 22-dil Kod/Math + English EN).
#[pyclass(module = "quatron_tokenizer._quatron", frozen)]
pub struct QuatronTokenizer {
    tok: CoreTok,
}

#[pymethods]
impl QuatronTokenizer {
    #[new]
    #[pyo3(signature = (vocab_path=None, target=None))]
    fn new(py: Python<'_>, vocab_path: Option<&str>, target: Option<u32>) -> PyResult<Self> {
        let tok = py
            .detach(|| -> quatron_core::Result<CoreTok> {
                if let Some(p) = vocab_path {
                    CoreTok::from_unified_file(Path::new(p))
                } else if let Some(t) = target {
                    CoreTok::from_builtin_target(t)
                } else {
                    Ok(CoreTok::builtin())
                }
            })
            .map_err(err)?;
        Ok(QuatronTokenizer { tok })
    }

    #[staticmethod]
    fn from_target(py: Python<'_>, target: u32) -> PyResult<Self> {
        let tok = py.detach(|| CoreTok::from_builtin_target(target)).map_err(err)?;
        Ok(QuatronTokenizer { tok })
    }

    /// Belgeyi birleşik kimlik listesine kodlar.
    #[pyo3(signature = (data, domain=None))]
    fn encode(&self, py: Python<'_>, data: &Bound<'_, PyAny>, domain: Option<&str>) -> PyResult<Vec<u32>> {
        let b = input_bytes(data)?;
        let h = parse_hint(domain)?;
        Ok(py.detach(|| self.tok.encode_ids(&b, h)))
    }

    /// Sıfır kopya `uint32` tampon döndürür (`numpy.asarray(...)` ile kopyasız görünüm).
    #[pyo3(signature = (data, domain=None))]
    fn encode_np(&self, py: Python<'_>, data: &Bound<'_, PyAny>, domain: Option<&str>) -> PyResult<Buffer> {
        let b = input_bytes(data)?;
        let h = parse_hint(domain)?;
        Ok(Buffer::u32_1d(py.detach(|| self.tok.encode_ids(&b, h))))
    }

    /// GIL serbest, `rayon` paralel toplu kodlama: `(ids: uint32[N], offsets: uint64[B+1])`.
    #[pyo3(signature = (docs, domain=None, domains=None))]
    fn encode_batch(
        &self,
        py: Python<'_>,
        docs: Vec<Bound<'_, PyAny>>,
        domain: Option<&str>,
        domains: Option<Vec<String>>,
    ) -> PyResult<(Buffer, Buffer)> {
        if let Some(ref ds) = domains {
            if ds.len() != docs.len() {
                return Err(PyValueError::new_err("domains uzunluğu docs ile aynı olmalı"));
            }
        }
        let mut flat: Vec<u8> = Vec::with_capacity(docs.len() * 512);
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(docs.len());
        for obj in &docs {
            let s0 = flat.len();
            if let Ok(b) = obj.cast::<PyBytes>() {
                flat.extend_from_slice(b.as_bytes());
            } else if let Ok(s) = obj.cast::<PyString>() {
                flat.extend_from_slice(s.to_str()?.as_bytes());
            } else {
                flat.extend_from_slice(&input_bytes(obj)?);
            }
            spans.push((s0, flat.len()));
        }
        let mut hints = Vec::with_capacity(spans.len());
        match &domains {
            Some(v) => {
                for s in v {
                    hints.push(parse_hint(Some(s.as_str()))?);
                }
            }
            None => {
                let d = parse_hint(domain)?;
                hints.resize(spans.len(), d);
            }
        }
        let (ids, off) = py.detach(|| {
            let ds: Vec<Doc<'_>> = spans
                .iter()
                .zip(&hints)
                .map(|(&(a, b), &h)| Doc::with_hint(&flat[a..b], h))
                .collect();
            self.tok.encode_batch_flat(&ds)
        });
        Ok((Buffer::u32_1d(ids), Buffer::u64_1d(off)))
    }

    /// `%100` bayt kayıpsız çözümleme (kontrol kimlikleri `0..16` atlanır).
    fn decode<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
        let out = self.tok.decode(&ids).map_err(err)?;
        Ok(PyBytes::new(py, &out))
    }

    /// Kimlikler + aralıklar + alan kodları + `T × UNCH` kanal tensörü (tümü sıfır kopya `Buffer`).
    #[pyo3(signature = (data, domain=None, bos=false, eos=false))]
    fn encode_vectors<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        domain: Option<&str>,
        bos: bool,
        eos: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = input_bytes(data)?;
        let h = parse_hint(domain)?;
        let v = py.detach(|| self.tok.encode_vectors(&b, h, VectorOptions { bos, eos }));
        let t = v.ids.len();
        let domains: Vec<u8> = v.routes.iter().map(|r| r.domain_id() as u8).collect();
        let un = v.units.len();
        let (mut us, mut ue, mut ud, mut uk, mut ua) = (
            Vec::with_capacity(un),
            Vec::with_capacity(un),
            Vec::with_capacity(un),
            Vec::with_capacity(un),
            Vec::with_capacity(un),
        );
        for u in &v.units {
            us.push(u.start);
            ue.push(u.end);
            ud.push(u.domain as u8);
            uk.push(u.kind);
            ua.push(u.available_at);
        }
        let d = PyDict::new(py);
        d.set_item("ids", Buffer::u32_1d(v.ids))?;
        d.set_item("start", Buffer::u64_1d(v.start))?;
        d.set_item("end", Buffer::u64_1d(v.end))?;
        d.set_item("domain_id", Buffer::u8(domains, &[t]))?;
        d.set_item("value", Buffer::u8(v.value, &[t, UNCH]))?;
        d.set_item("status", Buffer::u8(v.status, &[t, UNCH]))?;
        d.set_item("unit_start", Buffer::u64_1d(us))?;
        d.set_item("unit_end", Buffer::u64_1d(ue))?;
        d.set_item("unit_domain", Buffer::u8(ud, &[un]))?;
        d.set_item("unit_kind", Buffer::u8(uk, &[un]))?;
        d.set_item("unit_available_at", Buffer::u32_1d(ua))?;
        Ok(d)
    }

    #[getter]
    fn vocab(&self) -> UnifiedVocab {
        UnifiedVocab { inner: self.tok.vocab_arc() }
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.tok.vocab_size()
    }

    #[getter]
    fn vocab_hash(&self) -> String {
        self.tok.vocab().hash.clone()
    }

    #[getter]
    fn plan_hash(&self) -> String {
        self.tok.plan_hash().to_string()
    }

    #[getter]
    fn think_open_id(&self) -> Option<u32> {
        self.tok.vocab().think_open_id()
    }

    #[getter]
    fn think_close_id(&self) -> Option<u32> {
        self.tok.vocab().think_close_id()
    }

    fn __repr__(&self) -> String {
        format!(
            "QuatronTokenizer(vocab='{}', size={}, hash='{}')",
            self.tok.vocab().name,
            self.tok.vocab_size(),
            &self.tok.vocab().hash[..12]
        )
    }
}

// ---------------------------------------------------------------------------
// Stream
// ---------------------------------------------------------------------------

/// Nedensel akış: `push_bytes`, `finish_document`, `observe_token`, `checkpoint`, `restore`.
#[pyclass(module = "quatron_tokenizer._quatron")]
pub struct Stream {
    s: CoreStream,
}

#[pymethods]
impl Stream {
    #[new]
    #[pyo3(signature = (tokenizer, domain=None, bos=false, eos=false))]
    fn new(tokenizer: &QuatronTokenizer, domain: Option<&str>, bos: bool, eos: bool) -> PyResult<Self> {
        let h = parse_hint(domain)?;
        Ok(Stream {
            s: CoreStream::new(&tokenizer.tok, h, StreamOptions { bos, eos }),
        })
    }

    fn push_bytes(&mut self, data: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
        let b = input_bytes(data)?;
        let mut out = Vec::new();
        self.s.push_bytes(&b, &mut out).map_err(err)?;
        Ok(out)
    }

    fn finish_document(&mut self) -> PyResult<Vec<u32>> {
        let mut out = Vec::new();
        self.s.finish_document(&mut out).map_err(err)?;
        Ok(out)
    }

    #[pyo3(signature = (domain=None))]
    fn reset_document(&mut self, domain: Option<&str>) -> PyResult<()> {
        let h = parse_hint(domain)?;
        self.s.reset_document(h);
        Ok(())
    }

    #[pyo3(signature = (id, route=None))]
    fn observe_token<'py>(&mut self, py: Python<'py>, id: u32, route: Option<&str>) -> PyResult<Bound<'py, PyDict>> {
        let r = parse_route(route)?;
        let obs = self.s.observe_token(id, r);
        let d = PyDict::new(py);
        d.set_item("value", PyBytes::new(py, &obs.row.value))?;
        d.set_item("status", PyBytes::new(py, &obs.row.status))?;
        let units: Vec<(u64, u64, u8, u8, u32)> = obs
            .units
            .iter()
            .map(|u| (u.start, u.end, u.domain as u8, u.kind, u.available_at))
            .collect();
        d.set_item("units", units)?;
        Ok(d)
    }

    fn observe_finish<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<(u64, u64, u8, u8, u32)>> {
        let _ = py;
        Ok(self
            .s
            .observe_finish()
            .into_iter()
            .map(|u| (u.start, u.end, u.domain as u8, u.kind, u.available_at))
            .collect())
    }

    fn checkpoint<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.s.checkpoint())
    }

    #[staticmethod]
    fn restore(tokenizer: &QuatronTokenizer, data: &[u8]) -> PyResult<Self> {
        Ok(Stream {
            s: CoreStream::restore(&tokenizer.tok, data).map_err(err)?,
        })
    }

    #[getter]
    fn pending_bytes(&self) -> usize {
        self.s.pending_bytes()
    }

    #[getter]
    fn tokens_out(&self) -> u64 {
        self.s.tokens_out()
    }

    #[getter]
    fn bytes_in(&self) -> u64 {
        self.s.bytes_in()
    }
}

// ---------------------------------------------------------------------------
// KOKTEN2S korpus ve ShardSampler
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (tokenizer, input, out_dir, docs_per_shard=4096, vectors=true, bos=false, eos=true, resume=false, domain=None))]
#[allow(clippy::too_many_arguments)]
fn encode_corpus(
    py: Python<'_>,
    tokenizer: &QuatronTokenizer,
    input: &str,
    out_dir: &str,
    docs_per_shard: usize,
    vectors: bool,
    bos: bool,
    eos: bool,
    resume: bool,
    domain: Option<&str>,
) -> PyResult<String> {
    let hint = parse_hint(domain)?;
    let cfg = CorpusConfig {
        docs_per_shard,
        with_vectors: vectors,
        bos,
        eos,
        resume,
        default_hint: hint,
        ..Default::default()
    };
    let m = py
        .detach(|| shard::encode_corpus(&tokenizer.tok, Path::new(input), Path::new(out_dir), &cfg))
        .map_err(err)?;
    Ok(serde_json::to_string(&m).unwrap())
}

#[pyfunction]
#[pyo3(signature = (tokenizer, out_dir, replay=false))]
fn verify_corpus(py: Python<'_>, tokenizer: &QuatronTokenizer, out_dir: &str, replay: bool) -> PyResult<String> {
    let m = py
        .detach(|| shard::verify_corpus(&tokenizer.tok, Path::new(out_dir), replay))
        .map_err(err)?;
    Ok(serde_json::to_string(&m).unwrap())
}

/// Deterministik pencere örnekleyici (`KOKTEN2S` korpus parçaları).
#[pyclass(module = "quatron_tokenizer._quatron", frozen)]
pub struct ShardSampler {
    s: CoreSampler,
}

#[pymethods]
impl ShardSampler {
    #[new]
    fn new(out_dir: &str) -> PyResult<Self> {
        Ok(ShardSampler {
            s: CoreSampler::open(Path::new(out_dir)).map_err(err)?,
        })
    }

    #[pyo3(signature = (batch, seq_len, seed=0, step=0))]
    fn sample<'py>(&self, py: Python<'py>, batch: usize, seq_len: usize, seed: u64, step: u64) -> PyResult<Bound<'py, PyDict>> {
        let b = py.detach(|| self.s.sample(batch, seq_len, seed, step)).map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("ids", Buffer::u32_nd(b.ids, &[batch, seq_len]))?;
        if !b.value.is_empty() {
            d.set_item("value", Buffer::u8(b.value, &[batch, seq_len, UNCH]))?;
            d.set_item("status", Buffer::u8(b.status, &[batch, seq_len, UNCH]))?;
        }
        Ok(d)
    }

    #[getter]
    fn total_tokens(&self) -> u64 {
        self.s.manifest.tokens
    }

    #[getter]
    fn total_docs(&self) -> u64 {
        self.s.manifest.docs
    }

    #[getter]
    fn manifest_json(&self) -> String {
        serde_json::to_string(&self.s.manifest).unwrap()
    }
}

#[pymodule]
fn _quatron(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Buffer>()?;
    m.add_class::<UnifiedVocab>()?;
    m.add_class::<QuatronTokenizer>()?;
    m.add_class::<Stream>()?;
    m.add_class::<ShardSampler>()?;
    m.add_function(wrap_pyfunction!(encode_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(verify_corpus, m)?)?;
    m.add("UNCH", UNCH)?;
    m.add("CHANNELS", CHANNELS.iter().map(|c| c.name).collect::<Vec<_>>())?;
    m.add("STATUS", ["known", "ambiguous", "unknown", "inapplicable", "pending"].to_vec())?;
    m.add("TARGETS", TARGETS.to_vec())?;
    m.add("PAD", PAD)?;
    m.add("UNK", UNK)?;
    m.add("BOS", BOS)?;
    m.add("EOS", EOS)?;
    m.add("MASK", MASK)?;
    m.add("SEP", SEP)?;
    m.add("CLS", CLS)?;
    m.add("EOT", EOT)?;
    m.add("CHAT_USER", CHAT_USER)?;
    m.add("CHAT_ASSISTANT", CHAT_ASSISTANT)?;
    m.add("CHAT_SYSTEM", CHAT_SYSTEM)?;
    m.add("FIM_PREFIX", FIM_PREFIX)?;
    m.add("FIM_MIDDLE", FIM_MIDDLE)?;
    m.add("FIM_SUFFIX", FIM_SUFFIX)?;
    m.add("FIM_PAD", FIM_PAD)?;
    m.add("EXTRA_7", EXTRA_7)?;
    let reg_json = serde_json::json!({
        "nch": UNCH,
        "hash": registry_hash(),
        "channels": CHANNELS.iter().map(|c| serde_json::json!({
            "id": c.id,
            "name": c.name,
            "doc": c.doc,
        })).collect::<Vec<_>>(),
    })
    .to_string();
    m.add("REGISTRY_JSON", reg_json)?;
    m.add("__version__", quatron_core::VERSION)?;
    Ok(())
}
