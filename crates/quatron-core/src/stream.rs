//! Nedensel akış (`Stream`): `push_bytes`, `observe_token`, `finish_document`,
//! `checkpoint` ve `restore` (`QUATRCK1` bütünlük zarfı).
//!
//! # Garanti
//! * Herhangi bir rastgele bayt bölmesinde (`1` bayt, rastgele dilimler) `push_bytes` +
//!   `finish_document` çıktısı, tek seferlik `QuatronTokenizer::encode_ids` çıktısıyla
//!   **bit düzeyinde aynıdır**.
//! * `checkpoint()` / `restore()` sonrası devam eden akış tek seferlik kodlamayla ve
//!   `observe_token` yeniden oynatmasıyla **bit düzeyinde aynıdır**.
//! * Bozuk ya da farklı sözlük/plana ait checkpoint reddedilir.

use crate::channels::{UnifiedObserver, UnifiedRow, UnifiedUnit};
use crate::control::{BOS, BYTE_BASE, EOS};
use crate::error::{QuatronError, Result};
use crate::hash::{sha256_bytes, unhex};
use crate::router::{DomainHint, Route, RouteSink, Router};
use crate::tokenizer::QuatronTokenizer;
use serde::{Deserialize, Serialize};

pub const CKPT_MAGIC: &[u8; 8] = b"QUATRCK1";
pub const CKPT_VERSION: u32 = 1;

/// Akış seçenekleri.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamOptions {
    pub bos: bool,
    pub eos: bool,
}

/// Bir `observe_token` çağrısının sonucu.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Observed {
    pub row: UnifiedRow,
    pub units: Vec<UnifiedUnit>,
}

/// Akış kodlama motoru (her `DomainHint` için tek seferlik kodlamayla bit-bit özdeş).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum InnerEncoder {
    /// `DomainHint::Auto`: ortak `Router` durum makinesi.
    Auto(Router),
    /// `DomainHint::Code(lang)` / `DomainHint::Math`: doğrudan `codex_core::Stream` checkpoint baytları.
    Codex { lang: codex_core::Lang, ckpt: Vec<u8> },
    /// `DomainHint::En`: doğrudan `english_core::Stream` checkpoint baytları.
    English { ckpt: Vec<u8> },
    /// `DomainHint::Tr`: boşluk/UTF-8 öbek sınırında kesinleşen artımlı Türkçe tamponu.
    Turkish { buf: Vec<u8>, in_space: bool },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct State {
    hint: DomainHint,
    opts: StreamOptions,
    inner: InnerEncoder,
    bos_sent: bool,
    finished: bool,
    bytes_in: u64,
    emitted: u64,
    obs: UnifiedObserver,
    obs_tokens: u64,
}

pub struct Stream {
    tok: QuatronTokenizer,
    st: State,
    /// Canlı alt akışlar (checkpoint anında `st.inner` içine senkronize edilir).
    codex_live: Option<codex_core::Stream>,
    en_live: Option<english_core::Stream>,
    scratch: Vec<u32>,
}

impl Stream {
    pub fn new(tok: &QuatronTokenizer, hint: DomainHint, opts: StreamOptions) -> Self {
        let mut codex_live = None;
        let mut en_live = None;
        let inner = match hint {
            DomainHint::Auto => InnerEncoder::Auto(Router::new(DomainHint::Auto, tok.vocab().think_open_id().is_some())),
            DomainHint::Code(lang) => {
                let s = codex_core::Stream::new(
                    &tok.engines().code_tok,
                    lang,
                    if lang == codex_core::Lang::Generic { codex_core::Status::Unknown } else { codex_core::Status::Known },
                    codex_core::StreamOptions::default(),
                );
                let ckpt = s.checkpoint();
                codex_live = Some(s);
                InnerEncoder::Codex { lang, ckpt }
            }
            DomainHint::Math => {
                let lang = codex_core::Lang::Math;
                let s = codex_core::Stream::new(
                    &tok.engines().code_tok,
                    lang,
                    codex_core::Status::Known,
                    codex_core::StreamOptions::default(),
                );
                let ckpt = s.checkpoint();
                codex_live = Some(s);
                InnerEncoder::Codex { lang, ckpt }
            }
            DomainHint::En => {
                let s = english_core::Stream::new(&tok.engines().en_tok, english_core::StreamOptions::default());
                let ckpt = s.checkpoint();
                en_live = Some(s);
                InnerEncoder::English { ckpt }
            }
            DomainHint::Tr => InnerEncoder::Turkish { buf: Vec::with_capacity(256), in_space: false },
        };
        Stream {
            tok: tok.clone(),
            st: State {
                hint,
                opts,
                inner,
                bos_sent: false,
                finished: false,
                bytes_in: 0,
                emitted: 0,
                obs: UnifiedObserver::new(),
                obs_tokens: 0,
            },
            codex_live,
            en_live,
            scratch: Vec::with_capacity(128),
        }
    }

    pub fn hint(&self) -> DomainHint {
        self.st.hint
    }

    pub fn bytes_in(&self) -> u64 {
        self.st.bytes_in
    }

    pub fn tokens_out(&self) -> u64 {
        self.st.emitted
    }

    pub fn is_finished(&self) -> bool {
        self.st.finished
    }

    pub fn pending_bytes(&self) -> usize {
        if let Some(ref s) = self.codex_live {
            return s.pending_bytes();
        }
        if let Some(ref s) = self.en_live {
            return s.pending_bytes();
        }
        match &self.st.inner {
            InnerEncoder::Auto(r) => r.pending_bytes(),
            InnerEncoder::Turkish { buf, .. } => buf.len(),
            _ => 0,
        }
    }

    /// Baytları besler; kesinleşen birleşik kimlikleri `out`a ekler.
    pub fn push_bytes(&mut self, data: &[u8], out: &mut Vec<u32>) -> Result<()> {
        if self.st.finished {
            return Err(QuatronError::Config("belge bitti; yeni belge için reset_document çağırın".into()));
        }
        let n0 = out.len();
        if self.st.opts.bos && !self.st.bos_sent {
            out.push(BOS);
            self.st.bos_sent = true;
        }
        self.st.bytes_in += data.len() as u64;
        if data.is_empty() {
            self.st.emitted += (out.len() - n0) as u64;
            return Ok(());
        }

        if let Some(ref mut s) = self.codex_live {
            self.scratch.clear();
            s.push_bytes(data, &mut self.scratch)?;
            let lut = &self.tok.engines().code_lut;
            out.reserve(self.scratch.len());
            for &id in &self.scratch {
                out.push(lut[id as usize]);
            }
        } else if let Some(ref mut s) = self.en_live {
            self.scratch.clear();
            s.push_bytes(data, &mut self.scratch)?;
            let lut = &self.tok.engines().en_lut;
            out.reserve(self.scratch.len());
            for &id in &self.scratch {
                out.push(lut[id as usize]);
            }
        } else {
            match &mut self.st.inner {
                InnerEncoder::Auto(router) => {
                    struct Sink<'a> {
                        tok: &'a QuatronTokenizer,
                        out: &'a mut Vec<u32>,
                    }
                    impl RouteSink for Sink<'_> {
                        #[inline]
                        fn segment(&mut self, bytes: &[u8], _: u64, route: Route) {
                            self.tok.encode_segment_ids(bytes, route, self.out);
                        }
                    }
                    let mut sink = Sink { tok: &self.tok, out };
                    router.feed(data, &mut sink);
                }
                InnerEncoder::Turkish { buf, in_space } => {
                    // KoktenV2 tek boşluğu sonraki öbeğe bağlar (`" kitab"`).
                    // Bu nedenle bir boşluk koşusu geldiğinde önceki öbeği boşaltır,
                    // en son tek `' '` baytını sonraki öbek için bekletiriz; böylece
                    // tek seferlik `encode_ids(all, Tr)` ile her bölmede bit-bit aynıdır!
                    for &b in data {
                        if b == b' ' {
                            if !*in_space && !buf.is_empty() {
                                // Öbek bitti: bir önceki öbeği güvenle kodla.
                                self.tok.encode_segment_ids(buf, Route::Tr, out);
                                buf.clear();
                            }
                            *in_space = true;
                            buf.push(b);
                        } else if b == b'\n' || b == b'\r' || b == b'\t' {
                            if !buf.is_empty() {
                                self.tok.encode_segment_ids(buf, Route::Tr, out);
                                buf.clear();
                            }
                            *in_space = false;
                            let one = [b];
                            self.tok.encode_segment_ids(&one, Route::Tr, out);
                        } else {
                            if *in_space && buf.len() > 1 {
                                // Birden fazla boşluk varsa son tek `' '` dışındakileri kodla.
                                let keep_last = buf.len() - 1;
                                self.tok.encode_segment_ids(&buf[..keep_last], Route::Tr, out);
                                buf.drain(..keep_last);
                            }
                            *in_space = false;
                            buf.push(b);
                        }
                    }
                }
                _ => unreachable!(),
            }
        }

        self.st.emitted += (out.len() - n0) as u64;
        Ok(())
    }

    /// Belgeyi bitirir: bekleyen parçalar ve isteğe bağlı `EOS` yayımlanır.
    pub fn finish_document(&mut self, out: &mut Vec<u32>) -> Result<()> {
        if self.st.finished {
            return Ok(());
        }
        let n0 = out.len();
        if self.st.opts.bos && !self.st.bos_sent {
            out.push(BOS);
            self.st.bos_sent = true;
        }
        if let Some(ref mut s) = self.codex_live {
            self.scratch.clear();
            s.finish_document(&mut self.scratch)?;
            let lut = &self.tok.engines().code_lut;
            out.reserve(self.scratch.len());
            for &id in &self.scratch {
                out.push(lut[id as usize]);
            }
        } else if let Some(ref mut s) = self.en_live {
            self.scratch.clear();
            s.finish_document(&mut self.scratch)?;
            let lut = &self.tok.engines().en_lut;
            out.reserve(self.scratch.len());
            for &id in &self.scratch {
                out.push(lut[id as usize]);
            }
        } else {
            match &mut self.st.inner {
                InnerEncoder::Auto(router) => {
                    struct Sink<'a> {
                        tok: &'a QuatronTokenizer,
                        out: &'a mut Vec<u32>,
                    }
                    impl RouteSink for Sink<'_> {
                        #[inline]
                        fn segment(&mut self, bytes: &[u8], _: u64, route: Route) {
                            self.tok.encode_segment_ids(bytes, route, self.out);
                        }
                    }
                    let mut sink = Sink { tok: &self.tok, out };
                    router.finish(&mut sink);
                }
                InnerEncoder::Turkish { buf, in_space } => {
                    if !buf.is_empty() {
                        // Son kalan Türkçe öbek ya da boşluk koşusu
                        for chunk in buf.utf8_chunks() {
                            if !chunk.valid().is_empty() {
                                self.tok.encode_segment_ids(chunk.valid().as_bytes(), Route::Tr, out);
                            }
                            for &b in chunk.invalid() {
                                out.push(BYTE_BASE + b as u32);
                            }
                        }
                        buf.clear();
                        *in_space = false;
                    }
                }
                _ => unreachable!(),
            }
        }

        if self.st.opts.eos {
            out.push(EOS);
        }
        self.st.finished = true;
        self.st.emitted += (out.len() - n0) as u64;
        Ok(())
    }

    pub fn reset_document(&mut self, hint: DomainHint) {
        let opts = self.st.opts;
        *self = Stream::new(&self.tok, hint, opts);
    }

    /// Nedensel token gözlemi (`available_at <= t`).
    pub fn observe_token(&mut self, id: u32, route: Route) -> Observed {
        let mut units = Vec::new();
        let row = self.st.obs.observe(
            self.tok.vocab(),
            id,
            route,
            self.tok.engines().code_tok.vocab(),
            self.tok.engines().en_tok.vocab(),
            &mut units,
        );
        self.st.obs_tokens += 1;
        Observed { row, units }
    }

    /// Belge sonu gözlem kapanışı (`available_at = T`).
    pub fn observe_finish(&mut self) -> Vec<UnifiedUnit> {
        let mut units = Vec::new();
        self.st.obs.finish(&mut units);
        units
    }

    /// Bütünlük özetli (`QUATRCK1`) serileştirilmiş durum zarfı.
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut st = self.st.clone();
        if let Some(ref s) = self.codex_live {
            if let InnerEncoder::Codex { ref mut ckpt, .. } = st.inner {
                *ckpt = s.checkpoint();
            }
        }
        if let Some(ref s) = self.en_live {
            if let InnerEncoder::English { ref mut ckpt } = st.inner {
                *ckpt = s.checkpoint();
            }
        }
        let json = serde_json::to_vec(&st).expect("akış durumu serileşir");
        let mut out = Vec::with_capacity(8 + 4 + 64 + 4 + json.len() + 32);
        out.extend_from_slice(CKPT_MAGIC);
        out.extend_from_slice(&CKPT_VERSION.to_le_bytes());
        out.extend_from_slice(&unhex(&self.tok.vocab().hash).expect("vocab hash"));
        out.extend_from_slice(&unhex(self.tok.plan_hash()).expect("plan hash"));
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&json);
        let sum = sha256_bytes(&out);
        out.extend_from_slice(&sum);
        out
    }

    /// Checkpoint zarfından geri yükler; sözlük/plan özetleri ve SHA-256 bütünlüğü doğrulanır.
    pub fn restore(tok: &QuatronTokenizer, data: &[u8]) -> Result<Self> {
        let bad = |m: &str| QuatronError::Checkpoint(m.to_string());
        if data.len() < 8 + 4 + 64 + 4 + 32 || &data[..8] != CKPT_MAGIC {
            return Err(bad("QUATRCK1 checkpoint zarfı değil"));
        }
        let (body, sum) = data.split_at(data.len() - 32);
        if sha256_bytes(body) != sum {
            return Err(bad("bütünlük özeti tutmuyor (bozuk checkpoint)"));
        }
        let ver = u32::from_le_bytes(body[8..12].try_into().unwrap());
        if ver != CKPT_VERSION {
            return Err(bad(&format!("desteklenmeyen checkpoint sürümü {ver}")));
        }
        let vhash = unhex(&tok.vocab().hash).unwrap();
        if body[12..44] != vhash[..] {
            return Err(bad("sözlük özeti uyuşmuyor"));
        }
        let phash = unhex(tok.plan_hash()).unwrap();
        if body[44..76] != phash[..] {
            return Err(bad("plan özeti uyuşmuyor"));
        }
        let n = u32::from_le_bytes(body[76..80].try_into().unwrap()) as usize;
        if 80 + n != body.len() {
            return Err(bad("checkpoint uzunluk alanı tutarsız"));
        }
        let st: State = serde_json::from_slice(&body[80..80 + n]).map_err(|e| bad(&e.to_string()))?;
        let mut codex_live = None;
        let mut en_live = None;
        match &st.inner {
            InnerEncoder::Codex { ckpt, .. } => {
                codex_live = Some(
                    codex_core::Stream::restore(&tok.engines().code_tok, ckpt)
                        .map_err(|e| bad(&format!("codex alt akış: {e}")))?,
                );
            }
            InnerEncoder::English { ckpt } => {
                en_live = Some(
                    english_core::Stream::restore(&tok.engines().en_tok, ckpt)
                        .map_err(|e| bad(&format!("english alt akış: {e}")))?,
                );
            }
            _ => {}
        }
        Ok(Stream { tok: tok.clone(), st, codex_live, en_live, scratch: Vec::with_capacity(128) })
    }
}
