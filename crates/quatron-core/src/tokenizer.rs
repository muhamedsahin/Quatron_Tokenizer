//! `QuatronTokenizer`: tek çatı, sıfır gereksiz ayırma, `O(1)` düz LUT, `rayon` paralel kodlama.
//!
//! Üç alt motor (`Codex`, `KoktenV2`, `English`) indirgenmiş sözlükleri ve doğrudan
//! `Vec<u32>` arama tablolarıyla tek bir `Arc<ReducedEngines>` içinde paylaşılır.
//! Sıcak yolda her motorun kendi monomorfik `TokenSink` arayüzü kullanılır:
//! token başına `String`/`Vec` ayırması veya karma tablosu araması yoktur.

use crate::channels::{registry_hash, UnifiedObserver, UnifiedRow, UnifiedUnit, UNCH};
use crate::control::{BOS, BYTE_BASE, EOS};
use crate::error::Result;
use crate::hash::Digest;
use crate::router::{DomainHint, Route, RouteSink, Router};
use crate::unified::{ReducedEngines, UnifiedConfig, UnifiedVocab, TARGETS};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Belge girdisi (toplu paralel kodlama için).
#[derive(Clone, Copy, Debug)]
pub struct Doc<'a> {
    pub bytes: &'a [u8],
    pub hint: DomainHint,
}

impl<'a> Doc<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Doc { bytes, hint: DomainHint::Auto }
    }

    pub fn with_hint(bytes: &'a [u8], hint: DomainHint) -> Self {
        Doc { bytes, hint }
    }
}

/// Vektör kodlama seçenekleri.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorOptions {
    pub bos: bool,
    pub eos: bool,
}

/// Kimlik + bayt aralıkları + token başına rota.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Offsets {
    pub ids: Vec<u32>,
    pub start: Vec<u64>,
    pub end: Vec<u64>,
    pub routes: Vec<Route>,
}

/// Tam vektör çıktısı: kimlikler + aralıklar + rotalar + `T × UNCH` kanal tensörü + kapanan birimler.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vectors {
    pub ids: Vec<u32>,
    pub start: Vec<u64>,
    pub end: Vec<u64>,
    pub routes: Vec<Route>,
    /// `T × UNCH` satır öncelikli değerler.
    pub value: Vec<u8>,
    /// `T × UNCH` satır öncelikli durumlar (`0..4`).
    pub status: Vec<u8>,
    pub units: Vec<UnifiedUnit>,
}

impl Vectors {
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn row(&self, t: usize) -> UnifiedRow {
        let mut r = UnifiedRow::default();
        r.value.copy_from_slice(&self.value[t * UNCH..(t + 1) * UNCH]);
        r.status.copy_from_slice(&self.status[t * UNCH..(t + 1) * UNCH]);
        r
    }
}

// ---------------------------------------------------------------------------
// Sıfır ayırmalı monomorfik LUT tüketicileri (3 motor × 2 çıktı türü)
// ---------------------------------------------------------------------------

struct LutIdsCodex<'a> {
    lut: &'a [u32],
    out: &'a mut Vec<u32>,
}

impl codex_core::TokenSink for LutIdsCodex<'_> {
    #[inline(always)]
    fn token(&mut self, id: u32, _: u64, _: u32) {
        self.out.push(self.lut[id as usize]);
    }
}

struct LutIdsEn<'a> {
    lut: &'a [u32],
    out: &'a mut Vec<u32>,
}

impl english_core::TokenSink for LutIdsEn<'_> {
    #[inline(always)]
    fn token(&mut self, id: u32, _: u64, _: u32) {
        self.out.push(self.lut[id as usize]);
    }
}

struct LutIdsTr<'a> {
    lut: &'a [u32],
    out: &'a mut Vec<u32>,
}

impl kokten2::encoder::TokenSink for LutIdsTr<'_> {
    #[inline(always)]
    fn token(&mut self, id: u32, _: u32, _: u32, _: u8, _: i32) {
        self.out.push(self.lut[id as usize]);
    }
}

struct LutOffCodex<'a> {
    lut: &'a [u32],
    base: u64,
    route: Route,
    out: &'a mut Offsets,
}

impl codex_core::TokenSink for LutOffCodex<'_> {
    #[inline(always)]
    fn token(&mut self, id: u32, start: u64, len: u32) {
        self.out.ids.push(self.lut[id as usize]);
        self.out.start.push(self.base + start);
        self.out.end.push(self.base + start + len as u64);
        self.out.routes.push(self.route);
    }
}

struct LutOffEn<'a> {
    lut: &'a [u32],
    base: u64,
    out: &'a mut Offsets,
}

impl english_core::TokenSink for LutOffEn<'_> {
    #[inline(always)]
    fn token(&mut self, id: u32, start: u64, len: u32) {
        self.out.ids.push(self.lut[id as usize]);
        self.out.start.push(self.base + start);
        self.out.end.push(self.base + start + len as u64);
        self.out.routes.push(Route::En);
    }
}

struct LutOffTr<'a> {
    lut: &'a [u32],
    base: u64,
    out: &'a mut Offsets,
}

impl kokten2::encoder::TokenSink for LutOffTr<'_> {
    #[inline(always)]
    fn token(&mut self, id: u32, start: u32, len: u32, _: u8, _: i32) {
        self.out.ids.push(self.lut[id as usize]);
        self.out.start.push(self.base + start as u64);
        self.out.end.push(self.base + start as u64 + len as u64);
        self.out.routes.push(Route::Tr);
    }
}

/// Tek çatı QuatronTokenizer. `Clone` ucuzdur (`Arc` paylaşımı).
#[derive(Clone)]
pub struct QuatronTokenizer {
    vocab: Arc<UnifiedVocab>,
    engines: Arc<ReducedEngines>,
    plan_hash: String,
}

impl std::fmt::Debug for QuatronTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QuatronTokenizer({}, {} ids, {})", self.vocab.name, self.vocab.len(), &self.vocab.hash[..12])
    }
}

impl QuatronTokenizer {
    /// Gömülü üç motor sözlüğünden varsayılan `81,920` hedefiyle paylaşımlı örnek.
    pub fn builtin() -> Self {
        static BUILTIN: OnceLock<QuatronTokenizer> = OnceLock::new();
        BUILTIN.get_or_init(|| Self::from_builtin_target(TARGETS[1]).expect("yerleşik QuatronTokenizer kurulamadı")).clone()
    }

    /// Gömülü üç motor sözlüğünden seçilen hedef boyutta (`65_536` / `81_920` / `97_920`) kurar.
    pub fn from_builtin_target(target: u32) -> Result<Self> {
        let (uv, engines) = UnifiedVocab::build_builtin(target)?;
        Ok(Self::from_parts(Arc::new(uv), Arc::new(engines)))
    }

    /// Dış `UnifiedVocab` + üç motor sözlüğüyle kurar.
    pub fn from_vocabs(
        uv: Arc<UnifiedVocab>,
        code: &codex_core::Vocab,
        tr: &kokten2::Vocab,
        en: &english_core::Vocab,
    ) -> Result<Self> {
        let engines = uv.build_engines(code, tr, en)?;
        Ok(Self::from_parts(uv, Arc::new(engines)))
    }

    /// Kayıtlı bir `quatron-unified-*.json` dosyasını yerleşik üç kaynak sözlükle yükler.
    pub fn from_unified_file(path: &Path) -> Result<Self> {
        let uv = Arc::new(UnifiedVocab::load(path)?);
        let code = codex_core::Vocab::builtin_owned();
        let tr = kokten2::vocab::default_vocab();
        let en = english_core::Vocab::builtin_owned();
        Self::from_vocabs(uv, &code, tr, &en)
    }

    /// Özel kaynak sözlük dosyalarından yeni bir `UnifiedVocab` + `QuatronTokenizer` kurar.
    pub fn build_from_files(
        code_path: Option<&Path>,
        tr_path: Option<&Path>,
        en_path: Option<&Path>,
        cfg: &UnifiedConfig,
    ) -> Result<Self> {
        let code = match code_path {
            Some(p) => codex_core::Vocab::load(p)?,
            None => codex_core::Vocab::builtin_owned(),
        };
        let tr_owned;
        let tr: &kokten2::Vocab = match tr_path {
            Some(p) => {
                tr_owned = kokten2::Vocab::load(p).map_err(crate::error::QuatronError::Vocab)?;
                &tr_owned
            }
            None => kokten2::vocab::default_vocab(),
        };
        let en = match en_path {
            Some(p) => english_core::Vocab::load(p)?,
            None => english_core::Vocab::builtin_owned(),
        };
        let uv = Arc::new(UnifiedVocab::build(&code, tr, &en, cfg)?);
        let engines = Arc::new(uv.build_engines(&code, tr, &en)?);
        Ok(Self::from_parts(uv, engines))
    }

    pub fn from_parts(vocab: Arc<UnifiedVocab>, engines: Arc<ReducedEngines>) -> Self {
        let mut d = Digest::new();
        d.str("quatron-plan-v1")
            .str(&vocab.hash)
            .str(&engines.code_tok.plan_hash())
            .str(&engines.en_tok.plan_hash())
            .str(engines.tr_tok.vocab.content_hash())
            .str(&registry_hash());
        let plan_hash = d.finish_hex();
        QuatronTokenizer { vocab, engines, plan_hash }
    }

    #[inline]
    pub fn vocab(&self) -> &UnifiedVocab {
        &self.vocab
    }

    pub fn vocab_arc(&self) -> Arc<UnifiedVocab> {
        self.vocab.clone()
    }

    pub(crate) fn engines(&self) -> &ReducedEngines {
        &self.engines
    }

    pub fn plan_hash(&self) -> &str {
        &self.plan_hash
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Tek bir yönlendirilmiş parçayı doğrudan `out` içine kodlar (sıfır ara `Vec`).
    #[inline]
    pub(crate) fn encode_segment_ids(&self, bytes: &[u8], route: Route, out: &mut Vec<u32>) {
        if bytes.is_empty() {
            return;
        }
        match route {
            Route::ThinkOpen => {
                if let Some(id) = self.vocab.think_open_id() {
                    out.push(id);
                    return;
                }
                self.encode_code_ids(bytes, codex_core::Lang::Generic, out);
            }
            Route::ThinkClose => {
                if let Some(id) = self.vocab.think_close_id() {
                    out.push(id);
                    return;
                }
                self.encode_code_ids(bytes, codex_core::Lang::Generic, out);
            }
            Route::Code(lang) => self.encode_code_ids(bytes, lang, out),
            Route::Math => self.encode_code_ids(bytes, codex_core::Lang::Math, out),
            Route::En => {
                let mut sink = LutIdsEn { lut: &self.engines.en_lut, out };
                self.engines.en_tok.encode_into(bytes, &mut sink);
            }
            Route::Tr => {
                let lut = &self.engines.tr_lut;
                let mut sink = LutIdsTr { lut, out };
                for chunk in bytes.utf8_chunks() {
                    let valid = chunk.valid();
                    if !valid.is_empty() {
                        self.engines.tr_tok.encode_with(valid, &mut sink);
                    }
                    for &b in chunk.invalid() {
                        sink.out.push(BYTE_BASE + b as u32);
                    }
                }
            }
        }
    }

    #[inline]
    fn encode_code_ids(&self, bytes: &[u8], lang: codex_core::Lang, out: &mut Vec<u32>) {
        let mut sink = LutIdsCodex { lut: &self.engines.code_lut, out };
        self.engines.code_tok.encode_into(codex_core::Doc::new(lang, bytes), &mut sink);
    }

    pub(crate) fn encode_segment_offsets(&self, bytes: &[u8], base: u64, route: Route, out: &mut Offsets) {
        if bytes.is_empty() {
            return;
        }
        match route {
            Route::ThinkOpen => {
                if let Some(id) = self.vocab.think_open_id() {
                    out.ids.push(id);
                    out.start.push(base);
                    out.end.push(base + bytes.len() as u64);
                    out.routes.push(Route::ThinkOpen);
                    return;
                }
                let mut sink = LutOffCodex { lut: &self.engines.code_lut, base, route: Route::Code(codex_core::Lang::Generic), out };
                self.engines.code_tok.encode_into(codex_core::Doc::new(codex_core::Lang::Generic, bytes), &mut sink);
            }
            Route::ThinkClose => {
                if let Some(id) = self.vocab.think_close_id() {
                    out.ids.push(id);
                    out.start.push(base);
                    out.end.push(base + bytes.len() as u64);
                    out.routes.push(Route::ThinkClose);
                    return;
                }
                let mut sink = LutOffCodex { lut: &self.engines.code_lut, base, route: Route::Code(codex_core::Lang::Generic), out };
                self.engines.code_tok.encode_into(codex_core::Doc::new(codex_core::Lang::Generic, bytes), &mut sink);
            }
            Route::Code(lang) => {
                let mut sink = LutOffCodex { lut: &self.engines.code_lut, base, route, out };
                self.engines.code_tok.encode_into(codex_core::Doc::new(lang, bytes), &mut sink);
            }
            Route::Math => {
                let mut sink = LutOffCodex { lut: &self.engines.code_lut, base, route: Route::Math, out };
                self.engines.code_tok.encode_into(codex_core::Doc::new(codex_core::Lang::Math, bytes), &mut sink);
            }
            Route::En => {
                let mut sink = LutOffEn { lut: &self.engines.en_lut, base, out };
                self.engines.en_tok.encode_into(bytes, &mut sink);
            }
            Route::Tr => {
                let lut = &self.engines.tr_lut;
                let mut cur = base;
                for chunk in bytes.utf8_chunks() {
                    let valid = chunk.valid();
                    if !valid.is_empty() {
                        let mut sink = LutOffTr { lut, base: cur, out };
                        self.engines.tr_tok.encode_with(valid, &mut sink);
                        cur += valid.len() as u64;
                    }
                    for &b in chunk.invalid() {
                        out.ids.push(BYTE_BASE + b as u32);
                        out.start.push(cur);
                        out.end.push(cur + 1);
                        out.routes.push(Route::Tr);
                        cur += 1;
                    }
                }
            }
        }
    }

    /// Belgeyi doğrudan verilen `out` tamponuna kodlar (sıfır gereksiz ayırma).
    pub fn encode_ids_into(&self, bytes: &[u8], hint: DomainHint, out: &mut Vec<u32>) {
        if bytes.is_empty() {
            return;
        }
        match hint {
            DomainHint::Tr => self.encode_segment_ids(bytes, Route::Tr, out),
            DomainHint::En => self.encode_segment_ids(bytes, Route::En, out),
            DomainHint::Code(lang) => self.encode_segment_ids(bytes, Route::Code(lang), out),
            DomainHint::Math => self.encode_segment_ids(bytes, Route::Math, out),
            DomainHint::Auto => {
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
                let mut router = Router::new(DomainHint::Auto, self.vocab.think_open_id().is_some());
                let mut sink = Sink { tok: self, out };
                router.feed(bytes, &mut sink);
                router.finish(&mut sink);
            }
        }
    }

    /// Tek belge kodlama (yalnız kimlikler, en hızlı yol).
    pub fn encode_ids(&self, bytes: &[u8], hint: DomainHint) -> Vec<u32> {
        let mut out = Vec::with_capacity(bytes.len() / 3 + 8);
        self.encode_ids_into(bytes, hint, &mut out);
        out
    }

    /// Tek belge kodlama (kimlik + bayt aralıkları + rota).
    pub fn encode_offsets(&self, bytes: &[u8], hint: DomainHint) -> Offsets {
        let cap = bytes.len() / 3 + 8;
        let mut out = Offsets {
            ids: Vec::with_capacity(cap),
            start: Vec::with_capacity(cap),
            end: Vec::with_capacity(cap),
            routes: Vec::with_capacity(cap),
        };
        if bytes.is_empty() {
            return out;
        }
        match hint {
            DomainHint::Tr => self.encode_segment_offsets(bytes, 0, Route::Tr, &mut out),
            DomainHint::En => self.encode_segment_offsets(bytes, 0, Route::En, &mut out),
            DomainHint::Code(lang) => self.encode_segment_offsets(bytes, 0, Route::Code(lang), &mut out),
            DomainHint::Math => self.encode_segment_offsets(bytes, 0, Route::Math, &mut out),
            DomainHint::Auto => {
                struct Sink<'a> {
                    tok: &'a QuatronTokenizer,
                    out: &'a mut Offsets,
                }
                impl RouteSink for Sink<'_> {
                    #[inline]
                    fn segment(&mut self, bytes: &[u8], start: u64, route: Route) {
                        self.tok.encode_segment_offsets(bytes, start, route, self.out);
                    }
                }
                let mut router = Router::new(DomainHint::Auto, self.vocab.think_open_id().is_some());
                let mut sink = Sink { tok: self, out: &mut out };
                router.feed(bytes, &mut sink);
                router.finish(&mut sink);
            }
        }
        out
    }

    /// `rayon` paralel toplu kodlama: düz `(ids: Vec<u32>, offsets: Vec<u64>)` döndürür.
    pub fn encode_batch_flat(&self, docs: &[Doc<'_>]) -> (Vec<u32>, Vec<u64>) {
        let parts: Vec<Vec<u32>> = docs
            .par_iter()
            .map(|d| self.encode_ids(d.bytes, d.hint))
            .collect();
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let mut ids = Vec::with_capacity(total);
        let mut off = Vec::with_capacity(docs.len() + 1);
        off.push(0);
        for p in parts {
            ids.extend_from_slice(&p);
            off.push(ids.len() as u64);
        }
        (ids, off)
    }

    /// `%100` bayt kayıpsız tek-tahsisli çözümleme (`0..16` kontrol kimlikleri atlanır).
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>> {
        self.vocab.decode(ids)
    }

    /// Ön-ayrılmış tampona çözümleme.
    pub fn decode_into(&self, ids: &[u32], out: &mut Vec<u8>) -> Result<()> {
        self.vocab.decode_into(ids, out)
    }

    /// Yalnız kimlik ve rota dizisinden nedensel ortak kanal tensörünü yeniden üretir.
    pub fn observe_ids(&self, ids: &[u32], routes: &[Route], finish: bool) -> (Vec<u8>, Vec<u8>, Vec<UnifiedUnit>) {
        let mut obs = UnifiedObserver::new();
        let mut value = Vec::with_capacity(ids.len() * UNCH);
        let mut status = Vec::with_capacity(ids.len() * UNCH);
        let mut units = Vec::new();
        let code_v = self.engines.code_tok.vocab();
        let en_v = self.engines.en_tok.vocab();
        for (&id, &r) in ids.iter().zip(routes.iter()) {
            let row = obs.observe(&self.vocab, id, r, code_v, en_v, &mut units);
            value.extend_from_slice(&row.value);
            status.extend_from_slice(&row.status);
        }
        if finish {
            obs.finish(&mut units);
        }
        (value, status, units)
    }

    /// Tam vektör kodlama: kimlikler + aralıklar + rotalar + `T × UNCH` nedensel kanallar.
    pub fn encode_vectors(&self, bytes: &[u8], hint: DomainHint, opts: VectorOptions) -> Vectors {
        let o = self.encode_offsets(bytes, hint);
        let extra = usize::from(opts.bos) + usize::from(opts.eos);
        let mut ids = Vec::with_capacity(o.ids.len() + extra);
        let mut start = Vec::with_capacity(o.ids.len() + extra);
        let mut end = Vec::with_capacity(o.ids.len() + extra);
        let mut routes = Vec::with_capacity(o.ids.len() + extra);
        let first_route = o.routes.first().copied().unwrap_or(match hint {
            DomainHint::Tr => Route::Tr,
            DomainHint::En | DomainHint::Auto => Route::En,
            DomainHint::Code(l) => Route::Code(l),
            DomainHint::Math => Route::Math,
        });
        if opts.bos {
            ids.push(BOS);
            start.push(0);
            end.push(0);
            routes.push(first_route);
        }
        ids.extend_from_slice(&o.ids);
        start.extend_from_slice(&o.start);
        end.extend_from_slice(&o.end);
        routes.extend_from_slice(&o.routes);
        if opts.eos {
            let n = bytes.len() as u64;
            let last_route = routes.last().copied().unwrap_or(first_route);
            ids.push(EOS);
            start.push(n);
            end.push(n);
            routes.push(last_route);
        }
        let (value, status, units) = self.observe_ids(&ids, &routes, true);
        Vectors { ids, start, end, routes, value, status, units }
    }
}
