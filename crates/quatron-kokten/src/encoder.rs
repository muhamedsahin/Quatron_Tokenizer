//! Yüzey kodlayıcısı: metin → kimlik dizisi → metin (kayıpsız, v1 `stable` ile birebir).
//!
//! # Mimari
//!
//! 1. **Birleşik tarayıcı.** Metin tek geçişte boşluk koşularına ve boşluksuz
//!    öbeklere ayrılır; ara bölüt listesi kurulmaz.
//! 2. **Öbek önbelleği.** v1 bölütlemesi ve sözcük çözümlemesi öbekle sınırlı
//!    olduğundan, `(birleşmiş boşluk, öbek baytları)` anahtarı öbeğin bütün
//!    tokenlarını belirler. İsabette öbek tek özet + tek `memcpy` maliyetindedir.
//!    İş parçacığına özel L1 (kilitsiz) → paylaşılan L2 (64 parça) → sözcük sınırı
//!    önbelleği (GPU ön-çözümlemesinin doldurduğu) → çözümleyici.
//! 3. **Seçilebilir yazıcı.** [`TokenSink`] tek biçimlendirilmiş (monomorfik)
//!    arayüzdür: yalnız kimlik isteyen yazıcı ofset/tür/birim yazmaz, kapalı
//!    sütunlara hiç bellek ayrılmaz.
//! 4. **Sırayı koruyan toplu işlem.** Belgeler bayt bütçeli gruplara bölünür,
//!    rayon ile işlenir ve iş parçacığı sayısından bağımsız aynı sırayla birleşir.

use crate::analyzer::{Analyzer, UnitKind, UnitParts};
use crate::cache::{ChunkTable, ChunkView, TokRec, UnitRec};
use crate::pretok::{self, SegKind, Segment};
use crate::vocab::{self, Vocab, BOS, EOS};
use parking_lot::RwLock;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Token parça türleri ve bayrakları (`token_kind` sütunu).
pub mod tk {
    pub const ROOT: u8 = 0;
    pub const SUFFIX: u8 = 1;
    pub const APOS: u8 = 2;
    pub const NUMBER: u8 = 3;
    pub const SPACE: u8 = 4;
    pub const WS: u8 = 5;
    pub const PUNCT: u8 = 6;
    pub const SYMBOL: u8 = 7;
    pub const URL: u8 = 8;
    pub const EMAIL: u8 = 9;
    pub const MENTION: u8 = 10;
    pub const CONTROL: u8 = 11;
    pub const KIND_MASK: u8 = 0x1F;
    /// Parça sözlükte yoktu; parça içi BPE ya da bayt geri dönüşü.
    pub const FALLBACK: u8 = 0x20;
    /// Token, birleşmiş ön boşluğu içeriyor (`" kitab"`).
    pub const LEAD_SPACE: u8 = 0x40;

    pub fn name(k: u8) -> &'static str {
        match k & KIND_MASK {
            ROOT => "root",
            SUFFIX => "suffix",
            APOS => "apostrophe",
            NUMBER => "number",
            SPACE => "space",
            WS => "whitespace",
            PUNCT => "punct",
            SYMBOL => "symbol",
            URL => "url",
            EMAIL => "email",
            MENTION => "mention",
            CONTROL => "control",
            _ => "?",
        }
    }
}

const NO_UNIT: u8 = u8::MAX;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenizerConfig {
    /// Tek boşluğu sonraki parçaya kat (`" kitab"`). v1 varsayılanı.
    pub merge_space: bool,
    /// Rakamları tek tek kodla. v1 varsayılanı.
    pub split_digits: bool,
    pub add_bos: bool,
    pub add_eos: bool,
    /// İş parçacığı başına öbek önbelleği bütçesi (bayt).
    pub l1_bytes: usize,
    /// Paylaşılan öbek önbelleği bütçesi (bayt, 64 parçaya bölünür).
    pub l2_bytes: usize,
    /// Paylaşılan sözcük sınırı önbelleğinin en çok girdi sayısı.
    pub bounds_entries: usize,
    /// Bundan uzun öbekler önbelleğe alınmaz.
    pub max_cached_chunk: usize,
}

impl Default for TokenizerConfig {
    fn default() -> Self {
        TokenizerConfig {
            merge_space: true,
            split_digits: true,
            add_bos: false,
            add_eos: false,
            l1_bytes: 32 << 20,
            l2_bytes: 512 << 20,
            bounds_entries: 1 << 22,
            max_cached_chunk: 256,
        }
    }
}

/// Kodlama sonucu (v1 ile uyumlu görünüm).
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct Encoding {
    pub ids: Vec<u32>,
    /// Her kimliğin ham metindeki bayt aralığı.
    pub offsets: Vec<(u32, u32)>,
}

impl Encoding {
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Düz toplu çıktı: bütün belgelerin kimlikleri art arda + belge başlangıçları.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FlatIds {
    pub ids: Vec<u32>,
    /// `docs + 1` uzunlukta; `ids[offsets[d]..offsets[d+1]]` belge `d`.
    pub offsets: Vec<u64>,
}

impl FlatIds {
    pub fn doc(&self, d: usize) -> &[u32] {
        &self.ids[self.offsets[d] as usize..self.offsets[d + 1] as usize]
    }
    pub fn docs(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
}

/// Kodlayıcı çıktısının tüketicisi.
pub trait TokenSink {
    /// Yazı birimi kayıtları isteniyor mu? (`false` ise `unit` çağrılmaz.)
    const UNITS: bool = false;
    /// Bir token. `start` belge içi bayt başlangıcı, `unit` belge içi birim sırası (−1 = birimsiz).
    fn token(&mut self, id: u32, start: u32, len: u32, kind: u8, unit: i32);
    /// Yeni yazı birimi (öbek sırasıyla). Dönüş: birimin belge içi sırası.
    fn unit(&mut self, _chunk_start: u32, _chunk_end: u32, _rec: &UnitRec) -> i32 {
        -1
    }
}

/// Yalnız kimlik.
pub struct IdsSink<'a>(pub &'a mut Vec<u32>);
impl TokenSink for IdsSink<'_> {
    #[inline(always)]
    fn token(&mut self, id: u32, _: u32, _: u32, _: u8, _: i32) {
        self.0.push(id);
    }
}

/// Kimlik + ofset (v1 `Encoding`).
pub struct OffsetsSink<'a>(pub &'a mut Encoding);
impl TokenSink for OffsetsSink<'_> {
    #[inline(always)]
    fn token(&mut self, id: u32, start: u32, len: u32, _: u8, _: i32) {
        self.0.ids.push(id);
        self.0.offsets.push((start, start + len));
    }
}

/// Her şeyi toplayan yazıcı (vektör API'sinin girdisi).
#[derive(Clone, Debug, Default)]
pub struct FullSink {
    pub ids: Vec<u32>,
    pub starts: Vec<u32>,
    pub lens: Vec<u32>,
    pub kinds: Vec<u8>,
    pub units_of: Vec<i32>,
    pub units: Vec<UnitRec>,
    /// Her birimin öbek sonu (kapanma baytı).
    pub unit_close: Vec<u32>,
}

impl TokenSink for FullSink {
    const UNITS: bool = true;
    #[inline]
    fn token(&mut self, id: u32, start: u32, len: u32, kind: u8, unit: i32) {
        self.ids.push(id);
        self.starts.push(start);
        self.lens.push(len);
        self.kinds.push(kind);
        self.units_of.push(unit);
    }
    #[inline]
    fn unit(&mut self, chunk_start: u32, chunk_end: u32, rec: &UnitRec) -> i32 {
        let mut r = *rec;
        r.start += chunk_start;
        r.end += chunk_start;
        r.base_end += chunk_start;
        r.apos_end += chunk_start;
        self.units.push(r);
        self.unit_close.push(chunk_end);
        self.units.len() as i32 - 1
    }
}

/// Kodlayıcı sayaçları.
#[derive(Debug, Default)]
pub struct Stats {
    pub l1_hits: AtomicU64,
    pub l2_hits: AtomicU64,
    pub chunk_misses: AtomicU64,
    pub uncached_chunks: AtomicU64,
    pub bounds_hits: AtomicU64,
    pub analyses: AtomicU64,
    pub fallback_pieces: AtomicU64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct StatsSnapshot {
    pub l1_hits: u64,
    pub l2_hits: u64,
    pub chunk_misses: u64,
    pub uncached_chunks: u64,
    pub bounds_hits: u64,
    pub analyses: u64,
    pub fallback_pieces: u64,
}

#[derive(Clone, Copy)]
struct TokBuild {
    id: u32,
    len: u32,
    kind: u8,
    unit: u32,
}

#[derive(Default)]
struct LocalStats {
    l1_hits: u64,
    l2_hits: u64,
    chunk_misses: u64,
    uncached_chunks: u64,
    bounds_hits: u64,
    analyses: u64,
    fallback_pieces: u64,
}

impl LocalStats {
    #[inline]
    fn total(&self) -> u64 {
        self.l1_hits + self.l2_hits + self.chunk_misses + self.uncached_chunks
    }
    fn flush(&mut self, s: &Stats) {
        let r = Ordering::Relaxed;
        s.l1_hits.fetch_add(std::mem::take(&mut self.l1_hits), r);
        s.l2_hits.fetch_add(std::mem::take(&mut self.l2_hits), r);
        s.chunk_misses.fetch_add(std::mem::take(&mut self.chunk_misses), r);
        s.uncached_chunks.fetch_add(std::mem::take(&mut self.uncached_chunks), r);
        s.bounds_hits.fetch_add(std::mem::take(&mut self.bounds_hits), r);
        s.analyses.fetch_add(std::mem::take(&mut self.analyses), r);
        s.fallback_pieces.fetch_add(std::mem::take(&mut self.fallback_pieces), r);
    }
}

struct Scratch {
    owner: u64,
    st: LocalStats,
    l1: ChunkTable,
    segs: Vec<Segment>,
    build: Vec<TokBuild>,
    units: Vec<UnitRec>,
    recs: Vec<TokRec>,
    tmp: Vec<u32>,
    tmp2: Vec<u32>,
    widx: Vec<i32>,
}

thread_local! {
    static SCRATCH: RefCell<Option<Scratch>> = const { RefCell::new(None) };
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
const L2_SHARDS: usize = 64;
const BOUNDS_SHARDS: usize = 64;

type BoundsMap = FxHashMap<Box<[u8]>, SmallVec<[u32; 8]>>;

/// Birim başlangıcı (belge içi bayt) → parça sınırları (birime göre bayt, son sınır dahil).
/// Bağlamlı v1 yüzey profilleri ve dışarıdan verilen bölütlemeler için.
pub type BoundsOverride = FxHashMap<u32, SmallVec<[u32; 8]>>;

/// Kökten v2 tokenizer'ı.
pub struct Tokenizer {
    pub analyzer: &'static Analyzer,
    pub vocab: Arc<Vocab>,
    pub config: TokenizerConfig,
    id: u64,
    space_id: u32,
    l2: Box<[RwLock<ChunkTable>]>,
    bounds: Box<[RwLock<BoundsMap>]>,
    analysis: std::sync::OnceLock<crate::doc::AnalysisCache>,
    pub stats: Stats,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    /// Gömülü v1 sözlüğü ve varsayılan ayarlarla.
    pub fn new() -> Tokenizer {
        Self::with_vocab(vocab::default_vocab().clone(), TokenizerConfig::default())
    }

    pub fn with_config(config: TokenizerConfig) -> Tokenizer {
        Self::with_vocab(vocab::default_vocab().clone(), config)
    }

    pub fn with_vocab(vocab: Arc<Vocab>, config: TokenizerConfig) -> Tokenizer {
        let space_id = vocab.get(b" ").expect("sözlükte boşluk kimliği yok");
        let per = (config.l2_bytes / L2_SHARDS).max(64 << 10);
        Tokenizer {
            analyzer: Analyzer::global(),
            vocab,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            space_id,
            l2: (0..L2_SHARDS).map(|_| RwLock::new(ChunkTable::new(per))).collect(),
            bounds: (0..BOUNDS_SHARDS).map(|_| RwLock::new(FxHashMap::default())).collect(),
            analysis: std::sync::OnceLock::new(),
            config,
            stats: Stats::default(),
        }
    }

    pub(crate) fn analysis_cache(&self) -> &crate::doc::AnalysisCache {
        self.analysis.get_or_init(|| crate::doc::AnalysisCache::new(1 << 20))
    }

    /// Birimin (önbellekli) çözümlemesi.
    pub fn analyze_unit_cached(&self, unit: &str, parts: &UnitParts) -> Arc<crate::analyzer::UnitAnalysis> {
        if parts.kind.is_lexical() {
            self.analysis_cache().get_or(self.analyzer, unit, parts)
        } else {
            Arc::new(self.analyzer.analyze_unit(unit, parts))
        }
    }

    /// Akış kodlayıcısı için: tek boşluk/boşluk-dışı koşusunu açgözlü kodlar.
    pub(crate) fn encode_ws_run<S: TokenSink>(&self, bytes: &[u8], start: usize, sink: &mut S) {
        self.greedy(bytes, start, sink);
    }

    /// Akış kodlayıcısı için: `text[cs..ce]` öbeğini kodlar (`space` ise `text[cs-1]` boşluktur).
    pub(crate) fn encode_chunk_at<S: TokenSink>(&self, text: &str, cs: usize, ce: usize, space: bool, sink: &mut S) {
        self.with_scratch(|sc| self.encode_chunk(text, cs, ce, space, None, sink, sc));
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Sayaçlar. İş parçacığı sayaçları toplu aktarılır; bu iş parçacığınınkiler hemen eklenir,
    /// diğer iş parçacıklarının son ~16 bin olayı henüz görünmeyebilir.
    pub fn stats(&self) -> StatsSnapshot {
        SCRATCH.with(|cell| {
            if let Ok(mut g) = cell.try_borrow_mut() {
                if let Some(sc) = g.as_mut() {
                    if sc.owner == self.id {
                        sc.st.flush(&self.stats);
                    }
                }
            }
        });
        let s = &self.stats;
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        StatsSnapshot {
            l1_hits: g(&s.l1_hits),
            l2_hits: g(&s.l2_hits),
            chunk_misses: g(&s.chunk_misses),
            uncached_chunks: g(&s.uncached_chunks),
            bounds_hits: g(&s.bounds_hits),
            analyses: g(&s.analyses),
            fallback_pieces: g(&s.fallback_pieces),
        }
    }

    // ------------------------------------------------------------------
    // kamu kodlama API'si
    // ------------------------------------------------------------------

    /// Metni kodlar (kimlik + ofset).
    pub fn encode(&self, text: &str) -> Encoding {
        let mut enc = Encoding::default();
        self.encode_with(text, &mut OffsetsSink(&mut enc));
        enc
    }

    /// Yalnız kimlikler (en hızlı yol).
    pub fn encode_ids(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_with(text, &mut IdsSink(&mut ids));
        ids
    }

    /// Kimlikleri verilen vektöre ekler.
    pub fn encode_ids_into(&self, text: &str, ids: &mut Vec<u32>) {
        self.encode_with(text, &mut IdsSink(ids));
    }

    /// Genel kodlama girişi.
    pub fn encode_with<S: TokenSink>(&self, text: &str, sink: &mut S) {
        self.encode_impl(text, None, sink);
    }

    /// Sözcük/kesmeli birim sınırları dışarıdan verilerek kodlar (önbellekler kullanılmaz).
    /// Haritada olmayan birimler bağlamsız (`stable`) sınırlarla kodlanır. v1'in bağlamlı
    /// `causal`/`document` yüzey profilleri bu yolla birebir üretilir.
    pub fn encode_with_bounds<S: TokenSink>(&self, text: &str, ov: &BoundsOverride, sink: &mut S) {
        self.encode_impl(text, Some(ov), sink);
    }

    fn encode_impl<S: TokenSink>(&self, text: &str, ov: Option<&BoundsOverride>, sink: &mut S) {
        if self.config.add_bos {
            sink.token(BOS, 0, 0, tk::CONTROL, -1);
        }
        self.with_scratch(|sc| {
            self.encode_body(text, ov, sink, sc);
            if sc.st.total() >= 1 << 14 {
                sc.st.flush(&self.stats);
            }
        });
        if self.config.add_eos {
            sink.token(EOS, text.len() as u32, 0, tk::CONTROL, -1);
        }
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&mut Scratch) -> R) -> R {
        SCRATCH.with(|cell| {
            let mut g = cell.borrow_mut();
            let need_new = match g.as_ref() {
                Some(s) => s.owner != self.id,
                None => true,
            };
            if need_new {
                if let Some(old) = g.as_mut() {
                    // önceki tokenizer'ın sayaçları kaybolmasın diye bırakılır (sahibi farklı)
                    old.st = LocalStats::default();
                }
                *g = Some(Scratch {
                    owner: self.id,
                    st: LocalStats::default(),
                    l1: ChunkTable::new(self.config.l1_bytes),
                    segs: Vec::with_capacity(64),
                    build: Vec::with_capacity(64),
                    units: Vec::with_capacity(16),
                    recs: Vec::with_capacity(64),
                    tmp: Vec::with_capacity(64),
                    tmp2: Vec::with_capacity(64),
                    widx: Vec::with_capacity(16),
                });
            }
            f(g.as_mut().unwrap())
        })
    }

    /// İş parçacığının L1 önbelleğini boşaltır.
    pub fn clear_thread_cache(&self) {
        SCRATCH.with(|cell| {
            if let Some(s) = cell.borrow_mut().as_mut() {
                if s.owner == self.id {
                    s.l1.reset();
                }
            }
        });
    }

    /// Paylaşılan önbellekleri boşaltır.
    pub fn clear_shared_cache(&self) {
        for s in self.l2.iter() {
            s.write().reset();
        }
        for s in self.bounds.iter() {
            s.write().clear();
        }
    }

    fn encode_body<S: TokenSink>(&self, text: &str, ov: Option<&BoundsOverride>, sink: &mut S, sc: &mut Scratch) {
        let b = text.as_bytes();
        let n = b.len();
        let mut i = 0usize;
        let mut pending = false;
        while i < n {
            let (cls, l) = pretok::space_class(b, i);
            if cls == 1 {
                let s = i;
                i += 1;
                while i < n && b[i] == b' ' {
                    i += 1;
                }
                let mergeable = self.config.merge_space && i < n && pretok::space_class(b, i).0 == 0;
                let emit = if mergeable { i - s - 1 } else { i - s };
                if emit > 0 {
                    self.greedy(&b[s..s + emit], s, sink);
                }
                pending = mergeable;
                continue;
            }
            if cls == 2 {
                let s = i;
                i += l;
                while i < n {
                    let (c2, l2) = pretok::space_class(b, i);
                    if c2 != 2 {
                        break;
                    }
                    i += l2;
                }
                self.greedy(&b[s..i], s, sink);
                continue;
            }
            let e = pretok::chunk_end(b, i);
            self.encode_chunk(text, i, e, pending, ov, sink, sc);
            pending = false;
            i = e;
        }
    }

    #[inline]
    fn emit_view<S: TokenSink>(view: ChunkView<'_>, cs: usize, ce: usize, space: bool, sink: &mut S, widx: &mut Vec<i32>) {
        if S::UNITS {
            widx.clear();
            for u in view.units {
                widx.push(sink.unit(cs as u32, ce as u32, u));
            }
        }
        let mut pos = (cs - space as usize) as u32;
        for t in view.toks {
            let unit = if S::UNITS && t.unit != NO_UNIT { widx[t.unit as usize] } else { -1 };
            sink.token(t.id, pos, t.len as u32, t.kind, unit);
            pos += t.len as u32;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_chunk<S: TokenSink>(&self, text: &str, cs: usize, ce: usize, space: bool, ov: Option<&BoundsOverride>, sink: &mut S, sc: &mut Scratch) {
        let key = &text.as_bytes()[cs..ce];
        if ov.is_some() {
            self.build_chunk(text, cs, ce, space, ov, sc);
        } else if key.len() <= self.config.max_cached_chunk {
            let h = ChunkTable::hash_key(space, key);
            if let Some(v) = sc.l1.get(h, space, key) {
                sc.st.l1_hits += 1;
                Self::emit_view(v, cs, ce, space, sink, &mut sc.widx);
                return;
            }
            let shard = &self.l2[(h >> 58) as usize & (L2_SHARDS - 1)];
            {
                let g = shard.read();
                if let Some(v) = g.get(h, space, key) {
                    sc.st.l2_hits += 1;
                    Self::emit_view(v, cs, ce, space, sink, &mut sc.widx);
                    sc.l1.insert(h, space, key, v.toks, v.units);
                    return;
                }
            }
            sc.st.chunk_misses += 1;
            self.build_chunk(text, cs, ce, space, None, sc);
            let ok = sc.units.len() < NO_UNIT as usize && sc.build.iter().all(|t| t.len <= u16::MAX as u32);
            if ok {
                sc.recs.clear();
                sc.recs.extend(sc.build.iter().map(|t| TokRec { id: t.id, len: t.len as u16, kind: t.kind, unit: if t.unit == u32::MAX { NO_UNIT } else { t.unit as u8 } }));
                let v = ChunkView { toks: &sc.recs, units: &sc.units };
                Self::emit_view(v, cs, ce, space, sink, &mut sc.widx);
                sc.l1.insert(h, space, key, &sc.recs, &sc.units);
                // paylaşılan önbellek bir hızlandırmadır: çekişmede beklemek yerine atla
                if let Some(mut w) = shard.try_write() {
                    w.insert(h, space, key, &sc.recs, &sc.units);
                }
                return;
            }
        } else {
            sc.st.uncached_chunks += 1;
            self.build_chunk(text, cs, ce, space, None, sc);
        }
        // önbelleğe alınmayan öbek: doğrudan
        if S::UNITS {
            sc.widx.clear();
            for u in &sc.units {
                sc.widx.push(sink.unit(cs as u32, ce as u32, u));
            }
        }
        let mut pos = (cs - space as usize) as u32;
        for t in &sc.build {
            let unit = if S::UNITS && t.unit != u32::MAX { sc.widx[t.unit as usize] } else { -1 };
            sink.token(t.id, pos, t.len, t.kind, unit);
            pos += t.len;
        }
    }

    /// Bir öbeğin tokenlarını v1 `encode_segments` mantığıyla üretir.
    fn build_chunk(&self, text: &str, cs: usize, ce: usize, space: bool, ov: Option<&BoundsOverride>, sc: &mut Scratch) {
        sc.segs.clear();
        sc.build.clear();
        sc.units.clear();
        pretok::segment_chunk_into(text, cs, ce, &mut sc.segs);
        let segs = std::mem::take(&mut sc.segs);
        let n = segs.len();
        let mut bounds: SmallVec<[u32; 8]> = SmallVec::new();
        let mut i = 0;
        while i < n {
            let s = segs[i];
            let sp = space && i == 0;
            match s.kind {
                SegKind::Word | SegKind::Number => {
                    let is_unit = i + 2 < n && segs[i + 1].kind == SegKind::Apostrophe && segs[i + 2].kind == SegKind::Suffix;
                    if is_unit {
                        let kind = if s.kind == SegKind::Number { UnitKind::AposNumber } else { UnitKind::AposWord };
                        let (us, ue) = (s.start as usize, segs[i + 2].end as usize);
                        let parts = UnitParts { kind, base_end: s.end - s.start, apos_end: segs[i + 1].end - s.start, len: (ue - us) as u32 };
                        let unit = sc.units.len() as u32;
                        sc.units.push(UnitRec {
                            start: (us - cs) as u32,
                            end: (ue - cs) as u32,
                            base_end: s.end - cs as u32,
                            apos_end: segs[i + 1].end - cs as u32,
                            kind,
                        });
                        let ut = &text[us..ue];
                        match ov.and_then(|m| m.get(&(us as u32))) {
                            Some(b) => bounds.clone_from(b),
                            None => self.unit_bounds_cached(ut, &parts, &mut bounds, &mut sc.st),
                        }
                        let base_kind = if s.kind == SegKind::Number { tk::NUMBER } else { tk::ROOT };
                        self.emit_pieces(ut.as_bytes(), &bounds, sp, unit, |k| match k {
                            0 => base_kind,
                            1 => tk::APOS,
                            _ => tk::SUFFIX,
                        }, sc);
                        i += 3;
                        continue;
                    }
                    let st = s.text(text);
                    let unit = sc.units.len() as u32;
                    let kind = if s.kind == SegKind::Number { UnitKind::Number } else { UnitKind::Word };
                    sc.units.push(UnitRec { start: s.start - cs as u32, end: s.end - cs as u32, base_end: s.end - cs as u32, apos_end: s.end - cs as u32, kind });
                    if s.kind == SegKind::Number && self.config.split_digits {
                        for (k, b) in st.as_bytes().iter().enumerate() {
                            self.emit_piece(std::slice::from_ref(b), sp && k == 0, tk::NUMBER, unit, sc);
                        }
                    } else {
                        match ov.and_then(|m| m.get(&s.start)) {
                            Some(b) => bounds.clone_from(b),
                            None => self.word_bounds_cached(st, &mut bounds, &mut sc.st),
                        }
                        let k0 = if s.kind == SegKind::Number { tk::NUMBER } else { tk::ROOT };
                        self.emit_pieces(st.as_bytes(), &bounds, sp, unit, |k| if k == 0 { k0 } else { tk::SUFFIX }, sc);
                    }
                }
                SegKind::Punct | SegKind::Symbol | SegKind::Url | SegKind::Email | SegKind::Mention | SegKind::Apostrophe | SegKind::Suffix => {
                    let (ukind, tkind) = match s.kind {
                        SegKind::Symbol => (UnitKind::Symbol, tk::SYMBOL),
                        SegKind::Url => (UnitKind::Url, tk::URL),
                        SegKind::Email => (UnitKind::Email, tk::EMAIL),
                        SegKind::Mention => (UnitKind::Mention, tk::MENTION),
                        _ => (UnitKind::Punct, tk::PUNCT),
                    };
                    let unit = sc.units.len() as u32;
                    sc.units.push(UnitRec { start: s.start - cs as u32, end: s.end - cs as u32, base_end: s.end - cs as u32, apos_end: s.end - cs as u32, kind: ukind });
                    let bytes = s.text(text).as_bytes();
                    let v = &*self.vocab;
                    if s.kind == SegKind::Punct && bytes.len() > 1 && v.get(bytes).is_none() && !(sp && v.get_spaced(bytes).is_some()) {
                        // tekrar eden noktalama: karakter karakter (ilkine boşluk)
                        let st = s.text(text);
                        for (k, (ci, c)) in st.char_indices().enumerate() {
                            let cb = &bytes[ci..ci + c.len_utf8()];
                            self.emit_piece(cb, sp && k == 0, tkind, unit, sc);
                        }
                    } else {
                        self.emit_piece(bytes, sp, tkind, unit, sc);
                    }
                }
                SegKind::Space | SegKind::Whitespace => unreachable!("öbek içinde boşluk bölütü olamaz"),
            }
            i += 1;
        }
        sc.segs = segs;
    }

    fn emit_pieces(&self, word: &[u8], bounds: &[u32], space: bool, unit: u32, kind_of: impl Fn(usize) -> u8, sc: &mut Scratch) {
        let mut prev = 0usize;
        for (k, &b) in bounds.iter().enumerate() {
            let b = b as usize;
            self.emit_piece(&word[prev..b], space && k == 0, kind_of(k), unit, sc);
            prev = b;
        }
    }

    /// Bir yüzey parçasını (isteğe bağlı önündeki boşlukla) kimliklere çevirir (v1 `emit_piece`).
    fn emit_piece(&self, bytes: &[u8], space: bool, kind: u8, unit: u32, sc: &mut Scratch) {
        let v = &*self.vocab;
        if self.config.split_digits && bytes.len() > 1 && bytes[0].is_ascii_digit() && bytes.iter().all(|b| b.is_ascii_digit() || matches!(b, b'.' | b',' | b':')) {
            for (k, b) in bytes.iter().enumerate() {
                self.emit_piece(std::slice::from_ref(b), space && k == 0, kind, unit, sc);
            }
            return;
        }
        if space {
            if let Some(id) = v.get_spaced(bytes) {
                sc.build.push(TokBuild { id, len: bytes.len() as u32 + 1, kind: kind | tk::LEAD_SPACE, unit });
                return;
            }
            if let Some(id) = v.get(bytes) {
                sc.build.push(TokBuild { id: self.space_id, len: 1, kind: tk::SPACE, unit: u32::MAX });
                sc.build.push(TokBuild { id, len: bytes.len() as u32, kind, unit });
                return;
            }
            let mut key: SmallVec<[u8; 64]> = SmallVec::with_capacity(bytes.len() + 1);
            key.push(b' ');
            key.extend_from_slice(bytes);
            self.push_fallback(&key, kind, unit, true, sc);
            return;
        }
        if let Some(id) = v.get(bytes) {
            sc.build.push(TokBuild { id, len: bytes.len() as u32, kind, unit });
            return;
        }
        self.push_fallback(bytes, kind, unit, false, sc);
    }

    fn push_fallback(&self, bytes: &[u8], kind: u8, unit: u32, lead: bool, sc: &mut Scratch) {
        let v = &*self.vocab;
        sc.tmp.clear();
        let fb = v.encode_fallback(bytes, &mut sc.tmp, &mut sc.tmp2);
        if fb {
            sc.st.fallback_pieces += 1;
        }
        for (k, &id) in sc.tmp.iter().enumerate() {
            let mut kd = kind;
            if fb {
                kd |= tk::FALLBACK;
            }
            if lead && k == 0 {
                kd |= tk::LEAD_SPACE;
            }
            sc.build.push(TokBuild { id, len: v.token_len(id) as u32, kind: kd, unit });
        }
    }

    /// Boşluk dizileri için açgözlü en uzun eşleşme (v1 `greedy`).
    fn greedy<S: TokenSink>(&self, bytes: &[u8], start: usize, sink: &mut S) {
        let v = &*self.vocab;
        let kind = if bytes.iter().all(|&b| b == b' ') { tk::SPACE } else { tk::WS };
        let mut i = 0;
        while i < bytes.len() {
            let maxl = (bytes.len() - i).min(v.max_len).min(32);
            let mut found = false;
            for l in (1..=maxl).rev() {
                if let Some(id) = v.get(&bytes[i..i + l]) {
                    sink.token(id, (start + i) as u32, l as u32, kind, -1);
                    i += l;
                    found = true;
                    break;
                }
            }
            if !found {
                sink.token(v.byte_ids[bytes[i] as usize], (start + i) as u32, 1, kind | tk::FALLBACK, -1);
                i += 1;
            }
        }
    }

    // ------------------------------------------------------------------
    // sözcük sınırı önbelleği
    // ------------------------------------------------------------------

    #[inline]
    fn bounds_shard(key: &[u8]) -> usize {
        (crate::hash::fast_hash(key) >> 58) as usize & (BOUNDS_SHARDS - 1)
    }

    fn word_bounds_cached(&self, w: &str, out: &mut SmallVec<[u32; 8]>, st: &mut LocalStats) {
        let key = w.as_bytes();
        let shard = &self.bounds[Self::bounds_shard(key)];
        if let Some(b) = shard.read().get(key) {
            st.bounds_hits += 1;
            out.clone_from(b);
            return;
        }
        st.analyses += 1;
        self.analyzer.word_bounds(w, out);
        if let Some(mut g) = shard.try_write() {
            if g.len() < self.config.bounds_entries / BOUNDS_SHARDS {
                g.insert(key.into(), out.clone());
            }
        }
    }

    fn unit_bounds_cached(&self, unit: &str, parts: &UnitParts, out: &mut SmallVec<[u32; 8]>, st: &mut LocalStats) {
        let mut key: SmallVec<[u8; 64]> = SmallVec::new();
        key.push(0xFF);
        key.push(parts.kind as u8);
        key.extend_from_slice(unit.as_bytes());
        let shard = &self.bounds[Self::bounds_shard(&key)];
        if let Some(b) = shard.read().get(&key[..]) {
            st.bounds_hits += 1;
            out.clone_from(b);
            return;
        }
        st.analyses += 1;
        self.analyzer.unit_bounds(unit, parts, out);
        if let Some(mut g) = shard.try_write() {
            if g.len() < self.config.bounds_entries / BOUNDS_SHARDS {
                g.insert(key[..].into(), out.clone());
            }
        }
    }

    /// Hazır sözcük sınırlarını paylaşılan önbelleğe yazar (GPU/toplu ön-çözümleme).
    pub fn insert_word_bounds(&self, items: &[(&str, SmallVec<[u32; 8]>)]) {
        let mut by: Vec<Vec<(Box<[u8]>, SmallVec<[u32; 8]>)>> = (0..BOUNDS_SHARDS).map(|_| Vec::new()).collect();
        for (w, b) in items {
            by[Self::bounds_shard(w.as_bytes())].push((w.as_bytes().into(), b.clone()));
        }
        let cap = self.config.bounds_entries / BOUNDS_SHARDS;
        by.into_par_iter().enumerate().for_each(|(i, list)| {
            let mut g = self.bounds[i].write();
            for (k, v) in list {
                if g.len() >= cap {
                    break;
                }
                g.insert(k, v);
            }
        });
    }

    /// Sözcük sınırı önbelleğinde var mı?
    pub fn has_word_bounds(&self, w: &str) -> bool {
        self.bounds[Self::bounds_shard(w.as_bytes())].read().contains_key(w.as_bytes())
    }

    pub fn word_bounds_len(&self) -> usize {
        self.bounds.iter().map(|s| s.read().len()).sum()
    }

    /// Metinlerdeki (kesmeli birim dışındaki) benzersiz sözcükler; önbellekte olanlar atlanır.
    ///
    /// Belge grupları paralel taranır, sözcükler özetlerine göre 64 parçaya dağıtılır ve
    /// her parça ayrı iş parçacığında tekilleştirilir (büyük küme birleştirmesi yok).
    /// Sonuç sırası iş parçacığı sayısından bağımsızdır (sıralı).
    pub fn collect_unknown_words<'a>(&self, texts: &[&'a str]) -> Vec<&'a str> {
        const P: usize = 64;
        let groups = Self::plan_groups(texts, 1 << 20);
        let parts: Vec<Vec<Vec<&'a str>>> = groups
            .par_iter()
            .map(|g| {
                let mut buckets: Vec<Vec<&'a str>> = (0..P).map(|_| Vec::new()).collect();
                let mut seen = rustc_hash::FxHashSet::<&'a str>::default();
                let mut segs = Vec::new();
                for t in &texts[g.clone()] {
                    let t: &'a str = t;
                    pretok::segment_into(t, &mut segs);
                    let n = segs.len();
                    let mut i = 0;
                    while i < n {
                        let s = segs[i];
                        if s.kind == SegKind::Word {
                            if i + 2 < n && segs[i + 1].kind == SegKind::Apostrophe && segs[i + 2].kind == SegKind::Suffix {
                                i += 2;
                            } else {
                                let w = &t[s.start as usize..s.end as usize];
                                if seen.insert(w) {
                                    buckets[(crate::hash::fast_hash(w.as_bytes()) >> 58) as usize & (P - 1)].push(w);
                                }
                            }
                        }
                        i += 1;
                    }
                }
                buckets
            })
            .collect();
        let mut out: Vec<&'a str> = (0..P)
            .into_par_iter()
            .flat_map_iter(|b| {
                let mut set = rustc_hash::FxHashSet::<&'a str>::default();
                for p in &parts {
                    set.extend(p[b].iter().copied());
                }
                let shard = &self.bounds;
                let mut v: Vec<&'a str> = set.into_iter().filter(|w| !shard[Self::bounds_shard(w.as_bytes())].read().contains_key(w.as_bytes())).collect();
                v.sort_unstable();
                v
            })
            .collect();
        out.par_sort_unstable();
        out
    }

    // ------------------------------------------------------------------
    // çözme
    // ------------------------------------------------------------------

    /// Kimlikleri baytlara çevirir (kayıpsız; kontrol kimlikleri atlanır).
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 5);
        self.decode_into(ids, &mut out);
        out
    }

    pub fn decode_into(&self, ids: &[u32], out: &mut Vec<u8>) {
        self.vocab.decode_into(ids, out);
    }

    /// Kimlikleri metne çevirir.
    pub fn decode(&self, ids: &[u32]) -> String {
        match String::from_utf8(self.decode_bytes(ids)) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        }
    }

    pub fn id_to_token(&self, id: u32) -> String {
        self.vocab.token_str(id)
    }

    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok.as_bytes()).or_else(|| self.vocab.special_id(tok))
    }

    pub fn tokens(&self, ids: &[u32]) -> Vec<String> {
        ids.iter().map(|&i| self.id_to_token(i)).collect()
    }

    // ------------------------------------------------------------------
    // toplu işlem
    // ------------------------------------------------------------------

    /// Belgeleri yaklaşık eşit bayt bütçeli ardışık gruplara böler.
    pub fn plan_groups(texts: &[&str], target_bytes: usize) -> Vec<std::ops::Range<usize>> {
        let mut out = Vec::new();
        let mut s = 0;
        let mut acc = 0usize;
        for (i, t) in texts.iter().enumerate() {
            acc += t.len() + 16;
            if acc >= target_bytes {
                out.push(s..i + 1);
                s = i + 1;
                acc = 0;
            }
        }
        if s < texts.len() {
            out.push(s..texts.len());
        }
        out
    }

    /// Belgeleri paralel kodlar; düz kimlik dizisi + belge başlangıçları.
    pub fn encode_batch_flat(&self, texts: &[&str]) -> FlatIds {
        let groups = Self::plan_groups(texts, 1 << 18);
        let parts: Vec<(Vec<u32>, Vec<u32>)> = groups
            .par_iter()
            .map(|g| {
                let bytes: usize = texts[g.clone()].iter().map(|t| t.len()).sum();
                let mut ids = Vec::with_capacity(bytes / 3 + 16);
                let mut lens = Vec::with_capacity(g.len());
                for t in &texts[g.clone()] {
                    let b = ids.len();
                    self.encode_with(t, &mut IdsSink(&mut ids));
                    lens.push((ids.len() - b) as u32);
                }
                (ids, lens)
            })
            .collect();
        let total: usize = parts.iter().map(|p| p.0.len()).sum();
        let mut out = FlatIds { ids: Vec::with_capacity(total), offsets: Vec::with_capacity(texts.len() + 1) };
        out.offsets.push(0);
        for (ids, lens) in parts {
            out.ids.extend_from_slice(&ids);
            for l in lens {
                let last = *out.offsets.last().unwrap();
                out.offsets.push(last + l as u64);
            }
        }
        out
    }

    /// Belgeleri paralel kodlar; yalnız kimlikler.
    pub fn encode_batch_ids(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode_ids(t)).collect()
    }

    /// Belgeleri paralel kodlar (kimlik + ofset).
    pub fn encode_batch(&self, texts: &[&str]) -> Vec<Encoding> {
        texts.par_iter().map(|t| self.encode(t)).collect()
    }

    pub fn decode_batch(&self, batch: &[Vec<u32>]) -> Vec<String> {
        batch.par_iter().map(|ids| self.decode(ids)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tk_() -> &'static Tokenizer {
        static T: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
        T.get_or_init(Tokenizer::new)
    }

    #[test]
    fn roundtrip_and_pieces() {
        let t = tk_();
        let text = "Gözlükçülerimizden biri geldi.";
        let e = t.encode(text);
        assert_eq!(t.decode(&e.ids), text);
        let toks = t.tokens(&e.ids);
        assert_eq!(&toks[..6], &["Göz", "lük", "çü", "ler", "imiz", "den"]);
        assert_eq!(&toks[6..8], &[" bir", "i"]);
        for (k, (a, b)) in e.offsets.iter().enumerate() {
            assert_eq!(&text.as_bytes()[*a as usize..*b as usize], t.vocab.bytes_of(e.ids[k]));
        }
    }

    #[test]
    fn plan_ids() {
        let t = tk_();
        assert_eq!(t.encode_ids("Elma düştü."), vec![1735, 1668, 610, 62]);
        assert_eq!(t.encode_ids("Elma yedim."), vec![1735, 3465, 600, 125, 62]);
        assert_eq!(t.encode_ids("<extra_0>"), vec![76, 117, 136, 107294, 111, 64, 78]);
    }

    #[test]
    fn lossless_on_hard_inputs() {
        let t = tk_();
        for text in [
            "",
            " ",
            "   başta boşluk",
            "Işık   söndü.\r\n\r\n\tYeni satır",
            "go\u{0308}l ve 🧑\u{200D}💻 <s> </s> <pad>",
            "https://ornek.org/ki?x=de ali@ornek.com @kitaplar #kitaplardan",
            "1.234,50 TL, 09.30'da, 2024'te, 3. madde",
            "“ev”... Hâlâ kâr? ﷽ 漢字 Ελληνικά кириллица",
            "\u{0}\u{1}\u{7f} control",
            "sonda boşluk   ",
            "\u{a0}ç\u{3000}x\u{2003} y",
        ] {
            for _ in 0..2 {
                let e = t.encode(text);
                assert_eq!(t.decode_bytes(&e.ids), text.as_bytes(), "{text:?}");
                assert!(e.ids.iter().all(|&i| !t.vocab.is_special(i)), "{text:?}");
                let ids = t.encode_ids(text);
                assert_eq!(ids, e.ids);
            }
        }
    }

    #[test]
    fn flat_batch_order() {
        let t = tk_();
        let docs: Vec<String> = (0..500).map(|i| format!("Belge {i}: evlerimizden geldik, {i}'de döndük.")).collect();
        let refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
        let flat = t.encode_batch_flat(&refs);
        assert_eq!(flat.docs(), 500);
        for (d, s) in refs.iter().enumerate() {
            assert_eq!(flat.doc(d), t.encode_ids(s).as_slice());
        }
    }

    #[test]
    fn full_sink_units() {
        let t = tk_();
        let text = "Ankara'ya   geldik. 2024'te!";
        let mut s = FullSink::default();
        t.encode_with(text, &mut s);
        let kinds: Vec<UnitKind> = s.units.iter().map(|u| u.kind).collect();
        assert_eq!(kinds, vec![UnitKind::AposWord, UnitKind::Word, UnitKind::Punct, UnitKind::AposNumber, UnitKind::Punct]);
        for (k, &u) in s.units_of.iter().enumerate() {
            if u >= 0 {
                let r = s.units[u as usize];
                let st = s.starts[k] + if s.kinds[k] & tk::LEAD_SPACE != 0 { 1 } else { 0 };
                assert!(st >= r.start && s.starts[k] + s.lens[k] <= r.end, "token {k}");
            }
        }
    }
}
