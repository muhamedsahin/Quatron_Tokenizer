//! Şema v2 belge vektörleri: token, yazı birimi, aday, biçimbirim, kanal ve sınır tabloları.
//!
//! Bütün aralıklar belge içi, soldan kapsayan sağdan hariç UTF-8 bayt aralıklarıdır.
//! Değişken uzunluklu diziler başlangıç (CSR) dizileriyle saklanır. Yalnız istenen
//! kanalların sütunları doldurulur; istenmeyen sütun boş kalır (ayırma yok).

use crate::analyzer::{Analyzer, UnitAnalysis, UnitKind, UnitParts, CF_SURFACE};
use crate::boundary;
use crate::context::{self, Context, CtxUnit, Weights};
use crate::encoder::{tk, FullSink, Tokenizer};
use crate::error::KoktenError;
use crate::features::{self, FeatureRow, NCH};
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use serde::Serialize;
use std::sync::Arc;

pub const SCHEMA_MAJOR: u32 = 2;
pub const SCHEMA_MINOR: u32 = 0;

/// İstenen kanallar (bit kümesi).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Default)]
pub struct Channels(pub u32);

impl Channels {
    pub const IDS: u32 = 0;
    pub const OFFSETS: u32 = 1;
    pub const KINDS: u32 = 2;
    pub const WORDS: u32 = 4;
    pub const MORPH: u32 = 8;
    pub const FEATURES: u32 = 16;
    pub const BOUNDARY: u32 = 32;
    pub const CAUSAL: u32 = 64;
    pub const SYNTAX: u32 = 128;
    pub const ALL_LOCAL: u32 = Self::OFFSETS | Self::KINDS | Self::WORDS | Self::MORPH | Self::FEATURES | Self::BOUNDARY | Self::CAUSAL;

    #[inline]
    pub fn has(self, f: u32) -> bool {
        self.0 & f != 0
    }

    /// `"morph,features,boundary"` biçiminden. `syntax` ayrıştırılır ama model paketi
    /// yoksa kodlama sırasında açık hata verir.
    pub fn parse(s: &str) -> Result<Channels, KoktenError> {
        let mut c = 0u32;
        for p in s.split([',', ' ', '+']).filter(|p| !p.is_empty()) {
            c |= match p.trim().to_ascii_lowercase().as_str() {
                "ids" => 0,
                "offsets" => Self::OFFSETS,
                "kinds" => Self::KINDS,
                "words" => Self::WORDS | Self::OFFSETS,
                "morph" => Self::MORPH | Self::WORDS | Self::OFFSETS,
                "features" | "feats" => Self::FEATURES | Self::WORDS | Self::OFFSETS,
                "boundary" => Self::BOUNDARY | Self::WORDS | Self::OFFSETS,
                "causal" => Self::CAUSAL | Self::WORDS | Self::OFFSETS,
                "syntax" => Self::SYNTAX | Self::WORDS | Self::OFFSETS,
                "all" => Self::ALL_LOCAL,
                other => return Err(KoktenError::Config(format!("bilinmeyen kanal: {other}"))),
            };
        }
        Ok(Channels(c))
    }

    pub fn names(self) -> Vec<&'static str> {
        let mut v = vec!["ids"];
        for (f, n) in [
            (Self::OFFSETS, "offsets"),
            (Self::KINDS, "kinds"),
            (Self::WORDS, "words"),
            (Self::MORPH, "morph"),
            (Self::FEATURES, "features"),
            (Self::BOUNDARY, "boundary"),
            (Self::CAUSAL, "causal"),
            (Self::SYNTAX, "syntax"),
        ] {
            if self.has(f) {
                v.push(n);
            }
        }
        v
    }
}

/// Vektör kodlama seçenekleri.
#[derive(Clone, Debug, Serialize)]
pub struct VectorOptions {
    pub channels: Channels,
    pub context: Context,
    /// Birim başına saklanacak en çok aday (seçilen aday her zaman dahil).
    pub max_cands: usize,
}

impl Default for VectorOptions {
    fn default() -> Self {
        VectorOptions { channels: Channels(Channels::ALL_LOCAL), context: Context::Stable, max_cands: 16 }
    }
}

/// Belge düzeyi kimlik bilgisi.
#[derive(Clone, Debug, Serialize)]
pub struct DocMeta {
    pub schema_major: u32,
    pub schema_minor: u32,
    pub vocab_hash: String,
    pub grammar_hash: String,
    pub channel_registry_hash: String,
    pub context: Context,
    pub channels: Vec<&'static str>,
    pub raw_nbytes: u64,
}

/// Bir belgenin sütunları.
#[derive(Clone, Debug, Default, Serialize)]
pub struct DocVectors {
    // ---- tokenlar [T] ----
    pub token_id: Vec<u32>,
    pub token_start: Vec<u32>,
    pub token_end: Vec<u32>,
    pub token_kind: Vec<u8>,
    /// Yazı birimi (−1: saf boşluk/kontrol).
    pub token_word: Vec<i32>,
    /// Seçilen adayın, tokenın ilk boşluk dışı baytını kapsayan biçimbirimi (−1: yok).
    pub token_morph: Vec<i32>,
    // ---- yazı birimleri [W] ----
    pub word_start: Vec<u32>,
    pub word_end: Vec<u32>,
    pub word_kind: Vec<u8>,
    pub word_chosen: Vec<u16>,
    pub word_complete: Vec<u8>,
    /// Birimin kapandığı (bilgisinin kullanılabildiği) token konumu.
    pub word_available_at: Vec<u32>,
    pub word_cand_start: Vec<u32>,
    // ---- adaylar ----
    pub cand_entry: Vec<u32>,
    pub cand_root_pos: Vec<u8>,
    pub cand_flags: Vec<u16>,
    pub cand_cost: Vec<i32>,
    pub cand_prob: Vec<f32>,
    pub cand_morph_start: Vec<u32>,
    // ---- biçimbirimler [M] ----
    pub morph_id: Vec<u8>,
    pub morph_start: Vec<u32>,
    pub morph_end: Vec<u32>,
    // ---- kanallar [W × C] ----
    pub feat_value: Vec<u8>,
    pub feat_status: Vec<u8>,
    pub feat_conf: Vec<u8>,
    // ---- sınır adayları [B] ----
    pub boundary_gap: Vec<u32>,
    pub boundary_p: Vec<f32>,
    pub boundary_status: Vec<u8>,
    pub boundary_evidence: Vec<u16>,
    pub boundary_available_at: Vec<u32>,
    pub meta: Option<DocMeta>,
}

impl DocVectors {
    pub fn num_tokens(&self) -> usize {
        self.token_id.len()
    }
    pub fn num_words(&self) -> usize {
        self.word_start.len()
    }
    /// Birim `w` için kanal satırı.
    pub fn features(&self, w: usize) -> FeatureRow {
        let mut r = FeatureRow::default();
        let o = w * NCH;
        r.value.copy_from_slice(&self.feat_value[o..o + NCH]);
        r.status.copy_from_slice(&self.feat_status[o..o + NCH]);
        r.conf.copy_from_slice(&self.feat_conf[o..o + NCH]);
        r
    }
    /// Birim `w`'nin aday aralığı.
    pub fn cands(&self, w: usize) -> std::ops::Range<usize> {
        self.word_cand_start[w] as usize..self.word_cand_start[w + 1] as usize
    }
    /// Aday `c`'nin biçimbirim aralığı.
    pub fn morphs(&self, c: usize) -> std::ops::Range<usize> {
        self.cand_morph_start[c] as usize..self.cand_morph_start[c + 1] as usize
    }
    /// Seçilen adayın biçimbirim aralığı.
    pub fn chosen_morphs(&self, w: usize) -> std::ops::Range<usize> {
        if self.cands(w).is_empty() {
            return 0..0;
        }
        let c = self.word_cand_start[w] as usize + self.word_chosen[w] as usize;
        self.morphs(c)
    }

    /// Nedensel kanal tensörü: konum `t`'de, `available_at == t` olan birimlerden **son
    /// sözcük biriminin** satırı (yalnız noktalama/simge kapandıysa sonuncusu); hiçbiri
    /// yoksa `Pending` maskesi. Eğitim girdisi için `[T × C]`.
    pub fn causal_feature_tensor(&self) -> (Vec<u8>, Vec<u8>) {
        let t = self.token_id.len();
        let mut val = vec![0u8; t * NCH];
        let mut st = vec![features::Status::Pending as u8; t * NCH];
        if self.feat_value.is_empty() || self.word_available_at.len() != self.num_words() {
            return (val, st);
        }
        let mut lexical_at = vec![false; t];
        for w in 0..self.num_words() {
            let at = self.word_available_at[w] as usize;
            let lexical = UnitKind::from_code(self.word_kind[w]).map(|k| k.is_lexical()).unwrap_or(false);
            if at < t && (lexical || !lexical_at[at]) {
                lexical_at[at] |= lexical;
                val[at * NCH..(at + 1) * NCH].copy_from_slice(&self.feat_value[w * NCH..(w + 1) * NCH]);
                st[at * NCH..(at + 1) * NCH].copy_from_slice(&self.feat_status[w * NCH..(w + 1) * NCH]);
            }
        }
        (val, st)
    }
}

/// Paylaşılan analiz önbelleği (birim metni + türü → aday listesi).
pub(crate) struct AnalysisCache {
    shards: Box<[RwLock<FxHashMap<Box<[u8]>, Arc<UnitAnalysis>>>]>,
    cap_per_shard: usize,
}

impl AnalysisCache {
    pub(crate) fn new(entries: usize) -> Self {
        AnalysisCache { shards: (0..64).map(|_| RwLock::new(FxHashMap::default())).collect(), cap_per_shard: (entries / 64).max(16) }
    }
    pub(crate) fn get_or(&self, an: &Analyzer, unit: &str, parts: &UnitParts) -> Arc<UnitAnalysis> {
        let mut key: smallvec::SmallVec<[u8; 64]> = smallvec::SmallVec::new();
        key.push(parts.kind as u8);
        key.push(parts.base_end.min(255) as u8);
        key.extend_from_slice(unit.as_bytes());
        let sh = &self.shards[(crate::hash::fast_hash(&key) >> 58) as usize & 63];
        if let Some(v) = sh.read().get(&key[..]) {
            return v.clone();
        }
        let ua = Arc::new(an.analyze_unit(unit, parts));
        let mut g = sh.write();
        if g.len() < self.cap_per_shard {
            g.insert(key[..].into(), ua.clone());
        }
        ua
    }
}

/// `starts` sıralı token başlangıçlarında `byte` ve sonrası başlayan ilk token.
pub fn first_token_at(starts: &[u32], byte: u32) -> u32 {
    starts.partition_point(|&s| s < byte) as u32
}

/// `byte` konumunu içeren token (bitişik tokenlarda başlangıcı `byte`'tan küçük-eşit son token).
pub fn token_containing(starts: &[u32], byte: u32) -> u32 {
    (starts.partition_point(|&s| s <= byte).max(1) - 1) as u32
}

/// `chunk_end`'de kapanan öbeğin erişim anı (nedensel tanım; akışla birebir).
pub fn closure_token(text: &str, starts: &[u32], chunk_end: u32, t_content: u32) -> u32 {
    let e = chunk_end as usize;
    if e >= text.len() {
        return t_content;
    }
    let (_, l) = crate::pretok::space_class(text.as_bytes(), e);
    token_containing(starts, (e + l - 1) as u32).min(t_content)
}

/// Bir metindeki çözümlenmiş yazı birimi (v1 `analyze_text` karşılığı).
#[derive(Clone, Debug, Serialize)]
pub struct TextUnit {
    pub start: u32,
    pub end: u32,
    pub kind: UnitKind,
    pub analysis: UnitAnalysis,
}

impl TextUnit {
    pub fn text<'a>(&self, text: &'a str) -> &'a str {
        &text[self.start as usize..self.end as usize]
    }
}

impl Tokenizer {
    /// Birimleri çözümler ve bağlamla yeniden sıralar.
    fn analyze_sink_units(&self, text: &str, sink: &FullSink, ctx: Context) -> Vec<UnitAnalysis> {
        let mut uas: Vec<UnitAnalysis> = Vec::with_capacity(sink.units.len());
        for u in &sink.units {
            let ut = &text[u.start as usize..u.end as usize];
            let parts = UnitParts { kind: u.kind, base_end: u.base_end - u.start, apos_end: u.apos_end - u.start, len: u.end - u.start };
            if u.kind.is_lexical() {
                uas.push((*self.analysis_cache().get_or(self.analyzer, ut, &parts)).clone());
            } else {
                uas.push(self.analyzer.analyze_unit(ut, &parts));
            }
        }
        if ctx != Context::Stable {
            let mut cu: Vec<CtxUnit<'_>> = Vec::with_capacity(uas.len());
            for (u, (ua, close)) in sink.units.iter().zip(uas.iter_mut().zip(&sink.unit_close)) {
                cu.push(CtxUnit { text: &text[u.start as usize..u.end as usize], start: u.start as usize, end: u.end as usize, chunk_end: *close as usize, ua });
            }
            context::rerank(self.analyzer, text, &mut cu, ctx, &Weights::default());
        }
        uas
    }

    /// Metni yazı birimlerine ayırıp her birinin adaylarını ve bağlamla seçilen adayı verir
    /// (v1 `Analyzer::analyze_text` karşılığı; noktalama ve simgeler de birim olarak döner).
    pub fn analyze_text(&self, text: &str, ctx: Context) -> Vec<TextUnit> {
        let mut sink = FullSink::default();
        self.encode_with(text, &mut sink);
        let uas = self.analyze_sink_units(text, &sink, ctx);
        sink.units.iter().zip(uas).map(|(u, a)| TextUnit { start: u.start, end: u.end, kind: u.kind, analysis: a }).collect()
    }

    /// Metnin seçilen çözümlere göre yüzey parçaları (`göz+lük+çü …`), boşluk ve noktalama
    /// dahil; birleşimi metnin kendisidir (v1 `segment_text` karşılığı).
    pub fn segment_text(&self, text: &str, ctx: Context) -> Vec<(u32, u32, &'static str)> {
        let units = self.analyze_text(text, ctx);
        let mut out = Vec::new();
        let mut pos = 0u32;
        for u in &units {
            if u.start > pos {
                out.push((pos, u.start, "SPACE"));
            }
            match u.analysis.best() {
                Some(c) => {
                    let mut prev = u.start;
                    for s in &c.segs {
                        out.push((prev, u.start + s.end, crate::analyzer::morph_label(s.morph)));
                        prev = u.start + s.end;
                    }
                }
                None => out.push((u.start, u.end, u.kind.name())),
            }
            pos = u.end;
        }
        if (pos as usize) < text.len() {
            out.push((pos, text.len() as u32, "SPACE"));
        }
        out
    }

    /// Belgeleri paralel vektörler (sıra korunur).
    pub fn encode_vectors_batch(&self, texts: &[&str], opts: &VectorOptions) -> Result<Vec<DocVectors>, KoktenError> {
        use rayon::prelude::*;
        texts.par_iter().map(|t| self.encode_vectors(t, opts)).collect()
    }

    /// Şema v2 belge vektörleri.
    pub fn encode_vectors(&self, text: &str, opts: &VectorOptions) -> Result<DocVectors, KoktenError> {
        if opts.channels.has(Channels::SYNTAX) {
            return Err(KoktenError::ModelPackageMissing {
                channel: "syntax".into(),
                package: "kokten2-syntax-tr (biaffine bağımlılık modeli)".into(),
                hint: "Sözdizimi kanalı eğitilmiş bir model paketi ister; bu sürümde paket yüklenmedi. \
                       'morph,features,boundary,causal' kanalları paket gerektirmez."
                    .into(),
            });
        }
        let ch = opts.channels;
        let mut sink = FullSink::default();
        self.encode_with(text, &mut sink);
        let mut d = DocVectors { token_id: std::mem::take(&mut sink.ids), ..Default::default() };
        let t = d.token_id.len();
        if ch.has(Channels::OFFSETS) {
            d.token_start = sink.starts.clone();
            d.token_end = sink.starts.iter().zip(&sink.lens).map(|(s, l)| s + l).collect();
        }
        if ch.has(Channels::KINDS) {
            d.token_kind = sink.kinds.clone();
        }
        let need_words = ch.has(Channels::WORDS) || ch.has(Channels::MORPH) || ch.has(Channels::FEATURES) || ch.has(Channels::BOUNDARY) || ch.has(Channels::CAUSAL);
        if need_words {
            d.token_word = sink.units_of.clone();
            let nw = sink.units.len();
            d.word_start = sink.units.iter().map(|u| u.start).collect();
            d.word_end = sink.units.iter().map(|u| u.end).collect();
            d.word_kind = sink.units.iter().map(|u| u.kind as u8).collect();
            if ch.has(Channels::CAUSAL) || ch.has(Channels::BOUNDARY) {
                // Kapanma: öbeği bitiren karakterin **son baytını** taşıyan token.
                // (Çok baytlı bir boşluğun ilk baytı, onun boşluk olduğunu henüz kanıtlamaz.)
                // Belge sonunda kapanan öbek: içerik tokenlarının sonu (varsa EOS konumu).
                let t_content = (t - self.config.add_eos as usize) as u32;
                d.word_available_at = sink.unit_close.iter().map(|&e| closure_token(text, &sink.starts, e, t_content)).collect();
            }
            let need_an = ch.has(Channels::MORPH) || ch.has(Channels::FEATURES) || ch.has(Channels::BOUNDARY);
            if need_an {
                let uas = self.analyze_sink_units(text, &sink, opts.context);
                // adaylar ve biçimbirimler
                d.word_chosen = Vec::with_capacity(nw);
                d.word_complete = Vec::with_capacity(nw);
                if ch.has(Channels::MORPH) || ch.has(Channels::FEATURES) {
                    d.word_cand_start.push(0);
                    d.cand_morph_start.push(0);
                }
                let mut row = FeatureRow::default();
                for (wi, (u, ua)) in sink.units.iter().zip(&uas).enumerate() {
                    let _ = wi;
                    // seçilen adayı koruyarak kes
                    let keep = opts.max_cands.max(1);
                    let chosen = ua.chosen as usize;
                    let kept: Vec<usize> = if ua.cands.len() <= keep {
                        (0..ua.cands.len()).collect()
                    } else {
                        let mut v: Vec<usize> = (0..keep).collect();
                        if chosen >= keep {
                            v[keep - 1] = chosen;
                        }
                        v
                    };
                    let chosen_k = kept.iter().position(|&k| k == chosen).unwrap_or(0);
                    d.word_chosen.push(chosen_k as u16);
                    d.word_complete.push((ua.complete && kept.len() == ua.cands.len()) as u8);
                    if ch.has(Channels::MORPH) || ch.has(Channels::FEATURES) {
                        for &k in &kept {
                            let c = &ua.cands[k];
                            d.cand_entry.push(c.entry);
                            d.cand_root_pos.push(c.root_pos.code());
                            d.cand_flags.push(c.flags);
                            d.cand_cost.push(c.cost);
                            d.cand_prob.push(c.prob);
                            if ch.has(Channels::MORPH) {
                                let mut prev = u.start;
                                for s in &c.segs {
                                    d.morph_id.push(s.morph);
                                    d.morph_start.push(prev);
                                    d.morph_end.push(u.start + s.end);
                                    prev = u.start + s.end;
                                }
                            }
                            d.cand_morph_start.push(d.morph_id.len() as u32);
                        }
                        d.word_cand_start.push(d.cand_entry.len() as u32);
                    }
                    if ch.has(Channels::FEATURES) {
                        let ut = &text[u.start as usize..u.end as usize];
                        features::word_features(ua, ut, &mut row);
                        d.feat_value.extend_from_slice(&row.value);
                        d.feat_status.extend_from_slice(&row.status);
                        d.feat_conf.extend_from_slice(&row.conf);
                    }
                }
                // token → seçilen biçimbirim
                if ch.has(Channels::MORPH) {
                    d.token_morph = vec![-1; t];
                    for k in 0..t {
                        let w = sink.units_of[k];
                        if w < 0 {
                            continue;
                        }
                        let w = w as usize;
                        let lead = (sink.kinds[k] & tk::LEAD_SPACE != 0) as u32;
                        let b = sink.starts[k] + lead;
                        let r = d.chosen_morphs(w);
                        for m in r {
                            if d.morph_start[m] <= b && b < d.morph_end[m] {
                                d.token_morph[k] = m as i32;
                                break;
                            }
                        }
                    }
                }
                if ch.has(Channels::BOUNDARY) {
                    boundary::score_document(text, &sink, &uas, &mut d);
                }
            }
        }
        d.meta = Some(DocMeta {
            schema_major: SCHEMA_MAJOR,
            schema_minor: SCHEMA_MINOR,
            vocab_hash: self.vocab.content_hash().to_string(),
            grammar_hash: self.analyzer.grammar_hash().to_string(),
            channel_registry_hash: features::registry_hash(),
            context: opts.context,
            channels: ch.names(),
            raw_nbytes: text.len() as u64,
        });
        let _ = CF_SURFACE;
        let _ = UnitKind::Word;
        Ok(d)
    }
}
