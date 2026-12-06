//! v1 `Tokenizer` API'si, v2 kodlayıcısının üzerinde.
//!
//! * `Profile::Stable` → v2 hızlı yolu (kimlikler v1 ile birebir).
//! * `Profile::Causal` / `Profile::Document` → v1 bağlam sıralayıcısının seçtiği
//!   bölütleme, v2 kodlayıcısına sınır olarak verilir; kimlikler v1 ile birebir.

use super::analyzer::Analyzer;
use super::rank::Profile;
use super::vocab::{self, Vocab};
use crate::encoder::{BoundsOverride, IdsSink, OffsetsSink};
use crate::error::KoktenError;
use crate::pretok::{self, SegKind, Segment};
use crate::solve::BatchSolver;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::sync::Arc;

pub use crate::encoder::Encoding;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TokenizerConfig {
    /// Bağlam profili. `Stable` (varsayılan) önbelleğe ve GPU'ya en uygun olanıdır.
    pub profile: Profile,
    /// Tek boşluğu sonraki parçaya kat (`" kitab"`).
    pub merge_space: bool,
    /// Rakamları tek tek kodla.
    pub split_digits: bool,
    pub add_bos: bool,
    pub add_eos: bool,
    /// v1'de iş parçacığı başına sözcük önbelleği kapasitesiydi; v2'de öbek önbelleği
    /// bayt bütçesiyle yönetilir, bu alan yalnız uyumluluk için tutulur.
    pub cache_capacity: usize,
}

impl Default for TokenizerConfig {
    fn default() -> Self {
        TokenizerConfig { profile: Profile::Stable, merge_space: true, split_digits: true, add_bos: false, add_eos: false, cache_capacity: 1 << 20 }
    }
}

/// GPU ön-çözümleme istatistiği (v1 alanları).
#[derive(Clone, Debug, Default, Serialize)]
pub struct GpuPrefill {
    pub unique_words: usize,
    pub gpu_solved: usize,
    pub cpu_fallback: usize,
    pub seconds_collect: f64,
    pub seconds_gpu: f64,
    pub seconds_fill: f64,
}

/// Kökten tokenizer'ı (v1 API'si).
pub struct Tokenizer {
    pub analyzer: &'static Analyzer,
    pub vocab: Arc<Vocab>,
    pub config: TokenizerConfig,
    inner: crate::encoder::Tokenizer,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    /// Varsayılan sözlük ve ayarlarla.
    pub fn new() -> Tokenizer {
        Self::with_vocab(Arc::new(vocab::default_vocab().clone()), TokenizerConfig::default())
    }

    pub fn with_vocab(vocab: Arc<Vocab>, config: TokenizerConfig) -> Tokenizer {
        let v2cfg = crate::encoder::TokenizerConfig {
            merge_space: config.merge_space,
            split_digits: config.split_digits,
            add_bos: config.add_bos,
            add_eos: config.add_eos,
            ..Default::default()
        };
        let v2vocab = if is_default(&vocab) {
            crate::vocab::default_vocab().clone()
        } else {
            Arc::new(vocab.to_v2().expect("sözlük v2 düzenine çevrilemedi"))
        };
        Tokenizer { analyzer: Analyzer::global(), vocab, config, inner: crate::encoder::Tokenizer::with_vocab(v2vocab, v2cfg) }
    }

    /// Alttaki v2 tokenizer'ı (yeni özellikler: vektörler, akış, derlem, çoklu GPU).
    pub fn v2(&self) -> &crate::encoder::Tokenizer {
        &self.inner
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Sözcüğün bağlamsız parça sınırları (bayt, son sınır dahil).
    pub fn word_bounds(&self, word: &str) -> SmallVec<[usize; 8]> {
        let mut b = SmallVec::<[u32; 8]>::new();
        self.inner.analyzer.word_bounds(word, &mut b);
        b.iter().map(|&x| x as usize).collect()
    }

    // ------------------------------------------------------------------
    // kodlama
    // ------------------------------------------------------------------

    pub fn encode(&self, text: &str) -> Encoding {
        let mut enc = Encoding::default();
        self.encode_into(text, &mut enc);
        enc
    }

    pub fn encode_ids(&self, text: &str) -> Vec<u32> {
        if self.config.profile == Profile::Stable {
            let mut ids = Vec::new();
            self.inner.encode_with(text, &mut IdsSink(&mut ids));
            ids
        } else {
            self.encode(text).ids
        }
    }

    pub fn encode_into(&self, text: &str, enc: &mut Encoding) {
        enc.ids.clear();
        enc.offsets.clear();
        if self.config.profile == Profile::Stable {
            self.inner.encode_with(text, &mut OffsetsSink(enc));
        } else {
            let ov = self.contextual_bounds(text);
            self.inner.encode_with_bounds(text, &ov, &mut OffsetsSink(enc));
        }
    }

    /// v1 `encode_contextual`: bağlamla seçilen çözümlerin parça sınırları.
    fn contextual_bounds(&self, text: &str) -> BoundsOverride {
        let ua = self.analyzer.analyze_text(text, self.config.profile);
        let mut by_start = BoundsOverride::default();
        for u in &ua {
            if let Some(b) = u.best() {
                by_start.insert(u.start as u32, b.pieces.iter().map(|p| (p.end - u.start) as u32).collect());
            }
        }
        by_start
    }

    /// Kimlikleri metne çevirir (kontrol kimlikleri atlanır).
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Kimlikleri baytlara çevirir (kayıpsız).
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        self.inner.decode_bytes(ids)
    }

    pub fn id_to_token(&self, id: u32) -> String {
        self.vocab.token_str(id)
    }

    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok.as_bytes()).or_else(|| self.vocab.special_id(tok))
    }

    pub fn tokens(&self, enc: &Encoding) -> Vec<String> {
        enc.ids.iter().map(|&i| self.id_to_token(i)).collect()
    }

    // ------------------------------------------------------------------
    // toplu işlem
    // ------------------------------------------------------------------

    pub fn encode_batch(&self, texts: &[&str]) -> Vec<Encoding> {
        texts.par_iter().map(|t| self.encode(t)).collect()
    }

    pub fn encode_batch_ids(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode_ids(t)).collect()
    }

    pub fn decode_batch(&self, batch: &[Vec<u32>]) -> Vec<String> {
        batch.par_iter().map(|ids| self.decode(ids)).collect()
    }

    /// Metinlerdeki benzersiz sözcükler (v1: `(önünde boşluk var mı, sözcük)`).
    pub fn collect_words<'a>(&self, texts: &[&'a str]) -> Vec<(bool, &'a str)> {
        let merge = self.config.merge_space;
        let set = texts
            .par_iter()
            .fold(
                || (rustc_hash::FxHashSet::<(bool, &'a str)>::default(), Vec::<Segment>::new()),
                |(mut set, mut segs), t| {
                    let t: &'a str = t;
                    pretok::segment_into(t, &mut segs);
                    let n = segs.len();
                    let mut i = 0;
                    while i < n {
                        let s = segs[i];
                        if s.kind == SegKind::Word {
                            let unit = i + 2 < n && segs[i + 1].kind == SegKind::Apostrophe && segs[i + 2].kind == SegKind::Suffix;
                            if !unit {
                                let space = merge && i > 0 && segs[i - 1].kind == SegKind::Space;
                                set.insert((space, &t[s.start as usize..s.end as usize]));
                            } else {
                                i += 2;
                            }
                        }
                        i += 1;
                    }
                    (set, segs)
                },
            )
            .map(|(set, _)| set)
            .reduce(rustc_hash::FxHashSet::default, |mut a, b| {
                if a.len() < b.len() {
                    let mut b = b;
                    b.extend(a);
                    return b;
                }
                a.extend(b);
                a
            });
        let mut v: Vec<(bool, &'a str)> = set.into_iter().collect();
        v.par_sort_unstable();
        v
    }

    /// Hazır sözcük sınırlarıyla paylaşılan önbelleği doldurur.
    pub fn warm_cache<S: AsRef<str> + Sync>(&self, words: &[(bool, S)], bounds: &[SmallVec<[usize; 8]>]) {
        let items: Vec<(&str, SmallVec<[u32; 8]>)> = words.iter().zip(bounds).map(|((_, w), b)| (w.as_ref(), b.iter().map(|&x| x as u32).collect())).collect();
        self.inner.insert_word_bounds(&items);
    }

    pub fn clear_shared_cache(&self) {
        self.inner.clear_shared_cache();
    }

    /// Paylaşılan önbellekteki sözcük sayısı.
    pub fn shared_cache_len(&self) -> usize {
        self.inner.word_bounds_len()
    }

    /// Benzersiz sözcükleri çözücüde (GPU havuzu, `kokten2_gpu::v1::Gpu` ya da CPU) çözüp
    /// önbelleği doldurur.
    pub fn prefill_gpu(&self, gpu: &dyn BatchSolver, texts: &[&str]) -> Result<GpuPrefill, KoktenError> {
        let r = self.inner.prefill(texts, gpu)?;
        Ok(GpuPrefill { unique_words: r.words, gpu_solved: r.solved, cpu_fallback: r.cpu_fallback, seconds_collect: r.collect_s, seconds_gpu: r.solve_s, seconds_fill: r.fill_s })
    }

    /// GPU ön-çözümlemeli toplu kodlama.
    pub fn encode_batch_gpu(&self, gpu: &dyn BatchSolver, texts: &[&str]) -> Result<Vec<Encoding>, KoktenError> {
        self.prefill_gpu(gpu, texts)?;
        Ok(self.encode_batch(texts))
    }
}

/// Ham çözümden bayt sınırları (son sınır dahil).
pub fn bounds_from_raw(f: &crate::alphabet::Folded, r: &crate::search::Raw, word_len: usize) -> SmallVec<[usize; 8]> {
    let mut b = SmallVec::<[u32; 8]>::new();
    crate::analyzer::bounds_from_raw(f, r, word_len, &mut b);
    b.iter().map(|&x| x as usize).collect()
}

/// Sözlük gömülü varsayılanla aynı mı (yeniden dizinlemeyi önlemek için)?
fn is_default(v: &Vocab) -> bool {
    let d = vocab::default_vocab();
    if v.len() != d.len() || v.name != d.name || v.merges.rules != d.merges.rules || v.num_special != d.num_special {
        return false;
    }
    v.tokens.iter().zip(&d.tokens).all(|(a, b)| a == b) && v.kinds == d.kinds
}
