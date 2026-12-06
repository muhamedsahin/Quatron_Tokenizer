//! Derlemden sözlük eğitimi.
//!
//! Biçimbirim sınırları önce çözümleyiciyle kesinleşir; ardından:
//!
//! 1. Zorunlu katman: kontrol kimlikleri, 256 bayt, Türkçe karakterler,
//!    noktalama, boşluk dizileri ve **tüm ek yüzeyleri** (ekler asla BPE'ye
//!    bırakılmaz).
//! 2. Sıklık katmanı: derlemdeki kök parçaları (boşluklu/boşluksuz, büyük
//!    harfli biçimleriyle) sıklık sırasıyla bütçenin `1 - bpe_share` kadarına
//!    kadar eklenir.
//! 3. BPE katmanı: sözlüğe girmeyen parçaların **içinde** birleştirmeler
//!    öğrenilir; birleştirmeler parça sınırını hiçbir zaman aşmaz.

use super::analyzer::Analyzer;
use super::encoder::Tokenizer;
use crate::pretok::{self, SegKind};
use crate::alphabet as ab;
use super::vocab::{TokenKind, Vocab};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainConfig {
    /// Hedef sözlük büyüklüğü (kontrol ve bayt kimlikleri dahil).
    pub vocab_size: usize,
    /// Bütçenin BPE parçalarına ayrılan oranı.
    pub bpe_share: f32,
    /// Bir parçanın sözlüğe girmesi için en düşük sıklık.
    pub min_count: u64,
    /// Sözlük adı.
    pub name: String,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig { vocab_size: 64_000, bpe_share: 0.12, min_count: 2, name: "kokten-tr-trained".into() }
    }
}

/// Derlem parça sayımı: (parça yüzeyi → sıklık), sözlük dışı ekler dahil değil.
pub fn count_pieces(tok: &Tokenizer, texts: &[&str]) -> FxHashMap<String, u64> {
    texts
        .par_iter()
        .fold(FxHashMap::default, |mut acc: FxHashMap<String, u64>, t| {
            let segs = pretok::segment(t);
            let mut i = 0;
            while i < segs.len() {
                let s = segs[i];
                let space = i > 0 && segs[i - 1].kind == SegKind::Space && tok.config.merge_space;
                match s.kind {
                    SegKind::Word => {
                        let w = s.text(t);
                        let b = tok.word_bounds(w);
                        let mut prev = 0;
                        for (k, &e) in b.iter().enumerate() {
                            let piece = &w[prev..e];
                            if k == 0 && space {
                                *acc.entry(format!(" {piece}")).or_default() += 1;
                            } else {
                                *acc.entry(piece.to_string()).or_default() += 1;
                            }
                            prev = e;
                        }
                    }
                    SegKind::Punct | SegKind::Symbol => {
                        let p = s.text(t);
                        if space {
                            *acc.entry(format!(" {p}")).or_default() += 1;
                        } else {
                            *acc.entry(p.to_string()).or_default() += 1;
                        }
                    }
                    SegKind::Whitespace => {
                        *acc.entry(s.text(t).to_string()).or_default() += 1;
                    }
                    _ => {}
                }
                i += 1;
            }
            acc
        })
        .reduce(FxHashMap::default, |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_default() += v;
            }
            a
        })
}

/// Derlemden sözlük eğitir.
pub fn train_vocab(an: &Analyzer, texts: &[&str], cfg: &TrainConfig) -> Vocab {
    // sınırlar sözlükten bağımsızdır; varsayılan kodlayıcı yalnız bölümleme için
    let seg_tok = Tokenizer::with_vocab(Arc::new(super::vocab::default_vocab().clone()), Default::default());
    let counts = count_pieces(&seg_tok, texts);
    let mut v = Vocab::mandatory(an, &cfg.name);
    let bpe_budget = ((cfg.vocab_size as f32) * cfg.bpe_share) as usize;
    let piece_budget = cfg.vocab_size.saturating_sub(bpe_budget);
    let mut items: Vec<(&String, &u64)> = counts.iter().filter(|(_, &c)| c >= cfg.min_count).collect();
    items.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (p, _) in &items {
        if v.len() >= piece_budget {
            break;
        }
        let kind = if p.trim().chars().all(|c| c.is_alphabetic()) { TokenKind::Root } else { TokenKind::Punct };
        v.add(p.as_bytes(), kind);
    }
    // sözlük dışı parçalar üzerinde BPE
    let mut words: Vec<(Vec<u32>, i64)> = counts
        .iter()
        .filter(|(p, _)| v.get(p.as_bytes()).is_none())
        .map(|(p, &c)| (v.char_symbols(p.as_bytes()), c as i64))
        .filter(|(s, _)| s.len() >= 2)
        .collect();
    words.sort();
    let remaining = cfg.vocab_size.saturating_sub(v.len());
    if remaining > 0 {
        // birleştirmelerin bir kısmı mevcut yüzeylere denk gelebilir; bütçe dolana dek dene
        let mut target = remaining;
        for _ in 0..4 {
            let before = v.len();
            v.train_merges(&mut words, target);
            let added = v.len() - before;
            if v.len() >= cfg.vocab_size || added == 0 {
                break;
            }
            target = cfg.vocab_size - v.len();
        }
    }
    v
}

impl Vocab {
    /// Her sözlükte bulunması gereken katman.
    pub fn mandatory(an: &Analyzer, name: &str) -> Vocab {
        let mut v = Vocab::empty_with_core(name);
        let t = &an.tables;
        for a in 0..t.a_off.len() {
            let s = ab::to_string(t.allo_surface(a));
            v.add(s.as_bytes(), TokenKind::Suffix);
            // tamamı büyük harfli metin için (EVLERİMİZDEN)
            let up: String = s.chars().map(|c| ab::UPPER[ab::code_of(c) as usize]).collect();
            v.add(up.as_bytes(), TokenKind::Suffix);
        }
        v
    }
}
