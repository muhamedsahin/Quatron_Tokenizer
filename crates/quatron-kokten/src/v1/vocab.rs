//! Kayıpsız model sözlüğü.
//!
//! Sözleşme (plan 04, bileşen 7): **her kimliğin sabit bir bayt yüzeyi vardır**
//! ve hiçbir kimlik başka bir bayta yeniden atanmaz. Yalnız kimliklerden özgün
//! UTF-8 metin bire bir kurulur. Kontrol kimlikleri (`<s>`, `<pad>` …) içerik
//! sözlüğünden ayrı bir ad alanındadır; metinde `<s>` yazısı geçerse harf harf
//! taşınır, kontrol kimliğine dönüşmez.
//!
//! Sözlük katmanları (öncelik sırasıyla): kontrol, 256 bayt, Türkçe karakterler,
//! boşluk dizileri, noktalama, ek yüzeyleri, kökler (boşluklu/boşluksuz,
//! büyük harfli), BPE parçaları.

use crate::alphabet::{self as ab};
use super::analyzer::Analyzer;
use crate::bpe::{self, Merges};
use crate::lexicon::{Pos, VF_ABBR, VF_COMMON, VF_NONSTD, VF_PROPER};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// v1 ve v2 aynı türleri aynı sırayla kullanır.
pub use crate::vocab::TokenKind;

pub const SPECIALS: &[&str] = &[
    "<pad>", "<unk>", "<s>", "</s>", "<mask>", "<sep>", "<cls>", "<|endoftext|>", "<extra_0>", "<extra_1>",
    "<extra_2>", "<extra_3>", "<extra_4>", "<extra_5>", "<extra_6>", "<extra_7>",
];
pub const PAD: u32 = 0;
pub const UNK: u32 = 1;
pub const BOS: u32 = 2;
pub const EOS: u32 = 3;

/// Model sözlüğü.
#[derive(Clone, Debug, Default)]
pub struct Vocab {
    pub name: String,
    pub tokens: Vec<Box<[u8]>>,
    pub kinds: Vec<TokenKind>,
    map: FxHashMap<Box<[u8]>, u32>,
    pub byte_ids: Vec<u32>,
    pub merges: Merges,
    pub max_len: usize,
    pub num_special: u32,
}

#[derive(Serialize, Deserialize)]
struct TokFile {
    #[serde(skip_serializing_if = "Option::is_none")]
    t: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    b: Option<String>,
    k: TokenKind,
}

#[derive(Serialize, Deserialize)]
struct VocabFile {
    format: String,
    version: u32,
    name: String,
    tokens: Vec<TokFile>,
    merges: Vec<(u32, u32, u32)>,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn unhex(s: &str) -> Option<Vec<u8>> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

impl Vocab {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn get(&self, bytes: &[u8]) -> Option<u32> {
        self.map.get(bytes).copied()
    }

    #[inline]
    pub fn bytes_of(&self, id: u32) -> &[u8] {
        &self.tokens[id as usize]
    }

    pub fn is_special(&self, id: u32) -> bool {
        id < self.num_special
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        SPECIALS.iter().position(|s| *s == name).map(|i| i as u32).filter(|&i| i < self.num_special)
    }

    /// Kimliğin okunur gösterimi.
    pub fn token_str(&self, id: u32) -> String {
        let b = &self.tokens[id as usize];
        if self.kinds[id as usize] == TokenKind::Special {
            return String::from_utf8_lossy(b).into_owned();
        }
        match std::str::from_utf8(b) {
            Ok(s) => s.to_string(),
            Err(_) => format!("<0x{}>", hex(b).to_uppercase()),
        }
    }

    /// Yeni bayt yüzeyi ekler (varsa mevcut kimlik).
    pub fn add(&mut self, bytes: &[u8], kind: TokenKind) -> u32 {
        if let Some(&id) = self.map.get(bytes) {
            return id;
        }
        let id = self.tokens.len() as u32;
        let b: Box<[u8]> = bytes.into();
        self.tokens.push(b.clone());
        self.kinds.push(kind);
        self.map.insert(b, id);
        self.max_len = self.max_len.max(bytes.len());
        id
    }

    fn base(name: &str) -> Vocab {
        let mut v = Vocab { name: name.to_string(), ..Default::default() };
        // kontrol kimlikleri: içerik eşlemesine girmez
        for s in SPECIALS {
            v.tokens.push(s.as_bytes().into());
            v.kinds.push(TokenKind::Special);
        }
        v.num_special = SPECIALS.len() as u32;
        // 256 bayt
        v.byte_ids = vec![0; 256];
        for b in 0..=255u8 {
            let kind = if b == b' ' || b == b'\n' || b == b'\t' || b == b'\r' {
                TokenKind::Space
            } else if b.is_ascii_digit() {
                TokenKind::Digit
            } else if b.is_ascii_punctuation() {
                TokenKind::Punct
            } else if b.is_ascii_graphic() {
                TokenKind::Char
            } else {
                TokenKind::Byte
            };
            let id = v.add(&[b], kind);
            v.byte_ids[b as usize] = id;
        }
        v
    }

    fn add_core(&mut self) {
        // Türkçe ve yaygın karakterler
        let chars = "çğıöşüÇĞİÖŞÜâîûÂÎÛêôéèàäëïñßæøåœÉÀÄ’‘“”«»–—…•·€₺£¥°±×÷§©®™¶√∞≤≥≠≈←→↑↓½¼¾²³µ";
        for c in chars.chars() {
            let mut buf = [0u8; 4];
            let k = if c.is_alphabetic() { TokenKind::Char } else { TokenKind::Punct };
            self.add(c.encode_utf8(&mut buf).as_bytes(), k);
        }
        // boşluk dizileri
        for s in ["  ", "   ", "    ", "        ", "                ", "\n\n", "\n\n\n", "\r\n", "\r\n\r\n", "\t\t", "\t\t\t", "\n    ", "\n        ", "\u{a0}"] {
            self.add(s.as_bytes(), TokenKind::Space);
        }
        // boşluklu harfler, rakamlar ve açılış noktalamaları
        let mut lead = String::from("abcçdefgğhıijklmnoöprsştuüvyzqwxABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWX0123456789");
        lead.push_str("([{\"'“‘«-–—*#@$₺/<&%+=.,:;!?…•");
        for c in lead.chars() {
            let s = format!(" {c}");
            let k = if c.is_ascii_digit() {
                TokenKind::Digit
            } else if c.is_alphabetic() {
                TokenKind::Char
            } else {
                TokenKind::Punct
            };
            self.add(s.as_bytes(), k);
        }
        // çok karakterli noktalama
        for s in [
            "...", "..", "!!", "!!!", "??", "?!", "!?", "--", "---", "==", "->", "=>", "<-", "<=", ">=", "!=", "://", "''", "``",
            "\"\"", "),", ").", ")", "\",", "\".", "”.", "”,", "».", "»,", "www", "http", "https", ".com", ".tr", ".org", ".net",
            ".gov", ".edu", ".html", "/*", "*/", "//", "##", "**", "__",
        ] {
            self.add(s.as_bytes(), TokenKind::Punct);
        }
    }

    /// Kontrol + bayt + çekirdek karakter/noktalama/boşluk katmanı.
    pub fn empty_with_core(name: &str) -> Vocab {
        let mut v = Vocab::base(name);
        v.add_core();
        v
    }

    /// Sözlük ve ek tablolarından varsayılan sözlüğü kurar (derlem gerektirmez).
    ///
    /// `bpe_merges`: bilinmeyen parçalar için öğrenilecek birleştirme sayısı.
    pub fn build_from_lexicon(an: &Analyzer, bpe_merges: usize) -> Vocab {
        let mut v = Vocab::base("kokten-tr-lex");
        v.add_core();
        // ek yüzeyleri
        let t = &an.tables;
        for a in 0..t.a_off.len() {
            let s = ab::to_string(t.allo_surface(a));
            v.add(s.as_bytes(), TokenKind::Suffix);
        }
        // kökler: yaygın önce
        let mut roots: Vec<(u8, String, bool)> = Vec::new(); // (öncelik, yüzey, özel)
        for var in &an.lex.variants {
            let fl = var.flags;
            if fl & VF_NONSTD != 0 {
                continue;
            }
            let e = an.lex.entry(var.entry);
            let s = ab::to_string(&var.codes);
            let proper = fl & (VF_PROPER | VF_ABBR) != 0;
            let prio = if fl & VF_COMMON != 0 {
                0
            } else if proper {
                3
            } else if matches!(e.pos, Pos::Interj | Pos::Onom) {
                2
            } else {
                1
            };
            if proper {
                // özel adlar ve kısaltmalar kaynaktaki yazımıyla
                let src = if e.lemma.chars().count() == s.chars().count() { e.lemma.clone() } else { ab::turkish_capitalize(&s) };
                roots.push((prio, src, true));
            } else {
                roots.push((prio, s, false));
            }
        }
        roots.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        roots.dedup();
        for (prio, s, proper) in &roots {
            if *proper {
                v.add(format!(" {s}").as_bytes(), TokenKind::Root);
                v.add(s.as_bytes(), TokenKind::Root);
            } else {
                v.add(format!(" {s}").as_bytes(), TokenKind::Root);
                v.add(s.as_bytes(), TokenKind::Root);
                if *prio == 0 {
                    let cap = ab::turkish_capitalize(s);
                    v.add(format!(" {cap}").as_bytes(), TokenKind::Root);
                    v.add(cap.as_bytes(), TokenKind::Root);
                }
            }
        }
        // BPE: sözlükteki biçimler üzerinde parça içi birleştirmeler
        if bpe_merges > 0 {
            let mut words: Vec<(Vec<u32>, i64)> = Vec::new();
            let add_word = |v: &Vocab, s: &str, c: i64, words: &mut Vec<(Vec<u32>, i64)>| {
                let syms = v.char_symbols(s.as_bytes());
                if syms.len() >= 2 {
                    words.push((syms, c));
                }
            };
            for (prio, s, proper) in &roots {
                let w = if *prio == 0 { 4 } else { 1 };
                add_word(&v, s, w, &mut words);
                add_word(&v, &format!(" {s}"), w, &mut words);
                if !proper {
                    let cap = ab::turkish_capitalize(s);
                    add_word(&v, &format!(" {cap}"), 1, &mut words);
                }
            }
            v.train_merges(&mut words, bpe_merges);
        }
        v
    }

    /// Bir parçanın karakter sembolleri (sözlükte olmayan karakter → baytlar).
    pub fn char_symbols(&self, bytes: &[u8]) -> Vec<u32> {
        let mut out = Vec::with_capacity(bytes.len());
        let s = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                out.extend(bytes.iter().map(|&b| self.byte_ids[b as usize]));
                return out;
            }
        };
        for (i, c) in s.char_indices() {
            let cb = &bytes[i..i + c.len_utf8()];
            match self.map.get(cb) {
                Some(&id) => out.push(id),
                None => out.extend(cb.iter().map(|&b| self.byte_ids[b as usize])),
            }
        }
        out
    }

    /// BPE birleştirmelerini öğrenir ve sözlüğe ekler.
    pub fn train_merges(&mut self, words: &mut [(Vec<u32>, i64)], n: usize) {
        let mut newv = std::mem::take(self);
        let rules = bpe::train(words, n, 2, |a, b| {
            let mut bytes = newv.tokens[a as usize].to_vec();
            bytes.extend_from_slice(&newv.tokens[b as usize]);
            newv.add(&bytes, TokenKind::Subword)
        });
        let mut all = newv.merges.rules.clone();
        all.extend(rules);
        newv.merges = Merges::new(all);
        *self = newv;
    }

    /// Bir bayt dizisini sözlük kimliklerine çevirir (BPE + bayt geri dönüşü).
    pub fn encode_fallback(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if let Some(id) = self.get(bytes) {
            out.push(id);
            return;
        }
        let mut syms = self.char_symbols(bytes);
        self.merges.apply(&mut syms);
        out.extend_from_slice(&syms);
    }

    // ------------------------------------------------------------------
    // kayıt / yükleme
    // ------------------------------------------------------------------

    pub fn to_json(&self) -> String {
        let tokens = self
            .tokens
            .iter()
            .zip(&self.kinds)
            .map(|(b, &k)| match std::str::from_utf8(b) {
                Ok(s) if k != TokenKind::Byte || b.is_ascii() => TokFile { t: Some(s.to_string()), b: None, k },
                _ => TokFile { t: None, b: Some(hex(b)), k },
            })
            .collect();
        let f = VocabFile { format: "kokten-vocab".into(), version: 1, name: self.name.clone(), tokens, merges: self.merges.rules.clone() };
        serde_json::to_string(&f).expect("json")
    }

    pub fn from_json(s: &str) -> Result<Vocab, String> {
        let f: VocabFile = serde_json::from_str(s).map_err(|e| e.to_string())?;
        if f.format != "kokten-vocab" {
            return Err(format!("bilinmeyen sözlük biçimi: {}", f.format));
        }
        let mut v = Vocab { name: f.name, ..Default::default() };
        v.byte_ids = vec![u32::MAX; 256];
        for (i, tf) in f.tokens.into_iter().enumerate() {
            let bytes: Vec<u8> = match (tf.t, tf.b) {
                (Some(t), _) => t.into_bytes(),
                (None, Some(b)) => unhex(&b).ok_or("bozuk onaltılık")?,
                _ => return Err(format!("kimlik {i} yüzeysiz")),
            };
            let id = v.tokens.len() as u32;
            let b: Box<[u8]> = bytes.clone().into();
            v.tokens.push(b.clone());
            v.kinds.push(tf.k);
            if tf.k == TokenKind::Special {
                v.num_special = id + 1;
                continue;
            }
            if v.map.insert(b, id).is_some() {
                return Err(format!("yinelenen yüzey: kimlik {id}"));
            }
            if bytes.len() == 1 {
                v.byte_ids[bytes[0] as usize] = id;
            }
            v.max_len = v.max_len.max(bytes.len());
        }
        if v.byte_ids.contains(&u32::MAX) {
            return Err("256 bayt kimliğinin tümü bulunmalı".into());
        }
        v.merges = Merges::new(f.merges);
        Ok(v)
    }

    /// v2 sözlük düzenine çevirir (aynı kimlikler, aynı yüzeyler, aynı birleştirmeler).
    pub fn to_v2(&self) -> Result<crate::vocab::Vocab, String> {
        let mut v = crate::vocab::Vocab::from_parts(
            self.name.clone(),
            self.tokens.iter().map(|t| t.to_vec()).collect(),
            self.kinds.clone(),
            self.merges.rules.clone(),
        )?;
        v.source_sha256 = None;
        Ok(v)
    }

    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_json())
    }

    pub fn load(path: &std::path::Path) -> Result<Vocab, String> {
        let s = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_json(&s)
    }

    /// Tür dağılımı.
    pub fn stats(&self) -> String {
        let mut c: FxHashMap<TokenKind, usize> = FxHashMap::default();
        for k in &self.kinds {
            *c.entry(*k).or_default() += 1;
        }
        let mut v: Vec<_> = c.into_iter().collect();
        v.sort_by_key(|x| x.0 as u8);
        format!(
            "{} kimlik ({}), {} BPE birleştirmesi",
            self.len(),
            v.iter().map(|(k, n)| format!("{k:?}={n}")).collect::<Vec<_>>().join(", "),
            self.merges.len()
        )
    }
}

/// Gömülü varsayılan sözlük (ilk kullanımda kurulur ve önbelleğe alınır).
pub fn default_vocab() -> &'static Vocab {
    static V: std::sync::OnceLock<Vocab> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        // önce paketle gelen dosya
        if let Some(v) = embedded_vocab() {
            return v;
        }
        Vocab::build_from_lexicon(Analyzer::global(), 8000)
    })
}

/// Paketle gelen sözlük (`cargo run --release --example vocab_build` ile üretilir).
pub const EMBEDDED_VOCAB_JSON: &str = crate::vocab::EMBEDDED_VOCAB_JSON;

fn embedded_vocab() -> Option<Vocab> {
    if EMBEDDED_VOCAB_JSON.len() < 16 {
        return None;
    }
    Vocab::from_json(EMBEDDED_VOCAB_JSON).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gömülü sözlük, dil bilgisinin ürettiği her ek yüzeyini içermelidir.
    /// Başarısızsa: `cargo run --release -p kokten --example vocab_build`
    #[test]
    fn embedded_vocab_covers_all_suffixes() {
        let an = Analyzer::global();
        let v = default_vocab();
        let t = &an.tables;
        let mut missing = Vec::new();
        for a in 0..t.a_off.len() {
            let s = ab::to_string(t.allo_surface(a));
            if v.get(s.as_bytes()).is_none() && !missing.contains(&s) {
                missing.push(s);
            }
        }
        assert!(missing.is_empty(), "sözlükte olmayan ek yüzeyleri: {missing:?}");
    }

    #[test]
    fn json_roundtrip() {
        let v = default_vocab();
        let w = Vocab::from_json(&v.to_json()).unwrap();
        assert_eq!(v.len(), w.len());
        for id in 0..v.len() as u32 {
            assert_eq!(v.bytes_of(id), w.bytes_of(id));
        }
    }
}
