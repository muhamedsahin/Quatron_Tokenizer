//! Gürültülü metin profili (`noisy` / `ocr` / `asr`, plan 10): onarım kanalı `en.repair`.
//!
//! **Özgün baytlar asla değişmez**: kimlikler, tokenlar ve Faz 1 satırları profil açıkken de bit
//! bit aynıdır. Onarım yalnız ek kanala, onarılmış yüzeye ([`crate::ext::UnitExt::repair`]) ve
//! aday demetine (onarılmış biçimin okumaları, kaynak `REPAIR`) yansır.
//!
//! * OCR: `rn↔m`, `cl→d`, `vv→w` gibi glif karışıklıkları; sözcük içinde `0→o`, `1→l/i`, `5→s`
//!   (tarayıcı rakamı ayrı parça yapar: bitişik parçalar en çok 6 parça / 64 bayt yapıştırılır,
//!   onarım son parçada `REPAIR_SPAN` olayıyla bildirilir).
//! * Eksik kesme: `dont → don't`, `im → I'm`, `theyre → they're` (anlamlı sözcükle çakışanlar
//!   yalnız ASR'de ve `Ambiguous`).
//! * Birleşik/bölünmüş sözcük: `ofthe → of the` (bir parça işlev sözcüğü), `compu ter → computer`
//!   (en az bir parça sözlük dışı; ikinci parçada, geriye uzaklık 1).
//! * ASR: küçük `i`, dolgu sözcükleri (`um`, `uh`), yinelenen sözcük (`the the`), noktalamasız
//!   akışta yumuşak cümle sınırı (sözdizimi katmanı karar verir, burada işaretlenir).
//!
//! Bilinen sözcükte değer `none` ve durum `Known`; onarılamayan sözlük dışı sözcükte
//! `unrepaired_oov` + `Unknown`. Bütün aramalar sabit sınırlıdır.

use crate::analyze::u;
use crate::analyze::{analyze_word_cached, Analysis, WordCtx};
use crate::ext::{evk, repair, ExtEvent, ExtOut, NoiseMode, UnitInfo};
use crate::lexicon::lexicon;
use crate::registry::{lexeme, pos, Status};
use crate::scan::PieceKind;
use crate::vocab::Vocab;
use serde::{Deserialize, Serialize};

pub const NOISY_RULES: &str = "en-noisy-v1: ocr rn<->m cl->d vv->w, digits 0->o 1->l|i 5->s in glued pieces (<=6 pieces, <=64B); \
apostrophe table (word-colliding forms asr-only, ambiguous); merged split (one part function word); split join (one part OOV); \
asr: lowercase i, fillers, repeats, soft boundary; original bytes and ids never change";

const GLUE_MAX: usize = 64;
const GLUE_PIECES: u8 = 6;
const PREV_MAX: usize = 32;

/// Eksik kesme: `(yazım, onarım, ev sahibi, çakışan sözcük mü)`.
const APOS: &[(&str, &str, &str, bool)] = &[
    ("dont", "don't", "do", false),
    ("doesnt", "doesn't", "does", false),
    ("didnt", "didn't", "did", false),
    ("cant", "can't", "can", false),
    ("couldnt", "couldn't", "could", false),
    ("wouldnt", "wouldn't", "would", false),
    ("shouldnt", "shouldn't", "should", false),
    ("wont", "won't", "will", true),
    ("isnt", "isn't", "is", false),
    ("arent", "aren't", "are", false),
    ("wasnt", "wasn't", "was", false),
    ("werent", "weren't", "were", false),
    ("hasnt", "hasn't", "has", false),
    ("havent", "haven't", "have", false),
    ("hadnt", "hadn't", "had", false),
    ("mustnt", "mustn't", "must", false),
    ("neednt", "needn't", "need", false),
    ("aint", "ain't", "is", false),
    ("im", "I'm", "i", false),
    ("ive", "I've", "i", false),
    ("id", "I'd", "i", true),
    ("ill", "I'll", "i", true),
    ("youre", "you're", "you", false),
    ("youve", "you've", "you", false),
    ("youll", "you'll", "you", false),
    ("youd", "you'd", "you", false),
    ("theyre", "they're", "they", false),
    ("theyve", "they've", "they", false),
    ("theyll", "they'll", "they", false),
    ("theyd", "they'd", "they", false),
    ("weve", "we've", "we", false),
    ("wed", "we'd", "we", true),
    ("hes", "he's", "he", false),
    ("shes", "she's", "she", false),
    ("shell", "she'll", "she", true),
    ("thats", "that's", "that", false),
    ("whats", "what's", "what", false),
    ("wheres", "where's", "where", false),
    ("theres", "there's", "there", false),
    ("heres", "here's", "here", false),
    ("whos", "who's", "who", false),
    ("hows", "how's", "how", false),
    ("lets", "let's", "let", true),
];

const FILLERS: &[&str] = &["um", "umm", "uh", "uhh", "uhm", "erm", "er", "hmm", "mm", "mhm"];
/// Yinelenmesi neredeyse her zaman akıcılık bozukluğu olanlar.
const REPEAT_SAFE: &[&str] = &["the", "a", "an", "to", "of", "and", "i", "in", "is", "it", "we", "you", "my", "on", "for", "with"];

/// Onarım sonucu.
#[derive(Clone, Debug, PartialEq)]
pub struct RepairOut {
    pub value: u8,
    pub status: Status,
    pub repaired: Option<String>,
    pub analysis: Option<Analysis>,
}

impl RepairOut {
    fn inapplicable() -> RepairOut {
        RepairOut { value: repair::NONE, status: Status::Inapplicable, repaired: None, analysis: None }
    }
}

/// Gürültü profili durumu (sabit sınırlı; checkpoint'e girer).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoisyState {
    glue: String,
    glue_start: u32,
    glue_n: u8,
    prev_word: String,
    prev_oov: bool,
}

/// Sözlükte bilinen sözcük mü (el yapımı ya da derlem kökü)?
pub fn known_word(v: &Vocab, w: &str) -> bool {
    if w.is_empty() || !w.is_ascii() {
        return false;
    }
    let a = analyze_word_cached(v, w.as_bytes(), WordCtx::default());
    !matches!(a.val[u::LEXEME], lexeme::OOV | lexeme::FOREIGN) && a.pos() != pos::X
}

fn analysis_of(v: &Vocab, w: &str, neg_host: bool) -> Analysis {
    analyze_word_cached(v, w.as_bytes(), WordCtx { neg_host, ..Default::default() })
}

/// Tek glif değişimiyle bilinen sözcükler: `(onarım, tür)`.
fn ocr_letters(v: &Vocab, w: &str) -> Vec<(String, u8)> {
    const SUBS: &[(&str, &str, u8)] = &[
        ("rn", "m", repair::OCR_RN_M),
        ("m", "rn", repair::OCR_M_RN),
        ("cl", "d", repair::OCR_GLYPH),
        ("vv", "w", repair::OCR_GLYPH),
        ("li", "h", repair::OCR_GLYPH),
    ];
    let mut out: Vec<(String, u8)> = Vec::new();
    for &(a, b, kind) in SUBS {
        let mut from = 0;
        let mut tries = 0;
        while let Some(i) = w[from..].find(a) {
            let at = from + i;
            let cand = format!("{}{}{}", &w[..at], b, &w[at + a.len()..]);
            if known_word(v, &cand) && !out.iter().any(|x| x.0 == cand) {
                out.push((cand, kind));
            }
            from = at + a.len();
            tries += 1;
            if tries >= 8 {
                break;
            }
        }
    }
    out
}

/// Yapıştırılmış harf+rakam dizisinde `0→o`, `1→l|i`, `5→s`.
fn ocr_digits(v: &Vocab, g: &str) -> Vec<String> {
    if !g.bytes().any(|b| matches!(b, b'0' | b'1' | b'5'))
        || !g.bytes().any(|b| b.is_ascii_alphabetic())
        || !g.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        return Vec::new();
    }
    let mut variants = vec![String::new()];
    for c in g.chars() {
        let opts: &[char] = match c {
            '0' => &['o'],
            '1' => &['l', 'i'],
            '5' => &['s'],
            _ => &[],
        };
        if opts.is_empty() {
            if !c.is_ascii_alphabetic() {
                return Vec::new();
            }
            for s in variants.iter_mut() {
                s.push(c);
            }
        } else {
            let mut next = Vec::with_capacity(variants.len() * opts.len());
            for s in &variants {
                for &o in opts {
                    next.push(format!("{s}{o}"));
                }
            }
            variants = next;
            if variants.len() > 16 {
                return Vec::new();
            }
        }
    }
    let mut out: Vec<String> = variants.into_iter().filter(|s| known_word(v, s)).collect();
    out.dedup();
    out
}

/// Birleşik sözcüğü iki bilinen sözcüğe böler (en az bir parça işlev sözcüğü).
fn merged_split(v: &Vocab, w: &str) -> Vec<(String, String)> {
    let lx = lexicon();
    let mut out = Vec::new();
    if w.len() < 4 || w.len() > 24 {
        return out;
    }
    for i in 1..w.len() {
        let (a, b) = w.split_at(i);
        let fa = lx.is_function_word(a);
        let fb = lx.is_function_word(b);
        if (a.len() >= 2 || a == "a" || a == "i") && b.len() >= 2 && (fa || fb) && known_word(v, a) && known_word(v, b) {
            out.push((a.to_string(), b.to_string()));
            if out.len() >= 3 {
                break;
            }
        }
    }
    out
}

fn recase(orig: &[u8], rep: &str) -> String {
    if orig.first().is_some_and(|b| b.is_ascii_uppercase()) {
        let mut c = rep.chars();
        match c.next() {
            Some(f) => f.to_ascii_uppercase().to_string() + c.as_str(),
            None => String::new(),
        }
    } else {
        rep.to_string()
    }
}

impl NoisyState {
    fn ev(xo: &mut ExtOut, t: u32, label: u8, unit: u32, back: u32, st: Status) {
        xo.events.push(ExtEvent { at: t, kind: evk::REPAIR_SPAN, label, unit, back, status: st as u8 });
    }

    /// Kapanan birimi işler (`soft`: sözdizimi katmanının ASR yumuşak sınır kararı).
    pub fn step(&mut self, v: &Vocab, x: &UnitInfo, mode: NoiseMode, soft: bool, t: u32, xo: &mut ExtOut) -> RepairOut {
        if !mode.on() {
            return RepairOut::inapplicable();
        }
        // yapıştırma (harf/rakam parçaları arada boşluksuz)
        if matches!(x.kind, PieceKind::Word | PieceKind::Number) && x.raw.is_ascii() {
            if x.glued && !self.glue.is_empty() && self.glue_n < GLUE_PIECES && self.glue.len() + x.low.len() <= GLUE_MAX {
                self.glue.push_str(x.low);
                self.glue_n += 1;
            } else {
                self.glue.clear();
                self.glue.push_str(&x.low[..x.low.len().min(GLUE_MAX)]);
                self.glue_start = x.idx;
                self.glue_n = 1;
            }
        } else {
            self.glue.clear();
            self.glue_n = 0;
        }
        if x.kind != PieceKind::Word || !x.raw.is_ascii() {
            if x.kind == PieceKind::Punct {
                self.prev_word.clear();
            }
            return RepairOut::inapplicable();
        }
        let w = x.low.trim();
        let lx_val = x.val[u::LEXEME];
        let known = !matches!(lx_val, lexeme::OOV | lexeme::FOREIGN) || lx_val == lexeme::PROPER;
        let mut res = None::<RepairOut>;
        let mk = |value: u8, status: Status, repaired: Option<String>, analysis: Option<Analysis>| {
            Some(RepairOut { value, status, repaired, analysis })
        };

        // ASR işaretleri
        if mode.asr() {
            if soft {
                res = mk(repair::SOFT_BOUNDARY, Status::Ambiguous, None, None);
            } else if x.raw == b"i" {
                res = mk(repair::CASE_I, Status::Known, Some("I".into()), Some(analysis_of(v, "i", false)));
            } else if FILLERS.contains(&w) {
                res = mk(repair::FILLER, Status::Known, None, None);
            } else if x.spaced && !self.prev_word.is_empty() && self.prev_word == w {
                let st = if REPEAT_SAFE.contains(&w) { Status::Known } else { Status::Ambiguous };
                res = mk(repair::REPEAT, st, None, None);
            }
        }
        // eksik kesme
        if res.is_none() {
            if let Some(&(_, rep, host, collide)) = APOS.iter().find(|e| e.0 == w) {
                if !collide || mode.asr() {
                    let st = if collide { Status::Ambiguous } else { Status::Known };
                    let neg = rep.ends_with("n't");
                    let flag = if collide { repair::MULTI } else { 0 };
                    res = mk(repair::APOSTROPHE | flag, st, Some(recase(x.raw, rep)), Some(analysis_of(v, host, neg)));
                }
            }
        }
        // bölünmüş sözcük birleştirme (önceki sözcük + bu)
        // (önceki sözlükte bilinen bir işlev sözcüğüyse yalnız bu parçanın bilinmemesi yetmez: `the re port`)
        let prev_ok = self.prev_oov || (!known && !lexicon().is_function_word(&self.prev_word));
        if res.is_none() && x.spaced && !self.prev_word.is_empty() && prev_ok {
            let joined = format!("{}{}", self.prev_word, w);
            if joined.len() <= 32 && known_word(v, &joined) {
                Self::ev(xo, t, repair::SPLIT_JOIN, x.idx, 1, Status::Known);
                res = mk(repair::SPLIT_JOIN, Status::Known, Some(joined.clone()), Some(analysis_of(v, &joined, false)));
            } else if joined.len() <= 24 && crate::paradigm::analyze_oov(v, &joined).first().is_some_and(|r| r.verified) {
                // üretken paradigmayla doğrulanan birleşim (`un fixable` → `unfixable`)
                Self::ev(xo, t, repair::SPLIT_JOIN, x.idx, 1, Status::Ambiguous);
                res = mk(repair::SPLIT_JOIN, Status::Ambiguous, Some(joined.clone()), None);
            }
        }
        // OCR
        if res.is_none() && mode.ocr() {
            if self.glue_n > 1 {
                let c = ocr_digits(v, &self.glue);
                if !c.is_empty() {
                    let back = x.idx - self.glue_start;
                    let st = if c.len() == 1 { Status::Known } else { Status::Ambiguous };
                    Self::ev(xo, t, repair::OCR_DIGIT, x.idx, back, st);
                    let flag = if c.len() > 1 { repair::MULTI } else { 0 };
                    res = mk(repair::OCR_DIGIT | flag, st, Some(c[0].clone()), Some(analysis_of(v, &c[0], false)));
                }
            }
            if res.is_none() && !known {
                let c = ocr_letters(v, w);
                if let Some((rep, kind)) = c.first() {
                    let st = if c.len() == 1 { Status::Known } else { Status::Ambiguous };
                    let flag = if c.len() > 1 { repair::MULTI } else { 0 };
                    res = mk(kind | flag, st, Some(recase(x.raw, rep)), Some(analysis_of(v, rep, false)));
                }
            }
        }
        // birleşik sözcük
        if res.is_none() && !known {
            let c = merged_split(v, w);
            if let Some((a, b)) = c.first() {
                let st = if c.len() == 1 { Status::Known } else { Status::Ambiguous };
                let flag = if c.len() > 1 { repair::MULTI } else { 0 };
                res = mk(repair::MERGED | flag, st, Some(format!("{a} {b}")), Some(analysis_of(v, a, false)));
            }
        }
        let out = res.unwrap_or(if known {
            RepairOut { value: repair::NONE, status: Status::Known, repaired: None, analysis: None }
        } else {
            RepairOut { value: repair::UNREPAIRED, status: Status::Unknown, repaired: None, analysis: None }
        });
        self.prev_word.clear();
        if w.len() <= PREV_MAX {
            self.prev_word.push_str(w);
        }
        self.prev_oov = !known && out.repaired.is_none();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repairs_are_bounded_and_known() {
        let v = Vocab::base("t");
        assert!(known_word(&v, "modem") || !known_word(&v, "rnodem"));
        assert_eq!(ocr_digits(&v, "w0rd"), vec!["word".to_string()]);
        assert!(ocr_digits(&v, "1111111111").is_empty());
        let m = merged_split(&v, "ofthe");
        assert_eq!(m.first().map(|x| (x.0.as_str(), x.1.as_str())), Some(("of", "the")));
        assert_eq!(recase(b"Dont", "don't"), "Don't");
        assert!(APOS.iter().all(|e| e.1.replace('\'', "").to_ascii_lowercase() == e.0));
    }
}
