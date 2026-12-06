//! Cümle sınırı adayları — kural tabanlı başlangıç çizgisi.
//!
//! Plan 02'deki ilk aşama: kısaltma listesi + noktalama + satır sonu, ek olarak
//! noktasız metin için önceki sözcüğün sonlu yüklem okuması ve sonraki sözcüğün
//! büyük harfi. Çıktı her aday aralık için `p_end`, durum, kanıt bitleri ve
//! erişim anıdır. Öğrenilmiş bir model değildir; öğrenilmiş sınır modeli ayrı
//! paket olarak bu sütunları doldurur.
//!
//! Sınır koordinatı, aralığın sağındaki birimin ilk baytıdır; belge sonu
//! `raw_nbytes`'tır ve `DOC_END` kanıtıyla işaretlenir (ölçümde ayrı tutulur).

use crate::analyzer::{UnitAnalysis, UnitKind};
use crate::doc::DocVectors;
use crate::encoder::FullSink;
use crate::features::{self, ch};

pub mod ev {
    pub const TERMINAL: u16 = 1;
    pub const QUESTION: u16 = 2;
    pub const EXCLAIM: u16 = 4;
    pub const ELLIPSIS: u16 = 8;
    pub const NEWLINE: u16 = 16;
    pub const PARAGRAPH: u16 = 32;
    pub const NEXT_UPPER: u16 = 64;
    pub const NEXT_LOWER: u16 = 128;
    pub const ABBREV: u16 = 256;
    pub const ORDINAL: u16 = 512;
    pub const FINITE_PREV: u16 = 1024;
    pub const NONFINITE_PREV: u16 = 2048;
    pub const DOC_END: u16 = 4096;
    pub const QUOTE_CLOSE: u16 = 8192;
    pub const CLAUSE_PUNCT: u16 = 16384;
}

/// Sınır durumu: 0 = kesin sınır, 1 = kesin devam, 2 = belirsiz.
pub const B_END: u8 = 0;
pub const B_CONT: u8 = 1;
pub const B_AMBIG: u8 = 2;

/// Noktayla biten yaygın Türkçe kısaltmalar (küçük harfle, noktasız).
pub const ABBREVIATIONS: &[&str] = &[
    "dr", "prof", "doç", "yrd", "öğr", "gör", "av", "sn", "bkz", "vb", "vs", "örn", "yy", "no", "tel", "alb", "org", "gen", "mah", "cad", "sok",
    "apt", "bl", "st", "ltd", "şti", "inc", "co", "mr", "mrs", "ms", "jr", "sr", "vd", "çev", "haz", "ed", "s", "c", "md", "bşk", "uzm", "müh",
    "hz", "kr", "km", "kg", "cm", "mm", "dk", "sa", "sf", "yön", "ay", "op", "tğm", "yzb", "bnb", "kur", "or", "ist", "ank", "tc", "e.g", "i.e",
    "etc", "fig", "vol",
];

fn is_abbrev(word: &str) -> bool {
    let w = crate::alphabet::turkish_lowercase(word);
    ABBREVIATIONS.contains(&w.as_str()) || (word.chars().count() == 1 && word.chars().all(|c| c.is_uppercase()))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Belge için sınır adaylarını puanlar ve `d.boundary_*` sütunlarını doldurur.
pub fn score_document(text: &str, sink: &FullSink, uas: &[UnitAnalysis], d: &mut DocVectors) {
    let units = &sink.units;
    let n = units.len();
    // (kimlikler belge vektörüne taşınmış olabilir; token sayısı ofsetlerden)
    let t = sink.starts.len() as u32;
    // sınır kararı sağdaki birimin ilk karakteri tamamlanınca verilebilir
    let token_at = |byte: u32| -> u32 {
        let l = crate::pretok::space_class(text.as_bytes(), byte as usize).1 as u32;
        crate::doc::token_containing(&sink.starts, byte + l - 1)
    };
    let mut row = features::FeatureRow::default();
    let mut j = 1;
    while j <= n {
        // aday: birim j'nin başı, yalnız arada boşluk varsa (ya da belge sonu)
        let gap_byte = if j < n { units[j].start } else { text.len() as u32 };
        let prev_end = units[j - 1].end;
        if j < n && gap_byte == prev_end {
            j += 1;
            continue;
        }
        let gap = &text[prev_end as usize..gap_byte as usize];
        let mut evd = 0u16;
        let mut x = -3.0f32;
        // önceki birimlerden (aynı öbekteki) noktalama dizisini topla
        let mut k = j - 1;
        let mut saw_term = false;
        loop {
            let u = &units[k];
            if u.kind != UnitKind::Punct {
                break;
            }
            let p = &text[u.start as usize..u.end as usize];
            if p.contains('?') {
                evd |= ev::QUESTION;
                saw_term = true;
            }
            if p.contains('!') {
                evd |= ev::EXCLAIM;
                saw_term = true;
            }
            if p.contains('…') || p.contains("...") {
                evd |= ev::ELLIPSIS;
                saw_term = true;
            } else if p.contains('.') {
                evd |= ev::TERMINAL;
                saw_term = true;
            }
            if p.contains(['"', '”', '’', '»', ')']) {
                evd |= ev::QUOTE_CLOSE;
            }
            if p.contains([',', ';', ':']) && !saw_term {
                evd |= ev::CLAUSE_PUNCT;
            }
            if k == 0 || units[k - 1].end != u.start {
                break;
            }
            k -= 1;
        }
        // noktadan önceki sözcük: kısaltma / sıra sayısı
        let word_before = if units[k].kind != UnitKind::Punct {
            Some(k)
        } else if k > 0 && units[k - 1].end == units[k].start {
            Some(k - 1)
        } else {
            None
        };
        if evd & ev::TERMINAL != 0 {
            if let Some(wb) = word_before {
                let w = &text[units[wb].start as usize..units[wb].end as usize];
                if units[wb].kind == UnitKind::Word && is_abbrev(w) {
                    evd |= ev::ABBREV;
                }
                if units[wb].kind == UnitKind::Number {
                    evd |= ev::ORDINAL;
                }
            }
        }
        let nl = gap.matches('\n').count();
        if nl >= 2 {
            evd |= ev::PARAGRAPH;
        } else if nl == 1 {
            evd |= ev::NEWLINE;
        }
        if j < n {
            let next = &text[units[j].start as usize..units[j].end as usize];
            match next.chars().next() {
                Some(c) if c.is_uppercase() => evd |= ev::NEXT_UPPER,
                Some(c) if c.is_lowercase() => evd |= ev::NEXT_LOWER,
                _ => {}
            }
        } else {
            evd |= ev::DOC_END;
        }
        // önceki sözcük sonlu yüklem mi?
        if let Some(wb) = word_before.or(if units[j - 1].kind.is_lexical() { Some(j - 1) } else { None }) {
            let ua = &uas[wb];
            if ua.kind.is_lexical() && !ua.cands.is_empty() {
                let w = &text[units[wb].start as usize..units[wb].end as usize];
                features::word_features(ua, w, &mut row);
                match row.value[ch::PRED_KIND as usize] {
                    1 | 2 => evd |= ev::FINITE_PREV,
                    3 => evd |= ev::NONFINITE_PREV,
                    _ => {}
                }
            }
        }
        // ağırlıklar (el ile ayarlı başlangıç çizgisi; öğrenilmiş model bunları değiştirir)
        if evd & (ev::TERMINAL | ev::QUESTION | ev::EXCLAIM) != 0 {
            x += 5.5;
        }
        if evd & ev::ELLIPSIS != 0 {
            x += 3.0;
        }
        if evd & ev::ABBREV != 0 {
            x -= 4.5;
        }
        if evd & ev::ORDINAL != 0 && evd & ev::NEXT_LOWER != 0 {
            x -= 4.0;
        }
        if evd & ev::PARAGRAPH != 0 {
            x += 6.0;
        } else if evd & ev::NEWLINE != 0 {
            x += 2.5;
        }
        if evd & ev::NEXT_UPPER != 0 {
            x += 1.2;
        }
        if evd & ev::NEXT_LOWER != 0 {
            x -= 1.5;
        }
        if evd & ev::FINITE_PREV != 0 {
            x += 1.6;
        }
        if evd & ev::NONFINITE_PREV != 0 {
            x -= 1.8;
        }
        if evd & ev::CLAUSE_PUNCT != 0 {
            x -= 2.0;
        }
        if evd & ev::DOC_END != 0 {
            x = 12.0;
        }
        let p = sigmoid(x);
        let status = if p >= 0.9 {
            B_END
        } else if p <= 0.1 {
            B_CONT
        } else {
            B_AMBIG
        };
        d.boundary_gap.push(gap_byte);
        d.boundary_p.push(p);
        d.boundary_status.push(status);
        d.boundary_evidence.push(evd);
        d.boundary_available_at.push(if j < n { token_at(gap_byte).min(t) } else { t });
        j += 1;
    }
}

#[cfg(test)]
mod tests {
    use crate::doc::{Channels, VectorOptions};
    use crate::encoder::Tokenizer;

    fn ends(text: &str) -> Vec<(String, u8)> {
        let tok = Tokenizer::new();
        let o = VectorOptions { channels: Channels::parse("boundary").unwrap(), ..Default::default() };
        let d = tok.encode_vectors(text, &o).unwrap();
        d.boundary_gap
            .iter()
            .zip(&d.boundary_status)
            .filter(|(_, s)| **s == super::B_END)
            .map(|(g, s)| (text[*g as usize..].chars().take(5).collect(), *s))
            .collect()
    }

    #[test]
    fn abbreviations_and_times() {
        let e = ends("Dr. Ece saat 09.30’da geldi. Sonra çıktı.");
        let starts: Vec<String> = e.iter().map(|x| x.0.clone()).collect();
        assert_eq!(starts, vec!["Sonra".to_string(), "".to_string()], "{e:?}");
    }

    #[test]
    fn unpunctuated_chat() {
        let tok = Tokenizer::new();
        let o = VectorOptions { channels: Channels::parse("boundary").unwrap(), ..Default::default() };
        let d = tok.encode_vectors("eve geldim kapı açıktı", &o).unwrap();
        // "kapı" öncesi aday: sonlu yüklem kanıtı
        let k = d.boundary_gap.iter().position(|&g| g == "eve geldim ".len() as u32).unwrap();
        assert!(d.boundary_evidence[k] & super::ev::FINITE_PREV != 0);
        let d2 = tok.encode_vectors("eve gelince kapı açıldı", &o).unwrap();
        let k2 = d2.boundary_gap.iter().position(|&g| g == "eve gelince ".len() as u32).unwrap();
        assert!(d.boundary_p[k] > d2.boundary_p[k2]);
    }
}
