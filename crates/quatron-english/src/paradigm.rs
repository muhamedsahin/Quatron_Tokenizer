//! Üretken paradigma tamamlama (plan 12): sözlük dışı ve yeni sözcükler için kural + ek
//! tabanlı çözümleme ve biçim tablosu.
//!
//! Kurallar sabit sırayla ve **kapalı, sınırlı geri çekilme** ile denenir (en çok bir önek + bir
//! sonek, en çok bir bileşik bölmesi, en çok [`MAX_READINGS`] okuma, ≤ 48 bayt):
//!
//! 1. düzensiz örnekseme: önek + düzensiz biçim (`outran` → `outrun` geçmiş, `overslept`);
//! 2. `un-X-able` / `X-able` (`unfixable`, `undeniable` → `deny`);
//! 3. `X-ize` ailesi (`tokenize`, `tokenized`, `tokenization`);
//! 4. çekim (`googled`, `vlogging`, `upvotes`): kök geri kurulur (çıplak → ikiz ünsüz → +e);
//! 5. üretken önek + bilinen sözcük (`cyberattack`, `reupload`);
//! 6. türetim soneki (`-ness`, `-less`, `-ly` …);
//! 7. bileşik (`toolchain` = `tool` + `chain`);
//! 8. biçim sezgisi (yalnız hiçbir kural tutmazsa; doğrulanmamış).
//!
//! Kök bilinen sözlükte (el yapımı açık sınıf, düzensiz taban ya da derlem kökü) bulunursa
//! okuma `verified` olur; yoksa skor düşer ve `en.prod` durumu `Ambiguous` kalır.

use crate::ext::{prod, UnitInfo};
use crate::lexicon::{cls, irregular_forms, lexicon};
use crate::registry::{morph as mf, pos, vf, Status};
use crate::vocab::Vocab;
use serde::Serialize;

pub const MAX_READINGS: usize = 4;
const MAX_LEN: usize = 48;

pub const PROD_RULES: &str = "en-prod-v1: order irregular-analogy, un-X-able/X-able, X-ize family, inflection with root restore \
(bare, undouble, +e), productive prefix, derivational suffix, compound (one split, both open-class), shape backoff; \
<=4 readings, <=48 bytes, verified iff root in hand lexicon/irregular base/corpus stems";

/// Bir üretken okuma.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProdReading {
    pub rule: u8,
    pub lemma: String,
    pub pos: u8,
    pub vf: u8,
    pub morph: u8,
    pub verified: bool,
    pub score: f64,
}

/// Bilinen kökün sınıf bitleri (yoksa 0). Derlem kökünün sınıfı bilinmiyorsa biçimden tahmin.
pub fn known_class(v: &Vocab, w: &str) -> u8 {
    if w.len() < 2 {
        return 0;
    }
    let lx = lexicon();
    let c = lx.class_of(w);
    if c != 0 {
        return c;
    }
    if irregular_forms(w).is_some() {
        return cls::V;
    }
    if v.is_stem(w.as_bytes()) {
        let s = shape_class(w);
        return if s == 0 { cls::N } else { s };
    }
    0
}

/// Sonek biçiminden sınıf sezgisi.
pub fn shape_class(w: &str) -> u8 {
    const N: &[&str] =
        &["tion", "sion", "ment", "ness", "ity", "ance", "ence", "ship", "ism", "ist", "age", "ure", "dom", "hood", "logy", "er", "or"];
    const A: &[&str] = &["ous", "ful", "less", "able", "ible", "al", "ive", "ic", "ish", "ary"];
    const V: &[&str] = &["ize", "ise", "ify", "ate"];
    if w.len() < 4 {
        return 0;
    }
    if w.ends_with("ly") {
        return cls::R;
    }
    if V.iter().any(|s| w.ends_with(s)) {
        return cls::V;
    }
    if A.iter().any(|s| w.ends_with(s)) {
        return cls::A;
    }
    if N.iter().any(|s| w.ends_with(s)) {
        return cls::N;
    }
    // düz küçük harfli, ünlü içeren, makul uzunlukta sözcük: en olası açık sınıf isimdir
    let b = w.as_bytes();
    let plain = b.len() <= 20 && b.iter().all(|c| c.is_ascii_lowercase()) && b.iter().any(|c| b"aeiouy".contains(c));
    if plain && !b.windows(3).any(|t| t[0] == t[1] && t[1] == t[2]) {
        return cls::N;
    }
    0
}

fn pos_of(c: u8) -> u8 {
    if c & cls::V != 0 {
        pos::VERB
    } else if c & cls::N != 0 {
        pos::NOUN
    } else if c & cls::A != 0 {
        pos::ADJ
    } else if c & cls::R != 0 {
        pos::ADV
    } else {
        pos::NOUN
    }
}

fn vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

/// Son ünsüz ikizlenmiş mi (`stopp`, `vlogg`)?
fn doubled(s: &[u8]) -> bool {
    let n = s.len();
    n >= 3 && s[n - 1] == s[n - 2] && !vowel(s[n - 1]) && !matches!(s[n - 1], b'l' | b's' | b'z' | b'f')
}

/// Kökün `e` ile bitmesi gerektiği sezgisi (`solv` → `solve`, `creat` → `create`).
fn needs_e(s: &str) -> bool {
    let b = s.as_bytes();
    let n = b.len();
    if n < 3 {
        return false;
    }
    let last = b[n - 1];
    let prev = b[n - 2];
    (matches!(last, b'v' | b'z') && prev != b'z')
        || (last == b'l' && !vowel(prev) && prev != b'l')
        || (s.ends_with("at") && n >= 5)
        || s.ends_with("ur")
        || (last == b'c' && n >= 5)
        || (s.ends_with("ng") && n >= 5 && s.ends_with("ang"))
        || s.ends_with("rs")
        || s.ends_with("os")
}

/// Çekimden kök adayları (çıplak → ikiz ünsüz → +e), deterministik sıra.
fn root_candidates(stem: &str) -> Vec<String> {
    let mut out = vec![stem.to_string()];
    if doubled(stem.as_bytes()) {
        out.push(stem[..stem.len() - 1].to_string());
    }
    out.push(format!("{stem}e"));
    out
}

/// Doğrulanmış kökü seç; yoksa sezgisel kök.
fn pick_root(v: &Vocab, stem: &str) -> (String, bool, u8) {
    for r in root_candidates(stem) {
        let c = known_class(v, &r);
        if c != 0 {
            return (r, true, c);
        }
    }
    let r = if doubled(stem.as_bytes()) {
        stem[..stem.len() - 1].to_string()
    } else if needs_e(stem) {
        format!("{stem}e")
    } else {
        stem.to_string()
    };
    (r, false, 0)
}

const IRR_PREFIXES: &[&str] = &["out", "over", "under", "re", "mis", "fore", "with", "up", "be", "un", "pre", "for"];
const PREFIXES: &[&str] = &[
    "counter", "inter", "under", "over", "super", "hyper", "cyber", "micro", "multi", "mega", "meta", "anti", "auto", "post", "semi",
    "non", "pre", "sub", "dis", "mis", "out", "re", "un", "de", "co", "bio", "eco",
];

/// Sözlük dışı sözcük (küçük harf ASCII) için üretken okumalar, skor sırasıyla.
pub fn analyze_oov(v: &Vocab, w: &str) -> Vec<ProdReading> {
    let mut out: Vec<ProdReading> = Vec::new();
    if w.len() < 3 || w.len() > MAX_LEN || !w.bytes().all(|b| b.is_ascii_lowercase()) {
        return out;
    }
    let lx = lexicon();
    let push = |out: &mut Vec<ProdReading>, rule: u8, lemma: String, p: u8, f: u8, m: u8, verified: bool, score: f64| {
        out.push(ProdReading { rule, lemma, pos: p, vf: f, morph: m, verified, score: if verified { score } else { score * 0.4 } });
    };
    // 1) düzensiz örnekseme
    for pre in IRR_PREFIXES {
        if let Some(rest) = w.strip_prefix(pre) {
            if rest.len() >= 2 {
                if let Some(list) = lx.irr_verb.get(rest) {
                    for x in list.iter().take(2) {
                        push(&mut out, prod::IRREG_ANALOGY, format!("{pre}{}", x.lemma), pos::VERB, x.vf, mf::IRREG | mf::DERIV, true, 3.0);
                    }
                    break;
                }
            }
        }
    }
    // 2) un-X-able / X-able
    for suf in ["able", "ible"] {
        if let Some(stem) = w.strip_suffix(suf) {
            if stem.len() < 3 {
                continue;
            }
            let (neg, core) = match stem.strip_prefix("un") {
                Some(c) if c.len() >= 3 => (true, c),
                _ => (false, stem),
            };
            let mut cands = vec![core.to_string(), format!("{core}e")];
            if let Some(c) = core.strip_suffix('i') {
                cands.push(format!("{c}y"));
            }
            if doubled(core.as_bytes()) {
                cands.push(core[..core.len() - 1].to_string());
            }
            let hit = cands.iter().find(|r| known_class(v, r) & (cls::V | cls::N) != 0).cloned();
            let rule = if neg { prod::UN_X_ABLE } else { prod::X_ABLE };
            let verified = hit.is_some();
            push(&mut out, rule, hit.unwrap_or_else(|| core.to_string()), pos::ADJ, vf::NONE, mf::DERIV, verified, 2.5);
        }
    }
    // 3) -ize ailesi
    const IZE: &[(&str, u8, u8, u8, u8)] = &[
        ("izations", prod::X_IZATION, pos::NOUN, vf::NONE, mf::PL | mf::DERIV),
        ("ization", prod::X_IZATION, pos::NOUN, vf::NONE, mf::DERIV),
        ("isations", prod::X_IZATION, pos::NOUN, vf::NONE, mf::PL | mf::DERIV),
        ("isation", prod::X_IZATION, pos::NOUN, vf::NONE, mf::DERIV),
        ("izers", prod::X_IZE, pos::NOUN, vf::NONE, mf::PL | mf::DERIV),
        ("izer", prod::X_IZE, pos::NOUN, vf::NONE, mf::DERIV),
        ("izing", prod::X_IZE, pos::VERB, vf::PRESPART, mf::ING | mf::E_DROP),
        ("ising", prod::X_IZE, pos::VERB, vf::PRESPART, mf::ING | mf::E_DROP),
        ("ized", prod::X_IZE, pos::VERB, vf::PAST_PP, mf::ED),
        ("ised", prod::X_IZE, pos::VERB, vf::PAST_PP, mf::ED),
        ("izes", prod::X_IZE, pos::VERB, vf::PRES3SG, mf::PRES3SG),
        ("ises", prod::X_IZE, pos::VERB, vf::PRES3SG, mf::PRES3SG),
        ("ize", prod::X_IZE, pos::VERB, vf::BASE, mf::NONE),
        ("ise", prod::X_IZE, pos::VERB, vf::BASE, mf::NONE),
    ];
    for &(suf, rule, p, f, m) in IZE {
        if let Some(stem) = w.strip_suffix(suf) {
            if stem.len() < 3 {
                continue;
            }
            let z = if suf.contains("is") { "ise" } else { "ize" };
            let verified =
                known_class(v, stem) != 0 || known_class(v, &format!("{stem}e")) != 0 || known_class(v, &format!("{stem}y")) != 0;
            let lemma = if p == pos::VERB { format!("{stem}{z}") } else { w.to_string() };
            push(&mut out, rule, lemma, p, f, m | mf::DERIV, verified, 2.5);
            break;
        }
    }
    // 4) çekim (kök sözlük dışı olabilir)
    if out.is_empty() {
        if let Some(stem) = w.strip_suffix("ing").filter(|s| s.len() >= 2) {
            let (root, ok, c) = pick_root(v, stem);
            let nounish = c & cls::N != 0;
            push(&mut out, prod::X_ING, root.clone(), pos::VERB, vf::PRESPART, mf::ING, ok, 2.0);
            push(&mut out, prod::X_ING, root.clone(), pos::NOUN, vf::NONE, mf::ING, ok, if nounish { 1.2 } else { 0.8 });
            push(&mut out, prod::X_ING, root, pos::ADJ, vf::NONE, mf::ING, ok, 0.5);
        } else if let Some(stem) = w.strip_suffix("ied").filter(|s| s.len() >= 2) {
            let root = format!("{stem}y");
            let ok = known_class(v, &root) != 0;
            push(&mut out, prod::X_ED, root.clone(), pos::VERB, vf::PAST_PP, mf::ED | mf::Y_TO_I, ok, 2.0);
            push(&mut out, prod::X_ED, root, pos::ADJ, vf::NONE, mf::ED | mf::Y_TO_I, ok, 0.6);
        } else if let Some(stem) = w.strip_suffix("ed").filter(|s| s.len() >= 2) {
            let (root, ok, _) = pick_root(v, stem);
            push(&mut out, prod::X_ED, root.clone(), pos::VERB, vf::PAST_PP, mf::ED, ok, 2.0);
            push(&mut out, prod::X_ED, root, pos::ADJ, vf::NONE, mf::ED, ok, 0.6);
        } else if w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
            let root = if let Some(s) = w.strip_suffix("ies") {
                format!("{s}y")
            } else if ["ches", "shes", "xes", "zes", "sses"].iter().any(|e| w.ends_with(e)) {
                w[..w.len() - 2].to_string()
            } else {
                w[..w.len() - 1].to_string()
            };
            let c = known_class(v, &root);
            let ok = c != 0;
            let (sn, sv) = match (c & cls::N != 0, c & cls::V != 0) {
                (true, false) => (1.6, 0.6),
                (false, true) => (0.6, 1.6),
                _ => (1.2, 1.0),
            };
            push(&mut out, prod::X_S, root.clone(), pos::NOUN, vf::NONE, mf::PL, ok, sn);
            push(&mut out, prod::X_S, root, pos::VERB, vf::PRES3SG, mf::PRES3SG, ok, sv);
        }
    }
    // 5) üretken önek + bilinen sözcük
    if out.iter().all(|r| !r.verified) {
        for pre in PREFIXES {
            if let Some(rest) = w.strip_prefix(pre) {
                if rest.len() >= 3 {
                    let c = known_class(v, rest);
                    if c != 0 {
                        push(
                            &mut out,
                            prod::PREFIX_X,
                            w.to_string(),
                            pos_of(c),
                            if c & cls::V != 0 { vf::BASE } else { vf::NONE },
                            mf::DERIV,
                            true,
                            2.0,
                        );
                        break;
                    }
                }
            }
        }
    }
    // 6) türetim soneki
    if out.iter().all(|r| !r.verified) {
        const DS: &[(&str, u8)] = &[
            ("ness", pos::NOUN),
            ("ment", pos::NOUN),
            ("ity", pos::NOUN),
            ("ism", pos::NOUN),
            ("ist", pos::NOUN),
            ("ship", pos::NOUN),
            ("hood", pos::NOUN),
            ("less", pos::ADJ),
            ("ful", pos::ADJ),
            ("ous", pos::ADJ),
            ("ive", pos::ADJ),
            ("ish", pos::ADJ),
            ("wise", pos::ADV),
            ("ly", pos::ADV),
            ("er", pos::NOUN),
            ("or", pos::NOUN),
        ];
        for &(suf, p) in DS {
            if let Some(stem) = w.strip_suffix(suf) {
                if stem.len() < 3 {
                    continue;
                }
                let mut cands = vec![stem.to_string(), format!("{stem}e")];
                if let Some(s) = stem.strip_suffix('i') {
                    cands.push(format!("{s}y"));
                }
                let ok = cands.iter().any(|r| known_class(v, r) != 0);
                push(&mut out, prod::DERIV, w.to_string(), p, vf::NONE, mf::DERIV, ok, 1.8);
                break;
            }
        }
    }
    // 7) bileşik: tek bölme, iki açık sınıf parçası (en uzun ikinci parça önce)
    if out.iter().all(|r| !r.verified) && w.len() >= 6 {
        for i in 3..=w.len() - 3 {
            let (a, b) = w.split_at(i);
            let (ca, cb) = (lx.class_of(a), lx.class_of(b));
            if ca != 0 && cb != 0 {
                // İngilizce bileşiklerde baş sağdadır ve çoğunlukla isimdir (N|V → NOUN)
                let head = if cb & cls::N != 0 { cls::N } else { cb & (cls::A | cls::V) };
                push(&mut out, prod::COMPOUND, w.to_string(), pos_of(head), vf::NONE, mf::DERIV, true, 1.6);
                break;
            }
        }
    }
    // 8) biçim sezgisi
    if out.is_empty() {
        let c = shape_class(w);
        if c != 0 {
            push(&mut out, prod::SHAPE, w.to_string(), pos_of(c), if c & cls::V != 0 { vf::BASE } else { vf::NONE }, mf::NONE, false, 1.0);
        }
    }
    // aynı (pos, biçim) bir kez; skor sırası, eşitlikte üretim sırası
    let mut uniq: Vec<ProdReading> = Vec::new();
    for r in out {
        if !uniq.iter().any(|u| u.pos == r.pos && u.vf == r.vf) {
            uniq.push(r);
        }
    }
    let mut idx: Vec<usize> = (0..uniq.len()).collect();
    idx.sort_by(|&a, &b| uniq[b].score.partial_cmp(&uniq[a].score).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.into_iter().take(MAX_READINGS).map(|i| uniq[i].clone()).collect()
}

/// `en.prod` değeri ve durumu.
pub fn channel(x: &UnitInfo, rs: &[ProdReading]) -> (u8, Status) {
    if !x.is_word() || !x.is_oov() {
        return (prod::NONE, Status::Inapplicable);
    }
    let Some(top) = rs.first() else { return (prod::NONE, Status::Unknown) };
    let v = top.rule | if top.verified { prod::VERIFIED } else { 0 };
    let same_pos = rs.iter().all(|r| r.pos == top.pos);
    (v, if top.verified && same_pos { Status::Known } else { Status::Ambiguous })
}

// ---------------------------------------------------------------------------
// Biçim tablosu
// ---------------------------------------------------------------------------

fn cvc_short(s: &str) -> bool {
    let b = s.as_bytes();
    let n = b.len();
    (3..=4).contains(&n) && !vowel(b[n - 1]) && !matches!(b[n - 1], b'w' | b'x' | b'y') && vowel(b[n - 2]) && !vowel(b[n - 3])
}

/// Fiil biçimleri: `(3sg, geçmiş, geçmiş ortaç, -ing, düzensiz)`.
pub fn verb_forms(lemma: &str) -> (String, String, String, String, bool) {
    let b = lemma.as_bytes();
    let n = b.len();
    let s3 = if ["s", "x", "z", "ch", "sh", "o"].iter().any(|e| lemma.ends_with(e)) {
        format!("{lemma}es")
    } else if n >= 2 && b[n - 1] == b'y' && !vowel(b[n - 2]) {
        format!("{}ies", &lemma[..n - 1])
    } else {
        format!("{lemma}s")
    };
    let ing = if lemma.ends_with("ie") {
        format!("{}ying", &lemma[..n - 2])
    } else if lemma.ends_with('e') && !lemma.ends_with("ee") && !lemma.ends_with("ye") && !lemma.ends_with("oe") && n > 2 {
        format!("{}ing", &lemma[..n - 1])
    } else if cvc_short(lemma) {
        format!("{lemma}{}ing", b[n - 1] as char)
    } else {
        format!("{lemma}ing")
    };
    // düzensiz: kendisi ya da önek + düzensiz taban
    let irr = irregular_forms(lemma).map(|(p, q)| (p.to_string(), q.to_string())).or_else(|| {
        IRR_PREFIXES.iter().find_map(|pre| {
            let rest = lemma.strip_prefix(pre)?;
            irregular_forms(rest).map(|(p, q)| (format!("{pre}{p}"), format!("{pre}{q}")))
        })
    });
    if let Some((p, q)) = irr {
        return (s3, p, q, ing, true);
    }
    let ed = if lemma.ends_with('e') {
        format!("{lemma}d")
    } else if n >= 2 && b[n - 1] == b'y' && !vowel(b[n - 2]) {
        format!("{}ied", &lemma[..n - 1])
    } else if cvc_short(lemma) {
        format!("{lemma}{}ed", b[n - 1] as char)
    } else {
        format!("{lemma}ed")
    };
    (s3, ed.clone(), ed, ing, false)
}

/// İsim çoğulu (düzensiz tablo önce).
pub fn noun_plural(lemma: &str) -> String {
    let lx = lexicon();
    let mut irr: Vec<&str> = lx.irr_noun.iter().filter(|(k, n)| n.lemma == lemma && n.plural && **k != lemma).map(|(k, _)| *k).collect();
    irr.sort_unstable();
    if let Some(p) = irr.first() {
        return p.to_string();
    }
    let b = lemma.as_bytes();
    let n = b.len();
    if ["s", "x", "z", "ch", "sh"].iter().any(|e| lemma.ends_with(e)) {
        format!("{lemma}es")
    } else if n >= 2 && b[n - 1] == b'y' && !vowel(b[n - 2]) {
        format!("{}ies", &lemma[..n - 1])
    } else {
        format!("{lemma}s")
    }
}

/// Sıfat derecesi: `(üstünlük, enüstünlük)`; uzun sıfatta `more/most`.
pub fn adj_degree(lemma: &str) -> (String, String) {
    let b = lemma.as_bytes();
    let n = b.len();
    let groups = {
        let mut g = 0;
        let mut prev = false;
        for &c in b {
            let v = vowel(c) || c == b'y';
            if v && !prev {
                g += 1;
            }
            prev = v;
        }
        g
    };
    if groups >= 3 || (groups == 2 && !lemma.ends_with('y') && !lemma.ends_with("le") && !lemma.ends_with("ow")) {
        return (format!("more {lemma}"), format!("most {lemma}"));
    }
    if lemma.ends_with('e') {
        (format!("{lemma}r"), format!("{lemma}st"))
    } else if n >= 2 && b[n - 1] == b'y' && !vowel(b[n - 2]) {
        (format!("{}ier", &lemma[..n - 1]), format!("{}iest", &lemma[..n - 1]))
    } else if cvc_short(lemma) {
        let c = b[n - 1] as char;
        (format!("{lemma}{c}er"), format!("{lemma}{c}est"))
    } else {
        (format!("{lemma}er"), format!("{lemma}est"))
    }
}

/// Tamamlanmış paradigma.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Paradigm {
    pub lemma: String,
    pub pos: u8,
    pub rule: u8,
    pub verified: bool,
    pub irregular: bool,
    /// `(hücre, biçim)`: fiil `base 3sg past pp ing`, isim `sg pl`, sıfat `pos cmp sup`.
    pub forms: Vec<(String, String)>,
}

fn cells(lemma: &str, p: u8) -> (Vec<(String, String)>, bool) {
    match p {
        pos::VERB | pos::AUX => {
            let (s, pa, pp, ing, irr) = verb_forms(lemma);
            (vec![("base".into(), lemma.into()), ("3sg".into(), s), ("past".into(), pa), ("pp".into(), pp), ("ing".into(), ing)], irr)
        }
        pos::NOUN | pos::PROPN => (vec![("sg".into(), lemma.into()), ("pl".into(), noun_plural(lemma))], false),
        pos::ADJ => {
            let (c, s) = adj_degree(lemma);
            (vec![("pos".into(), lemma.into()), ("cmp".into(), c), ("sup".into(), s)], false)
        }
        _ => (vec![("base".into(), lemma.into())], false),
    }
}

/// Bir sözcüğün paradigmalarını tamamlar: bilinen sözcükte Faz 1 çözümlemesinden, sözlük
/// dışında üretken okumalardan (en çok [`MAX_READINGS`]).
pub fn complete(v: &Vocab, word: &str) -> Vec<Paradigm> {
    let low = word.to_ascii_lowercase();
    let a = crate::analyze::analyze_word(v, low.as_bytes(), crate::analyze::WordCtx::default());
    let lx = crate::registry::lexeme::OOV;
    let guessed = crate::registry::lexeme::GUESSED;
    let mut out = Vec::new();
    if a.val[crate::analyze::u::LEXEME] != lx && a.val[crate::analyze::u::LEXEME] != guessed && a.pos() != pos::X {
        for &p in crate::cand::pos_parts(a.pos()) {
            if matches!(p, pos::VERB | pos::AUX | pos::NOUN | pos::ADJ | pos::PROPN) && !out.iter().any(|x: &Paradigm| x.pos == p) {
                let (forms, irregular) = cells(&a.lemma, p);
                out.push(Paradigm { lemma: a.lemma.clone(), pos: p, rule: prod::NONE, verified: true, irregular, forms });
            }
        }
        if !out.is_empty() {
            return out;
        }
    }
    for r in analyze_oov(v, &low) {
        if out.iter().any(|x: &Paradigm| x.pos == r.pos && x.lemma == r.lemma) {
            continue;
        }
        let (forms, irregular) = cells(&r.lemma, r.pos);
        out.push(Paradigm { lemma: r.lemma, pos: r.pos, rule: r.rule, verified: r.verified, irregular, forms });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn top(w: &str) -> ProdReading {
        analyze_oov(&Vocab::base("t"), w).into_iter().next().unwrap_or_else(|| panic!("{w}: okuma yok"))
    }

    #[test]
    fn productive_rules() {
        let r = top("outran");
        assert_eq!((r.rule, r.lemma.as_str(), r.vf, r.verified), (prod::IRREG_ANALOGY, "outrun", vf::PAST, true));
        let r = top("unfixable");
        assert_eq!((r.rule, r.lemma.as_str(), r.pos, r.verified), (prod::UN_X_ABLE, "fix", pos::ADJ, true));
        let r = top("undeniable");
        assert_eq!((r.rule, r.lemma.as_str()), (prod::UN_X_ABLE, "deny"));
        let r = top("modernizing");
        assert_eq!((r.rule, r.lemma.as_str(), r.vf), (prod::X_IZE, "modernize", vf::PRESPART));
        let r = top("googled");
        assert_eq!((r.rule, r.lemma.as_str(), r.vf, r.verified), (prod::X_ED, "google", vf::PAST_PP, false));
        let r = top("vlogging");
        assert_eq!((r.rule, r.lemma.as_str()), (prod::X_ING, "vlog"));
        let r = top("cyberattack");
        assert_eq!(r.rule, prod::PREFIX_X);
        let r = top("toolchain");
        assert_eq!((r.rule, r.pos), (prod::COMPOUND, pos::NOUN));
        assert!(analyze_oov(&Vocab::base("t"), "xq").is_empty());
        assert!(analyze_oov(&Vocab::base("t"), "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz").is_empty());
    }

    #[test]
    fn paradigm_forms() {
        assert_eq!(verb_forms("stop").2, "stopped");
        assert_eq!(verb_forms("make").3, "making");
        assert_eq!(verb_forms("tie").3, "tying");
        assert_eq!(verb_forms("carry").1, "carried");
        assert_eq!(verb_forms("outrun").1, "outran");
        assert_eq!(verb_forms("go").1, "went");
        assert_eq!(noun_plural("city"), "cities");
        assert_eq!(noun_plural("child"), "children");
        assert_eq!(adj_degree("big").0, "bigger");
        assert_eq!(adj_degree("happy").1, "happiest");
        assert_eq!(adj_degree("beautiful").0, "more beautiful");
        let p = complete(&Vocab::base("t"), "tokenized");
        assert!(p.iter().any(|x| x.lemma == "tokenize" && x.pos == pos::VERB));
    }
}
