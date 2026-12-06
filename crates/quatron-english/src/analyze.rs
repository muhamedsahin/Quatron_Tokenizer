//! Birim çözümlemesi: kapanmış bir tarayıcı parçasından `en.*` değerleri (bağlamsız çekirdek).
//!
//! Sıra: URL kipi → ASCII dışı → olumsuzluk ev sahibi (`ca·n't`) → yardımcı fiil → ay adları →
//! kapalı sınıf → düzensiz derece/isim/fiil → düzenli çekim ([`crate::morph::inflect`]) →
//! el yapımı açık sınıf → derlem kökü + sonek tahmini → sözlük dışı (özel ad/OOV).
//! Sol bağlam düzeltmeleri ve fiil öbeği gözlemcide ([`crate::observe`]) yapılır.

use crate::lexicon::{cls, lexicon, AuxKind};
use crate::morph::{self, StemCheck, Suffix};
use crate::registry::{degree, lexeme, morph as mf, nominal, orth, pos, pron, vf, Status};
use crate::scan::PieceKind;
use crate::vocab::Vocab;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;

/// Birim düzeyi kanal sayısı (`en.lexeme` … `en.verbform`).
pub const NU: usize = 7;
/// Birim değer dizisindeki konumlar.
pub mod u {
    pub const LEXEME: usize = 0;
    pub const POS: usize = 1;
    pub const MORPH: usize = 2;
    pub const NOMINAL: usize = 3;
    pub const PRON: usize = 4;
    pub const DEGREE: usize = 5;
    pub const VF: usize = 6;
}

/// Fiil öbeği rolü.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    #[default]
    Other,
    /// Yardımcı fiil: tür, biçim, geçmiş.
    Aux { kind: u8, vf: u8, past: bool },
    /// `not`, `n't`, `never`.
    Neg,
    /// Araya girebilen zarf.
    Adv,
    /// Özne zamiri (yalın durum).
    Subj,
    /// Belirleyici/artikel/iyelik belirleyici.
    Det,
    /// `to` (mastar işaretçisi adayı).
    To,
    /// Noktalama: yan cümle sınırı.
    Clause,
}

pub const AUX_BE: u8 = 0;
pub const AUX_HAVE: u8 = 1;
pub const AUX_DO: u8 = 2;
pub const AUX_MODAL: u8 = 3;

fn aux_code(k: AuxKind) -> u8 {
    match k {
        AuxKind::Be => AUX_BE,
        AuxKind::Have => AUX_HAVE,
        AuxKind::Do => AUX_DO,
        AuxKind::Modal => AUX_MODAL,
    }
}

/// Birim çözümlemesi.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Analysis {
    pub val: [u8; NU],
    pub st: [Status; NU],
    pub lemma: String,
    pub role: Role,
    /// Gövde içi kök|ek sınırı (0 = yok).
    pub cut: u8,
    /// Türetim öneki uzunluğu (0 = yok).
    pub deriv: u8,
}

impl Default for Analysis {
    fn default() -> Self {
        Analysis { val: [0; NU], st: [Status::Inapplicable; NU], lemma: String::new(), role: Role::Other, cut: 0, deriv: 0 }
    }
}

impl Analysis {
    #[inline]
    pub fn set(&mut self, i: usize, v: u8, s: Status) {
        self.val[i] = v;
        self.st[i] = s;
    }
    pub fn pos(&self) -> u8 {
        self.val[u::POS]
    }
    pub fn vf(&self) -> u8 {
        self.val[u::VF]
    }
    fn set_pos(&mut self, p: u8) {
        self.set(u::POS, p, if pos::is_class(p) { Status::Ambiguous } else { Status::Known });
    }
    fn set_vf(&mut self, v: u8) {
        self.set(u::VF, v, if vf::is_class(v) { Status::Ambiguous } else { Status::Known });
    }
}

/// Büyük/küçük harf deseni (`orth::*` alt 3 bit).
pub fn case_of(body: &[u8]) -> u8 {
    let mut up = 0usize;
    let mut low = 0usize;
    let mut first_up = false;
    for (i, &b) in body.iter().enumerate() {
        if b.is_ascii_uppercase() {
            up += 1;
            if i == 0 {
                first_up = true;
            }
        } else if b.is_ascii_lowercase() {
            low += 1;
        }
    }
    match (up, low) {
        (0, 0) => orth::NONE,
        (0, _) => orth::LOWER,
        (1, 0) => orth::SINGLE_UPPER,
        (_, 0) => orth::UPPER,
        (1, _) if first_up => orth::TITLE,
        _ => orth::MIXED,
    }
}

/// Bağlam bilgisi (yalnız sol bağlam).
#[derive(Clone, Copy, Debug, Default)]
pub struct WordCtx {
    pub sent_start: bool,
    pub url: bool,
    pub neg_host: bool,
    /// Hemen önünde (boşluksuz) sayı parçası var: `5th`, `1990s`.
    pub after_number: bool,
}

/// Lemmanın sonek tahmini (derlem kökü ya da OOV için): açık sınıf bitleri.
fn guess_class(w: &str) -> u8 {
    const N: &[&str] = &[
        "tion", "sion", "ment", "ness", "ity", "ance", "ence", "ship", "ism", "ist", "age", "ure", "dom", "hood", "logy", "er", "or",
        "ant", "ery",
    ];
    const A: &[&str] = &["ous", "ful", "less", "able", "ible", "al", "ive", "ic", "ish", "ary", "ian"];
    const V: &[&str] = &["ize", "ise", "ify", "ate"];
    if w.len() < 5 {
        return 0;
    }
    if w.ends_with("ly") {
        return cls::R | cls::A;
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
    0
}

/// Açık sınıf bitlerinden kaba UPOS (birden çok bit → belirsizlik sınıfı).
pub fn pos_of_class(c: u8) -> u8 {
    use cls::*;
    match c & (N | V | A | R) {
        0 => pos::X,
        x if x == N => pos::NOUN,
        x if x == V => pos::VERB,
        x if x == A => pos::ADJ,
        x if x == R => pos::ADV,
        x if x == N | V => pos::NOUN_VERB,
        x if x == A | N => pos::ADJ_NOUN,
        x if x == A | R => pos::ADV_ADJ,
        x if x == V | A => pos::VERB_ADJ,
        x if x == N | V | A => pos::NOUN_VERB_ADJ,
        x if x & V != 0 && x & N != 0 => pos::NOUN_VERB,
        x if x & A != 0 => pos::ADV_ADJ,
        _ => pos::NOUN_VERB,
    }
}

/// Sözcük gövdesini (harfler) çözümler.
pub fn analyze_word(v: &Vocab, body: &[u8], ctx: WordCtx) -> Analysis {
    let mut a = Analysis::default();
    let lx = lexicon();
    if ctx.url {
        a.set(u::LEXEME, lexeme::URL, Status::Known);
        a.set(u::POS, pos::X, Status::Known);
        a.lemma = String::from_utf8_lossy(body).to_ascii_lowercase();
        return a;
    }
    if !body.is_ascii() {
        a.set(u::LEXEME, lexeme::FOREIGN, Status::Known);
        a.set(u::POS, pos::X, Status::Unknown);
        a.lemma = String::from_utf8_lossy(body).to_lowercase();
        return a;
    }
    let low = String::from_utf8_lossy(body).to_ascii_lowercase();
    let case = case_of(body);
    let capital = matches!(case, orth::TITLE | orth::SINGLE_UPPER | orth::UPPER | orth::MIXED);
    let w = low.as_str();

    // sayıya bitişik sıra/onyıl eki: `5th` (ADJ, sıra sayısı), `1990s` (çoğul sayı)
    if ctx.after_number {
        match w {
            "st" | "nd" | "rd" | "th" => {
                a.lemma = "<ord>".into();
                a.set(u::LEXEME, lexeme::NUMBER, Status::Known);
                a.set(u::POS, pos::ADJ, Status::Known);
                return a;
            }
            "s" => {
                a.lemma = "<num>".into();
                a.set(u::LEXEME, lexeme::NUMBER, Status::Known);
                a.set(u::POS, pos::NUM, Status::Known);
                a.set(u::NOMINAL, nominal::PL, Status::Known);
                return a;
            }
            _ => {}
        }
    }

    // yardımcı fiiller (olumsuzluk ev sahibi `ca/wo/sha/ai` yalnız `n't` önünde)
    let host_only = matches!(w, "ca" | "wo" | "sha" | "ai");
    let month = lx.months.contains(w);
    if let Some(x) = lx.aux.get(w).filter(|_| !host_only || ctx.neg_host).filter(|_| !(month && capital)) {
        a.lemma = x.lemma.to_string();
        a.role = Role::Aux { kind: aux_code(x.kind), vf: x.vf, past: x.past };
        let p = match (x.kind, w) {
            (AuxKind::Modal, "can" | "will" | "must") if !ctx.neg_host => pos::AUX_NOUN,
            (AuxKind::Modal | AuxKind::Be, _) => pos::AUX,
            _ => pos::AUX_VERB,
        };
        a.set_pos(p);
        a.set_vf(x.vf);
        let irregular = w != x.lemma && matches!(x.kind, AuxKind::Be | AuxKind::Have | AuxKind::Do) && !host_only;
        a.set(u::LEXEME, if irregular { lexeme::IRREGULAR } else { lexeme::CLOSED }, Status::Known);
        a.set(u::MORPH, if irregular { mf::IRREG } else { mf::NONE }, Status::Known);
        return a;
    }
    if month {
        a.lemma = low.clone();
        let p = match (w, capital) {
            ("march", true) => pos::PROPN_VERB,
            ("march", false) => pos::NOUN_VERB,
            ("may", true) => pos::PROPN_AUX,
            ("august", true) => pos::PROPN_ADJ,
            ("august", false) => pos::ADJ,
            (_, _) => pos::PROPN,
        };
        a.set_pos(p);
        a.set(u::LEXEME, if pos::is_class(p) { lexeme::HOMOGRAPH } else { lexeme::LEMMA }, Status::Known);
        a.set(u::MORPH, mf::NONE, Status::Known);
        let nst = if pos::is_class(p) { Status::Ambiguous } else { Status::Known };
        a.set(u::NOMINAL, nominal::SG | if capital { nominal::PROPER } else { 0 }, nst);
        if p == pos::PROPN_VERB || p == pos::NOUN_VERB {
            a.set(u::VF, vf::BASE, Status::Ambiguous);
        }
        return a;
    }
    if let Some(c) = lx.closed.get(w) {
        a.lemma = low.clone();
        let p = c.pos;
        a.set_pos(p);
        a.set(u::LEXEME, lexeme::CLOSED, Status::Known);
        a.set(u::MORPH, mf::NONE, Status::Known);
        if c.pron != 0 {
            a.set(u::PRON, c.pron, if c.pron_amb { Status::Ambiguous } else { Status::Known });
            let form = (c.pron >> 4) & 7;
            if c.pron & pron::ARTICLE != 0 || form == pron::POSS_DET {
                a.role = Role::Det;
            } else if (form == pron::NOM && !c.pron_amb && (c.pron & 3 != 0)) || w == "you" || w == "it" {
                a.role = Role::Subj;
            }
        }
        if matches!(w, "the" | "a" | "an" | "every" | "no" | "this" | "these" | "those" | "each" | "another" | "such") {
            a.role = Role::Det;
        }
        if matches!(w, "not" | "never") {
            a.role = Role::Neg;
        } else if w == "to" {
            a.role = Role::To;
        } else if matches!(p, pos::ADV | pos::ADV_ADJ) {
            a.role = Role::Adv;
        }
        if matches!(w, "much" | "many" | "few" | "little") {
            a.set(u::DEGREE, degree::POS, Status::Ambiguous);
        }
        return a;
    }
    if let Some(d) = lx.irr_degree.get(w) {
        a.lemma = d.lemma.to_string();
        a.set_pos(d.pos);
        a.set(u::DEGREE, d.degree, if d.degree >= degree::CMP_PERIPH { Status::Ambiguous } else { Status::Known });
        a.set(u::LEXEME, lexeme::IRREGULAR, Status::Known);
        a.set(u::MORPH, mf::IRREG, Status::Known);
        if pos::has_verb(d.pos) || matches!(d.pos, pos::ADV_ADJ) {
            a.role = Role::Adv;
        }
        return a;
    }
    let own = lx.class_of(w);
    if let Some(n) = lx.irr_noun.get(w) {
        a.lemma = n.lemma.to_string();
        let p = if own & cls::V != 0 { pos::NOUN_VERB } else { pos::NOUN };
        a.set_pos(p);
        if n.invariant {
            a.set(u::NOMINAL, nominal::SG | nominal::PL | nominal::INVARIANT, Status::Ambiguous);
            a.set(u::LEXEME, lexeme::LEMMA, Status::Known);
            a.set(u::MORPH, mf::NONE, Status::Known);
        } else {
            a.set(u::NOMINAL, nominal::PL, Status::Known);
            a.set(u::LEXEME, lexeme::IRREGULAR, Status::Known);
            a.set(u::MORPH, mf::IRREG, Status::Known);
        }
        if p == pos::NOUN_VERB {
            a.set(u::VF, vf::BASE, Status::Ambiguous);
        }
        return a;
    }
    if let Some(list) = lx.irr_verb.get(w) {
        let mut form = list[0].vf;
        for x in &list[1..] {
            form = crate::lexicon::merge_vf(form, x.vf);
        }
        // yüzeyin kendisi de taban biçimi (lay: lie geçmişi + lay)
        if own & cls::V != 0 && !list.iter().any(|x| x.lemma == w) {
            form = crate::lexicon::merge_vf(form, vf::BASE);
        }
        a.lemma = list[0].lemma.to_string();
        let mut c = cls::V | (own & !cls::V);
        if own & cls::N == 0 && list.len() == 1 && list[0].lemma == w {
            c = cls::V;
        }
        let p = pos_of_class(c);
        a.set_pos(p);
        a.set_vf(form);
        let homograph = pos::is_class(p) || list.len() > 1;
        a.set(
            u::LEXEME,
            if homograph { lexeme::HOMOGRAPH } else { lexeme::IRREGULAR },
            if homograph { Status::Ambiguous } else { Status::Known },
        );
        a.set(u::MORPH, if list.iter().any(|x| x.lemma != w) { mf::IRREG } else { mf::NONE }, Status::Known);
        if c & cls::N != 0 {
            a.set(u::NOMINAL, nominal::SG, Status::Ambiguous);
        }
        if c & cls::A != 0 {
            a.set(u::DEGREE, degree::POS, Status::Ambiguous);
        }
        return a;
    }
    let extra = |l: &[u8]| v.is_stem(l);
    let st = StemCheck { extra: &extra };
    if let Some(r) = morph::inflect(w.as_bytes(), &st) {
        let mut lc = lx.class_of(&r.lemma);
        if lc == 0 {
            lc = guess_class(&r.lemma);
        }
        let guessed = lx.class_of(&r.lemma) == 0;
        a.lemma = r.lemma.clone();
        a.cut = r.cut as u8;
        let d = morph::derive(r.lemma.as_bytes(), &st);
        a.deriv = d.prefix as u8;
        let dflag = if d.prefix > 0 || d.suffix_at.is_some() { mf::DERIV } else { 0 };
        a.set(u::LEXEME, if guessed { lexeme::GUESSED } else { lexeme::REGULAR }, if guessed { Status::Ambiguous } else { Status::Known });
        match r.suffix {
            Suffix::S => {
                let (p, m) = match (lc & cls::N != 0, lc & cls::V != 0) {
                    (true, false) => (pos::NOUN, mf::PL),
                    (false, true) => (pos::VERB, mf::PRES3SG),
                    (true, true) => (pos::NOUN_VERB, mf::S_AMBIG),
                    _ => (pos::NOUN_VERB, mf::S_AMBIG),
                };
                let p = if own & cls::A != 0 && p == pos::NOUN { pos::ADJ_NOUN } else { p };
                a.set_pos(p);
                if guessed && !pos::is_class(p) {
                    a.st[u::POS] = Status::Ambiguous;
                }
                let amb = m == mf::S_AMBIG || guessed;
                a.set(u::MORPH, m | r.flags | dflag, if amb { Status::Ambiguous } else { Status::Known });
                if m != mf::PRES3SG {
                    a.set(u::NOMINAL, nominal::PL, if amb { Status::Ambiguous } else { Status::Known });
                }
                if m != mf::PL {
                    a.set(u::VF, vf::PRES3SG, if amb { Status::Ambiguous } else { Status::Known });
                }
            }
            Suffix::Ed => {
                let p = if (lc | own) & (cls::N | cls::A) != 0 || guessed { pos::VERB_ADJ } else { pos::VERB };
                a.set_pos(p);
                a.set(u::MORPH, mf::ED | r.flags | dflag, Status::Known);
                a.set(u::VF, vf::PAST_PP, Status::Ambiguous);
            }
            Suffix::Ing => {
                let p = if own & cls::N != 0 { pos::NOUN_VERB } else { pos::VERB_ADJ };
                a.set_pos(p);
                a.set(u::MORPH, mf::ING | r.flags | dflag, Status::Known);
                a.set(u::VF, vf::PRESPART, Status::Known);
                if own & cls::N != 0 {
                    a.set(u::NOMINAL, nominal::SG, Status::Ambiguous);
                }
            }
            Suffix::Er | Suffix::Est => {
                a.set_pos(pos::ADJ);
                let (m, dg) = if r.suffix == Suffix::Er { (mf::CMP_ER, degree::CMP) } else { (mf::SUP_EST, degree::SUP) };
                a.set(u::MORPH, m | r.flags | dflag, Status::Known);
                a.set(u::DEGREE, dg, Status::Known);
            }
        }
        return a;
    }
    // el yapımı açık sınıf ya da derlem kökü
    let d = morph::derive(w.as_bytes(), &st);
    a.deriv = d.prefix as u8;
    let dflag = if d.prefix > 0 || d.suffix_at.is_some() { mf::DERIV } else { 0 };
    let (c, lex, guessed) = if own != 0 {
        (own, if pos::is_class(pos_of_class(own)) { lexeme::HOMOGRAPH } else { lexeme::LEMMA }, false)
    } else if v.is_stem(w.as_bytes()) {
        (guess_class(w), lexeme::GUESSED, true)
    } else {
        (guess_class(w), lexeme::OOV, true)
    };
    a.lemma = low.clone();
    // büyük harfli, cümle başı olmayan, sözlük dışı → özel ad
    if capital && own == 0 && (!ctx.sent_start || case == orth::UPPER) {
        a.set(u::POS, pos::PROPN, if case == orth::UPPER { Status::Ambiguous } else { Status::Known });
        a.set(u::LEXEME, lexeme::PROPER, Status::Known);
        a.set(u::NOMINAL, nominal::SG | nominal::PROPER, Status::Known);
        a.set(u::MORPH, dflag, Status::Known);
        return a;
    }
    let mut p = pos_of_class(c);
    if capital && !ctx.sent_start && own != 0 && c & cls::N != 0 {
        p = pos::PROPN_NOUN;
    }
    if p == pos::X {
        a.set(u::POS, pos::X, Status::Unknown);
        a.set(u::LEXEME, lex, if lex == lexeme::OOV { Status::Known } else { Status::Ambiguous });
        a.set(u::MORPH, dflag, Status::Unknown);
        return a;
    }
    a.set_pos(p);
    if guessed {
        a.st[u::POS] = Status::Ambiguous;
    }
    a.set(u::LEXEME, lex, if guessed { Status::Ambiguous } else { Status::Known });
    a.set(u::MORPH, dflag, Status::Known);
    let amb = pos::is_class(p) || guessed;
    let s = if amb { Status::Ambiguous } else { Status::Known };
    if c & cls::N != 0 {
        a.set(u::NOMINAL, nominal::SG | if p == pos::PROPN_NOUN { nominal::PROPER } else { 0 }, s);
    }
    if c & cls::V != 0 {
        a.set(u::VF, vf::BASE, s);
    }
    if c & cls::A != 0 {
        a.set(u::DEGREE, degree::POS, s);
    }
    if p == pos::ADV {
        a.role = Role::Adv;
    }
    a
}

/// Klitik çözümlemesi (`'s`, `'re`, `'ve`, `'m`, `'ll`, `'d`); `host` önceki sözcüğün küçük harfi,
/// `host_pos` onun kaba UPOS'u.
pub fn analyze_clitic(body: &[u8], host: &str, host_pos: u8) -> Analysis {
    let mut a = Analysis::default();
    let r = String::from_utf8_lossy(body).to_ascii_lowercase();
    let r = r.trim_start_matches(['\'', '’']).trim_start_matches(|c: char| !c.is_ascii_alphabetic());
    a.set(u::LEXEME, lexeme::CLITIC, Status::Known);
    a.set(u::MORPH, mf::CLITIC, Status::Known);
    let aux = |a: &mut Analysis, lemma: &str, kind: u8, form: u8, past: bool, st: Status| {
        a.lemma = lemma.to_string();
        a.set(u::POS, pos::AUX, Status::Known);
        a.set(u::VF, form, st);
        a.role = Role::Aux { kind, vf: form, past };
    };
    match r {
        "s" => {
            let pronish = matches!(host_pos, pos::PRON | pos::DET_PRON | pos::DET_PRON_SCONJ | pos::PRON_ADV | pos::ADV_SCONJ | pos::ADV)
                || matches!(
                    host,
                    "he" | "she" | "it" | "that" | "this" | "what" | "who" | "where" | "there" | "here" | "how" | "when" | "why"
                );
            if host == "let" {
                a.lemma = "us".into();
                a.set(u::POS, pos::PRON, Status::Known);
                a.set(u::PRON, 1 | pron::PL | (pron::ACC << 4), Status::Known);
            } else if pronish {
                aux(&mut a, "be", AUX_BE, vf::PRES3SG, false, Status::Known);
                a.st[u::LEXEME] = Status::Ambiguous; // is | has
            } else {
                a.lemma = "'s".into();
                a.set(u::POS, pos::AUX_PART, Status::Ambiguous);
                a.set(u::MORPH, mf::POSS, Status::Ambiguous);
                a.set(u::NOMINAL, nominal::POSS, Status::Ambiguous);
            }
        }
        "re" => aux(&mut a, "be", AUX_BE, vf::BASE, false, Status::Known),
        "m" => aux(&mut a, "be", AUX_BE, vf::BASE, false, Status::Known),
        "ve" => aux(&mut a, "have", AUX_HAVE, vf::BASE, false, Status::Known),
        "ll" => aux(&mut a, "will", AUX_MODAL, vf::BASE, false, Status::Known),
        "d" => {
            aux(&mut a, "would", AUX_MODAL, vf::BASE, false, Status::Ambiguous);
            a.st[u::LEXEME] = Status::Ambiguous; // would | had
        }
        _ => {
            a.set(u::POS, pos::X, Status::Unknown);
        }
    }
    a
}

const WCACHE_MAX: usize = 48;
const WCACHE_CAP: usize = 1 << 16;

type WordCache = (u64, FxHashMap<Box<[u8]>, Analysis>);

thread_local! {
    static WCACHE: RefCell<WordCache> = RefCell::new((0, FxHashMap::default()));
}

fn ctx_bits(c: WordCtx) -> u8 {
    c.sent_start as u8 | (c.url as u8) << 1 | (c.neg_host as u8) << 2 | (c.after_number as u8) << 3
}

/// [`analyze_word`] + iş parçacığına yerel önbellek. Anahtar = gövde baytları + bağlam bitleri;
/// sözlük değişince boşaltılır. Sonuç, önbelleksiz çağrıyla bit bit aynıdır (saf işlev).
pub fn analyze_word_cached(v: &Vocab, body: &[u8], ctx: WordCtx) -> Analysis {
    if body.len() > WCACHE_MAX || !crate::segment::cache_enabled() {
        return analyze_word(v, body, ctx);
    }
    WCACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != v.uid() {
            c.1.clear();
            c.0 = v.uid();
        }
        let mut key = [0u8; WCACHE_MAX + 1];
        key[..body.len()].copy_from_slice(body);
        key[body.len()] = ctx_bits(ctx);
        let key = &key[..body.len() + 1];
        if let Some(a) = c.1.get(key) {
            return a.clone();
        }
        let a = analyze_word(v, body, ctx);
        if c.1.len() >= WCACHE_CAP {
            c.1.clear();
        }
        c.1.insert(key.into(), a.clone());
        a
    })
}

/// `n't` çözümlemesi.
pub fn analyze_neg() -> Analysis {
    let mut a = Analysis { lemma: "not".into(), role: Role::Neg, ..Default::default() };
    a.set(u::POS, pos::PART, Status::Known);
    a.set(u::LEXEME, lexeme::CLITIC, Status::Known);
    a.set(u::MORPH, mf::NEG, Status::Known);
    a
}

/// Sayı parçası.
pub fn analyze_number() -> Analysis {
    let mut a = Analysis { lemma: "<num>".into(), ..Default::default() };
    a.set(u::POS, pos::NUM, Status::Known);
    a.set(u::LEXEME, lexeme::NUMBER, Status::Known);
    a
}

/// Noktalama parçası (`$ % & + = < > | ~ ^ @ # * / \` → SYM).
pub fn analyze_punct(bytes: &[u8]) -> Analysis {
    let mut a = Analysis::default();
    let body: Vec<u8> = bytes.iter().copied().filter(|b| !b.is_ascii_whitespace()).collect();
    let sym = !body.is_empty() && body.iter().all(|b| b"$%&+=<>|~^@#*/\\".contains(b));
    a.lemma = String::from_utf8_lossy(&body).into_owned();
    a.set(u::POS, if sym { pos::SYM } else { pos::PUNCT }, Status::Known);
    a.set(u::LEXEME, lexeme::PUNCT, Status::Known);
    if body.iter().any(|b| b",;:.!?()\"[]{}".contains(b)) || body.windows(3).any(|w| w == "—".as_bytes() || w == "–".as_bytes()) {
        a.role = Role::Clause;
    }
    a
}

/// Uzun harf dizisinin devam bloğu.
pub fn analyze_fragment() -> Analysis {
    let mut a = Analysis::default();
    a.set(u::LEXEME, lexeme::FRAGMENT, Status::Known);
    a.set(u::POS, pos::X, Status::Unknown);
    a
}

/// Parça türüne göre bağlamsız çözümleme (klitik için ev sahibi gerekir).
pub fn analyze_piece(v: &Vocab, kind: PieceKind, bytes: &[u8], prefix: usize, ctx: WordCtx, host: &str, host_pos: u8) -> Analysis {
    match kind {
        PieceKind::Word => analyze_word_cached(v, &bytes[prefix..], ctx),
        PieceKind::WordBlock => analyze_fragment(),
        PieceKind::Clitic => analyze_clitic(bytes, host, host_pos),
        PieceKind::Neg => analyze_neg(),
        PieceKind::Number => analyze_number(),
        PieceKind::Punct => analyze_punct(bytes),
        PieceKind::Space | PieceKind::Newline => Analysis::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn an(w: &str) -> Analysis {
        analyze_word(&Vocab::base("t"), w.as_bytes(), WordCtx::default())
    }

    #[test]
    fn paradigms_and_homographs() {
        let a = an("went");
        assert_eq!((a.lemma.as_str(), a.pos(), a.vf(), a.val[u::LEXEME]), ("go", pos::VERB, vf::PAST, lexeme::IRREGULAR));
        let a = an("children");
        assert_eq!((a.lemma.as_str(), a.pos(), a.val[u::NOMINAL]), ("child", pos::NOUN, nominal::PL));
        let a = an("flies");
        assert_eq!((a.lemma.as_str(), a.pos(), a.st[u::POS]), ("fly", pos::NOUN_VERB, Status::Ambiguous));
        let a = an("record");
        assert_eq!((a.pos(), a.st[u::POS]), (pos::NOUN_VERB, Status::Ambiguous));
        let a = an("March");
        assert_eq!((a.pos(), a.st[u::POS]), (pos::PROPN_VERB, Status::Ambiguous));
        let a = an("march");
        assert_eq!((a.pos(), a.st[u::POS]), (pos::NOUN_VERB, Status::Ambiguous));
        let a = an("writes");
        assert_eq!((a.lemma.as_str(), a.pos(), a.vf(), a.st[u::VF]), ("write", pos::VERB, vf::PRES3SG, Status::Known));
        let a = an("working");
        assert_eq!((a.lemma.as_str(), a.vf(), a.st[u::VF]), ("work", vf::PRESPART, Status::Known));
        assert_eq!(a.st[u::POS], Status::Ambiguous, "working: fiil/sıfat; progressive iddiası yok");
        let a = an("bigger");
        assert_eq!((a.lemma.as_str(), a.val[u::DEGREE]), ("big", degree::CMP));
        let a = an("better");
        assert_eq!((a.lemma.as_str(), a.val[u::DEGREE]), ("good", degree::CMP));
        let a = an("you");
        assert_eq!((a.pos(), a.st[u::PRON]), (pos::PRON, Status::Ambiguous));
        let a = an("did");
        assert!(matches!(a.role, Role::Aux { kind: AUX_DO, past: true, .. }));
        let a = an("ca");
        assert_eq!(a.val[u::LEXEME], lexeme::OOV, "ca yalnız n't önünde can");
        let a = analyze_word(&Vocab::base("t"), b"ca", WordCtx { neg_host: true, ..Default::default() });
        assert_eq!(a.lemma, "can");
        let a = analyze_word(&Vocab::base("t"), b"Zorblax", WordCtx::default());
        assert_eq!(a.pos(), pos::PROPN);
        let a = analyze_word(&Vocab::base("t"), b"Zorblax", WordCtx { sent_start: true, ..Default::default() });
        assert_ne!(a.st[u::POS], Status::Known, "cümle başı büyük harf tek başına özel ad kanıtı değil");
    }

    #[test]
    fn clitics() {
        let a = analyze_clitic(b"'s", "it", pos::PRON);
        assert_eq!((a.pos(), a.lemma.as_str()), (pos::AUX, "be"));
        let a = analyze_clitic(b"'s", "john", pos::PROPN);
        assert_eq!((a.pos(), a.st[u::POS]), (pos::AUX_PART, Status::Ambiguous));
        let a = analyze_clitic("’ll".as_bytes(), "we", pos::PRON);
        assert_eq!(a.lemma, "will");
        assert_eq!(analyze_neg().role, Role::Neg);
    }
}
