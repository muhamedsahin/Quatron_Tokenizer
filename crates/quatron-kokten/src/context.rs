//! Analiz bağlamı: adayları bağlamla yeniden sıralama.
//!
//! Yüzey tokenları her zaman v1 `stable` sözleşmesindedir; bu modül yalnız
//! **analiz seçimini** değiştirir.
//!
//! * [`Context::Stable`] — bağlamsız; seçim yüzey yoludur.
//! * [`Context::Causal`] — v2 nedensel profil: birim `i` için karar, `i`'nin
//!   öbeği kapandığı anda gözlenmiş baytlarla verilir (sol bağlam + öbek içi
//!   noktalama). v1 `causal` profilinde sağdaki boşluk/belge sonu puanı
//!   etkiliyordu; burada sağ öbek **hiç** okunmaz.
//! * [`Context::Document`] — tüm cümle (v1 belge profili ağırlıklarıyla).

use crate::analyzer::{Analyzer, Cand, UnitAnalysis, UnitKind};
use crate::lexicon::{Pos, VF_COMPOUND};
use crate::morph::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Context {
    #[default]
    Stable,
    Causal,
    Document,
}

impl Context {
    pub fn parse(s: &str) -> Option<Context> {
        match s.to_ascii_lowercase().as_str() {
            "stable" | "kararlı" | "kararli" | "none" => Some(Context::Stable),
            "causal" | "uretici" | "üretici" | "lm" => Some(Context::Causal),
            "document" | "belge" | "full" => Some(Context::Document),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Context::Stable => "stable",
            Context::Causal => "causal",
            Context::Document => "document",
        }
    }
}

/// Özellik ağırlıkları (maliyet birimi: 100 = 1 nat). v1 varsayılanları.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Weights {
    pub pron_agree: f32,
    pub pron_disagree: f32,
    pub gen_poss: f32,
    pub gen_acc: f32,
    pub finite_end: f32,
    pub pred_end: f32,
    pub excl_imperative: f32,
    pub num_noun: f32,
    pub adj_noun: f32,
    pub participle_next_noun: f32,
    pub finite_before_noun: f32,
    pub bir_noun: f32,
    pub bir_finite: f32,
    pub gen_next_p3: f32,
    pub gen_next_not_p3: f32,
    pub vn_next_p3: f32,
    pub pass_agent: f32,
    pub proper_mid: f32,
    pub common_initial: f32,
    pub proper_initial: f32,
}

impl Default for Weights {
    fn default() -> Self {
        Weights {
            pron_agree: 80.0,
            pron_disagree: -40.0,
            gen_poss: 100.0,
            gen_acc: -60.0,
            finite_end: 60.0,
            pred_end: 50.0,
            excl_imperative: 40.0,
            num_noun: 60.0,
            adj_noun: 40.0,
            participle_next_noun: 70.0,
            finite_before_noun: -30.0,
            bir_noun: 60.0,
            bir_finite: -30.0,
            gen_next_p3: 60.0,
            gen_next_not_p3: -40.0,
            vn_next_p3: 80.0,
            pass_agent: 40.0,
            proper_mid: 40.0,
            common_initial: 20.0,
            proper_initial: -150.0,
        }
    }
}

/// İki birim arasındaki ayırıcı.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gap {
    None,
    Clause,
    SentEnd,
    Excl,
    Edge,
}

/// `[a, b)` aralığındaki ayırıcı (v1 `classify_gap` ile aynı sınıflama).
pub fn classify_gap(text: &str, a: usize, b: usize) -> Gap {
    let mut g = Gap::None;
    for c in text[a..b].chars() {
        match c {
            '!' => return Gap::Excl,
            '.' | '?' | '…' => g = Gap::SentEnd,
            '\n' => g = Gap::SentEnd,
            c if c.is_whitespace() => {}
            c if (c.is_ascii_punctuation() || is_unicode_punct(c)) && g == Gap::None => g = Gap::Clause,
            _ => {}
        }
    }
    g
}

fn is_unicode_punct(c: char) -> bool {
    matches!(c as u32, 0x00A1..=0x00BF | 0x2010..=0x2027 | 0x2030..=0x205E)
}

/// Bağlam için birim görünümü.
pub struct CtxUnit<'a> {
    pub text: &'a str,
    pub start: usize,
    pub end: usize,
    /// Birimin içinde bulunduğu öbeğin sonu (nedensel kapanma baytı).
    pub chunk_end: usize,
    pub ua: &'a mut UnitAnalysis,
}

fn has(c: &Cand, m: u8) -> bool {
    c.morph_ids().any(|x| x == m)
}
fn last(c: &Cand) -> Option<u8> {
    c.morph_ids().last()
}
fn person_of(m: u8) -> Option<u8> {
    Some(match m {
        P1SG | AGR1SG_A | AGR1SG_B | NEG_AOR1SG => 1,
        P2SG | AGR2SG_A | AGR2SG_B => 2,
        P3SG | CMPD => 3,
        P1PL | AGR1PL_A | AGR1PL_B | OPT1PL => 4,
        P2PL | AGR2PL_A | AGR2PL_B => 5,
        P3PL | AGR3PL => 6,
        _ => return None,
    })
}
fn is_poss(m: u8) -> bool {
    matches!(m, P1SG | P2SG | P3SG | P1PL | P2PL | P3PL)
}
fn pronoun_person(an: &Analyzer, c: &Cand) -> Option<u8> {
    if c.root_pos != Pos::Pron || c.entry == crate::analyzer::NO_ENTRY {
        return None;
    }
    let r = crate::alphabet::turkish_lowercase(&an.lex.entry(c.entry).lemma);
    let base = match r.as_str() {
        "ben" => 1,
        "sen" => 2,
        "o" => 3,
        "biz" => 4,
        "siz" => 5,
        "onlar" => 6,
        _ => return None,
    };
    Some(if base == 3 && has(c, PL) { 6 } else { base })
}
fn nominative_pronoun(an: &Analyzer, c: &Cand) -> Option<u8> {
    let p = pronoun_person(an, c)?;
    if c.morph_ids().all(|m| m == PL) {
        Some(p)
    } else {
        None
    }
}
fn genitive_person(an: &Analyzer, c: &Cand) -> Option<u8> {
    if last(c) != Some(GEN) {
        return None;
    }
    Some(pronoun_person(an, c).unwrap_or(if has(c, PL) { 6 } else { 3 }))
}
fn possessive_person(c: &Cand) -> Option<u8> {
    c.morph_ids().filter(|&m| is_poss(m) || m == CMPD).find_map(person_of)
}
fn has_p3(c: &Cand) -> bool {
    has(c, P3SG) || has(c, P3PL) || has(c, CMPD) || (c.vflags & VF_COMPOUND != 0 && !c.morph_ids().any(is_poss))
}
fn nominalized_poss(c: &Cand) -> Option<u8> {
    let mut seen = false;
    for m in c.morph_ids() {
        if matches!(m, NMLZ_DIK | PT_FUT | VN_MA | VN_IS | INF_MAK) {
            seen = true;
        } else if seen && is_poss(m) {
            return person_of(m);
        }
    }
    None
}
fn is_agr(m: u8) -> bool {
    matches!(m, AGR1SG_A | AGR2SG_A | AGR1PL_A | AGR2PL_A | AGR3PL | AGR1SG_B | AGR2SG_B | AGR1PL_B | AGR2PL_B)
}
fn agr_person(c: &Cand) -> Option<u8> {
    c.morph_ids().filter(|&m| is_agr(m) || m == NEG_AOR1SG || m == OPT1PL).find_map(person_of)
}
fn is_verb(c: &Cand) -> bool {
    c.final_upos() == "VERB"
}
fn is_imperative(c: &Cand) -> bool {
    is_verb(c)
        && (c.morph_ids().next().is_none()
            || c.morph_ids().all(|m| matches!(m, NEG | PASS | CAUS | REFL | RECIP | ABLE))
            || matches!(last(c), Some(IMP2PL | IMP3SG | IMP3PL)))
}
fn is_participle(c: &Cand) -> bool {
    c.morph_ids().any(|m| matches!(m, PT_FUT | PT_AN | PT_MIS | NMLZ_DIK | PT_AOR)) && !c.morph_ids().any(|m| matches!(m, ACC | DAT | LOC | ABL | GEN | INS))
}
fn is_nominal(c: &Cand) -> bool {
    matches!(c.final_upos(), "NOUN" | "PROPN" | "ADJ" | "NUM" | "PRON") && !c.morph_ids().any(is_agr)
}
fn is_bare_noun(c: &Cand) -> bool {
    matches!(c.root_pos, Pos::Noun | Pos::Proper) && c.morph_ids().all(|m| matches!(m, PL | P3SG | CMPD))
}
fn is_bare_adj(c: &Cand) -> bool {
    c.root_pos == Pos::Adj && c.morph_ids().next().is_none()
}
fn is_numeral(c: &Cand) -> bool {
    (c.root_pos == Pos::Num || c.final_upos() == "NUM") && c.morph_ids().next().is_none()
}
fn is_pred_nominal(c: &Cand) -> bool {
    c.morph_ids().any(|m| is_agr(m) || matches!(m, COP_PAST | COP_EVID | COP_COND | COP_KEN | COP_DIR))
}

/// Birimleri bağlamla yeniden sıralar (yalnız `chosen` değişir).
pub fn rerank(an: &Analyzer, text: &str, units: &mut [CtxUnit<'_>], ctx: Context, w: &Weights) {
    let n = units.len();
    if ctx == Context::Stable || n == 0 {
        return;
    }
    // yalnız sözcük birimleri (v1: Word/Number ve kesmeli biçimleri) bağlamdadır
    let lex: Vec<usize> = (0..n).filter(|&i| units[i].ua.kind.is_lexical()).collect();
    let m = lex.len();
    let mut gap_before = vec![Gap::Edge; m];
    let mut gap_after = vec![Gap::Edge; m];
    for k in 0..m {
        let i = lex[k];
        if k > 0 {
            gap_before[k] = classify_gap(text, units[lex[k - 1]].end, units[i].start);
        }
        gap_after[k] = match ctx {
            Context::Document => {
                if k + 1 < m {
                    classify_gap(text, units[i].end, units[lex[k + 1]].start)
                } else {
                    let g = classify_gap(text, units[i].end, text.len());
                    if g == Gap::None {
                        Gap::Edge
                    } else {
                        g
                    }
                }
            }
            // nedensel: yalnız öbek içindeki (kapanışta gözlenmiş) noktalama
            _ => classify_gap(text, units[i].end, units[i].chunk_end),
        };
    }
    let agent_in_sentence = |k: usize, units: &[CtxUnit<'_>]| -> bool {
        let mut j = k;
        while j > 0 && !matches!(gap_before[j], Gap::SentEnd | Gap::Excl | Gap::Edge) {
            j -= 1;
        }
        let mut q = j;
        while q < m {
            if q != k {
                if let Some(b) = units[lex[q]].ua.cands.first() {
                    let ids: Vec<u8> = b.morph_ids().collect();
                    if ids.ends_with(&[P3SG, EQU]) {
                        return true;
                    }
                }
            }
            if q > k && matches!(gap_after[q], Gap::SentEnd | Gap::Excl | Gap::Edge) {
                break;
            }
            q += 1;
        }
        false
    };
    for k in 0..m {
        let i = lex[k];
        if units[i].ua.cands.len() < 2 {
            continue;
        }
        let sent_initial = matches!(gap_before[k], Gap::SentEnd | Gap::Excl | Gap::Edge);
        let left: Option<Cand> = if k > 0 && gap_before[k] == Gap::None { units[lex[k - 1]].ua.best().cloned() } else { None };
        let left_text: &str = if k > 0 { units[lex[k - 1]].text } else { "" };
        let mut pron: Option<u8> = None;
        {
            let mut j = k;
            let mut steps = 0;
            while j > 0 && steps < 4 && !matches!(gap_before[j], Gap::Clause | Gap::SentEnd | Gap::Excl | Gap::Edge) {
                j -= 1;
                steps += 1;
                if let Some(a) = units[lex[j]].ua.best() {
                    if let Some(p) = nominative_pronoun(an, a) {
                        pron = Some(p);
                        break;
                    }
                }
            }
        }
        let right: Option<Cand> = if ctx == Context::Document && k + 1 < m && gap_after[k] == Gap::None { units[lex[k + 1]].ua.cands.first().cloned() } else { None };
        let right_p3 = right.is_some() && {
            let rc = &units[lex[k + 1]].ua.cands;
            let b = rc[0].cost;
            rc.iter().take_while(|c| c.cost <= b + 60).any(has_p3)
        };
        let ends = matches!(gap_after[k], Gap::SentEnd | Gap::Excl | Gap::Edge) && (ctx == Context::Document || gap_after[k] != Gap::Edge);
        let excl = gap_after[k] == Gap::Excl;
        let agent = ctx == Context::Document && agent_in_sentence(k, units);
        let capitalized = units[i].text.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
        let lower_left = crate::alphabet::turkish_lowercase(left_text);

        let mut best_k = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (ci, a) in units[i].ua.cands.iter().enumerate() {
            let mut s = -(a.cost as f32);
            if let Some(p) = pron {
                if let Some(q) = agr_person(a).or_else(|| nominalized_poss(a)) {
                    if q == p {
                        s += w.pron_agree;
                    } else if q != 3 && q != 6 {
                        s += w.pron_disagree;
                    }
                }
            }
            if let Some(l) = &left {
                if let Some(gp) = genitive_person(an, l) {
                    match possessive_person(a) {
                        Some(q) if q == gp || (gp == 6 && q == 3) => s += w.gen_poss,
                        _ => {
                            if has(a, ACC) {
                                s += w.gen_acc;
                            }
                        }
                    }
                }
                if is_numeral(l) && is_nominal(a) {
                    s += w.num_noun;
                }
                if is_bare_adj(l) && is_nominal(a) {
                    s += w.adj_noun;
                }
                if lower_left == "bir" {
                    if a.final_upos() == "NOUN" && !a.morph_ids().any(is_agr) {
                        s += w.bir_noun;
                    }
                    if is_verb(a) {
                        s += w.bir_finite;
                    }
                }
            }
            if ends {
                if is_verb(a) {
                    s += w.finite_end;
                }
                if is_pred_nominal(a) && a.root_pos != Pos::Verb {
                    s += w.pred_end;
                }
            }
            if excl && is_imperative(a) {
                s += w.excl_imperative;
            }
            if let Some(r) = &right {
                let r_nominal = is_bare_noun(r) || (is_nominal(r) && r.root_pos != Pos::Verb);
                if r_nominal && is_participle(a) {
                    s += w.participle_next_noun;
                }
                if r_nominal && is_bare_noun(r) && is_verb(a) && !is_participle(a) {
                    s += w.finite_before_noun;
                }
                if last(a) == Some(GEN) {
                    s += if right_p3 { w.gen_next_p3 } else { w.gen_next_not_p3 };
                }
                if last(a) == Some(VN_MA) && right_p3 {
                    s += w.vn_next_p3;
                }
            }
            if agent && has(a, PASS) {
                s += w.pass_agent;
            }
            if capitalized {
                if !sent_initial && a.root_pos == Pos::Proper {
                    s += w.proper_mid;
                }
                if sent_initial && a.root_pos != Pos::Proper {
                    s += w.common_initial;
                }
                if sent_initial && a.root_pos == Pos::Proper && a.cost < 100 {
                    s += w.proper_initial;
                }
            }
            if s > best_s {
                best_s = s;
                best_k = ci;
            }
        }
        units[i].ua.chosen = best_k as u16;
    }
    let _ = UnitKind::Word;
}
