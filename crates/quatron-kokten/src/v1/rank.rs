//! Bağlamlı aday sıralama.
//!
//! Üç profil vardır:
//!
//! * [`Profile::Stable`] — bağlam kullanılmaz; aynı sözcük her zaman aynı
//!   çözümü alır. Dil modeli eğitimi için en tutarlı, önbelleğe en uygun ve
//!   GPU yoluyla birebir aynı profildir.
//! * [`Profile::Causal`] — yalnız **sol** bağlam (önceki sözcükler). Plan
//!   04'teki "üretici dil modeli profili": karar sağdaki metne dayanmaz,
//!   eğitim ve üretimde aynı sonucu verir.
//! * [`Profile::Document`] — tüm cümle; belgeleme/arama profili.
//!
//! Puan = −maliyet + Σ ağırlık·özellik. Ağırlıklar JSON ile değiştirilebilir;
//! `python/kokten/train_ranker.py` bunları etiketli veriden öğrenir.

use super::analyzer::{Analysis, UnitAnalysis};
use crate::pretok::{SegKind, Segment};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default, Hash)]
pub enum Profile {
    /// Bağlamsız, kararlı.
    #[default]
    Stable,
    /// Yalnız sol bağlam (üretici dil modeli).
    Causal,
    /// Tüm cümle (belgeleme/arama).
    Document,
}

impl Profile {
    pub fn parse(s: &str) -> Option<Profile> {
        match s.to_ascii_lowercase().as_str() {
            "stable" | "kararlı" | "kararli" | "none" => Some(Profile::Stable),
            "causal" | "uretici" | "üretici" | "lm" => Some(Profile::Causal),
            "document" | "belge" | "full" => Some(Profile::Document),
            _ => None,
        }
    }
}

/// Özellik ağırlıkları (maliyet birimi: 100 = 1 nat).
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

/// İki birim arasındaki ayırıcı türü.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gap {
    /// Yalnız boşluk.
    None,
    /// Virgül, noktalı virgül, iki nokta, tire.
    Clause,
    /// Nokta, soru, üç nokta, satır sonu.
    SentEnd,
    /// Ünlem.
    Excl,
    /// Metin sonu/başı.
    Edge,
}

fn classify_gap(text: &str, segs: &[Segment], a: usize, b: usize) -> Gap {
    // [a, b) bayt aralığındaki bölütler
    let mut g = Gap::None;
    for s in segs {
        if (s.start as usize) < a {
            continue;
        }
        if (s.start as usize) >= b {
            break;
        }
        match s.kind {
            SegKind::Punct => {
                let t = s.text(text);
                if t.contains('!') {
                    return Gap::Excl;
                }
                if t.contains('.') || t.contains('?') || t.contains('…') {
                    g = Gap::SentEnd;
                } else if g == Gap::None {
                    g = Gap::Clause;
                }
            }
            SegKind::Whitespace
                if s.text(text).contains('\n') => {
                    g = Gap::SentEnd;
                }
            _ => {}
        }
    }
    g
}

// ---------- aday özellik yardımcıları ----------

fn has(a: &Analysis, m: &str) -> bool {
    a.morphs.contains(&m)
}

fn last(a: &Analysis) -> Option<&'static str> {
    a.morphs.last().copied()
}

fn is_pronoun_root(a: &Analysis) -> bool {
    a.root_pos == "adıl"
}

/// Kişi kodu: 1..6 (1sg 2sg 3sg 1pl 2pl 3pl).
fn person_of_morph(m: &str) -> Option<u8> {
    Some(match m {
        "P1SG" | "AGR1SG_A" | "AGR1SG_B" | "NEG_AOR1SG" => 1,
        "P2SG" | "AGR2SG_A" | "AGR2SG_B" => 2,
        "P3SG" | "CMPD" => 3,
        "P1PL" | "AGR1PL_A" | "AGR1PL_B" | "OPT1PL" => 4,
        "P2PL" | "AGR2PL_A" | "AGR2PL_B" => 5,
        "P3PL" | "AGR3PL" => 6,
        _ => return None,
    })
}

fn pronoun_person(a: &Analysis) -> Option<u8> {
    if !is_pronoun_root(a) {
        return None;
    }
    let r = crate::alphabet::turkish_lowercase(&a.root);
    let base = match r.as_str() {
        "ben" => 1,
        "sen" => 2,
        "o" => 3,
        "biz" => 4,
        "siz" => 5,
        "onlar" => 6,
        _ => return None,
    };
    Some(if base == 3 && has(a, "PL") { 6 } else { base })
}

/// Yalın kişi zamiri (özne adayı).
fn nominative_pronoun(a: &Analysis) -> Option<u8> {
    let p = pronoun_person(a)?;
    if a.morphs.iter().all(|m| *m == "PL") {
        Some(p)
    } else {
        None
    }
}

/// Tamlayan durumundaki sözcüğün kişisi.
fn genitive_person(a: &Analysis) -> Option<u8> {
    if last(a) != Some("GEN") {
        return None;
    }
    Some(pronoun_person(a).unwrap_or(if has(a, "PL") { 6 } else { 3 }))
}

fn possessive_person(a: &Analysis) -> Option<u8> {
    a.morphs.iter().filter(|m| m.starts_with('P') && m.len() == 4 || **m == "CMPD").find_map(|m| person_of_morph(m))
}

fn has_p3(a: &Analysis) -> bool {
    has(a, "P3SG")
        || has(a, "P3PL")
        || has(a, "CMPD")
        || (a.flags & crate::lexicon::VF_COMPOUND != 0 && !a.morphs.iter().any(|m| m.starts_with('P') && m.len() == 4))
}

fn is_nominalized_poss(a: &Analysis) -> Option<u8> {
    let mut seen_nmlz = false;
    for m in &a.morphs {
        if matches!(*m, "NMLZ_DIK" | "PT_FUT" | "VN_MA" | "VN_IS" | "INF_MAK") {
            seen_nmlz = true;
        } else if seen_nmlz {
            if let Some(p) = person_of_morph(m) {
                if m.starts_with('P') {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn agr_person(a: &Analysis) -> Option<u8> {
    a.morphs.iter().filter(|m| m.starts_with("AGR") || **m == "NEG_AOR1SG" || **m == "OPT1PL").find_map(|m| person_of_morph(m))
}

fn is_finite_verb(a: &Analysis) -> bool {
    if a.upos != "VERB" {
        return false;
    }
    true
}

fn is_imperative(a: &Analysis) -> bool {
    a.upos == "VERB"
        && (a.morphs.is_empty()
            || a.morphs.iter().all(|m| matches!(*m, "NEG" | "PASS" | "CAUS" | "REFL" | "RECIP" | "ABLE"))
            || matches!(last(a), Some("IMP2PL" | "IMP3SG" | "IMP3PL")))
}

fn is_participle(a: &Analysis) -> bool {
    a.morphs.iter().any(|m| matches!(*m, "PT_FUT" | "PT_AN" | "PT_MIS" | "NMLZ_DIK" | "PT_AOR"))
        && !a.morphs.iter().any(|m| matches!(*m, "ACC" | "DAT" | "LOC" | "ABL" | "GEN" | "INS"))
}

fn is_nominal(a: &Analysis) -> bool {
    matches!(a.upos, "NOUN" | "PROPN" | "ADJ" | "NUM" | "PRON") && !a.morphs.iter().any(|m| m.starts_with("AGR"))
}

fn is_bare_noun(a: &Analysis) -> bool {
    matches!(a.root_pos, "ad" | "özel_ad") && a.morphs.iter().all(|m| matches!(*m, "PL" | "P3SG" | "CMPD"))
}

fn is_bare_adj(a: &Analysis) -> bool {
    a.root_pos == "sıfat" && a.morphs.is_empty()
}

fn is_numeral(a: &Analysis) -> bool {
    (a.root_pos == "sayı" || a.upos == "NUM") && a.morphs.is_empty()
}

fn is_predicate_nominal(a: &Analysis) -> bool {
    a.morphs.iter().any(|m| m.starts_with("AGR") || m.starts_with("COP_"))
}

/// Bağlamla yeniden sıralama.
pub fn rerank(text: &str, segs: &[Segment], units: &mut [UnitAnalysis], profile: Profile) {
    rerank_with(text, segs, units, profile, &Weights::default());
}

pub fn rerank_with(text: &str, segs: &[Segment], units: &mut [UnitAnalysis], profile: Profile, w: &Weights) {
    let n = units.len();
    for u in units.iter_mut() {
        u.chosen = 0;
    }
    if profile == Profile::Stable || n == 0 {
        return;
    }
    // ayırıcılar
    let mut gap_before = vec![Gap::Edge; n];
    let mut gap_after = vec![Gap::Edge; n];
    for i in 0..n {
        if i > 0 {
            gap_before[i] = classify_gap(text, segs, units[i - 1].end, units[i].start);
        }
        if i + 1 < n {
            gap_after[i] = classify_gap(text, segs, units[i].end, units[i + 1].start);
        } else {
            let g = classify_gap(text, segs, units[i].end, text.len());
            gap_after[i] = if g == Gap::None { Gap::Edge } else { g };
        }
    }
    // cümlede edilgen eyleyici izi (-ce/-ca + iyelik): "ekibince"
    let agent_in_sentence = |i: usize, units: &[UnitAnalysis]| -> bool {
        let mut j = i;
        while j > 0 && !matches!(gap_before[j], Gap::SentEnd | Gap::Excl | Gap::Edge) {
            j -= 1;
        }
        let mut k = j;
        while k < n {
            if k != i {
                if let Some(b) = units[k].candidates.first() {
                    if b.morphs.ends_with(&["P3SG", "EQU"]) {
                        return true;
                    }
                }
            }
            if k > i && matches!(gap_after[k], Gap::SentEnd | Gap::Excl | Gap::Edge) {
                break;
            }
            k += 1;
        }
        false
    };

    for i in 0..n {
        if units[i].candidates.len() < 2 {
            continue;
        }
        let sent_initial = matches!(gap_before[i], Gap::SentEnd | Gap::Excl | Gap::Edge);
        // sol komşu (seçilmiş)
        let left: Option<&Analysis> = if i > 0 && gap_before[i] == Gap::None { units[i - 1].best() } else { None };
        // sol yan cümledeki yalın zamir (en çok 4 sözcük geri)
        let mut pron: Option<u8> = None;
        {
            let mut j = i;
            let mut steps = 0;
            while j > 0 && steps < 4 && !matches!(gap_before[j], Gap::Clause | Gap::SentEnd | Gap::Excl | Gap::Edge) {
                j -= 1;
                steps += 1;
                if let Some(a) = units[j].best() {
                    if let Some(p) = nominative_pronoun(a) {
                        pron = Some(p);
                        break;
                    }
                }
            }
            if pron.is_none() && i > 0 && steps == 0 {
                // önceki sözcük yan cümleye bitişik değil
            }
        }
        // sağ komşu (bağlamsız en iyi) — yalnız belge profilinde
        let right: Option<&Analysis> =
            if profile == Profile::Document && i + 1 < n && gap_after[i] == Gap::None { units[i + 1].candidates.first() } else { None };
        // sağ komşunun yakın adaylarından biri 3. kişi iyeliği taşıyor mu (kapağı: ACC/P3SG)?
        let right_p3 = right.is_some() && {
            let rc = &units[i + 1].candidates;
            let b = rc[0].cost;
            rc.iter().take_while(|c| c.cost <= b + 60).any(has_p3)
        };
        let ends = matches!(gap_after[i], Gap::SentEnd | Gap::Excl | Gap::Edge);
        let excl = gap_after[i] == Gap::Excl;
        let agent = profile == Profile::Document && agent_in_sentence(i, units);
        let capitalized = units[i].text.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);

        let mut best_k = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (k, a) in units[i].candidates.iter().enumerate() {
            let mut s = -(a.cost as f32);
            // 1) zamir uyumu
            if let Some(p) = pron {
                let q = agr_person(a).or_else(|| is_nominalized_poss(a));
                if let Some(q) = q {
                    if q == p {
                        s += w.pron_agree;
                    } else if q != 3 && q != 6 {
                        s += w.pron_disagree;
                    }
                }
            }
            // 2) tamlayan → iyelik
            if let Some(l) = left {
                if let Some(gp) = genitive_person(l) {
                    match possessive_person(a) {
                        Some(q) if q == gp || (gp == 6 && q == 3) => s += w.gen_poss,
                        _ => {
                            if has(a, "ACC") {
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
                if crate::alphabet::turkish_lowercase(&l.word) == "bir" {
                    if a.upos == "NOUN" && a.morphs.iter().all(|m| !m.starts_with("AGR")) {
                        s += w.bir_noun;
                    }
                    if is_finite_verb(a) {
                        s += w.bir_finite;
                    }
                }
            }
            // 3) cümle sonu
            if ends {
                if is_finite_verb(a) {
                    s += w.finite_end;
                }
                if is_predicate_nominal(a) && a.root_pos != "fiil" {
                    s += w.pred_end;
                }
            }
            if excl && is_imperative(a) {
                s += w.excl_imperative;
            }
            // 4) sağ bağlam
            if let Some(r) = right {
                let r_nominal = is_bare_noun(r) || (is_nominal(r) && r.root_pos != "fiil");
                if r_nominal && is_participle(a) {
                    s += w.participle_next_noun;
                }
                if r_nominal && is_bare_noun(r) && is_finite_verb(a) && !is_participle(a) {
                    s += w.finite_before_noun;
                }
                if last(a) == Some("GEN") {
                    if right_p3 {
                        s += w.gen_next_p3;
                    } else {
                        s += w.gen_next_not_p3;
                    }
                }
                if last(a) == Some("VN_MA") && right_p3 {
                    s += w.vn_next_p3;
                }
            }
            if agent && has(a, "PASS") {
                s += w.pass_agent;
            }
            if capitalized {
                if !sent_initial && a.root_pos == "özel_ad" {
                    s += w.proper_mid;
                }
                if sent_initial && a.root_pos != "özel_ad" {
                    s += w.common_initial;
                }
                // cümle başı büyük harf özel ad kanıtı değildir
                if sent_initial && a.root_pos == "özel_ad" && a.cost < 100 {
                    s += w.proper_initial;
                }
            }
            if s > best_s {
                best_s = s;
                best_k = k;
            }
        }
        units[i].chosen = best_k;
    }
}
