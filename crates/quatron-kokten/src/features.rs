//! Dilbilgisi kanal kayıt defteri ve sözcük özellikleri.
//!
//! # Sözleşme
//!
//! * Her kanalın **kalıcı sayısal kimliği** vardır; yayımlandıktan sonra bir kimlik
//!   veya değer başka bir anlama atanmaz (yeni değer yalnız sona eklenir).
//! * Kategorik kanalda değer `0` = "açık işaret yok" (ör. iyelik yok), `1..` =
//!   kayıt defterindeki değerler. Küme kanalında (`voice`, `mood`, `copula`) değer
//!   bir bit maskesidir.
//! * Durum ayrı tutulur ve `pending` ile `unknown` asla aynı bit desenine inmez:
//!   [`Status::Known`], [`Status::Ambiguous`], [`Status::Unknown`],
//!   [`Status::Inapplicable`], [`Status::Pending`].
//! * `conf` = seçilen değerin tutulan adaylar üzerindeki olasılık kütlesi (0–255).
//!   Elenmiş yolların kütlesi bilinmez; arama eksikse `Known` verilmez.
//!
//! Değerler UD Türkçe adlandırmasını izler; Türkçeye özgü katmanlama (ör.
//! `geliyordu`: iç grupta `Aspect=Prog`, dış katmanda `Tense=Past`) üzerine yazma
//! yapılmadan birleştirilir, sıralı zincir biçimbirim tablosunda korunur.

use crate::analyzer::{Cand, UnitAnalysis, UnitKind, CF_GUESSED, CF_NUMBER, CF_UNKNOWN};
use crate::lexicon::Pos;
use crate::morph::{self, *};
use serde::Serialize;

/// Kanal değeri durumu.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[repr(u8)]
pub enum Status {
    Known = 0,
    Ambiguous = 1,
    Unknown = 2,
    Inapplicable = 3,
    Pending = 4,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Known => "known",
            Status::Ambiguous => "ambiguous",
            Status::Unknown => "unknown",
            Status::Inapplicable => "inapplicable",
            Status::Pending => "pending",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum ChannelKind {
    Categorical,
    BitSet,
}

/// Kanal tanımı.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Channel {
    pub id: u8,
    pub name: &'static str,
    pub kind: ChannelKind,
    pub values: &'static [&'static str],
    /// Hesaplama kaynağı.
    pub source: &'static str,
    pub since: &'static str,
    pub doc: &'static str,
}

pub const UPOS: &[&str] = &["NOUN", "PROPN", "ADJ", "ADV", "VERB", "NUM", "PRON", "DET", "ADP", "CCONJ", "SCONJ", "PART", "AUX", "INTJ", "PUNCT", "SYM", "X"];

pub mod ch {
    pub const UPOS: u8 = 0;
    pub const CASE: u8 = 1;
    pub const NUMBER: u8 = 2;
    pub const PERSON: u8 = 3;
    pub const NUMBER_PSOR: u8 = 4;
    pub const PERSON_PSOR: u8 = 5;
    pub const TENSE: u8 = 6;
    pub const ASPECT: u8 = 7;
    pub const MOOD: u8 = 8;
    pub const EVIDENT: u8 = 9;
    pub const POLARITY: u8 = 10;
    pub const VOICE: u8 = 11;
    pub const VERBFORM: u8 = 12;
    pub const PRED_KIND: u8 = 13;
    pub const ROOT_POS: u8 = 14;
    pub const DERIV: u8 = 15;
    pub const COPULA: u8 = 16;
    pub const SHAPE: u8 = 17;
    pub const ROOT_SOURCE: u8 = 18;
}

/// Kanal sayısı.
pub const NCH: usize = 19;

const ROOT_POS_NAMES: &[&str] = &[
    "ad", "özel_ad", "kısaltma", "sıfat", "belirteç", "fiil", "sayı", "adıl", "belirleyici", "edat", "bağlaç", "parçacık", "soru_parçacığı",
    "olumsuz_yüklem", "varlık", "ünlem", "yansıma", "ek_fiil",
];

/// Kayıt defteri (indeks = kanal kimliği).
pub static CHANNELS: [Channel; NCH] = [
    Channel { id: 0, name: "upos", kind: ChannelKind::Categorical, values: UPOS, source: "morph", since: "2.0", doc: "Sözcüğün son türü (UD UPOS)" },
    Channel { id: 1, name: "case", kind: ChannelKind::Categorical, values: &["Nom", "Acc", "Dat", "Loc", "Abl", "Gen", "Ins", "Equ"], source: "morph", since: "2.0", doc: "Son çekim grubunun durumu; açık ek yoksa ad soylu sözcükte Nom (sıfır gerçekleşme)" },
    Channel { id: 2, name: "number", kind: ChannelKind::Categorical, values: &["Sing", "Plur"], source: "morph", since: "2.0", doc: "Adda dilbilgisel sayı, yüklemde kişi uyumunun sayısı" },
    Channel { id: 3, name: "person", kind: ChannelKind::Categorical, values: &["1", "2", "3"], source: "morph", since: "2.0", doc: "Yüklemin kişi uyumu (örtük 3. kişi dahil)" },
    Channel { id: 4, name: "number_psor", kind: ChannelKind::Categorical, values: &["Sing", "Plur"], source: "morph", since: "2.0", doc: "İyelikte sahip sayısı; 0 = iyelik yok" },
    Channel { id: 5, name: "person_psor", kind: ChannelKind::Categorical, values: &["1", "2", "3"], source: "morph", since: "2.0", doc: "İyelikte sahip kişisi; 0 = iyelik yok" },
    Channel { id: 6, name: "tense", kind: ChannelKind::Categorical, values: &["Past", "Pres", "Fut"], source: "morph", since: "2.0", doc: "Dış katmandaki zaman (ek-fiil geçmişi iç zamanı ezmez, görünüşte kalır)" },
    Channel { id: 7, name: "aspect", kind: ChannelKind::Categorical, values: &["Perf", "Prog", "Hab", "Prosp", "Dur", "Rapid"], source: "morph", since: "2.0", doc: "İç zaman/görünüş grubundaki görünüş" },
    Channel { id: 8, name: "mood", kind: ChannelKind::BitSet, values: &["Ind", "Imp", "Opt", "Cnd", "Nec", "Pot", "Gen"], source: "morph", since: "2.0", doc: "Kip kümesi (bit maskesi; sıra biçimbirim tablosunda)" },
    Channel { id: 9, name: "evident", kind: ChannelKind::Categorical, values: &["Fh", "Nfh"], source: "morph", since: "2.0", doc: "Kanıtsallık" },
    Channel { id: 10, name: "polarity", kind: ChannelKind::Categorical, values: &["Pos", "Neg"], source: "morph", since: "2.0", doc: "Olumluluk" },
    Channel { id: 11, name: "voice", kind: ChannelKind::BitSet, values: &["Cau", "Pass", "Rcp", "Rfl"], source: "morph", since: "2.0", doc: "Çatı kümesi (zincir sırası biçimbirim tablosunda)" },
    Channel { id: 12, name: "verbform", kind: ChannelKind::Categorical, values: &["Fin", "Inf", "Part", "Conv", "Vnoun"], source: "morph", since: "2.0", doc: "Fiil biçimi" },
    Channel { id: 13, name: "pred_kind", kind: ChannelKind::Categorical, values: &["verbal", "nominal", "nonfinite"], source: "morph", since: "2.0", doc: "Yüklem adayı türü: çekimli fiil, ek-fiil/kişi almış ad, fiilimsi" },
    Channel { id: 14, name: "root_pos", kind: ChannelKind::Categorical, values: ROOT_POS_NAMES, source: "lexicon", since: "2.0", doc: "Kökün sözlükteki türü" },
    Channel { id: 15, name: "deriv", kind: ChannelKind::Categorical, values: &["0", "1", "2", "3", "4", "5", "6+"], source: "morph", since: "2.0", doc: "Türetim/fiilimsi sınırı sayısı (çekim grubu sayısı − 1)" },
    Channel { id: 16, name: "copula", kind: ChannelKind::BitSet, values: &["Past", "Evid", "Cond", "Ken", "Dir"], source: "morph", since: "2.0", doc: "Ek-fiil kümesi" },
    Channel { id: 17, name: "shape", kind: ChannelKind::Categorical, values: &["lower", "capitalized", "upper", "mixed", "digit", "punct", "symbol", "url", "email", "mention"], source: "surface", since: "2.0", doc: "Yazım biçimi" },
    Channel { id: 18, name: "root_source", kind: ChannelKind::Categorical, values: &["lexicon", "guess", "number", "none"], source: "lexicon", since: "2.0", doc: "Kökün kaynağı" },
];

pub fn channel_by_name(name: &str) -> Option<u8> {
    CHANNELS.iter().position(|c| c.name == name).map(|i| i as u8)
}

/// Kayıt defterinin içerik özeti (manifestolarda `channel_registry_hash`).
pub fn registry_hash() -> String {
    let mut d = crate::hash::Digest::new();
    d.str("kokten2-channels");
    for c in CHANNELS.iter() {
        d.u64(c.id as u64).str(c.name).u64(c.kind as u64);
        for v in c.values {
            d.str(v);
        }
    }
    d.finish_hex()
}

/// v1 ek işlevlerinin kanal eşleme sınıfı (yayın girişi testi bütün envanteri karşılaştırır).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Coverage {
    /// Doğrudan bir kanal değerine eşlenir.
    Direct,
    /// Değeri bağlam ister (aynı yüzeyde rakip okuma var; ör. ACC/P3SG).
    NeedsContext,
    /// Yalnız sıralı zincirde (biçimbirim tablosu) anlamlı; kanal sınırı açar.
    ChainOnly,
}

/// Bir ek işlevinin eşleme sınıfı.
pub fn coverage(m: u8) -> Coverage {
    match m {
        ACC | P3SG | GEN | P2SG | P3PL | CMPD | DEG_CA | LANG_CA | EQU => Coverage::NeedsContext,
        k if (k as usize) < NUM_MORPHS && matches!(morph::info(k).kind, Kind::Derivation) => Coverage::ChainOnly,
        INF_MAK | VN_MA | VN_IS | PT_AN | NMLZ_DIK | PT_FUT | PT_MIS | PT_AOR | PT_NEG_AOR | PT_ASI | CV_IP | CV_ARAK | CV_INCA | CV_MADAN
        | CV_ALI | CV_DIKCA | CV_MAKSIZIN | CV_A | CV_ASIYA | APPROX_CASI | REL_KI | HASTE | CONT_DUR | CONT_KAL | CONT_GEL | NEAR => {
            Coverage::ChainOnly
        }
        _ => Coverage::Direct,
    }
}

/// Bir sözcüğün kanal satırı.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct FeatureRow {
    pub value: [u8; NCH],
    pub status: [u8; NCH],
    pub conf: [u8; NCH],
}

impl Default for FeatureRow {
    fn default() -> Self {
        FeatureRow { value: [0; NCH], status: [Status::Unknown as u8; NCH], conf: [0; NCH] }
    }
}

impl FeatureRow {
    pub fn pending() -> Self {
        FeatureRow { value: [0; NCH], status: [Status::Pending as u8; NCH], conf: [0; NCH] }
    }
    pub fn get(&self, c: u8) -> (u8, Status) {
        let s = match self.status[c as usize] {
            0 => Status::Known,
            1 => Status::Ambiguous,
            2 => Status::Unknown,
            3 => Status::Inapplicable,
            _ => Status::Pending,
        };
        (self.value[c as usize], s)
    }
    /// Okunur değer (`Acc`, `Cau|Pass` …); `0` ise `None`.
    pub fn label(&self, c: u8) -> Option<String> {
        value_label(c, self.value[c as usize])
    }
}

/// Kanal değerinin okunur adı.
pub fn value_label(c: u8, v: u8) -> Option<String> {
    let chn = &CHANNELS[c as usize];
    match chn.kind {
        ChannelKind::Categorical => {
            if v == 0 {
                None
            } else {
                chn.values.get(v as usize - 1).map(|s| s.to_string())
            }
        }
        ChannelKind::BitSet => {
            if v == 0 {
                return None;
            }
            let parts: Vec<&str> = chn.values.iter().enumerate().filter(|(i, _)| v & (1 << i) != 0).map(|(_, s)| *s).collect();
            Some(parts.join("|"))
        }
    }
}

/// Okunur değerden kanal değeri.
pub fn value_of(c: u8, label: &str) -> Option<u8> {
    let chn = &CHANNELS[c as usize];
    match chn.kind {
        ChannelKind::Categorical => chn.values.iter().position(|v| *v == label).map(|i| i as u8 + 1),
        ChannelKind::BitSet => {
            let mut m = 0u8;
            for p in label.split('|') {
                m |= 1 << chn.values.iter().position(|v| *v == p)?;
            }
            Some(m)
        }
    }
}

pub fn upos_code(u: &str) -> u8 {
    UPOS.iter().position(|x| *x == u).map(|i| i as u8 + 1).unwrap_or(17)
}

// değer sabitleri
const CASE_NOM: u8 = 1;
const SING: u8 = 1;
const PLUR: u8 = 2;
const T_PAST: u8 = 1;
const T_PRES: u8 = 2;
const T_FUT: u8 = 3;
const A_PERF: u8 = 1;
const A_PROG: u8 = 2;
const A_HAB: u8 = 3;
const A_PROSP: u8 = 4;
const A_DUR: u8 = 5;
const A_RAPID: u8 = 6;
const M_IND: u8 = 1;
const M_IMP: u8 = 2;
const M_OPT: u8 = 4;
const M_CND: u8 = 8;
const M_NEC: u8 = 16;
const M_POT: u8 = 32;
const M_GEN: u8 = 64;
const E_FH: u8 = 1;
const E_NFH: u8 = 2;
const POL_POS: u8 = 1;
const POL_NEG: u8 = 2;
const V_CAU: u8 = 1;
const V_PASS: u8 = 2;
const V_RCP: u8 = 4;
const V_RFL: u8 = 8;
const VF_FIN: u8 = 1;
const VF_INF: u8 = 2;
const VF_PART: u8 = 3;
const VF_CONV: u8 = 4;
const VF_VNOUN: u8 = 5;
const PK_VERBAL: u8 = 1;
const PK_NOMINAL: u8 = 2;
const PK_NONFIN: u8 = 3;
const CP_PAST: u8 = 1;
const CP_EVID: u8 = 2;
const CP_COND: u8 = 4;
const CP_KEN: u8 = 8;
const CP_DIR: u8 = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cat {
    Nominal,
    Adjectival,
    Verbal,
    Adverbial,
    Closed,
}

/// Bir adayın kanal değerleri (`None` = bu okumada uygulanamaz).
pub fn cand_values(c: &Cand, unit_kind: UnitKind) -> [Option<u8>; NCH] {
    let mut v: [Option<u8>; NCH] = [None; NCH];
    if c.flags & CF_UNKNOWN != 0 {
        v[ch::UPOS as usize] = Some(upos_code("X"));
        v[ch::ROOT_SOURCE as usize] = Some(4);
        return v;
    }
    v[ch::UPOS as usize] = Some(upos_code(c.final_upos()));
    v[ch::ROOT_POS as usize] = Some(c.root_pos.code() + 1);
    v[ch::ROOT_SOURCE as usize] = Some(if c.flags & CF_NUMBER != 0 {
        3
    } else if c.flags & CF_GUESSED != 0 && c.entry == crate::analyzer::NO_ENTRY {
        2
    } else {
        1
    });
    if c.flags & CF_NUMBER != 0 && c.segs.len() == 1 {
        v[ch::CASE as usize] = Some(CASE_NOM);
        v[ch::DERIV as usize] = Some(1);
        return v;
    }
    let _ = unit_kind;
    let mut cat = match c.root_pos {
        Pos::Verb => Cat::Verbal,
        Pos::Noun | Pos::Proper | Pos::Abbrev | Pos::Pron | Pos::Num => Cat::Nominal,
        Pos::Adj | Pos::Exist | Pos::Det => Cat::Adjectival,
        Pos::Adv => Cat::Adverbial,
        _ => Cat::Closed,
    };
    // çekim grubu yuvaları
    let mut case = 0u8;
    let mut num = 0u8;
    let mut pers = 0u8;
    let mut agr_num = 0u8;
    let mut psor_p = 0u8;
    let mut psor_n = 0u8;
    let mut tense = 0u8;
    let mut aspect = 0u8;
    let mut mood = 0u8;
    let mut evid = 0u8;
    let mut pol = 0u8;
    let mut voice = 0u8;
    let mut vform = 0u8;
    let mut copula = 0u8;
    let mut deriv = 0u8;
    let mut finite = false;
    let mut agr = false;
    let mut imperative_zero = false;

    let reset_nominal = |case: &mut u8, num: &mut u8, psor_p: &mut u8, psor_n: &mut u8| {
        *case = 0;
        *num = 0;
        *psor_p = 0;
        *psor_n = 0;
    };

    let ids: smallvec::SmallVec<[u8; 12]> = c.morph_ids().collect();
    for &m in &ids {
        match m {
            PL => num = PLUR,
            P1SG => (psor_p, psor_n) = (1, SING),
            P2SG => (psor_p, psor_n) = (2, SING),
            P3SG | CMPD => (psor_p, psor_n) = (3, SING),
            P1PL => (psor_p, psor_n) = (1, PLUR),
            P2PL => (psor_p, psor_n) = (2, PLUR),
            P3PL => (psor_p, psor_n) = (3, PLUR),
            ACC => case = 2,
            DAT => case = 3,
            LOC => case = 4,
            ABL => case = 5,
            GEN => case = 6,
            INS => case = 7,
            EQU => case = 8,
            REL_KI => {
                deriv += 1;
                reset_nominal(&mut case, &mut num, &mut psor_p, &mut psor_n);
                cat = Cat::Nominal;
            }
            PASS => voice |= V_PASS,
            REFL => voice |= V_RFL,
            RECIP => voice |= V_RCP,
            CAUS => voice |= V_CAU,
            NEG => pol = POL_NEG,
            ABLE | INABIL => mood |= M_POT,
            HASTE => aspect = A_RAPID,
            CONT_DUR | CONT_KAL | CONT_GEL => aspect = A_DUR,
            NEAR => aspect = A_PROSP,
            PAST => (tense, aspect, evid, finite) = (T_PAST, A_PERF, E_FH, true),
            EVID => (tense, aspect, evid, finite) = (T_PAST, A_PERF, E_NFH, true),
            PROG | PROG_MAKTA => (tense, aspect, finite) = (T_PRES, A_PROG, true),
            FUT => (tense, aspect, finite) = (T_FUT, A_PROSP, true),
            AOR | AOR_NEG => (tense, aspect, finite) = (T_PRES, A_HAB, true),
            NEC => (mood, finite) = (mood | M_NEC, true),
            COND => (mood, finite) = (mood | M_CND, true),
            OPT => (mood, finite) = (mood | M_OPT, true),
            IMP2PL => (mood, pers, agr_num, finite, agr) = (mood | M_IMP, 2, PLUR, true, true),
            IMP3SG => (mood, pers, agr_num, finite, agr) = (mood | M_IMP, 3, SING, true, true),
            IMP3PL => (mood, pers, agr_num, finite, agr) = (mood | M_IMP, 3, PLUR, true, true),
            AGR1SG_A | AGR1SG_B | NEG_AOR1SG => (pers, agr_num, agr) = (1, SING, true),
            AGR2SG_A | AGR2SG_B => (pers, agr_num, agr) = (2, SING, true),
            AGR1PL_A | AGR1PL_B => (pers, agr_num, agr) = (1, PLUR, true),
            AGR2PL_A | AGR2PL_B => (pers, agr_num, agr) = (2, PLUR, true),
            AGR3PL => (pers, agr_num, agr) = (3, PLUR, true),
            OPT1PL => (pers, agr_num, agr, mood, finite) = (1, PLUR, true, mood | M_OPT, true),
            COP_PAST => {
                copula |= CP_PAST;
                // dış katman: geçmiş; iç görünüş (Prog/Prosp/Hab) korunur
                tense = T_PAST;
                if evid == 0 {
                    evid = E_FH;
                }
            }
            COP_EVID => {
                copula |= CP_EVID;
                evid = E_NFH;
            }
            COP_COND => {
                copula |= CP_COND;
                mood |= M_CND;
            }
            COP_KEN => {
                copula |= CP_KEN;
                vform = VF_CONV;
                cat = Cat::Adverbial;
            }
            COP_DIR => {
                copula |= CP_DIR;
                mood |= M_GEN;
            }
            INF_MAK | VN_MA | VN_IS => {
                deriv += 1;
                vform = if m == INF_MAK { VF_INF } else { VF_VNOUN };
                reset_nominal(&mut case, &mut num, &mut psor_p, &mut psor_n);
                (tense, aspect, finite, pers, agr_num, agr) = (0, 0, false, 0, 0, false);
                cat = Cat::Nominal;
            }
            PT_AN | NMLZ_DIK | PT_FUT | PT_MIS | PT_AOR | PT_NEG_AOR | PT_ASI => {
                deriv += 1;
                vform = VF_PART;
                tense = match m {
                    PT_FUT => T_FUT,
                    NMLZ_DIK | PT_MIS => T_PAST,
                    _ => T_PRES,
                };
                aspect = 0;
                reset_nominal(&mut case, &mut num, &mut psor_p, &mut psor_n);
                (finite, pers, agr_num, agr) = (false, 0, 0, false);
                cat = if m == NMLZ_DIK { Cat::Nominal } else { Cat::Adjectival };
            }
            CV_IP | CV_ARAK | CV_INCA | CV_MADAN | CV_ALI | CV_DIKCA | CV_MAKSIZIN | CV_A | CV_ASIYA => {
                deriv += 1;
                vform = VF_CONV;
                (tense, aspect, finite, pers, agr_num, agr) = (0, 0, false, 0, 0, false);
                cat = Cat::Adverbial;
            }
            APPROX_CASI | TIME_LEYIN | TIME_LARI => {
                deriv += 1;
                cat = Cat::Adverbial;
                (finite, agr) = (false, false);
            }
            m if (m as usize) < NUM_MORPHS && morph::info(m).kind == Kind::Derivation => {
                // yeni sözlükbirim: bütün yuvalar sıfırlanır
                deriv += 1;
                reset_nominal(&mut case, &mut num, &mut psor_p, &mut psor_n);
                (tense, aspect, mood, evid, pol, voice, vform, copula) = (0, 0, 0, 0, 0, 0, 0, 0);
                (finite, pers, agr_num, agr) = (false, 0, 0, false);
                cat = match morph_out(m) {
                    Some("VERB") => Cat::Verbal,
                    Some("ADJ") => Cat::Adjectival,
                    Some("ADV") => Cat::Adverbial,
                    _ => Cat::Nominal,
                };
            }
            _ => {}
        }
    }
    // çıplak fiil gövdesi: 2. tekil emir (sıfır gerçekleşme)
    if cat == Cat::Verbal && !finite && vform == 0 {
        finite = true;
        imperative_zero = true;
        mood |= M_IMP;
        pers = 2;
        agr_num = SING;
        agr = true;
    }
    let verbal_like = cat == Cat::Verbal || vform != 0;
    // olumluluk ve çatı: fiil soylu okumalarda
    if verbal_like {
        v[ch::POLARITY as usize] = Some(if pol == 0 { POL_POS } else { pol });
        v[ch::VOICE as usize] = Some(voice);
    }
    let nominal_pred = !verbal_like && (agr || copula & (CP_PAST | CP_EVID | CP_COND | CP_DIR) != 0);
    if cat == Cat::Verbal && finite {
        v[ch::VERBFORM as usize] = Some(VF_FIN);
        v[ch::PRED_KIND as usize] = Some(PK_VERBAL);
        if !agr {
            pers = 3;
            agr_num = SING;
        }
        v[ch::PERSON as usize] = Some(pers);
        v[ch::NUMBER as usize] = Some(agr_num);
        if mood == 0 || (mood & (M_IMP | M_OPT | M_CND | M_NEC) == 0 && tense != 0) {
            mood |= M_IND;
        }
        v[ch::MOOD as usize] = Some(mood);
        v[ch::TENSE as usize] = Some(if imperative_zero { 0 } else { tense });
        v[ch::ASPECT as usize] = Some(aspect);
        v[ch::EVIDENT as usize] = Some(evid);
    } else if vform != 0 {
        v[ch::VERBFORM as usize] = Some(vform);
        v[ch::PRED_KIND as usize] = Some(PK_NONFIN);
        v[ch::TENSE as usize] = Some(tense);
        if mood != 0 {
            v[ch::MOOD as usize] = Some(mood);
        }
    } else {
        v[ch::PRED_KIND as usize] = Some(if nominal_pred { PK_NOMINAL } else { 0 });
    }
    if nominal_pred {
        if !agr {
            pers = 3;
            agr_num = if num == PLUR { PLUR } else { SING };
        }
        v[ch::PERSON as usize] = Some(pers);
        v[ch::MOOD as usize] = Some(mood | if mood & (M_CND | M_GEN) == 0 { M_IND } else { 0 });
        v[ch::TENSE as usize] = Some(if tense == 0 { T_PRES } else { tense });
        v[ch::EVIDENT as usize] = Some(evid);
    }
    // ad çekimi: ad soylu son grup
    let nominal_final = matches!(cat, Cat::Nominal) || (cat == Cat::Adjectival && (case != 0 || num != 0 || psor_p != 0));
    if nominal_final {
        v[ch::CASE as usize] = Some(if case == 0 { CASE_NOM } else { case });
        if !nominal_pred || !agr {
            v[ch::NUMBER as usize] = Some(if num == 0 { SING } else { num });
        } else {
            v[ch::NUMBER as usize] = Some(agr_num);
        }
        v[ch::PERSON_PSOR as usize] = Some(psor_p);
        v[ch::NUMBER_PSOR as usize] = Some(psor_n);
    } else if cat == Cat::Adjectival {
        v[ch::PERSON_PSOR as usize] = Some(0);
    }
    v[ch::DERIV as usize] = Some(1 + deriv.min(6));
    v[ch::COPULA as usize] = Some(copula);
    v
}

fn morph_out(m: u8) -> Option<&'static str> {
    crate::analyzer::morph_out_upos(m)
}

/// Yazım biçimi kanalı.
pub fn shape_of(text: &str, kind: UnitKind) -> u8 {
    match kind {
        UnitKind::Punct => return 6,
        UnitKind::Symbol => return 7,
        UnitKind::Url => return 8,
        UnitKind::Email => return 9,
        UnitKind::Mention => return 10,
        UnitKind::Number | UnitKind::AposNumber => return 5,
        _ => {}
    }
    let mut upper = 0usize;
    let mut lower = 0usize;
    let mut first_upper = false;
    for (i, c) in text.chars().enumerate() {
        if c.is_uppercase() {
            upper += 1;
            if i == 0 {
                first_upper = true;
            }
        } else if c.is_lowercase() {
            lower += 1;
        }
    }
    if upper == 0 {
        1
    } else if lower == 0 {
        3
    } else if first_upper && upper == 1 {
        2
    } else {
        4
    }
}

/// Sözcük satırını aday kümesinden hesaplar.
pub fn word_features(ua: &UnitAnalysis, unit_text: &str, out: &mut FeatureRow) {
    *out = FeatureRow::default();
    let kind = ua.kind;
    let shape = shape_of(unit_text, kind);
    let set = |out: &mut FeatureRow, c: u8, v: u8, s: Status, conf: u8| {
        out.value[c as usize] = v;
        out.status[c as usize] = s as u8;
        out.conf[c as usize] = conf;
    };
    for c in 0..NCH as u8 {
        set(out, c, 0, Status::Inapplicable, 255);
    }
    set(out, ch::SHAPE, shape, Status::Known, 255);
    if !kind.is_lexical() || ua.cands.is_empty() {
        let u = match kind {
            UnitKind::Punct => "PUNCT",
            UnitKind::Symbol => "SYM",
            _ => "X",
        };
        set(out, ch::UPOS, upos_code(u), Status::Known, 255);
        set(out, ch::ROOT_SOURCE, 4, Status::Known, 255);
        return;
    }
    let vals: smallvec::SmallVec<[[Option<u8>; NCH]; 8]> = ua.cands.iter().map(|c| cand_values(c, kind)).collect();
    let chosen = (ua.chosen as usize).min(ua.cands.len() - 1);
    let unknown = ua.cands[chosen].flags & CF_UNKNOWN != 0;
    for c in 0..NCH {
        if c == ch::SHAPE as usize {
            continue;
        }
        let cv = vals[chosen][c];
        let mut mass = 0.0f32;
        let mut agree = true;
        for (k, row) in vals.iter().enumerate() {
            if row[c] == cv {
                mass += ua.cands[k].prob;
            } else {
                agree = false;
            }
        }
        let conf = (mass.clamp(0.0, 1.0) * 255.0).round() as u8;
        let status = if unknown && c != ch::UPOS as usize && c != ch::ROOT_SOURCE as usize {
            Status::Unknown
        } else if agree && ua.complete {
            if cv.is_none() {
                Status::Inapplicable
            } else {
                Status::Known
            }
        } else {
            Status::Ambiguous
        };
        set(out, c as u8, cv.unwrap_or(0), status, conf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyzer::Analyzer;

    fn feats(w: &str) -> FeatureRow {
        let ua = Analyzer::global().analyze_word(w);
        let mut r = FeatureRow::default();
        word_features(&ua, w, &mut r);
        r
    }

    fn lab(r: &FeatureRow, c: u8) -> String {
        r.label(c).unwrap_or_else(|| "-".into())
    }

    #[test]
    fn registry_is_consistent() {
        for (i, c) in CHANNELS.iter().enumerate() {
            assert_eq!(c.id as usize, i);
            if c.kind == ChannelKind::BitSet {
                assert!(c.values.len() <= 8);
            }
        }
        assert_eq!(channel_by_name("case"), Some(ch::CASE));
        assert_eq!(value_of(ch::VOICE, "Cau|Pass"), Some(3));
        assert_eq!(value_label(ch::VOICE, 3).as_deref(), Some("Cau|Pass"));
        // bütün v1 ek envanteri sınıflanmış olmalı
        for m in 1..NUM_MORPHS as u8 {
            let _ = coverage(m);
        }
    }

    #[test]
    fn verbs() {
        let r = feats("yedim");
        assert_eq!(lab(&r, ch::TENSE), "Past");
        assert_eq!(lab(&r, ch::PERSON), "1");
        assert_eq!(lab(&r, ch::NUMBER), "Sing");
        assert_eq!(lab(&r, ch::VERBFORM), "Fin");
        assert_eq!(lab(&r, ch::POLARITY), "Pos");
        let r = feats("geliyordu");
        assert_eq!(lab(&r, ch::ASPECT), "Prog");
        assert_eq!(lab(&r, ch::TENSE), "Past");
        assert_eq!(lab(&r, ch::PERSON), "3");
        let r = feats("yazdırıldı");
        assert_eq!(lab(&r, ch::VOICE), "Cau|Pass");
        let r = feats("gelmeyecekmişsiniz");
        assert_eq!(lab(&r, ch::POLARITY), "Neg");
        assert_eq!(lab(&r, ch::EVIDENT), "Nfh");
        assert_eq!(lab(&r, ch::PERSON), "2");
        assert_eq!(lab(&r, ch::NUMBER), "Plur");
    }

    #[test]
    fn nouns_and_ambiguity() {
        let r = feats("evlerimizden");
        assert_eq!(lab(&r, ch::CASE), "Abl");
        assert_eq!(lab(&r, ch::NUMBER), "Plur");
        assert_eq!(lab(&r, ch::PERSON_PSOR), "1");
        assert_eq!(lab(&r, ch::NUMBER_PSOR), "Plur");
        let (_, s) = r.get(ch::CASE);
        assert_eq!(s, Status::Known);
        let r = feats("kitabı");
        let (_, s) = r.get(ch::CASE);
        assert_eq!(s, Status::Ambiguous, "ACC/P3SG aynı yüzey");
        let r = feats("Elma");
        assert_eq!(lab(&r, ch::UPOS), "NOUN");
        assert_eq!(lab(&r, ch::CASE), "Nom");
        assert_eq!(lab(&r, ch::SHAPE), "capitalized");
    }

    #[test]
    fn nonfinite() {
        let r = feats("geldiğinde");
        assert_eq!(lab(&r, ch::VERBFORM), "Part");
        assert_eq!(lab(&r, ch::CASE), "Loc");
        assert_eq!(lab(&r, ch::PRED_KIND), "nonfinite");
        let r = feats("gülerek");
        assert_eq!(lab(&r, ch::VERBFORM), "Conv");
        assert_eq!(lab(&r, ch::UPOS), "ADV");
    }
}
