//! Nedensel kanal kayıt defteri (`core.*` ve `en.*` ad alanları).
//!
//! # Sözleşme
//!
//! * Durum kodları KöktenV2 ile ortaktır: [`Status::Known`]=0, [`Status::Ambiguous`]=1,
//!   [`Status::Unknown`]=2, [`Status::Inapplicable`]=3, [`Status::Pending`]=4.
//!   Değer ve durum ayrı alanlardır; `Pending` ile `Unknown` asla aynı bit desenine inmez.
//! * Her kanalın **kalıcı sayısal kimliği** vardır; yayımlanmış bir değer başka anlama atanmaz,
//!   yeni değerler yalnız sona eklenir ve kayıt özeti değişir.
//! * Satır `t` yalnız `available_at ≤ t` kanıtından hesaplanır. Sözcük düzeyindeki `en.*`
//!   kanalları **kapanış anı izdüşümüdür**: `t` tokenında kapanan son sözcük benzeri birimi
//!   (kapanışı belirleyen bayt `t` tokenındadır) raporlar; kapanan birim yoksa açık bir birim
//!   varken `Pending`, yoksa `Inapplicable`. `core.shape` ve `en.orth` tokenın kendi baytlarını
//!   ve sol bağlamı anlatır.
//! * Belirsizlik değer içinde **sınıf** olarak tutulur (`NOUN_VERB`, `PAST_PP` …) ve durum
//!   `Ambiguous` olur; gelecekteki bağlam hiçbir zaman geçmiş satırı çözmez.

use crate::hash::Digest;
use serde::Serialize;

/// Kanal değeri durumu (KöktenV2 `features::Status` ile birebir aynı sayılar).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, serde::Deserialize, Default)]
#[repr(u8)]
pub enum Status {
    #[default]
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
    pub fn from_u8(v: u8) -> Option<Status> {
        Some(match v {
            0 => Status::Known,
            1 => Status::Ambiguous,
            2 => Status::Unknown,
            3 => Status::Inapplicable,
            4 => Status::Pending,
            _ => return None,
        })
    }
    /// İki kanıttan zayıf olanı (Known < Ambiguous < Unknown).
    pub fn weaker(self, o: Status) -> Status {
        fn rank(s: Status) -> u8 {
            match s {
                Status::Known => 0,
                Status::Ambiguous => 1,
                Status::Pending => 2,
                Status::Unknown => 3,
                Status::Inapplicable => 4,
            }
        }
        if rank(o) > rank(self) {
            o
        } else {
            self
        }
    }
}

/// Kanal ömrü.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Lifetime {
    /// Tokenın kendi baytları ve sol bağlamı.
    Token,
    /// Kapanış anı izdüşümü: kapanan son birim; yoksa `Pending`/`Inapplicable`.
    Closure,
    /// Olay: fiil öbeği zinciri kapandığında yayımlanır; zincir açıkken `Pending`.
    Event,
}

/// Kanal değer türü.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum ValueKind {
    Categorical,
    BitSet,
}

/// Kanal tanımı.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Channel {
    pub id: u8,
    pub name: &'static str,
    pub lifetime: Lifetime,
    pub kind: ValueKind,
    pub values: &'static [&'static str],
    pub since: &'static str,
    pub doc: &'static str,
}

impl Channel {
    pub fn namespace(&self) -> &'static str {
        self.name.split('.').next().unwrap_or("")
    }
}

/// Kanal kimlikleri (indeks = satırdaki sütun).
pub mod ch {
    pub const CONTROL: usize = 0;
    pub const SHAPE: usize = 1;
    pub const ORTH: usize = 2;
    pub const LEXEME: usize = 3;
    pub const POS: usize = 4;
    pub const MORPH: usize = 5;
    pub const NOMINAL: usize = 6;
    pub const PRONOMINAL: usize = 7;
    pub const DEGREE: usize = 8;
    pub const VERBFORM: usize = 9;
    pub const VP: usize = 10;
}

/// Kanal sayısı (satır genişliği).
pub const NCH: usize = 11;

pub mod control {
    pub const CONTENT: u8 = 0;
    pub const PAD: u8 = 1;
    pub const UNK: u8 = 2;
    pub const BOS: u8 = 3;
    pub const EOS: u8 = 4;
    pub const OTHER: u8 = 5;
}
pub const CONTROL_VALUES: &[&str] = &["content", "pad", "unk", "bos", "eos", "other"];

/// `core.shape`: alt 4 bit kategori + bayraklar.
pub mod shape {
    pub const CONTROL: u8 = 0;
    pub const WORD_START: u8 = 1;
    pub const WORD_CONT: u8 = 2;
    pub const APOS: u8 = 3;
    pub const NUMBER: u8 = 4;
    pub const PUNCT: u8 = 5;
    pub const SPACE: u8 = 6;
    pub const NEWLINE: u8 = 7;
    pub const OTHER: u8 = 8;
    /// Token boşluk/sekme ile başlar.
    pub const SPACE_LED: u8 = 0x10;
    /// Token harf/rakamla biter (birim sürebilir).
    pub const OPEN_END: u8 = 0x20;
    /// Token birden çok karakter sınıfı içerir.
    pub const MULTI: u8 = 0x40;
    /// Token yarım ya da geçersiz UTF-8 içerir.
    pub const UTF8_PARTIAL: u8 = 0x80;
}
pub const SHAPE_VALUES: &[&str] = &[
    "control",
    "word_start",
    "word_cont",
    "apos",
    "number",
    "punct",
    "space",
    "newline",
    "other",
    "|0x10 space_led",
    "|0x20 open_end",
    "|0x40 multi",
    "|0x80 utf8_partial",
];

/// `en.orth`: alt 3 bit büyük/küçük harf deseni + bayraklar.
pub mod orth {
    pub const NONE: u8 = 0;
    pub const LOWER: u8 = 1;
    pub const TITLE: u8 = 2;
    pub const UPPER: u8 = 3;
    pub const MIXED: u8 = 4;
    pub const SINGLE_UPPER: u8 = 5;
    pub const SENT_START: u8 = 0x08;
    pub const URL: u8 = 0x10;
    pub const HYPHEN: u8 = 0x20;
    pub const APOS_LED: u8 = 0x40;
    pub const NON_ASCII: u8 = 0x80;
}
pub const ORTH_VALUES: &[&str] = &[
    "none",
    "lower",
    "title",
    "upper",
    "mixed",
    "single_upper",
    "|0x08 sentence_start",
    "|0x10 url",
    "|0x20 hyphen_joined",
    "|0x40 apostrophe_led",
    "|0x80 non_ascii",
];

/// `en.lexeme`: gerçekleşme türü (lemma kimliği birim tablosundadır).
pub mod lexeme {
    pub const NONE: u8 = 0;
    pub const LEMMA: u8 = 1;
    pub const REGULAR: u8 = 2;
    pub const IRREGULAR: u8 = 3;
    pub const CLOSED: u8 = 4;
    pub const HOMOGRAPH: u8 = 5;
    pub const OOV: u8 = 6;
    pub const GUESSED: u8 = 7;
    pub const PROPER: u8 = 8;
    pub const NUMBER: u8 = 9;
    pub const URL: u8 = 10;
    pub const CLITIC: u8 = 11;
    pub const PUNCT: u8 = 12;
    pub const FOREIGN: u8 = 13;
    pub const FRAGMENT: u8 = 14;
}
pub const LEXEME_VALUES: &[&str] = &[
    "none",
    "lemma",
    "regular",
    "irregular",
    "closed",
    "homograph",
    "oov",
    "guessed",
    "proper",
    "number",
    "url",
    "clitic",
    "punct",
    "foreign",
    "fragment",
];

/// `en.pos`: kaba UPOS (0..16) + belirsizlik sınıfları (17..; durum `Ambiguous`).
pub mod pos {
    pub const X: u8 = 0;
    pub const NOUN: u8 = 1;
    pub const PROPN: u8 = 2;
    pub const VERB: u8 = 3;
    pub const AUX: u8 = 4;
    pub const ADJ: u8 = 5;
    pub const ADV: u8 = 6;
    pub const PRON: u8 = 7;
    pub const DET: u8 = 8;
    pub const ADP: u8 = 9;
    pub const CCONJ: u8 = 10;
    pub const SCONJ: u8 = 11;
    pub const PART: u8 = 12;
    pub const NUM: u8 = 13;
    pub const INTJ: u8 = 14;
    pub const PUNCT: u8 = 15;
    pub const SYM: u8 = 16;
    pub const NOUN_VERB: u8 = 17;
    pub const ADJ_NOUN: u8 = 18;
    pub const ADV_ADJ: u8 = 19;
    pub const ADP_SCONJ: u8 = 20;
    pub const DET_PRON: u8 = 21;
    pub const AUX_VERB: u8 = 22;
    pub const PROPN_NOUN: u8 = 23;
    pub const VERB_ADJ: u8 = 24;
    pub const ADP_ADV: u8 = 25;
    pub const DET_PRON_SCONJ: u8 = 26;
    pub const PART_ADP: u8 = 27;
    pub const PROPN_VERB: u8 = 28;
    pub const AUX_NOUN: u8 = 29;
    pub const PROPN_AUX: u8 = 30;
    pub const NOUN_VERB_ADJ: u8 = 31;
    pub const ADV_SCONJ: u8 = 32;
    pub const PRON_ADV: u8 = 33;
    pub const VERB_ADP: u8 = 34;
    pub const PROPN_ADJ: u8 = 35;
    pub const AUX_PART: u8 = 36;

    /// Belirsizlik sınıfı mı?
    pub fn is_class(p: u8) -> bool {
        p >= NOUN_VERB
    }
    /// Okumalardan biri fiil mi?
    pub fn has_verb(p: u8) -> bool {
        matches!(p, VERB | AUX | NOUN_VERB | AUX_VERB | VERB_ADJ | PROPN_VERB | NOUN_VERB_ADJ | VERB_ADP)
    }
}
pub const POS_VALUES: &[&str] = &[
    "X",
    "NOUN",
    "PROPN",
    "VERB",
    "AUX",
    "ADJ",
    "ADV",
    "PRON",
    "DET",
    "ADP",
    "CCONJ",
    "SCONJ",
    "PART",
    "NUM",
    "INTJ",
    "PUNCT",
    "SYM",
    "NOUN|VERB",
    "ADJ|NOUN",
    "ADV|ADJ",
    "ADP|SCONJ",
    "DET|PRON",
    "AUX|VERB",
    "PROPN|NOUN",
    "VERB|ADJ",
    "ADP|ADV",
    "DET|PRON|SCONJ",
    "PART|ADP",
    "PROPN|VERB",
    "AUX|NOUN",
    "PROPN|AUX",
    "NOUN|VERB|ADJ",
    "ADV|SCONJ",
    "PRON|ADV",
    "VERB|ADP",
    "PROPN|ADJ",
    "AUX|PART",
];

/// `en.morph`: alt 4 bit çekim türü + yazım/türetim bayrakları.
pub mod morph {
    pub const NONE: u8 = 0;
    pub const PL: u8 = 1;
    pub const PRES3SG: u8 = 2;
    pub const S_AMBIG: u8 = 3;
    pub const ED: u8 = 4;
    pub const ING: u8 = 5;
    pub const CMP_ER: u8 = 6;
    pub const SUP_EST: u8 = 7;
    pub const IRREG: u8 = 8;
    pub const CLITIC: u8 = 9;
    pub const NEG: u8 = 10;
    pub const POSS: u8 = 11;
    /// Lemmanın sonundaki `e` yüzeyde düşmüş (`mak·ing`) ya da yüzeyde kalmış (`like·d`).
    pub const E_DROP: u8 = 0x10;
    /// Son ünsüz ikizlenmiş (`run·ning`, `stop·ped`).
    pub const DOUBLED: u8 = 0x20;
    /// `y → i` (`stud·ied`, `cit·ies`).
    pub const Y_TO_I: u8 = 0x40;
    /// Türetim öneki/soneki görüldü (`re·play`, `kind·ness`).
    pub const DERIV: u8 = 0x80;
    pub const KIND_MASK: u8 = 0x0F;
}
pub const MORPH_VALUES: &[&str] = &[
    "none",
    "plural",
    "pres3sg",
    "s_plural|pres3sg",
    "ed",
    "ing",
    "cmp_er",
    "sup_est",
    "irregular",
    "clitic",
    "neg",
    "possessive",
    "|0x10 e_drop",
    "|0x20 doubled",
    "|0x40 y_to_i",
    "|0x80 derivation",
];

/// `en.nominal` bitleri.
pub mod nominal {
    pub const SG: u8 = 0x01;
    pub const PL: u8 = 0x02;
    pub const POSS: u8 = 0x04;
    pub const PROPER: u8 = 0x08;
    pub const INVARIANT: u8 = 0x10;
}
pub const NOMINAL_VALUES: &[&str] = &["|0x01 singular", "|0x02 plural", "|0x04 possessive", "|0x08 proper", "|0x10 invariant_number"];

/// `en.pronominal` bit alanı: kişi (bit 0-1), `SG`/`PL`, biçim (bit 4-6), artikel (bit 7).
pub mod pron {
    pub const SG: u8 = 0x04;
    pub const PL: u8 = 0x08;
    pub const NOM: u8 = 1;
    pub const ACC: u8 = 2;
    pub const POSS_DET: u8 = 3;
    pub const POSS_PRON: u8 = 4;
    pub const REFL: u8 = 5;
    pub const DEM: u8 = 6;
    pub const WH: u8 = 7;
    /// Artikel: kişi bitleri 1 = belirli (`the`), 2 = belirsiz (`a/an`).
    pub const ARTICLE: u8 = 0x80;
}
pub const PRON_VALUES: &[&str] = &[
    "bits0-1 person(1..3)",
    "|0x04 singular",
    "|0x08 plural",
    "bits4-6 form: 1 nom, 2 acc, 3 poss_det, 4 poss_pron, 5 refl, 6 dem, 7 wh/rel",
    "|0x80 article (person bits: 1 definite, 2 indefinite)",
];

/// `en.degree`.
pub mod degree {
    pub const NONE: u8 = 0;
    pub const POS: u8 = 1;
    pub const CMP: u8 = 2;
    pub const SUP: u8 = 3;
    pub const CMP_PERIPH: u8 = 4;
    pub const SUP_PERIPH: u8 = 5;
    pub const CMP_LESS: u8 = 6;
    pub const SUP_LEAST: u8 = 7;
}
pub const DEGREE_VALUES: &[&str] = &["none", "positive", "comparative", "superlative", "more", "most", "less", "least"];

/// `en.verbform`: biçim + belirsizlik sınıfları.
pub mod vf {
    pub const NONE: u8 = 0;
    pub const BASE: u8 = 1;
    pub const PRES3SG: u8 = 2;
    pub const PAST: u8 = 3;
    pub const PASTPART: u8 = 4;
    pub const PRESPART: u8 = 5;
    pub const PAST_PP: u8 = 6;
    pub const BASE_PAST_PP: u8 = 7;
    pub const BASE_PP: u8 = 8;
    pub const BASE_PAST: u8 = 9;

    pub fn is_class(v: u8) -> bool {
        v >= PAST_PP
    }
    pub fn can_base(v: u8) -> bool {
        matches!(v, BASE | BASE_PAST_PP | BASE_PP | BASE_PAST)
    }
    pub fn can_pp(v: u8) -> bool {
        matches!(v, PASTPART | PAST_PP | BASE_PAST_PP | BASE_PP)
    }
    pub fn can_past(v: u8) -> bool {
        matches!(v, PAST | PAST_PP | BASE_PAST_PP | BASE_PAST)
    }
}
pub const VF_VALUES: &[&str] =
    &["none", "base", "pres3sg", "past", "past_participle", "ing", "past|pp", "base|past|pp", "base|pp", "base|past"];

/// `en.vp` bitleri (yalnız sol bağlam; gelecek biti yoktur).
pub mod vp {
    pub const MODAL: u8 = 0x01;
    pub const PERFECT: u8 = 0x02;
    pub const PROGRESSIVE: u8 = 0x04;
    pub const PASSIVE: u8 = 0x08;
    pub const DO_SUPPORT: u8 = 0x10;
    pub const NEGATION: u8 = 0x20;
    pub const PAST: u8 = 0x40;
    pub const FINITE: u8 = 0x80;
}
pub const VP_VALUES: &[&str] = &[
    "|0x01 modal",
    "|0x02 perfect",
    "|0x04 progressive",
    "|0x08 passive",
    "|0x10 do_support",
    "|0x20 negation",
    "|0x40 past",
    "|0x80 finite",
];

/// Kayıt (kimlik sırası kalıcıdır).
pub const CHANNELS: [Channel; NCH] = [
    Channel {
        id: 0,
        name: "core.control",
        lifetime: Lifetime::Token,
        kind: ValueKind::Categorical,
        values: CONTROL_VALUES,
        since: "1.0",
        doc: "İçerik ya da kontrol kimliği (PAD/UNK/BOS/EOS/diğer 4..15).",
    },
    Channel {
        id: 1,
        name: "core.shape",
        lifetime: Lifetime::Token,
        kind: ValueKind::BitSet,
        values: SHAPE_VALUES,
        since: "1.0",
        doc: "Tokenın kendi baytlarının biçimi ve sözcük içindeki yeri (başlangıç/devam).",
    },
    Channel {
        id: 2,
        name: "en.orth",
        lifetime: Lifetime::Token,
        kind: ValueKind::BitSet,
        values: ORTH_VALUES,
        since: "1.0",
        doc: "Tokenın içinde bulunduğu sözcüğün şimdiye dek görülen harf deseni; cümle başı, URL, tire/kesme önekleri.",
    },
    Channel {
        id: 3,
        name: "en.lexeme",
        lifetime: Lifetime::Closure,
        kind: ValueKind::Categorical,
        values: LEXEME_VALUES,
        since: "1.0",
        doc: "Kapanan birimin sözlük gerçekleşme türü; lemma kimliği birim tablosundadır.",
    },
    Channel {
        id: 4,
        name: "en.pos",
        lifetime: Lifetime::Closure,
        kind: ValueKind::Categorical,
        values: POS_VALUES,
        since: "1.0",
        doc: "Kaba UPOS; homograflar belirsizlik sınıfı + Ambiguous.",
    },
    Channel {
        id: 5,
        name: "en.morph",
        lifetime: Lifetime::Closure,
        kind: ValueKind::BitSet,
        values: MORPH_VALUES,
        since: "1.0",
        doc: "Çekim türü, yazım değişimi (e düşmesi, ikizleme, y→i), türetim.",
    },
    Channel {
        id: 6,
        name: "en.nominal",
        lifetime: Lifetime::Closure,
        kind: ValueKind::BitSet,
        values: NOMINAL_VALUES,
        since: "1.0",
        doc: "İsim sayısı, iyelik, özel ad biçimi, değişmez sayı.",
    },
    Channel {
        id: 7,
        name: "en.pronominal",
        lifetime: Lifetime::Closure,
        kind: ValueKind::BitSet,
        values: PRON_VALUES,
        since: "1.0",
        doc: "Zamir/belirleyici kişi, sayı, biçim ve artikel türü.",
    },
    Channel {
        id: 8,
        name: "en.degree",
        lifetime: Lifetime::Closure,
        kind: ValueKind::Categorical,
        values: DEGREE_VALUES,
        since: "1.0",
        doc: "Sıfat/zarf derecesi: sentetik (-er/-est, better) ve çok sözcüklü (more/most).",
    },
    Channel {
        id: 9,
        name: "en.verbform",
        lifetime: Lifetime::Closure,
        kind: ValueKind::Categorical,
        values: VF_VALUES,
        since: "1.0",
        doc: "Fiil biçimi; sol bağlam (have/be/do/modal/to/özne) belirsizliği yalnız geriye bakarak daraltır.",
    },
    Channel {
        id: 10,
        name: "en.vp",
        lifetime: Lifetime::Event,
        kind: ValueKind::BitSet,
        values: VP_VALUES,
        since: "1.0",
        doc: "Hafif nedensel fiil öbeği penceresi (≤6 sözcük): modal, perfect, progressive, passive, do-support, negation, past, finite.",
    },
];

/// Kanal kaydı özeti (plan özetine girer).
pub fn registry_hash() -> String {
    let mut d = Digest::new();
    d.str("en-registry-v1");
    for c in CHANNELS.iter() {
        d.u64(c.id as u64).str(c.name).str(&format!("{:?}{:?}", c.lifetime, c.kind)).str(c.since);
        for v in c.values {
            d.str(v);
        }
    }
    d.finish_hex()
}

/// Kanal adından indeks.
pub fn channel_index(name: &str) -> Option<usize> {
    CHANNELS.iter().position(|c| c.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_is_consistent() {
        for (i, c) in CHANNELS.iter().enumerate() {
            assert_eq!(c.id as usize, i);
            assert!(c.namespace() == "core" || c.namespace() == "en");
        }
        assert_eq!(POS_VALUES.len(), pos::AUX_PART as usize + 1);
        assert_eq!(VF_VALUES.len(), vf::BASE_PAST as usize + 1);
        assert_eq!(LEXEME_VALUES.len(), lexeme::FRAGMENT as usize + 1);
        assert_eq!(channel_index("en.vp"), Some(ch::VP));
        assert_eq!(registry_hash(), registry_hash());
        for s in 0..=4u8 {
            assert_eq!(Status::from_u8(s).unwrap() as u8, s);
        }
    }
}
