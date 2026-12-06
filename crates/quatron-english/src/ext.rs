//! Faz 2 genişletilmiş kanal katmanı (`en-registry-v2`).
//!
//! Faz 1'in 11 kanalı (`0..10`), durum kodları, kontrol kimlikleri ve bayt atomları **değişmez**:
//! [`Observer2`] Faz 1 [`Observer`]ını olduğu gibi çalıştırır, satırlarını bit bit aynen döndürür
//! ve yalnız yeni kapanan birimleri ek kanallarla işler. Ek kanallar (`11..17`) sona eklenir ve
//! [`registry_hash_v2`] / [`plan_hash_v2`] ile sürümlenir.
//!
//! | kimlik | kanal | ömür | değer |
//! |---|---|---|---|
//! | 11 | `en.dep` | kapanış | alt 5 bit bağlılık etiketi + üst 3 bit baş uzaklığı kovası |
//! | 12 | `en.clause` | kapanış | yan cümle türü + derinlik (O(1) yığın, [`syntax::MAX_STACK`]) + açan/kapatan bayrakları |
//! | 13 | `en.mwe` | kapanış | çok sözcüklü birim rolü + sınıfı; bağlayıcı yalnız tamamlayan parçacıkta kesinleşir |
//! | 14 | `en.sem` | kapanış | anlam sınıfı (varlık/olay/zaman/nicelik/olumsuzluk/kiplik …) |
//! | 15 | `en.cand` | kapanış | aday sayısı + kalibre belirsizlik kovası + kalibrasyon/budama bayrakları |
//! | 16 | `en.prod` | kapanış | sözlük dışı sözcükte üretken paradigma kuralı |
//! | 17 | `en.repair` | kapanış | gürültü profili (OCR/ASR) onarım türü; profil kapalıyken `Inapplicable` |
//!
//! **Nedensellik.** Satır `t` yalnız `0..=t` tokenlarından hesaplanır: birim, kapanışını belirleyen
//! baytı taşıyan tokenda işlenir; sağa bakan ilişkiler (`det → isim`, `özne → fiil`, parçacık
//! bağlama) satırda `Pending` kalır ve kanıt geldiğinde [`ExtEvent`] olarak yayımlanır. Geçmiş
//! satır hiçbir zaman değişmez. Bütün durum sabit sınırlıdır (yığın, bekleyen bağımlılar, MWE
//! penceresi, bayt halkası) ve checkpoint'e girer.

use crate::analyze::{u, NU};
use crate::cand::{self, CandSet};
use crate::encoder::{Tokenizer, VectorOptions};
use crate::error::{EnError, Result};
use crate::hash::{sha256_hex, unhex, Digest};
use crate::morph::{self, StemCheck};
use crate::mwe::MweState;
use crate::noisy::NoisyState;
use crate::observe::{ObsOut, Observer, Row, UnitOut};
use crate::paradigm;
use crate::registry::{lexeme, registry_hash, Channel, Lifetime, Status, ValueKind, CHANNELS, NCH};
use crate::scan::PieceKind;
use crate::stream::{Stream, StreamOptions, CKPT_MAGIC, CKPT_VERSION};
use crate::syntax::{MweLink, SynState};
use crate::vocab::{Vocab, BOS, EOS, N_SPECIAL};
use serde::{Deserialize, Serialize};

/// Ek kanal sayısı.
pub const NX: usize = 7;
/// Faz 2 satır genişliği (Faz 1 + ek).
pub const NCH_V2: usize = NCH + NX;

/// Ek kanal konumları (satırdaki genel kimlik = `NCH + xch::*`).
pub mod xch {
    pub const DEP: usize = 0;
    pub const CLAUSE: usize = 1;
    pub const MWE: usize = 2;
    pub const SEM: usize = 3;
    pub const CAND: usize = 4;
    pub const PROD: usize = 5;
    pub const REPAIR: usize = 6;
}

/// `en.dep`: alt 5 bit etiket, üst 3 bit baş kovası.
pub mod dep {
    pub const NONE: u8 = 0;
    pub const ROOT: u8 = 1;
    pub const NSUBJ: u8 = 2;
    pub const OBJ: u8 = 3;
    pub const IOBJ: u8 = 4;
    pub const AUX: u8 = 5;
    pub const NEG: u8 = 6;
    pub const DET: u8 = 7;
    pub const AMOD: u8 = 8;
    pub const ADVMOD: u8 = 9;
    pub const CASE: u8 = 10;
    pub const OBL: u8 = 11;
    pub const MARK: u8 = 12;
    pub const CC: u8 = 13;
    pub const CONJ: u8 = 14;
    pub const COMPOUND: u8 = 15;
    pub const POSS: u8 = 16;
    pub const PUNCT: u8 = 17;
    pub const PRT: u8 = 18;
    pub const XCOMP: u8 = 19;
    pub const COP: u8 = 20;
    pub const PRED: u8 = 21;
    pub const NUMMOD: u8 = 22;
    pub const RELCL: u8 = 23;
    pub const CCOMP: u8 = 24;
    pub const ADVCL: u8 = 25;
    pub const EXPL: u8 = 26;
    pub const NMOD: u8 = 27;
    pub const DEP: u8 = 28;
    pub const DISCOURSE: u8 = 29;
    pub const FIXED: u8 = 30;
    pub const RELPRON: u8 = 31;
    pub const LABEL_MASK: u8 = 0x1F;
    pub const HEAD_SHIFT: u8 = 5;
    /// Baş kovaları: 0 baş yok (kök), 1..5 geriye uzaklık, 6 baş sağda (bekliyor), 7 belirtilmemiş.
    pub const H_NONE: u8 = 0;
    pub const H_RIGHT: u8 = 6;
    pub const H_UNSPEC: u8 = 7;

    /// Geriye uzaklık → kova (1, 2, 3–4, 5–8, 9+).
    pub fn bucket(back: u32) -> u8 {
        match back {
            0 => H_NONE,
            1 => 1,
            2 => 2,
            3..=4 => 3,
            5..=8 => 4,
            _ => 5,
        }
    }
    pub fn pack(label: u8, head: u8) -> u8 {
        (label & LABEL_MASK) | (head << HEAD_SHIFT)
    }
}
pub const DEP_VALUES: &[&str] = &[
    "none",
    "root",
    "nsubj",
    "obj",
    "iobj",
    "aux",
    "neg",
    "det",
    "amod",
    "advmod",
    "case",
    "obl",
    "mark",
    "cc",
    "conj",
    "compound",
    "poss",
    "punct",
    "prt",
    "xcomp",
    "cop",
    "pred",
    "nummod",
    "relcl",
    "ccomp",
    "advcl",
    "expl",
    "nmod",
    "dep",
    "discourse",
    "fixed",
    "relpron",
    "|head<<5: 0 none, 1 back1, 2 back2, 3 back3-4, 4 back5-8, 5 back9+, 6 right(pending), 7 unspecified",
];

/// `en.clause`: alt 3 bit tür, 3 bit derinlik, açan/kapatan bayrakları.
pub mod clause {
    pub const NONE: u8 = 0;
    pub const MAIN: u8 = 1;
    pub const ADVERBIAL: u8 = 2;
    pub const RELATIVE: u8 = 3;
    pub const COMPLEMENT: u8 = 4;
    pub const PAREN: u8 = 5;
    pub const TYPE_MASK: u8 = 0x07;
    pub const DEPTH_SHIFT: u8 = 3;
    pub const OPENER: u8 = 0x40;
    pub const CLOSER: u8 = 0x80;
    pub fn pack(ty: u8, depth: u8, opener: bool, closer: bool) -> u8 {
        (ty & TYPE_MASK) | (depth.min(7) << DEPTH_SHIFT) | if opener { OPENER } else { 0 } | if closer { CLOSER } else { 0 }
    }
}
pub const CLAUSE_VALUES: &[&str] =
    &["none", "main", "adverbial", "relative", "complement", "parenthetical", "|depth<<3 (0..7)", "|0x40 opener", "|0x80 closer"];

/// `en.mwe`: alt 4 bit rol, üst 4 bit sınıf.
pub mod mwe {
    pub const O: u8 = 0;
    pub const BEGIN: u8 = 1;
    pub const INSIDE: u8 = 2;
    pub const END: u8 = 3;
    pub const VERB_OPEN: u8 = 4;
    pub const PRT_BOUND: u8 = 5;
    pub const PRT_BOUND_DISC: u8 = 6;
    pub const GAP: u8 = 7;
    pub const PREP_END: u8 = 8;
    pub const ROLE_MASK: u8 = 0x0F;
    pub const CLASS_SHIFT: u8 = 4;
    /// Sınıflar.
    pub const C_FIXED: u8 = 1;
    pub const C_PHRASAL: u8 = 2;
    pub const C_PREPVERB: u8 = 3;
    pub const C_LVC: u8 = 4;
    pub fn pack(role: u8, class: u8) -> u8 {
        (role & ROLE_MASK) | (class << CLASS_SHIFT)
    }
}
pub const MWE_VALUES: &[&str] = &[
    "O",
    "begin",
    "inside",
    "end",
    "verb_open",
    "particle_bound",
    "particle_bound_discontinuous",
    "gap",
    "prep_end",
    "|class<<4: 1 fixed, 2 phrasal_verb, 3 prepositional_verb, 4 light_verb",
];

/// `en.sem`.
pub mod sem {
    pub const NONE: u8 = 0;
    pub const ENTITY: u8 = 1;
    pub const EVENT: u8 = 2;
    pub const TIME: u8 = 3;
    pub const QUANTITY: u8 = 4;
    pub const NEGATION: u8 = 5;
    pub const MODALITY: u8 = 6;
    pub const PROPERTY: u8 = 7;
    pub const RELATION: u8 = 8;
    pub const REFERENCE: u8 = 9;
    pub const OTHER: u8 = 10;
}
pub const SEM_VALUES: &[&str] =
    &["none", "entity", "event", "time", "quantity", "negation", "modality", "property", "relation", "reference", "other"];

/// `en.cand`: aday sayısı (3 bit) + kova (3 bit) + kalibre + budanmış.
pub const CAND_VALUES: &[&str] = &[
    "|n (0..4) bits 0-2",
    "|bucket<<3: 0 certain>=0.99, 1 >=0.9, 2 >=0.75, 3 >=0.6, 4 >=0.45, 5 <0.45, 7 unknown",
    "|0x40 calibrated",
    "|0x80 pruned_mass>0",
];

/// `en.prod`: üretken kural + doğrulanmış kök bayrağı.
pub mod prod {
    pub const NONE: u8 = 0;
    pub const UN_X_ABLE: u8 = 1;
    pub const X_ABLE: u8 = 2;
    pub const X_IZE: u8 = 3;
    pub const X_IZATION: u8 = 4;
    pub const X_ED: u8 = 5;
    pub const X_ING: u8 = 6;
    pub const X_S: u8 = 7;
    pub const IRREG_ANALOGY: u8 = 8;
    pub const PREFIX_X: u8 = 9;
    pub const DERIV: u8 = 10;
    pub const COMPOUND: u8 = 11;
    pub const SHAPE: u8 = 12;
    pub const RULE_MASK: u8 = 0x0F;
    pub const VERIFIED: u8 = 0x80;
}
pub const PROD_VALUES: &[&str] = &[
    "none",
    "un-X-able",
    "X-able",
    "X-ize",
    "X-ization",
    "X-ed",
    "X-ing",
    "X-s",
    "irregular_analogy",
    "prefix-X",
    "derivation",
    "compound",
    "shape_backoff",
    "|0x80 root_verified",
];

/// `en.repair`: alt 4 bit onarım türü + çoklu aday bayrağı.
pub mod repair {
    pub const NONE: u8 = 0;
    pub const OCR_RN_M: u8 = 1;
    pub const OCR_M_RN: u8 = 2;
    pub const OCR_DIGIT: u8 = 3;
    pub const OCR_GLYPH: u8 = 4;
    pub const APOSTROPHE: u8 = 5;
    pub const MERGED: u8 = 6;
    pub const SPLIT_JOIN: u8 = 7;
    pub const CASE_I: u8 = 8;
    pub const FILLER: u8 = 9;
    pub const REPEAT: u8 = 10;
    pub const SOFT_BOUNDARY: u8 = 11;
    pub const UNREPAIRED: u8 = 12;
    pub const KIND_MASK: u8 = 0x0F;
    pub const MULTI: u8 = 0x10;
}
pub const REPAIR_VALUES: &[&str] = &[
    "none",
    "ocr_rn_to_m",
    "ocr_m_to_rn",
    "ocr_digit_in_word",
    "ocr_glyph",
    "missing_apostrophe",
    "merged_words",
    "split_word_join",
    "asr_case_i",
    "asr_filler",
    "asr_repeat",
    "asr_soft_boundary",
    "unrepaired_oov",
    "|0x10 multiple_candidates",
];

/// Ek kanal kaydı (kimlik sırası kalıcıdır; Faz 1 kaydının ardından gelir).
pub const EXT_CHANNELS: [Channel; NX] = [
    Channel {
        id: 11,
        name: "en.dep",
        lifetime: Lifetime::Closure,
        kind: ValueKind::Categorical,
        values: DEP_VALUES,
        since: "2",
        doc: "hafif nedensel bağlılık: etiket + geriye baş uzaklığı; sağdaki baş Pending, kanıtta DEP_ARC olayı",
    },
    Channel {
        id: 12,
        name: "en.clause",
        lifetime: Lifetime::Closure,
        kind: ValueKind::BitSet,
        values: CLAUSE_VALUES,
        since: "2",
        doc: "ana/yan/ilgi/tümleç/ara söz cümlesi ve derinlik; sabit MAX_STACK yığını",
    },
    Channel {
        id: 13,
        name: "en.mwe",
        lifetime: Lifetime::Closure,
        kind: ValueKind::BitSet,
        values: MWE_VALUES,
        since: "2",
        doc: "bitişik ve kesintili deyimsel fiil/çok sözcüklü birim; sabit pencereli nedensel bağlayıcı",
    },
    Channel {
        id: 14,
        name: "en.sem",
        lifetime: Lifetime::Closure,
        kind: ValueKind::Categorical,
        values: SEM_VALUES,
        since: "2",
        doc: "anlam sınıfı: varlık/olay/zaman/nicelik/olumsuzluk/kiplik/özellik/ilişki/gönderim",
    },
    Channel {
        id: 15,
        name: "en.cand",
        lifetime: Lifetime::Closure,
        kind: ValueKind::BitSet,
        values: CAND_VALUES,
        since: "2",
        doc: "ağırlıklı aday demeti özeti: aday sayısı, kalibre olasılık kovası, kalibrasyon ve budama",
    },
    Channel {
        id: 16,
        name: "en.prod",
        lifetime: Lifetime::Closure,
        kind: ValueKind::BitSet,
        values: PROD_VALUES,
        since: "2",
        doc: "sözlük dışı sözcükte üretken paradigma tamamlama kuralı (sınırlı geri çekilme)",
    },
    Channel {
        id: 17,
        name: "en.repair",
        lifetime: Lifetime::Closure,
        kind: ValueKind::BitSet,
        values: REPAIR_VALUES,
        since: "2",
        doc: "OCR/ASR gürültü onarımı (özgün baytlar değişmez); profil kapalıyken Inapplicable",
    },
];

/// Faz 2 kayıt özeti: Faz 1 kayıt özeti + ek kanallar.
pub fn registry_hash_v2() -> String {
    let mut d = Digest::new();
    d.str("en-registry-v2");
    d.str(&registry_hash());
    for c in EXT_CHANNELS.iter() {
        d.u64(c.id as u64).str(c.name).str(&format!("{:?}{:?}", c.lifetime, c.kind)).str(c.since);
        for v in c.values {
            d.str(v);
        }
    }
    d.finish_hex()
}

/// Faz 1 + Faz 2 kanalları (kimlik sırasıyla).
pub fn channels_v2() -> Vec<Channel> {
    CHANNELS.iter().chain(EXT_CHANNELS.iter()).copied().collect()
}

/// Gürültü profili.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NoiseMode {
    #[default]
    Off,
    /// OCR + ASR birlikte.
    Noisy,
    Ocr,
    Asr,
}

impl NoiseMode {
    pub const ALL: [NoiseMode; 4] = [NoiseMode::Off, NoiseMode::Noisy, NoiseMode::Ocr, NoiseMode::Asr];
    pub fn as_str(self) -> &'static str {
        match self {
            NoiseMode::Off => "off",
            NoiseMode::Noisy => "noisy",
            NoiseMode::Ocr => "ocr",
            NoiseMode::Asr => "asr",
        }
    }
    pub fn parse(s: &str) -> Option<NoiseMode> {
        NoiseMode::ALL.into_iter().find(|m| m.as_str() == s.trim()).or(match s.trim() {
            "" | "none" | "clean" => Some(NoiseMode::Off),
            _ => None,
        })
    }
    pub fn on(self) -> bool {
        self != NoiseMode::Off
    }
    pub fn ocr(self) -> bool {
        matches!(self, NoiseMode::Noisy | NoiseMode::Ocr)
    }
    pub fn asr(self) -> bool {
        matches!(self, NoiseMode::Noisy | NoiseMode::Asr)
    }
}

/// Faz 2 seçenekleri (plan özetine girer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtOptions {
    pub noise: NoiseMode,
}

/// Ek katman kural sürümü (plan özetine girer).
pub const EXT_RULES: &str = "en-ext-v1: Observer2 wraps Phase-1 Observer unchanged; units processed at closure token; \
ring=1024B; closure projection for ext channels; events for right-headed relations; doc reset on EOS/finish";

/// Faz 2 plan özeti: Faz 1 plan özeti + ek kayıt + bütün Faz 2 kural/sözlük/kalibrasyon özetleri + seçenekler.
pub fn plan_hash_v2(tok: &Tokenizer, opts: ExtOptions) -> String {
    let mut d = Digest::new();
    d.str("english-plan-v2");
    d.str(&tok.plan_hash());
    d.str(&registry_hash_v2());
    d.str(EXT_RULES);
    d.str(crate::syntax::SYNTAX_RULES);
    d.str(&crate::mwe::lexicon_hash());
    d.str(&cand::calib_hash());
    d.str(cand::CAND_RULES);
    d.str(crate::noisy::NOISY_RULES);
    d.str(paradigm::PROD_RULES);
    d.str(opts.noise.as_str());
    d.finish_hex()
}

/// Ek kanal satırı (varsayılan: hepsi `Inapplicable`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Row2 {
    pub value: [u8; NX],
    pub status: [u8; NX],
}

impl Default for Row2 {
    fn default() -> Self {
        Row2 { value: [0; NX], status: [Status::Inapplicable as u8; NX] }
    }
}

impl Row2 {
    pub fn set(&mut self, c: usize, v: u8, s: Status) {
        self.value[c] = v;
        self.status[c] = s as u8;
    }
}

/// Olay türleri.
pub mod evk {
    /// Sağa bakan bağlılık kesinleşti: `unit` baş, `back` bağımlıya geriye uzaklık, `label` etiket.
    pub const DEP_ARC: u8 = 1;
    /// Parçacık/edat bağlandı: `unit` tamamlayan birim, `back` fiile (ilk birime) uzaklık, `label` sınıf.
    pub const MWE_BIND: u8 = 2;
    /// Deyimsel fiil penceresi parçacıksız kapandı (`back` fiile uzaklık).
    pub const MWE_EXPIRE: u8 = 3;
    /// Bitişik çok sözcüklü birim adayı tamamlanmadan düştü (`back` ilk birime uzaklık).
    pub const MWE_ABORT: u8 = 4;
    pub const CLAUSE_OPEN: u8 = 5;
    /// Yan cümle kapandı (`back` açan birime uzaklık).
    pub const CLAUSE_CLOSE: u8 = 6;
    /// Daha önceki birimin etiketi sağ kanıtla düzeltildi (`back` o birime uzaklık).
    pub const RELABEL: u8 = 7;
    /// Geçici yan cümle (ör. `since` + isim) fiilsiz kapandı: edat öbeğiymiş.
    pub const CLAUSE_RETRACT: u8 = 8;
    /// Onarım birden çok birime yayıldı (`back` ilk birime uzaklık).
    pub const REPAIR_SPAN: u8 = 9;
    /// Sağdaki başı gelmeden cümle bitti.
    pub const DEP_UNRESOLVED: u8 = 10;
}

/// Ek katman olayı (kanıt tokenına bağlı; geçmiş satırları değiştirmez).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtEvent {
    pub at: u32,
    pub kind: u8,
    pub label: u8,
    /// Kanıt birimi (genel birim sırası).
    pub unit: u32,
    /// İlişkili önceki birime geriye uzaklık (0 = kendisi).
    pub back: u32,
    pub status: u8,
}

/// Kapanmış birimin ek çözümlemesi.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitExt {
    /// Genel birim sırası (Faz 1 `ObsOut.units` sırasıyla aynı).
    pub unit: u32,
    pub start: u64,
    pub end: u64,
    pub kind: u8,
    pub val: [u8; NX],
    pub st: [u8; NX],
    pub cand: CandSet,
    /// Aday demetinin kurulduğu sol bağlam kovası ([`cand::ctx`]).
    pub ctx: u8,
    /// Bağlılık başına kesin göreli uzaklık (solda negatif; sağda/yoksa 0).
    pub head: i32,
    /// Onarılmış yüzey (gürültü profili; özgün baytlar değişmez).
    pub repair: Option<String>,
    /// Üretken paradigma lemması (sözlük dışı sözcük).
    pub prod_lemma: Option<String>,
    pub available_at: u32,
}

/// Ek gözlem birikimi.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtOut {
    pub units: Vec<UnitExt>,
    pub events: Vec<ExtEvent>,
}

/// Bir birimin ek modüllere verilen görünümü.
pub struct UnitInfo<'a> {
    pub idx: u32,
    pub kind: PieceKind,
    pub val: [u8; NU],
    pub st: [u8; NU],
    pub lemma: &'a str,
    /// Gövde baytları (önek karakteri hariç).
    pub raw: &'a [u8],
    /// ASCII küçük harf gövde.
    pub low: &'a str,
    pub at: u32,
    /// Önceki birimle arasında paragraf (≥ 2 satır sonu).
    pub para: bool,
    /// Önceki birimin hemen ardından (arada boşluk/önek yok).
    pub glued: bool,
    /// Önündeki önek karakteri boşluk mu (`Word` öneki ya da ara boşluk).
    pub spaced: bool,
}

impl UnitInfo<'_> {
    pub fn pos(&self) -> u8 {
        self.val[u::POS]
    }
    pub fn pos_status(&self) -> Status {
        Status::from_u8(self.st[u::POS]).unwrap_or(Status::Unknown)
    }
    pub fn is_word(&self) -> bool {
        self.kind == PieceKind::Word
    }
    /// Faz 1 bu sözcüğü sözlükte bulamadı (OOV/tahmin).
    pub fn is_oov(&self) -> bool {
        self.is_word() && matches!(self.val[u::LEXEME], lexeme::OOV | lexeme::GUESSED) && self.raw.is_ascii()
    }
}

/// Bayt halkası boyutu: açık birim (≤ 256 + 8) + bir token, rahat payla.
pub const RING: usize = 1024;

/// Nedensel Faz 2 gözlemcisi (checkpoint'e girer).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observer2 {
    base: Observer,
    opts: ExtOptions,
    ring: Vec<u8>,
    /// Belgede beslenen bayt sayısı (halkanın mutlak sonu).
    fed: u64,
    /// Genel birim sırası (Faz 1 `n_units` ile aynı sayaç).
    n_units: u32,
    /// Önceki birimin bitişi (belge içi), belge başında `u64::MAX`.
    prev_end: u64,
    syn: SynState,
    mwe: MweState,
    noisy: NoisyState,
}

impl Default for Observer2 {
    fn default() -> Self {
        Observer2::new(ExtOptions::default())
    }
}

impl Observer2 {
    pub fn new(opts: ExtOptions) -> Observer2 {
        Observer2 {
            base: Observer::new(),
            opts,
            ring: vec![0; RING],
            fed: 0,
            n_units: 0,
            prev_end: u64::MAX,
            syn: SynState::default(),
            mwe: MweState::default(),
            noisy: NoisyState::default(),
        }
    }

    pub fn options(&self) -> ExtOptions {
        self.opts
    }
    /// İçteki (değişmemiş) Faz 1 gözlemcisi.
    pub fn base(&self) -> &Observer {
        &self.base
    }
    pub fn tokens(&self) -> u32 {
        self.base.tokens()
    }

    fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.ring[(self.fed % RING as u64) as usize] = b;
            self.fed += 1;
        }
    }

    /// Halkadan `[s, e)` (yoksa boş; birim halkadan uzun olamaz).
    fn text(&self, s: u64, e: u64) -> Vec<u8> {
        if e > self.fed || s > e || self.fed - s > RING as u64 {
            return Vec::new();
        }
        (s..e).map(|i| self.ring[(i % RING as u64) as usize]).collect()
    }

    /// `[a, b)` aralığında ≥ 2 satır sonu (halkada kalan kısım sayılır).
    fn paragraph(&self, a: u64, b: u64) -> bool {
        if a == u64::MAX || b <= a {
            return false;
        }
        let lo = a.max(self.fed.saturating_sub(RING as u64));
        (lo..b.min(self.fed)).filter(|&i| self.ring[(i % RING as u64) as usize] == b'\n').count() >= 2
    }

    /// Bir tokenı gözlemler: Faz 1 satırı (bit bit aynı) + ek satır.
    pub fn observe(&mut self, v: &Vocab, id: u32, out: &mut ObsOut, xo: &mut ExtOut) -> (Row, Row2) {
        let t = self.base.tokens();
        let n0 = out.units.len();
        // halka önce beslenir: aynı tokenda kapanan birimin baytları da her zaman halkadadır
        if id >= N_SPECIAL {
            self.feed(v.surface(id));
        }
        let row = self.base.observe(v, id, out);
        let mut r2 = Row2::default();
        let mut closed = false;
        for k in n0..out.units.len() {
            let unit = out.units[k].clone();
            self.on_unit(v, &unit, t, xo, &mut r2);
            closed = true;
        }
        if id == EOS {
            self.end_doc(t, xo);
        }
        if !closed {
            let s = if self.base.has_open_unit() { Status::Pending } else { Status::Inapplicable };
            for c in 0..NX {
                r2.set(c, 0, s);
            }
        }
        (row, r2)
    }

    /// Belge sonu (EOS gözlenmeden): bekleyen birimler `available_at = T`.
    pub fn finish(&mut self, v: &Vocab, out: &mut ObsOut, xo: &mut ExtOut) {
        let t = self.base.tokens();
        let n0 = out.units.len();
        self.base.finish(v, out);
        let mut r2 = Row2::default();
        for k in n0..out.units.len() {
            let unit = out.units[k].clone();
            self.on_unit(v, &unit, t, xo, &mut r2);
        }
        self.end_doc(t, xo);
    }

    fn end_doc(&mut self, t: u32, xo: &mut ExtOut) {
        let last = self.n_units;
        self.mwe.flush(t, last, xo);
        self.syn.end_sentence(t, last, xo);
        self.syn = SynState::default();
        self.mwe = MweState::default();
        self.noisy = NoisyState::default();
        self.fed = 0;
        self.prev_end = u64::MAX;
    }

    fn on_unit(&mut self, v: &Vocab, x: &UnitOut, t: u32, xo: &mut ExtOut, r2: &mut Row2) {
        let idx = self.n_units;
        self.n_units += 1;
        let kind = PieceKind::from_u8(x.kind).unwrap_or(PieceKind::Punct);
        let raw = self.text(x.start, x.end);
        let low = String::from_utf8_lossy(&raw).to_ascii_lowercase();
        let lemma = lemma_of(v, x, &low, kind);
        let para = self.paragraph(self.prev_end, x.start);
        let glued = self.prev_end != u64::MAX && x.start == self.prev_end;
        let spaced = self.prev_end != u64::MAX
            && x.start > self.prev_end
            && self.text(x.start - 1, x.start).first().is_some_and(|b| b.is_ascii_whitespace());
        self.prev_end = x.end;
        let info = UnitInfo { idx, kind, val: x.val, st: x.st, lemma: &lemma, raw: &raw, low: &low, at: t, para, glued, spaced };
        let sent_start = para || self.syn.at_sentence_start();
        let ctx = self.syn.ctx_bucket(sent_start);
        let soft = self.opts.noise.asr() && self.syn.asr_boundary(&info);
        let rep = self.noisy.step(v, &info, self.opts.noise, soft, t, xo);
        let readings = if info.is_oov() { paradigm::analyze_oov(v, &low) } else { Vec::new() };
        let cs = cand::build(&info, ctx, &readings, rep.analysis.as_ref());
        let m = self.mwe.step(&info, cs.top(), t, xo);
        let link = MweLink { particle_back: m.particle_back, fixed_back: m.fixed_inner, prep: m.value & mwe::ROLE_MASK == mwe::PREP_END };
        let s = self.syn.step(&info, &cs, para || soft, link, t, xo);
        let (pv, ps) = paradigm::channel(&info, &readings);
        let mut val = [0u8; NX];
        let mut st = [Status::Inapplicable as u8; NX];
        let mut put = |c: usize, v: u8, s: Status| {
            val[c] = v;
            st[c] = s as u8;
        };
        put(xch::DEP, s.dep.0, s.dep.1);
        put(xch::CLAUSE, s.clause.0, s.clause.1);
        put(xch::MWE, m.value, m.status);
        put(xch::SEM, s.sem.0, s.sem.1);
        let cst = cs.status();
        put(xch::CAND, if cst == Status::Inapplicable { 0 } else { cs.value() }, cst);
        put(xch::PROD, pv, ps);
        put(xch::REPAIR, rep.value, rep.status);
        r2.value = val;
        r2.status = st;
        xo.units.push(UnitExt {
            unit: idx,
            start: x.start,
            end: x.end,
            kind: x.kind,
            val,
            st,
            cand: cs,
            ctx,
            head: s.head,
            repair: rep.repaired,
            prod_lemma: readings.first().map(|r| r.lemma.clone()),
            available_at: t,
        });
    }
}

/// Birimin lemma yazımı (OOV lemma özeti metne geri çevrilemez: çekimden yeniden kurulur).
fn lemma_of(v: &Vocab, x: &UnitOut, low: &str, kind: PieceKind) -> String {
    if let Some(s) = v.lemma_str(x.lemma) {
        if x.lemma != 0 || kind == PieceKind::Word {
            return s.to_string();
        }
    }
    if kind == PieceKind::Word {
        let extra = |l: &[u8]| v.is_stem(l);
        let st = StemCheck { extra: &extra };
        return morph::inflect(low.as_bytes(), &st).map(|r| r.lemma).unwrap_or_else(|| low.to_string());
    }
    low.trim().to_string()
}

/// Faz 1 vektörleri + ek kanallar.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VectorsExt {
    /// Faz 1 çıktısı (`encode_vectors` ile bit bit aynı).
    pub base: crate::encoder::Vectors,
    /// `T × NX` satır öncelikli ek değer/durum.
    pub value: Vec<u8>,
    pub status: Vec<u8>,
    pub ext: ExtOut,
}

impl VectorsExt {
    pub fn len(&self) -> usize {
        self.base.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.base.ids.is_empty()
    }
    pub fn row(&self, t: usize) -> Row2 {
        let mut r = Row2::default();
        r.value.copy_from_slice(&self.value[t * NX..(t + 1) * NX]);
        r.status.copy_from_slice(&self.status[t * NX..(t + 1) * NX]);
        r
    }
    /// Birleşik `T × (NCH + NX)` değer tensörü (kanal kimlik sırasıyla).
    pub fn full_value(&self) -> Vec<u8> {
        interleave(&self.base.value, &self.value, self.len())
    }
    /// Birleşik `T × (NCH + NX)` durum tensörü.
    pub fn full_status(&self) -> Vec<u8> {
        interleave(&self.base.status, &self.status, self.len())
    }
}

fn interleave(a: &[u8], b: &[u8], t: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(t * NCH_V2);
    for i in 0..t {
        out.extend_from_slice(&a[i * NCH..(i + 1) * NCH]);
        out.extend_from_slice(&b[i * NX..(i + 1) * NX]);
    }
    out
}

impl Tokenizer {
    /// Faz 2 plan özeti.
    pub fn plan_hash_v2(&self, opts: ExtOptions) -> String {
        plan_hash_v2(self, opts)
    }

    /// Kimlik dizisini Faz 2 gözlemcisiyle oynatır: Faz 1 tensörleri + ek tensörler.
    pub fn observe_ids_ext(&self, ids: &[u32], finish: bool, opts: ExtOptions) -> (Vec<u8>, Vec<u8>, ObsOut, Vec<u8>, Vec<u8>, ExtOut) {
        let mut ob = Observer2::new(opts);
        let mut out = ObsOut::default();
        let mut xo = ExtOut::default();
        let mut value = Vec::with_capacity(ids.len() * NCH);
        let mut status = Vec::with_capacity(ids.len() * NCH);
        let mut xv = Vec::with_capacity(ids.len() * NX);
        let mut xs = Vec::with_capacity(ids.len() * NX);
        for &id in ids {
            let (r, r2) = ob.observe(self.vocab(), id, &mut out, &mut xo);
            value.extend_from_slice(&r.value);
            status.extend_from_slice(&r.status);
            xv.extend_from_slice(&r2.value);
            xs.extend_from_slice(&r2.status);
        }
        if finish {
            ob.finish(self.vocab(), &mut out, &mut xo);
        }
        (value, status, out, xv, xs, xo)
    }

    /// Faz 2 vektörleri: `base` alanı [`Tokenizer::encode_vectors`] ile bit bit aynıdır.
    pub fn encode_vectors_ext(&self, bytes: &[u8], vopts: VectorOptions, opts: ExtOptions) -> VectorsExt {
        let o = self.encode_offsets(bytes);
        let mut ids = Vec::with_capacity(o.ids.len() + 2);
        let mut start = Vec::with_capacity(o.ids.len() + 2);
        let mut end = Vec::with_capacity(o.ids.len() + 2);
        if vopts.bos {
            ids.push(BOS);
            start.push(0);
            end.push(0);
        }
        ids.extend_from_slice(&o.ids);
        start.extend_from_slice(&o.start);
        end.extend_from_slice(&o.end);
        if vopts.eos {
            let n = bytes.len() as u64;
            ids.push(EOS);
            start.push(n);
            end.push(n);
        }
        let (value, status, obs, xv, xs, ext) = self.observe_ids_ext(&ids, true, opts);
        VectorsExt { base: crate::encoder::Vectors { ids, start, end, value, status, obs }, value: xv, status: xs, ext }
    }
}

// ---------------------------------------------------------------------------
// Faz 2 akışı
// ---------------------------------------------------------------------------

/// Faz 2 checkpoint türü (Faz 1: 3).
pub const CKPT_KIND_V2: u8 = 4;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct State2 {
    base: serde_json::Value,
    obs: Observer2,
    obs_tokens: u64,
}

/// Bir `observe_token` çağrısının Faz 2 sonucu.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Observed2 {
    pub row: Row,
    pub row2: Row2,
    pub out: ObsOut,
    pub ext: ExtOut,
}

/// Faz 2 akışı: kodlama Faz 1 [`Stream`] ile (değişmeden), gözlem [`Observer2`] ile.
#[derive(Clone)]
pub struct Stream2 {
    base: Stream,
    tok: Tokenizer,
    obs: Observer2,
    obs_tokens: u64,
}

impl Stream2 {
    pub fn new(tok: &Tokenizer, opts: StreamOptions, ext: ExtOptions) -> Stream2 {
        Stream2 { base: Stream::new(tok, opts), tok: tok.clone(), obs: Observer2::new(ext), obs_tokens: 0 }
    }
    pub fn push_bytes(&mut self, data: &[u8], out: &mut Vec<u32>) -> Result<()> {
        self.base.push_bytes(data, out)
    }
    pub fn finish_document(&mut self, out: &mut Vec<u32>) -> Result<()> {
        self.base.finish_document(out)
    }
    pub fn observe_token(&mut self, id: u32) -> Observed2 {
        let mut out = ObsOut::default();
        let mut ext = ExtOut::default();
        let (row, row2) = self.obs.observe(self.tok.vocab(), id, &mut out, &mut ext);
        self.obs_tokens += 1;
        Observed2 { row, row2, out, ext }
    }
    pub fn observe_finish(&mut self) -> (ObsOut, ExtOut) {
        let mut out = ObsOut::default();
        let mut ext = ExtOut::default();
        self.obs.finish(self.tok.vocab(), &mut out, &mut ext);
        (out, ext)
    }
    pub fn reset_document(&mut self) {
        let opts = self.obs.opts;
        self.base.reset_document();
        self.obs = Observer2::new(opts);
        self.obs_tokens = 0;
    }
    pub fn tokens_observed(&self) -> u64 {
        self.obs_tokens
    }
    pub fn base(&self) -> &Stream {
        &self.base
    }
    pub fn branch(&self) -> Stream2 {
        self.clone()
    }

    /// Faz 2 checkpoint zarfı: tür 4, plan özeti [`plan_hash_v2`].
    pub fn checkpoint(&self) -> Vec<u8> {
        let st = State2 { base: self.base.state_value(), obs: self.obs.clone(), obs_tokens: self.obs_tokens };
        let json = serde_json::to_vec(&st).expect("durum serileşir");
        let mut out = Vec::with_capacity(json.len() + 128);
        out.extend_from_slice(CKPT_MAGIC);
        out.extend_from_slice(&CKPT_VERSION.to_le_bytes());
        out.push(CKPT_KIND_V2);
        for h in [self.tok.vocab().hash().to_string(), plan_hash_v2(&self.tok, self.obs.opts)] {
            out.extend_from_slice(&unhex(&h).expect("onaltılık özet"));
        }
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&json);
        let sum = unhex(&sha256_hex(&out)).unwrap();
        out.extend_from_slice(&sum);
        out
    }

    /// Checkpoint'ten geri yükler; tür, sözlük ve Faz 2 plan özeti tutmalıdır.
    pub fn restore(tok: &Tokenizer, data: &[u8], ext: ExtOptions) -> Result<Stream2> {
        let bad = |m: &str| EnError::Checkpoint(m.to_string());
        if data.len() < 8 + 4 + 1 + 64 + 4 + 32 || &data[..8] != CKPT_MAGIC {
            return Err(bad("checkpoint zarfı değil"));
        }
        let (body, sum) = data.split_at(data.len() - 32);
        if unhex(&sha256_hex(body)).unwrap() != sum {
            return Err(bad("bütünlük özeti tutmuyor (bozuk checkpoint)"));
        }
        let ver = u32::from_le_bytes(body[8..12].try_into().unwrap());
        if ver != CKPT_VERSION {
            return Err(bad(&format!("desteklenmeyen checkpoint sürümü {ver}")));
        }
        if body[12] != CKPT_KIND_V2 {
            return Err(bad(&format!("checkpoint türü {} (Faz 2 türü {CKPT_KIND_V2} bekleniyor)", body[12])));
        }
        let mut p = 13;
        let want = [tok.vocab().hash().to_string(), plan_hash_v2(tok, ext)];
        for (i, w) in want.iter().enumerate() {
            if body[p..p + 32] != unhex(w).unwrap()[..] {
                return Err(bad(&format!("{} özeti uyuşmuyor", ["sözlük", "Faz 2 plan"][i])));
            }
            p += 32;
        }
        let n = u32::from_le_bytes(body[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        if p + n != body.len() {
            return Err(bad("uzunluk alanı tutarsız"));
        }
        let st: State2 = serde_json::from_slice(&body[p..p + n]).map_err(|e| bad(&e.to_string()))?;
        if st.obs.opts != ext {
            return Err(bad("Faz 2 seçenekleri uyuşmuyor"));
        }
        let base = Stream::from_state_value(tok, st.base)?;
        Ok(Stream2 { base, tok: tok.clone(), obs: st.obs, obs_tokens: st.obs_tokens })
    }
}

impl PartialEq for Stream2 {
    fn eq(&self, o: &Self) -> bool {
        self.base == o.base && self.obs == o.obs && self.obs_tokens == o.obs_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_v2_appends_after_phase1() {
        let all = channels_v2();
        assert_eq!(all.len(), NCH_V2);
        for (i, c) in all.iter().enumerate() {
            assert_eq!(c.id as usize, i);
        }
        assert_eq!(&all[..NCH].iter().map(|c| c.name).collect::<Vec<_>>(), &CHANNELS.iter().map(|c| c.name).collect::<Vec<_>>());
        assert!(EXT_CHANNELS.iter().all(|c| c.namespace() == "en" && c.since == "2"));
        assert_ne!(registry_hash_v2(), registry_hash());
    }

    #[test]
    fn dep_bucket_edges() {
        assert_eq!([1, 2, 3, 4, 5, 8, 9, 100].map(dep::bucket), [1, 2, 3, 3, 4, 4, 5, 5]);
        assert_eq!(dep::pack(dep::NSUBJ, dep::H_RIGHT) & dep::LABEL_MASK, dep::NSUBJ);
    }
}
