//! Ağırlıklı çoklu aday demeti ve kalibre belirsizlik kovası (plan 09, plan 14).
//!
//! Faz 1 belirsizliği değer içinde **sınıf** olarak tutar (`NOUN|VERB`, `past|pp`). Bu modül her
//! sınıfı birlikte seçilmiş **tam okumalara** açar (POS + fiil biçimi + çekim türü + isim sayısı):
//! `flies` → `NOUN·PL` / `VERB·PRES3SG`; bağımsız en iyi değerler birleştirilip sözlükte olmayan
//! bir okuma yaratılmaz.
//!
//! * Demet sabit boyutludur ([`K`]); ağırlıklar sabit noktalıdır ve **kütle korunur**:
//!   `Σ w + pruned == SCALE` (en büyük kalan yuvarlaması). Budanan okumaların kütlesi
//!   `pruned` alanında ayrıca taşınır, kalan adaylara yeniden ölçeklenip gizlenmez.
//! * Durum bağlantısı: tek aday ve budama yok → `Known`; ≥ 2 aday → `Ambiguous`; okuma yok
//!   (bütün kütle bilinmiyor) → `Unknown`; açık birim → satırda `Pending` (gözlemci).
//! * Ağırlıklar: okuma öncülü × nedensel sol bağlam çarpanı ([`ctx`] kovası). Gömülü kalibrasyon
//!   tablosu (`data/cand-calib-v1.json`) varsa `(sınıf, çekim, biçim, bağlam)` imzası için
//!   öğretmen etiketli sayımlarla düzeltilir ve `CALIBRATED` bayrağı konur; yoksa sıra skoru
//!   olarak işaretlenir (kalibre değil).

use crate::analyze::{u, Analysis, NU};
use crate::ext::UnitInfo;
use crate::hash::sha256_hex;
use crate::paradigm::ProdReading;
use crate::registry::{morph as mf, pos, vf, Status};
use crate::scan::PieceKind;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Demet boyutu.
pub const K: usize = 4;
/// Toplam kütle (sabit nokta).
pub const SCALE: u32 = 65_535;

pub const CAND_RULES: &str =
    "cand-v1: readings = POS class x verbform class expansion (S_AMBIG -> PL/PRES3SG); prior x causal left-context \
multiplier; optional teacher-calibrated count table (alpha smoothing); largest-remainder fixed point, sum(w)+pruned == 65535; K=4";

/// Tam okuma.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Cand {
    pub pos: u8,
    pub vf: u8,
    pub morph: u8,
    pub nominal: u8,
}

/// Kaynak bayrakları.
pub mod src {
    pub const NONE: u8 = 0;
    pub const LEXICON: u8 = 1;
    pub const CONTEXT: u8 = 2;
    pub const PROD: u8 = 3;
    pub const REPAIR: u8 = 4;
    pub const KIND_MASK: u8 = 0x0F;
    pub const CALIBRATED: u8 = 0x80;
}

/// Belirsizlik kovaları (en iyi adayın olasılığı).
pub mod bucket {
    pub const CERTAIN: u8 = 0;
    pub const HIGH: u8 = 1;
    pub const MID_HIGH: u8 = 2;
    pub const MID: u8 = 3;
    pub const LOW: u8 = 4;
    pub const VERY_LOW: u8 = 5;
    pub const UNKNOWN: u8 = 7;
    pub fn of(p: f64) -> u8 {
        if p >= 0.99 {
            CERTAIN
        } else if p >= 0.9 {
            HIGH
        } else if p >= 0.75 {
            MID_HIGH
        } else if p >= 0.6 {
            MID
        } else if p >= 0.45 {
            LOW
        } else {
            VERY_LOW
        }
    }
}

/// Sol bağlam kovaları (nedensel: yalnız önceki birim).
pub mod ctx {
    pub const START: u8 = 0;
    pub const DET: u8 = 1;
    pub const ADJ: u8 = 2;
    pub const SUBJ: u8 = 3;
    pub const MODAL_TO: u8 = 4;
    pub const BE: u8 = 5;
    pub const HAVE: u8 = 6;
    pub const ADP: u8 = 7;
    pub const VERB: u8 = 8;
    pub const OTHER: u8 = 9;
    /// Önceki birim isim/zamir (özne adayı ya da ilgi cümlesi başı).
    pub const NOMINAL: u8 = 10;
    pub const N: u8 = 11;
}

/// Sabit boyutlu ağırlıklı aday demeti.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandSet {
    pub n: u8,
    pub c: [Cand; K],
    pub w: [u16; K],
    pub pruned: u16,
    pub bucket: u8,
    pub source: u8,
}

impl CandSet {
    /// Uygulanamaz (sözcük olmayan birim).
    pub fn inapplicable() -> CandSet {
        CandSet::default()
    }
    pub fn is_applicable(&self) -> bool {
        self.n > 0 || self.pruned > 0
    }
    /// Aday dağılımına bağlı durum.
    pub fn status(&self) -> Status {
        if !self.is_applicable() {
            Status::Inapplicable
        } else if self.n == 0 {
            Status::Unknown
        } else if self.n == 1 && self.pruned == 0 {
            Status::Known
        } else {
            Status::Ambiguous
        }
    }
    pub fn top(&self) -> Option<Cand> {
        (self.n > 0).then_some(self.c[0])
    }
    pub fn calibrated(&self) -> bool {
        self.source & src::CALIBRATED != 0
    }
    /// `en.cand` değeri.
    pub fn value(&self) -> u8 {
        (self.n & 7) | (self.bucket & 7) << 3 | if self.calibrated() { 0x40 } else { 0 } | if self.pruned > 0 { 0x80 } else { 0 }
    }
    /// Toplam kütle (her zaman `SCALE` ya da uygulanamazsa 0).
    pub fn mass(&self) -> u32 {
        self.w[..self.n as usize].iter().map(|&w| w as u32).sum::<u32>() + self.pruned as u32
    }
    /// Adaylar + budanmış kütle üzerinde Shannon entropisi (bit).
    pub fn entropy_bits(&self) -> f64 {
        let m = self.mass() as f64;
        if m == 0.0 {
            return 0.0;
        }
        self.w[..self.n as usize]
            .iter()
            .map(|&w| w as f64)
            .chain(std::iter::once(self.pruned as f64))
            .filter(|&w| w > 0.0)
            .map(|w| -(w / m) * (w / m).log2())
            .sum()
    }
    /// POS marjinali (aynı POS'lu okumaların kütlesi toplanır; toplam korunur).
    pub fn pos_marginal(&self) -> Vec<(u8, u32)> {
        let mut out: Vec<(u8, u32)> = Vec::new();
        for i in 0..self.n as usize {
            match out.iter_mut().find(|x| x.0 == self.c[i].pos) {
                Some(x) => x.1 += self.w[i] as u32,
                None => out.push((self.c[i].pos, self.w[i] as u32)),
            }
        }
        out
    }
    /// Olasılık olarak ağırlıklar (budanmış kütle dahil değil).
    pub fn probs(&self) -> Vec<f64> {
        self.w[..self.n as usize].iter().map(|&w| w as f64 / SCALE as f64).collect()
    }
}

/// POS sınıfının bileşenleri.
pub fn pos_parts(p: u8) -> &'static [u8] {
    use pos::*;
    match p {
        NOUN_VERB => &[NOUN, VERB],
        ADJ_NOUN => &[ADJ, NOUN],
        ADV_ADJ => &[ADV, ADJ],
        ADP_SCONJ => &[ADP, SCONJ],
        DET_PRON => &[DET, PRON],
        AUX_VERB => &[AUX, VERB],
        PROPN_NOUN => &[PROPN, NOUN],
        VERB_ADJ => &[VERB, ADJ],
        ADP_ADV => &[ADP, ADV],
        DET_PRON_SCONJ => &[DET, PRON, SCONJ],
        PART_ADP => &[PART, ADP],
        PROPN_VERB => &[PROPN, VERB],
        AUX_NOUN => &[AUX, NOUN],
        PROPN_AUX => &[PROPN, AUX],
        NOUN_VERB_ADJ => &[NOUN, VERB, ADJ],
        ADV_SCONJ => &[ADV, SCONJ],
        PRON_ADV => &[PRON, ADV],
        VERB_ADP => &[VERB, ADP],
        PROPN_ADJ => &[PROPN, ADJ],
        AUX_PART => &[AUX, PART],
        X => &[X],
        NOUN => &[NOUN],
        PROPN => &[PROPN],
        VERB => &[VERB],
        AUX => &[AUX],
        ADJ => &[ADJ],
        ADV => &[ADV],
        PRON => &[PRON],
        DET => &[DET],
        ADP => &[ADP],
        CCONJ => &[CCONJ],
        SCONJ => &[SCONJ],
        PART => &[PART],
        NUM => &[NUM],
        INTJ => &[INTJ],
        PUNCT => &[PUNCT],
        _ => &[SYM],
    }
}

/// Fiil biçimi sınıfının bileşenleri.
pub fn vf_parts(v: u8) -> &'static [u8] {
    use vf::*;
    match v {
        PAST_PP => &[PAST, PASTPART],
        BASE_PAST_PP => &[BASE, PAST, PASTPART],
        BASE_PP => &[BASE, PASTPART],
        BASE_PAST => &[BASE, PAST],
        NONE => &[NONE],
        BASE => &[BASE],
        PRES3SG => &[PRES3SG],
        PAST => &[PAST],
        PASTPART => &[PASTPART],
        _ => &[PRESPART],
    }
}

/// Etkin fiil biçimi (`Inapplicable` → `NONE`).
fn eff_vf(val: &[u8; NU], st: &[u8; NU]) -> u8 {
    if st[u::VF] == Status::Inapplicable as u8 {
        vf::NONE
    } else {
        val[u::VF]
    }
}

/// Birim değerlerinden deterministik sıralı tam okumalar (en çok `pos × biçim`).
pub fn readings(val: &[u8; NU], st: &[u8; NU]) -> Vec<Cand> {
    let p = val[u::POS];
    let m = val[u::MORPH];
    let kind = m & mf::KIND_MASK;
    let v = eff_vf(val, st);
    let nominal = if st[u::NOMINAL] == Status::Inapplicable as u8 { 0 } else { val[u::NOMINAL] };
    let mut out = Vec::new();
    for &c in pos_parts(p) {
        match c {
            pos::VERB | pos::AUX => {
                let parts = if v == vf::NONE && c == pos::VERB { &[vf::BASE][..] } else { vf_parts(v) };
                for &f in parts {
                    let mk = if kind == mf::S_AMBIG { (m & !mf::KIND_MASK) | mf::PRES3SG } else { m };
                    out.push(Cand { pos: c, vf: f, morph: mk, nominal: 0 });
                }
            }
            pos::NOUN | pos::PROPN => {
                let mk = if kind == mf::S_AMBIG { (m & !mf::KIND_MASK) | mf::PL } else { m };
                let nm = if kind == mf::S_AMBIG { crate::registry::nominal::PL } else { nominal & !crate::registry::nominal::INVARIANT };
                out.push(Cand { pos: c, vf: vf::NONE, morph: mk, nominal: nm });
            }
            _ => out.push(Cand { pos: c, vf: vf::NONE, morph: if kind == mf::S_AMBIG { m & !mf::KIND_MASK } else { m }, nominal: 0 }),
        }
    }
    out
}

/// Bağlamsız okuma öncülü (sıra skoru; olasılık değil).
fn prior(c: &Cand) -> f64 {
    let k = c.morph & mf::KIND_MASK;
    let base = match c.pos {
        pos::NOUN => 1.0,
        pos::PROPN => 0.9,
        pos::VERB => 0.8,
        pos::AUX => 1.3,
        pos::ADJ => 0.6,
        pos::ADV => 0.6,
        pos::PRON => 0.8,
        pos::DET => 1.0,
        pos::ADP => 1.0,
        pos::SCONJ => 0.5,
        pos::PART => 1.0,
        _ => 0.5,
    };
    let f = match (c.pos, c.vf) {
        (pos::VERB | pos::AUX, vf::PASTPART) => 0.8,
        _ => 1.0,
    };
    let mk = match (c.pos, k) {
        (pos::ADJ, mf::ED) => 0.4,
        (pos::ADJ, mf::ING) => 0.3,
        (pos::NOUN, mf::ING) => 0.5,
        _ => 1.0,
    };
    base * f * mk
}

/// Nedensel sol bağlam çarpanı.
fn ctx_mult(c: &Cand, cx: u8) -> f64 {
    use pos::*;
    match cx {
        ctx::DET => match c.pos {
            NOUN => 4.0,
            ADJ | PROPN => 2.0,
            ADV => 0.5,
            VERB => 0.08,
            AUX => 0.05,
            _ => 1.0,
        },
        ctx::ADJ => match c.pos {
            NOUN => 3.0,
            VERB => 0.15,
            AUX => 0.1,
            _ => 1.0,
        },
        ctx::SUBJ => match (c.pos, c.vf) {
            (VERB | AUX, vf::PASTPART | vf::PRESPART) => 0.2,
            (VERB | AUX, _) => 4.0,
            (NOUN, _) => 0.15,
            (ADJ, _) => 0.3,
            _ => 1.0,
        },
        ctx::MODAL_TO => match (c.pos, c.vf) {
            (VERB, vf::BASE) => 8.0,
            (AUX, vf::BASE) => 4.0,
            (VERB | AUX, _) => 0.1,
            (NOUN, _) => 0.1,
            (ADJ, _) => 0.3,
            _ => 1.0,
        },
        ctx::BE => match (c.pos, c.vf) {
            (VERB, vf::PRESPART | vf::PASTPART) => 4.0,
            (ADJ, _) => 2.0,
            (VERB | AUX, _) => 0.05,
            (NOUN, _) => 0.5,
            _ => 1.0,
        },
        ctx::HAVE => match (c.pos, c.vf) {
            (VERB | AUX, vf::PASTPART) => 8.0,
            (VERB | AUX, _) => 0.1,
            (NOUN, _) => 0.7,
            _ => 1.0,
        },
        ctx::ADP => match (c.pos, c.vf) {
            (NOUN, _) => 3.0,
            (PROPN, _) => 2.0,
            (VERB, vf::PRESPART) => 1.5,
            (VERB | AUX, _) => 0.1,
            _ => 1.0,
        },
        ctx::VERB => match c.pos {
            NOUN => 1.5,
            ADJ => 1.2,
            ADV => 1.3,
            ADP => 1.2,
            VERB | AUX => 0.4,
            _ => 1.0,
        },
        ctx::NOMINAL => match (c.pos, c.vf) {
            (VERB | AUX, vf::PRES3SG | vf::PAST) => 2.0,
            (VERB, vf::BASE) => 1.2,
            (NOUN, _) => 0.6,
            (DET, _) => 0.3,
            (PRON, _) => 1.5,
            (SCONJ, _) => 1.2,
            _ => 1.0,
        },
        ctx::START => match (c.pos, c.vf) {
            (VERB, vf::BASE) => 1.1,
            (PROPN, _) => 1.2,
            _ => 1.0,
        },
        _ => 1.0,
    }
}

// ---------------------------------------------------------------------------
// Kalibrasyon tablosu
// ---------------------------------------------------------------------------

const CALIB_JSON: &str = include_str!("../data/cand-calib-v1.json");

/// Kalibrasyon dosyası (`english calibrate` üretir).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CalibFile {
    pub version: String,
    pub source: String,
    pub alpha: f64,
    pub min_total: u32,
    #[serde(default)]
    pub docs: u64,
    #[serde(default)]
    pub units: u64,
    /// `(pos sınıfı, çekim türü, etkin biçim, bağlam, okuma sırasıyla sayımlar)`.
    pub entries: Vec<(u8, u8, u8, u8, Vec<u32>)>,
}

/// Kalibrasyon tablosu (gömülü ya da `english calibrate` değerlendirmesi için bellekte).
#[derive(Clone, Debug, Default)]
pub struct Calib {
    alpha: f64,
    min_total: u32,
    map: FxHashMap<(u8, u8, u8, u8), Vec<u32>>,
}

impl Calib {
    pub fn from_file(f: &CalibFile) -> Calib {
        Calib {
            alpha: f.alpha.max(0.0),
            min_total: f.min_total,
            map: f.entries.iter().map(|(a, b, c, d, e)| ((*a, *b, *c, *d), e.clone())).collect(),
        }
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    /// Ham skorlardan (öncül × bağlam) olasılıklar; imza tabloda yeterli sayımla varsa kalibre edilir.
    /// Dönüş: `(olasılıklar, kalibre mi)`.
    pub fn probs(&self, sig: (u8, u8, u8, u8), raw: &[f64]) -> (Vec<f64>, bool) {
        let rsum: f64 = raw.iter().sum::<f64>().max(1e-300);
        match self.map.get(&sig) {
            Some(cnt) if cnt.len() == raw.len() && cnt.iter().sum::<u32>() >= self.min_total.max(1) => {
                let tot: f64 = cnt.iter().map(|&c| c as f64).sum();
                (cnt.iter().zip(raw).map(|(&c, &r)| (c as f64 + self.alpha * r / rsum) / (tot + self.alpha)).collect(), true)
            }
            _ => (raw.iter().map(|r| r / rsum).collect(), false),
        }
    }
}

/// Gömülü kalibrasyon tablosu.
pub fn calib() -> &'static Calib {
    static C: OnceLock<Calib> = OnceLock::new();
    C.get_or_init(|| Calib::from_file(&serde_json::from_str(CALIB_JSON).unwrap_or_default()))
}

/// Sözlük okumaları ve kalibrasyonsuz ham skorları (`öncül × sol bağlam`); öğretmen ve kalibrasyon
/// bu ham skorları kullanır (gömülü tablodan bağımsız, döngüsel değil).
pub fn raw_scores(val: &[u8; NU], st: &[u8; NU], cx: u8) -> Vec<(Cand, f64)> {
    readings(val, st).into_iter().map(|c| (c, prior(&c) * ctx_mult(&c, cx))).collect()
}

/// Gömülü kalibrasyon tablosunun özeti (Faz 2 plan özetine girer).
pub fn calib_hash() -> String {
    sha256_hex(CALIB_JSON.as_bytes())
}

/// Gömülü tablo bilgisi: `(sürüm, kaynak, girdi sayısı)`.
pub fn calib_info() -> (String, String, usize) {
    let f: CalibFile = serde_json::from_str(CALIB_JSON).unwrap_or_default();
    (f.version, f.source, f.entries.len())
}

/// Okuma imzası (kalibrasyon anahtarı).
pub fn signature(val: &[u8; NU], st: &[u8; NU], cx: u8) -> (u8, u8, u8, u8) {
    (val[u::POS], val[u::MORPH] & mf::KIND_MASK, eff_vf(val, st), cx)
}

/// Kalibrasyon sayacı: öğretmen seçimlerini imza başına sayar.
#[derive(Default)]
pub struct Calibrator {
    pub counts: FxHashMap<(u8, u8, u8, u8), Vec<u32>>,
    pub docs: u64,
    pub units: u64,
}

impl Calibrator {
    pub fn add(&mut self, sig: (u8, u8, u8, u8), n_readings: usize, chosen: usize) {
        if n_readings < 2 || chosen >= n_readings {
            return;
        }
        let e = self.counts.entry(sig).or_insert_with(|| vec![0; n_readings]);
        if e.len() == n_readings {
            e[chosen] += 1;
            self.units += 1;
        }
    }
    pub fn merge(&mut self, o: Calibrator) {
        for (k, v) in o.counts {
            let e = self.counts.entry(k).or_insert_with(|| vec![0; v.len()]);
            if e.len() == v.len() {
                for (a, b) in e.iter_mut().zip(v) {
                    *a += b;
                }
            }
        }
        self.docs += o.docs;
        self.units += o.units;
    }
    pub fn to_file(&self, source: &str, alpha: f64, min_total: u32) -> CalibFile {
        let mut entries: Vec<(u8, u8, u8, u8, Vec<u32>)> =
            self.counts.iter().filter(|(_, v)| v.iter().sum::<u32>() >= min_total).map(|(k, v)| (k.0, k.1, k.2, k.3, v.clone())).collect();
        entries.sort();
        CalibFile { version: "cand-calib-v1".into(), source: source.into(), alpha, min_total, docs: self.docs, units: self.units, entries }
    }
}

// ---------------------------------------------------------------------------
// Demet kurma
// ---------------------------------------------------------------------------

/// En büyük kalan yuvarlaması: kütleler (`ws` + `rest`) toplamı tam `SCALE`.
fn quantize(ps: &[f64], rest: f64) -> (Vec<u16>, u16) {
    let total: f64 = ps.iter().sum::<f64>() + rest;
    let all: Vec<f64> =
        ps.iter().copied().chain(std::iter::once(rest)).map(|p| if total > 0.0 { p / total * SCALE as f64 } else { 0.0 }).collect();
    let mut q: Vec<u32> = all.iter().map(|x| x.floor() as u32).collect();
    let mut left = SCALE - q.iter().sum::<u32>();
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by(|&a, &b| {
        (all[b] - all[b].floor()).partial_cmp(&(all[a] - all[a].floor())).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
    });
    for &i in order.iter().cycle() {
        if left == 0 {
            break;
        }
        q[i] += 1;
        left -= 1;
    }
    let pruned = q.pop().unwrap_or(0);
    (q.into_iter().map(|x| x as u16).collect(), pruned as u16)
}

/// Okumalar + skorlar → demet (en iyi K, budanmış kütle ayrı).
pub fn from_scores(items: Vec<(Cand, f64)>, source: u8) -> CandSet {
    from_scores_rest(items, 0.0, source)
}

/// [`from_scores`] + doğrulanmamış tahminler için açık sınıf artığı (`extra` skor budanmış kütleye gider).
pub fn from_scores_rest(mut items: Vec<(Cand, f64)>, extra: f64, source: u8) -> CandSet {
    if items.is_empty() {
        return CandSet { n: 0, pruned: SCALE as u16, bucket: bucket::UNKNOWN, source, ..Default::default() };
    }
    // aynı okuma iki kez gelirse birleştir (sıra korunur)
    let mut uniq: Vec<(Cand, f64)> = Vec::with_capacity(items.len());
    for (c, s) in items.drain(..) {
        match uniq.iter_mut().find(|x| x.0 == c) {
            Some(x) => x.1 += s,
            None => uniq.push((c, s)),
        }
    }
    let total: f64 = uniq.iter().map(|x| x.1.max(0.0)).sum::<f64>() + extra.max(0.0);
    let mut idx: Vec<usize> = (0..uniq.len()).collect();
    idx.sort_by(|&a, &b| uniq[b].1.partial_cmp(&uniq[a].1).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let keep: Vec<usize> = idx.iter().copied().take(K).collect();
    let rest: f64 = idx.iter().skip(K).map(|&i| uniq[i].1.max(0.0)).sum::<f64>() + extra.max(0.0);
    let ps: Vec<f64> = keep.iter().map(|&i| uniq[i].1.max(0.0)).collect();
    let (w, pruned) = quantize(&ps, rest);
    let mut cs = CandSet { n: keep.len() as u8, pruned, source, ..Default::default() };
    for (j, &i) in keep.iter().enumerate() {
        cs.c[j] = uniq[i].0;
        cs.w[j] = w[j];
    }
    let top = if total > 0.0 { ps[0] / total } else { 0.0 };
    cs.bucket = if cs.n == 1 && cs.pruned == 0 { bucket::CERTAIN } else { bucket::of(top) };
    cs
}

/// Birim için demet: Faz 1 değerleri (+ onarım/üretken okumalar) ve sol bağlam kovası.
pub fn build(x: &UnitInfo, cx: u8, prod: &[ProdReading], repaired: Option<&Analysis>) -> CandSet {
    if !matches!(x.kind, PieceKind::Word | PieceKind::Clitic | PieceKind::Neg | PieceKind::Number) {
        return CandSet::inapplicable();
    }
    // onarılmış biçim varsa okumalar onun çözümlemesinden
    if let Some(a) = repaired {
        let st: [u8; NU] = a.st.map(|s| s as u8);
        let rs = readings(&a.val, &st);
        if !rs.is_empty() && a.pos() != pos::X {
            let items = rs.iter().map(|c| (*c, prior(c) * ctx_mult(c, cx))).collect();
            return from_scores(items, src::REPAIR);
        }
    }
    // sözlük dışı: üretken paradigma okumaları
    if x.is_oov() && !prod.is_empty() {
        let items: Vec<(Cand, f64)> = prod
            .iter()
            .map(|r| {
                (
                    Cand { pos: r.pos, vf: r.vf, morph: r.morph, nominal: 0 },
                    r.score * ctx_mult(&Cand { pos: r.pos, vf: r.vf, ..Default::default() }, cx),
                )
            })
            .collect();
        // hiçbir okuma sözlükle doğrulanmadıysa kütlenin bir kısmı açık sınıf artığıdır (aşırı güven yok)
        let extra = if prod.iter().any(|r| r.verified) { 0.0 } else { 0.5 * items.iter().map(|x| x.1).sum::<f64>() };
        return from_scores_rest(items, extra, src::PROD);
    }
    let rs = readings(&x.val, &x.st);
    if x.pos() == pos::X && x.pos_status() == Status::Unknown {
        return from_scores(Vec::new(), src::LEXICON);
    }
    if rs.len() <= 1 {
        return from_scores(rs.into_iter().map(|c| (c, 1.0)).collect(), src::LEXICON);
    }
    let sig = signature(&x.val, &x.st, cx);
    let raw: Vec<f64> = rs.iter().map(|c| prior(c) * ctx_mult(c, cx)).collect();
    let (scores, cal) = calib().probs(sig, &raw);
    let flag = if cal { src::CALIBRATED } else { 0 };
    let base = if cx == ctx::OTHER { src::LEXICON } else { src::CONTEXT };
    from_scores(rs.into_iter().zip(scores).collect(), base | flag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::nominal;

    fn st_all(s: Status) -> [u8; NU] {
        [s as u8; NU]
    }

    #[test]
    fn mass_is_conserved_exactly() {
        for n in 1..9usize {
            let items: Vec<(Cand, f64)> =
                (0..n).map(|i| (Cand { pos: i as u8 + 1, ..Default::default() }, 1.0 / (i as f64 + 1.3))).collect();
            let cs = from_scores(items, src::LEXICON);
            assert_eq!(cs.mass(), SCALE, "n={n}");
            assert_eq!(cs.n as usize, n.min(K));
            assert_eq!(cs.pruned > 0, n > K);
            assert!(cs.w[..cs.n as usize].windows(2).all(|w| w[0] >= w[1]));
            let h = cs.entropy_bits();
            assert!(h <= ((cs.n as f64) + 1.0).log2() + 1e-9);
            let marg: u32 = cs.pos_marginal().iter().map(|x| x.1).sum::<u32>() + cs.pruned as u32;
            assert_eq!(marg, SCALE);
        }
        let one = from_scores(vec![(Cand::default(), 3.0)], src::LEXICON);
        assert_eq!((one.status(), one.entropy_bits(), one.bucket), (Status::Known, 0.0, bucket::CERTAIN));
        let none = from_scores(vec![], src::LEXICON);
        assert_eq!((none.status(), none.mass(), none.bucket), (Status::Unknown, SCALE, bucket::UNKNOWN));
    }

    #[test]
    fn flies_reads_as_full_tuples() {
        let mut val = [0u8; NU];
        val[u::POS] = pos::NOUN_VERB;
        val[u::MORPH] = mf::S_AMBIG;
        val[u::NOMINAL] = nominal::PL;
        val[u::VF] = vf::PRES3SG;
        let rs = readings(&val, &st_all(Status::Ambiguous));
        assert_eq!(rs.len(), 2);
        assert_eq!((rs[0].pos, rs[0].morph & mf::KIND_MASK, rs[0].nominal), (pos::NOUN, mf::PL, nominal::PL));
        assert_eq!((rs[1].pos, rs[1].vf, rs[1].morph & mf::KIND_MASK), (pos::VERB, vf::PRES3SG, mf::PRES3SG));
        // isim okumasında üçüncü tekil, fiil okumasında çoğul yok (sözlükte olmayan okuma yaratılmaz)
        assert!(rs.iter().all(|c| !(c.pos == pos::NOUN && c.vf != vf::NONE) && !(c.pos == pos::VERB && c.nominal != 0)));
    }

    #[test]
    fn context_moves_mass_but_not_total() {
        let mut val = [0u8; NU];
        val[u::POS] = pos::NOUN_VERB;
        val[u::VF] = vf::BASE;
        let rs = readings(&val, &st_all(Status::Ambiguous));
        let after_det = from_scores(rs.iter().map(|c| (*c, prior(c) * ctx_mult(c, ctx::DET))).collect(), src::CONTEXT);
        let after_to = from_scores(rs.iter().map(|c| (*c, prior(c) * ctx_mult(c, ctx::MODAL_TO))).collect(), src::CONTEXT);
        assert_eq!(after_det.c[0].pos, pos::NOUN);
        assert_eq!(after_to.c[0].pos, pos::VERB);
        assert_eq!((after_det.mass(), after_to.mass()), (SCALE, SCALE));
    }
}
