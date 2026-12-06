//! Yalnız eğitim için belge düzeyi sözdizimi öğretmeni (`teacher-v1`) ve aday kalibrasyonu.
//!
//! Öğretmen **nedensel değildir**: bütün belgeyi görür, sağdan sola sözcük türü seçer ve nedensel
//! katmanın olaylarını (`DEP_ARC`, `RELABEL`, `CLAUSE_RETRACT`) geriye uygular. Çıktısı yalnız
//! KOKTEN2S'e **ek eğitim sütunları** olarak yazılır (`en.teacher_*`); çıkarım, akış ve
//! checkpoint yolları öğretmeni hiç çağırmaz (sıfır ek yük).
//!
//! Kalibrasyon hedefi öğretmen-v1'dir (altın UD verisi değil). Öğretmen, gömülü kalibrasyon
//! tablosundan bağımsız **ham** skorları (öncül × sol bağlam) kullanır; böylece tablo üretimi
//! döngüsel değildir ve aynı derlemde belirlenimcidir.

use crate::cand::{self, raw_scores, signature, src, Calib, CalibFile, Calibrator, Cand};
use crate::encoder::Tokenizer;
use crate::ext::{clause, dep, evk, xch, ExtOptions, VectorsExt};
use crate::registry::{pos, vf};
use crate::scan::PieceKind;
use crate::VectorOptions;
use rayon::prelude::*;
use serde::Serialize;

pub const TEACHER_RULES: &str = "teacher-v1: right-to-left POS choice over uncalibrated lexicon readings (prior x left ctx) x \
right-context table (next teacher POS); PROD/REPAIR units use their beam; causal heads + DEP_ARC/RELABEL applied backwards; \
CLAUSE_RETRACT spans demoted to the enclosing clause; training-only";

/// Baş yok.
pub const NONE_HEAD: u32 = u32::MAX;
/// Sözlük okuması yok (sözcük olmayan birim ya da üretken/onarım demeti).
pub const NO_READING: u8 = 255;

/// Birim başına öğretmen etiketleri (belge içi birim sırası).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TeacherOut {
    /// Kaba sözcük türü (`registry::pos`, 0..16).
    pub pos: Vec<u8>,
    /// Seçilen okumanın `cand::readings` sırasındaki yeri ([`NO_READING`]).
    pub reading: Vec<u8>,
    /// Seçilen okumanın nedensel demetteki yeri (`CandSet.c`; yoksa [`NO_READING`]).
    pub cand: Vec<u8>,
    pub dep: Vec<u8>,
    /// Belge içi mutlak baş birim ([`NONE_HEAD`]).
    pub head: Vec<u32>,
    pub clause: Vec<u8>,
}

impl TeacherOut {
    pub fn len(&self) -> usize {
        self.pos.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }
}

/// Öğretmen istatistikleri.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct TeacherStats {
    pub units: u64,
    pub lexical: u64,
    pub ambiguous: u64,
    /// Öğretmenin nedensel en olası okumadan farklı seçtiği birimler.
    pub changed: u64,
    pub heads_needed: u64,
    pub heads_resolved: u64,
}

impl TeacherStats {
    pub fn add(&mut self, o: &TeacherStats) {
        self.units += o.units;
        self.lexical += o.lexical;
        self.ambiguous += o.ambiguous;
        self.changed += o.changed;
        self.heads_needed += o.heads_needed;
        self.heads_resolved += o.heads_resolved;
    }
}

/// Sağ bağlam çarpanı: okuma `c`, sağdaki birimin öğretmen türü `np` (0 = belge/cümle sonu).
fn right_mult(c: &Cand, np: u8, nvf: u8) -> f64 {
    use pos::*;
    let end = np == X || np == PUNCT;
    let n_verb = matches!(np, VERB | AUX);
    let n_nom = matches!(np, NOUN | PROPN | NUM);
    match c.pos {
        NOUN | PROPN => match np {
            _ if end => 1.5,
            VERB | AUX => 2.0,
            ADP => 1.3,
            NOUN => 0.8,
            DET => 0.4,
            PRON => 0.5,
            ADJ => 0.7,
            _ => 1.0,
        },
        VERB => match np {
            DET => 3.0,
            PRON => 2.0,
            ADP | PART => 1.5,
            ADV => 1.3,
            NOUN | PROPN | NUM => 1.2,
            AUX => 0.3,
            VERB if matches!(nvf, vf::PASTPART | vf::PRESPART) && matches!(c.vf, vf::BASE | vf::PAST | vf::PRES3SG) => 0.8,
            VERB => 0.4,
            _ if end => 0.8,
            _ => 1.0,
        },
        ADJ => match np {
            NOUN | PROPN => 3.0,
            _ if end => 1.2,
            VERB | AUX => 0.4,
            DET => 0.3,
            _ => 1.0,
        },
        ADV => match np {
            VERB | ADJ | ADV => 1.5,
            _ if end => 1.2,
            DET => 0.8,
            _ => 1.0,
        },
        ADP => match np {
            DET | PRON | ADJ => 2.0,
            _ if n_nom => 2.0,
            VERB if nvf == vf::PRESPART => 1.0,
            _ if end => 0.3,
            _ => 1.0,
        },
        PART => {
            if end {
                2.0
            } else if np == DET {
                1.0
            } else {
                0.8
            }
        }
        DET => match np {
            NOUN | ADJ | NUM | PROPN => 3.0,
            _ if end || n_verb => 0.3,
            _ => 1.0,
        },
        PRON => match np {
            _ if n_verb => 2.0,
            _ if end => 1.5,
            NOUN => 0.3,
            _ => 1.0,
        },
        SCONJ => match np {
            DET | PRON | NOUN | PROPN => 1.5,
            _ if end => 0.3,
            _ => 1.0,
        },
        AUX => match np {
            VERB | ADV | ADJ | PART => 2.0,
            DET | NOUN => 0.8,
            _ => 1.0,
        },
        _ => 1.0,
    }
}

/// Bir birimin öğretmen girdisi: okumalar, skorlar, sözlük yolu mu.
fn choices(v: &VectorsExt, k: usize) -> (Vec<Cand>, Vec<f64>, bool) {
    let x = &v.ext.units[k];
    let b = &v.base.obs.units[k];
    let lexical_path = matches!(x.cand.source & src::KIND_MASK, src::LEXICON | src::CONTEXT) && x.cand.n >= 2;
    if lexical_path {
        let rs = raw_scores(&b.val, &b.st, x.ctx);
        if rs.len() >= 2 {
            let sum: f64 = rs.iter().map(|r| r.1).sum::<f64>().max(1e-300);
            return (rs.iter().map(|r| r.0).collect(), rs.iter().map(|r| r.1 / sum).collect(), true);
        }
    }
    let n = x.cand.n as usize;
    (x.cand.c[..n].to_vec(), x.cand.w[..n].iter().map(|&w| w as f64 / cand::SCALE as f64).collect(), false)
}

/// Belge için öğretmen etiketleri (+ isteğe bağlı kalibrasyon sayacı ve istatistik).
pub fn teach(v: &VectorsExt, mut cal: Option<&mut Calibrator>, stats: &mut TeacherStats) -> TeacherOut {
    let n = v.ext.units.len();
    debug_assert_eq!(n, v.base.obs.units.len());
    let mut out = TeacherOut {
        pos: vec![pos::X; n],
        reading: vec![NO_READING; n],
        cand: vec![NO_READING; n],
        dep: vec![dep::NONE; n],
        head: vec![NONE_HEAD; n],
        clause: vec![0; n],
    };
    stats.units += n as u64;
    // 1) sözcük türü: sağdan sola
    let mut next = (pos::X, vf::NONE);
    for k in (0..n).rev() {
        let x = &v.ext.units[k];
        let kind = PieceKind::from_u8(x.kind).unwrap_or(PieceKind::Punct);
        if kind == PieceKind::Punct {
            out.pos[k] = pos::PUNCT;
            next = (pos::PUNCT, vf::NONE);
            continue;
        }
        let (cs, ps, lexical_path) = choices(v, k);
        if cs.is_empty() {
            let p = cand::pos_parts(v.base.obs.units[k].val[crate::analyze::u::POS])[0];
            out.pos[k] = if kind == PieceKind::Number { pos::NUM } else { p };
            next = (out.pos[k], vf::NONE);
            continue;
        }
        stats.lexical += 1;
        let mut best = 0usize;
        let mut best_s = f64::MIN;
        for (j, c) in cs.iter().enumerate() {
            let s = ps[j] * right_mult(c, next.0, next.1);
            if s > best_s {
                best_s = s;
                best = j;
            }
        }
        let chosen = cs[best];
        if cs.len() >= 2 {
            stats.ambiguous += 1;
            if x.cand.top() != Some(chosen) {
                stats.changed += 1;
            }
        }
        out.pos[k] = chosen.pos;
        out.cand[k] = (0..x.cand.n as usize).find(|&j| x.cand.c[j] == chosen).map(|j| j as u8).unwrap_or(NO_READING);
        if lexical_path {
            out.reading[k] = best as u8;
            if let Some(c) = cal.as_deref_mut() {
                let b = &v.base.obs.units[k];
                c.add(signature(&b.val, &b.st, x.ctx), cs.len(), best);
            }
        }
        next = (chosen.pos, chosen.vf);
    }
    // 2) bağlılık: nedensel baş + olaylar geriye
    let base = v.ext.units.first().map(|u| u.unit).unwrap_or(0);
    for k in 0..n {
        let x = &v.ext.units[k];
        out.dep[k] = x.val[xch::DEP] & dep::LABEL_MASK;
        if x.head < 0 && (-(x.head as i64)) as usize <= k {
            out.head[k] = (k as i64 + x.head as i64) as u32;
        }
        out.clause[k] = x.val[xch::CLAUSE];
    }
    let idx = |u: u32, back: u32| -> Option<usize> {
        let a = u.checked_sub(base)?.checked_sub(back)? as usize;
        (a < n).then_some(a)
    };
    for e in &v.ext.events {
        let Some(d) = idx(e.unit, e.back) else { continue };
        let h = e.unit.checked_sub(base).map(|h| h as usize).filter(|&h| h < n);
        match e.kind {
            evk::DEP_ARC => {
                out.dep[d] = e.label;
                if let Some(h) = h {
                    out.head[d] = h as u32;
                }
            }
            evk::RELABEL => {
                out.dep[d] = e.label;
                if matches!(e.label, dep::COP | dep::COMPOUND) {
                    if let Some(h) = h {
                        out.head[d] = h as u32;
                    }
                }
            }
            evk::CLAUSE_RETRACT => {
                let end = h.unwrap_or(n).min(n);
                let parent = if d > 0 { out.clause[d - 1] & clause::TYPE_MASK } else { clause::MAIN };
                for c in out.clause[d..end].iter_mut() {
                    if *c & clause::TYPE_MASK == e.label {
                        let depth = ((*c >> clause::DEPTH_SHIFT) & 7).saturating_sub(1).max(1);
                        *c = clause::pack(parent.max(clause::MAIN), depth, false, false);
                    }
                }
            }
            _ => {}
        }
    }
    for k in 0..n {
        let kind = PieceKind::from_u8(v.ext.units[k].kind).unwrap_or(PieceKind::Punct);
        if matches!(kind, PieceKind::Word | PieceKind::Clitic | PieceKind::Neg | PieceKind::Number) && out.dep[k] != dep::ROOT {
            stats.heads_needed += 1;
            if out.head[k] != NONE_HEAD {
                stats.heads_resolved += 1;
            }
        }
    }
    out
}

impl Tokenizer {
    /// Faz 2 vektörleri + öğretmen etiketleri (yalnız eğitim).
    pub fn encode_teacher(&self, bytes: &[u8], vopts: VectorOptions, opts: ExtOptions) -> (VectorsExt, TeacherOut) {
        let v = self.encode_vectors_ext(bytes, vopts, opts);
        let t = teach(&v, None, &mut TeacherStats::default());
        (v, t)
    }
}

// ---------------------------------------------------------------------------
// Kalibrasyon üretimi ve değerlendirmesi
// ---------------------------------------------------------------------------

/// Kalibrasyon raporu (değerlendirme yarısında öğretmen-v1'e karşı).
#[derive(Clone, Debug, Default, Serialize)]
pub struct CalibReport {
    pub train_docs: u64,
    pub eval_docs: u64,
    pub train_units: u64,
    pub eval_units: u64,
    pub entries: usize,
    /// Kalibrasyon girdisi bulunan değerlendirme birimleri oranı.
    pub coverage: f64,
    pub acc_raw: f64,
    pub acc_cal: f64,
    /// Beklenen kalibrasyon hatası (10 kova, en olası okumanın güveni).
    pub ece_raw: f64,
    pub ece_cal: f64,
    /// Öğretmen okumasının ortalama negatif log olasılığı (nat).
    pub nll_raw: f64,
    pub nll_cal: f64,
    pub teacher: TeacherStats,
    pub seconds: f64,
}

/// Değerlendirme örneği: imza, ham skorlar, öğretmen seçimi.
struct Sample {
    sig: (u8, u8, u8, u8),
    raw: Vec<f64>,
    chosen: usize,
}

fn metrics(samples: &[Sample], table: Option<&Calib>) -> (f64, f64, f64, f64) {
    const BINS: usize = 10;
    let mut conf = [0f64; BINS];
    let mut acc = [0f64; BINS];
    let mut cnt = [0u64; BINS];
    let (mut hit, mut nll, mut covered) = (0u64, 0f64, 0u64);
    for s in samples {
        let (ps, cal) = match table {
            Some(t) => t.probs(s.sig, &s.raw),
            None => {
                let sum: f64 = s.raw.iter().sum::<f64>().max(1e-300);
                (s.raw.iter().map(|r| r / sum).collect(), false)
            }
        };
        covered += cal as u64;
        let (top, pt) = ps.iter().enumerate().fold((0, f64::MIN), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
        let ok = top == s.chosen;
        hit += ok as u64;
        nll -= ps[s.chosen].max(1e-12).ln();
        let b = ((pt * BINS as f64) as usize).min(BINS - 1);
        conf[b] += pt;
        acc[b] += ok as u64 as f64;
        cnt[b] += 1;
    }
    let n = samples.len().max(1) as f64;
    let ece: f64 = (0..BINS).map(|b| if cnt[b] == 0 { 0.0 } else { (acc[b] - conf[b]).abs() / n }).sum();
    (hit as f64 / n, ece, nll / n, covered as f64 / n)
}

/// Öğretmen-v1'e karşı kalibrasyon tablosu üretir: çift sıralı belgeler eğitim, tek sıralılar
/// değerlendirme. Dönüş: (tablo, rapor).
pub fn calibrate(tok: &Tokenizer, docs: &[Vec<u8>], alpha: f64, min_total: u32) -> (CalibFile, CalibReport) {
    let t0 = std::time::Instant::now();
    let vopts = VectorOptions { bos: false, eos: true };
    let opts = ExtOptions::default();
    let per: Vec<(Calibrator, Vec<Sample>, TeacherStats, bool)> = docs
        .par_iter()
        .enumerate()
        .map(|(i, d)| {
            let train = i % 2 == 0;
            let v = tok.encode_vectors_ext(d, vopts, opts);
            let mut st = TeacherStats::default();
            let mut cal = Calibrator::default();
            let t = teach(&v, train.then_some(&mut cal), &mut st);
            let mut samples = Vec::new();
            if !train {
                for k in 0..t.len() {
                    if t.reading[k] == NO_READING {
                        continue;
                    }
                    let (x, b) = (&v.ext.units[k], &v.base.obs.units[k]);
                    let rs = raw_scores(&b.val, &b.st, x.ctx);
                    samples.push(Sample {
                        sig: signature(&b.val, &b.st, x.ctx),
                        raw: rs.iter().map(|r| r.1).collect(),
                        chosen: t.reading[k] as usize,
                    });
                }
            }
            cal.docs = train as u64;
            (cal, samples, st, train)
        })
        .collect();
    let mut cal = Calibrator::default();
    let mut samples = Vec::new();
    let mut rep = CalibReport::default();
    for (c, s, st, train) in per {
        if train {
            rep.train_docs += 1;
        } else {
            rep.eval_docs += 1;
        }
        cal.merge(c);
        samples.extend(s);
        rep.teacher.add(&st);
    }
    let file = cal.to_file("teacher-v1", alpha, min_total);
    let table = Calib::from_file(&file);
    rep.train_units = cal.units;
    rep.eval_units = samples.len() as u64;
    rep.entries = file.entries.len();
    let (a0, e0, l0, _) = metrics(&samples, None);
    let (a1, e1, l1, cov) = metrics(&samples, Some(&table));
    (rep.acc_raw, rep.ece_raw, rep.nll_raw) = (a0, e0, l0);
    (rep.acc_cal, rep.ece_cal, rep.nll_cal, rep.coverage) = (a1, e1, l1, cov);
    rep.seconds = t0.elapsed().as_secs_f64();
    (file, rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teacher_resolves_right_context_and_heads() {
        let tok = Tokenizer::builtin();
        let (v, t) = tok.encode_teacher(
            b"Time flies like an arrow. They record the record.",
            VectorOptions { bos: false, eos: true },
            ExtOptions::default(),
        );
        assert_eq!(t.len(), v.ext.units.len());
        // "record" (fiil, belirleyiciden önce) ve "record" (isim, noktadan önce)
        let words: Vec<String> = v
            .ext
            .units
            .iter()
            .map(|u| {
                String::from_utf8_lossy(&b"Time flies like an arrow. They record the record."[u.start as usize..u.end as usize])
                    .into_owned()
            })
            .collect();
        let r: Vec<usize> = words.iter().enumerate().filter(|w| w.1 == "record").map(|w| w.0).collect();
        assert_eq!(r.len(), 2);
        assert_eq!(t.pos[r[0]], pos::VERB);
        assert_eq!(t.pos[r[1]], pos::NOUN);
        // belirleyici "the" sağdaki isme bağlı
        let the = r[0] + 1;
        assert_eq!((t.dep[the], t.head[the]), (dep::DET, r[1] as u32));
        // öğretmen yalnız sol bağlamla verilen nedensel satırları değiştirmez
        let again = tok.encode_vectors_ext(
            b"Time flies like an arrow. They record the record.",
            VectorOptions { bos: false, eos: true },
            ExtOptions::default(),
        );
        assert_eq!(again, v);
    }
}
