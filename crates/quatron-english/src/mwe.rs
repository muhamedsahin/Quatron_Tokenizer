//! `en.mwe`: bitişik ve kesintili çok sözcüklü birimler, sabit pencereli nedensel bağlayıcı.
//!
//! * **Bitişik** kalıplar (`in spite of`, `look forward to`, `take place`): etkin kısmi eşleşme
//!   listesi en çok [`MAX_ACT`]; ilk ve iç sözcükler `Pending` (`BEGIN`/`INSIDE`), son sözcük
//!   kalıbı tamamlar (`END`, `MWE_BIND` olayı). Kalıp düşerse `MWE_ABORT` olayı.
//! * **Deyimsel fiil bağlayıcı** (`pick the heavy book up`, `turn it off`): sözlükteki bir fiil
//!   kapanınca en çok [`MAX_SLOT`] yuvadan biri açılır (`VERB_OPEN`, `Pending`). Pencere
//!   [`WINDOW`] sözcüktür; arada yalnız isim öbeği ögeleri (belirleyici, zamir, sıfat, isim, sayı)
//!   bulunabilir (`GAP`). `available_at` yalnız **tamamlayan parçacık** geldiğinde dolar
//!   (`PRT_BOUND` / `PRT_BOUND_DISC`, `MWE_BIND` olayı, fiile geriye uzaklık). Pencere parçacıksız
//!   kapanırsa `MWE_EXPIRE`. Bitişik parçacık aynı zamanda edat olabiliyorsa durum `Ambiguous`.

use crate::cand::Cand;
use crate::ext::{evk, mwe, ExtEvent, ExtOut, UnitInfo};
use crate::hash::Digest;
use crate::registry::{pos, Status};
use crate::scan::PieceKind;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub const MAX_ACT: usize = 8;
pub const MAX_SLOT: usize = 2;
/// Fiilden sonraki en çok sözcük (parçacık dahil).
pub const WINDOW: u8 = 6;

/// Deyimsel fiiller: `fiil parçacık,parçacık;`.
const PHRASAL: &str = "\
add up;back up,down,off,out;blow up,out,away;break down,up,out,off,in;bring up,back,down,in,out,about,along;burn down,out,up;\
call off,up,back,in,out;calm down;carry on,out,off;catch up,on;check in,out,up,off;cheer up;clean up,out;clear up,out,away;\
close down,up,off;come back,in,out,up,down,on,over,along,around,apart,through,across;count in,out;cross out,off;cut off,out,down,up,back;\
do up,over,away;drag on,out;drink up;drive off,away,back;drop off,out,by,in;dry up,out;eat up,out;empty out;end up;figure out;\
fill in,out,up;find out;fix up;follow up,through;get up,back,out,in,on,off,over,away,along,around,through,together,down,by;\
give up,back,in,out,away;go on,out,back,up,down,off,over,away,ahead,along,around,through,by;grow up;hand in,out,over,back,down;\
hang up,out,on,around;head off,out;hold on,up,back,off,out,down;hurry up;keep up,on,out,off,back,away,down;kick off,out;\
knock down,out,over,off;lay off,out,down;leave out,behind,off;let down,in,out,off;lie down;lift up,off;line up;lock up,out,in;\
log in,out,on,off;look up,after,out,over,around,back,forward;make up,out,over;mess up;mix up;move on,in,out,up,away,over;open up;\
pass out,on,away,up,by,over,around;pay back,off,up,out;pick up,out,on;plug in;point out;pull up,out,over,off,down,back,in,through;\
put on,off,out,up,down,away,back,together,forward,aside,through;read out,up;ring up,back;rip off,up;roll out,up,over,back;rule out;\
run out,away,over,up,off,down,through;save up;sell out,off;send back,out,off,in,up,away;set up,off,out,back,aside,down,in;\
settle down,in;shut down,up,off,out;sign up,in,out,off;sit down,up,back,in;slow down;sort out;speak up,out;split up;\
stand up,out,by,back,down;start over,up,out,off;stay up,in,out,on,away;step down,up,in,back,aside;switch on,off,over;\
take off,out,on,over,up,back,down,apart,away,in;talk over,back,down;tear up,down,apart,off;think over,through,up,back,ahead;\
throw away,out,up,off;tidy up;touch up,down;try on,out;turn on,off,up,down,around,over,in,out,away,back;use up;wake up;\
walk out,away,in,off,through;warm up;wash up,out,off,away;wear out,off,down;wind up,down;wipe out,off,up;work out,on,up,off;\
wrap up;write down,up,off,out,back";

/// Bitişik kalıplar: `sınıf:sözcükler|…` (`V:` öneki fiil lemması).
const PATTERNS: &str = "\
1:in spite of|1:because of|1:instead of|1:as well as|1:according to|1:due to|1:in order to|1:rather than|1:as soon as|1:so that|\
1:even though|1:even if|1:as if|1:as though|1:a lot of|1:lots of|1:in front of|1:on behalf of|1:with respect to|1:in addition to|\
1:as long as|1:at least|1:at all|1:of course|1:in fact|1:such as|1:each other|1:one another|1:no longer|1:kind of|1:sort of|\
1:in case|1:prior to|1:next to|1:apart from|1:out of|1:thanks to|1:now that|1:provided that|1:so as to|1:up to|1:along with|\
1:together with|1:as a result|1:in terms of|1:by means of|1:for example|1:for instance|1:in particular|1:at once|1:all of a sudden|\
1:at the same time|1:in general|1:as usual|1:by the way|1:in other words|1:on the other hand|1:at first|1:at last|1:no matter|\
1:more or less|1:as far as|1:in charge of|1:in favor of|1:in favour of|1:regardless of|1:on top of|1:in the end|1:ahead of|\
3:V:look forward to|3:V:get rid of|3:V:take care of|3:V:put up with|3:V:come up with|3:V:run out of|3:V:keep up with|\
3:V:catch up with|3:V:get along with|3:V:look up to|3:V:get away with|3:V:make up for|3:V:cut down on|3:V:look down on|\
3:V:go along with|3:V:check up on|3:V:face up to|3:V:stand up for|3:V:look out for|3:V:get back to|3:V:come down with|3:V:end up with|\
4:V:take place|4:V:make sure|4:V:take part|4:V:pay attention|4:V:make sense|4:V:take advantage of|4:V:make use of|\
4:V:take into account|4:V:make a decision|4:V:have a look|4:V:take a look|4:V:give rise to";

/// Parçacıklar.
pub const PARTICLES: &[&str] = &[
    "up", "down", "out", "off", "in", "on", "away", "back", "over", "around", "through", "along", "about", "apart", "aside", "forward",
    "together", "by", "ahead", "behind", "across", "after",
];
/// Edat olarak da kullanılan parçacıklar (bitişik bağlamada belirsizlik).
const PREP_LIKE: &[&str] =
    &["up", "down", "in", "on", "over", "off", "through", "around", "along", "about", "by", "across", "after", "out"];

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Word(String),
    Verb(String),
}

struct Lex {
    /// fiil lemması → parçacıklar
    pv: FxHashMap<String, Vec<String>>,
    pats: Vec<(Vec<Tok>, u8)>,
    /// ilk öge anahtarı → kalıp dizinleri
    first: FxHashMap<String, Vec<u16>>,
    hash: String,
}

fn lex() -> &'static Lex {
    static L: OnceLock<Lex> = OnceLock::new();
    L.get_or_init(|| {
        let mut pv: FxHashMap<String, Vec<String>> = FxHashMap::default();
        for e in PHRASAL.split(';') {
            let mut it = e.split_whitespace();
            if let (Some(v), Some(ps)) = (it.next(), it.next()) {
                pv.entry(v.to_string()).or_default().extend(ps.split(',').map(str::to_string));
            }
        }
        let mut pats = Vec::new();
        let mut first: FxHashMap<String, Vec<u16>> = FxHashMap::default();
        for e in PATTERNS.split('|') {
            let (c, words) = e.split_once(':').expect("kalıp sınıfı");
            let toks: Vec<Tok> = words
                .split_whitespace()
                .map(|w| if let Some(l) = w.strip_prefix("V:") { Tok::Verb(l.to_string()) } else { Tok::Word(w.to_string()) })
                .collect();
            let key = match &toks[0] {
                Tok::Word(w) => w.clone(),
                Tok::Verb(l) => format!("V:{l}"),
            };
            first.entry(key).or_default().push(pats.len() as u16);
            pats.push((toks, c.parse::<u8>().expect("sınıf")));
        }
        let mut d = Digest::new();
        d.str("en-mwe-lex-v1").str(PHRASAL).str(PATTERNS);
        for p in PARTICLES {
            d.str(p);
        }
        d.u64(WINDOW as u64).u64(MAX_SLOT as u64).u64(MAX_ACT as u64);
        Lex { pv, pats, first, hash: d.finish_hex() }
    })
}

/// Sözlük + pencere özeti (Faz 2 plan özetine girer).
pub fn lexicon_hash() -> String {
    lex().hash.clone()
}

/// `fiil + parçacık` sözlükte mi?
pub fn is_phrasal(verb: &str, particle: &str) -> bool {
    lex().pv.get(verb).is_some_and(|ps| ps.iter().any(|p| p == particle))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Act {
    pat: u16,
    at: u8,
    start: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Slot {
    verb: u32,
    words: u8,
    nominal: bool,
}

/// Bağlayıcı durumu (sabit sınırlı; checkpoint'e girer).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MweState {
    acts: [Act; MAX_ACT],
    n_act: u8,
    slots: [Slot; MAX_SLOT],
    /// Yuvadaki fiil lemması (yuva sırasıyla).
    lemmas: [String; MAX_SLOT],
    n_slot: u8,
}

/// Birim için MWE sonucu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MweOut {
    pub value: u8,
    pub status: Status,
    /// Parçacık bağlandıysa fiile geriye uzaklık (`en.dep` = `prt`).
    pub particle_back: Option<u32>,
    /// Sabit kalıbın son sözcüğü: ilk sözcüğe geriye uzaklık (`en.dep` = `fixed`).
    pub fixed_inner: Option<u32>,
}

fn rank(role: u8) -> u8 {
    match role {
        mwe::END | mwe::PREP_END => 8,
        mwe::PRT_BOUND | mwe::PRT_BOUND_DISC => 7,
        mwe::INSIDE => 5,
        mwe::BEGIN => 4,
        mwe::GAP => 3,
        mwe::VERB_OPEN => 2,
        _ => 0,
    }
}

impl MweState {
    fn ev(xo: &mut ExtOut, t: u32, kind: u8, label: u8, unit: u32, back: u32) {
        xo.events.push(ExtEvent { at: t, kind, label, unit, back, status: Status::Known as u8 });
    }

    fn remove_slot(&mut self, i: usize) {
        for j in i..self.n_slot as usize - 1 {
            self.slots[j] = self.slots[j + 1];
            self.lemmas[j] = std::mem::take(&mut self.lemmas[j + 1]);
        }
        self.n_slot -= 1;
        self.lemmas[self.n_slot as usize].clear();
    }

    /// Belge sonu: açık pencereler ve kısmi kalıplar olayla kapanır.
    pub fn flush(&mut self, t: u32, next_idx: u32, xo: &mut ExtOut) {
        for i in 0..self.n_slot as usize {
            Self::ev(xo, t, evk::MWE_EXPIRE, mwe::C_PHRASAL, next_idx, next_idx.saturating_sub(self.slots[i].verb));
        }
        for i in 0..self.n_act as usize {
            let a = self.acts[i];
            // yalnız ilk sözcüğü eşleşmiş aday bilgi taşımaz: sessizce düşer
            if a.at >= 2 {
                Self::ev(xo, t, evk::MWE_ABORT, lex().pats[a.pat as usize].1, next_idx, next_idx.saturating_sub(a.start));
            }
        }
        *self = MweState::default();
    }

    /// Kapanan birimi işler.
    pub fn step(&mut self, x: &UnitInfo, top: Option<Cand>, t: u32, xo: &mut ExtOut) -> MweOut {
        let lx = lex();
        let idx = x.idx;
        let mut role = mwe::O;
        let mut class = 0u8;
        let mut status = Status::Known;
        let mut particle_back = None;
        let mut fixed_inner = None;
        fn set(r: u8, c: u8, s: Status, role: &mut u8, class: &mut u8, status: &mut Status) {
            if rank(r) > rank(*role) {
                *role = r;
                *class = c;
                *status = s;
            }
        }
        let lexical = matches!(x.kind, PieceKind::Word | PieceKind::Clitic | PieceKind::Neg);
        if !lexical {
            // noktalama/sayı: bütün açık bağlar kapanır (sayı isim öbeğinde boşluk olabilir)
            if x.kind == PieceKind::Number {
                for i in 0..self.n_slot as usize {
                    if self.slots[i].words < WINDOW {
                        self.slots[i].words += 1;
                        self.slots[i].nominal = true;
                    }
                }
            } else {
                self.flush_quiet(t, idx, xo);
            }
            let st = if x.kind == PieceKind::Number && self.n_slot > 0 { Status::Pending } else { Status::Known };
            let v = if st == Status::Pending { mwe::pack(mwe::GAP, mwe::C_PHRASAL) } else { 0 };
            return MweOut { value: v, status: st, particle_back: None, fixed_inner: None };
        }
        let w = x.low;
        let lemma = x.lemma;
        let p = top.map(|c| c.pos).unwrap_or(x.pos());
        let verbish = pos::has_verb(x.pos()) || p == pos::VERB;
        let tok_ok = |tk: &Tok| match tk {
            Tok::Word(s) => s == w,
            Tok::Verb(l) => l == lemma && verbish,
        };

        // 1) bitişik kalıplar: ilerlet / tamamla / düşür
        let mut keep = [Act::default(); MAX_ACT];
        let mut nk = 0usize;
        for i in 0..self.n_act as usize {
            let a = self.acts[i];
            let (toks, c) = &lx.pats[a.pat as usize];
            if tok_ok(&toks[a.at as usize]) {
                if a.at as usize + 1 == toks.len() {
                    Self::ev(xo, t, evk::MWE_BIND, *c, idx, idx - a.start);
                    let r = if *c == mwe::C_FIXED { mwe::END } else { mwe::PREP_END };
                    set(r, *c, Status::Known, &mut role, &mut class, &mut status);
                    if *c == mwe::C_FIXED {
                        fixed_inner = Some(idx - a.start);
                    }
                } else {
                    keep[nk] = Act { at: a.at + 1, ..a };
                    nk += 1;
                    set(mwe::INSIDE, *c, Status::Pending, &mut role, &mut class, &mut status);
                }
            } else if a.at >= 2 {
                Self::ev(xo, t, evk::MWE_ABORT, *c, idx, idx - a.start);
            }
        }
        // yeni kalıp başlangıçları
        let keys = [w.to_string(), format!("V:{lemma}")];
        for (ki, key) in keys.iter().enumerate() {
            if ki == 1 && !verbish {
                continue;
            }
            if let Some(list) = lx.first.get(key) {
                for &pi in list {
                    if nk == MAX_ACT {
                        // en eskiyi düşür (sınır)
                        let old = keep[0];
                        if old.at >= 2 {
                            Self::ev(xo, t, evk::MWE_ABORT, lx.pats[old.pat as usize].1, idx, idx - old.start);
                        }
                        keep.copy_within(1..MAX_ACT, 0);
                        nk -= 1;
                    }
                    keep[nk] = Act { pat: pi, at: 1, start: idx };
                    nk += 1;
                    set(mwe::BEGIN, lx.pats[pi as usize].1, Status::Pending, &mut role, &mut class, &mut status);
                }
            }
        }
        self.acts = keep;
        self.n_act = nk as u8;

        // 2) deyimsel fiil bağlayıcı: parçacık mı?
        let is_particle = PARTICLES.contains(&w);
        let mut bound = false;
        if is_particle {
            for i in (0..self.n_slot as usize).rev() {
                if is_phrasal(&self.lemmas[i], w) {
                    let s = self.slots[i];
                    let back = idx - s.verb;
                    let gap = back - 1;
                    let (r, st) = if gap == 0 {
                        (mwe::PRT_BOUND, if PREP_LIKE.contains(&w) { Status::Ambiguous } else { Status::Known })
                    } else if s.nominal {
                        (mwe::PRT_BOUND_DISC, Status::Known)
                    } else {
                        (mwe::PRT_BOUND, Status::Ambiguous)
                    };
                    Self::ev(xo, t, evk::MWE_BIND, mwe::C_PHRASAL, idx, back);
                    set(r, mwe::C_PHRASAL, st, &mut role, &mut class, &mut status);
                    particle_back = Some(back);
                    self.remove_slot(i);
                    bound = true;
                    break;
                }
            }
        }
        // pencere içeriği / kapanış
        if !bound {
            let gap_ok = matches!(p, pos::DET | pos::PRON | pos::ADJ | pos::NOUN | pos::PROPN | pos::NUM)
                || (p == pos::ADV && !is_particle)
                || (x.kind == PieceKind::Clitic && w.ends_with('s'));
            let mut i = 0;
            while i < self.n_slot as usize {
                let s = &mut self.slots[i];
                if gap_ok && s.words + 1 < WINDOW {
                    s.words += 1;
                    s.nominal |= matches!(p, pos::PRON | pos::NOUN | pos::PROPN | pos::NUM);
                    set(mwe::GAP, mwe::C_PHRASAL, Status::Pending, &mut role, &mut class, &mut status);
                    i += 1;
                } else {
                    let back = idx - s.verb;
                    Self::ev(xo, t, evk::MWE_EXPIRE, mwe::C_PHRASAL, idx, back);
                    self.remove_slot(i);
                }
            }
        }
        // 3) yeni fiil yuvası
        if verbish && p != pos::AUX && lx.pv.contains_key(lemma) {
            if self.n_slot as usize == MAX_SLOT {
                let old = self.slots[0];
                Self::ev(xo, t, evk::MWE_EXPIRE, mwe::C_PHRASAL, idx, idx - old.verb);
                self.remove_slot(0);
            }
            let n = self.n_slot as usize;
            self.slots[n] = Slot { verb: idx, words: 0, nominal: false };
            self.lemmas[n] = lemma.to_string();
            self.n_slot += 1;
            set(mwe::VERB_OPEN, mwe::C_PHRASAL, Status::Pending, &mut role, &mut class, &mut status);
        }
        let value = if role == mwe::O { 0 } else { mwe::pack(role, class) };
        MweOut { value, status, particle_back, fixed_inner }
    }

    /// Noktalama: bütün yuvalar ve kalıplar olayla kapanır, durum sıfırlanır.
    fn flush_quiet(&mut self, t: u32, idx: u32, xo: &mut ExtOut) {
        self.flush(t, idx, xo);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexicon_parses() {
        assert!(is_phrasal("pick", "up"));
        assert!(is_phrasal("turn", "off"));
        assert!(!is_phrasal("pick", "forward"));
        assert!(lex().pats.len() > 80);
        assert!(lex().first.contains_key("V:look"));
        assert_eq!(lexicon_hash().len(), 64);
    }
}
