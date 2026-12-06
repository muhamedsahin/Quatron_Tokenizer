//! Nedensel hafif sözdizimi: `en.clause` (O(1) yığın), `en.dep` (hafif bağlılık), `en.sem`.
//!
//! Her birim kapanış tokenında, yalnız sol bağlamla işlenir. Sağa bakan ilişkiler
//! (belirleyici → isim, özne → fiil, yardımcı → ana fiil, edat → isim, bağlaç → sonraki öge)
//! **bekleyen bağımlılar** listesine girer (en çok [`MAX_PEND`]) ve satırda baş kovası
//! `right` + durum `Pending` görünür; baş geldiğinde `DEP_ARC` olayı yayımlanır. Yan cümleler
//! sabit [`MAX_STACK`] derinlikli yığında tutulur (taşma sayılır, derinlik 7'de doyar).
//!
//! Bu bir **öğretmen değildir**: PP bağlanması, ilgi cümlesi bitişi, `that` türü gibi sağ bağlam
//! gerektiren kararlar `Ambiguous`/geçici işaretlenir; belge düzeyi çözüm [`crate::teacher`]
//! içindedir ve yalnız eğitim sütunu olarak dışa aktarılır.

use crate::analyze::u;
use crate::cand::{ctx, Cand, CandSet};
use crate::ext::{clause, dep, evk, sem, ExtEvent, ExtOut, UnitInfo};
use crate::lexicon::{aux_kind, lexicon, AuxKind};
use crate::registry::{pos, pron, vf, Status};
use crate::scan::PieceKind;
use serde::{Deserialize, Serialize};

pub const MAX_STACK: usize = 8;
pub const MAX_PEND: usize = 8;
const NONE: u32 = u32::MAX;

pub const SYNTAX_RULES: &str = "en-syntax-v1: clause stack MAX_STACK=8 (overflow counted, depth saturates 7); openers \
sconj/rel-pron/that/wh by left context, provisional for adp|sconj and that; close on . ! ? paragraph ; : ) dash comma(fronted adv / \
nonrestrictive rel); finite verb after completed embedded clause pops it; dep: pending list MAX_PEND=8 (det/amod/nummod/poss/case \
want nominal; nsubj/aux/neg/mark/expl want verb|pred; cc want any); copula predicate relabel; compound relabel; sem by lexicon+POS";

/// Lite bayrakları.
mod lf {
    pub const DET: u32 = 1;
    pub const SUBJ: u32 = 2;
    pub const MODAL: u32 = 4;
    pub const TO: u32 = 8;
    pub const BE: u32 = 16;
    pub const HAVE: u32 = 32;
    pub const NOMINAL: u32 = 64;
    pub const VERB: u32 = 128;
    pub const CCONJ: u32 = 256;
    pub const PUNCT: u32 = 512;
    pub const ADP: u32 = 1024;
    pub const AUX: u32 = 2048;
    pub const NEG: u32 = 4096;
    pub const COMMA: u32 = 8192;
    pub const OPENER: u32 = 16384;
    pub const ADJ: u32 = 32768;
    /// Tümleç cümlesi alan fiil/sıfat (`say`, `think`, `hope`, `sure` …; lemma ile).
    pub const COMP: u32 = 1 << 16;
}

/// Bekleyen bağımlının istediği baş türü.
mod want {
    pub const NOMINAL: u8 = 1;
    pub const VERB: u8 = 2;
    pub const PRED: u8 = 4;
    pub const ANY: u8 = 8;
}

/// Çerçeve bayrakları.
mod ff {
    pub const PROVISIONAL: u8 = 1;
    pub const FRONTED: u8 = 2;
    pub const NONRESTR: u8 = 4;
    pub const DASH: u8 = 8;
    pub const HAS_VERB: u8 = 16;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Frame {
    /// Çerçeve seri numarası (bekleyen bağımlılar yalnız kendi çerçevelerinde çözülür).
    id: u16,
    ty: u8,
    flags: u8,
    opener: u32,
    anchor: u32,
    verb: u32,
}

impl Default for Frame {
    fn default() -> Self {
        Frame { id: 0, ty: clause::MAIN, flags: 0, opener: NONE, anchor: NONE, verb: NONE }
    }
}

/// Önceki birimin özeti (yalnız sol bağlam).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Lite {
    idx: u32,
    pos: u8,
    kind: u8,
    flags: u32,
    w: [u8; 12],
    wl: u8,
}

impl Lite {
    fn word(&self) -> &[u8] {
        &self.w[..self.wl as usize]
    }
    fn has(&self, f: u32) -> bool {
        self.flags & f != 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Pend {
    idx: u32,
    label: u8,
    want: u8,
    frame: u16,
}

/// Sözdizimi durumu (sabit sınırlı; checkpoint'e girer).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynState {
    stack: [Frame; MAX_STACK],
    depth: u8,
    overflow: u16,
    prev: Lite,
    prev2: Lite,
    have_prev: u8,
    pend: [Pend; MAX_PEND],
    n_pend: u8,
    last_verb: u32,
    last_noun: u32,
    root: u32,
    obj_done: bool,
    /// Yüklem bekleyen `be` yardımcı fiili.
    cop: u32,
    /// Açık yardımcı fiil zinciri (ilk çekimli yardımcı).
    chain: u32,
    sent_start: bool,
    need_reset: bool,
    sent_units: u16,
    /// Son ana fiilin biçimi (bağlaç sonrası koşut öge bağlamı).
    last_vf: u8,
    next_frame: u16,
    /// Bağlaçtan sonra isim öbeği içindeyiz (belirleyici/sıfat/sayı geçilebilir).
    np_cc: bool,
    /// Bağlaç sonrası yeni özne: sıradaki yüklem `conj` olur.
    conj_clause: bool,
}

impl Default for SynState {
    fn default() -> Self {
        SynState {
            stack: [Frame::default(); MAX_STACK],
            depth: 1,
            overflow: 0,
            prev: Lite::default(),
            prev2: Lite::default(),
            have_prev: 0,
            pend: [Pend::default(); MAX_PEND],
            n_pend: 0,
            last_verb: NONE,
            last_noun: NONE,
            root: NONE,
            obj_done: false,
            cop: NONE,
            chain: NONE,
            sent_start: true,
            need_reset: false,
            sent_units: 0,
            last_vf: 0,
            next_frame: 1,
            np_cc: false,
            conj_clause: false,
        }
    }
}

/// MWE bağlayıcısından sözdizimine geçen bağlar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MweLink {
    /// Parçacık bağlandı: fiile geriye uzaklık (`prt`).
    pub particle_back: Option<u32>,
    /// Sabit kalıbın son sözcüğü: ilk sözcüğe geriye uzaklık (`fixed`).
    pub fixed_back: Option<u32>,
    /// Edatlı fiil kalıbını tamamlayan edat.
    pub prep: bool,
}

/// Birimin sözdizimi çıktısı.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SynOut {
    pub dep: (u8, Status),
    pub clause: (u8, Status),
    pub sem: (u8, Status),
    /// Kesin göreli baş (solda negatif; sağda/yoksa 0).
    pub head: i32,
}

const COMP_VERBS: &[&str] = &[
    "say",
    "think",
    "know",
    "believe",
    "said",
    "thought",
    "knew",
    "believed",
    "hope",
    "feel",
    "felt",
    "claim",
    "suggest",
    "show",
    "mean",
    "ensure",
    "assume",
    "note",
    "notice",
    "realize",
    "realise",
    "find",
    "found",
    "argue",
    "report",
    "expect",
    "wonder",
    "ask",
    "asked",
    "see",
    "check",
    "decide",
    "doubt",
    "determine",
    "tell",
    "told",
    "sure",
    "aware",
    "clear",
    "true",
    "likely",
    "possible",
    "fact",
    "idea",
];
const NEG_WORDS: &[&str] = &["not", "no", "never", "none", "nobody", "nothing", "nowhere", "neither", "nor", "without", "cannot", "n't"];
const MODAL_ADV: &[&str] =
    &["maybe", "perhaps", "probably", "possibly", "certainly", "likely", "definitely", "surely", "presumably", "apparently"];
const TIME_WORDS: &[&str] = &[
    "today",
    "tomorrow",
    "yesterday",
    "tonight",
    "now",
    "then",
    "soon",
    "later",
    "earlier",
    "ago",
    "already",
    "always",
    "often",
    "sometimes",
    "usually",
    "recently",
    "currently",
    "finally",
    "meanwhile",
    "once",
    "while",
    "when",
    "whenever",
    "until",
    "since",
    "before",
    "after",
    "during",
    "time",
    "year",
    "month",
    "week",
    "day",
    "hour",
    "minute",
    "second",
    "century",
    "decade",
    "morning",
    "evening",
    "night",
    "afternoon",
    "moment",
    "period",
    "era",
    "season",
    "spring",
    "summer",
    "autumn",
    "winter",
    "weekend",
    "date",
    "daily",
    "annual",
    "yearly",
    "weekly",
    "monthly",
    "future",
    "past",
    "present",
    "history",
    "schedule",
    "deadline",
];
const QUANT_WORDS: &[&str] = &[
    "many", "much", "few", "several", "all", "some", "any", "every", "each", "both", "more", "most", "less", "least", "enough", "lot",
    "lots", "dozen", "hundred", "thousand", "million", "billion", "trillion", "half", "percent", "number", "amount", "quantity", "total",
    "majority", "minority", "plenty", "various", "numerous", "single", "double", "twice", "zero",
];
const EVENT_SUFFIX: &[&str] = &["tion", "sion", "ment", "ance", "ence", "ure", "al"];

fn modal_lemma(l: &str) -> bool {
    matches!(l, "can" | "may" | "must" | "shall" | "will" | "ought" | "could" | "might" | "should" | "would")
}

/// Bir okumanın anlam sınıfı.
fn sem_of_pos(p: u8, w: &str, lemma: &str, kind: PieceKind) -> u8 {
    if kind == PieceKind::Neg || NEG_WORDS.contains(&w) {
        return sem::NEGATION;
    }
    if kind == PieceKind::Number {
        return sem::QUANTITY;
    }
    if (p == pos::AUX && modal_lemma(lemma)) || MODAL_ADV.contains(&w) {
        return sem::MODALITY;
    }
    if lexicon().months.contains(w) || TIME_WORDS.contains(&w) || TIME_WORDS.contains(&lemma) {
        return sem::TIME;
    }
    if p == pos::NUM || QUANT_WORDS.contains(&w) || QUANT_WORDS.contains(&lemma) {
        return sem::QUANTITY;
    }
    match p {
        pos::VERB => sem::EVENT,
        pos::AUX => sem::OTHER,
        pos::NOUN => {
            if lemma.len() > 5 && EVENT_SUFFIX.iter().any(|s| lemma.ends_with(s)) {
                sem::EVENT
            } else {
                sem::ENTITY
            }
        }
        pos::PROPN | pos::PRON => sem::ENTITY,
        pos::DET => sem::REFERENCE,
        pos::ADJ | pos::ADV => sem::PROPERTY,
        pos::ADP | pos::SCONJ | pos::CCONJ | pos::PART => sem::RELATION,
        pos::PUNCT => sem::NONE,
        _ => sem::OTHER,
    }
}

impl SynState {
    fn top(&self) -> &Frame {
        &self.stack[self.depth as usize - 1]
    }
    fn top_mut(&mut self) -> &mut Frame {
        &mut self.stack[self.depth as usize - 1]
    }
    fn parent(&self) -> Option<&Frame> {
        (self.depth >= 2).then(|| &self.stack[self.depth as usize - 2])
    }
    fn prev(&self) -> Option<&Lite> {
        (self.have_prev >= 1).then_some(&self.prev)
    }

    /// Bir sonraki birim cümle başı mı?
    pub fn at_sentence_start(&self) -> bool {
        self.sent_start || self.need_reset
    }

    /// Aday demeti için nedensel sol bağlam kovası.
    pub fn ctx_bucket(&self, sent_start: bool) -> u8 {
        if sent_start || self.need_reset {
            return ctx::START;
        }
        let Some(p) = self.prev() else { return ctx::START };
        if p.has(lf::DET) {
            ctx::DET
        } else if p.has(lf::MODAL) || p.has(lf::TO) || p.word() == b"please" {
            ctx::MODAL_TO
        } else if p.has(lf::SUBJ) {
            ctx::SUBJ
        } else if p.has(lf::BE) {
            ctx::BE
        } else if p.has(lf::HAVE) {
            ctx::HAVE
        } else if p.has(lf::ADJ) {
            ctx::ADJ
        } else if p.has(lf::ADP) {
            ctx::ADP
        } else if (p.has(lf::COMMA) || p.pos == pos::ADV) && self.subject_waiting() {
            // özne fiilini bekliyor (`The results, which ..., show`)
            ctx::SUBJ
        } else if p.has(lf::CCONJ) {
            // koşut öge: bağlaçtan önceki birime ya da son ana fiilin biçimine bakılır
            let q = &self.prev2;
            if self.have_prev >= 2 && matches!(q.pos, pos::NOUN | pos::PROPN) {
                ctx::DET
            } else if self.have_prev >= 2 && q.has(lf::ADJ) {
                ctx::ADJ
            } else if self.last_verb != NONE && self.last_vf == vf::BASE {
                ctx::MODAL_TO
            } else if self.last_verb != NONE && matches!(self.last_vf, vf::PAST | vf::PRES3SG) {
                ctx::SUBJ
            } else {
                ctx::OTHER
            }
        } else if matches!(p.pos, pos::NOUN | pos::PROPN) && p.kind == PieceKind::Word as u8 {
            ctx::NOMINAL
        } else if p.has(lf::VERB) {
            ctx::VERB
        } else {
            ctx::OTHER
        }
    }

    /// ASR yumuşak cümle sınırı: tamamlanmış ana cümleden sonra bağlaçsız özne zamiri.
    pub fn asr_boundary(&self, x: &UnitInfo) -> bool {
        if x.kind != PieceKind::Word || self.at_sentence_start() || self.sent_units < 3 {
            return false;
        }
        if !matches!(x.low, "i" | "you" | "he" | "she" | "we" | "they" | "it") {
            return false;
        }
        let f = self.top();
        if f.ty != clause::MAIN || f.flags & ff::HAS_VERB == 0 || self.chain != NONE {
            return false;
        }
        let Some(p) = self.prev() else { return false };
        let blocked = lf::CCONJ | lf::ADP | lf::AUX | lf::SUBJ | lf::OPENER | lf::MODAL | lf::TO | lf::BE | lf::HAVE | lf::DET | lf::PUNCT;
        if p.has(blocked) {
            return false;
        }
        if x.low == "it" {
            // `it` çoğu kez nesnedir: yalnız zarf/isimden sonra sınır sayılır
            return matches!(p.pos, pos::ADV | pos::NOUN | pos::PROPN);
        }
        if p.pos == pos::VERB {
            // tamamlanmış geçmiş/ortaç yüklemden sonra (tümleç alan `think/say` hariç)
            let comp = p.has(lf::COMP);
            return !comp && p.idx == self.last_verb && matches!(self.last_vf, vf::PAST | vf::PASTPART | vf::PAST_PP);
        }
        matches!(p.pos, pos::NOUN | pos::PROPN | pos::ADV | pos::ADJ | pos::PRON | pos::NUM)
    }

    /// Üst çerçevede fiilini bekleyen özne var mı?
    fn subject_waiting(&self) -> bool {
        let f = self.top();
        f.flags & ff::HAS_VERB == 0
            && self.chain == NONE
            && (0..self.n_pend as usize).any(|i| self.pend[i].frame == f.id && self.pend[i].label == dep::NSUBJ)
    }

    fn ev(xo: &mut ExtOut, t: u32, kind: u8, label: u8, unit: u32, back: u32, st: Status) {
        xo.events.push(ExtEvent { at: t, kind, label, unit, back, status: st as u8 });
    }

    fn push_frame(&mut self, mut f: Frame) {
        if (self.depth as usize) < MAX_STACK {
            f.id = self.next_frame;
            self.next_frame = self.next_frame.checked_add(1).unwrap_or(1);
            self.stack[self.depth as usize] = f;
            self.depth += 1;
        } else {
            self.overflow = self.overflow.saturating_add(1);
        }
    }

    /// Üst çerçeveyi kapatır (ana çerçeve kapanmaz); olay yayımlar.
    fn pop_frame(&mut self, t: u32, idx: u32, xo: &mut ExtOut) -> bool {
        if self.overflow > 0 {
            self.overflow -= 1;
            let ty = self.top().ty;
            Self::ev(xo, t, evk::CLAUSE_CLOSE, ty, idx, 0, Status::Ambiguous);
            return true;
        }
        if self.depth <= 1 {
            return false;
        }
        let f = *self.top();
        self.depth -= 1;
        let back = if f.opener == NONE { 0 } else { idx.saturating_sub(f.opener) };
        let provisional_pp = f.flags & ff::PROVISIONAL != 0 && f.flags & ff::HAS_VERB == 0;
        Self::ev(xo, t, if provisional_pp { evk::CLAUSE_RETRACT } else { evk::CLAUSE_CLOSE }, f.ty, idx, back, Status::Known);
        // kapanan çerçevenin çözülmemiş bağımlıları: edat öbeğiyse yeniden etiketlenir, değilse çözülmedi
        let parent = self.top().id;
        let mut k = 0;
        for i in 0..self.n_pend as usize {
            let mut p = self.pend[i];
            if p.frame != f.id {
                self.pend[k] = p;
                k += 1;
                continue;
            }
            let back = idx.saturating_sub(p.idx);
            match (provisional_pp, p.label) {
                (true, dep::NSUBJ | dep::OBL) => {
                    // edat öbeğiymiş: isim üst çerçevenin fiiline bağlanmak üzere taşınır
                    if p.label == dep::NSUBJ {
                        Self::ev(xo, t, evk::RELABEL, dep::OBL, idx, back, Status::Ambiguous);
                    }
                    p.label = dep::OBL;
                    p.want = want::VERB | want::PRED;
                    p.frame = parent;
                    self.pend[k] = p;
                    k += 1;
                }
                (true, dep::MARK) => Self::ev(xo, t, evk::RELABEL, dep::CASE, idx, back, Status::Ambiguous),
                _ => Self::ev(xo, t, evk::DEP_UNRESOLVED, p.label, idx, back, Status::Unknown),
            }
        }
        self.n_pend = k as u8;
        // üst çerçevenin bağlamına dönülür
        self.last_verb = self.top().verb;
        self.obj_done = false;
        self.cop = NONE;
        self.chain = NONE;
        true
    }

    fn depth_reported(&self) -> u8 {
        (self.depth as u32 + self.overflow as u32).min(7) as u8
    }

    /// Cümle sonu: açık çerçeveler ve çözülmemiş bağımlılar olayla kapanır; durum sıfırlanır.
    pub fn end_sentence(&mut self, t: u32, idx: u32, xo: &mut ExtOut) {
        while self.pop_frame(t, idx, xo) {}
        for i in 0..self.n_pend as usize {
            let p = self.pend[i];
            Self::ev(xo, t, evk::DEP_UNRESOLVED, p.label, idx, idx.saturating_sub(p.idx), Status::Unknown);
        }
        let keep_prev = (self.prev, self.prev2, self.have_prev);
        *self = SynState::default();
        (self.prev, self.prev2, self.have_prev) = keep_prev;
    }

    fn add_pend(&mut self, idx: u32, label: u8, w: u8, t: u32, xo: &mut ExtOut) {
        let frame = self.top().id;
        self.add_pend_in(frame, idx, label, w, t, xo);
    }

    fn add_pend_in(&mut self, frame: u16, idx: u32, label: u8, w: u8, t: u32, xo: &mut ExtOut) {
        if self.n_pend as usize == MAX_PEND {
            let old = self.pend[0];
            Self::ev(xo, t, evk::DEP_UNRESOLVED, old.label, idx, idx - old.idx, Status::Unknown);
            self.pend.copy_within(1..MAX_PEND, 0);
            self.n_pend -= 1;
        }
        self.pend[self.n_pend as usize] = Pend { idx, label, want: w, frame };
        self.n_pend += 1;
    }

    /// `mask` türündeki bekleyenleri `head` birimine bağlar; bağlanan sayısı ve CASE bağlandı mı.
    fn resolve(&mut self, mask: u8, head: u32, t: u32, xo: &mut ExtOut) -> (usize, bool) {
        let mut n = 0;
        let mut case = false;
        let mut k = 0;
        let frame = self.top().id;
        for i in 0..self.n_pend as usize {
            let p = self.pend[i];
            if p.want & mask != 0 && p.idx < head && p.frame == frame {
                Self::ev(xo, t, evk::DEP_ARC, p.label, head, head - p.idx, Status::Known);
                n += 1;
                case |= p.label == dep::CASE;
            } else {
                self.pend[k] = p;
                k += 1;
            }
        }
        self.n_pend = k as u8;
        (n, case)
    }

    fn drop_pend_of(&mut self, idx: u32) -> Option<Pend> {
        let i = (0..self.n_pend as usize).find(|&i| self.pend[i].idx == idx)?;
        let p = self.pend[i];
        self.pend.copy_within(i + 1..self.n_pend as usize, i);
        self.n_pend -= 1;
        Some(p)
    }

    /// Çekimli fiil mi (yalnız sol bağlamla)?
    fn finite(&self, x: &UnitInfo, top: Option<Cand>) -> bool {
        let Some(c) = top else { return false };
        let prev = self.prev();
        let after_modal_to = prev.is_some_and(|p| p.has(lf::MODAL | lf::TO));
        if self.chain != NONE && prev.is_some_and(|p| p.has(lf::AUX | lf::NEG) || p.pos == pos::ADV) {
            return false; // yardımcı zincirinin içi
        }
        match c.pos {
            pos::AUX => {
                !after_modal_to
                    && matches!(c.vf, vf::PAST | vf::PRES3SG | vf::BASE)
                    && !(x.kind == PieceKind::Word && c.vf == vf::BASE && !modal_lemma(x.lemma) && prev.is_some_and(|p| p.has(lf::TO)))
            }
            pos::VERB => match c.vf {
                vf::PAST | vf::PRES3SG => !after_modal_to,
                vf::BASE => {
                    !after_modal_to && (prev.is_none() || prev.is_some_and(|p| p.has(lf::SUBJ) || p.has(lf::NOMINAL)) || self.sent_start)
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Kapanan birimi işler.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, x: &UnitInfo, cs: &CandSet, boundary: bool, mw: MweLink, t: u32, xo: &mut ExtOut) -> SynOut {
        if boundary || self.need_reset {
            self.end_sentence(t, x.idx, xo);
        }
        let top = cs.top();
        let mut p = top.map(|c| c.pos).unwrap_or_else(|| crate::cand::pos_parts(x.pos())[0]);
        if mw.prep {
            // edatlı fiil kalıbının edatı (`look forward to`, `depend on`): isim bekleyen edattır
            p = pos::ADP;
        }
        let amb = cs.status() == Status::Ambiguous;
        let clause_out = self.clause_step(x, p, top, t, xo);
        let (dl, dh, ds, head) = self.dep_step(x, p, top, amb, mw.particle_back, mw.fixed_back, t, xo);
        let sem_out = self.sem(x, p, cs);
        self.np_cc = p == pos::CCONJ || (self.np_cc && matches!(p, pos::DET | pos::ADJ | pos::NUM));
        if p == pos::VERB {
            if let Some(c) = top {
                self.last_vf = c.vf;
            }
        }
        self.push_lite(x, p, top, clause_out.0 & clause::OPENER != 0);
        if x.kind != PieceKind::Punct {
            self.sent_start = false;
            self.sent_units = self.sent_units.saturating_add(1);
        }
        SynOut { dep: (dep::pack(dl, dh), ds), clause: clause_out, sem: sem_out, head }
    }

    fn clause_step(&mut self, x: &UnitInfo, p: u8, top: Option<Cand>, t: u32, xo: &mut ExtOut) -> (u8, Status) {
        let mut opener = false;
        let mut closer = false;
        let idx = x.idx;
        match x.kind {
            PieceKind::Punct => {
                let b = x.raw;
                let has = |c: u8| b.contains(&c);
                let dash = b.windows(3).any(|w| w == "—".as_bytes() || w == "–".as_bytes()) || b.windows(2).any(|w| w == b"--");
                if has(b'.') || has(b'!') || has(b'?') {
                    while self.pop_frame(t, idx, xo) {
                        closer = true;
                    }
                    self.need_reset = true;
                } else if has(b';') || has(b':') {
                    while !matches!(self.top().ty, clause::MAIN | clause::PAREN) && self.pop_frame(t, idx, xo) {
                        closer = true;
                    }
                } else if has(b'(') || has(b'[') {
                    self.push_frame(Frame { id: 0, ty: clause::PAREN, flags: 0, opener: idx, anchor: self.last_verb, verb: NONE });
                    Self::ev(xo, t, evk::CLAUSE_OPEN, clause::PAREN, idx, 0, Status::Known);
                    opener = true;
                } else if has(b')') || has(b']') {
                    if self.stack[..self.depth as usize].iter().any(|f| f.ty == clause::PAREN && f.flags & ff::DASH == 0) {
                        loop {
                            let was = self.top().ty;
                            if !self.pop_frame(t, idx, xo) {
                                break;
                            }
                            closer = true;
                            if was == clause::PAREN {
                                break;
                            }
                        }
                    }
                } else if dash {
                    if self.top().flags & ff::DASH != 0 {
                        closer = self.pop_frame(t, idx, xo);
                    } else {
                        self.push_frame(Frame {
                            id: 0,
                            ty: clause::PAREN,
                            flags: ff::DASH,
                            opener: idx,
                            anchor: self.last_verb,
                            verb: NONE,
                        });
                        Self::ev(xo, t, evk::CLAUSE_OPEN, clause::PAREN, idx, 0, Status::Known);
                        opener = true;
                    }
                } else if has(b',') {
                    let f = *self.top();
                    let done = f.flags & ff::HAS_VERB != 0;
                    let pp = f.flags & ff::PROVISIONAL != 0 && !done && f.ty != clause::MAIN;
                    if pp
                        || (f.ty == clause::ADVERBIAL && f.flags & ff::FRONTED != 0 && done)
                        || (f.ty == clause::RELATIVE && f.flags & ff::NONRESTR != 0 && done)
                    {
                        closer = self.pop_frame(t, idx, xo);
                    }
                }
            }
            PieceKind::Word | PieceKind::Clitic | PieceKind::Neg => {
                if p == pos::CCONJ && self.prev().is_some_and(|q| q.has(lf::COMMA)) {
                    // `..., and` : tamamlanmış (öne alınmamış) yan cümleler kapanır, eşgüdüm üst düzeydedir
                    loop {
                        let f = *self.top();
                        let done = matches!(f.ty, clause::ADVERBIAL | clause::RELATIVE | clause::COMPLEMENT)
                            && f.flags & ff::HAS_VERB != 0
                            && f.flags & ff::FRONTED == 0;
                        if !done || !self.pop_frame(t, idx, xo) {
                            break;
                        }
                        closer = true;
                    }
                }
                if self.finite(x, top) {
                    let f = *self.top();
                    let prev_blocks = self.prev().is_some_and(|q| q.has(lf::CCONJ | lf::AUX | lf::TO | lf::NEG));
                    if matches!(f.ty, clause::RELATIVE | clause::COMPLEMENT | clause::ADVERBIAL)
                        && f.flags & ff::HAS_VERB != 0
                        && f.flags & ff::FRONTED == 0
                        && !prev_blocks
                    {
                        closer = self.pop_frame(t, idx, xo);
                    }
                    let tf = self.top_mut();
                    tf.flags |= ff::HAS_VERB;
                    tf.flags &= !ff::PROVISIONAL;
                    if tf.verb == NONE {
                        tf.verb = idx;
                    }
                }
                if x.kind == PieceKind::Word {
                    if let Some((ty, flags)) = self.opener_type(x.low, p) {
                        let anchor = match ty {
                            clause::RELATIVE => {
                                if self.prev().is_some_and(|q| q.has(lf::COMMA)) && self.have_prev >= 2 {
                                    self.prev2.idx
                                } else {
                                    self.prev().map(|q| q.idx).unwrap_or(NONE)
                                }
                            }
                            _ => self.top().verb,
                        };
                        let fronted = if ty != clause::RELATIVE && self.top().flags & ff::HAS_VERB == 0 { ff::FRONTED } else { 0 };
                        self.push_frame(Frame { id: 0, ty, flags: flags | fronted, opener: idx, anchor, verb: NONE });
                        Self::ev(
                            xo,
                            t,
                            evk::CLAUSE_OPEN,
                            ty,
                            idx,
                            0,
                            if flags & ff::PROVISIONAL != 0 { Status::Ambiguous } else { Status::Known },
                        );
                        opener = true;
                    }
                }
            }
            _ => {}
        }
        let f = *self.top();
        let st = if f.flags & ff::PROVISIONAL != 0 { Status::Ambiguous } else { Status::Known };
        (clause::pack(f.ty, self.depth_reported(), opener, closer), st)
    }

    /// Yan cümle açan sözcük mü: `(tür, bayraklar)`.
    fn opener_type(&self, w: &str, p: u8) -> Option<(u8, u8)> {
        let prev = self.prev();
        let prev_nominal = prev.is_some_and(|q| q.has(lf::NOMINAL));
        let prev_comma = prev.is_some_and(|q| q.has(lf::COMMA));
        let prev_comp = prev.is_some_and(|q| q.has(lf::COMP));
        let prev_verbish = prev_comp || prev.is_some_and(|q| q.has(lf::VERB) || q.has(lf::ADJ));
        let start = self.at_sentence_start() || prev.is_none() || prev.is_some_and(|q| q.has(lf::PUNCT) && !q.has(lf::COMMA));
        match w {
            "although" | "though" | "because" | "unless" | "whereas" | "whilst" | "while" | "lest" | "whenever" | "wherever" => {
                Some((clause::ADVERBIAL, 0))
            }
            "if" if prev_verbish => Some((clause::COMPLEMENT, 0)),
            "if" => Some((clause::ADVERBIAL, 0)),
            "whether" => Some((clause::COMPLEMENT, 0)),
            "since" | "until" | "till" | "after" | "before" | "once" | "as" => Some((clause::ADVERBIAL, ff::PROVISIONAL)),
            "that" if p == pos::DET && !prev_nominal && !prev_comp => None,
            "that" if prev_nominal => Some((clause::RELATIVE, ff::PROVISIONAL)),
            "that" if prev_verbish => Some((clause::COMPLEMENT, ff::PROVISIONAL)),
            "which" | "who" | "whom" | "whose" if prev_comma => Some((clause::RELATIVE, ff::NONRESTR)),
            "which" | "who" | "whom" | "whose" if prev_nominal => Some((clause::RELATIVE, 0)),
            "which" | "who" | "whom" | "whose" if prev_verbish => Some((clause::COMPLEMENT, 0)),
            "when" | "where" | "why" if prev_nominal => Some((clause::RELATIVE, ff::PROVISIONAL)),
            "when" | "where" | "why" | "how" | "what" if prev_verbish => Some((clause::COMPLEMENT, 0)),
            "when" | "where" if start => Some((clause::ADVERBIAL, ff::PROVISIONAL)),
            _ => None,
        }
    }

    fn head_label(&self) -> (u8, u32) {
        let f = *self.top();
        match f.ty {
            clause::MAIN if self.root == NONE => (dep::ROOT, NONE),
            clause::MAIN => (dep::DEP, self.root),
            clause::RELATIVE => (dep::RELCL, f.anchor),
            clause::COMPLEMENT => (dep::CCOMP, f.anchor),
            clause::ADVERBIAL => (dep::ADVCL, self.parent().map(|p| p.verb).unwrap_or(NONE)),
            _ => (dep::DEP, self.parent().map(|p| p.verb).unwrap_or(NONE)),
        }
    }

    fn rel(idx: u32, head: u32) -> (u8, i32) {
        if head == NONE || head >= idx {
            (dep::H_UNSPEC, 0)
        } else {
            (dep::bucket(idx - head), -((idx - head) as i32))
        }
    }

    /// Yüklem (`be` + sıfat/isim ya da ana fiil): bekleyenleri bağlar, kök/yan cümle başı olur.
    fn predicate(&mut self, idx: u32, t: u32, xo: &mut ExtOut) -> (u8, u8, Status, i32) {
        if self.cop != NONE {
            Self::ev(xo, t, evk::RELABEL, dep::COP, idx, idx - self.cop, Status::Known);
            self.drop_pend_of(self.cop);
            self.cop = NONE;
        }
        self.resolve(want::VERB | want::PRED, idx, t, xo);
        self.chain = NONE;
        let (mut label, mut head) = self.head_label();
        let conj = self.conj_clause && label == dep::DEP;
        if conj {
            label = dep::CONJ;
            head = if self.last_verb != NONE { self.last_verb } else { head };
        }
        self.conj_clause = false;
        let tf = self.top_mut();
        if tf.verb == NONE {
            tf.verb = idx;
        }
        tf.flags |= ff::HAS_VERB;
        if label == dep::ROOT {
            self.root = idx;
            self.last_verb = idx;
            self.obj_done = false;
            return (label, dep::H_NONE, Status::Known, 0);
        }
        self.last_verb = idx;
        self.obj_done = false;
        let (hb, hr) = Self::rel(idx, head);
        if head == NONE && label == dep::ADVCL {
            let parent = self.parent().map(|p| p.id).unwrap_or(self.top().id);
            self.add_pend_in(parent, idx, dep::ADVCL, want::VERB | want::PRED, t, xo);
            return (label, dep::H_RIGHT, Status::Pending, 0);
        }
        (label, hb, if label == dep::DEP || conj { Status::Ambiguous } else { Status::Known }, hr)
    }

    #[allow(clippy::too_many_arguments)]
    fn dep_step(
        &mut self,
        x: &UnitInfo,
        p: u8,
        _top: Option<Cand>,
        amb: bool,
        particle_back: Option<u32>,
        fixed_back: Option<u32>,
        t: u32,
        xo: &mut ExtOut,
    ) -> (u8, u8, Status, i32) {
        let idx = x.idx;
        let soft = |s: Status| if amb && s == Status::Known { Status::Ambiguous } else { s };
        // CC: bir sonraki sözcüksel öge bağlacın başıdır
        let content = matches!(p, pos::NOUN | pos::PROPN | pos::PRON | pos::VERB | pos::ADJ | pos::ADV | pos::NUM);
        if x.kind == PieceKind::Number || (matches!(x.kind, PieceKind::Word | PieceKind::Clitic) && content) {
            self.resolve(want::ANY, idx, t, xo);
        }
        match x.kind {
            PieceKind::Punct => {
                let (hb, hr) = Self::rel(idx, self.root);
                return (dep::PUNCT, hb, Status::Known, hr);
            }
            PieceKind::Number => {
                let prev = self.prev().copied();
                if x.glued && prev.is_some_and(|q| q.kind == PieceKind::Number as u8) {
                    // 3 basamaklık parçalara bölünmüş sayının devamı
                    return (dep::FIXED, dep::bucket(1), Status::Known, -1);
                }
                if prev.is_some_and(|q| q.has(lf::ADP)) {
                    let pn = self.prev_noun_before(idx);
                    let (_, case) = self.resolve(want::NOMINAL, idx, t, xo);
                    if case {
                        return self.case_object(idx, pn, t, xo);
                    }
                }
                self.add_pend(idx, dep::NUMMOD, want::NOMINAL, t, xo);
                return (dep::NUMMOD, dep::H_RIGHT, Status::Pending, 0);
            }
            PieceKind::Space | PieceKind::Newline => return (dep::NONE, dep::H_UNSPEC, Status::Inapplicable, 0),
            PieceKind::WordBlock => return (dep::DEP, dep::H_UNSPEC, Status::Unknown, 0),
            _ => {}
        }
        if let Some(b) = fixed_back {
            return (dep::FIXED, dep::bucket(b), Status::Known, -(b as i32));
        }
        if let Some(b) = particle_back {
            return (dep::PRT, dep::bucket(b), Status::Known, -(b as i32));
        }
        let w = x.low;
        let f = *self.top();
        if f.opener == idx && x.kind == PieceKind::Word {
            match f.ty {
                clause::RELATIVE if w != "whose" => {
                    self.add_pend(idx, dep::RELPRON, want::VERB | want::PRED, t, xo);
                    return (dep::RELPRON, dep::H_RIGHT, Status::Pending, 0);
                }
                clause::COMPLEMENT | clause::ADVERBIAL if p != pos::ADP => {
                    self.add_pend(idx, dep::MARK, want::VERB | want::PRED, t, xo);
                    return (dep::MARK, dep::H_RIGHT, Status::Pending, 0);
                }
                _ => {}
            }
        }
        if x.kind == PieceKind::Neg || matches!(w, "not" | "never") {
            self.add_pend(idx, dep::NEG, want::VERB | want::PRED, t, xo);
            return (dep::NEG, dep::H_RIGHT, Status::Pending, 0);
        }
        if x.kind == PieceKind::Clitic && p != pos::AUX {
            // iyelik `'s`: sahibine bağlı (solda)
            return (dep::CASE, 1, soft(Status::Known), -1);
        }
        let poss_det = p == pos::DET && (x.val[u::PRON] >> 4) & 7 == pron::POSS_DET;
        match p {
            pos::DET => {
                let l = if poss_det { dep::POSS } else { dep::DET };
                self.add_pend(idx, l, want::NOMINAL, t, xo);
                (l, dep::H_RIGHT, Status::Pending, 0)
            }
            pos::NUM => {
                self.add_pend(idx, dep::NUMMOD, want::NOMINAL, t, xo);
                (dep::NUMMOD, dep::H_RIGHT, Status::Pending, 0)
            }
            pos::ADJ => {
                let after_cop = self.cop != NONE && self.prev().is_some_and(|q| q.idx == self.cop || q.has(lf::NEG) || q.pos == pos::ADV);
                if after_cop {
                    let (l, h, s, r) = self.predicate(idx, t, xo);
                    return (if l == dep::ROOT { dep::ROOT } else { l }, h, soft(s), r);
                }
                self.add_pend(idx, dep::AMOD, want::NOMINAL, t, xo);
                (dep::AMOD, dep::H_RIGHT, Status::Pending, 0)
            }
            pos::NOUN | pos::PROPN | pos::PRON => {
                let prev = self.prev().copied();
                // isim + isim: önceki bileşen olur, rolü bu isme geçer
                let mut inherited = None;
                if matches!(p, pos::NOUN | pos::PROPN)
                    && prev.is_some_and(|q| q.idx + 1 == idx && matches!(q.pos, pos::NOUN | pos::PROPN) && q.kind == PieceKind::Word as u8)
                {
                    let q = prev.unwrap();
                    Self::ev(xo, t, evk::RELABEL, dep::COMPOUND, idx, 1, Status::Ambiguous);
                    inherited = self.drop_pend_of(q.idx);
                }
                let pn = self.prev_noun_before(idx);
                let (_, case) = self.resolve(want::NOMINAL, idx, t, xo);
                self.last_noun = idx;
                if let Some(pd) = inherited {
                    self.add_pend(idx, pd.label, pd.want, t, xo);
                    return (pd.label, dep::H_RIGHT, Status::Pending, 0);
                }
                let wh_rel = self.top().opener == idx && self.top().ty == clause::RELATIVE;
                if wh_rel {
                    self.add_pend(idx, dep::RELPRON, want::VERB, t, xo);
                    return (dep::RELPRON, dep::H_RIGHT, Status::Pending, 0);
                }
                if case {
                    return self.case_object(idx, pn, t, xo);
                }
                if self.np_cc {
                    let nom = p == pos::PRON && matches!(w, "i" | "you" | "he" | "she" | "we" | "they");
                    if nom && self.top().flags & ff::HAS_VERB != 0 {
                        // `..., and they agreed`: yeni eşgüdümlü cümlenin öznesi
                        self.conj_clause = true;
                        self.add_pend(idx, dep::NSUBJ, want::VERB | want::PRED, t, xo);
                        return (dep::NSUBJ, dep::H_RIGHT, Status::Pending, 0);
                    }
                    if pn != NONE && (self.last_verb == NONE || pn > self.last_verb) {
                        let (hb, hr) = Self::rel(idx, pn);
                        return (dep::CONJ, hb, Status::Ambiguous, hr);
                    }
                }
                if self.cop != NONE && self.top().verb == NONE {
                    let (l, h, s, r) = self.predicate(idx, t, xo);
                    return (l, h, soft(s), r);
                }
                if self.top().flags & ff::HAS_VERB == 0 && self.chain == NONE {
                    let l = if w == "there" { dep::EXPL } else { dep::NSUBJ };
                    self.add_pend(idx, l, want::VERB | want::PRED, t, xo);
                    return (l, dep::H_RIGHT, Status::Pending, 0);
                }
                if self.last_verb != NONE {
                    let (hb, hr) = Self::rel(idx, self.last_verb);
                    let s = if self.obj_done { Status::Ambiguous } else { soft(Status::Known) };
                    let l = if self.obj_done { dep::IOBJ } else { dep::OBJ };
                    self.obj_done = true;
                    return (l, hb, s, hr);
                }
                (dep::DEP, dep::H_UNSPEC, Status::Ambiguous, 0)
            }
            pos::AUX => {
                let lemma = x.lemma;
                if self.chain == NONE {
                    self.chain = idx;
                }
                if lemma == "be" {
                    self.cop = idx;
                }
                self.add_pend(idx, dep::AUX, want::VERB | want::PRED, t, xo);
                (dep::AUX, dep::H_RIGHT, Status::Pending, 0)
            }
            pos::VERB => {
                self.cop = NONE;
                let prev = self.prev().copied();
                let after_to = prev.is_some_and(|q| q.has(lf::TO));
                let after_cc = prev.is_some_and(|q| q.has(lf::CCONJ));
                if after_to && self.last_verb != NONE && self.top().verb != NONE && self.chain == NONE {
                    self.resolve(want::VERB, idx, t, xo);
                    let (hb, hr) = Self::rel(idx, self.last_verb);
                    self.last_verb = idx;
                    self.obj_done = false;
                    return (dep::XCOMP, hb, soft(Status::Known), hr);
                }
                if after_cc && self.last_verb != NONE && self.chain == NONE {
                    self.resolve(want::VERB | want::PRED, idx, t, xo);
                    let (hb, hr) = Self::rel(idx, self.last_verb);
                    self.last_verb = idx;
                    self.obj_done = false;
                    return (dep::CONJ, hb, soft(Status::Known), hr);
                }
                let (l, h, s, r) = self.predicate(idx, t, xo);
                (l, h, soft(s), r)
            }
            pos::ADV => {
                if self.cop != NONE || self.last_verb == NONE || self.chain != NONE {
                    self.add_pend(idx, dep::ADVMOD, want::VERB | want::PRED, t, xo);
                    (dep::ADVMOD, dep::H_RIGHT, Status::Pending, 0)
                } else {
                    let (hb, hr) = Self::rel(idx, self.last_verb);
                    (dep::ADVMOD, hb, Status::Ambiguous, hr)
                }
            }
            pos::ADP => {
                self.add_pend(idx, dep::CASE, want::NOMINAL, t, xo);
                (dep::CASE, dep::H_RIGHT, soft(Status::Pending).max_pending(), 0)
            }
            pos::CCONJ => {
                self.add_pend(idx, dep::CC, want::ANY, t, xo);
                (dep::CC, dep::H_RIGHT, Status::Pending, 0)
            }
            pos::SCONJ => {
                self.add_pend(idx, dep::MARK, want::VERB | want::PRED, t, xo);
                (dep::MARK, dep::H_RIGHT, Status::Pending, 0)
            }
            pos::PART => {
                self.add_pend(idx, dep::MARK, want::VERB, t, xo);
                (dep::MARK, dep::H_RIGHT, Status::Pending, 0)
            }
            pos::INTJ => (dep::DISCOURSE, dep::H_UNSPEC, Status::Known, 0),
            _ => (dep::DEP, dep::H_UNSPEC, Status::Unknown, 0),
        }
    }

    /// Edat nesnesi (isim ya da sayı): öne alınmışsa sağdaki fiili bekler, değilse isim/fiil eklemesi belirsizdir.
    fn case_object(&mut self, idx: u32, pn: u32, t: u32, xo: &mut ExtOut) -> (u8, u8, Status, i32) {
        if self.top().flags & ff::HAS_VERB == 0 && self.chain == NONE && (pn == NONE || self.last_verb == NONE) {
            self.add_pend(idx, dep::OBL, want::VERB | want::PRED, t, xo);
            return (dep::OBL, dep::H_RIGHT, Status::Pending, 0);
        }
        let (label, head) =
            if pn != NONE && (self.last_verb == NONE || pn > self.last_verb) { (dep::NMOD, pn) } else { (dep::OBL, self.last_verb) };
        let (hb, hr) = Self::rel(idx, head);
        (label, hb, Status::Ambiguous, hr)
    }

    /// `idx`'ten önceki en yakın isim (yoksa `NONE`).
    fn prev_noun_before(&self, idx: u32) -> u32 {
        if self.last_noun != NONE && self.last_noun < idx {
            self.last_noun
        } else if self.prev2.has(lf::NOMINAL) && self.prev2.idx < idx {
            self.prev2.idx
        } else {
            NONE
        }
    }

    fn sem(&self, x: &UnitInfo, p: u8, cs: &CandSet) -> (u8, Status) {
        match x.kind {
            PieceKind::Punct | PieceKind::Space | PieceKind::Newline => return (sem::NONE, Status::Inapplicable),
            PieceKind::WordBlock => return (sem::OTHER, Status::Unknown),
            _ => {}
        }
        let w = x.low;
        let s0 = sem_of_pos(p, w, x.lemma, x.kind);
        if p == pos::X {
            return (sem::OTHER, Status::Unknown);
        }
        let all_same = (0..cs.n as usize).all(|i| sem_of_pos(cs.c[i].pos, w, x.lemma, x.kind) == s0);
        (s0, if all_same && cs.status() != Status::Unknown { Status::Known } else { Status::Ambiguous })
    }

    fn push_lite(&mut self, x: &UnitInfo, p: u8, top: Option<Cand>, opened: bool) {
        let w = x.low;
        let mut f = 0u32;
        if COMP_VERBS.contains(&x.lemma) || COMP_VERBS.contains(&w) {
            f |= lf::COMP;
        }
        let form = (x.val[u::PRON] >> 4) & 7;
        let article = x.val[u::PRON] & pron::ARTICLE != 0;
        if p == pos::DET || article || (p == pos::PRON && form == pron::POSS_DET) {
            f |= lf::DET;
        }
        if (p == pos::PRON && form == pron::NOM) || matches!(w, "i" | "you" | "we" | "they" | "he" | "she" | "it") {
            f |= lf::SUBJ;
        }
        let ak = aux_kind(w);
        if (p == pos::AUX && (ak == Some(AuxKind::Modal) || modal_lemma(x.lemma))) || x.lemma == "will" || x.lemma == "would" {
            f |= lf::MODAL;
        }
        if w == "to" {
            f |= lf::TO;
        }
        if x.lemma == "be" && matches!(p, pos::AUX | pos::VERB) {
            f |= lf::BE;
        }
        if x.lemma == "have" && matches!(p, pos::AUX | pos::VERB) {
            f |= lf::HAVE;
        }
        if matches!(p, pos::NOUN | pos::PROPN | pos::PRON) {
            f |= lf::NOMINAL;
        }
        if p == pos::VERB {
            f |= lf::VERB;
        }
        if p == pos::AUX {
            f |= lf::AUX;
        }
        if p == pos::ADJ {
            f |= lf::ADJ;
        }
        if p == pos::CCONJ {
            f |= lf::CCONJ;
        }
        if p == pos::ADP {
            f |= lf::ADP;
        }
        if x.kind == PieceKind::Neg || matches!(w, "not" | "never") {
            f |= lf::NEG;
        }
        if x.kind == PieceKind::Punct {
            f |= lf::PUNCT;
            if x.raw.contains(&b',') {
                f |= lf::COMMA;
            }
        }
        if opened {
            f |= lf::OPENER;
        }
        let _ = top;
        let mut lw = [0u8; 12];
        let n = w.len().min(12);
        lw[..n].copy_from_slice(&w.as_bytes()[..n]);
        self.prev2 = self.prev;
        self.prev = Lite { idx: x.idx, pos: p, kind: x.kind as u8, flags: f, w: lw, wl: n as u8 };
        self.have_prev = (self.have_prev + 1).min(2);
        if !matches!(p, pos::AUX | pos::ADV) && x.kind != PieceKind::Neg && p != pos::VERB && self.chain != NONE && p != pos::PART {
            // zincir yüklemsiz bitti (`is` + isim öbeği bekleniyor olabilir): yardımcı bekleyen kalır
            if !matches!(p, pos::DET | pos::ADJ | pos::NUM | pos::NOUN | pos::PROPN | pos::PRON) {
                self.chain = NONE;
            }
        }
    }
}

trait MaxPending {
    fn max_pending(self) -> Status;
}
impl MaxPending for Status {
    /// Bekleyen baş her zaman `Pending` olarak raporlanır.
    fn max_pending(self) -> Status {
        Status::Pending
    }
}
