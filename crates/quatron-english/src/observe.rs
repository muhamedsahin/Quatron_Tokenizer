//! Nedensel gözlemci: token kimliklerini yeniden oynatarak her token için kanal satırı üretir.
//!
//! * Gözlemci yalnız token yüzeylerini görür (ham metni değil): `t` satırı `ids[..=t]`'nin saf
//!   fonksiyonudur. Token baytları kodlayıcıyla **aynı tarayıcıdan** ([`crate::scan::Scanner`])
//!   geçer; bir parçanın kapanışı onu belirleyen baytı taşıyan tokena bağlanır (`available_at = t`).
//! * Sözcük düzeyindeki `en.*` kanalları kapanış anı izdüşümüdür (bkz. [`crate::registry`]).
//!   `working` kapanırken sol bağlamda `be` yoksa progressive iddia edilmez; `flies`, `record`,
//!   `March` belirsizlik sınıfıyla `Ambiguous` kalır, yalnız **sol** bağlam (belirleyici, özne
//!   zamiri, yardımcı fiil zinciri) daraltabilir.
//! * `en.vp`: ≤ 6 birimlik pencere; yardımcı zinciri açıkken `Pending`, ana fiil (ya da zinciri
//!   kapatan kanıt) geldiğinde olay yayımlanır. Yan cümle noktalaması ve boş satır pencereyi kapatır.
//! * Belge sonunda (EOS'suz) öğrenilenler `available_at = T` alır; geçmiş satırlar hiç değişmez.

use crate::analyze::{self, u, Analysis, Role, WordCtx, AUX_BE, AUX_DO, AUX_HAVE, AUX_MODAL, NU};
use crate::registry::{ch, control, nominal, orth, pos, shape, vf, vp, Status, NCH};
use crate::scan::{char_at, Class, Piece, PieceKind, Scanner};
use crate::vocab::{Vocab, BOS, EOS, N_SPECIAL, PAD, UNK};
use serde::{Deserialize, Serialize};

/// Bir tokenın kanal satırı.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub value: [u8; NCH],
    pub status: [u8; NCH],
}

impl Default for Row {
    fn default() -> Self {
        Row { value: [0; NCH], status: [Status::Inapplicable as u8; NCH] }
    }
}

impl Row {
    #[inline]
    fn set(&mut self, c: usize, v: u8, s: Status) {
        self.value[c] = v;
        self.status[c] = s as u8;
    }
}

/// Kapanmış birim (token zamanına bağlanmış).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitOut {
    /// Belge içi bayt aralığı (sözcükte önek karakteri hariç gövde).
    pub start: u64,
    pub end: u64,
    pub kind: u8,
    pub val: [u8; NU],
    pub st: [u8; NU],
    pub lemma: u32,
    pub cut: u8,
    pub deriv: u8,
    pub available_at: u32,
}

/// Fiil öbeği olayı.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventOut {
    pub at: u32,
    pub vp: u8,
    pub status: u8,
    /// Baş birimin belge içi sırası.
    pub unit: u32,
}

/// Gözlem birikimi.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObsOut {
    pub units: Vec<UnitOut>,
    pub events: Vec<EventOut>,
}

/// Fiil öbeği zinciri beklentisi.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum Expect {
    #[default]
    Base,
    PastPart,
    IngOrPp,
    /// `'d`: would + taban ya da had + pp.
    BaseOrPp,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Vp {
    active: bool,
    bits: u8,
    expect: Expect,
    words: u8,
    amb: bool,
    head_kind: u8,
    head_unit: u32,
    /// Araya bir özne zamiri girdi (soru devriği).
    inverted: bool,
    /// Beklentiyi kuran son yardımcı fiil (`could've known`: have → perfect, `was known`: be → edilgen).
    last_aux: u8,
}

/// Nedensel gözlemci durumu (checkpoint'e girer).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observer {
    scan: Scanner,
    t: u32,
    n_units: u32,
    // karakter düzeyi (token kanalları)
    carry: Vec<u8>,
    prev_cls: u8,
    prev_byte: u8,
    run_up: u16,
    run_low: u16,
    run_first_up: bool,
    run_flags: u8,
    sent_char: bool,
    nl_run: u8,
    // parça düzeyi (birim kanalları)
    sent: bool,
    url: bool,
    url_cand: u8,
    host: String,
    host_pos: u8,
    prev_role: Role,
    vp: Vp,
    /// Son sayı parçasının bitiş baytı (bitişik `th`/`s` eki için); yoksa `u64::MAX`.
    num_end: u64,
}

impl Default for Observer {
    fn default() -> Self {
        Observer::new()
    }
}

const C_NONE: u8 = 0;
const C_L: u8 = 1;
const C_D: u8 = 2;
const C_A: u8 = 3;
const C_S: u8 = 4;
const C_N: u8 = 5;
const C_P: u8 = 6;

fn ccode(c: Class) -> u8 {
    match c {
        Class::L => C_L,
        Class::D => C_D,
        Class::A => C_A,
        Class::S => C_S,
        Class::N => C_N,
        Class::P => C_P,
    }
}

/// Bir satırın en son kapanan birimi ve olayı (token içi geçici).
#[derive(Default)]
struct Closure {
    unit: Option<([u8; NU], [u8; NU])>,
    event: Option<(u8, u8)>,
}

impl Observer {
    pub fn new() -> Observer {
        Observer {
            scan: Scanner::new(),
            t: 0,
            n_units: 0,
            carry: Vec::new(),
            prev_cls: C_NONE,
            prev_byte: 0,
            run_up: 0,
            run_low: 0,
            run_first_up: false,
            run_flags: 0,
            sent_char: true,
            nl_run: 0,
            sent: true,
            url: false,
            url_cand: 0,
            host: String::new(),
            host_pos: pos::X,
            prev_role: Role::Other,
            vp: Vp::default(),
            num_end: u64::MAX,
        }
    }

    /// İşlenen token sayısı.
    pub fn tokens(&self) -> u32 {
        self.t
    }

    /// Kararı bekleyen bayt var mı (açık birim)?
    pub fn has_open_unit(&self) -> bool {
        !self.scan.pending.is_empty()
    }

    /// Bir tokenı gözlemler.
    pub fn observe(&mut self, v: &Vocab, id: u32, out: &mut ObsOut) -> Row {
        let t = self.t;
        self.t += 1;
        let mut row = Row::default();
        if id < N_SPECIAL {
            let c = match id {
                PAD => control::PAD,
                UNK => control::UNK,
                BOS => control::BOS,
                EOS => control::EOS,
                _ => control::OTHER,
            };
            row.set(ch::CONTROL, c, Status::Known);
            row.set(ch::SHAPE, shape::CONTROL, Status::Known);
            if id == EOS {
                let mut cl = Closure::default();
                self.finish_at(v, t, out, &mut cl);
                self.fill_closure(&mut row, &cl);
            }
            return row;
        }
        row.set(ch::CONTROL, control::CONTENT, Status::Known);
        let bytes = v.surface(id);
        self.token_chars(bytes, &mut row);
        let mut cl = Closure::default();
        let mut sc = std::mem::take(&mut self.scan);
        sc.push(bytes, |p, pb| self.on_piece(v, p, pb, t, out, &mut cl));
        self.scan = sc;
        self.fill_closure(&mut row, &cl);
        if self.url && row.status[ch::ORTH] == Status::Known as u8 {
            row.value[ch::ORTH] |= orth::URL;
        }
        row
    }

    /// Belge sonu (EOS gözlenmeden): bekleyen birimler ve açık zincir `available_at = T` ile.
    pub fn finish(&mut self, v: &Vocab, out: &mut ObsOut) {
        let t = self.t;
        let mut cl = Closure::default();
        self.finish_at(v, t, out, &mut cl);
    }

    fn finish_at(&mut self, v: &Vocab, t: u32, out: &mut ObsOut, cl: &mut Closure) {
        let mut sc = std::mem::take(&mut self.scan);
        sc.finish(|p, pb| self.on_piece(v, p, pb, t, out, cl));
        self.scan = sc;
        self.close_vp(t, out, cl);
        // yeni belge aynı gözlemciyle başlarsa: belge başı durumu
        let (tt, nu) = (self.t, self.n_units);
        *self = Observer::new();
        self.t = tt;
        self.n_units = nu;
    }

    fn fill_closure(&self, row: &mut Row, cl: &Closure) {
        match &cl.unit {
            Some((val, st)) => {
                row.value[ch::LEXEME..ch::LEXEME + NU].copy_from_slice(val);
                row.status[ch::LEXEME..ch::LEXEME + NU].copy_from_slice(st);
            }
            None => {
                let s = if self.has_open_unit() { Status::Pending } else { Status::Inapplicable };
                for i in 0..NU {
                    row.set(ch::LEXEME + i, 0, s);
                }
            }
        }
        match cl.event {
            Some((b, s)) => {
                row.value[ch::VP] = b;
                row.status[ch::VP] = s;
            }
            None => row.set(ch::VP, 0, if self.vp.active { Status::Pending } else { Status::Inapplicable }),
        }
    }

    // ------------------------------------------------------------------
    // Token düzeyi: core.shape ve en.orth
    // ------------------------------------------------------------------

    fn token_chars(&mut self, bytes: &[u8], row: &mut Row) {
        let carried = !self.carry.is_empty();
        let joined;
        let buf: &[u8] = if carried {
            let mut b = std::mem::take(&mut self.carry);
            b.extend_from_slice(bytes);
            joined = b;
            &joined
        } else {
            bytes
        };
        let mut i = 0usize;
        let mut first: Option<u8> = None;
        let mut second: Option<u8> = None;
        let mut first_ns: Option<u8> = None; // ilk boşluk olmayan
        let mut last = C_NONE;
        let mut classes = 0u8;
        let mut letters = false;
        let mut invalid = false;
        let prev_at_start = self.prev_cls;
        while i < buf.len() {
            let Some((c, n)) = char_at(buf, i, false) else { break };
            let cc = ccode(c);
            if n == 1 && buf[i] >= 0x80 {
                invalid = true;
            }
            if first.is_none() {
                first = Some(cc);
            } else if second.is_none() {
                second = Some(cc);
            }
            if cc != C_S && first_ns.is_none() {
                first_ns = Some(cc);
            }
            classes |= match cc {
                C_L => 1,
                C_D => 2,
                C_A | C_P => 4,
                C_N => 8,
                _ => 0,
            };
            self.on_char(cc, &buf[i..i + n]);
            if cc == C_L {
                letters = true;
            }
            last = cc;
            i += n;
        }
        if i < buf.len() {
            self.carry = buf[i..].to_vec();
        }
        let partial = carried || !self.carry.is_empty() || invalid;
        let cat = match first {
            None => shape::OTHER,
            Some(C_L) if prev_at_start == C_L => shape::WORD_CONT,
            Some(C_L) => shape::WORD_START,
            Some(C_D) => shape::NUMBER,
            Some(C_N) => shape::NEWLINE,
            Some(C_S) => match first_ns {
                Some(C_L) => shape::WORD_START | shape::SPACE_LED,
                Some(C_D) => shape::NUMBER | shape::SPACE_LED,
                Some(C_N) => shape::NEWLINE | shape::SPACE_LED,
                Some(_) => shape::PUNCT | shape::SPACE_LED,
                None => shape::SPACE,
            },
            Some(C_A) if prev_at_start == C_L => shape::APOS,
            Some(C_A | C_P) if second == Some(C_L) => shape::WORD_START,
            Some(_) => shape::PUNCT,
        };
        let mut sv = cat;
        if matches!(last, C_L | C_D) && self.carry.is_empty() {
            sv |= shape::OPEN_END;
        }
        if classes.count_ones() >= 2 {
            sv |= shape::MULTI;
        }
        if partial {
            sv |= shape::UTF8_PARTIAL;
        }
        row.set(ch::SHAPE, sv, Status::Known);
        if letters {
            let case = match (self.run_up, self.run_low) {
                (0, 0) => orth::NONE,
                (0, _) => orth::LOWER,
                (1, 0) => orth::SINGLE_UPPER,
                (_, 0) => orth::UPPER,
                (1, _) if self.run_first_up => orth::TITLE,
                _ => orth::MIXED,
            };
            row.set(ch::ORTH, case | self.run_flags, Status::Known);
        } else {
            row.set(ch::ORTH, orth::NONE, Status::Inapplicable);
        }
    }

    fn on_char(&mut self, cc: u8, s: &[u8]) {
        match cc {
            C_L => {
                if self.prev_cls != C_L {
                    self.run_up = 0;
                    self.run_low = 0;
                    self.run_first_up = false;
                    let mut f = 0;
                    if self.sent_char {
                        f |= orth::SENT_START;
                    }
                    if self.prev_byte == b'-' {
                        f |= orth::HYPHEN;
                    }
                    if self.prev_cls == C_A {
                        f |= orth::APOS_LED;
                    }
                    self.run_flags = f;
                    if s[0].is_ascii_uppercase() {
                        self.run_first_up = true;
                    }
                }
                self.sent_char = false;
                if s[0].is_ascii_uppercase() {
                    self.run_up = self.run_up.saturating_add(1);
                } else if s[0].is_ascii_lowercase() {
                    self.run_low = self.run_low.saturating_add(1);
                } else {
                    self.run_flags |= orth::NON_ASCII;
                    self.run_low = self.run_low.saturating_add(1);
                }
                self.nl_run = 0;
            }
            C_D => {
                self.sent_char = false;
                self.nl_run = 0;
            }
            C_N => {
                if s[0] == b'\n' {
                    self.nl_run = self.nl_run.saturating_add(1);
                    if self.nl_run >= 2 {
                        self.sent_char = true;
                    }
                }
            }
            C_S => {}
            _ => {
                if matches!(s[0], b'.' | b'!' | b'?') {
                    self.sent_char = true;
                }
                self.nl_run = 0;
            }
        }
        self.prev_cls = cc;
        self.prev_byte = *s.last().unwrap_or(&0);
    }

    // ------------------------------------------------------------------
    // Parça düzeyi: birimler, bağlam, fiil öbeği
    // ------------------------------------------------------------------

    fn on_piece(&mut self, v: &Vocab, p: Piece, bytes: &[u8], t: u32, out: &mut ObsOut, cl: &mut Closure) {
        match p.kind {
            PieceKind::Space => {
                self.url = false;
                self.url_cand = 0;
                return;
            }
            PieceKind::Newline => {
                self.url = false;
                self.url_cand = 0;
                if bytes.iter().filter(|&&b| b == b'\n').count() >= 2 {
                    self.sent = true;
                    self.close_vp(t, out, cl);
                    self.prev_role = Role::Clause;
                }
                return;
            }
            _ => {}
        }
        let prefix = if p.kind == PieceKind::Word { p.prefix as usize } else { 0 };
        if prefix > 0 && matches!(bytes[0], b' ' | b'\t') {
            self.url = false;
        }
        if p.kind == PieceKind::Punct && self.url_cand > 0 && (bytes.starts_with(b"://") || (self.url_cand == 2 && bytes[0] == b'.')) {
            self.url = true;
        }
        let after_number = p.kind == PieceKind::Word && prefix == 0 && self.num_end == p.start;
        self.num_end = if p.kind == PieceKind::Number { p.end } else { u64::MAX };
        let ctx = WordCtx { sent_start: self.sent, url: self.url, neg_host: p.neg_host, after_number };
        let mut a = analyze::analyze_piece(v, p.kind, bytes, prefix, ctx, &self.host, self.host_pos);
        if p.kind == PieceKind::Punct && self.url {
            a.role = Role::Other;
        }
        self.refine(&mut a);
        let unit_idx = self.n_units;
        let ev = self.vp_step(&mut a, p.kind, unit_idx, t, out, cl);
        // URL adayı ve cümle durumu
        let body = &bytes[prefix..];
        self.url_cand = 0;
        if p.kind == PieceKind::Word && !self.url {
            if body.eq_ignore_ascii_case(b"http") || body.eq_ignore_ascii_case(b"https") || body.eq_ignore_ascii_case(b"ftp") {
                self.url_cand = 1;
            } else if body.eq_ignore_ascii_case(b"www") {
                self.url_cand = 2;
            }
        }
        match p.kind {
            PieceKind::Word | PieceKind::WordBlock | PieceKind::Number | PieceKind::Clitic | PieceKind::Neg => self.sent = false,
            PieceKind::Punct if !self.url && bytes.iter().any(|b| matches!(b, b'.' | b'!' | b'?')) => self.sent = true,
            _ => {}
        }
        if p.kind == PieceKind::Word {
            self.host.clear();
            match std::str::from_utf8(body) {
                Ok(s) => self.host.extend(s.chars().map(|c| c.to_ascii_lowercase())),
                Err(_) => self.host.push_str(&String::from_utf8_lossy(body).to_ascii_lowercase()),
            }
            self.host_pos = a.pos();
        }
        self.prev_role = a.role;
        let u = UnitOut {
            start: p.start + prefix as u64,
            end: p.end,
            kind: p.kind as u8,
            val: a.val,
            st: a.st.map(|s| s as u8),
            lemma: if a.lemma.is_empty() { 0 } else { v.lemma_id(&a.lemma) },
            cut: a.cut,
            deriv: a.deriv,
            available_at: t,
        };
        cl.unit = Some((u.val, u.st));
        out.units.push(u);
        self.n_units += 1;
        if let Some((bits, st)) = ev {
            self.emit(t, bits, st, unit_idx, out, cl);
        }
    }

    /// Sol bağlam düzeltmeleri (yalnız önceki birimin rolü).
    fn refine(&self, a: &mut Analysis) {
        let p = a.pos();
        match self.prev_role {
            Role::Det if matches!(p, pos::NOUN_VERB | pos::NOUN_VERB_ADJ) => {
                a.set(u::POS, pos::NOUN, Status::Known);
                a.set(u::VF, vf::NONE, Status::Inapplicable);
                if a.st[u::NOMINAL] == Status::Ambiguous {
                    a.st[u::NOMINAL] = Status::Known;
                }
                let m = a.val[u::MORPH];
                if m & crate::registry::morph::KIND_MASK == crate::registry::morph::S_AMBIG {
                    a.set(u::MORPH, (m & !crate::registry::morph::KIND_MASK) | crate::registry::morph::PL, Status::Known);
                }
            }
            Role::Subj if pos::has_verb(p) && !matches!(a.role, Role::Aux { .. }) && a.vf() != vf::NONE => {
                let form = a.vf();
                if !matches!(form, vf::PRESPART | vf::PASTPART) {
                    a.set(u::POS, pos::VERB, Status::Known);
                    a.set(u::NOMINAL, 0, Status::Inapplicable);
                    let nf = match form {
                        vf::PAST_PP => vf::PAST,
                        vf::BASE_PP => vf::BASE,
                        vf::BASE_PAST_PP => vf::BASE_PAST,
                        x => x,
                    };
                    a.set(u::VF, nf, if vf::is_class(nf) { Status::Ambiguous } else { Status::Known });
                    let m = a.val[u::MORPH];
                    if m & crate::registry::morph::KIND_MASK == crate::registry::morph::S_AMBIG {
                        a.set(u::MORPH, (m & !crate::registry::morph::KIND_MASK) | crate::registry::morph::PRES3SG, Status::Known);
                    }
                }
            }
            _ => {}
        }
    }

    fn emit(&mut self, t: u32, bits: u8, st: Status, unit: u32, out: &mut ObsOut, cl: &mut Closure) {
        out.events.push(EventOut { at: t, vp: bits, status: st as u8, unit });
        cl.event = Some((bits, st as u8));
    }

    /// Açık zinciri ana fiilsiz kapatır (`has a car`, `is happy`, `I can.`).
    fn close_vp(&mut self, t: u32, out: &mut ObsOut, cl: &mut Closure) {
        if !self.vp.active {
            return;
        }
        let z = self.vp;
        self.vp = Vp::default();
        let st = if z.head_kind == AUX_BE && !z.amb { Status::Known } else { Status::Ambiguous };
        // beklenen görünüş bitleri (perfect/progressive) ana fiil gelmeden yazılmaz
        self.emit(t, z.bits, st, z.head_unit, out, cl);
    }

    fn start_vp(&mut self, kind: u8, form: u8, past: bool, unit: u32, amb: bool) {
        let finite = match kind {
            AUX_MODAL => true,
            AUX_BE => matches!(form, vf::PRES3SG | vf::PAST) || (form == vf::BASE && self.prev_role == Role::Subj),
            _ => !matches!(form, vf::PRESPART | vf::PASTPART) && self.prev_role != Role::To,
        };
        let mut bits = 0;
        if finite {
            bits |= vp::FINITE;
        }
        if past {
            bits |= vp::PAST;
        }
        if kind == AUX_MODAL {
            bits |= vp::MODAL;
        }
        let expect = match kind {
            AUX_MODAL | AUX_DO => Expect::Base,
            AUX_HAVE => Expect::PastPart,
            _ => Expect::IngOrPp,
        };
        self.vp = Vp { active: true, bits, expect, words: 0, amb, head_kind: kind, head_unit: unit, inverted: false, last_aux: kind };
    }

    /// Fiil öbeği adımı; ana fiil geldiğinde `(bitler, durum)` döner. Zincir başka bir kanıtla
    /// kapanırsa olayı kendisi yayımlar.
    fn vp_step(
        &mut self,
        a: &mut Analysis,
        kind: PieceKind,
        unit: u32,
        t: u32,
        out: &mut ObsOut,
        cl: &mut Closure,
    ) -> Option<(u8, Status)> {
        if kind == PieceKind::Punct || kind == PieceKind::Number || kind == PieceKind::WordBlock {
            // noktalama, sayı ve simge zinciri kapatır
            self.close_vp(t, out, cl);
            return None;
        }
        if self.vp.active {
            self.vp.words += 1;
            if self.vp.words > 6 {
                self.close_vp(t, out, cl);
            }
        }
        if self.vp.active {
            match a.role {
                Role::Neg => {
                    self.vp.bits |= vp::NEGATION;
                    return None;
                }
                Role::Adv => return None,
                Role::Subj if !self.vp.inverted => {
                    self.vp.inverted = true;
                    return None;
                }
                Role::Aux { kind: k, vf: f, .. } => {
                    let e = self.vp.expect;
                    if e == Expect::Base && (k == AUX_HAVE || k == AUX_BE) && f == vf::BASE {
                        self.vp.expect = if k == AUX_HAVE { Expect::PastPart } else { Expect::IngOrPp };
                        self.vp.last_aux = k;
                        return None;
                    }
                    if matches!(e, Expect::PastPart | Expect::BaseOrPp) && k == AUX_BE && f == vf::PASTPART {
                        self.vp.bits |= vp::PERFECT;
                        self.vp.expect = Expect::IngOrPp;
                        self.vp.last_aux = AUX_BE;
                        return None;
                    }
                    if e == Expect::IngOrPp && k == AUX_BE && f == vf::PRESPART {
                        self.vp.bits |= vp::PROGRESSIVE;
                        self.vp.expect = Expect::PastPart;
                        self.vp.last_aux = AUX_BE;
                        return None;
                    }
                    if e == Expect::Base && k == AUX_DO && vf::can_base(f) {
                        // `will do`: do ana fiil
                        let bits = self.vp.bits;
                        self.vp = Vp::default();
                        return Some((bits, Status::Known));
                    }
                    self.close_vp(t, out, cl);
                }
                _ => {
                    let f = a.vf();
                    if pos::has_verb(a.pos()) && f != vf::NONE {
                        let z = self.vp;
                        let mut st = if z.amb { Status::Ambiguous } else { Status::Known };
                        let mut bits = z.bits;
                        let ok = match z.expect {
                            Expect::Base if vf::can_base(f) => {
                                if z.head_kind == AUX_DO {
                                    bits |= vp::DO_SUPPORT;
                                }
                                a.set(u::VF, vf::BASE, Status::Known);
                                true
                            }
                            Expect::PastPart if vf::can_pp(f) => {
                                bits |= if z.last_aux == AUX_HAVE { vp::PERFECT } else { vp::PASSIVE };
                                a.set(u::VF, vf::PASTPART, Status::Known);
                                if z.last_aux != AUX_HAVE {
                                    st = Status::Ambiguous;
                                }
                                true
                            }
                            Expect::IngOrPp if f == vf::PRESPART => {
                                bits |= vp::PROGRESSIVE;
                                true
                            }
                            Expect::IngOrPp if vf::can_pp(f) => {
                                bits |= vp::PASSIVE;
                                a.set(u::VF, vf::PASTPART, Status::Known);
                                st = Status::Ambiguous; // edilgen | sıfat yüklem
                                true
                            }
                            Expect::BaseOrPp if vf::can_base(f) => {
                                a.set(u::VF, vf::BASE, Status::Known);
                                true
                            }
                            Expect::BaseOrPp if vf::can_pp(f) => {
                                bits = (bits & !vp::MODAL) | vp::PERFECT | vp::PAST;
                                a.set(u::VF, vf::PASTPART, Status::Known);
                                true
                            }
                            _ => false,
                        };
                        if ok {
                            if a.pos() != pos::VERB {
                                let keep_adj = bits & vp::PASSIVE != 0;
                                a.set(
                                    u::POS,
                                    if keep_adj { pos::VERB_ADJ } else { pos::VERB },
                                    if keep_adj { Status::Ambiguous } else { Status::Known },
                                );
                                a.set(u::NOMINAL, 0, Status::Inapplicable);
                            }
                            self.vp = Vp::default();
                            return Some((bits, st));
                        }
                    }
                    self.close_vp(t, out, cl);
                }
            }
        }
        // zincir yok: yeni zincir ya da yalın fiil
        match a.role {
            Role::Aux { kind: k, vf: f, past } => {
                if kind == PieceKind::Clitic && a.lemma == "would" {
                    // 'd: would | had
                    self.start_vp(AUX_MODAL, vf::BASE, false, unit, true);
                    self.vp.expect = Expect::BaseOrPp;
                } else {
                    let amb = a.st[u::LEXEME] == Status::Ambiguous;
                    self.start_vp(k, f, past, unit, amb);
                }
                None
            }
            _ => {
                let f = a.vf();
                let verb_known = a.pos() == pos::VERB && a.st[u::POS] == Status::Known;
                match f {
                    vf::PRES3SG if verb_known => Some((vp::FINITE, Status::Known)),
                    vf::PAST if verb_known => Some((vp::FINITE | vp::PAST, Status::Known)),
                    vf::BASE if verb_known && self.prev_role == Role::Subj => Some((vp::FINITE, Status::Known)),
                    vf::BASE_PAST if verb_known && self.prev_role == Role::Subj => Some((vp::FINITE, Status::Ambiguous)),
                    _ => None,
                }
            }
        }
    }
}

/// Satırdaki en.* değerlerini birim kanalına eşler (testler ve CLI için).
pub fn unit_channels(r: &Row) -> ([u8; NU], [u8; NU]) {
    let mut v = [0; NU];
    let mut s = [0; NU];
    v.copy_from_slice(&r.value[ch::LEXEME..ch::LEXEME + NU]);
    s.copy_from_slice(&r.status[ch::LEXEME..ch::LEXEME + NU]);
    (v, s)
}

/// Birim sayısı hesaplarında kullanılan "özel ad" biti (dış API için).
pub const PROPER_BIT: u8 = nominal::PROPER;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_default_is_inapplicable() {
        let r = Row::default();
        assert!(r.status.iter().all(|&s| s == Status::Inapplicable as u8));
        let _ = (AUX_BE, AUX_DO, AUX_HAVE, AUX_MODAL);
    }
}
