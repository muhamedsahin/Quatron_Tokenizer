//! Nedensel gözlemci: token kimliklerini yeniden oynatarak her token için kanal satırı üretir.
//!
//! Gözlemci yalnız token yüzeylerini görür (ham metni değil): `t` satırı `ids[..=t]`'nin
//! saf fonksiyonudur. Birim kapanışı, kanıt baytını taşıyan tokena bağlanır
//! (`available_at = t`); yalnız belge sonunda (EOS'suz) öğrenilen olaylar `available_at = T`
//! alır. Bu nedenle gelecekteki bir token geçmiş satırları hiçbir zaman değiştiremez.

use crate::lang::Lang;
use crate::lexer::{LexConfig, LexEvent, LexSink, Lexer, PieceClass};
use crate::registry::{ch, control, ev, kind, role, utf8v, Status, NCH};
use crate::vocab::{Vocab, BOS, EOS, N_SPECIAL, PAD, UNK};
use serde::{Deserialize, Serialize};

/// Bir tokenın kanal satırı.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Row {
    pub value: [u8; NCH],
    pub status: [u8; NCH],
}

impl Row {
    #[inline]
    fn set(&mut self, c: usize, v: u8, s: Status) {
        self.value[c] = v;
        self.status[c] = s as u8;
    }
}

/// Kapanmış birim (token zamanına bağlanmış).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitOut {
    pub uid: u64,
    pub start: u64,
    pub end: u64,
    pub kind: u8,
    pub sub: u8,
    pub status: u8,
    pub inner: bool,
    pub available_at: u32,
}

/// Anlık olay (token zamanına bağlanmış).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventOut {
    pub at: u32,
    /// `registry::ev` biti.
    pub kind: u8,
    /// Derinlik / hedef birim kimliği / kanal.
    pub arg: u64,
}

/// Gözlem birikimi.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObsOut {
    pub units: Vec<UnitOut>,
    pub events: Vec<EventOut>,
}

struct Collect<'a> {
    out: &'a mut ObsOut,
    at: u32,
    bits: u8,
    closed: Option<(u8, Status)>,
}

impl LexSink for Collect<'_> {
    const PIECES: bool = false;
    const EVENTS: bool = true;
    fn piece(&mut self, _: u64, _: u64, _: PieceClass) {}
    fn event(&mut self, e: LexEvent) {
        let (bit, arg) = match e {
            LexEvent::Close(u) => {
                self.out.units.push(UnitOut {
                    uid: u.uid,
                    start: u.start,
                    end: u.end,
                    kind: u.kind,
                    sub: u.sub,
                    status: u.status as u8,
                    inner: u.inner,
                    available_at: self.at,
                });
                if !u.inner && !matches!(u.kind, kind::WHITESPACE | kind::NEWLINE | kind::INDENT) {
                    self.closed = Some((u.kind, u.status));
                }
                self.bits |= ev::CLOSE;
                return;
            }
            LexEvent::Call { target, .. } => (ev::CALL, target),
            LexEvent::Open { depth } => (ev::OPEN, depth as u64),
            LexEvent::Shut { depth } => (ev::SHUT, depth as u64),
            LexEvent::Newline => (ev::NEWLINE, 0),
            LexEvent::Indent { depth } => (ev::INDENT, depth as u64),
            LexEvent::Dedent { depth, .. } => (ev::DEDENT, depth as u64),
            LexEvent::Overflow { channel } => (ev::OVERFLOW, channel as u64),
            LexEvent::Lang { .. } | LexEvent::Resolved { .. } => return,
        };
        self.bits |= bit;
        self.out.events.push(EventOut { at: self.at, kind: bit, arg });
    }
}

/// Token sınırında UTF-8 durum makinesi (sınırlı durum; kod noktası tokenlar arasında bölünebilir).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Utf8 {
    need: u8,
    lo: u8,
    hi: u8,
}

impl Utf8 {
    /// Baytları işler: (çok baytlı içerik, hata).
    fn feed(&mut self, bytes: &[u8]) -> (bool, bool) {
        let (mut multi, mut bad) = (self.need > 0, false);
        for &b in bytes {
            if self.need > 0 {
                if b >= self.lo && b <= self.hi {
                    self.need -= 1;
                    self.lo = 0x80;
                    self.hi = 0xBF;
                    continue;
                }
                bad = true;
                self.need = 0;
            }
            match b {
                0x00..=0x7F => {}
                0xC2..=0xDF => self.start(1, 0x80, 0xBF),
                0xE0 => self.start(2, 0xA0, 0xBF),
                0xE1..=0xEC | 0xEE..=0xEF => self.start(2, 0x80, 0xBF),
                0xED => self.start(2, 0x80, 0x9F),
                0xF0 => self.start(3, 0x90, 0xBF),
                0xF1..=0xF3 => self.start(3, 0x80, 0xBF),
                0xF4 => self.start(3, 0x80, 0x8F),
                _ => bad = true,
            }
            if b >= 0x80 {
                multi = true;
            }
        }
        (multi, bad)
    }
    fn start(&mut self, need: u8, lo: u8, hi: u8) {
        self.need = need;
        self.lo = lo;
        self.hi = hi;
    }
}

/// Gözlemci durumu (tamamı checkpoint'e girer).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observer {
    lx: Lexer,
    utf8: Utf8,
    t: u32,
    ended: bool,
}

impl Observer {
    pub fn new(lang: Lang, lang_st: Status, cfg: LexConfig) -> Observer {
        Observer { lx: Lexer::new(lang, lang_st, cfg), utf8: Utf8::default(), t: 0, ended: false }
    }

    /// Gözlenen token sayısı (ya da [`Observer::set_clock`] ile verilen küresel saat).
    pub fn tokens(&self) -> u32 {
        self.t
    }
    /// Küresel saat: bir sonraki token bu sırayla gözlenir (`available_at`). Birden çok gözlemci
    /// aynı serileştirilmiş diziyi paylaştığında (FIM) her biri dizinin küresel konumunu kullanır.
    pub fn set_clock(&mut self, t: u32) {
        self.t = t;
    }
    /// Lexer konumlarını/birim kimliklerini kaydırır (ör. FIM sağ bölgesinin etiketli tabanı).
    pub fn shift(&mut self, dpos: u64, duid: u64) {
        self.lx.shift(dpos, duid);
    }
    pub fn lexer(&self) -> &Lexer {
        &self.lx
    }
    pub fn is_ended(&self) -> bool {
        self.ended
    }

    /// Bir token gözler; birimler/olaylar `out`a eklenir.
    pub fn observe(&mut self, v: &Vocab, id: u32, out: &mut ObsOut) -> Row {
        let at = self.t;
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
            let mut col = Collect { out, at, bits: 0, closed: None };
            if id == EOS && !self.ended {
                self.lx.finish(&mut col);
                self.ended = true;
            }
            let (bits, closed) = (col.bits, col.closed);
            self.fill(&mut row, 0, bits, closed, false);
            row.set(ch::CONTROL, c, Status::Known);
            row.set(ch::UTF8, utf8v::ASCII, Status::Inapplicable);
            row.set(ch::PIECE_ROLE, role::CONT, Status::Inapplicable);
            return row;
        }
        let bytes = v.surface(id);
        let opens0 = self.lx.opens();
        let mut col = Collect { out, at, bits: 0, closed: None };
        if !self.ended {
            for &b in bytes {
                self.lx.feed(b, &mut col);
            }
        }
        let (bits, closed) = (col.bits, col.closed);
        let opened = self.lx.opens() - opens0;
        let (multi, bad) = self.utf8.feed(bytes);
        self.fill(&mut row, opened, bits, closed, true);
        row.set(ch::CONTROL, control::CONTENT, Status::Known);
        let (u, us) = if bad {
            (utf8v::INVALID, Status::Known)
        } else if self.utf8.need > 0 {
            (utf8v::PARTIAL, Status::Pending)
        } else if multi {
            (utf8v::UTF8, Status::Known)
        } else {
            (utf8v::ASCII, Status::Known)
        };
        row.set(ch::UTF8, u, us);
        row
    }

    fn fill(&self, row: &mut Row, opened: u64, bits: u8, closed: Option<(u8, Status)>, content: bool) {
        let sn = self.lx.snapshot();
        row.set(ch::LANG, sn.lang, sn.lang_st);
        row.set(ch::REGION, sn.region, sn.region_st);
        row.set(ch::LEX_KIND, sn.kind, sn.kind_st);
        row.set(ch::LEX_SUBKIND, sn.sub, sn.sub_st);
        row.set(ch::DELIM_DEPTH, sn.depth, sn.depth_st);
        row.set(ch::INDENT_DEPTH, sn.indent, sn.indent_st);
        row.set(ch::IDENT_SHAPE, sn.shape, sn.shape_st);
        row.set(ch::SYMBOL_ROLE, sn.sym, sn.sym_st);
        row.set(ch::LAYOUT, sn.layout, Status::Known);
        if content {
            let r = match opened {
                0 => role::CONT,
                1 => role::BEGIN,
                _ => role::MULTI,
            };
            row.set(ch::PIECE_ROLE, r, if self.lx.la_pending() { Status::Pending } else { Status::Known });
        }
        row.set(ch::EVENT, bits, Status::Known);
        match closed {
            Some((k, st)) => row.set(ch::CLOSED_KIND, k, st),
            None => row.set(ch::CLOSED_KIND, kind::NONE, Status::Inapplicable),
        }
    }

    /// Belge sonu (EOS gözlenmediyse): bekleyen olaylar `available_at = T` alır.
    pub fn finish(&mut self, out: &mut ObsOut) {
        if self.ended {
            return;
        }
        let at = self.t;
        let mut col = Collect { out, at, bits: 0, closed: None };
        self.lx.finish(&mut col);
        self.ended = true;
    }
}
