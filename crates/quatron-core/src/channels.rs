//! Ortak nedensel kanal kayıt defteri ve adaptörü (`UnifiedRow`, `UNCH = 20`, `available_at <= t`).
//!
//! Her token için sabit genişlikli `20 × u8` değer ve `20 × u8` durum (`0 Known, 1 Ambiguous,
//! 2 Unknown, 3 Inapplicable, 4 Pending`) satırı üretilir:
//!
//! * `0..6` ortak `core.*` sütunları (`domain`, `control`, `utf8`, `shape`, `sublang`, `piece_role`),
//! * `6..20` alan-özel `dom.c0..c13` projeksiyonu:
//!   - `tr` (`KoktenV2` 19 UD kanalından 14 temel morfolojik kanal),
//!   - `en` (`English_Tokenizer` 11 kanalından 10 dilbilgisel kanal),
//!   - `code` / `math` (`Codex_Tokenizer` 14 kanalından 10 yapısal/lexer kanalı).
//!
//! **Nedensellik (`available_at <= t`):** Gözlemci yalnız `0..=t` token yüzeylerini işler;
//! gelecek tokenlar geçmiş satırları asla değiştiremez.

use crate::control::{BOS, EOS, N_SPECIAL, PAD, UNK};
use crate::hash::Digest;
use crate::router::{DomainId, Route};
use crate::unified::UnifiedVocab;
use serde::{Deserialize, Serialize};

/// Ortak kanal sayısı (sabit genişlikli `uint8` projeksiyon).
pub const UNCH: usize = 20;

/// Durum kodları (`KoktenV2`, `Codex`, `English` ile birebir aynı sayılar).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    pub const NAMES: [&'static str; 5] = ["known", "ambiguous", "unknown", "inapplicable", "pending"];

    pub const fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

pub mod ch {
    pub const DOMAIN: usize = 0;
    pub const CONTROL: usize = 1;
    pub const UTF8: usize = 2;
    pub const SHAPE: usize = 3;
    pub const SUBLANG: usize = 4;
    pub const PIECE_ROLE: usize = 5;
    pub const DOM_BASE: usize = 6;
}

pub mod ctrl_val {
    pub const CONTENT: u8 = 0;
    pub const PAD: u8 = 1;
    pub const UNK: u8 = 2;
    pub const BOS: u8 = 3;
    pub const EOS: u8 = 4;
    pub const OTHER_SPECIAL: u8 = 5;
    pub const THINK_OPEN: u8 = 6;
    pub const THINK_CLOSE: u8 = 7;
}

pub mod utf8_val {
    pub const ASCII: u8 = 0;
    pub const UTF8: u8 = 1;
    pub const PARTIAL: u8 = 2;
    pub const INVALID: u8 = 3;
}

pub mod shape_val {
    pub const OTHER: u8 = 0;
    pub const LOWER: u8 = 1;
    pub const UPPER: u8 = 2;
    pub const CAP: u8 = 3;
    pub const CAMEL: u8 = 4;
    pub const PASCAL: u8 = 5;
    pub const SNAKE: u8 = 6;
    pub const SCREAMING: u8 = 7;
    pub const DIGIT: u8 = 8;
    pub const PUNCT: u8 = 9;
    pub const WS: u8 = 10;
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ChannelInfo {
    pub id: u8,
    pub name: &'static str,
    pub doc: &'static str,
}

pub const CHANNELS: [ChannelInfo; UNCH] = [
    ChannelInfo { id: 0, name: "core.domain", doc: "0=tr, 1=en, 2=code, 3=math" },
    ChannelInfo { id: 1, name: "core.control", doc: "0=content, 1=pad, 2=unk, 3=bos, 4=eos, 5=other, 6=think_open, 7=think_close" },
    ChannelInfo { id: 2, name: "core.utf8", doc: "0=ascii, 1=utf8, 2=partial, 3=invalid" },
    ChannelInfo { id: 3, name: "core.shape", doc: "yüzey biçimi (lower/upper/cap/camel/pascal/snake/digit/punct/ws)" },
    ChannelInfo { id: 4, name: "core.sublang", doc: "Codex Lang u8 (code/math için; tr/en için Inapplicable)" },
    ChannelInfo { id: 5, name: "core.piece_role", doc: "0=cont, 1=begin, 2=multi" },
    ChannelInfo { id: 6, name: "dom.c0", doc: "tr:UPOS | en:LEXEME | code/math:region" },
    ChannelInfo { id: 7, name: "dom.c1", doc: "tr:CASE | en:POS | code/math:lex_kind" },
    ChannelInfo { id: 8, name: "dom.c2", doc: "tr:NUMBER | en:MORPH | code/math:lex_subkind" },
    ChannelInfo { id: 9, name: "dom.c3", doc: "tr:PERSON | en:NOMINAL | code/math:delim_depth" },
    ChannelInfo { id: 10, name: "dom.c4", doc: "tr:NUMBER_PSOR | en:PRONOMINAL | code/math:indent_depth" },
    ChannelInfo { id: 11, name: "dom.c5", doc: "tr:PERSON_PSOR | en:DEGREE | code/math:ident_shape" },
    ChannelInfo { id: 12, name: "dom.c6", doc: "tr:TENSE | en:VERBFORM | code/math:symbol_role" },
    ChannelInfo { id: 13, name: "dom.c7", doc: "tr:ASPECT | en:VP | code/math:event" },
    ChannelInfo { id: 14, name: "dom.c8", doc: "tr:MOOD | en:ORTH | code/math:closed_kind" },
    ChannelInfo { id: 15, name: "dom.c9", doc: "tr:EVIDENT | en:SHAPE | code/math:layout" },
    ChannelInfo { id: 16, name: "dom.c10", doc: "tr:POLARITY | en/code/math:Inapplicable" },
    ChannelInfo { id: 17, name: "dom.c11", doc: "tr:VOICE | en/code/math:Inapplicable" },
    ChannelInfo { id: 18, name: "dom.c12", doc: "tr:VERBFORM | en/code/math:Inapplicable" },
    ChannelInfo { id: 19, name: "dom.c13", doc: "tr:DERIV | en/code/math:Inapplicable" },
];

pub fn registry_hash() -> String {
    let mut d = Digest::new();
    d.str("quatron-channels-v1").u64(UNCH as u64);
    for c in CHANNELS {
        d.u64(c.id as u64).str(c.name);
    }
    d.finish_hex()
}

/// Bir tokenın ortak kanal satırı.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnifiedRow {
    pub value: [u8; UNCH],
    pub status: [u8; UNCH],
}

impl Default for UnifiedRow {
    fn default() -> Self {
        UnifiedRow {
            value: [0; UNCH],
            status: [Status::Inapplicable as u8; UNCH],
        }
    }
}

impl UnifiedRow {
    #[inline]
    pub fn set(&mut self, c: usize, val: u8, st: Status) {
        self.value[c] = val;
        self.status[c] = st as u8;
    }

    #[inline]
    pub fn set_raw(&mut self, c: usize, val: u8, st: u8) {
        self.value[c] = val;
        self.status[c] = st.min(4);
    }
}

/// Kapanmış nedensel birim kaydı (`available_at <= t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnifiedUnit {
    pub domain: DomainId,
    pub start: u64,
    pub end: u64,
    pub kind: u8,
    pub available_at: u32,
}

/// Token sınırında UTF-8 durum makinesi (O(1) sabit bellek).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Utf8State {
    need: u8,
    lo: u8,
    hi: u8,
}

impl Utf8State {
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

/// Türkçe birim kapanışı için hafif, tamamen nedensel ve serileştirilebilir sözcük biriktiricisi.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct TrWordState {
    buf: Vec<u8>,
    start: u64,
}

/// Üç motoru tek çatı altında nedensel gözlemleyen birleşik gözlemci.
///
/// Tüm alanlar serileştirilebilir olduğundan `Stream::checkpoint` / `restore` bit düzeyinde
/// aynı gözlem satırlarını üretir.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnifiedObserver {
    utf8: Utf8State,
    t: u32,
    byte_pos: u64,
    ended: bool,
    // Codex alt gözlemcisi (aktif kod/math dili)
    code_lang: codex_core::Lang,
    code_obs: codex_core::observe::Observer,
    // English alt gözlemcisi
    en_obs: english_core::observe::Observer,
    // Türkçe nedensel birim biriktiricisi (KoktenV2 Analyzer::global() ile sıfır ek durum)
    tr_word: TrWordState,
}

impl Default for UnifiedObserver {
    fn default() -> Self {
        Self::new()
    }
}

impl UnifiedObserver {
    pub fn new() -> Self {
        let code_lang = codex_core::Lang::Generic;
        let lex_cfg = codex_core::lexer::LexConfig { nl_attach: true, code_merge: true, ..Default::default() };
        UnifiedObserver {
            utf8: Utf8State::default(),
            t: 0,
            byte_pos: 0,
            ended: false,
            code_lang,
            code_obs: codex_core::observe::Observer::new(code_lang, codex_core::Status::Unknown, lex_cfg),
            en_obs: english_core::observe::Observer::new(),
            tr_word: TrWordState::default(),
        }
    }

    pub fn tokens(&self) -> u32 {
        self.t
    }

    /// Tek bir birleşik tokenı gözlemler ve `available_at <= t` garantili satır + kapanan birimleri üretir.
    pub fn observe(
        &mut self,
        uv: &UnifiedVocab,
        id: u32,
        route: Route,
        code_v: &codex_core::Vocab,
        en_v: &english_core::Vocab,
        units_out: &mut Vec<UnifiedUnit>,
    ) -> UnifiedRow {
        let at = self.t;
        self.t += 1;
        let mut row = UnifiedRow::default();
        let dom = route.domain_id();
        row.set(ch::DOMAIN, dom as u8, Status::Known);

        // 1) Kontrol tokenları (0..16)
        if id < N_SPECIAL {
            let cv = match id {
                PAD => ctrl_val::PAD,
                UNK => ctrl_val::UNK,
                BOS => ctrl_val::BOS,
                EOS => ctrl_val::EOS,
                _ => ctrl_val::OTHER_SPECIAL,
            };
            if id == EOS && !self.ended {
                self.close_tr_word(at, units_out);
                self.ended = true;
            }
            row.set(ch::CONTROL, cv, Status::Known);
            row.set(ch::UTF8, utf8_val::ASCII, Status::Inapplicable);
            row.set(ch::SHAPE, shape_val::OTHER, Status::Inapplicable);
            row.set(ch::SUBLANG, 0, Status::Inapplicable);
            row.set(ch::PIECE_ROLE, 0, Status::Inapplicable);
            return row;
        }

        let surf = uv.surface(id);
        let tok_start = self.byte_pos;
        self.byte_pos += surf.len() as u64;

        // V3 düşünme sınırları (<think> / </think>)
        if route == Route::ThinkOpen || uv.think_open_id() == Some(id) {
            self.close_tr_word(at, units_out);
            row.set(ch::CONTROL, ctrl_val::THINK_OPEN, Status::Known);
            row.set(ch::UTF8, utf8_val::ASCII, Status::Known);
            row.set(ch::SHAPE, shape_val::PUNCT, Status::Known);
            row.set(ch::SUBLANG, 0, Status::Inapplicable);
            row.set(ch::PIECE_ROLE, 1, Status::Known);
            return row;
        }
        if route == Route::ThinkClose || uv.think_close_id() == Some(id) {
            self.close_tr_word(at, units_out);
            row.set(ch::CONTROL, ctrl_val::THINK_CLOSE, Status::Known);
            row.set(ch::UTF8, utf8_val::ASCII, Status::Known);
            row.set(ch::SHAPE, shape_val::PUNCT, Status::Known);
            row.set(ch::SUBLANG, 0, Status::Inapplicable);
            row.set(ch::PIECE_ROLE, 1, Status::Known);
            return row;
        }

        row.set(ch::CONTROL, ctrl_val::CONTENT, Status::Known);

        // Ortak UTF-8 durum makinesi
        let (multi, bad) = self.utf8.feed(surf);
        let (uv_code, uv_st) = if bad {
            (utf8_val::INVALID, Status::Known)
        } else if self.utf8.need > 0 {
            (utf8_val::PARTIAL, Status::Pending)
        } else if multi {
            (utf8_val::UTF8, Status::Known)
        } else {
            (utf8_val::ASCII, Status::Known)
        };
        row.set(ch::UTF8, uv_code, uv_st);
        row.set(ch::SHAPE, classify_shape(surf), Status::Known);

        // Alan-özel nedensel projeksiyon
        match route {
            Route::Code(_) | Route::Math => {
                self.close_tr_word(at, units_out);
                let target_lang = match route {
                    Route::Code(lang) => lang,
                    _ => codex_core::Lang::Math,
                };
                if self.code_lang != target_lang {
                    let lex_cfg = codex_core::lexer::LexConfig { nl_attach: true, code_merge: true, ..Default::default() };
                    self.code_lang = target_lang;
                    self.code_obs = codex_core::observe::Observer::new(target_lang, codex_core::Status::Known, lex_cfg);
                }
                row.set(ch::SUBLANG, target_lang as u8, Status::Known);
                let mut obs_out = codex_core::observe::ObsOut::default();
                let crow = if let Some(cid) = code_v.get(surf) {
                    self.code_obs.observe(code_v, cid, &mut obs_out)
                } else {
                    // Tek tek baytlardan gözle (%100 kayıpsız yedek)
                    let mut last = codex_core::observe::Row::default();
                    for &b in surf {
                        last = self.code_obs.observe(code_v, codex_core::vocab::BYTE_BASE + b as u32, &mut obs_out);
                    }
                    last
                };
                // Codex kanalları:
                // 3:REGION, 4:LEX_KIND, 5:LEX_SUBKIND, 6:DELIM_DEPTH, 7:INDENT_DEPTH,
                // 8:IDENT_SHAPE, 9:PIECE_ROLE, 10:SYMBOL_ROLE, 11:EVENT, 12:CLOSED_KIND, 13:LAYOUT
                row.set_raw(ch::PIECE_ROLE, crow.value[9], crow.status[9]);
                const MAP: [usize; 10] = [3, 4, 5, 6, 7, 8, 10, 11, 12, 13];
                for (dst, &src) in MAP.iter().enumerate() {
                    row.set_raw(ch::DOM_BASE + dst, crow.value[src], crow.status[src]);
                }
                for u in obs_out.units {
                    let len = u.end.saturating_sub(u.start);
                    let u_end = (tok_start + surf.len() as u64).min(self.byte_pos);
                    let u_start = u_end.saturating_sub(len);
                    units_out.push(UnifiedUnit {
                        domain: dom,
                        start: u_start,
                        end: u_end,
                        kind: u.kind,
                        available_at: at,
                    });
                }
            }
            Route::En => {
                self.close_tr_word(at, units_out);
                row.set(ch::SUBLANG, 0, Status::Inapplicable);
                let mut obs_out = english_core::observe::ObsOut::default();
                let erow = if let Some(eid) = en_v.get(surf) {
                    self.en_obs.observe(en_v, eid, &mut obs_out)
                } else {
                    let mut last = english_core::observe::Row::default();
                    for &b in surf {
                        last = self.en_obs.observe(en_v, english_core::vocab::BYTE_BASE + b as u32, &mut obs_out);
                    }
                    last
                };
                // English kanalları: 1:SHAPE, 2:ORTH, 3:LEXEME, 4:POS, 5:MORPH, 6:NOMINAL, 7:PRONOMINAL, 8:DEGREE, 9:VERBFORM, 10:VP
                let begin = surf.first().is_some_and(|&b| b == b' ' || b == b'\n' || b == b'\t');
                row.set(ch::PIECE_ROLE, u8::from(begin || tok_start == 0), Status::Known);
                const EN_MAP: [usize; 10] = [3, 4, 5, 6, 7, 8, 9, 10, 2, 1];
                for (dst, &src) in EN_MAP.iter().enumerate() {
                    row.set_raw(ch::DOM_BASE + dst, erow.value[src], erow.status[src]);
                }
                for u in obs_out.units {
                    let len = u.end.saturating_sub(u.start);
                    let u_end = self.byte_pos;
                    let u_start = u_end.saturating_sub(len);
                    units_out.push(UnifiedUnit {
                        domain: DomainId::En,
                        start: u_start,
                        end: u_end,
                        kind: u.kind,
                        available_at: at,
                    });
                }
            }
            Route::Tr => {
                row.set(ch::SUBLANG, 0, Status::Inapplicable);
                self.observe_tr_surface(surf, tok_start, at, &mut row, units_out);
            }
            Route::ThinkOpen | Route::ThinkClose => unreachable!(),
        }

        row
    }

    /// Türkçe yüzey baytlarını nedensel sözcük biriktiricisinden geçirir;
    /// yalnız kapanan sözcüklerde `KoktenV2` `Analyzer` + 19 UD kanalından 14 temel kanalı doldurur.
    fn observe_tr_surface(
        &mut self,
        surf: &[u8],
        tok_start: u64,
        at: u32,
        row: &mut UnifiedRow,
        units_out: &mut Vec<UnifiedUnit>,
    ) {
        let mut closed_feat: Option<kokten2::features::FeatureRow> = None;
        let mut opened_any = false;
        for (idx, &b) in surf.iter().enumerate() {
            let bp = tok_start + idx as u64;
            let is_sep = b.is_ascii_whitespace() || (b.is_ascii_punctuation() && b != b'\'');
            if is_sep {
                if !self.tr_word.buf.is_empty() {
                    if let Some(fr) = self.close_tr_word(at, units_out) {
                        closed_feat = Some(fr);
                    }
                }
            } else {
                if self.tr_word.buf.is_empty() {
                    self.tr_word.start = bp;
                    opened_any = true;
                }
                if self.tr_word.buf.len() < 128 {
                    self.tr_word.buf.push(b);
                }
            }
        }
        row.set(ch::PIECE_ROLE, u8::from(opened_any), Status::Known);
        if let Some(fr) = closed_feat {
            // KoktenV2'nin ilk 13 UD kanalı (UPOS..VERBFORM) + 15:DERIV → dom.c0..c13
            for i in 0..13 {
                row.set_raw(ch::DOM_BASE + i, fr.value[i], fr.status[i]);
            }
            row.set_raw(ch::DOM_BASE + 13, fr.value[15], fr.status[15]);
        } else if !self.tr_word.buf.is_empty() {
            // Sözcük hâlâ açık → Pending (geleceğe sızıntı yok!)
            for i in 0..14 {
                row.set(ch::DOM_BASE + i, 0, Status::Pending);
            }
        }
    }

    fn close_tr_word(&mut self, at: u32, units_out: &mut Vec<UnifiedUnit>) -> Option<kokten2::features::FeatureRow> {
        if self.tr_word.buf.is_empty() {
            return None;
        }
        let start = self.tr_word.start;
        let end = start + self.tr_word.buf.len() as u64;
        let res = if let Ok(w) = std::str::from_utf8(&self.tr_word.buf) {
            let an = kokten2::Analyzer::global();
            let ua = if let Some((idx, ch)) = w.char_indices().find(|&(_, c)| kokten2::pretok::is_apostrophe(c)) {
                let base_end = idx as u32;
                let apos_end = (idx + ch.len_utf8()) as u32;
                let is_num = idx > 0 && w[..idx].bytes().all(|b| b.is_ascii_digit());
                let kind = if is_num {
                    kokten2::analyzer::UnitKind::AposNumber
                } else {
                    kokten2::analyzer::UnitKind::AposWord
                };
                let parts = kokten2::analyzer::UnitParts { kind, base_end, apos_end, len: w.len() as u32 };
                an.analyze_apostrophe(w, &parts)
            } else {
                an.analyze_word(w)
            };
            let mut fr = kokten2::features::FeatureRow::default();
            kokten2::features::word_features(&ua, w, &mut fr);
            units_out.push(UnifiedUnit {
                domain: DomainId::Tr,
                start,
                end,
                kind: ua.kind as u8,
                available_at: at,
            });
            Some(fr)
        } else {
            None
        };
        self.tr_word.buf.clear();
        res
    }

    /// Belge sonu: açık kalan Türkçe sözcüğü `available_at = T` olarak kapatır.
    pub fn finish(&mut self, units_out: &mut Vec<UnifiedUnit>) {
        if self.ended {
            return;
        }
        let at = self.t;
        self.close_tr_word(at, units_out);
        self.ended = true;
    }
}

#[inline]
fn classify_shape(s: &[u8]) -> u8 {
    if s.is_empty() {
        return shape_val::OTHER;
    }
    let body = if s[0] == b' ' && s.len() > 1 { &s[1..] } else { s };
    if body.iter().all(|b| b.is_ascii_whitespace()) {
        return shape_val::WS;
    }
    if body.iter().all(|b| b.is_ascii_digit()) {
        return shape_val::DIGIT;
    }
    if body.iter().all(|b| b.is_ascii_punctuation()) {
        return shape_val::PUNCT;
    }
    let mut has_lo = false;
    let mut has_up = false;
    let mut has_us = false;
    let mut has_lo_up = false;
    let mut prev_lo = false;
    for &b in body {
        if b.is_ascii_lowercase() {
            has_lo = true;
            prev_lo = true;
        } else if b.is_ascii_uppercase() {
            has_up = true;
            if prev_lo {
                has_lo_up = true;
            }
            prev_lo = false;
        } else if b == b'_' {
            has_us = true;
            prev_lo = false;
        } else {
            prev_lo = false;
        }
    }
    if has_us {
        return match (has_lo, has_up) {
            (true, false) => shape_val::SNAKE,
            (false, true) => shape_val::SCREAMING,
            _ => shape_val::OTHER,
        };
    }
    match (has_lo, has_up) {
        (true, false) => shape_val::LOWER,
        (false, true) => shape_val::UPPER,
        (true, true) => {
            if body[0].is_ascii_uppercase() {
                if has_lo_up {
                    shape_val::PASCAL
                } else {
                    shape_val::CAP
                }
            } else if has_lo_up {
                shape_val::CAMEL
            } else {
                shape_val::OTHER
            }
        }
        _ => shape_val::OTHER,
    }
}
