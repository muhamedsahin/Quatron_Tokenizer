//! Kod modu: tanımlayıcı, sayı, operatör (en uzun eşleşme), ayraç, girinti, satır
//! birleştirme, string açılışı ve bütün ileri bakış çözümleri.

use super::*;
use crate::lang::OpKind;

/// Tek boşluğun bağlanabileceği başlangıçlar.
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub(super) enum Start {
    Newline,
    Cr,
    Ws,
    Splice,
    LatexCmd,
    Quote,
    Tick,
    Dollar,
    BashHash,
    Ident,
    Num,
    Delim,
    Op,
    PathStart,
    Punct,
    Other,
}

#[inline]
pub(crate) fn is_scheme(w: &[u8]) -> bool {
    let mut b = [0u8; 8];
    if w.is_empty() || w.len() > 5 {
        return false;
    }
    for (i, &c) in w.iter().enumerate() {
        b[i] = c.to_ascii_lowercase();
    }
    matches!(&b[..w.len()], b"http" | b"https" | b"file" | b"ws" | b"wss" | b"ftp" | b"ftps" | b"ssh" | b"git")
}

impl Lexer {
    /// Tek adım: bekleyen ileri bakış varsa onu, yoksa etkin modu çalıştırır.
    pub(super) fn step<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) -> Refeed {
        self.ring.b[(p as usize) % super::RING] = b;
        if !self.la.is_empty() {
            return self.la_step(b, p, s);
        }
        let veto = std::mem::replace(&mut self.veto, false);
        match self.cur {
            Mode::Code => self.code(b, p, s, veto),
            Mode::Text => {
                if p == 0 && b == b'#' {
                    self.cur = Mode::Shebang;
                    self.delim.clear();
                    return self.shebang(b, p, s);
                }
                self.prose(b, p, s, true, true, veto)
            }
            Mode::Shebang => self.shebang(b, p, s),
            Mode::LineComment { .. } => self.line_comment(b, p, s, veto),
            Mode::BlockComment { depth, doc } => self.block_comment(depth, doc, b, p, s, veto),
            Mode::Str(st) => self.string(st, b, p, s, veto),
            Mode::CppRawOpen => self.cpp_raw_open(b, p, s),
            Mode::Regex { class, flags } => self.regex(class, flags, b, p, s, veto),
            Mode::HeredocDelim { strip, quote, started } => self.heredoc_delim(strip, quote, started, b, p, s),
            Mode::Heredoc { .. } => self.heredoc(b, p, s, veto),
            Mode::DollarOpen => self.dollar_open(b, p, s),
        }
    }

    // -----------------------------------------------------------------------
    // Kod modu
    // -----------------------------------------------------------------------

    pub(super) fn code<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S, veto: bool) -> Refeed {
        // Bash/genel sözcük içi URL/Path sürüyor mu?
        if self.urlk != 0
            && self.url_byte(b, p, s) {
                return None;
            }
        if self.u.open {
            match self.u.kind {
                kind::IDENTIFIER => {
                    if self.ident_cont(b) {
                        self.ident_byte(b, p, s);
                        return None;
                    }
                    return self.ident_end(b, p, s);
                }
                kind::NUMBER => {
                    if let Some(r) = self.number_byte(b, p, s) {
                        return r;
                    }
                    self.close_number(p, s);
                }
                kind::WHITESPACE | kind::INDENT => {
                    if is_hspace(b) {
                        self.ws_byte(b, p, s);
                        return None;
                    }
                    self.close_unit(p, s);
                }
                kind::TEXT => {
                    // Bash sözcük noktalaması koşusu
                    if self.fam() == Family::Bash && Self::bash_word_punct(b) {
                        self.add(p, Pk::Punct, s);
                        return None;
                    }
                    self.close_unit(p, s);
                    self.word_start = false;
                }
                _ => self.close_unit(p, s),
            }
        }
        self.code_start(b, p, s, veto)
    }

    #[inline]
    pub(super) fn bash_word_punct(b: u8) -> bool {
        matches!(b, b'-' | b'/' | b'.' | b':' | b',' | b'%' | b'+' | b'~' | b'@' | b'^' | b'*' | b'?' | b'[' | b']')
    }

    #[inline]
    pub(super) fn ident_start_byte(&self, b: u8) -> bool {
        if self.fam() == Family::Math {
            return b.is_ascii_alphabetic() || b >= 0x80;
        }
        b.is_ascii_alphabetic() || b == b'_' || b >= 0x80 || (b == b'$' && self.pack().pack.dollar_ident)
    }

    #[inline]
    pub(super) fn ident_cont(&self, b: u8) -> bool {
        if self.fam() == Family::Math {
            if self.u.open && self.u.sub == sub::LATEX_CMD {
                return b.is_ascii_alphabetic();
            }
            return b.is_ascii_alphabetic() || b >= 0x80;
        }
        self.ident_start_byte(b) || b.is_ascii_digit()
    }

    pub(super) fn classify_start(&self, b: u8, veto: bool) -> Start {
        let c = self.pack();
        let fam = c.pack.family;
        match b {
            b'\n' => return Start::Newline,
            b'\r' => return Start::Cr,
            b' ' | b'\t' | 0x0b | 0x0c => return Start::Ws,
            b'\\' => match fam {
                Family::Math => return Start::LatexCmd,
                Family::PowerShell | Family::Batch => {}
                _ => return Start::Splice,
            },
            b'`' if fam == Family::PowerShell => return Start::Splice,
            _ => {}
        }
        if fam == Family::Rust && b == b'\'' {
            return Start::Tick;
        }
        if c.quote[b as usize] {
            return Start::Quote;
        }
        if b == b'<' && matches!(fam, Family::C | Family::Cpp) && self.prev.include {
            // `#include <başlık.h>`
            return Start::Quote;
        }
        if matches!(fam, Family::Bash | Family::Sql | Family::Math | Family::PowerShell | Family::Dockerfile) && b == b'$' {
            return Start::Dollar;
        }
        if fam == Family::Bash {
            if b == b'#' {
                return if self.word_start { Start::BashHash } else { Start::Punct };
            }
            if self.word_start && !veto && matches!(b, b'/' | b'.' | b'~') {
                return Start::PathStart;
            }
        }
        if matches!(fam, Family::PowerShell | Family::Dockerfile) && self.word_start && !veto && matches!(b, b'/' | b'.' | b'~') {
            return Start::PathStart;
        }
        if self.ident_start_byte(b) {
            return Start::Ident;
        }
        if b.is_ascii_digit() {
            return Start::Num;
        }
        if c.delim[b as usize] {
            return Start::Delim;
        }
        if c.ops.starts(b) {
            return Start::Op;
        }
        if fam == Family::Bash && Self::bash_word_punct(b) {
            return Start::Punct;
        }
        Start::Other
    }

    pub(super) fn code_start<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S, veto: bool) -> Refeed {
        let st = self.classify_start(b, veto);
        let math = self.fam() == Family::Math;
        let attach = match st {
            Start::Ident | Start::Delim | Start::Quote | Start::Op | Start::Tick => true,
            Start::Num | Start::Dollar => !math,
            _ => false,
        } && self.single_space(p);
        let keep = attach
            || (st == Start::Delim && self.pk == Pk::Delim)
            || (st == Start::Quote && self.pk == Pk::Delim)
            || (st == Start::Punct && self.pk == Pk::Punct);
        if !keep {
            self.flush(p, s);
        } else if attach {
            self.plead = true;
        }
        match st {
            Start::Newline => {
                self.newline(p, 1, s);
                None
            }
            Start::Cr | Start::Splice | Start::LatexCmd | Start::Tick | Start::Dollar | Start::PathStart => {
                self.la_begin(b, p, match st {
                    Start::Cr => La::Cr,
                    Start::Splice => La::Splice,
                    Start::LatexCmd => La::LatexCmd,
                    Start::Tick => La::Tick,
                    Start::Dollar => La::Dollar,
                    _ => La::PathStart,
                });
                if matches!(st, Start::Tick | Start::Dollar | Start::LatexCmd) {
                    self.sig_start(p, s);
                }
                None
            }
            Start::Ws => {
                self.ws_start(b, p, s);
                None
            }
            Start::Quote => self.string_open(b, p, s, false),
            Start::BashHash => {
                // Bash yorumu yalnız sözcük başında
                self.open_unit(p, kind::COMMENT, sub::LINE, Status::Known);
                self.pk = Pk::Other;
                self.add(p, Pk::Other, s);
                self.emit(p + 1, PieceClass::Atom, s);
                self.pk = Pk::None;
                self.cur = Mode::LineComment { doc: false };
                self.body_reset(false);
                None
            }
            Start::Ident => {
                self.ident_start(b, p, s);
                None
            }
            Start::Num => {
                self.number_start(b, p, s);
                None
            }
            Start::Delim => self.delimiter(b, p, s),
            Start::Op => {
                self.la_begin(b, p, La::Op);
                let (_, more) = self.pack().ops.longest(self.la.as_slice());
                if !more {
                    return self.op_resolve(s);
                }
                None
            }
            Start::Punct => {
                self.sig_start(p, s);
                if !(self.u.open && self.u.kind == kind::TEXT) {
                    self.open_unit(p, kind::TEXT, sub::PUNCT, Status::Known);
                }
                self.pk = Pk::Punct;
                self.add(p, Pk::Punct, s);
                None
            }
            Start::Other => {
                self.other_byte(b, p, s);
                None
            }
        }
    }

    pub(super) fn la_begin(&mut self, b: u8, p: u64, k: La) {
        debug_assert!(self.la.is_empty());
        self.la.push(b);
        self.la_pos = p;
        self.la_kind = k;
    }

    #[inline]
    pub(super) fn la_clear(&mut self) {
        self.la.clear();
        self.la_kind = La::None;
    }

    /// Önemli bir kod birimi başlıyor: taze satırda girinti kararı verilir.
    pub(super) fn sig_start<S: LexSink>(&mut self, _p: u64, s: &mut S) {
        if self.fresh {
            self.fresh = false;
            if !self.cont {
                self.indent_check(s);
            }
        }
    }

    pub(super) fn indent_check<S: LexSink>(&mut self, s: &mut S) {
        let w = self.lead.min(u16::MAX as u32) as u16;
        self.under.imin = self.under.imin.min(w);
        let offside = self.pack().pack.offside;
        if self.ilost > 0 {
            // Taşma sonrası toparlanma noktası: sütun 0.
            if w == 0 {
                self.ilost = 0;
                self.istack.clear();
                self.ist = Status::Known;
                if S::EVENTS {
                    s.event(LexEvent::Dedent { depth: 0, status: Status::Known });
                }
            }
            return;
        }
        let top = self.istack.last().copied().unwrap_or(0);
        if w > top {
            if self.istack.len() < MAX_STACK {
                self.istack.push(w);
            } else {
                self.ilost += 1;
                if S::EVENTS {
                    s.event(LexEvent::Overflow { channel: crate::registry::ch::INDENT_DEPTH as u8 });
                }
            }
            if S::EVENTS {
                s.event(LexEvent::Indent { depth: self.istack.len() as u32 + self.ilost });
            }
        } else if w < top {
            while let Some(&t) = self.istack.last() {
                if t > w {
                    self.istack.pop();
                    if S::EVENTS {
                        let consistent_so_far = self.istack.last().copied().unwrap_or(0) >= w;
                        let st = if consistent_so_far { self.ist } else { Status::Unknown };
                        s.event(LexEvent::Dedent { depth: self.istack.len() as u32, status: st });
                    }
                } else {
                    break;
                }
            }
            let now = self.istack.last().copied().unwrap_or(0);
            if now != w {
                if offside {
                    // Python: yığında olmayan genişlik → tutarsız girinti.
                    self.ist = Status::Unknown;
                } else {
                    // Düzen düzeyi: yeni genişlik yeni düzey olur.
                    self.istack.push(w);
                }
            } else if w == 0 {
                self.ist = Status::Known;
            }
        } else if w == 0 {
            self.ist = Status::Known;
        }
    }

    // -- boşluk ---------------------------------------------------------------

    pub(super) fn ws_start<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) {
        if self.fresh {
            let k = if self.cont { kind::WHITESPACE } else { kind::INDENT };
            self.open_unit(p, k, if b == b'\t' { sub::TAB } else { sub::SPACE }, Status::Known);
            self.lead = 0;
        } else {
            self.open_unit(p, kind::WHITESPACE, if b == b'\t' { sub::TAB } else { sub::SPACE }, Status::Known);
        }
        self.ws_byte(b, p, s);
    }

    pub(super) fn ws_byte<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) {
        if self.fresh {
            self.lead = if b == b'\t' { (self.lead / 8 + 1) * 8 } else { self.lead + 1 };
            if b == b' ' {
                self.lead_space(p, s);
            } else {
                self.add(p, Pk::Tabs, s);
            }
        } else {
            if self.pk != Pk::Space {
                self.flush(p, s);
                self.pk = Pk::Space;
                self.sp1 = b == b' ';
            }
            self.add(p, Pk::Space, s);
        }
        self.word_start = true;
    }

    /// Satır başı boşluğu: v1/v2'de her 8 boşlukta bir atom; v3'te tek blok.
    pub(super) fn lead_space<S: LexSink>(&mut self, p: u64, s: &mut S) {
        if self.cfg.code_merge {
            self.add(p, Pk::Lead, s);
            return;
        }
        if self.pk != Pk::Lead {
            self.flush(p, s);
            self.pk = Pk::Lead;
        }
        if p + 1 - self.pstart == 8 {
            self.emit(p + 1, PieceClass::Atom, s);
        }
    }

    // -- satır sonu -------------------------------------------------------------

    /// Kod modunda satır sonu (`len` = 1 LF/CR, 2 CRLF). Parça `p`'den başlar.
    pub(super) fn newline<S: LexSink>(&mut self, p: u64, len: u64, s: &mut S) {
        debug_assert_eq!(self.pstart, p);
        let sb = if len == 2 {
            sub::CRLF
        } else if self.la_cr_alone {
            sub::CR
        } else {
            sub::LF
        };
        self.la_cr_alone = false;
        self.open_unit(p, kind::NEWLINE, sb, Status::Known);
        self.pk = Pk::Other;
        self.emit(p + len, if len == 2 { PieceClass::Atom } else { PieceClass::Block }, s);
        self.pk = Pk::None;
        self.close_unit(p + len, s);
        let cont = self.in_cont_brackets();
        if !cont && S::EVENTS {
            s.event(LexEvent::Newline);
        }
        self.cont = cont;
        self.under.nl = true;
        self.fresh = true;
        self.lead = 0;
        self.preproc = false;
        self.word_start = true;
        if self.fam() == Family::Batch {
            self.prev.valid = false;
        }
        if self.fam() == Family::Bash && !self.heredocs.is_empty() {
            let hd = self.heredocs[0];
            self.cur = Mode::Heredoc { strip: hd.strip, m: 0, mismatch: false, line_start: true };
            self.open_unit(p + len, kind::STRING, sub::HEREDOC, Status::Known);
            self.body_reset(true);
        }
    }

    // -- tanımlayıcı ------------------------------------------------------------

    pub(super) fn ident_start<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) {
        self.sig_start(p, s);
        self.pk = Pk::Ident;
        let role = self.role_from_prev();
        self.open_unit(p, kind::IDENTIFIER, sub::NONE, Status::Pending);
        self.u.role = role;
        if self.fam() == Family::Js && self.prev.op_is(b"#") {
            self.u.sub = sub::PRIVATE;
        }
        if self.preproc && self.prev.op_is(b"#") {
            self.u.sub = sub::DIRECTIVE;
        }
        self.w.clear();
        self.wlen = 0;
        self.wflags = 0;
        self.wlast = [0, 0];
        self.ident_byte(b, p, s);
        self.word_start = false;
    }

    pub(super) fn ident_byte<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) {
        let pk = if self.u.sub == sub::LATEX_CMD { Pk::Word } else { Pk::Ident };
        self.add(p, pk, s);
        self.word_track(b);
    }

    /// Sözcük tamponunu ve biçim bayraklarını günceller.
    pub(super) fn word_track(&mut self, b: u8) {
        self.w.push(b);
        let prev = self.wlast[1];
        self.wlen = self.wlen.saturating_add(1);
        if b.is_ascii_lowercase() {
            self.wflags |= WF_LOWER;
        } else if b.is_ascii_uppercase() {
            self.wflags |= WF_UPPER;
            if self.wlen == 1 {
                self.wflags |= WF_FIRST_UPPER;
            }
            if prev.is_ascii_lowercase() || prev.is_ascii_digit() {
                self.wflags |= WF_LOW_UP;
            }
        } else if b == b'_' {
            self.wflags |= WF_UNDERSCORE;
        } else if b >= 0x80 {
            self.wflags |= WF_NONASCII;
        } else if !b.is_ascii_digit() {
            self.wflags |= WF_OTHER;
        }
        self.wlast = [prev, b];
    }

    pub(super) fn role_from_prev(&self) -> u8 {
        let pv = self.prev;
        if !pv.valid {
            return sym::NONE;
        }
        if pv.decl {
            return sym::DECL;
        }
        if pv.op_is(b".") || pv.op_is(b"?.") || pv.op_is(b"->") {
            return sym::MEMBER;
        }
        if pv.op_is(b"::") {
            return sym::PATH;
        }
        if pv.op_is(b"@") && matches!(self.fam(), Family::Python | Family::Js | Family::Java | Family::CSharp | Family::Css) {
            return sym::DECORATOR;
        }
        sym::NONE
    }

    pub(super) fn ident_end<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) -> Refeed {
        let c = self.pack();
        let fam = c.pack.family;
        let w = self.w;
        let ws = w.as_slice();
        let short = self.wlen as usize == ws.len();
        if short && c.quote[b as usize] && c.is_string_prefix(ws) && self.u.sub == sub::NONE {
            return self.string_open(b, p, s, true);
        }
        if fam == Family::Rust && short {
            if b == b'\'' && ws == b"b" {
                return self.string_open(b, p, s, true);
            }
            if b == b'#' && matches!(ws, b"r" | b"br" | b"cr") {
                self.la_begin(b, p, La::RawHash);
                return None;
            }
        }
        if matches!(fam, Family::Bash | Family::PowerShell | Family::Batch | Family::Dockerfile | Family::Yaml | Family::Markdown)
            && b == b':'
            && short
            && is_scheme(ws)
        {
            self.la_begin(b, p, La::Scheme);
            return None;
        }
        if matches!(fam, Family::PowerShell | Family::Batch | Family::Dockerfile | Family::Yaml | Family::Markdown)
            && b == b':'
            && self.wlen == 1
            && ws[0].is_ascii_alphabetic()
        {
            self.la_begin(b, p, La::Drive);
            return None;
        }
        if fam == Family::Batch
            && short
            && ws.eq_ignore_ascii_case(b"rem")
            && matches!(b, b' ' | b'\t')
            && (!self.prev.valid || self.prev.op_is(b"@") || self.prev.op_is(b"&") || self.prev.op_is(b"&&") || self.prev.op_is(b"||"))
        {
            self.u.kind = kind::COMMENT;
            self.u.sub = sub::LINE;
            self.u.st = Status::Known;
            self.flush(p, s);
            self.cur = Mode::LineComment { doc: false };
            self.body_reset(false);
            return refeed(&[b], p);
        }
        self.close_ident(p, s);
        self.code_start(b, p, s, false)
    }

    pub(super) fn close_ident<S: LexSink>(&mut self, end: u64, s: &mut S) {
        let c = self.pack();
        let ws = self.w.as_slice();
        let full = self.wlen as usize == ws.len();
        let bits = if full { c.word_bits(ws) } else { 0 };
        let class = WordClass::from_bits(bits);
        let (k, sb, st) = match class {
            WordClass::Keyword => (
                kind::KEYWORD,
                if matches!(self.u.sub, sub::DIRECTIVE | sub::LATEX_CMD) { self.u.sub } else { sub::NONE },
                Status::Known,
            ),
            WordClass::Literal => (kind::KEYWORD, sub::LITERAL, Status::Known),
            WordClass::Soft => (kind::IDENTIFIER, sub::SOFT_KEYWORD, Status::Ambiguous),
            WordClass::Ident => (kind::IDENTIFIER, self.u.sub, Status::Known),
        };
        let decl = bits & crate::lang::W_DECL != 0;
        let expr_kw = class == WordClass::Literal || (full && matches!(ws, b"this" | b"super" | b"self" | b"Self"));
        let include = self.preproc && full && matches!(ws, b"include" | b"include_next" | b"import");
        self.u.kind = k;
        self.u.sub = sb;
        self.u.st = st;
        self.close_unit(end, s);
        self.prev.decl = decl;
        self.prev.expr_kw = expr_kw;
        self.prev.include = include;
        self.word_start = false;
    }

    // -- sayı -------------------------------------------------------------------

    pub(super) fn number_start<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) {
        self.sig_start(p, s);
        if self.fam() == Family::Math {
            // Matematik modu: her onluk rakam kendi tek baytlık basamak birimidir (aritmetik hizalama).
            self.open_unit(p, kind::NUMBER, sub::DIGIT, Status::Known);
            self.pk = Pk::Num;
            self.emit(p + 1, PieceClass::Block, s);
            self.pk = Pk::None;
            self.plead = false;
            self.close_unit(p + 1, s);
            self.word_start = false;
            return;
        }
        self.pk = Pk::Num;
        self.open_unit(p, kind::NUMBER, sub::INT, Status::Known);
        self.nbase = 10;
        self.ndot = false;
        self.nexp = false;
        self.nlast_e = false;
        self.w.clear();
        self.wlen = 0;
        self.wlast = [0, 0];
        self.number_add(b, p, s);
        self.word_start = false;
    }

    pub(super) fn number_add<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) {
        self.add(p, Pk::Num, s);
        self.w.push(b);
        self.wlen = self.wlen.saturating_add(1);
        self.wlast = [self.wlast[1], b];
        let l = b | 0x20;
        self.nlast_e = (self.nbase == 10 && l == b'e') || (self.nbase == 16 && l == b'p');
    }

    /// `Some(r)`: bayt sayıya ait/işlendi; `None`: sayı bitti.
    pub(super) fn number_byte<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) -> Option<Refeed> {
        let fam = self.fam();
        if self.wlen == 1 && self.w.as_slice() == b"0" && matches!(b | 0x20, b'x' | b'b' | b'o') && b.is_ascii_alphabetic() {
            self.nbase = match b | 0x20 {
                b'x' => 16,
                b'b' => 2,
                _ => 8,
            };
            self.u.sub = match self.nbase {
                16 => sub::HEX,
                2 => sub::BIN,
                _ => sub::OCT,
            };
            self.number_add(b, p, s);
            return Some(None);
        }
        if b.is_ascii_alphanumeric() || b == b'_' {
            if self.nbase == 10 && (b | 0x20) == b'e' && !self.nexp {
                self.nexp = true;
            }
            self.number_add(b, p, s);
            return Some(None);
        }
        if b == b'.' && self.nbase == 10 && !self.ndot && !self.nexp {
            self.la_begin(b, p, La::Dot);
            return Some(None);
        }
        if (b == b'+' || b == b'-') && self.nlast_e {
            self.la_begin(b, p, La::Exp);
            return Some(None);
        }
        if b == b'\'' && fam == Family::Cpp && self.wlast[1].is_ascii_hexdigit() {
            self.la_begin(b, p, La::CppSep);
            return Some(None);
        }
        None
    }

    pub(super) fn close_number<S: LexSink>(&mut self, end: u64, s: &mut S) {
        if self.nbase == 10 {
            self.u.sub = if self.ndot || self.nexp { sub::FLOAT } else { sub::INT };
            if self.fam() == Family::Js && self.wlast[1] == b'n' {
                self.u.sub = sub::BIGINT;
            }
        }
        self.close_unit(end, s);
        self.word_start = false;
    }

    // -- ayraç ------------------------------------------------------------------

    pub(super) fn delimiter<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) -> Refeed {
        self.sig_start(p, s);
        self.pk = Pk::Delim;
        self.add(p, Pk::Delim, s);
        self.word_start = true;
        match b {
            b'(' | b'[' | b'{' => {
                if b == b'(' && S::EVENTS {
                    let pv = self.prev;
                    if pv.valid && pv.kind == kind::IDENTIFIER {
                        s.event(LexEvent::Call { target: pv.uid, macro_: false });
                    } else if let Some(t) = pv.bang_target {
                        s.event(LexEvent::Call { target: t, macro_: true });
                    }
                }
                self.open_unit(p, kind::DELIMITER, sub::OPEN, Status::Known);
                self.push_frame(Frame::Bracket(b), s);
                if S::EVENTS {
                    s.event(LexEvent::Open { depth: self.brackets });
                }
                self.close_unit(p + 1, s);
            }
            b')' | b']' | b'}' => {
                let f = self.pop_for(b);
                let st = if f.is_some() { Status::Known } else { Status::Ambiguous };
                self.open_unit(p, kind::DELIMITER, sub::CLOSE, st);
                if let Some(Frame::Resume { st: sst, .. }) = f {
                    self.close_unit(p + 1, s);
                    self.flush(p + 1, s);
                    self.cur = Mode::Str(sst);
                    self.open_unit(p + 1, sst.kind, sst.sub, Status::Known);
                    self.body_reset(false);
                    return None;
                }
                if f.is_some() && S::EVENTS {
                    s.event(LexEvent::Shut { depth: self.brackets });
                }
                self.close_unit(p + 1, s);
            }
            _ => {
                self.open_unit(p, kind::DELIMITER, sub::SEPARATOR, Status::Known);
                self.close_unit(p + 1, s);
            }
        }
        None
    }

    // -- diğer bayt ---------------------------------------------------------------

    pub(super) fn other_byte<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) {
        self.sig_start(p, s);
        let (k, sb) = if b < 0x20 || b == 0x7f { (kind::ERROR, sub::NONE) } else { (kind::OPERATOR, sub::OTHER_OP) };
        self.open_unit(p, k, sb, if k == kind::ERROR { Status::Unknown } else { Status::Known });
        self.pk = Pk::Other;
        self.add(p, Pk::Other, s);
        self.flush(p + 1, s);
        self.close_unit(p + 1, s);
        self.word_start = false;
    }

    // -- operatör ---------------------------------------------------------------

    pub(super) fn regex_allowed(&self) -> (bool, Status) {
        let pv = self.prev;
        if !pv.valid {
            return (true, Status::Known);
        }
        match pv.kind {
            kind::IDENTIFIER | kind::NUMBER | kind::STRING | kind::CHAR | kind::REGEX => (false, Status::Known),
            kind::KEYWORD => (!pv.expr_kw, Status::Known),
            kind::DELIMITER => {
                if pv.sub == sub::CLOSE {
                    (false, Status::Ambiguous)
                } else {
                    (true, Status::Known)
                }
            }
            kind::OPERATOR => {
                if pv.op_is(b"++") || pv.op_is(b"--") {
                    (false, Status::Ambiguous)
                } else {
                    (true, Status::Known)
                }
            }
            _ => (true, Status::Known),
        }
    }

    /// Operatör ileri bakışını çözer; artan baytları geri verir.
    pub(super) fn op_resolve<S: LexSink>(&mut self, s: &mut S) -> Refeed {
        let c = self.pack();
        let la = self.la;
        let lp = self.la_pos;
        self.la_clear();
        let bytes = la.as_slice();
        let (t, _) = c.ops.longest(bytes);
        let Some(t) = t else {
            // İlk bayt yalnız önek: operatör değil.
            if c.pack.family == Family::Bash && Self::bash_word_punct(bytes[0]) {
                // Bash sözcük noktalaması (`+%s`, `-x`)
                self.sig_start(lp, s);
                self.open_unit(lp, kind::TEXT, sub::PUNCT, Status::Known);
                self.pk = Pk::Punct;
                self.add(lp, Pk::Punct, s);
                return if bytes.len() > 1 { refeed(&bytes[1..], lp + 1) } else { None };
            }
            self.other_byte(bytes[0], lp, s);
            return if bytes.len() > 1 { refeed(&bytes[1..], lp + 1) } else { None };
        };
        let k = t.len as usize;
        let end = lp + k as u64;
        let op = &bytes[..k];
        let fam = c.pack.family;
        match t.kind {
            OpKind::Op => {
                let was_fresh = self.fresh && !self.cont;
                if fam == Family::Js && (op == b"/" || op == b"/=") {
                    let (allowed, st) = self.regex_allowed();
                    if allowed {
                        self.sig_start(lp, s);
                        self.open_unit(lp, kind::REGEX, sub::NONE, st);
                        self.pk = Pk::Other;
                        self.emit(lp + 1, PieceClass::Block, s);
                        self.pk = Pk::None;
                        self.cur = Mode::Regex { class: false, flags: false };
                        self.body_reset(false);
                        return if bytes.len() > 1 { refeed(&bytes[1..], lp + 1) } else { None };
                    }
                    self.sig_start(lp, s);
                    self.emit(end, PieceClass::Atom, s);
                    self.open_unit(lp, kind::OPERATOR, t.sub, st);
                } else {
                    self.sig_start(lp, s);
                    self.emit(end, PieceClass::Atom, s);
                    self.open_unit(lp, kind::OPERATOR, t.sub, Status::Known);
                }
                self.pk = Pk::None;
                self.plead = false;
                let prev_ident = if self.prev.valid && self.prev.kind == kind::IDENTIFIER { Some(self.prev.uid) } else { None };
                self.close_unit(end, s);
                let mut opb = [0u8; 4];
                opb[..k].copy_from_slice(op);
                self.prev.op = opb;
                self.prev.op_len = k as u8;
                if op == b"!" {
                    self.prev.bang_target = prev_ident;
                }
                self.word_start = true;
                match fam {
                    Family::Bash if op == b"<<" || op == b"<<-" => {
                        self.cur = Mode::HeredocDelim { strip: op == b"<<-", quote: 0, started: false };
                        self.hd_pending.clear();
                        self.delim_ok = true;
                    }
                    Family::C | Family::Cpp if op == b"#" && was_fresh => {
                        self.preproc = true;
                    }
                    _ => {}
                }
            }
            OpKind::LineComment | OpKind::DocLineComment => {
                let doc = t.kind == OpKind::DocLineComment;
                self.emit(end, PieceClass::Atom, s);
                self.pk = Pk::None;
                self.open_unit(lp, kind::COMMENT, if doc { sub::DOC } else { sub::LINE }, Status::Known);
                self.cur = Mode::LineComment { doc };
                self.body_reset(false);
            }
            OpKind::BlockOpen | OpKind::DocBlockOpen => {
                let doc = t.kind == OpKind::DocBlockOpen;
                self.emit(end, PieceClass::Atom, s);
                self.pk = Pk::None;
                self.open_unit(lp, kind::COMMENT, if doc { sub::DOC } else { sub::BLOCK }, Status::Known);
                self.cur = Mode::BlockComment { depth: 1, doc };
                self.body_reset(false);
                if op == b"/**" {
                    // `/**/` boş yorumu: hemen gelen `/` kapatabilir.
                    self.cprev = b'*';
                }
            }
        }
        if bytes.len() > k {
            refeed(&bytes[k..], end)
        } else {
            None
        }
    }

    // -- string açılışı -----------------------------------------------------------

    /// `b` tırnağıyla string açar. `prefixed`: açık tanımlayıcı birimi string öneki.
    pub(super) fn string_open<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S, prefixed: bool) -> Refeed {
        let fam = self.fam();
        let pre = if prefixed { self.w } else { Buf::default() };
        let pre = pre.as_slice();
        let has = |c: u8| pre.iter().any(|&x| x.to_ascii_lowercase() == c);
        let was_fresh = self.fresh && !self.cont;
        if prefixed {
            self.u.kind = kind::STRING;
            self.u.st = Status::Known;
        } else {
            self.sig_start(p, s);
            self.open_unit(p, kind::STRING, sub::PLAIN, Status::Known);
        }
        let mut st = StrSt {
            close: b,
            how: Close::Byte,
            hashes: 0,
            esc: Esc::Full,
            interp: Interp::None,
            dbl: false,
            multiline: false,
            sub: sub::PLAIN,
            region: region::STRING,
            kind: kind::STRING,
        };
        match fam {
            Family::Python => {
                if has(b'r') {
                    st.esc = Esc::PyRaw;
                    st.sub = sub::RAW;
                    st.region = region::RAW_STRING;
                }
                if has(b'b') {
                    st.sub = sub::BYTES;
                }
                if has(b'f') || has(b't') {
                    st.interp = Interp::Brace;
                    st.sub = sub::FSTRING;
                    st.region = region::FSTRING;
                }
                self.u.sub = st.sub;
                self.qprefix = pre.len() as u8;
                self.qtriple_ok = was_fresh;
                self.pending_str = st;
                self.la_begin(b, p, La::Quote);
                return None;
            }
            Family::Rust => {
                if b == b'\'' {
                    st.kind = kind::CHAR;
                    st.region = region::CHAR;
                    st.sub = sub::BYTES;
                    self.u.kind = kind::CHAR;
                } else if has(b'r') {
                    st.esc = Esc::None;
                    st.how = Close::Hashes;
                    st.sub = if has(b'b') { sub::BYTES } else { sub::RAW };
                    st.region = region::RAW_STRING;
                    st.multiline = true;
                } else {
                    st.multiline = true;
                    if has(b'b') {
                        st.sub = sub::BYTES;
                    }
                }
            }
            Family::C | Family::Cpp => {
                if b == b'\'' {
                    st.kind = kind::CHAR;
                    st.region = region::CHAR;
                    st.sub = sub::CHAR_LIT;
                    self.u.kind = kind::CHAR;
                } else if fam == Family::Cpp && pre.last() == Some(&b'R') {
                    self.u.sub = sub::RAW;
                    self.delim.clear();
                    self.delim_ok = true;
                    self.cur = Mode::CppRawOpen;
                    self.pk = Pk::Hold;
                    self.add(p, Pk::Hold, s);
                    return None;
                } else if self.prev.include && b == b'<' {
                    st.sub = sub::HEADER_NAME;
                    st.close = b'>';
                    st.esc = Esc::None;
                }
            }
            Family::Js => {
                if b == b'`' {
                    st.interp = Interp::Template;
                    st.multiline = true;
                    st.sub = sub::TEMPLATE;
                    st.region = region::TEMPLATE;
                }
            }
            Family::Json => {}
            Family::Sql => {
                st.multiline = true;
                st.dbl = true;
                if b == b'"' {
                    st.esc = Esc::None;
                    st.sub = sub::QUOTED_IDENT;
                    st.kind = kind::IDENTIFIER;
                    self.u.kind = kind::IDENTIFIER;
                } else if has(b'e') {
                    st.esc = Esc::Full;
                } else {
                    st.esc = Esc::None;
                }
            }
            Family::Bash => {
                st.multiline = true;
                match b {
                    b'\'' => {
                        if pre == b"$" {
                            st.esc = Esc::Full;
                        } else {
                            st.esc = Esc::None;
                            st.sub = sub::RAW;
                            st.region = region::RAW_STRING;
                        }
                    }
                    b'"' => st.interp = Interp::Bash,
                    _ => {
                        st.sub = sub::TEMPLATE;
                    }
                }
            }
            Family::PowerShell => {
                st.multiline = true;
                if b == b'\'' {
                    st.esc = Esc::None;
                    st.dbl = true;
                    st.sub = sub::RAW;
                    st.region = region::RAW_STRING;
                } else {
                    st.esc = Esc::Backtick;
                    st.interp = Interp::Bash;
                }
            }
            Family::Batch => {
                st.esc = Esc::None;
            }
            Family::Go => {
                if b == b'\'' {
                    st.kind = kind::CHAR;
                    st.region = region::CHAR;
                    st.sub = sub::CHAR_LIT;
                    self.u.kind = kind::CHAR;
                } else if b == b'`' {
                    st.esc = Esc::None;
                    st.multiline = true;
                    st.sub = sub::RAW;
                    st.region = region::RAW_STRING;
                }
            }
            Family::Java => {
                if b == b'\'' {
                    st.kind = kind::CHAR;
                    st.region = region::CHAR;
                    st.sub = sub::CHAR_LIT;
                    self.u.kind = kind::CHAR;
                } else {
                    // Java 15+ `"""` metin bloğu desteği
                    self.u.sub = st.sub;
                    self.qprefix = 0;
                    self.qtriple_ok = false;
                    self.pending_str = st;
                    self.la_begin(b, p, La::Quote);
                    return None;
                }
            }
            Family::CSharp => {
                if b == b'\'' {
                    st.kind = kind::CHAR;
                    st.region = region::CHAR;
                    st.sub = sub::CHAR_LIT;
                    self.u.kind = kind::CHAR;
                } else if self.prev.op_is(b"$@") || self.prev.op_is(b"@$") {
                    st.esc = Esc::None;
                    st.dbl = true;
                    st.interp = Interp::Brace;
                    st.multiline = true;
                    st.sub = sub::FSTRING;
                    st.region = region::FSTRING;
                } else if self.prev.op_is(b"@") {
                    st.esc = Esc::None;
                    st.dbl = true;
                    st.multiline = true;
                    st.sub = sub::RAW;
                    st.region = region::RAW_STRING;
                } else if self.prev.op_is(b"$") {
                    st.interp = Interp::Brace;
                    st.sub = sub::FSTRING;
                    st.region = region::FSTRING;
                }
            }
            Family::Dockerfile => {
                if b == b'\'' {
                    st.esc = Esc::None;
                    st.sub = sub::RAW;
                    st.region = region::RAW_STRING;
                } else {
                    st.interp = Interp::Bash;
                }
            }
            Family::Yaml => {
                st.multiline = true;
                if b == b'\'' {
                    st.esc = Esc::None;
                    st.dbl = true;
                    st.sub = sub::RAW;
                    st.region = region::RAW_STRING;
                }
            }
            Family::Toml => {
                if b == b'\'' {
                    st.esc = Esc::None;
                    st.sub = sub::RAW;
                    st.region = region::RAW_STRING;
                }
                self.u.sub = st.sub;
                self.qprefix = 0;
                self.qtriple_ok = false;
                self.pending_str = st;
                self.la_begin(b, p, La::Quote);
                return None;
            }
            Family::Markup => {
                st.esc = Esc::None;
                st.multiline = true;
            }
            Family::Css => {}
            Family::Markdown => {
                st.esc = Esc::None;
                st.sub = sub::TEMPLATE;
                st.region = region::TEMPLATE;
                self.u.sub = st.sub;
                self.qprefix = 0;
                self.qtriple_ok = false;
                self.pending_str = st;
                self.la_begin(b, p, La::Quote);
                return None;
            }
            Family::Generic | Family::Math => {}
        }
        self.u.sub = st.sub;
        self.str_enter(st, p + 1, s);
        None
    }

    /// Açılış parçasını `end`'e kadar yayımlar ve string gövdesine girer.
    pub(super) fn str_enter<S: LexSink>(&mut self, st: StrSt, end: u64, s: &mut S) {
        self.emit(end, PieceClass::Block, s);
        self.pk = Pk::None;
        self.plead = false;
        self.cur = Mode::Str(st);
        self.body_reset(false);
        self.word_start = false;
    }

    // -----------------------------------------------------------------------
    // İleri bakış
    // -----------------------------------------------------------------------

    pub(super) fn la_step<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) -> Refeed {
        match self.la_kind {
            La::Op => {
                self.la.push(b);
                let (_, more) = self.pack().ops.longest(self.la.as_slice());
                if more && !self.la.is_full() {
                    return None;
                }
                self.op_resolve(s)
            }
            _ => self.la_resolve(Some(b), p, s),
        }
    }

    /// EOF'ta ileri bakışı çözer.
    pub(super) fn resolve_la_eof<S: LexSink>(&mut self, s: &mut S) -> Refeed {
        match self.la_kind {
            La::Op => self.op_resolve(s),
            _ => {
                let p = self.la_pos + self.la.len() as u64;
                self.la_resolve(None, p, s)
            }
        }
    }

    /// Bekleyen baytlar + `x` ile karar verir. Dönen baytlar `x`'i (varsa) içerir.
    pub(super) fn la_resolve<S: LexSink>(&mut self, x: Option<u8>, p: u64, s: &mut S) -> Refeed {
        let la = self.la;
        let lp = self.la_pos;
        let lb = la.as_slice();
        // geri verme yardımcısı: la[from..] + x
        let give = |from: usize| -> Refeed {
            let mut v = Buf::<RF>::default();
            for &c in &lb[from..] {
                v.push(c);
            }
            if let Some(c) = x {
                v.push(c);
            }
            if v.is_empty() {
                None
            } else {
                Some((v, lp + from as u64))
            }
        };
        match self.la_kind {
            La::None | La::Op => unreachable!("la_resolve: {:?}", self.la_kind),
            La::Cr => {
                self.la_clear();
                if x == Some(b'\n') {
                    self.mode_newline(lp, 2, s);
                    None
                } else {
                    self.la_cr_alone = true;
                    self.mode_newline(lp, 1, s);
                    self.la_cr_alone = false;
                    give(1)
                }
            }
            La::Dot => {
                self.la_clear();
                match x {
                    Some(c) if c.is_ascii_digit() => {
                        self.number_add(b'.', lp, s);
                        self.ndot = true;
                        give(1)
                    }
                    Some(c) if c == b'.' || self.ident_start_byte(c) => {
                        self.close_number(lp, s);
                        give(0)
                    }
                    _ => {
                        self.number_add(b'.', lp, s);
                        self.ndot = true;
                        give(1)
                    }
                }
            }
            La::Exp => {
                self.la_clear();
                if matches!(x, Some(c) if c.is_ascii_digit()) {
                    self.number_add(lb[0], lp, s);
                    give(1)
                } else {
                    self.close_number(lp, s);
                    give(0)
                }
            }
            La::CppSep => {
                self.la_clear();
                if matches!(x, Some(c) if c.is_ascii_hexdigit()) {
                    self.number_add(b'\'', lp, s);
                    give(1)
                } else {
                    self.close_number(lp, s);
                    give(0)
                }
            }
            La::Quote => {
                let q = lb[0];
                if lb.len() == 1 {
                    if x == Some(q) {
                        self.la.push(q);
                        return None;
                    }
                    // tek tırnaklı string; x gövdeye gider
                    self.la_clear();
                    let st = self.pending_str;
                    self.str_enter(st, lp + 1, s);
                    return give(1);
                }
                // lb == [q, q]
                if x == Some(q) {
                    self.la_clear();
                    let mut st = self.pending_str;
                    st.how = Close::Triple;
                    st.multiline = true;
                    if self.qtriple_ok && st.sub == sub::PLAIN {
                        st.sub = sub::DOCSTRING;
                        self.u.sub = sub::DOCSTRING;
                    }
                    self.str_enter(st, p + 1, s);
                    return None;
                }
                // boş string ""
                self.la_clear();
                self.emit(lp + 2, PieceClass::Block, s);
                self.pk = Pk::Delim;
                self.close_unit(lp + 2, s);
                self.pk = Pk::Delim;
                self.word_start = false;
                give(2)
            }
            La::Splice => {
                if lb.len() == 1 && x == Some(b'\r') {
                    self.la.push(b'\r');
                    return None;
                }
                if x == Some(b'\n') {
                    self.la_clear();
                    let end = lp + lb.len() as u64 + 1;
                    self.open_unit(lp, kind::WHITESPACE, sub::SPLICE, Status::Known);
                    self.pk = Pk::Other;
                    self.emit(end, PieceClass::Block, s);
                    self.pk = Pk::None;
                    self.close_unit(end, s);
                    self.cont = true;
                    self.fresh = true;
                    self.lead = 0;
                    return None;
                }
                self.la_clear();
                if self.fam() == Family::Bash && lb.len() == 1 {
                    if let Some(c) = x {
                        // Bash kaçışı: `\x` sözcüğün parçası
                        self.sig_start(lp, s);
                        self.open_unit(lp, kind::TEXT, sub::ESCAPE, Status::Known);
                        self.pk = Pk::Other;
                        self.emit(p + 1, PieceClass::Block, s);
                        self.pk = Pk::None;
                        self.close_unit(p + 1, s);
                        self.word_start = false;
                        let _ = c;
                        return None;
                    }
                }
                self.other_byte(lb[0], lp, s);
                give(1)
            }
            La::Tick => {
                if lb.len() == 1 {
                    match x {
                        Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                            self.la.push(c);
                            return None;
                        }
                        _ => {
                            // karakter literali
                            self.la_clear();
                            self.open_unit(lp, kind::CHAR, sub::CHAR_LIT, Status::Known);
                            let st = StrSt {
                                close: b'\'',
                                how: Close::Byte,
                                hashes: 0,
                                esc: Esc::Full,
                                interp: Interp::None,
                                dbl: false,
                                multiline: false,
                                sub: sub::CHAR_LIT,
                                region: region::CHAR,
                                kind: kind::CHAR,
                            };
                            self.str_enter(st, lp + 1, s);
                            return give(1);
                        }
                    }
                }
                // lb == ['\'', c]
                self.la_clear();
                if x == Some(b'\'') {
                    self.open_unit(lp, kind::CHAR, sub::CHAR_LIT, Status::Known);
                    self.pk = Pk::Delim;
                    self.add(lp, Pk::Delim, s);
                    self.emit(p + 1, PieceClass::Block, s);
                    self.pk = Pk::Delim;
                    self.close_unit(p + 1, s);
                    self.word_start = false;
                    return None;
                }
                // lifetime / etiket
                self.pk = Pk::Ident;
                self.open_unit(lp, kind::IDENTIFIER, sub::LIFETIME, Status::Known);
                self.w.clear();
                self.wlen = 0;
                self.wflags = 0;
                self.wlast = [0, 0];
                self.ident_byte(b'\'', lp, s);
                self.ident_byte(lb[1], lp + 1, s);
                give(2)
            }
            La::RawHash => {
                match x {
                    Some(b'#') if !self.la.is_full() => {
                        self.la.push(b'#');
                        None
                    }
                    Some(b'"') => {
                        self.la_clear();
                        let hashes = lb.len() as u16;
                        let pre = self.w;
                        let bytes_pre = pre.as_slice().first() == Some(&b'b');
                        self.u.kind = kind::STRING;
                        self.u.sub = if bytes_pre { sub::BYTES } else { sub::RAW };
                        self.u.st = Status::Known;
                        let st = StrSt {
                            close: b'"',
                            how: Close::Hashes,
                            hashes,
                            esc: Esc::None,
                            interp: Interp::None,
                            dbl: false,
                            multiline: true,
                            sub: self.u.sub,
                            region: region::RAW_STRING,
                            kind: kind::STRING,
                        };
                        self.str_enter(st, p + 1, s);
                        None
                    }
                    Some(c) if lb.len() == 1 && self.w.as_slice() == b"r" && (c.is_ascii_alphabetic() || c == b'_' || c >= 0x80) => {
                        self.la_clear();
                        self.u.sub = sub::RAW_IDENT;
                        self.ident_byte(b'#', lp, s);
                        give(1)
                    }
                    _ => {
                        self.la_clear();
                        self.close_ident(lp, s);
                        give(0)
                    }
                }
            }
            La::Dollar => self.dollar_resolve(x, p, s),
            La::LatexCmd => {
                self.la_clear();
                match x {
                    Some(c) if c.is_ascii_alphabetic() => {
                        let role = self.role_from_prev();
                        self.open_unit(lp, kind::IDENTIFIER, sub::LATEX_CMD, Status::Pending);
                        self.u.role = role;
                        self.pk = Pk::Word;
                        self.add(lp, Pk::Word, s);
                        self.w.clear();
                        self.wlen = 0;
                        self.wflags = 0;
                        self.wlast = [0, 0];
                        self.ident_byte(c, p, s);
                        self.word_start = false;
                        None
                    }
                    Some(c @ (b'(' | b'[' | b'{')) => {
                        let sb = if c == b'{' { sub::OPEN } else { sub::MATH_DELIM };
                        self.open_unit(lp, kind::DELIMITER, sb, Status::Known);
                        self.pk = Pk::Other;
                        self.emit(p + 1, PieceClass::Atom, s);
                        self.pk = Pk::None;
                        if c == b'(' && self.math_mode == MATH_NONE {
                            self.math_mode = MATH_PAREN;
                        } else if c == b'[' && self.math_mode == MATH_NONE {
                            self.math_mode = MATH_BRACKET;
                        }
                        self.push_frame(Frame::Bracket(c), s);
                        if S::EVENTS {
                            s.event(LexEvent::Open { depth: self.brackets });
                        }
                        self.close_unit(p + 1, s);
                        self.word_start = true;
                        None
                    }
                    Some(c @ (b')' | b']' | b'}')) => {
                        let f = self.pop_for(c);
                        let st = if f.is_some() { Status::Known } else { Status::Ambiguous };
                        let sb = if c == b'}' { sub::CLOSE } else { sub::MATH_DELIM };
                        self.open_unit(lp, kind::DELIMITER, sb, st);
                        self.pk = Pk::Other;
                        self.emit(p + 1, PieceClass::Atom, s);
                        self.pk = Pk::None;
                        if (c == b')' && self.math_mode == MATH_PAREN) || (c == b']' && self.math_mode == MATH_BRACKET) {
                            self.math_mode = MATH_NONE;
                        }
                        if f.is_some() && S::EVENTS {
                            s.event(LexEvent::Shut { depth: self.brackets });
                        }
                        self.close_unit(p + 1, s);
                        self.word_start = false;
                        None
                    }
                    Some(b'\n' | b'\r') => {
                        self.open_unit(lp, kind::OPERATOR, sub::LATEX_CMD, Status::Known);
                        self.pk = Pk::Other;
                        self.emit(lp + 1, PieceClass::Block, s);
                        self.pk = Pk::None;
                        self.close_unit(lp + 1, s);
                        self.word_start = true;
                        give(1)
                    }
                    Some(_) => {
                        // 2 baytlık LaTeX kontrol sembolü: `\\`, `\,`, `\;`, `\!`, `\%`, `\$`, `\_`, `\|` …
                        self.open_unit(lp, kind::OPERATOR, sub::LATEX_CMD, Status::Known);
                        self.pk = Pk::Other;
                        self.emit(p + 1, PieceClass::Atom, s);
                        self.pk = Pk::None;
                        self.close_unit(p + 1, s);
                        self.word_start = true;
                        None
                    }
                    None => {
                        self.open_unit(lp, kind::OPERATOR, sub::LATEX_CMD, Status::Pending);
                        self.pk = Pk::Other;
                        self.emit(lp + 1, PieceClass::Block, s);
                        self.pk = Pk::None;
                        self.close_unit(lp + 1, s);
                        None
                    }
                }
            }
            La::Scheme => {
                let nslash = lb.len() - 1;
                if x == Some(b'/') && nslash < 2 {
                    if nslash == 1 {
                        self.la_clear();
                        self.url_begin_scheme(p + 1, s);
                        return None;
                    }
                    self.la.push(b'/');
                    return None;
                }
                self.la_clear();
                self.word_flush(lp, s);
                give(0)
            }
            La::Drive => {
                self.la_clear();
                if matches!(x, Some(b'\\') | Some(b'/')) {
                    self.drive_begin(lp + 1, s);
                    return give(1);
                }
                self.word_flush(lp, s);
                give(0)
            }
            La::PathStart => self.path_start_resolve(x, p, s),
            La::BodyDollar => self.body_dollar_resolve(x, p, s),
            La::BodyBrace => self.body_brace_resolve(x, p, s),
            La::SqlQuote => {
                let q = lb[0];
                self.la_clear();
                if x == Some(q) {
                    // '' / "" kaçışı: iki tırnak da gövde
                    self.veto = true;
                    let mut v = Buf::<RF>::default();
                    v.push(q);
                    v.push(q);
                    self.sql_dbl_skip = 2;
                    return Some((v, lp));
                }
                self.string_close(lp, s);
                give(1)
            }
        }
    }

    pub(super) fn dollar_resolve<S: LexSink>(&mut self, x: Option<u8>, p: u64, s: &mut S) -> Refeed {
        let lp = self.la_pos;
        self.la_clear();
        let fam = self.fam();
        let give_x = |x: Option<u8>| x.map(|c| (Buf::<RF>::from_slice(&[c]), p));
        match (fam, x) {
            (Family::Sql, Some(b'$')) => {
                self.open_unit(lp, kind::STRING, sub::DOLLAR, Status::Known);
                self.delim.clear();
                self.delim_ok = true;
                let st = Self::dollar_st();
                self.str_enter(st, p + 1, s);
                None
            }
            (Family::Sql, Some(c)) if c.is_ascii_alphabetic() || c == b'_' || c >= 0x80 => {
                self.open_unit(lp, kind::STRING, sub::DOLLAR, Status::Pending);
                self.delim.clear();
                self.delim.push(c);
                self.delim_ok = true;
                self.pk = Pk::Hold;
                self.add(lp, Pk::Hold, s);
                self.add(p, Pk::Hold, s);
                self.cur = Mode::DollarOpen;
                None
            }
            (Family::Sql, Some(c)) if c.is_ascii_digit() => {
                // $1 konum parametresi
                self.pk = Pk::Ident;
                self.open_unit(lp, kind::IDENTIFIER, sub::VARIABLE, Status::Known);
                self.u.role = sym::VARIABLE;
                self.w.clear();
                self.wlen = 0;
                self.wflags = 0;
                self.ident_byte(b'$', lp, s);
                give_x(x)
            }
            (Family::Bash | Family::PowerShell | Family::Dockerfile, Some(b'('))
            | (Family::Bash | Family::PowerShell | Family::Dockerfile, Some(b'{')) => {
                let c = x.unwrap();
                self.open_unit(lp, kind::DELIMITER, sub::OPEN, Status::Known);
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Atom, s);
                self.pk = Pk::None;
                self.push_frame(Frame::Bracket(c), s);
                if S::EVENTS {
                    s.event(LexEvent::Open { depth: self.brackets });
                }
                self.close_unit(p + 1, s);
                self.word_start = true;
                None
            }
            (Family::Bash | Family::PowerShell | Family::Dockerfile, Some(c)) if c.is_ascii_alphabetic() || c == b'_' => {
                self.pk = Pk::Ident;
                self.open_unit(lp, kind::IDENTIFIER, sub::VARIABLE, Status::Known);
                self.u.role = sym::VARIABLE;
                self.w.clear();
                self.wlen = 0;
                self.wflags = 0;
                self.wlast = [0, 0];
                self.ident_byte(b'$', lp, s);
                give_x(x)
            }
            (Family::PowerShell, Some(b'?' | b'^' | b'$')) => {
                self.open_unit(lp, kind::IDENTIFIER, sub::VARIABLE, Status::Known);
                self.u.role = sym::VARIABLE;
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Block, s);
                self.pk = Pk::None;
                self.close_unit(p + 1, s);
                self.word_start = false;
                None
            }
            (Family::Bash, Some(c)) if c.is_ascii_digit() || matches!(c, b'?' | b'@' | b'#' | b'$' | b'!' | b'*' | b'-') => {
                self.open_unit(lp, kind::IDENTIFIER, sub::VARIABLE, Status::Known);
                self.u.role = sym::VARIABLE;
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Block, s);
                self.pk = Pk::None;
                self.close_unit(p + 1, s);
                self.word_start = false;
                None
            }
            (Family::Bash, Some(c)) if c == b'\'' || c == b'"' => {
                // $'…' ANSI-C / $"…" yerel string: `$` önek gibi davranır
                self.w = Buf::from_slice(b"$");
                self.wlen = 1;
                self.open_unit(lp, kind::IDENTIFIER, sub::NONE, Status::Pending);
                self.pk = Pk::Ident;
                self.add(lp, Pk::Ident, s);
                self.string_open(c, p, s, true)
            }
            (Family::Math, Some(b'$')) => {
                let st = match self.math_mode {
                    MATH_NONE => {
                        self.math_mode = MATH_DDOLLAR;
                        Status::Known
                    }
                    MATH_DDOLLAR => {
                        self.math_mode = MATH_NONE;
                        Status::Known
                    }
                    MATH_DOLLAR => {
                        self.math_mode = MATH_NONE;
                        Status::Ambiguous
                    }
                    _ => Status::Ambiguous,
                };
                self.open_unit(lp, kind::DELIMITER, sub::MATH_DELIM, st);
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Atom, s);
                self.pk = Pk::None;
                self.close_unit(p + 1, s);
                self.word_start = true;
                None
            }
            (Family::Math, _) => {
                let st = match self.math_mode {
                    MATH_NONE => {
                        self.math_mode = MATH_DOLLAR;
                        Status::Known
                    }
                    MATH_DOLLAR => {
                        self.math_mode = MATH_NONE;
                        Status::Known
                    }
                    _ => Status::Ambiguous,
                };
                self.open_unit(lp, kind::DELIMITER, sub::MATH_DELIM, st);
                self.pk = Pk::Other;
                self.emit(lp + 1, PieceClass::Block, s);
                self.pk = Pk::None;
                self.close_unit(lp + 1, s);
                self.word_start = true;
                give_x(x)
            }
            _ => {
                self.other_byte(b'$', lp, s);
                give_x(x)
            }
        }
    }

    pub(super) fn dollar_st() -> StrSt {
        StrSt {
            close: b'$',
            how: Close::Dollar,
            hashes: 0,
            esc: Esc::None,
            interp: Interp::None,
            dbl: false,
            multiline: true,
            sub: sub::DOLLAR,
            region: region::DOLLAR_QUOTE,
            kind: kind::STRING,
        }
    }

    // -----------------------------------------------------------------------
    // Belge sonu
    // -----------------------------------------------------------------------

    pub(super) fn eof_close<S: LexSink>(&mut self, end: u64, s: &mut S) {
        if self.urlk != 0 {
            self.url_end(end, false, s);
        }
        match self.cur {
            Mode::Code => {
                if self.u.open {
                    match self.u.kind {
                        kind::IDENTIFIER => self.close_ident(end, s),
                        kind::NUMBER => self.close_number(end, s),
                        _ => self.close_unit(end, s),
                    }
                }
            }
            Mode::LineComment { .. } | Mode::Text | Mode::Shebang => self.close_unit(end, s),
            Mode::Heredoc { m, mismatch, .. } => {
                let done = !mismatch && self.heredocs.first().map(|h| h.delim.len() == m as usize).unwrap_or(false);
                if !done {
                    self.u.st = Status::Pending;
                }
                self.close_unit(end, s);
            }
            Mode::Regex { flags: true, .. } => self.close_unit(end, s),
            Mode::HeredocDelim { .. } => self.close_unit(end, s),
            _ => {
                // kapanmamış string/yorum/raw/regex: kapanış kanıtı hiç gelmedi
                if self.u.open {
                    self.u.st = Status::Pending;
                }
                self.close_unit(end, s);
            }
        }
        self.flush(end, s);
        // kapanmamış gömülü ifadeler: dış string hiç kapanmadı (kanıt yok → Pending)
        if S::EVENTS {
            let frames: Vec<Frame> = self.stack.iter().rev().copied().collect();
            for f in frames {
                if let Frame::Resume { st, start, .. } = f {
                    let uid = self.next_uid;
                    self.next_uid += 1;
                    s.event(LexEvent::Close(UnitRec { uid, start, end, kind: st.kind, sub: st.sub, status: Status::Pending, inner: false }));
                }
            }
        }
        if self.pack().pack.offside {
            while self.istack.pop().is_some() {
                if S::EVENTS {
                    s.event(LexEvent::Dedent { depth: self.istack.len() as u32, status: self.ist });
                }
            }
        }
    }
}
