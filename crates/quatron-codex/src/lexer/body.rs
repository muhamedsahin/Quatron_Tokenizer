//! Gövde modları: string, yorum, regex, heredoc, SQL dollar, C++ raw açılışı, düz metin
//! ve gövde içi URL/Path tanıma.
//!
//! Gövde metni doğal dil gibi bölünür: sözcük (önündeki tek boşluk bağlanabilir),
//! boşluk koşusu, noktalama koşusu, satır başı girinti atomları, kaçış dizileri.
//! URL (`https://`, `http://`, `file://`, `ws://` …) ve dosya/API yolları
//! (`/api/v1/…`, `./x`, `../x`, `~/x`, `C:\…`) karakter çöpüne patlatılmadan
//! `ayırıcı + sözcük` bölümlerine ayrılır ve `Url`/`Path` alt birimi olarak işaretlenir.
//! Tanıma nedenseldir: şema yalnız `://` görüldüğünde, tek bölümlü yol adayı ise ikinci
//! ayırıcı görüldüğünde `Known` olur; birim `max_url` baytı aşarsa `Unknown` ile kapanır.

use super::code::is_scheme;
use super::*;

use super::is_word_byte as seg_word;

impl Lexer {
    pub(super) fn body_reset(&mut self, line_start: bool) {
        self.body_ls = line_start;
        self.bprev = bp::START;
        self.urlk = 0;
        self.cprev = 0;
        self.raw_bs = false;
    }

    /// İleri bakışla çözülmüş satır sonu (CR/CRLF) etkin moda göre işlenir.
    pub(super) fn mode_newline<S: LexSink>(&mut self, p: u64, len: u64, s: &mut S) {
        match self.cur {
            Mode::Code => self.newline(p, len, s),
            _ => self.body_newline(p, len, s),
        }
    }

    #[inline]
    pub(super) fn is_top(&self) -> bool {
        matches!(self.cur, Mode::Text | Mode::Shebang | Mode::Code)
    }

    pub(super) fn top_unit<S: LexSink>(&mut self, p: u64, k: u8, sb: u8, s: &mut S) {
        if self.u.open && self.u.kind == k && self.u.sub == sb {
            return;
        }
        if self.u.open {
            self.close_unit(p, s);
        }
        self.open_unit(p, k, sb, Status::Known);
    }

    pub(super) fn body_newline<S: LexSink>(&mut self, p: u64, len: u64, s: &mut S) {
        if self.urlk != 0 {
            self.url_end(p, false, s);
        }
        self.flush(p, s);
        let top = matches!(self.cur, Mode::Text | Mode::Shebang);
        if top {
            if self.u.open {
                self.close_unit(p, s);
            }
            let sb = if len == 2 {
                sub::CRLF
            } else if self.la_cr_alone {
                sub::CR
            } else {
                sub::LF
            };
            self.open_unit(p, kind::NEWLINE, sb, Status::Known);
        }
        self.pk = Pk::Other;
        self.emit(p + len, if len == 2 { PieceClass::Atom } else { PieceClass::Block }, s);
        self.pk = Pk::None;
        if top {
            self.close_unit(p + len, s);
        }
        self.body_ls = true;
        self.bprev = bp::START;
        if let Mode::Heredoc { strip, .. } = self.cur {
            self.cur = Mode::Heredoc { strip, m: 0, mismatch: false, line_start: true };
        }
    }

    // -----------------------------------------------------------------------
    // Düz metin bölücü
    // -----------------------------------------------------------------------

    /// Gövde/düz metin baytı. `top`: birimler üst düzey (genel profil); `paths`: URL/Path tanıma.
    pub(super) fn prose<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S, top: bool, paths: bool, veto: bool) -> Refeed {
        if self.urlk != 0 && self.url_byte(b, p, s) {
            return None;
        }
        match b {
            b'\n' => self.body_newline(p, 1, s),
            b'\r' => {
                self.flush(p, s);
                if top && self.u.open {
                    self.close_unit(p, s);
                }
                self.la.push(b);
                self.la_pos = p;
                self.la_kind = La::Cr;
            }
            b' ' => {
                if top {
                    self.top_unit(p, kind::WHITESPACE, sub::SPACE, s);
                }
                if self.body_ls {
                    self.lead_space(p, s);
                } else {
                    if self.pk != Pk::Space {
                        self.flush(p, s);
                        self.pk = Pk::Space;
                        self.sp1 = true;
                    }
                    self.add(p, Pk::Space, s);
                }
                self.bprev = bp::SPACE;
            }
            b'\t' | 0x0b | 0x0c => {
                if top {
                    self.top_unit(p, kind::WHITESPACE, sub::TAB, s);
                }
                if self.body_ls {
                    self.add(p, Pk::Tabs, s);
                } else {
                    if self.pk != Pk::Space {
                        self.flush(p, s);
                        self.pk = Pk::Space;
                        self.sp1 = false;
                    }
                    self.add(p, Pk::Space, s);
                }
                self.bprev = bp::SPACE;
            }
            _ if seg_word(b) => {
                self.body_ls = false;
                if self.pk == Pk::Word {
                    self.add(p, Pk::Word, s);
                    self.word_track(b);
                } else {
                    if self.single_space(p) {
                        self.pk = Pk::Word;
                        self.plead = true;
                    } else {
                        self.flush(p, s);
                        self.pk = Pk::Word;
                    }
                    self.w.clear();
                    self.wlen = 0;
                    self.wflags = 0;
                    self.wlast = [0, 0];
                    if top {
                        self.top_unit(p, kind::TEXT, sub::WORD, s);
                    }
                    self.add(p, Pk::Word, s);
                    self.word_track(b);
                }
                self.bprev = bp::OTHER;
            }
            b':' if paths && !veto && self.pk == Pk::Word && self.wlen as usize == self.w.len() && is_scheme(self.w.as_slice()) => {
                self.la.push(b);
                self.la_pos = p;
                self.la_kind = La::Scheme;
            }
            b':' if paths && !veto && self.pk == Pk::Word && self.wlen == 1 && self.w.as_slice()[0].is_ascii_alphabetic() => {
                self.la.push(b);
                self.la_pos = p;
                self.la_kind = La::Drive;
            }
            b'/' | b'.' | b'~' if paths && !veto && self.pk != Pk::Word && matches!(self.bprev, bp::START | bp::SPACE | bp::OPEN) => {
                // açık parça (ör. tek boşluk) karar anına kadar bekler
                self.la.push(b);
                self.la_pos = p;
                self.la_kind = La::PathStart;
            }
            _ => {
                self.body_ls = false;
                if top {
                    self.top_unit(p, kind::TEXT, sub::PUNCT, s);
                }
                if self.pk == Pk::Punct {
                    self.add(p, Pk::Punct, s);
                } else {
                    if self.single_space(p) {
                        self.pk = Pk::Punct;
                        self.plead = true;
                    } else {
                        self.flush(p, s);
                        self.pk = Pk::Punct;
                    }
                    self.add(p, Pk::Punct, s);
                }
                self.bprev = if matches!(b, b'(' | b'[' | b'{' | b'=' | b',' | b':' | b'<' | b'"' | b'\'' | b'`') { bp::OPEN } else { bp::OTHER };
            }
        }
        None
    }

    // -----------------------------------------------------------------------
    // URL / Path
    // -----------------------------------------------------------------------

    /// Açık URL/Path birimine bayt ekler; `false`: birim bitti, bayt çağırana kalır.
    pub(super) fn url_byte<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) -> bool {
        let is_url = self.urlk == sub::URL;
        let term = match b {
            0..=0x20 | 0x7f => true,
            b'"' | b'\'' | b'`' | b'<' | b'>' | b'{' | b'}' | b'|' | b'^' => true,
            b'\\' => is_url,
            b')' => !is_url || self.url_paren == 0,
            b'(' | b'[' | b']' | b',' | b';' | b':' | b'*' => !is_url,
            _ => false,
        };
        if term {
            self.url_end(p, false, s);
            return false;
        }
        if self.url_len >= self.cfg.max_url {
            self.url_end(p, true, s);
            return false;
        }
        if b == b'(' {
            self.url_paren += 1;
        } else if b == b')' {
            self.url_paren -= 1;
        }
        self.url_len += 1;
        if seg_word(b) {
            if self.pk == Pk::SegSep || self.pk == Pk::SegWord {
                self.pk = Pk::SegWord;
            }
            self.add(p, Pk::SegWord, s);
        } else if self.pk == Pk::SegSep {
            self.add(p, Pk::SegSep, s);
        } else {
            // yeni bölüm: tek bölümlü yol adayı ikinci ayırıcıyla kesinleşir
            if !is_url && self.url_segs >= 1 && (b == b'/' || b == b'\\') {
                self.path_confirm(s);
            }
            self.url_segs += 1;
            self.flush(p, s);
            self.pk = Pk::SegSep;
            self.add(p, Pk::SegSep, s);
        }
        true
    }

    pub(super) fn path_confirm<S: LexSink>(&mut self, s: &mut S) {
        let u = if self.url_top { &mut self.u } else { &mut self.inner };
        if u.st == Status::Pending {
            u.st = Status::Known;
            let ev = LexEvent::Resolved { uid: u.uid, sub: sub::PATH, status: Status::Known };
            if S::EVENTS {
                s.event(ev);
            }
        }
    }

    pub(super) fn url_end<S: LexSink>(&mut self, p: u64, overflow: bool, s: &mut S) {
        self.flush(p, s);
        let cur = if self.url_top { self.u.st } else { self.inner.st };
        let st = if overflow {
            Status::Unknown
        } else if cur == Status::Pending {
            Status::Ambiguous
        } else {
            cur
        };
        if overflow && S::EVENTS {
            s.event(LexEvent::Overflow { channel: crate::registry::ch::LEX_SUBKIND as u8 });
        }
        if self.url_top {
            self.u.st = st;
            self.close_unit(p, s);
        } else {
            self.inner.st = st;
            self.close_inner(p, s);
        }
        self.urlk = 0;
        self.bprev = bp::OTHER;
        self.word_start = false;
    }

    pub(super) fn url_open<S: LexSink>(&mut self, start: u64, sb: u8, st: Status, s: &mut S) {
        let top = self.is_top();
        if top {
            if self.u.open && matches!(self.u.kind, kind::TEXT | kind::IDENTIFIER) && self.u.start == start {
                self.u.kind = kind::TEXT;
                self.u.sub = sb;
                self.u.st = st;
                if S::EVENTS {
                    s.event(LexEvent::Resolved { uid: self.u.uid, sub: sb, status: st });
                }
            } else {
                if self.u.open {
                    self.close_unit(start, s);
                }
                if self.cur == Mode::Code {
                    self.sig_start(start, s);
                }
                self.open_unit(start, kind::TEXT, sb, st);
            }
        } else {
            self.open_inner(start, sb, st);
        }
        self.url_top = top;
        self.urlk = sb;
        self.url_paren = 0;
        self.url_segs = 0;
        self.word_start = false;
    }

    /// `şema://` tamamlandı (`end` = ikinci `/` sonrası).
    pub(super) fn url_begin_scheme<S: LexSink>(&mut self, end: u64, s: &mut S) {
        // ` https://` biçimli boşluk varyantı da korumalı atomdur
        let word_start = self.pstart + self.plead as u64;
        self.pk = Pk::Other;
        self.emit(end, PieceClass::Atom, s);
        self.pk = Pk::None;
        self.plead = false;
        self.url_open(word_start, sub::URL, Status::Known, s);
        self.url_len = (end - word_start) as u32;
    }

    /// `X:` sürücü öneki (`colon_end` = `:` sonrası).
    pub(super) fn drive_begin<S: LexSink>(&mut self, colon_end: u64, s: &mut S) {
        let word_start = self.pstart + self.plead as u64;
        self.pk = Pk::Other;
        self.emit(colon_end, PieceClass::Block, s);
        self.pk = Pk::None;
        self.plead = false;
        self.url_open(word_start, sub::PATH, Status::Known, s);
        self.url_len = (colon_end - word_start) as u32;
        self.url_segs = 1;
    }

    /// Şema/sürücü olmadığı anlaşılan sözcüğü kapatır.
    pub(super) fn word_flush<S: LexSink>(&mut self, p: u64, s: &mut S) {
        if self.cur == Mode::Code && self.u.open && self.u.kind == kind::IDENTIFIER {
            self.close_ident(p, s);
        }
        self.flush(p, s);
    }

    pub(super) fn path_start_resolve<S: LexSink>(&mut self, x: Option<u8>, p: u64, s: &mut S) -> Refeed {
        let la = self.la;
        let lp = self.la_pos;
        let lb = la.as_slice();
        match (lb, x) {
            ([b'/'], Some(c)) if seg_word(c) || matches!(c, b'.' | b'~' | b'-') => {
                self.la_clear_body();
                self.flush(lp, s);
                self.url_open(lp, sub::PATH, Status::Pending, s);
                self.pk = Pk::SegSep;
                self.add(lp, Pk::SegSep, s);
                self.url_len = 1;
                self.url_segs = 1;
                Some((Buf::from_slice(&[c]), p))
            }
            ([b'.'] | [b'.', b'.'] | [b'~'], Some(b'/')) => {
                self.la_clear_body();
                self.flush(lp, s);
                self.url_open(lp, sub::PATH, Status::Known, s);
                self.pk = Pk::SegSep;
                for i in 0..lb.len() {
                    self.add(lp + i as u64, Pk::SegSep, s);
                }
                self.add(p, Pk::SegSep, s);
                self.url_len = lb.len() as u32 + 1;
                self.url_segs = 1;
                None
            }
            ([b'.'], Some(b'.')) => {
                self.la.push(b'.');
                None
            }
            _ => {
                self.la_clear_body();
                self.veto = true;
                let mut v = Buf::<RF>::from_slice(lb);
                if let Some(c) = x {
                    v.push(c);
                }
                Some((v, lp))
            }
        }
    }

    #[inline]
    pub(super) fn la_clear_body(&mut self) {
        self.la.clear();
        self.la_kind = La::None;
    }

    // -----------------------------------------------------------------------
    // String
    // -----------------------------------------------------------------------

    pub(super) fn string<S: LexSink>(&mut self, st: StrSt, b: u8, p: u64, s: &mut S, veto: bool) -> Refeed {
        if self.pk == Pk::Hold {
            return self.hold_byte(st, b, p, s);
        }
        if self.sql_dbl_skip > 0 {
            // SQL `''` kaçışı: iki tırnak da gövde metnidir
            self.sql_dbl_skip -= 1;
            return self.prose(b, p, s, false, true, true);
        }
        if self.urlk == sub::PATH && (self.pk == Pk::Escape || (st.esc == Esc::Full && b == b'\\')) {
            // kaçış baytları da yol bütçesine sayılır
            self.url_len += 1;
            if self.url_len > self.cfg.max_url {
                self.url_end(p, true, s);
            }
        }
        if self.pk == Pk::Escape {
            if self.esc_more(b) {
                self.add(p, Pk::Escape, s);
                return None;
            }
            self.flush(p, s);
        }
        match st.esc {
            Esc::Full if b == b'\\' => {
                if self.urlk == sub::URL {
                    self.url_end(p, false, s);
                }
                self.flush(p, s);
                self.pk = Pk::Escape;
                self.esc_kind = 0;
                self.esc_n = 0;
                self.add(p, Pk::Escape, s);
                self.bprev = bp::OTHER;
                self.body_ls = false;
                return None;
            }
            Esc::Backtick if b == b'`' => {
                if self.urlk == sub::URL {
                    self.url_end(p, false, s);
                }
                self.flush(p, s);
                self.pk = Pk::Escape;
                self.esc_kind = 0;
                self.esc_n = 0;
                self.add(p, Pk::Escape, s);
                self.bprev = bp::OTHER;
                self.body_ls = false;
                return None;
            }
            Esc::PyRaw => {
                if b == b'\\' {
                    self.raw_bs = !self.raw_bs;
                    return self.prose(b, p, s, false, true, veto);
                }
                if self.raw_bs {
                    self.raw_bs = false;
                    if b == st.close || b == b'\n' || b == b'\r' {
                        return self.prose(b, p, s, false, true, veto);
                    }
                }
            }
            _ => {}
        }
        match st.how {
            Close::Byte if b == st.close => {
                if st.dbl {
                    self.la.push(b);
                    self.la_pos = p;
                    self.la_kind = La::SqlQuote;
                    return None;
                }
                self.string_close(p, s);
                return None;
            }
            Close::Triple if b == st.close => {
                self.hold_start(p, 1, s);
                return None;
            }
            Close::Hashes if b == b'"' => {
                if st.hashes == 0 {
                    self.string_close(p, s);
                } else {
                    self.hold_start(p, 0, s);
                }
                return None;
            }
            Close::CppRaw if b == b')' => {
                self.hold_start(p, 0, s);
                return None;
            }
            Close::Dollar if b == b'$' => {
                self.hold_start(p, 0, s);
                return None;
            }
            _ => {}
        }
        if !st.multiline && (b == b'\n' || b == b'\r') {
            // tek satırlık string satır sonunda kapanmadı
            if self.urlk != 0 {
                self.url_end(p, false, s);
            }
            self.flush(p, s);
            self.u.st = Status::Unknown;
            self.close_unit(p, s);
            self.cur = Mode::Code;
            return refeed(&[b], p);
        }
        match st.interp {
            Interp::Template | Interp::Bash if b == b'$' && !veto => {
                self.la.push(b);
                self.la_pos = p;
                self.la_kind = La::BodyDollar;
                return None;
            }
            Interp::Brace if (b == b'{' || b == b'}') && !veto => {
                self.la.push(b);
                self.la_pos = p;
                self.la_kind = La::BodyBrace;
                return None;
            }
            _ => {}
        }
        self.prose(b, p, s, false, true, veto)
    }

    /// Kaçış dizisi bir bayt daha alıyor mu?
    pub(super) fn esc_more(&mut self, b: u8) -> bool {
        let n = self.esc_n;
        if n == 0 {
            self.esc_kind = match b {
                b'x' => 1,
                b'u' => 2,
                b'U' => 3,
                b'0'..=b'7' => 4,
                b'N' => 5,
                b'\r' => 8,
                _ => 0,
            };
            self.esc_n = 1;
            return true;
        }
        let hex = b.is_ascii_hexdigit();
        let ok = match self.esc_kind {
            1 => n < 3 && hex,
            2 => {
                if n == 1 && b == b'{' {
                    self.esc_kind = 6;
                    true
                } else {
                    n < 5 && hex
                }
            }
            3 => n < 9 && hex,
            4 => n < 3 && (b'0'..=b'7').contains(&b),
            5 => {
                if n == 1 && b == b'{' {
                    self.esc_kind = 6;
                    true
                } else {
                    false
                }
            }
            6 => {
                if b == b'}' {
                    self.esc_kind = 7;
                    true
                } else {
                    n < 34 && b != b'\n' && b != b'\r' && b != b'"' && b != b'\''
                }
            }
            8
                if b == b'\n' => {
                    self.esc_kind = 7;
                    true
                }
            _ => false,
        };
        if ok {
            self.esc_n = n + 1;
        }
        ok
    }

    pub(super) fn hold_start<S: LexSink>(&mut self, p: u64, n: u16, s: &mut S) {
        if self.urlk != 0 {
            self.url_end(p, false, s);
        }
        self.flush(p, s);
        self.pk = Pk::Hold;
        self.hold_n = n;
        self.add(p, Pk::Hold, s);
    }

    pub(super) fn hold_byte<S: LexSink>(&mut self, st: StrSt, b: u8, p: u64, s: &mut S) -> Refeed {
        let n = self.hold_n as usize;
        let (ok, done) = match st.how {
            Close::Triple => (b == st.close, n + 1 == 3),
            Close::Hashes => (b == b'#', n + 1 == st.hashes as usize),
            Close::CppRaw | Close::Dollar => {
                let d = self.delim.as_slice();
                let fin = if st.how == Close::CppRaw { b'"' } else { b'$' };
                if !self.delim_ok {
                    (false, false)
                } else if n < d.len() {
                    (b == d[n], false)
                } else {
                    (b == fin, true)
                }
            }
            Close::Byte => (false, false),
        };
        if ok {
            self.hold_n += 1;
            self.add(p, Pk::Hold, s);
            if done {
                self.pk = Pk::Delim;
                self.close_unit(p + 1, s);
                self.cur = Mode::Code;
                self.word_start = false;
            }
            return None;
        }
        // eşleşmedi: bekletilen baytlar gövde metnidir
        self.emit(p, PieceClass::Block, s);
        self.pk = Pk::None;
        self.bprev = bp::OTHER;
        self.body_ls = false;
        refeed(&[b], p)
    }

    /// Tek baytlık kapanış (`p` kapanış tırnağı).
    pub(super) fn string_close<S: LexSink>(&mut self, p: u64, s: &mut S) {
        if self.urlk != 0 {
            self.url_end(p, false, s);
        }
        self.flush(p, s);
        self.pk = Pk::Delim;
        self.add(p, Pk::Delim, s);
        self.close_unit(p + 1, s);
        self.cur = Mode::Code;
        self.word_start = false;
    }

    pub(super) fn body_dollar_resolve<S: LexSink>(&mut self, x: Option<u8>, p: u64, s: &mut S) -> Refeed {
        let lp = self.la_pos;
        self.la_clear_body();
        let Mode::Str(st) = self.cur else { unreachable!("BodyDollar string dışında") };
        let interp_open = match (st.interp, x) {
            (Interp::Template, Some(b'{')) | (Interp::Bash, Some(b'{')) => Some(b'}'),
            (Interp::Bash, Some(b'(')) => Some(b')'),
            _ => None,
        };
        if let Some(closer) = interp_open {
            if self.urlk != 0 {
                self.url_end(lp, false, s);
            }
            self.flush(lp, s);
            let sstart = self.u.start;
            self.close_unit(lp, s);
            self.open_unit(lp, kind::DELIMITER, sub::OPEN, Status::Known);
            self.pk = Pk::Other;
            self.emit(p + 1, PieceClass::Atom, s);
            self.pk = Pk::None;
            self.close_unit(p + 1, s);
            self.push_frame(Frame::Resume { st, closer, start: sstart }, s);
            self.cur = Mode::Code;
            self.fresh = false;
            self.word_start = true;
            return None;
        }
        if st.interp == Interp::Bash {
            if let Some(c) = x {
                if c.is_ascii_alphabetic() || c == b'_' {
                    if self.urlk != 0 {
                        self.url_end(lp, false, s);
                    }
                    self.flush(lp, s);
                    self.pk = Pk::Word;
                    self.add(lp, Pk::Word, s);
                    self.w.clear();
                    self.wlen = 0;
                    self.wflags = 0;
                    self.word_track(b'$');
                    self.body_ls = false;
                    return Some((Buf::from_slice(&[c]), p));
                }
            }
        }
        self.veto = true;
        let mut v = Buf::<RF>::from_slice(b"$");
        if let Some(c) = x {
            v.push(c);
        }
        Some((v, lp))
    }

    pub(super) fn body_brace_resolve<S: LexSink>(&mut self, x: Option<u8>, p: u64, s: &mut S) -> Refeed {
        let lp = self.la_pos;
        let br = self.la.as_slice()[0];
        self.la_clear_body();
        let Mode::Str(st) = self.cur else { unreachable!("BodyBrace string dışında") };
        if x == Some(br) {
            self.prose(br, lp, s, false, true, true);
            self.prose(br, p, s, false, true, true);
            return None;
        }
        if br == b'{' {
            if self.urlk != 0 {
                self.url_end(lp, false, s);
            }
            self.flush(lp, s);
            let sstart = self.u.start;
            self.close_unit(lp, s);
            self.open_unit(lp, kind::DELIMITER, sub::OPEN, Status::Known);
            self.pk = Pk::Other;
            self.emit(lp + 1, PieceClass::Block, s);
            self.pk = Pk::None;
            self.close_unit(lp + 1, s);
            self.push_frame(Frame::Resume { st, closer: b'}', start: sstart }, s);
            self.cur = Mode::Code;
            self.fresh = false;
            return x.map(|c| (Buf::from_slice(&[c]), p));
        }
        self.veto = true;
        let mut v = Buf::<RF>::from_slice(&[br]);
        if let Some(c) = x {
            v.push(c);
        }
        Some((v, lp))
    }

    // -----------------------------------------------------------------------
    // C++ raw açılışı, SQL dollar açılışı
    // -----------------------------------------------------------------------

    pub(super) fn cpp_raw_open<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) -> Refeed {
        if b == b'(' {
            self.add(p, Pk::Hold, s);
            self.emit(p + 1, PieceClass::Block, s);
            self.pk = Pk::None;
            let st = StrSt {
                close: b'"',
                how: Close::CppRaw,
                hashes: 0,
                esc: Esc::None,
                interp: Interp::None,
                dbl: false,
                multiline: true,
                sub: sub::RAW,
                region: region::RAW_STRING,
                kind: kind::STRING,
            };
            self.cur = Mode::Str(st);
            self.body_reset(false);
            return None;
        }
        let valid = b > 0x20 && b < 0x7f && !matches!(b, b'(' | b')' | b'\\' | b'"');
        if valid && self.delim.len() < 16 {
            self.delim.push(b);
            self.add(p, Pk::Hold, s);
            return None;
        }
        // Standart dışı ayırıcı: sıradan string gibi sürdür, kesinlik düşer.
        self.emit(p, PieceClass::Block, s);
        self.pk = Pk::None;
        self.u.st = Status::Unknown;
        let st = StrSt {
            close: b'"',
            how: Close::Byte,
            hashes: 0,
            esc: Esc::Full,
            interp: Interp::None,
            dbl: false,
            multiline: false,
            sub: sub::RAW,
            region: region::STRING,
            kind: kind::STRING,
        };
        self.cur = Mode::Str(st);
        self.body_reset(false);
        refeed(&[b], p)
    }

    pub(super) fn dollar_open<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) -> Refeed {
        if b == b'$' {
            self.add(p, Pk::Hold, s);
            self.emit(p + 1, PieceClass::Block, s);
            self.pk = Pk::None;
            self.u.st = Status::Known;
            self.cur = Mode::Str(Self::dollar_st());
            self.body_reset(false);
            return None;
        }
        if seg_word(b) && self.delim.len() < MAX_DELIM - 1 {
            self.delim.push(b);
            self.add(p, Pk::Hold, s);
            return None;
        }
        // dollar quote değil (ya da etiket bütçesi aşıldı): `$ad` tanımlayıcı gibi
        if seg_word(b)
            && S::EVENTS {
                s.event(LexEvent::Overflow { channel: crate::registry::ch::REGION as u8 });
            }
        self.u.kind = kind::IDENTIFIER;
        self.u.sub = sub::VARIABLE;
        self.u.st = if seg_word(b) { Status::Unknown } else { Status::Known };
        self.pk = Pk::Ident;
        self.flush(p, s);
        self.close_unit(p, s);
        self.cur = Mode::Code;
        refeed(&[b], p)
    }

    // -----------------------------------------------------------------------
    // Yorumlar
    // -----------------------------------------------------------------------

    pub(super) fn line_comment<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S, veto: bool) -> Refeed {
        if b == b'\n' || b == b'\r' {
            if self.urlk != 0 {
                self.url_end(p, false, s);
            }
            self.flush(p, s);
            self.close_unit(p, s);
            self.cur = Mode::Code;
            return refeed(&[b], p);
        }
        self.prose(b, p, s, false, true, veto)
    }

    pub(super) fn block_comment<S: LexSink>(&mut self, depth: u32, doc: bool, b: u8, p: u64, s: &mut S, veto: bool) -> Refeed {
        let fam = self.fam();
        if fam == Family::PowerShell {
            if b == b'>' && self.cprev == b'#' {
                let split = p - 1;
                if self.urlk != 0 {
                    self.url_end(split.max(self.pstart), false, s);
                }
                if self.plead && self.pstart + 2 == p {
                    self.pk = Pk::Other;
                    self.emit(p + 1, PieceClass::Atom, s);
                } else if self.pstart <= split {
                    self.flush(split, s);
                    self.pk = Pk::Other;
                    self.emit(p + 1, PieceClass::Atom, s);
                } else {
                    self.flush(p, s);
                    self.pk = Pk::Other;
                    self.emit(p + 1, PieceClass::Block, s);
                }
                self.pk = Pk::None;
                self.cprev = 0;
                self.bprev = bp::OTHER;
                self.close_unit(p + 1, s);
                self.cur = Mode::Code;
                return None;
            }
            self.cprev = b;
            return self.prose(b, p, s, false, true, veto);
        }
        if fam == Family::Markup {
            if b == b'>' && self.cprev == 1 {
                let split = p - 2;
                if self.urlk != 0 {
                    self.url_end(split.max(self.pstart), false, s);
                }
                if self.plead && self.pstart + 3 == p {
                    self.pk = Pk::Other;
                    self.emit(p + 1, PieceClass::Atom, s);
                } else if self.pstart <= split {
                    self.flush(split, s);
                    self.pk = Pk::Other;
                    self.emit(p + 1, PieceClass::Atom, s);
                } else {
                    self.flush(p, s);
                    self.pk = Pk::Other;
                    self.emit(p + 1, PieceClass::Block, s);
                }
                self.pk = Pk::None;
                self.cprev = 0;
                self.bprev = bp::OTHER;
                self.close_unit(p + 1, s);
                self.cur = Mode::Code;
                return None;
            }
            self.cprev = if b == b'-' {
                if self.cprev == b'-' || self.cprev == 1 { 1 } else { b'-' }
            } else {
                0
            };
            return self.prose(b, p, s, false, true, veto);
        }
        let nest = self.pack().pack.nested_block_comments;
        if b == b'/' && self.cprev == b'*' {
            let split = p - 1;
            if self.urlk != 0 {
                self.url_end(split.max(self.pstart), false, s);
            }
            if self.plead && self.pstart + 2 == p {
                // ` */` boşluk varyantı atomu
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Atom, s);
            } else if self.pstart <= split {
                self.flush(split, s);
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Atom, s);
            } else {
                self.flush(p, s);
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Block, s);
            }
            self.pk = Pk::None;
            self.cprev = 0;
            self.bprev = bp::OTHER;
            if depth > 1 {
                self.cur = Mode::BlockComment { depth: depth - 1, doc };
                return None;
            }
            self.close_unit(p + 1, s);
            self.cur = Mode::Code;
            return None;
        }
        if nest && b == b'*' && self.cprev == b'/' {
            let split = p - 1;
            if self.urlk != 0 {
                self.url_end(split.max(self.pstart), false, s);
            }
            if self.plead && self.pstart + 2 == p {
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Atom, s);
            } else if self.pstart <= split {
                self.flush(split, s);
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Atom, s);
            } else {
                self.flush(p, s);
                self.pk = Pk::Other;
                self.emit(p + 1, PieceClass::Block, s);
            }
            self.pk = Pk::None;
            self.cprev = 0;
            self.bprev = bp::OTHER;
            self.cur = Mode::BlockComment { depth: depth.saturating_add(1), doc };
            return None;
        }
        self.cprev = b;
        self.prose(b, p, s, false, true, veto)
    }

    // -----------------------------------------------------------------------
    // Regex (JS)
    // -----------------------------------------------------------------------

    pub(super) fn regex<S: LexSink>(&mut self, class: bool, flags: bool, b: u8, p: u64, s: &mut S, veto: bool) -> Refeed {
        if flags {
            if b.is_ascii_alphabetic() {
                self.add(p, Pk::Delim, s);
                return None;
            }
            self.close_unit(p, s);
            self.cur = Mode::Code;
            self.word_start = false;
            return refeed(&[b], p);
        }
        if self.pk == Pk::Escape {
            self.add(p, Pk::Escape, s);
            self.flush(p + 1, s);
            return None;
        }
        match b {
            b'\\' => {
                self.flush(p, s);
                self.pk = Pk::Escape;
                self.esc_n = 0;
                self.esc_kind = 0;
                self.add(p, Pk::Escape, s);
                None
            }
            b'[' => {
                self.cur = Mode::Regex { class: true, flags: false };
                self.prose(b, p, s, false, false, veto)
            }
            b']' => {
                self.cur = Mode::Regex { class: false, flags: false };
                self.prose(b, p, s, false, false, veto)
            }
            b'/' if !class => {
                self.flush(p, s);
                self.pk = Pk::Delim;
                self.add(p, Pk::Delim, s);
                self.cur = Mode::Regex { class: false, flags: true };
                None
            }
            b'\n' | b'\r' => {
                // satır sonu: regex sanılan bölge regex değilmiş
                self.flush(p, s);
                self.u.st = Status::Unknown;
                self.close_unit(p, s);
                self.cur = Mode::Code;
                refeed(&[b], p)
            }
            _ => self.prose(b, p, s, false, false, veto),
        }
    }

    // -----------------------------------------------------------------------
    // Bash heredoc
    // -----------------------------------------------------------------------

    pub(super) fn heredoc_delim<S: LexSink>(&mut self, strip: bool, quote: u8, started: bool, b: u8, p: u64, s: &mut S) -> Refeed {
        let meta = matches!(b, b';' | b'|' | b'&' | b'<' | b'>' | b'(' | b')');
        if b == b'\n' || b == b'\r' || (quote == 0 && ((started && is_hspace(b)) || meta)) {
            if started {
                if self.delim_ok && !self.hd_pending.is_empty() && self.heredocs.len() < MAX_HEREDOCS {
                    self.heredocs.push(HereDoc { delim: self.hd_pending, strip });
                } else {
                    self.region_degraded = true;
                    if S::EVENTS {
                        s.event(LexEvent::Overflow { channel: crate::registry::ch::REGION as u8 });
                    }
                }
                self.flush(p, s);
                self.close_unit(p, s);
            } else {
                self.flush(p, s);
            }
            self.cur = Mode::Code;
            return refeed(&[b], p);
        }
        if !started && quote == 0 && is_hspace(b) {
            if self.pk != Pk::Space {
                self.flush(p, s);
                self.pk = Pk::Space;
                self.sp1 = b == b' ';
            }
            self.add(p, Pk::Space, s);
            return None;
        }
        if !started {
            self.flush(p, s);
            self.open_unit(p, kind::IDENTIFIER, sub::HEREDOC, Status::Known);
        }
        let mut nq = quote;
        if quote == 0 && (b == b'\'' || b == b'"') {
            nq = b;
        } else if quote != 0 && b == quote {
            nq = 0;
        } else if quote == 0 && b == b'\\' {
            // `\EOF`: ters bölü ayırıcıya girmez
        } else if !self.hd_pending.push(b) {
            self.delim_ok = false;
        }
        self.add(p, Pk::Word, s);
        self.cur = Mode::HeredocDelim { strip, quote: nq, started: true };
        None
    }

    pub(super) fn heredoc<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S, veto: bool) -> Refeed {
        let Mode::Heredoc { strip, m, mismatch, line_start } = self.cur else { unreachable!() };
        let dl = self.heredocs.first().map(|h| h.delim.len()).unwrap_or(0);
        if b == b'\n' {
            if !mismatch && dl > 0 && m as usize == dl {
                if self.urlk != 0 {
                    self.url_end(p, false, s);
                }
                self.flush(p, s);
                self.close_unit(p, s);
                self.heredocs.remove(0);
                self.cur = Mode::Code;
                return refeed(&[b], p);
            }
            self.cur = Mode::Heredoc { strip, m: 0, mismatch: false, line_start: true };
            return self.prose(b, p, s, false, true, veto);
        }
        if b == b'\r' {
            self.cur = Mode::Heredoc { strip, m, mismatch: true, line_start: false };
            return self.prose(b, p, s, false, true, veto);
        }
        let (mut m2, mut mm, mut ls) = (m, mismatch, line_start);
        if !(ls && strip && b == b'\t' && m == 0) {
            ls = false;
            if !mm {
                let d = self.heredocs[0].delim.as_slice();
                if (m as usize) < d.len() && b == d[m as usize] {
                    m2 += 1;
                } else {
                    mm = true;
                }
            }
        }
        self.cur = Mode::Heredoc { strip, m: m2, mismatch: mm, line_start: ls };
        self.prose(b, p, s, false, true, veto)
    }

    // -----------------------------------------------------------------------
    // Shebang (genel profil)
    // -----------------------------------------------------------------------

    pub(super) fn shebang<S: LexSink>(&mut self, b: u8, p: u64, s: &mut S) -> Refeed {
        if b == b'\n' || b == b'\r' {
            let line = self.delim;
            if let Some(l) = Lang::from_shebang(line.as_slice()) {
                if self.urlk != 0 {
                    self.url_end(p, false, s);
                }
                self.flush(p, s);
                if self.u.open {
                    self.close_unit(p, s);
                }
                self.lang = l;
                self.lang_st = Status::Known;
                if S::EVENTS {
                    s.event(LexEvent::Lang { lang: l });
                }
                self.cur = Mode::Code;
                self.fresh = false;
                self.word_start = true;
                return refeed(&[b], p);
            }
            self.cur = Mode::Text;
            return self.prose(b, p, s, true, true, false);
        }
        if p == 1 && b != b'!' {
            // `#` ile başlayan sıradan metin
            self.cur = Mode::Text;
            return self.prose(b, p, s, true, true, false);
        }
        self.delim.push(b);
        self.prose(b, p, s, true, false, false)
    }
}
