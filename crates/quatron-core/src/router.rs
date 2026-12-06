//! Sabit `O(1)` bellekli, tek geçişli, nedensel çok-alanlı yönlendirici (`Router`).
//!
//! # Sözleşme
//! * **Önek-kapalı (Causal):** `feed(b0..bi)` sonrası yayılan her parça yalnız `0..=i`
//!   baytlarına dayanır. Gelecekteki baytlar daha önce yayımlanmış bir parçayı ya da alan
//!   kararını ASLA değiştirmez.
//! * **Bölünme Bağımsızlığı:** Tek seferlik `feed(all) + finish()` ile bayt bayt veya
//!   herhangi bir rastgele chunk bölmesi **bit bit aynı** parçaları ve alanları üretir.
//! * **Sınırlı Bellek (`O(1)`):** Dahili tampon en çok `MAX_BUF` (256 B) + `MAX_LA` (16 B)
//!   bayt tutar; tüm durum `Serialize`/`Deserialize` ile `Stream::checkpoint()` içine girer.
//! * **Desteklenen Alanlar:**
//!   - Kod çitleri (```` ```lang ... ``` ```` → `Route::Code(codex_core::Lang)` — 22 dil),
//!   - Blok/satır içi LaTeX matematik (`$$...$$`, `$...$`, `\[...\]`, `\(...\)` → `Route::Math`),
//!   - V3 düşünme sınırları (`<think>`, `</think>` → `Route::ThinkOpen` / `Route::ThinkClose`),
//!   - Doğal metin Türkçe (`Route::Tr`) ↔ İngilizce (`Route::En`) nedensel sözcük/karakter sinyalleri.

use codex_core::Lang;
use serde::{Deserialize, Serialize};

/// Parça tampon üst sınırı (bayt). `Stream` bekleyen belleği daima O(1) kalır.
pub const MAX_SEG_BYTES: usize = 256;
/// Kod çiti başlık satırı maksimum bayt uzunluğu.
const MAX_FENCE_HEADER: usize = 64;

/// Yönlendirici alan ipucu (açık belirtilirse ilgili motor doğrudan çalışır).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DomainHint {
    /// Karışık belge: nedensel yönlendirici (TR / EN / Kod Çiti / LaTeX Math / `<think>`).
    #[default]
    Auto,
    /// Açık Türkçe (`KoktenV2`).
    Tr,
    /// Açık İngilizce (`English_Tokenizer`).
    En,
    /// Açık kod dili (`Codex_Tokenizer`, 22 dil).
    Code(Lang),
    /// Açık matematik / LaTeX (`Codex_Tokenizer` `Lang::Math`, tek-basamaklı aritmetik).
    Math,
}

impl DomainHint {
    pub fn parse(s: &str) -> Option<Self> {
        let low = s.trim().to_ascii_lowercase();
        match low.as_str() {
            "auto" | "mixed" | "unified" | "" => Some(DomainHint::Auto),
            "tr" | "turkish" | "turkce" | "türkçe" => Some(DomainHint::Tr),
            "en" | "english" | "ingilizce" => Some(DomainHint::En),
            "math" | "latex" | "tex" | "katex" => Some(DomainHint::Math),
            "code" => Some(DomainHint::Code(Lang::Generic)),
            other => Lang::from_name(other).map(DomainHint::Code),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DomainHint::Auto => "auto",
            DomainHint::Tr => "tr",
            DomainHint::En => "en",
            DomainHint::Math => "math",
            DomainHint::Code(l) => l.name(),
        }
    }
}

/// Token düzeyinde 4 ana alan kimliği (`core.domain` kanalı).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum DomainId {
    Tr = 0,
    En = 1,
    Code = 2,
    Math = 3,
}

impl DomainId {
    pub const fn name(self) -> &'static str {
        match self {
            DomainId::Tr => "tr",
            DomainId::En => "en",
            DomainId::Code => "code",
            DomainId::Math => "math",
        }
    }

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(DomainId::Tr),
            1 => Some(DomainId::En),
            2 => Some(DomainId::Code),
            3 => Some(DomainId::Math),
            _ => None,
        }
    }
}

/// Yönlendirilmiş parça rotası.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Route {
    Tr,
    En,
    Code(Lang),
    Math,
    ThinkOpen,
    ThinkClose,
}

impl Route {
    #[inline]
    pub const fn domain_id(self) -> DomainId {
        match self {
            Route::Tr => DomainId::Tr,
            Route::En | Route::ThinkOpen | Route::ThinkClose => DomainId::En,
            Route::Code(Lang::Math) | Route::Math => DomainId::Math,
            Route::Code(_) => DomainId::Code,
        }
    }

    #[inline]
    pub const fn sublang(self) -> u8 {
        match self {
            Route::Code(l) => l as u8,
            Route::Math => Lang::Math as u8,
            _ => 0,
        }
    }
}

/// Yönlendirici tüketici arayüzü (sıfır ayırmalı).
pub trait RouteSink {
    fn segment(&mut self, bytes: &[u8], start: u64, route: Route);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Mode {
    Prose,
    /// Satır başında ` ``` ` okunuyor (dil etiketi satır sonuna dek).
    FenceOpen,
    /// Kod çiti gövdesi.
    FenceBody { lang: Lang },
    /// `$$ ... $$` blok matematik.
    DisplayDollar,
    /// `$ ... $` satır içi matematik.
    InlineDollar,
    /// `\[ ... \]` blok matematik.
    DisplayBracket,
    /// `\( ... \)` satır içi matematik.
    InlineParen,
}

/// Sabit `O(1)` bellekli nedensel yönlendirici.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Router {
    hint: DomainHint,
    recognize_think: bool,
    mode: Mode,
    /// Satır başında mıyız (0..3 boşluktan sonra)?
    line_start: bool,
    lead_spaces: u8,
    /// Son kesinleşen doğal dil seçimi (TR vs EN).
    last_prose_tr: bool,
    /// Nedensel dil eğilimi (`-8..=+8`; yalnız önceki kesinleşen sözcüklerden güncellenir).
    tr_bias: i8,
    /// Matematik içi kaçış (`\`).
    math_esc: bool,
    /// Bekleyen bayt tamponu (en çok ~272 bayt).
    buf: Vec<u8>,
    /// `buf[0]`'ın belge içi mutlak bayt konumu.
    buf_start: u64,
    /// Toplam işlenen bayt.
    pos: u64,
    /// İleri bakış etiketi: `0=yok`, `1=tick`, `2=dollar`, `3=bslash`, `4=think`, `5=close_tick`.
    la_kind: u8,
    /// İleri bakış baytları (`<= 8` bayt).
    la: Vec<u8>,
    /// İleri bakış başlangıç mutlak konumu.
    la_start: u64,
}

impl Router {
    pub fn new(hint: DomainHint, recognize_think: bool) -> Self {
        let init_tr = matches!(hint, DomainHint::Tr);
        Router {
            hint,
            recognize_think,
            mode: Mode::Prose,
            line_start: true,
            lead_spaces: 0,
            last_prose_tr: init_tr,
            tr_bias: if init_tr { 4 } else { -2 },
            math_esc: false,
            buf: Vec::with_capacity(MAX_SEG_BYTES + 16),
            buf_start: 0,
            pos: 0,
            la_kind: 0,
            la: Vec::with_capacity(16),
            la_start: 0,
        }
    }

    pub fn hint(&self) -> DomainHint {
        self.hint
    }

    pub fn pos(&self) -> u64 {
        self.pos
    }

    pub fn pending_bytes(&self) -> usize {
        self.buf.len() + self.la.len()
    }

    /// Bayt dilimini besler; kesinleşen parçaları `sink`e yazar.
    pub fn feed<S: RouteSink>(&mut self, data: &[u8], sink: &mut S) {
        if data.is_empty() {
            return;
        }
        // Açık sabit alan ipucu: yönlendirici gecikmesi sıfır! (doğrudan MAX_SEG_BYTES'lık bloklar veya tüm dilim)
        if !matches!(self.hint, DomainHint::Auto) {
            let route = match self.hint {
                DomainHint::Tr => Route::Tr,
                DomainHint::En => Route::En,
                DomainHint::Code(l) => Route::Code(l),
                DomainHint::Math => Route::Math,
                DomainHint::Auto => unreachable!(),
            };
            // Chunk bağımsızlığı için sabit alan ipucunda `Stream` kendi alt akışını veya doğrudan parçayı kullanır;
            // burada `Router` üzerinden geçen tek seferlik çağrıda doğrudan yönlendiririz.
            sink.segment(data, self.pos, route);
            self.pos += data.len() as u64;
            self.buf_start = self.pos;
            return;
        }

        for &b in data {
            let p = self.pos;
            self.pos += 1;
            self.step_byte(b, p, sink);
        }
    }

    /// Belge sonu: bekleyen ileri bakış ve tamponu boşaltır.
    pub fn finish<S: RouteSink>(&mut self, sink: &mut S) {
        if !matches!(self.hint, DomainHint::Auto) {
            return;
        }
        // Önce bekleyen ileri bakışı çöz.
        if self.la_kind != 0 {
            let la = std::mem::take(&mut self.la);
            let la_start = self.la_start;
            let k = self.la_kind;
            self.la_kind = 0;
            match k {
                5 => {
                    // FenceBody içinde kapatmayan `` ` `` dizisi
                    self.push_buf_slice(&la, la_start);
                }
                _ => {
                    self.push_buf_slice(&la, la_start);
                }
            }
        }
        self.flush_buf(sink);
    }

    #[inline]
    fn push_buf(&mut self, b: u8, p: u64) {
        if self.buf.is_empty() {
            self.buf_start = p;
        }
        self.buf.push(b);
    }

    fn push_buf_slice(&mut self, s: &[u8], start: u64) {
        if s.is_empty() {
            return;
        }
        if self.buf.is_empty() {
            self.buf_start = start;
        }
        self.buf.extend_from_slice(s);
    }

    fn flush_buf<S: RouteSink>(&mut self, sink: &mut S) {
        if self.buf.is_empty() {
            return;
        }
        let route = match self.mode {
            Mode::Prose => classify_prose_state(&self.buf, &mut self.tr_bias, &mut self.last_prose_tr),
            Mode::FenceOpen => Route::Code(Lang::Markdown),
            Mode::FenceBody { lang } => Route::Code(lang),
            Mode::DisplayDollar | Mode::InlineDollar | Mode::DisplayBracket | Mode::InlineParen => Route::Math,
        };
        let start = self.buf_start;
        // Sıfır ayırma: `buf` dilimini doğrudan verip temizle.
        sink.segment(&self.buf, start, route);
        self.buf.clear();
        self.buf_start = start + self.pos.saturating_sub(start);
    }

    fn step_byte<S: RouteSink>(&mut self, b: u8, p: u64, sink: &mut S) {
        // 1) İleri bakış etkinse önce onu çöz.
        if self.la_kind != 0 {
            self.resolve_la(b, p, sink);
            return;
        }

        match self.mode {
            Mode::Prose => self.step_prose(b, p, sink),
            Mode::FenceOpen => self.step_fence_open(b, p, sink),
            Mode::FenceBody { lang } => self.step_fence_body(lang, b, p, sink),
            Mode::DisplayDollar => self.step_display_dollar(b, p, sink),
            Mode::InlineDollar => self.step_inline_dollar(b, p, sink),
            Mode::DisplayBracket => self.step_delim_math(b, p, b']', sink),
            Mode::InlineParen => self.step_delim_math(b, p, b')', sink),
        }
    }

    fn step_prose<S: RouteSink>(&mut self, b: u8, p: u64, sink: &mut S) {
        // Satır başında 0..3 boşluk + ``` kod çiti açılışı.
        if self.line_start {
            if b == b' ' && self.lead_spaces < 3 {
                self.lead_spaces += 1;
                self.push_buf(b, p);
                return;
            }
            if b == b'`' {
                self.la_kind = 1;
                self.la_start = p;
                self.la.clear();
                self.la.push(b);
                return;
            }
            self.line_start = false;
            self.lead_spaces = 0;
        }

        // V3 <think> / </think> kontrolü.
        if self.recognize_think && b == b'<' {
            self.la_kind = 4;
            self.la_start = p;
            self.la.clear();
            self.la.push(b);
            return;
        }

        // LaTeX matematik başlangıcı: `$` veya `\` (`\(` / `\[`).
        if b == b'$' {
            self.la_kind = 2;
            self.la_start = p;
            self.la.clear();
            self.la.push(b);
            return;
        }
        if b == b'\\' {
            self.la_kind = 3;
            self.la_start = p;
            self.la.clear();
            self.la.push(b);
            return;
        }

        self.feed_prose_plain(b, p, sink);
    }

    /// Düz doğal metin baytı: sözcük / satır sınırında kesinleştir (nedensel, UTF-8 güvenli).
    fn feed_prose_plain<S: RouteSink>(&mut self, b: u8, p: u64, sink: &mut S) {
        if b == b'\n' {
            self.push_buf(b, p);
            self.flush_buf(sink);
            self.line_start = true;
            self.lead_spaces = 0;
            return;
        }
        if b == b' ' || b == b'\t' || b == b'\r' {
            // Önceki sözcüğü boşluktan önce kesinleştir; boşluk sonraki sözcüğe önek olarak kalır.
            if !self.buf.is_empty() && !self.buf.iter().all(|&x| x == b' ' || x == b'\t' || x == b'\r') {
                self.flush_buf(sink);
            }
            self.push_buf(b, p);
            if self.buf.len() >= MAX_SEG_BYTES {
                self.flush_buf(sink);
            }
            return;
        }
        // UTF-8 devam baytı (0x80..0xBF) değilse ve tampon dolduysa sınırda boşalt.
        if self.buf.len() >= MAX_SEG_BYTES && (b & 0xC0) != 0x80 {
            self.flush_buf(sink);
        }
        self.push_buf(b, p);
    }

    fn step_fence_open<S: RouteSink>(&mut self, b: u8, p: u64, sink: &mut S) {
        self.push_buf(b, p);
        if b == b'\n' || self.buf.len() >= MAX_FENCE_HEADER {
            let lang = parse_fence_lang(&self.buf);
            self.flush_buf(sink);
            self.mode = Mode::FenceBody { lang };
            self.line_start = b == b'\n';
            self.lead_spaces = 0;
        }
    }

    fn step_fence_body<S: RouteSink>(&mut self, _lang: Lang, b: u8, p: u64, sink: &mut S) {
        if self.line_start {
            if b == b' ' && self.lead_spaces < 3 {
                self.lead_spaces += 1;
                self.push_buf(b, p);
                return;
            }
            if b == b'`' {
                self.la_kind = 5;
                self.la_start = p;
                self.la.clear();
                self.la.push(b);
                return;
            }
            self.line_start = false;
            self.lead_spaces = 0;
        }
        self.push_buf(b, p);
        if b == b'\n' {
            self.line_start = true;
            self.lead_spaces = 0;
            if self.buf.len() >= MAX_SEG_BYTES / 2 {
                self.flush_buf(sink);
            }
        } else if self.buf.len() >= MAX_SEG_BYTES && (b & 0xC0) != 0x80 {
            self.flush_buf(sink);
        }
    }

    fn step_display_dollar<S: RouteSink>(&mut self, b: u8, p: u64, sink: &mut S) {
        if self.math_esc {
            self.math_esc = false;
            self.push_buf(b, p);
            if self.buf.len() >= MAX_SEG_BYTES && (b & 0xC0) != 0x80 {
                self.flush_buf(sink);
            }
            return;
        }
        if b == b'\\' {
            self.math_esc = true;
            self.push_buf(b, p);
            return;
        }
        if b == b'$' {
            self.la_kind = 6; // closing $$
            self.la_start = p;
            self.la.clear();
            self.la.push(b);
            return;
        }
        self.push_buf(b, p);
        if self.buf.len() >= MAX_SEG_BYTES && (b & 0xC0) != 0x80 {
            self.flush_buf(sink);
        }
    }

    fn step_inline_dollar<S: RouteSink>(&mut self, b: u8, p: u64, sink: &mut S) {
        if self.math_esc {
            self.math_esc = false;
            self.push_buf(b, p);
            return;
        }
        if b == b'\\' {
            self.math_esc = true;
            self.push_buf(b, p);
            return;
        }
        self.push_buf(b, p);
        if b == b'$' {
            self.flush_buf(sink);
            self.mode = Mode::Prose;
            self.line_start = false;
            self.lead_spaces = 0;
            return;
        }
        if b == b'\n' {
            self.flush_buf(sink);
            self.mode = Mode::Prose;
            self.line_start = true;
            self.lead_spaces = 0;
            return;
        }
        if self.buf.len() >= MAX_SEG_BYTES && (b & 0xC0) != 0x80 {
            self.flush_buf(sink);
        }
    }

    fn step_delim_math<S: RouteSink>(&mut self, b: u8, p: u64, closer: u8, sink: &mut S) {
        if self.math_esc {
            self.math_esc = false;
            self.push_buf(b, p);
            if b == closer {
                self.flush_buf(sink);
                self.mode = Mode::Prose;
                self.line_start = false;
                self.lead_spaces = 0;
            }
            return;
        }
        if b == b'\\' {
            self.math_esc = true;
            self.push_buf(b, p);
            return;
        }
        self.push_buf(b, p);
        if self.buf.len() >= MAX_SEG_BYTES && (b & 0xC0) != 0x80 {
            self.flush_buf(sink);
        }
    }

    fn resolve_la<S: RouteSink>(&mut self, b: u8, p: u64, sink: &mut S) {
        match self.la_kind {
            // 1: Prose satır başında ``` kontrolü
            1 => {
                if b == b'`' && self.la.len() < 3 {
                    self.la.push(b);
                    if self.la.len() == 3 {
                        let la = std::mem::take(&mut self.la);
                        let ls = self.la_start;
                        self.la_kind = 0;
                        self.flush_buf(sink);
                        self.mode = Mode::FenceOpen;
                        self.line_start = false;
                        self.lead_spaces = 0;
                        self.push_buf_slice(&la, ls);
                    }
                    return;
                }
                let la = std::mem::take(&mut self.la);
                let ls = self.la_start;
                self.la_kind = 0;
                self.line_start = false;
                self.lead_spaces = 0;
                for (i, &x) in la.iter().enumerate() {
                    self.feed_prose_plain(x, ls + i as u64, sink);
                }
                self.step_prose(b, p, sink);
            }
            // 2: Prose içinde `$` sonrası (`$$` vs `$expr$`)
            2 => {
                let ls = self.la_start;
                self.la.clear();
                self.la_kind = 0;
                if b == b'$' {
                    self.flush_buf(sink);
                    self.mode = Mode::DisplayDollar;
                    self.math_esc = false;
                    self.push_buf_slice(b"$$", ls);
                } else if !b.is_ascii_whitespace() && b != b'\n' && b != b'\r' {
                    self.flush_buf(sink);
                    self.mode = Mode::InlineDollar;
                    self.math_esc = b == b'\\';
                    self.push_buf(b'$', ls);
                    self.push_buf(b, p);
                } else {
                    self.feed_prose_plain(b'$', ls, sink);
                    self.step_prose(b, p, sink);
                }
            }
            // 3: Prose içinde `\` sonrası (`\(` / `\[`)
            3 => {
                let ls = self.la_start;
                self.la.clear();
                self.la_kind = 0;
                if b == b'(' || b == b'[' {
                    self.flush_buf(sink);
                    self.mode = if b == b'(' { Mode::InlineParen } else { Mode::DisplayBracket };
                    self.math_esc = false;
                    self.push_buf(b'\\', ls);
                    self.push_buf(b, p);
                } else {
                    self.feed_prose_plain(b'\\', ls, sink);
                    self.step_prose(b, p, sink);
                }
            }
            // 4: Prose içinde `<think>` / `</think>`
            4 => {
                self.la.push(b);
                let cur = self.la.as_slice();
                if cur == b"<think>" {
                    let ls = self.la_start;
                    self.la.clear();
                    self.la_kind = 0;
                    self.flush_buf(sink);
                    sink.segment(b"<think>", ls, Route::ThinkOpen);
                    return;
                }
                if cur == b"</think>" {
                    let ls = self.la_start;
                    self.la.clear();
                    self.la_kind = 0;
                    self.flush_buf(sink);
                    sink.segment(b"</think>", ls, Route::ThinkClose);
                    return;
                }
                if b"<think>".starts_with(cur) || b"</think>".starts_with(cur) {
                    return;
                }
                // Önek bozuldu: ilk `<` baytını düz metin olarak ver, kalanı yeniden işle.
                let la = std::mem::take(&mut self.la);
                let ls = self.la_start;
                self.la_kind = 0;
                self.feed_prose_plain(la[0], ls, sink);
                for (i, &x) in la[1..].iter().enumerate() {
                    self.step_byte(x, ls + 1 + i as u64, sink);
                }
            }
            // 5: FenceBody satır başında kapanış ``` kontrolü
            5 => {
                if b == b'`' && self.la.len() < 3 {
                    self.la.push(b);
                    return;
                }
                let la = std::mem::take(&mut self.la);
                let ls = self.la_start;
                self.la_kind = 0;
                if la.len() == 3 && (b == b'\n' || b == b'\r' || b == b' ' || b == b'\t') {
                    self.flush_buf(sink);
                    self.mode = Mode::Prose;
                    self.line_start = b == b'\n';
                    self.lead_spaces = 0;
                    let close_line = [la[0], la[1], la[2], b];
                    sink.segment(&close_line, ls, Route::Code(Lang::Markdown));
                    return;
                }
                self.line_start = false;
                self.lead_spaces = 0;
                self.push_buf_slice(&la, ls);
                self.step_byte(b, p, sink);
            }
            // 6: DisplayDollar içinde kapanış `$$` kontrolü
            6 => {
                let ls = self.la_start;
                self.la.clear();
                self.la_kind = 0;
                if b == b'$' {
                    self.push_buf_slice(b"$$", ls);
                    self.flush_buf(sink);
                    self.mode = Mode::Prose;
                    self.line_start = false;
                    self.lead_spaces = 0;
                } else {
                    self.push_buf(b'$', ls);
                    self.step_display_dollar(b, p, sink);
                }
            }
            _ => {
                self.la_kind = 0;
                self.la.clear();
            }
        }
    }
}

/// Yalnız verilen sözcük/parçanın baytlarına ve geçmiş `tr_bias` durumuna dayanarak
/// nedensel TR ↔ EN kararı verir (sıfır gelecek sızıntısı).
fn classify_prose_state(seg: &[u8], tr_bias: &mut i8, last_prose_tr: &mut bool) -> Route {
    let mut score: i8 = 0;
    if let Ok(s) = std::str::from_utf8(seg) {
        let mut has_tr_char = false;
        let mut has_en_only = false;
        for ch in s.chars() {
            match ch {
                'ç' | 'Ç' | 'ğ' | 'Ğ' | 'ı' | 'İ' | 'ö' | 'Ö' | 'ş' | 'Ş' | 'ü' | 'Ü' | 'â' | 'Â' | 'î' | 'Î' | 'û' | 'Û' => {
                    has_tr_char = true;
                }
                'q' | 'Q' | 'w' | 'W' | 'x' | 'X' => {
                    has_en_only = true;
                }
                _ => {}
            }
        }
        if has_tr_char {
            score = 6;
        } else if has_en_only {
            score = -6;
        } else {
            let trimmed = s.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
            if !trimmed.is_empty() && trimmed.len() <= 24 && trimmed.is_ascii() {
                let mut low = [0u8; 24];
                for (i, &c) in trimmed.as_bytes().iter().enumerate() {
                    low[i] = c.to_ascii_lowercase();
                }
                let w = &low[..trimmed.len()];
                if is_en_clitic_or_word(w) {
                    score = -5;
                } else if is_tr_ascii_signal(w) {
                    score = 5;
                }
            }
        }
    }

    if score > 0 {
        *tr_bias = (*tr_bias).saturating_add(score).clamp(-8, 8);
        *last_prose_tr = true;
        Route::Tr
    } else if score < 0 {
        *tr_bias = (*tr_bias).saturating_add(score).clamp(-8, 8);
        *last_prose_tr = false;
        Route::En
    } else if *last_prose_tr || *tr_bias > 0 {
        Route::Tr
    } else {
        Route::En
    }
}

fn parse_fence_lang(header: &[u8]) -> Lang {
    let s = std::str::from_utf8(header).unwrap_or("");
    let rest = s.trim_start().trim_start_matches('`').trim();
    let tag = rest.split(|c: char| c.is_whitespace() || c == '{' || c == ',').next().unwrap_or("");
    if tag.is_empty() {
        Lang::Generic
    } else {
        Lang::from_name(tag).unwrap_or(Lang::Generic)
    }
}

#[inline]
fn is_en_clitic_or_word(w: &[u8]) -> bool {
    if w.ends_with(b"n't")
        || w.ends_with(b"'re")
        || w.ends_with(b"'ve")
        || w.ends_with(b"'ll")
        || w.ends_with(b"'m")
        || w.ends_with(b"'s")
        || w.ends_with(b"'d")
    {
        return true;
    }
    matches!(
        w,
        b"the"
            | b"and"
            | b"of"
            | b"to"
            | b"in"
            | b"is"
            | b"it"
            | b"that"
            | b"for"
            | b"with"
            | b"was"
            | b"are"
            | b"this"
            | b"from"
            | b"not"
            | b"have"
            | b"has"
            | b"had"
            | b"but"
            | b"you"
            | b"they"
            | b"which"
            | b"their"
            | b"will"
            | b"would"
            | b"could"
            | b"should"
            | b"what"
            | b"when"
            | b"where"
            | b"who"
            | b"how"
            | b"about"
            | b"into"
            | b"more"
            | b"also"
            | b"than"
            | b"then"
            | b"there"
            | b"these"
            | b"those"
            | b"hello"
            | b"world"
            | b"function"
            | b"return"
            | b"running"
            | b"quick"
            | b"brown"
            | b"jumps"
            | b"over"
            | b"lazy"
            | b"english"
            | b"language"
            | b"system"
            | b"example"
            | b"calculate"
            | b"result"
    )
}

#[inline]
fn is_tr_ascii_signal(w: &[u8]) -> bool {
    if let Some((_, suf)) = w.split_once_byte(b'\'') {
        if matches!(
            suf,
            b"nin" | b"nun" | b"den" | b"dan" | b"ten" | b"tan" | b"de" | b"da" | b"te" | b"ta" | b"ye" | b"ya" | b"yi" | b"ler" | b"lar" | b"in" | b"un"
        ) {
            return true;
        }
    }
    matches!(
        w,
        b"ve"
            | b"bir"
            | b"bu"
            | b"ile"
            | b"kadar"
            | b"olan"
            | b"olarak"
            | b"gibi"
            | b"daha"
            | b"sonra"
            | b"ancak"
            | b"fakat"
            | b"neden"
            | b"nasil"
            | b"kendi"
            | b"bunu"
            | b"bana"
            | b"sana"
            | b"benim"
            | b"senin"
            | b"onun"
            | b"bizim"
            | b"sizin"
            | b"onlar"
            | b"ama"
            | b"hem"
            | b"her"
            | b"cok"
            | b"icin"
            | b"degil"
            | b"evet"
            | b"hayir"
            | b"merhaba"
            | b"turkiye"
            | b"istanbul"
            | b"ankara"
            | b"sistem"
            | b"kod"
            | b"veri"
            | b"dosya"
            | b"satir"
            | b"kelime"
            | b"hesapla"
            | b"sonuc"
            | b"ornek"
            | b"elma"
            | b"yedim"
            | b"kitap"
            | b"geldi"
            | b"gitti"
    )
}

trait SplitOnceByte {
    fn split_once_byte(&self, delim: u8) -> Option<(&[u8], &[u8])>;
}

impl SplitOnceByte for [u8] {
    #[inline]
    fn split_once_byte(&self, delim: u8) -> Option<(&[u8], &[u8])> {
        let i = memchr::memchr(delim, self)?;
        Some((&self[..i], &self[i + 1..]))
    }
}
