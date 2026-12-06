//! Sabit bellekli, tek geçişli, nedensel lexer.
//!
//! # Sözleşme
//!
//! * **Önek fonksiyonu.** Lexer bayt bayt beslenir; `feed(b₀..bᵢ)` sonrasındaki durum
//!   yalnız bu öneğe bağlıdır. Girdinin hangi parçalarla verildiği (chunk sınırları)
//!   hiçbir çıktıyı değiştirmez. Bu, akış/bölünme bağımsızlığının ve
//!   `observe_token` ile bayt kodlamasının eşitliğinin temelidir.
//! * **Sınırlı durum.** Mod/ayraç yığını [`MAX_STACK`] düzey, ileri bakış [`MAX_LA`]
//!   bayt, açık parça en çok `block` bayt (varsayılan 256), heredoc kuyruğu 4×64 bayt.
//!   Hiçbir durum alanı N ile büyümez; uzun satırın başına dönülmez, regex/DFS yoktur.
//!   Her bayt sabit sayıda geçiş tetikler; ileri bakış çözülürken yeniden işlenen
//!   baytlar [`MAX_LA`] ile sınırlıdır → toplam O(N).
//! * **Parçalar.** Lexer girdiyi bitişik, sıralı parçalara böler ([`LexSink::piece`]).
//!   Parça; korumalı atom (operatör, yorum açıcı, girinti atomu, URL şeması), alt
//!   bölümlemeye girecek tanımlayıcı ya da BPE bloğudur. Parça en çok `block` bayttır.
//! * **Birimler ve olaylar.** Lexical birimler açıldığı sırayla `uid` alır ve kapanışları
//!   kanıt baytı işlenirken yayımlanır ([`LexEvent::Close`]). Gözlemci bu olayı o anda
//!   beslenen tokena bağlar: `available_at` = kanıt baytını taşıyan token.
//! * **Taşma.** Yığın dolarsa sayaç sürer, ilgili kanal `Unknown` olur ve
//!   [`LexEvent::Overflow`] yayımlanır; derinlik sessizce sıfırlanmaz.

mod body;
mod code;
#[cfg(test)]
mod tests;

use crate::lang::{compiled, Compiled, Family, Lang, WordClass, KW_BUF};
use crate::registry::{kind, layout, region, shape, sub, sym, Status};
use serde::{Deserialize, Serialize};

/// Mod/ayraç yığını kapasitesi.
pub const MAX_STACK: usize = 64;
/// İleri bakış tamponu (bayt).
pub const MAX_LA: usize = 16;
/// Varsayılan BPE blok sınırı (B).
pub const DEFAULT_BLOCK: u32 = 256;
/// En küçük blok: korumalı açılış/kapanış dizileri (en çok 66 bayt) asla bölünmez.
pub const MIN_BLOCK: u32 = 128;
/// Varsayılan URL/Path birimi sınırı.
pub const DEFAULT_MAX_URL: u32 = 2048;
/// Heredoc kuyruğu ve ayırıcı bütçesi.
pub const MAX_HEREDOCS: usize = 4;
pub const MAX_DELIM: usize = 64;

// ---------------------------------------------------------------------------
// Sabit kapasiteli bayt tamponu (checkpoint'te Vec olarak serileşir)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Buf<const N: usize> {
    len: u16,
    b: [u8; N],
}

impl<const N: usize> Default for Buf<N> {
    fn default() -> Self {
        Buf { len: 0, b: [0; N] }
    }
}

impl<const N: usize> PartialEq for Buf<N> {
    fn eq(&self, o: &Self) -> bool {
        self.as_slice() == o.as_slice()
    }
}
impl<const N: usize> Eq for Buf<N> {}

impl<const N: usize> std::fmt::Debug for Buf<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", String::from_utf8_lossy(self.as_slice()))
    }
}

impl<const N: usize> Buf<N> {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.b[..self.len as usize]
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len as usize == N
    }
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }
    /// Ekler; dolu ise `false`.
    #[inline]
    pub fn push(&mut self, x: u8) -> bool {
        if (self.len as usize) < N {
            self.b[self.len as usize] = x;
            self.len += 1;
            true
        } else {
            false
        }
    }
    pub fn from_slice(s: &[u8]) -> Self {
        let mut b = Buf::default();
        for &x in s.iter().take(N) {
            b.push(x);
        }
        b
    }
}

impl<const N: usize> Serialize for Buf<N> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(self.as_slice())
    }
}

impl<'de, const N: usize> Deserialize<'de> for Buf<N> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v: Vec<u8> = Vec::deserialize(d)?;
        if v.len() > N {
            return Err(serde::de::Error::custom("tampon kapasitesi aşıldı"));
        }
        Ok(Buf::from_slice(&v))
    }
}

// ---------------------------------------------------------------------------
// Çıktı arayüzü
// ---------------------------------------------------------------------------

/// Parça sınıfı (segmenter'a talimat).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PieceClass {
    /// Korumalı atom: yüzey sözlükte doğrudan bir kimliktir.
    Atom,
    /// Tanımlayıcı: camelCase/snake_case alt bölümlemesi, sonra BPE.
    Ident,
    /// BPE bloğu.
    Block,
}

/// Kapanmış lexical birim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitRec {
    pub uid: u64,
    pub start: u64,
    pub end: u64,
    pub kind: u8,
    pub sub: u8,
    pub status: Status,
    /// Gövde içi alt birim (URL/Path string veya yorum içinde).
    pub inner: bool,
}

/// Lexer olayları (gözlemci `available_at` atar).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LexEvent {
    Close(UnitRec),
    /// Çağrı biçimi: `target` birimi (tanımlayıcı) ardından `(` geldi. `macro_`: Rust `foo!(`.
    Call { target: u64, macro_: bool },
    Open { depth: u32 },
    Shut { depth: u32 },
    /// Mantıksal satır sonu.
    Newline,
    Indent { depth: u32 },
    Dedent { depth: u32, status: Status },
    /// Bütçe taşması; `channel` kanıt kaybeden kanal.
    Overflow { channel: u8 },
    /// Shebang ile ileriye etkili dil geçişi.
    Lang { lang: Lang },
    /// Açık birimin alt türü kesinleşti (ör. URL şeması, Path ikinci bölümü).
    Resolved { uid: u64, sub: u8, status: Status },
}

/// Lexer tüketicisi. `PIECES`/`EVENTS` sabitleri gereksiz çağrıları derleme anında siler.
pub trait LexSink {
    const PIECES: bool;
    const EVENTS: bool;
    fn piece(&mut self, _start: u64, _end: u64, _class: PieceClass) {}
    fn event(&mut self, _ev: LexEvent) {}
}

/// Hiçbir şey toplamayan tüketici (yalnız durum ilerletmek için).
pub struct NullSink;
impl LexSink for NullSink {
    const PIECES: bool = false;
    const EVENTS: bool = false;
}

// ---------------------------------------------------------------------------
// Durum
// ---------------------------------------------------------------------------

/// Kaçış biçimi.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Esc {
    /// Kaçış yok (Rust raw, Bash '…', SQL standart, C++ raw).
    None,
    /// C benzeri kaçışlar (`\n`, `\x41`, `\u{…}` …).
    Full,
    /// Python raw: `\` sonraki baytı yalnız sonlandırıcı olmaktan çıkarır.
    PyRaw,
    /// PowerShell çift tırnak: `` ` `` (backtick) kaçış karakteri.
    Backtick,
}

/// String içi gömülü ifade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Interp {
    None,
    /// Python f/t-string `{…}`.
    Brace,
    /// JS template `${…}`.
    Template,
    /// Bash çift tırnak `$(…)`, `${…}`, `$ad`.
    Bash,
}

/// Kapanış biçimi.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Close {
    /// Tek bayt (`close`).
    Byte,
    /// Python üçlü tırnak.
    Triple,
    /// Rust raw: `"` + `hashes` adet `#`.
    Hashes,
    /// C++ raw: `)` + ayırıcı + `"`.
    CppRaw,
    /// SQL dollar: `$etiket$`.
    Dollar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrSt {
    pub close: u8,
    pub how: Close,
    pub hashes: u16,
    pub esc: Esc,
    pub interp: Interp,
    /// SQL: `''` ikilemesi kaçış.
    pub dbl: bool,
    pub multiline: bool,
    pub sub: u8,
    pub region: u8,
    pub kind: u8,
}

impl StrSt {
    /// Sıradan C benzeri string (varsayılan).
    pub const PLAIN: StrSt = StrSt {
        close: b'"',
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    Code,
    LineComment { doc: bool },
    BlockComment { depth: u32, doc: bool },
    Str(StrSt),
    /// C++ `R"ayırıcı(` ayırıcısı okunuyor.
    CppRawOpen,
    /// JS regex gövdesi / bayrakları.
    Regex { class: bool, flags: bool },
    /// Bash `<<` sonrası ayırıcı okunuyor.
    HeredocDelim { strip: bool, quote: u8, started: bool },
    /// Bash heredoc gövdesi.
    Heredoc { strip: bool, m: u16, mismatch: bool, line_start: bool },
    /// SQL `$etiket` okunuyor.
    DollarOpen,
    /// Genel düz metin.
    Text,
    /// Genel profilde ilk satır `#!` (shebang) okunuyor.
    Shebang,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Frame {
    Bracket(u8),
    /// Gömülü ifade bitince dönülecek string modu, onu kapatan bayt ve string bölümünün başı.
    Resume { st: StrSt, closer: u8, start: u64 },
}

/// Açık parçanın sınıfı.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pk {
    None,
    Ident,
    Num,
    /// İç boşluk koşusu.
    Space,
    /// Satır başı boşlukları (8/4 atom kuralı).
    Lead,
    Tabs,
    /// Ayraç koşusu (kod) .
    Delim,
    /// Gövde sözcüğü.
    Word,
    /// Gövde noktalama koşusu.
    Punct,
    /// URL/Path bölümü: `sep` evresi ya da sözcük evresi.
    SegSep,
    SegWord,
    Escape,
    /// Kapanış dizisi bekletiliyor (Python """, Rust "##, C++ )d", SQL $t$).
    Hold,
    /// Tek baytlık/genel blok (ör. regex açılışı, kontrol baytı).
    Other,
}

/// Bekleyen ileri bakış kararı.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum La {
    None,
    Op,
    Dot,
    Exp,
    CppSep,
    Quote,
    Cr,
    Splice,
    Scheme,
    Drive,
    Tick,
    RawHash,
    Dollar,
    BodyDollar,
    BodyBrace,
    SqlQuote,
    PathStart,
    /// Matematik / LaTeX `\` komut veya kaçış ileri bakışı.
    LatexCmd,
}

// `Lexer::math_mode` değerleri (yalnız `Family::Math`).
pub(super) const MATH_NONE: u8 = 0;
pub(super) const MATH_DOLLAR: u8 = 1;
pub(super) const MATH_DDOLLAR: u8 = 2;
pub(super) const MATH_PAREN: u8 = 3;
pub(super) const MATH_BRACKET: u8 = 4;

/// Açık birim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Unit {
    pub uid: u64,
    pub start: u64,
    pub kind: u8,
    pub sub: u8,
    pub st: Status,
    pub role: u8,
    pub open: bool,
}

/// Son anlamlı (boşluk/yorum dışı) kod birimi.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sig {
    pub kind: u8,
    pub sub: u8,
    pub uid: u64,
    /// Operatör baytları (en çok 4).
    pub op: [u8; 4],
    pub op_len: u8,
    pub decl: bool,
    /// Tanımlayıcı sonrası `!` (Rust makro çağrısı adayı).
    pub bang_target: Option<u64>,
    /// `this`, `super`, literal gibi ifade biten anahtar sözcük.
    pub expr_kw: bool,
    /// Önişlemci `include` yönergesi.
    pub include: bool,
    pub valid: bool,
}

impl Sig {
    fn op_is(&self, s: &[u8]) -> bool {
        self.kind == kind::OPERATOR && &self.op[..self.op_len as usize] == s
    }
}

/// Heredoc kuyruğu girdisi.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HereDoc {
    pub delim: Buf<MAX_DELIM>,
    pub strip: bool,
}

/// Lexer yapılandırması (plan özetine girer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LexConfig {
    pub block: u32,
    pub max_url: u32,
    /// `codex-seg-v2` / `v3`: satır sonu (ve ardışık satır sonları) önceki noktalama parçasına,
    /// boş satırlar birbirine bağlanır. Sözlüğün profilinden belirlenir.
    #[serde(default)]
    pub nl_attach: bool,
    /// `codex-seg-v3`: noktalama/operatör/ayraç birleştirme, tek bayt noktalama→sözcük eki,
    /// satır sonu+girinti birleştirme ve bölünmemiş girinti blokları. Sözlüğün profilinden belirlenir.
    #[serde(default)]
    pub code_merge: bool,
}

impl Default for LexConfig {
    fn default() -> Self {
        LexConfig { block: DEFAULT_BLOCK, max_url: DEFAULT_MAX_URL, nl_attach: false, code_merge: false }
    }
}

/// Gözlemci için durum anlık görüntüsü.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snap {
    pub lang: u8,
    pub lang_st: Status,
    pub region: u8,
    pub region_st: Status,
    pub kind: u8,
    pub kind_st: Status,
    pub sub: u8,
    pub sub_st: Status,
    pub depth: u8,
    pub depth_st: Status,
    pub indent: u8,
    pub indent_st: Status,
    pub shape: u8,
    pub shape_st: Status,
    pub sym: u8,
    pub sym_st: Status,
    pub layout: u8,
    pub pending: bool,
}

/// Lexer durumu (tamamı checkpoint'e girer; boyutu sabit sınırlıdır).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lexer {
    lang: Lang,
    lang_st: Status,
    cfg: LexConfig,
    /// Sonraki baytın mutlak konumu.
    pos: u64,
    // ileri bakış
    la: Buf<MAX_LA>,
    la_pos: u64,
    la_kind: La,
    /// Bir sonraki baytın yeniden tetiklemeyi engelleme bayrağı (PathStart/BodyDollar …).
    veto: bool,
    // mod ve yığın
    cur: Mode,
    stack: Vec<Frame>,
    lost: u32,
    lost_modes: bool,
    region_degraded: bool,
    brackets: u32,
    psq: u32,
    // açık parça
    pstart: u64,
    pk: Pk,
    /// Parçanın başında bağlanmış tek boşluk var mı?
    plead: bool,
    hold_n: u16,
    esc_kind: u8,
    esc_n: u8,
    // birimler
    u: Unit,
    inner: Unit,
    last: (u8, u8, Status),
    next_uid: u64,
    /// Açılan anlamlı (boşluk/satır dışı) birim sayacı (`piece_role` kanalı).
    opens: u64,
    // sözcük tamponu
    w: Buf<KW_BUF>,
    wlen: u32,
    wflags: u8,
    wlast: [u8; 2],
    // sayı durumu
    nbase: u8,
    ndot: bool,
    nexp: bool,
    nlast_e: bool,
    // URL/Path
    url_len: u32,
    url_paren: u32,
    url_segs: u32,
    /// Açık URL/Path alt birimi (`sub::URL`/`sub::PATH`, 0 = yok).
    urlk: u8,
    /// URL birimi üst düzey mi (Text/Code), gövde içi mi?
    url_top: bool,
    // satır durumu
    fresh: bool,
    lead: u32,
    cont: bool,
    body_ls: bool,
    bprev: u8,
    preproc: bool,
    istack: Vec<u16>,
    ilost: u32,
    ist: Status,
    // anlamlı birim
    prev: Sig,
    // bash
    heredocs: Vec<HereDoc>,
    hd_pending: Buf<MAX_DELIM>,
    word_start: bool,
    // SQL dollar etiketi / C++ raw ayırıcı / shebang satırı
    delim: Buf<MAX_DELIM>,
    delim_ok: bool,
    /// Python string önek uzunluğu (Quote ileri bakışında).
    qprefix: u8,
    qtriple_ok: bool,
    /// Python tırnak ileri bakışında bekleyen string biçimi.
    pending_str: StrSt,
    /// Açık boşluk parçası tek `' '` ile mi başladı?
    sp1: bool,
    /// Blok yorumda bir önceki bayt (`*/`, iç içe `/*`).
    cprev: u8,
    /// CR ileri bakışı tek başına CR olarak çözüldü.
    la_cr_alone: bool,
    /// SQL `''` kaçışının gövdeye verilecek kalan tırnak sayısı.
    sql_dbl_skip: u8,
    /// Python raw string: önceki `\` sonlandırıcıyı etkisizleştiriyor.
    raw_bs: bool,
    /// Son [`RING`] baytın halkası (`konum % RING`): parça yüzeyine dayalı kararlar için.
    ring: Buf<RING>,
    /// `nl_attach`: yayımı bir parça bekletilen parça.
    held: Held,
    /// Matematik / LaTeX etkin bölge modu (`MATH_*`; diğer dillerde daima 0).
    #[serde(default)]
    math_mode: u8,
    finished: bool,
    /// Paralel spekülasyon tanısı: boş yığında eşleşmeyen kapanış sayısı. Durumun parçası
    /// değildir: checkpoint'e yazılmaz, eşitlikte yok sayılır ([`SpecCounter`]).
    #[serde(skip)]
    under: SpecCounter,
}

/// Durum eşitliğine ve checkpoint'e girmeyen tanı sayaçları (yalnız paralel taramanın tahmini
/// için): boş yığında eşleşmeyen kapanış sayısı ve girinti kararı verilen satırların en küçük
/// genişliği (`u16::MAX` = yok).
#[derive(Clone, Copy, Debug)]
pub struct SpecCounter {
    pub under: u32,
    pub imin: u16,
    /// Satır devamı kararı (`cont`) veren bir satır sonu görüldü mü?
    pub nl: bool,
    /// Son alttaşmanın (boş yığında eşleşmeyen kapanış) konumu.
    pub upos: u64,
}

impl Default for SpecCounter {
    fn default() -> Self {
        SpecCounter { under: 0, imin: u16::MAX, nl: false, upos: 0 }
    }
}

impl PartialEq for SpecCounter {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for SpecCounter {}

/// Halka boyu: bir parçanın sonu, işlenen en ileri bayttan en çok ileri bakış + kapanış
/// bekletmesi kadar geridedir (< 64).
pub const RING: usize = 64;

/// `nl_attach` / `code_merge` için bekletilen parça.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Held {
    pub on: bool,
    pub start: u64,
    pub end: u64,
    /// 0 Atom, 1 Ident, 2 Block.
    pub class: u8,
    /// `codex-seg-v3` bekletme durumu (`HS_*`).
    #[serde(default)]
    pub state: u8,
}

const HS_NONE: u8 = 0;
const HS_SPACE1: u8 = 1;
const HS_PUNCT1: u8 = 2;
const HS_PUNCT: u8 = 3;
const HS_NL: u8 = 4;

/// `codex-seg-v3` halka güvenliği: `40 + MAX_LA(16) < RING(64)`.
const V3_RING_MAX: u64 = 40;
/// `codex-seg-v3` noktalama-noktalama birleştirme sınırı (`bpe::SCAN_MAX`).
const V3_PUNCT_MERGE_MAX: u64 = 64;
/// `codex-seg-v3` satır sonu + girinti birleştirme sınırı.
const V3_INDENT_MERGE_MAX: u64 = 32;

fn class_code(c: PieceClass) -> u8 {
    match c {
        PieceClass::Atom => 0,
        PieceClass::Ident => 1,
        PieceClass::Block => 2,
    }
}

fn class_of(c: u8) -> PieceClass {
    match c {
        0 => PieceClass::Atom,
        1 => PieceClass::Ident,
        _ => PieceClass::Block,
    }
}

/// Satır sonunun bağlanabileceği son bayt: ASCII noktalama (`_` hariç).
#[inline]
fn attach_punct(b: u8) -> bool {
    b.is_ascii_punctuation() && b != b'_'
}

/// `bprev` sınıfları (gövde içi yol başlangıcı kararı).
pub(crate) mod bp {
    pub const START: u8 = 0;
    pub const SPACE: u8 = 1;
    pub const OPEN: u8 = 2;
    pub const OTHER: u8 = 3;
}

// Tanımlayıcı biçim bayrakları.
const WF_LOWER: u8 = 1;
const WF_UPPER: u8 = 2;
const WF_UNDERSCORE: u8 = 4;
const WF_NONASCII: u8 = 8;
const WF_LOW_UP: u8 = 16;
const WF_FIRST_UPPER: u8 = 32;
const WF_OTHER: u8 = 64;

#[inline]
pub(crate) fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}
#[inline]
pub(crate) fn is_hspace(b: u8) -> bool {
    b == b' ' || b == b'\t' || b == 0x0b || b == 0x0c
}

const RF: usize = MAX_LA + 1;
type Refeed = Option<(Buf<RF>, u64)>;

fn refeed(bytes: &[u8], pos: u64) -> Refeed {
    Some((Buf::from_slice(bytes), pos))
}

impl Lexer {
    /// Yeni belge. `lang_st`: dil kanıtının durumu (açık metaveri Known, uzantı `.h` Ambiguous …).
    pub fn new(lang: Lang, lang_st: Status, cfg: LexConfig) -> Lexer {
        let cfg = LexConfig {
            block: cfg.block.clamp(MIN_BLOCK, 1 << 16),
            max_url: cfg.max_url.max(16),
            nl_attach: cfg.nl_attach || cfg.code_merge,
            code_merge: cfg.code_merge,
        };
        let lang_st = if lang == Lang::Generic && lang_st == Status::Known { Status::Unknown } else { lang_st };
        Lexer {
            lang,
            lang_st,
            cfg,
            pos: 0,
            la: Buf::default(),
            la_pos: 0,
            la_kind: La::None,
            veto: false,
            cur: if lang == Lang::Generic { Mode::Text } else { Mode::Code },
            stack: Vec::with_capacity(MAX_STACK),
            lost: 0,
            lost_modes: false,
            region_degraded: false,
            brackets: 0,
            psq: 0,
            pstart: 0,
            pk: Pk::None,
            plead: false,
            hold_n: 0,
            esc_kind: 0,
            esc_n: 0,
            u: Unit::default(),
            inner: Unit::default(),
            last: (kind::NONE, sub::NONE, Status::Inapplicable),
            next_uid: 0,
            opens: 0,
            w: Buf::default(),
            wlen: 0,
            wflags: 0,
            wlast: [0; 2],
            nbase: 10,
            ndot: false,
            nexp: false,
            nlast_e: false,
            url_len: 0,
            url_paren: 0,
            url_segs: 0,
            urlk: 0,
            url_top: false,
            fresh: true,
            lead: 0,
            cont: false,
            body_ls: true,
            bprev: bp::START,
            preproc: false,
            istack: Vec::with_capacity(MAX_STACK),
            ilost: 0,
            ist: Status::Known,
            prev: Sig::default(),
            heredocs: Vec::with_capacity(MAX_HEREDOCS),
            hd_pending: Buf::default(),
            word_start: true,
            delim: Buf::default(),
            delim_ok: true,
            qprefix: 0,
            qtriple_ok: false,
            pending_str: StrSt::PLAIN,
            sp1: false,
            cprev: 0,
            la_cr_alone: false,
            sql_dbl_skip: 0,
            raw_bs: false,
            ring: Buf::from_slice(&[0u8; RING]),
            held: Held::default(),
            math_mode: MATH_NONE,
            finished: false,
            under: SpecCounter::default(),
        }
    }

    pub fn lang(&self) -> Lang {
        self.lang
    }
    pub fn pos(&self) -> u64 {
        self.pos
    }
    pub fn config(&self) -> LexConfig {
        self.cfg
    }
    /// Açılmış anlamlı birim sayısı.
    pub fn opens(&self) -> u64 {
        self.opens
    }
    /// İleri bakış kararı bekliyor mu?
    pub fn la_pending(&self) -> bool {
        !self.la.is_empty()
    }
    #[inline]
    fn pack(&self) -> &'static Compiled {
        compiled(self.lang)
    }
    #[inline]
    fn fam(&self) -> Family {
        self.pack().pack.family
    }
    /// Bekleyen (henüz parçaya atanmamış) en eski bayt konumu.
    pub fn pending_start(&self) -> u64 {
        // `emit` her zaman `pstart`ı yayımlanan sonun ötesine taşır: ilk yayımlanmamış bayt.
        // Bekletilen parça varsa onun baytları da henüz tüketiciye verilmemiştir.
        if self.held.on {
            self.held.start
        } else {
            self.pstart
        }
    }

    // -----------------------------------------------------------------------
    // Besleme
    // -----------------------------------------------------------------------

    /// Bir bayt besler.
    #[inline]
    pub fn feed<S: LexSink>(&mut self, b: u8, s: &mut S) {
        debug_assert!(!self.finished, "finish sonrası besleme");
        let p = self.pos;
        if let Some((rb, rpos)) = self.step(b, p, s) {
            self.run(rb.as_slice(), rpos, s);
        }
        self.pos += 1;
    }

    /// Bayt dilimi besler.
    ///
    /// Kod modunda açık tanımlayıcı ve yatay boşluk koşuları, `feed`in o baytlar için
    /// yapacağı işin (`code` → `ident_byte`/`ws_byte`) aynısını dağıtım katmanı olmadan
    /// yapan sıkı döngüyle tüketilir; sonuç bayt bayt beslemeyle birebir aynıdır.
    pub fn feed_all<S: LexSink>(&mut self, bytes: &[u8], s: &mut S) {
        let n = bytes.len();
        let mut i = 0;
        while i < n {
            if self.la.is_empty() && self.urlk == 0 && self.u.open && matches!(self.cur, Mode::Code) {
                match self.u.kind {
                    kind::IDENTIFIER => {
                        let i0 = i;
                        while i < n && self.ident_cont(bytes[i]) {
                            let p = self.pos;
                            self.ring.b[(p as usize) % RING] = bytes[i];
                            self.ident_byte(bytes[i], p, s);
                            self.pos += 1;
                            i += 1;
                        }
                        if i > i0 {
                            self.veto = false;
                            continue;
                        }
                    }
                    kind::WHITESPACE | kind::INDENT => {
                        let i0 = i;
                        while i < n && is_hspace(bytes[i]) {
                            let p = self.pos;
                            self.ring.b[(p as usize) % RING] = bytes[i];
                            self.ws_byte(bytes[i], p, s);
                            self.pos += 1;
                            i += 1;
                        }
                        if i > i0 {
                            self.veto = false;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            self.feed(bytes[i], s);
            i += 1;
        }
    }

    /// Kuyruk yürütücüsü: ileri bakış çözülünce geri verilen baytlar kalan kuyruğun önüne eklenir.
    fn run<S: LexSink>(&mut self, first: &[u8], first_pos: u64, s: &mut S) {
        let mut q = [0u8; 2 * MAX_LA + 4];
        let n0 = first.len();
        q[..n0].copy_from_slice(first);
        let mut qs = 0usize;
        let mut qe = n0;
        let mut qpos = first_pos;
        while qs < qe {
            let x = q[qs];
            let px = qpos;
            qs += 1;
            qpos += 1;
            if let Some((rb, rpos)) = self.step(x, px, s) {
                debug_assert_eq!(rpos + rb.len() as u64, qpos, "yeniden besleme son işlenen baytlarla bitmeli");
                let rest = qe - qs;
                let n = rb.len();
                let mut nq = [0u8; 2 * MAX_LA + 4];
                nq[..n].copy_from_slice(rb.as_slice());
                nq[n..n + rest].copy_from_slice(&q[qs..qe]);
                q = nq;
                qs = 0;
                qe = n + rest;
                qpos = rpos;
            }
        }
    }

    /// Belge sonu: bekleyen ileri bakışı çözer, açık birimleri kapatır, parçayı boşaltır.
    pub fn finish<S: LexSink>(&mut self, s: &mut S) {
        if self.finished {
            return;
        }
        let mut guard = 0;
        while !self.la.is_empty() {
            guard += 1;
            assert!(guard < 8 * MAX_LA + 8, "EOF çözümü ilerlemiyor");
            if let Some((rb, rpos)) = self.resolve_la_eof(s) {
                self.run(rb.as_slice(), rpos, s);
            }
        }
        let end = self.pos;
        self.eof_close(end, s);
        self.release_held(s);
        self.finished = true;
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    // -----------------------------------------------------------------------
    // Parça yönetimi
    // -----------------------------------------------------------------------

    #[inline]
    fn emit<S: LexSink>(&mut self, end: u64, class: PieceClass, s: &mut S) {
        if end > self.pstart {
            // Güvenlik ağı: `MIN_BLOCK` ile erişilemez; parça asla `block`u aşmaz.
            let max = self.cfg.block as u64;
            while end - self.pstart > max {
                self.out_piece(self.pstart, self.pstart + max, PieceClass::Block, s);
                self.pstart += max;
            }
            self.out_piece(self.pstart, end, class, s);
            self.pstart = end;
        }
    }

    /// Halkadaki `q` konumlu bayt (yalnız son [`RING`] bayt için geçerli).
    #[inline(always)]
    fn byte_at(&self, q: u64) -> u8 {
        self.ring.b[(q as usize) & (RING - 1)]
    }

    /// Bütün parçaların tek çıkış noktası. `nl_attach` kapalıysa parça doğrudan verilir.
    /// Açıkken (`codex-seg-v2`): noktalamayla biten ya da yalnız satır sonundan oluşan parça
    /// bir adım bekletilir; hemen ardından gelen satır sonu parçaları ona eklenir ve birleşik
    /// parça tek BPE bloğu olur. Karar yalnız parça baytlarına bağlıdır. Parça istemeyen
    /// tüketicide (gözlemci, yalnız-lexer ölçümü) bekletme durumu hiç kurulmaz; bir lexer
    /// örneği ömrü boyunca tek tüketici türüyle kullanıldığından checkpoint tutarlı kalır.
    #[inline]
    fn out_piece<S: LexSink>(&mut self, start: u64, end: u64, class: PieceClass, s: &mut S) {
        if !S::PIECES {
            return;
        }
        if self.cfg.code_merge {
            self.out_piece_v3(start, end, class, s);
            return;
        }
        if !self.cfg.nl_attach {
            s.piece(start, end, class);
            return;
        }
        let len = end - start;
        let is_nl = len <= 2 && (start..end).all(|q| matches!(self.byte_at(q), b'\n' | b'\r'));
        if self.held.on {
            if is_nl && self.held.end == start && end - self.held.start <= self.cfg.block as u64 {
                self.held.end = end;
                self.held.class = class_code(PieceClass::Block);
                return;
            }
            self.release_held(s);
        }
        let hold = len < self.cfg.block as u64 && (is_nl || (class != PieceClass::Ident && attach_punct(self.byte_at(end - 1))));
        if hold {
            self.held = Held { on: true, start, end, class: class_code(class), state: HS_NONE };
        } else if S::PIECES {
            s.piece(start, end, class);
        }
    }

    /// `codex-seg-v3` parça birleştirici: halka arabellekte yalnız `<= V3_RING_MAX` (40 B)
    /// parçalar incelenir (`40 + MAX_LA < RING = 64`), bekletilen parça en çok `block` bayttır.
    #[inline]
    fn out_piece_v3<S: LexSink>(&mut self, start: u64, end: u64, class: PieceClass, s: &mut S) {
        let len = end - start;
        let max_blk = self.cfg.block as u64;
        // Hızlı yol: bekleyen parça yok ve parça `Ident` (en sık vaka: `" foo"`, `"bar"`)
        if !self.held.on && class == PieceClass::Ident {
            s.piece(start, end, class);
            return;
        }
        let is_nl = len <= 2
            && matches!(self.byte_at(start), b'\n' | b'\r')
            && (len == 1 || matches!(self.byte_at(start + 1), b'\n' | b'\r'));

        let in_ring = !is_nl && len <= V3_RING_MAX;
        let b0 = if in_ring { self.byte_at(start) } else { 0 };

        if self.held.on {
            if self.held.end == start {
                let total = end - self.held.start;
                let pmax = V3_PUNCT_MERGE_MAX.min(max_blk);
                let imax = V3_INDENT_MERGE_MAX.min(max_blk);
                match self.held.state {
                    HS_SPACE1 => {
                        if in_ring {
                            if class != PieceClass::Ident && attach_punct(b0) && (start + 1..end).all(|q| attach_punct(self.byte_at(q))) {
                                if total <= pmax {
                                    self.held.end = end;
                                    self.held.class = class_code(PieceClass::Block);
                                    self.held.state = HS_PUNCT;
                                    return;
                                }
                            } else if class != PieceClass::Atom
                                && (b0.is_ascii_alphabetic() || b0 == b'_' || b0 >= 0x80)
                                && (start + 1..end).all(|q| is_word_byte(self.byte_at(q)))
                                && total <= max_blk
                            {
                                let hs = self.held.start;
                                self.held.on = false;
                                self.held.state = HS_NONE;
                                s.piece(hs, end, PieceClass::Block);
                                return;
                            }
                        }
                    }
                    HS_PUNCT1 => {
                        if is_nl {
                            if total <= max_blk {
                                self.held.end = end;
                                self.held.class = class_code(PieceClass::Block);
                                self.held.state = HS_NL;
                                return;
                            }
                        } else if in_ring {
                            if class != PieceClass::Atom
                                && (b0.is_ascii_alphabetic() || b0 == b'_' || b0 >= 0x80)
                                && (start + 1..end).all(|q| is_word_byte(self.byte_at(q)))
                            {
                                if total <= max_blk {
                                    let hs = self.held.start;
                                    self.held.on = false;
                                    self.held.state = HS_NONE;
                                    s.piece(hs, end, PieceClass::Block);
                                    return;
                                }
                            } else if class != PieceClass::Ident
                                && attach_punct(b0)
                                && (start + 1..end).all(|q| attach_punct(self.byte_at(q)))
                                && total <= pmax
                            {
                                self.held.end = end;
                                self.held.class = class_code(PieceClass::Block);
                                self.held.state = HS_PUNCT;
                                return;
                            }
                        }
                    }
                    HS_PUNCT => {
                        if is_nl {
                            if total <= max_blk {
                                self.held.end = end;
                                self.held.class = class_code(PieceClass::Block);
                                self.held.state = HS_NL;
                                return;
                            }
                        } else if in_ring
                            && class != PieceClass::Ident
                            && attach_punct(b0)
                            && total <= pmax
                            && (start + 1..end).all(|q| attach_punct(self.byte_at(q)))
                        {
                            self.held.end = end;
                            self.held.class = class_code(PieceClass::Block);
                            return;
                        }
                    }
                    HS_NL => {
                        if is_nl {
                            if total <= max_blk {
                                self.held.end = end;
                                self.held.class = class_code(PieceClass::Block);
                                return;
                            }
                        } else if in_ring
                            && (b0 == b'\t' || (b0 == b' ' && len >= 2))
                            && total <= imax
                            && (start + 1..end).all(|q| matches!(self.byte_at(q), b' ' | b'\t'))
                        {
                            let hs = self.held.start;
                            self.held.on = false;
                            self.held.state = HS_NONE;
                            s.piece(hs, end, PieceClass::Block);
                            return;
                        }
                    }
                    _ => {}
                }
            }
            self.release_held(s);
        }

        if len >= max_blk || class == PieceClass::Ident {
            s.piece(start, end, class);
            return;
        }
        let next_state = if is_nl {
            HS_NL
        } else if in_ring && len == 1 && b0 == b' ' {
            HS_SPACE1
        } else if in_ring && len == 1 && attach_punct(b0) {
            HS_PUNCT1
        } else if attach_punct(self.byte_at(end - 1)) {
            // `is_pure_punct`, `is_sp_punct`, `end_punct` hepsi son baytı `attach_punct` olan parçalardır!
            HS_PUNCT
        } else {
            HS_NONE
        };
        if next_state != HS_NONE {
            self.held = Held { on: true, start, end, class: class_code(class), state: next_state };
        } else {
            s.piece(start, end, class);
        }
    }

    /// Bekletilen parçayı tüketiciye verir.
    fn release_held<S: LexSink>(&mut self, s: &mut S) {
        if self.held.on {
            self.held.on = false;
            self.held.state = HS_NONE;
            if S::PIECES {
                s.piece(self.held.start, self.held.end, class_of(self.held.class));
            }
        }
    }

    /// Açık parçayı `p` konumuna kadar yayımlar.
    fn flush<S: LexSink>(&mut self, p: u64, s: &mut S) {
        match self.pk {
            Pk::None => {}
            Pk::Lead => {
                if self.cfg.code_merge {
                    self.emit(p, PieceClass::Block, s);
                } else {
                    let k = p - self.pstart;
                    if k >= 4 {
                        let e = self.pstart + 4;
                        self.emit(e, PieceClass::Atom, s);
                    }
                    self.emit(p, PieceClass::Block, s);
                }
            }
            Pk::Ident => self.emit(p, PieceClass::Ident, s),
            _ => self.emit(p, PieceClass::Block, s),
        }
        debug_assert_eq!(self.pstart, p, "flush sonrası parça başı");
        self.pstart = p;
        self.pk = Pk::None;
        self.plead = false;
    }

    /// `p` baytını `k` sınıfındaki açık parçaya ekler (gerekirse yeni parça başlatır, B'de keser).
    #[inline]
    fn add<S: LexSink>(&mut self, p: u64, k: Pk, s: &mut S) {
        if self.pk != k {
            self.flush(p, s);
            self.pk = k;
        }
        if p + 1 - self.pstart >= self.cfg.block as u64 {
            let cls = if k == Pk::Ident { PieceClass::Ident } else { PieceClass::Block };
            self.emit(p + 1, cls, s);
            self.pk = Pk::None;
            self.plead = false;
        }
    }

    /// Açık parça tam olarak `p-1`'deki tek boşluk mu (bağlanmaya aday)?
    #[inline]
    fn single_space(&self, p: u64) -> bool {
        self.pk == Pk::Space && self.sp1 && self.pstart + 1 == p
    }

    // -----------------------------------------------------------------------
    // Birim yönetimi
    // -----------------------------------------------------------------------

    fn open_unit(&mut self, p: u64, k: u8, sb: u8, st: Status) {
        debug_assert!(!self.u.open, "açık birim üstüne birim açılamaz");
        self.u = Unit { uid: self.next_uid, start: p, kind: k, sub: sb, st, role: sym::NONE, open: true };
        self.next_uid += 1;
        if !matches!(k, kind::WHITESPACE | kind::NEWLINE | kind::INDENT) {
            self.opens += 1;
        }
    }

    fn close_unit<S: LexSink>(&mut self, end: u64, s: &mut S) {
        if !self.u.open {
            return;
        }
        if self.inner.open {
            self.close_inner(end, s);
        }
        let u = self.u;
        self.u.open = false;
        self.last = (u.kind, u.sub, u.st);
        if S::EVENTS {
            s.event(LexEvent::Close(UnitRec { uid: u.uid, start: u.start, end, kind: u.kind, sub: u.sub, status: u.st, inner: false }));
        }
        // anlamlı kod birimi (operatör/tanımlayıcı ayrıntıları çağıran tarafından eklenir)
        if !matches!(u.kind, kind::WHITESPACE | kind::NEWLINE | kind::INDENT | kind::COMMENT | kind::NONE) {
            self.prev = Sig { kind: u.kind, sub: u.sub, uid: u.uid, valid: true, ..Sig::default() };
        }
    }

    fn open_inner(&mut self, p: u64, sb: u8, st: Status) {
        self.inner = Unit { uid: self.next_uid, start: p, kind: self.u.kind, sub: sb, st, role: sym::NONE, open: true };
        self.next_uid += 1;
        self.opens += 1;
    }

    fn close_inner<S: LexSink>(&mut self, end: u64, s: &mut S) {
        if !self.inner.open {
            return;
        }
        let u = self.inner;
        self.inner.open = false;
        if S::EVENTS {
            s.event(LexEvent::Close(UnitRec { uid: u.uid, start: u.start, end, kind: u.kind, sub: u.sub, status: u.st, inner: true }));
        }
    }

    // -----------------------------------------------------------------------
    // Yığın
    // -----------------------------------------------------------------------

    fn push_frame<S: LexSink>(&mut self, f: Frame, s: &mut S) {
        if let Frame::Bracket(_) = f {
            self.brackets += 1;
        }
        if self.stack.len() < MAX_STACK && self.lost == 0 {
            if let Frame::Bracket(b'(' | b'[') = f {
                self.psq += 1;
            }
            self.stack.push(f);
        } else {
            if self.lost == 0 && S::EVENTS {
                s.event(LexEvent::Overflow { channel: crate::registry::ch::DELIM_DEPTH as u8 });
            }
            self.lost += 1;
            if let Frame::Resume { .. } = f {
                self.lost_modes = true;
                self.region_degraded = true;
            }
        }
    }

    /// Kapanış baytı için çerçeve çıkarır. `None`: eşleşmeyen kapanış.
    fn pop_for(&mut self, closer: u8) -> Option<Frame> {
        if self.lost > 0 {
            self.lost -= 1;
            self.brackets = self.brackets.saturating_sub(1);
            return Some(Frame::Bracket(closer));
        }
        match self.stack.last().copied() {
            Some(f @ Frame::Resume { closer: c, .. }) if c == closer => {
                self.stack.pop();
                Some(f)
            }
            Some(f @ Frame::Bracket(o)) => {
                self.stack.pop();
                self.brackets = self.brackets.saturating_sub(1);
                if o == b'(' || o == b'[' {
                    self.psq = self.psq.saturating_sub(1);
                }
                Some(f)
            }
            None => {
                self.under.under = self.under.under.saturating_add(1);
                self.under.upos = self.pos;
                None
            }
            _ => None,
        }
    }

    /// Satır devamını gerektiren ayraç içinde miyiz?
    fn in_cont_brackets(&self) -> bool {
        if self.pack().pack.offside {
            self.brackets > 0
        } else {
            self.psq > 0
        }
    }

    // -----------------------------------------------------------------------
    // Anlık görüntü
    // -----------------------------------------------------------------------

    pub fn region(&self) -> (u8, Status) {
        let r = match self.cur {
            Mode::Code | Mode::HeredocDelim { .. } | Mode::DollarOpen => {
                if self.preproc {
                    region::PREPROC
                } else {
                    match self.math_mode {
                        MATH_DOLLAR | MATH_PAREN => region::MATH_INLINE,
                        MATH_DDOLLAR | MATH_BRACKET => region::MATH_DISPLAY,
                        _ => region::CODE,
                    }
                }
            }
            Mode::LineComment { doc } => {
                if doc {
                    region::DOC_COMMENT
                } else {
                    region::LINE_COMMENT
                }
            }
            Mode::BlockComment { doc, .. } => {
                if doc {
                    region::DOC_COMMENT
                } else {
                    region::BLOCK_COMMENT
                }
            }
            Mode::Str(st) => st.region,
            Mode::CppRawOpen => region::RAW_STRING,
            Mode::Regex { .. } => region::REGEX,
            Mode::Heredoc { .. } => region::HEREDOC,
            Mode::Text | Mode::Shebang => region::TEXT,
        };
        let st = if self.region_degraded {
            Status::Unknown
        } else if !self.la.is_empty() || matches!(self.cur, Mode::CppRawOpen | Mode::DollarOpen | Mode::HeredocDelim { .. }) {
            Status::Pending
        } else {
            Status::Known
        };
        (r, st)
    }

    fn ident_shape(&self) -> u8 {
        let f = self.wflags;
        let w = self.w.as_slice();
        if f & WF_NONASCII != 0 {
            return shape::NON_ASCII;
        }
        if f & (WF_LOWER | WF_UPPER) == 0 && f & WF_UNDERSCORE != 0 && f & WF_OTHER == 0 {
            return shape::UNDERSCORE;
        }
        if self.wlen > 4 && w.starts_with(b"__") && self.wlast == *b"__" {
            return shape::DUNDER;
        }
        if f & WF_UNDERSCORE != 0 {
            return match (f & WF_LOWER != 0, f & WF_UPPER != 0) {
                (true, false) => shape::SNAKE,
                (false, true) => shape::SCREAMING,
                _ => shape::MIXED,
            };
        }
        match (f & WF_LOWER != 0, f & WF_UPPER != 0) {
            (true, false) => shape::LOWER,
            (false, true) => shape::UPPER,
            (true, true) => {
                if f & WF_FIRST_UPPER != 0 {
                    if f & WF_LOW_UP != 0 {
                        shape::PASCAL
                    } else {
                        shape::CAPITALIZED
                    }
                } else if f & WF_LOW_UP != 0 {
                    shape::CAMEL
                } else {
                    shape::MIXED
                }
            }
            (false, false) => shape::MIXED,
        }
    }

    /// İleri bakış beklerken `kind` kanalının geçici değeri (durum `Pending`).
    fn la_tentative_kind(&self) -> u8 {
        let open = if self.u.open { self.u.kind } else { kind::NONE };
        match self.la_kind {
            La::None => open,
            La::Op => kind::OPERATOR,
            La::Dot | La::Exp | La::CppSep => kind::NUMBER,
            La::Quote => kind::STRING,
            La::Cr => kind::NEWLINE,
            La::Splice => kind::WHITESPACE,
            La::Tick => kind::CHAR,
            La::Dollar => kind::NONE,
            La::LatexCmd => kind::IDENTIFIER,
            La::RawHash | La::Scheme | La::Drive | La::BodyDollar | La::BodyBrace | La::SqlQuote => open,
            La::PathStart => {
                if self.cur == Mode::Code || matches!(self.cur, Mode::Text | Mode::Shebang) {
                    kind::TEXT
                } else {
                    open
                }
            }
        }
    }

    /// `x[t]` sonrası görünür durum.
    pub fn snapshot(&self) -> Snap {
        let (region, region_st) = self.region();
        let pending = !self.la.is_empty();
        let mut sn = Snap {
            lang: self.lang as u8,
            lang_st: self.lang_st,
            region,
            region_st,
            depth: self.brackets.min(255) as u8,
            depth_st: if self.lost > 0 { Status::Unknown } else { Status::Known },
            indent: (self.istack.len() as u32 + self.ilost).min(255) as u8,
            indent_st: if self.ilost > 0 { Status::Unknown } else { self.ist },
            layout: if self.cont {
                layout::CONTINUED
            } else if self.fresh {
                layout::FRESH
            } else {
                layout::BODY
            },
            pending,
            ..Snap::default()
        };
        if pending {
            sn.kind = self.la_tentative_kind();
            sn.kind_st = Status::Pending;
            sn.sub = sub::NONE;
            sn.sub_st = Status::Pending;
            sn.shape_st = Status::Inapplicable;
            sn.sym_st = Status::Inapplicable;
            return sn;
        }
        if self.u.open {
            sn.kind = self.u.kind;
            sn.sub = self.u.sub;
            sn.kind_st = self.u.st;
            sn.sub_st = self.u.st;
            if self.inner.open {
                sn.sub = self.inner.sub;
                sn.sub_st = self.inner.st;
            }
            if self.u.kind == kind::IDENTIFIER {
                let w = self.w.as_slice();
                let may = self.wlen as usize <= KW_BUF && self.pack().may_change(w);
                sn.kind_st = if may { Status::Pending } else { Status::Known };
                sn.sub_st = sn.kind_st;
                sn.shape = self.ident_shape();
                sn.shape_st = Status::Pending;
                sn.sym = self.u.role;
                sn.sym_st = Status::Known;
            } else {
                sn.shape_st = Status::Inapplicable;
                sn.sym_st = Status::Inapplicable;
            }
            if self.u.kind == kind::NUMBER && self.wlen == 1 && self.w.as_slice() == b"0" {
                sn.sub_st = Status::Pending;
            }
        } else {
            sn.kind = self.last.0;
            sn.sub = self.last.1;
            sn.kind_st = self.last.2;
            sn.sub_st = self.last.2;
            sn.shape_st = Status::Inapplicable;
            sn.sym_st = Status::Inapplicable;
        }
        sn
    }
}

// ---------------------------------------------------------------------------
// Faz 2: imleç kesmesi, konumdan bağımsız durum anahtarı ve yeniden tabanlama
// ---------------------------------------------------------------------------

impl Lexer {
    /// Bekletilen (henüz tüketiciye verilmemiş) parça: `(başlangıç, bitiş, sınıf)`.
    pub fn held_piece(&self) -> Option<(u64, u64, PieceClass)> {
        self.held.on.then(|| {
            let c = match self.held.class {
                0 => PieceClass::Atom,
                1 => PieceClass::Ident,
                _ => PieceClass::Block,
            };
            (self.held.start, self.held.end, c)
        })
    }

    /// Bir sonraki birim kimliği.
    pub fn next_uid(&self) -> u64 {
        self.next_uid
    }

    /// Bütün mutlak konumları `dpos`, birim kimliklerini `duid` kadar kaydırır (sarmalı
    /// aritmetik). Kaydırılmış lexer aynı gelecek baytlarla, konumları/kimlikleri aynı miktarda
    /// kaymış olarak aynı parçaları ve olayları üretir (halka `konum % RING` ile döndürülür).
    pub fn shift(&mut self, dpos: u64, duid: u64) {
        fn p(x: &mut u64, d: u64) {
            *x = x.wrapping_add(d);
        }
        p(&mut self.pos, dpos);
        p(&mut self.la_pos, dpos);
        p(&mut self.pstart, dpos);
        p(&mut self.u.start, dpos);
        p(&mut self.inner.start, dpos);
        p(&mut self.held.start, dpos);
        p(&mut self.held.end, dpos);
        for f in self.stack.iter_mut() {
            if let Frame::Resume { start, .. } = f {
                p(start, dpos);
            }
        }
        p(&mut self.u.uid, duid);
        p(&mut self.inner.uid, duid);
        p(&mut self.next_uid, duid);
        p(&mut self.prev.uid, duid);
        if let Some(t) = self.prev.bang_target.as_mut() {
            p(t, duid);
        }
        let old = self.ring;
        let r = (dpos % RING as u64) as usize;
        for j in 0..RING {
            self.ring.b[(j + r) % RING] = old.b[j];
        }
    }

    /// Konumdan ve kimlik tabanından bağımsız durum anahtarı: konumlar `pos`a, kimlikler
    /// `next_uid`e göre göreli; `opens` (yalnız fark olarak kullanılır) sıfırlanır. İki lexer'ın
    /// anahtarı eşitse, aynı gelecek baytlarla (kaymış konumlarla) aynı parçaları üretirler.
    pub fn sync_key(&self) -> Lexer {
        let mut k = self.clone();
        k.shift(self.pos.wrapping_neg(), self.next_uid.wrapping_neg());
        k.opens = 0;
        // Ölü alanlar kanonikleşir: kapalı birimin/iç birimin konum ve kimliği yalnız açıkken
        // okunur (`close_*` kapalıysa erken döner, `open_*` hepsini yazar); bekletme kapalıyken
        // `held` konumları okunmaz. Eskimiş değerler eşitlemeyi gereksiz yere engellemesin.
        if !k.u.open {
            k.u.start = 0;
            k.u.uid = 0;
        }
        if !k.inner.open {
            // `open_inner` bütün alanları yazar; okumalar (`url_end`/`path_confirm`) açık iç birimdedir
            k.inner = Unit::default();
        }
        if k.urlk == 0 {
            // `url_open` hepsini yazar (çağıranlar `url_len`i kurar); okumalar `urlk != 0` korumalı
            k.url_len = 0;
            k.url_paren = 0;
            k.url_segs = 0;
            k.url_top = false;
        }
        if k.pk != Pk::Hold {
            // `hold_n` yalnız `pk == Hold` iken string modunda okunur (`hold_byte`); bu duruma her
            // giriş `hold_start` üzerindendir ve onu yazar (ham/dolar açılışları `pk`yi sıfırlar)
            k.hold_n = 0;
        }
        if k.pk != Pk::Escape || !matches!(k.cur, Mode::Str(_)) {
            // kaçış sayaçları yalnız string modunda `pk == Escape` iken okunur (`esc_more`); girişte sıfırlanır
            k.esc_n = 0;
            k.esc_kind = 0;
        }
        if !k.held.on {
            k.held.start = 0;
            k.held.end = 0;
            k.held.class = 0;
        }
        k
    }

    /// Mod/ayraç yığını (alttan üste).
    pub fn frames(&self) -> &[Frame] {
        &self.stack
    }

    /// Lexer kurulduğundan (ya da son yeniden tabanlamadan) beri boş yığında görülen eşleşmeyen
    /// kapanış sayısı: önceki bloktan açık kalmış çerçeveleri kapatan baytlar (spekülasyon tanısı).
    pub fn spec_underflows(&self) -> u32 {
        self.under.under
    }

    /// Son alttaşmanın konumu (alttaşma yoksa `None`).
    pub fn spec_last_underflow(&self) -> Option<u64> {
        (self.under.under > 0).then_some(self.under.upos)
    }

    /// Aynı dönemde girinti kararı verilen satırların en küçük genişliği (spekülasyon tanısı).
    pub fn spec_indent_min(&self) -> Option<u16> {
        (self.under.imin != u16::MAX).then_some(self.under.imin)
    }

    /// Aynı dönemde satır devamı kararı veren bir satır sonu görüldü mü (spekülasyon tanısı)?
    pub fn spec_newline_seen(&self) -> bool {
        self.under.nl
    }

    /// Son satır sonunda verilen satır devamı kararı (ayraç içinde mi?).
    pub fn line_cont(&self) -> bool {
        self.cont
    }

    /// Girinti yığını (alttan üste, kesin artan).
    pub fn indent_stack(&self) -> &[u16] {
        &self.istack
    }

    /// Satır devamı sayılan ayraç çerçevesi mi (düzen dili: her ayraç; diğerleri: `(`/`[`)?
    pub fn is_cont_frame(&self, f: &Frame) -> bool {
        match f {
            Frame::Bracket(b'(' | b'[') => true,
            Frame::Bracket(_) => self.pack().pack.offside,
            Frame::Resume { .. } => false,
        }
    }

    /// Spekülasyon tahmini kurar: ayraç yığını `bottom ++ yığın`, girinti yığını `istack` olur;
    /// `brackets`/`psq` yeni yığından yeniden sayılır, satır devamı `cont` olur, tanı sayaçları
    /// sıfırlanır. Taşma/kayıp ya da kesin artan olmayan girinti yığınında `false`
    /// (değişiklik yok). Yalnız tahmin içindir: doğruluk her zaman tam anahtar eşitliğiyle denetlenir.
    pub fn spec_rebase(&mut self, bottom: &[Frame], istack: &[u16], cont: bool) -> bool {
        if self.lost > 0 || self.ilost > 0 || bottom.len() + self.stack.len() > MAX_STACK || istack.len() > MAX_STACK {
            return false;
        }
        if istack.windows(2).any(|w| w[0] >= w[1]) || istack.first() == Some(&0) {
            return false;
        }
        let mut st = Vec::with_capacity(MAX_STACK);
        st.extend_from_slice(bottom);
        st.extend_from_slice(&self.stack);
        self.brackets = st.iter().filter(|f| matches!(f, Frame::Bracket(_))).count() as u32;
        self.psq = st.iter().filter(|f| matches!(f, Frame::Bracket(b'(' | b'['))).count() as u32;
        self.stack = st;
        self.istack.clear();
        self.istack.extend_from_slice(istack);
        self.cont = cont;
        self.under = SpecCounter::default();
        true
    }

    /// `opens` sayacını kaydırır (anahtardan kurulan lexer'ı gerçek sayaca yeniden tabanlamak için).
    pub fn shift_opens(&mut self, d: u64) {
        self.opens = self.opens.wrapping_add(d);
    }

    /// [`Lexer::sync_key`] anahtarından gerçek lexer'ı kurar (`pos`, `next_uid` tabanlarıyla).
    pub fn from_sync_key(key: &Lexer, pos: u64, uid_base: u64) -> Lexer {
        debug_assert_eq!(key.pos, 0, "anahtar normalize olmalı");
        let mut l = key.clone();
        l.shift(pos, uid_base);
        l
    }
}
