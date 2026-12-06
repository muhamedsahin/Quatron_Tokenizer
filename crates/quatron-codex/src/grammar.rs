//! Gramer kısıtlı üretim: sonraki token kimliği maskesi.
//!
//! Kabul **kimliğin bütün bayt yüzeyinde** tanımlanır: bir içerik kimliği, baytlarının hepsinden
//! sonra gramer üretken (kabul edilebilir bir sona ulaşabilir) bir önekte kalıyorsa izinlidir.
//! Bir seg-v3 tokenı birkaç gramer terminalini aynı anda geçebilir (`"]`, `);\n    `, `":`):
//! yalnız ilk bayta ya da lexer etiketine bakmak geçersiz çıktıları serbest bırakır ve geçerli çok
//! baytlı parçaları eler; burada her bayt gramerden geçirilir.
//!
//! * EOS yalnız kabul durumunda açılır.
//! * PAD, UNK, BOS, chat ve FIM kontrolleri (ve `<|endoftext|>`) yalnız sunum protokolünün açık
//!   izniyle ([`ControlPolicy`]) açılır.
//! * Her gramer kesin maske yeteneğini ilan eder ([`Grammar::exact`]); kesin olmayan gramer
//!   (parantez/girinti) yalnız yapısal öneri sinyalidir.
//! * Maske iki yolla hesaplanır: düz tarama ([`mask_naive`], referans) ve sözlük trie'sı üzerinde
//!   budamalı derinlik öncelikli gezinti ([`mask_trie`]); ikisi bit düzeyinde eşittir.

use crate::vocab::{Vocab, EOS, N_SPECIAL};
use std::fmt::Debug;
use std::hash::Hash;

/// Bayt düzeyinde gramer profili.
pub trait Grammar {
    type State: Clone + Eq + Hash + Debug;
    /// Sürümlü profil adı (örn. `codex-json-v1/d32`).
    fn profile(&self) -> String;
    /// Kesin maske yeteneği: `true` ise maske kabul kümesini tam olarak verir.
    fn exact(&self) -> bool;
    fn start(&self) -> Self::State;
    /// Bir bayt; `None` = ölü (üretken önek değil).
    fn step(&self, s: &Self::State, b: u8) -> Option<Self::State>;
    /// Belge burada bitebilir mi?
    fn accepting(&self, s: &Self::State) -> bool;
    /// Bayt dizisini işler.
    fn feed(&self, s: &Self::State, bytes: &[u8]) -> Option<Self::State> {
        let mut st = s.clone();
        for &b in bytes {
            st = self.step(&st, b)?;
        }
        Some(st)
    }
}

/// Kontrol kimliği izinleri (EOS kabul durumuna bağlıdır, burada listelenmez).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ControlPolicy {
    pub allow: Vec<u32>,
}

/// Kimlik maskesi (bit kümesi).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mask {
    bits: Vec<u64>,
    n: usize,
}

impl Mask {
    pub fn new(n: usize) -> Mask {
        Mask { bits: vec![0; n.div_ceil(64)], n }
    }
    #[inline]
    pub fn set(&mut self, id: u32) {
        self.bits[id as usize >> 6] |= 1 << (id & 63);
    }
    #[inline]
    pub fn allowed(&self, id: u32) -> bool {
        (id as usize) < self.n && self.bits[id as usize >> 6] >> (id & 63) & 1 == 1
    }
    pub fn len(&self) -> usize {
        self.n
    }
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
    pub fn words(&self) -> &[u64] {
        &self.bits
    }
    pub fn to_bools(&self) -> Vec<bool> {
        (0..self.n as u32).map(|i| self.allowed(i)).collect()
    }
    pub fn ids(&self) -> Vec<u32> {
        (0..self.n as u32).filter(|&i| self.allowed(i)).collect()
    }
}

fn controls<G: Grammar>(g: &G, s: &G::State, policy: &ControlPolicy, m: &mut Mask) {
    if g.accepting(s) {
        m.set(EOS);
    }
    for &c in &policy.allow {
        if c < N_SPECIAL && c != EOS {
            m.set(c);
        }
    }
}

/// Referans maske: her içerik kimliğinin yüzeyi tek tek gramerden geçirilir.
pub fn mask_naive<G: Grammar>(g: &G, v: &Vocab, s: &G::State, policy: &ControlPolicy) -> Mask {
    let mut m = Mask::new(v.len());
    for id in N_SPECIAL..v.len() as u32 {
        if g.feed(s, v.surface(id)).is_some() {
            m.set(id);
        }
    }
    controls(g, s, policy, &mut m);
    m
}

/// Sözlük yüzeylerinin bayt trie'sı (ilk çocuk / sonraki kardeş dizileri; düğüm başına ≤ 1 kimlik).
pub struct TokenTrie {
    first: Vec<u32>,
    next: Vec<u32>,
    byte: Vec<u8>,
    tok: Vec<u32>,
    n_ids: usize,
    vocab_hash: String,
}

const NIL: u32 = u32::MAX;

impl TokenTrie {
    pub fn build(v: &Vocab) -> TokenTrie {
        let mut ids: Vec<u32> = (N_SPECIAL..v.len() as u32).collect();
        ids.sort_by(|&a, &b| v.surface(a).cmp(v.surface(b)));
        let mut t = TokenTrie { first: vec![NIL], next: vec![NIL], byte: vec![0], tok: vec![NIL], n_ids: v.len(), vocab_hash: v.hash().to_string() };
        // sıralı yüzeyler: yol yığını ile artımlı ekleme (son çocuk her zaman yığının devamı)
        let mut path: Vec<u32> = vec![0];
        let mut last_child: Vec<u32> = vec![NIL];
        let mut prev: &[u8] = &[];
        for id in ids {
            let s = v.surface(id);
            let common = s.iter().zip(prev).take_while(|(a, b)| a == b).count();
            path.truncate(common + 1);
            last_child.truncate(common + 1);
            for &b in &s[common..] {
                let parent = *path.last().unwrap();
                let node = t.first.len() as u32;
                t.first.push(NIL);
                t.next.push(NIL);
                t.byte.push(b);
                t.tok.push(NIL);
                let lc = *last_child.last().unwrap();
                if lc == NIL {
                    t.first[parent as usize] = node;
                } else {
                    t.next[lc as usize] = node;
                }
                *last_child.last_mut().unwrap() = node;
                path.push(node);
                last_child.push(NIL);
            }
            t.tok[*path.last().unwrap() as usize] = id;
            prev = s;
        }
        t
    }
    pub fn nodes(&self) -> usize {
        self.first.len()
    }
    pub fn vocab_hash(&self) -> &str {
        &self.vocab_hash
    }
}

/// Trie üzerinde budamalı gezinti: ölü dal bir kez kesilir, ortak önekler bir kez işlenir.
pub fn mask_trie<G: Grammar>(g: &G, t: &TokenTrie, s: &G::State, policy: &ControlPolicy) -> Mask {
    let mut m = Mask::new(t.n_ids);
    let mut stack: Vec<(u32, G::State)> = Vec::with_capacity(64);
    let mut c = t.first[0];
    while c != NIL {
        stack.push((c, s.clone()));
        c = t.next[c as usize];
    }
    while let Some((node, st)) = stack.pop() {
        let Some(ns) = g.step(&st, t.byte[node as usize]) else { continue };
        let id = t.tok[node as usize];
        if id != NIL {
            m.set(id);
        }
        let mut c = t.first[node as usize];
        while c != NIL {
            stack.push((c, ns.clone()));
            c = t.next[c as usize];
        }
    }
    controls(g, s, policy, &mut m);
    m
}

/// Kısıtlı üretim sürücüsü: durum + maske + kimlik ilerletme.
pub struct Constrained<'a, G: Grammar> {
    pub g: G,
    pub vocab: &'a Vocab,
    pub trie: &'a TokenTrie,
    pub policy: ControlPolicy,
    pub state: G::State,
    pub ended: bool,
}

/// Kısıtlı üretim hatası.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GrammarError {
    /// Kimlik maskede değil (izin verilmeyen içerik ya da kontrol, kabul dışı EOS).
    Rejected(u32),
    /// Belge EOS ile bitti.
    Ended,
    /// Trie başka sözlükten.
    VocabMismatch,
}

impl<'a, G: Grammar> Constrained<'a, G> {
    pub fn new(g: G, vocab: &'a Vocab, trie: &'a TokenTrie, policy: ControlPolicy) -> Result<Self, GrammarError> {
        if trie.vocab_hash != vocab.hash() {
            return Err(GrammarError::VocabMismatch);
        }
        let state = g.start();
        Ok(Constrained { g, vocab, trie, policy, state, ended: false })
    }
    pub fn mask(&self) -> Mask {
        if self.ended {
            return Mask::new(self.vocab.len());
        }
        mask_trie(&self.g, self.trie, &self.state, &self.policy)
    }
    /// Kimliği işler (izinli değilse durum değişmez).
    pub fn advance(&mut self, id: u32) -> Result<(), GrammarError> {
        if self.ended {
            return Err(GrammarError::Ended);
        }
        if id < N_SPECIAL {
            if id == EOS && self.g.accepting(&self.state) {
                self.ended = true;
                return Ok(());
            }
            return if self.policy.allow.contains(&id) && id != EOS { Ok(()) } else { Err(GrammarError::Rejected(id)) };
        }
        match self.g.feed(&self.state, self.vocab.surface(id)) {
            Some(s) => {
                self.state = s;
                Ok(())
            }
            None => Err(GrammarError::Rejected(id)),
        }
    }
    pub fn accepting(&self) -> bool {
        self.g.accepting(&self.state)
    }
}

// ---------------------------------------------------------------------------
// Sonlu değer kümesi
// ---------------------------------------------------------------------------

/// Sonlu bir belge kümesi (alan değerleri): durum, belgelerin trie düğümüdür. Kesin.
#[derive(Clone, Debug)]
pub struct LiteralSet {
    children: Vec<Vec<(u8, u32)>>,
    terminal: Vec<bool>,
}

impl LiteralSet {
    pub fn new<I: IntoIterator<Item = B>, B: AsRef<[u8]>>(docs: I) -> LiteralSet {
        let mut ls = LiteralSet { children: vec![Vec::new()], terminal: vec![false] };
        for d in docs {
            let mut n = 0usize;
            for &b in d.as_ref() {
                n = match ls.children[n].iter().find(|c| c.0 == b) {
                    Some(c) => c.1 as usize,
                    None => {
                        let id = ls.children.len();
                        ls.children.push(Vec::new());
                        ls.terminal.push(false);
                        ls.children[n].push((b, id as u32));
                        id
                    }
                };
            }
            ls.terminal[n] = true;
        }
        ls
    }
}

impl Grammar for LiteralSet {
    type State = u32;
    fn profile(&self) -> String {
        format!("codex-literal-v1/{}", self.terminal.iter().filter(|&&t| t).count())
    }
    fn exact(&self) -> bool {
        true
    }
    fn start(&self) -> u32 {
        0
    }
    fn step(&self, s: &u32, b: u8) -> Option<u32> {
        self.children[*s as usize].iter().find(|c| c.0 == b).map(|c| c.1)
    }
    fn accepting(&self, s: &u32) -> bool {
        self.terminal[*s as usize]
    }
}

// ---------------------------------------------------------------------------
// JSON (RFC 8259 sözdizimi, derinlik bütçeli)
// ---------------------------------------------------------------------------

/// Derinlik sınırlı JSON sözdizimi grameri (`codex-json-v1`). Kesin: derinlik bütçesi içindeki
/// RFC 8259 belgelerini (tek değer, çevresinde boşluk) tam olarak kabul eder; string içi UTF-8
/// ve kaçış dizileri gramer durumuna dahildir. Şema ve değer doğrulaması ayrı yeteneklerdir.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JsonGrammar {
    pub max_depth: u8,
}

impl Default for JsonGrammar {
    fn default() -> Self {
        JsonGrammar { max_depth: 32 }
    }
}

/// JSON lexical alt durumu.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JLex {
    /// Değer bekleniyor (dizi elemanı, nesne değeri, üst düzey).
    Value,
    /// `[` sonrası: değer ya da `]`.
    ArrFirst,
    /// `{` sonrası: anahtar ya da `}`.
    ObjFirst,
    /// `,` sonrası nesnede anahtar.
    Key,
    Colon,
    /// Kapsayıcı içinde değer sonrası: `,` ya da kapanış.
    After,
    /// String: anahtar mı, kaçış durumu (0 yok, 1 `\`, 2..=5 `\u` kalan onaltılık + 1), UTF-8 kalan.
    Str { key: bool, esc: u8, need: u8, lo: u8, hi: u8 },
    /// Sayı alt durumu ([`num`]).
    Num(u8),
    /// `true`/`false`/`null`: hangi (0/1/2) ve konum.
    Lit(u8, u8),
    /// Üst düzey değer tamam.
    Done,
}

mod num {
    pub const MINUS: u8 = 0;
    pub const ZERO: u8 = 1;
    pub const INT: u8 = 2;
    pub const DOT: u8 = 3;
    pub const FRAC: u8 = 4;
    pub const E: u8 = 5;
    pub const ESIGN: u8 = 6;
    pub const EXP: u8 = 7;
    pub fn complete(s: u8) -> bool {
        matches!(s, ZERO | INT | FRAC | EXP)
    }
}

const LITS: [&[u8]; 3] = [b"true", b"false", b"null"];

/// JSON durumu: kapsayıcı yığını bit kümesi (1 = nesne), derinlik, lexical alt durum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JsonState {
    stack: u128,
    depth: u8,
    lex: JLex,
}

impl JsonState {
    fn top_is_obj(&self) -> bool {
        self.depth > 0 && (self.stack >> (self.depth - 1)) & 1 == 1
    }
    fn after_value(mut self) -> JsonState {
        self.lex = if self.depth == 0 { JLex::Done } else { JLex::After };
        self
    }
    pub fn depth(&self) -> u8 {
        self.depth
    }
    pub fn lex(&self) -> JLex {
        self.lex
    }
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

impl JsonGrammar {
    fn open(&self, mut s: JsonState, obj: bool) -> Option<JsonState> {
        if s.depth >= self.max_depth.min(128) {
            return None;
        }
        if obj {
            s.stack |= 1 << s.depth;
        } else {
            s.stack &= !(1u128 << s.depth);
        }
        s.depth += 1;
        s.lex = if obj { JLex::ObjFirst } else { JLex::ArrFirst };
        Some(s)
    }
    fn close(&self, mut s: JsonState, obj: bool) -> Option<JsonState> {
        if s.depth == 0 || s.top_is_obj() != obj {
            return None;
        }
        s.depth -= 1;
        Some(s.after_value())
    }
    fn value_start(&self, s: JsonState, b: u8) -> Option<JsonState> {
        let mut n = s;
        match b {
            b'{' => self.open(s, true),
            b'[' => self.open(s, false),
            b'"' => {
                n.lex = JLex::Str { key: false, esc: 0, need: 0, lo: 0, hi: 0 };
                Some(n)
            }
            b'-' => {
                n.lex = JLex::Num(num::MINUS);
                Some(n)
            }
            b'0' => {
                n.lex = JLex::Num(num::ZERO);
                Some(n)
            }
            b'1'..=b'9' => {
                n.lex = JLex::Num(num::INT);
                Some(n)
            }
            b't' => {
                n.lex = JLex::Lit(0, 1);
                Some(n)
            }
            b'f' => {
                n.lex = JLex::Lit(1, 1);
                Some(n)
            }
            b'n' => {
                n.lex = JLex::Lit(2, 1);
                Some(n)
            }
            _ if is_ws(b) => Some(s),
            _ => None,
        }
    }
}

impl Grammar for JsonGrammar {
    type State = JsonState;
    fn profile(&self) -> String {
        format!("codex-json-v1/d{}", self.max_depth)
    }
    fn exact(&self) -> bool {
        true
    }
    fn start(&self) -> JsonState {
        JsonState { stack: 0, depth: 0, lex: JLex::Value }
    }
    fn step(&self, s: &JsonState, b: u8) -> Option<JsonState> {
        let s = *s;
        let mut n = s;
        match s.lex {
            JLex::Value => self.value_start(s, b),
            JLex::ArrFirst => {
                if b == b']' {
                    self.close(s, false)
                } else {
                    let mut v = s;
                    v.lex = JLex::Value;
                    self.value_start(v, b).map(|mut x| {
                        if x.lex == JLex::Value {
                            x.lex = JLex::ArrFirst; // boşluk
                        }
                        x
                    })
                }
            }
            JLex::ObjFirst | JLex::Key => match b {
                b'"' => {
                    n.lex = JLex::Str { key: true, esc: 0, need: 0, lo: 0, hi: 0 };
                    Some(n)
                }
                b'}' if s.lex == JLex::ObjFirst => self.close(s, true),
                _ if is_ws(b) => Some(s),
                _ => None,
            },
            JLex::Colon => match b {
                b':' => {
                    n.lex = JLex::Value;
                    Some(n)
                }
                _ if is_ws(b) => Some(s),
                _ => None,
            },
            JLex::After => match b {
                b',' => {
                    n.lex = if s.top_is_obj() { JLex::Key } else { JLex::Value };
                    Some(n)
                }
                b']' => self.close(s, false),
                b'}' => self.close(s, true),
                _ if is_ws(b) => Some(s),
                _ => None,
            },
            JLex::Done => is_ws(b).then_some(s),
            JLex::Lit(w, p) => {
                let lit = LITS[w as usize];
                if lit[p as usize] != b {
                    return None;
                }
                if p as usize + 1 == lit.len() {
                    Some(s.after_value())
                } else {
                    n.lex = JLex::Lit(w, p + 1);
                    Some(n)
                }
            }
            JLex::Num(st) => {
                let next = match (st, b) {
                    (num::MINUS, b'0') => Some(num::ZERO),
                    (num::MINUS, b'1'..=b'9') => Some(num::INT),
                    (num::ZERO | num::INT, b'.') => Some(num::DOT),
                    (num::INT, b'0'..=b'9') => Some(num::INT),
                    (num::DOT | num::FRAC, b'0'..=b'9') => Some(num::FRAC),
                    (num::ZERO | num::INT | num::FRAC, b'e' | b'E') => Some(num::E),
                    (num::E, b'+' | b'-') => Some(num::ESIGN),
                    (num::E | num::ESIGN | num::EXP, b'0'..=b'9') => Some(num::EXP),
                    _ => None,
                };
                match next {
                    Some(x) => {
                        n.lex = JLex::Num(x);
                        Some(n)
                    }
                    // sayı bitti: bayt değer sonrası bağlamında yeniden işlenir
                    None if num::complete(st) => self.step(&s.after_value(), b),
                    None => None,
                }
            }
            JLex::Str { key, esc, need, lo, hi } => {
                if need > 0 {
                    if b < lo || b > hi {
                        return None;
                    }
                    n.lex = JLex::Str { key, esc, need: need - 1, lo: 0x80, hi: 0xBF };
                    return Some(n);
                }
                match esc {
                    1 => {
                        n.lex = match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => JLex::Str { key, esc: 0, need: 0, lo: 0, hi: 0 },
                            b'u' => JLex::Str { key, esc: 5, need: 0, lo: 0, hi: 0 },
                            _ => return None,
                        };
                        return Some(n);
                    }
                    2..=5 => {
                        if !b.is_ascii_hexdigit() {
                            return None;
                        }
                        n.lex = JLex::Str { key, esc: if esc == 2 { 0 } else { esc - 1 }, need: 0, lo: 0, hi: 0 };
                        return Some(n);
                    }
                    _ => {}
                }
                let (nd, l, h) = match b {
                    b'"' => {
                        if key {
                            n.lex = JLex::Colon;
                            return Some(n);
                        }
                        return Some(s.after_value());
                    }
                    b'\\' => {
                        n.lex = JLex::Str { key, esc: 1, need: 0, lo: 0, hi: 0 };
                        return Some(n);
                    }
                    0x00..=0x1F => return None,
                    0x20..=0x7F => return Some(s),
                    0xC2..=0xDF => (1, 0x80, 0xBF),
                    0xE0 => (2, 0xA0, 0xBF),
                    0xE1..=0xEC | 0xEE..=0xEF => (2, 0x80, 0xBF),
                    0xED => (2, 0x80, 0x9F),
                    0xF0 => (3, 0x90, 0xBF),
                    0xF1..=0xF3 => (3, 0x80, 0xBF),
                    0xF4 => (3, 0x80, 0x8F),
                    _ => return None,
                };
                n.lex = JLex::Str { key, esc: 0, need: nd, lo: l, hi: h };
                Some(n)
            }
        }
    }
    fn accepting(&self, s: &JsonState) -> bool {
        match s.lex {
            JLex::Done => true,
            JLex::Num(x) => s.depth == 0 && num::complete(x),
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Kod yapısı: parantez + string/yorum + (Python) girinti
// ---------------------------------------------------------------------------

/// Kod ailesi.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CodeFamily {
    /// `//` ve `/* */` yorumları, `'`, `"`, `` ` `` stringleri.
    CLike,
    /// `#` yorumları, `'`/`"` stringleri, girinti kuralı.
    Python,
}

/// Parantez dengesi + string/yorum farkındalığı + Python girinti kuralı (`codex-brackets-v1`).
/// Kesin **değildir** (genel amaçlı dillerde lexer belirsizliği vardır): yapısal öneri sinyali.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeGrammar {
    pub family: CodeFamily,
    pub max_depth: u8,
}

/// Mod.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CMode {
    Code,
    /// String: kapatan tırnak, kaçış bekleniyor.
    Str(u8, bool),
    Line,
    /// Blok yorum; önceki bayt `*`.
    Block(bool),
    /// `/` görüldü (yorum mu bölme mi).
    Slash,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CodeState {
    /// 2 bit/düzey: 1 `(`, 2 `[`, 3 `{`.
    stack: u128,
    depth: u8,
    mode: CMode,
    /// Python: girinti yığını (sütun genişlikleri), satır başı genişliği, satır başında mı,
    /// önceki mantıksal satır `:` ile mi bitti.
    ind: [u8; 16],
    nind: u8,
    col: u8,
    bol: bool,
    colon: bool,
}

impl CodeState {
    pub fn depth(&self) -> u8 {
        self.depth
    }
}

impl CodeGrammar {
    pub fn new(family: CodeFamily) -> CodeGrammar {
        CodeGrammar { family, max_depth: 48 }
    }
    fn code_byte(&self, mut s: CodeState, b: u8) -> Option<CodeState> {
        let py = self.family == CodeFamily::Python;
        // Python girinti: satır başında boşluk say; ilk anlamlı baytta karar ver
        if py && s.bol && s.depth == 0 {
            match b {
                b' ' => {
                    s.col = s.col.checked_add(1)?;
                    return Some(s);
                }
                b'\t' => {
                    s.col = (s.col / 8 + 1).checked_mul(8)?;
                    return Some(s);
                }
                b'\n' | b'\r' => {
                    s.col = 0;
                    return Some(s); // boş satır girintiyi etkilemez
                }
                b'#' => {
                    s.mode = CMode::Line;
                    return Some(s); // yorum satırı girintiyi etkilemez
                }
                _ => {
                    let top = if s.nind == 0 { 0 } else { s.ind[s.nind as usize - 1] };
                    if s.col > top {
                        if !s.colon || s.nind as usize >= s.ind.len() {
                            return None; // beklenmeyen girinti
                        }
                        s.ind[s.nind as usize] = s.col;
                        s.nind += 1;
                    } else if s.colon && s.col <= top {
                        return None; // `:` sonrası girinti bekleniyordu
                    } else {
                        while s.nind > 0 && s.ind[s.nind as usize - 1] > s.col {
                            s.nind -= 1;
                        }
                        let t = if s.nind == 0 { 0 } else { s.ind[s.nind as usize - 1] };
                        if t != s.col {
                            return None; // girinti hiçbir düzeye eşit değil
                        }
                    }
                    s.bol = false;
                    s.colon = false;
                }
            }
        }
        match b {
            b'(' | b'[' | b'{' => {
                if s.depth >= self.max_depth.min(64) {
                    return None;
                }
                let code = match b {
                    b'(' => 1u128,
                    b'[' => 2,
                    _ => 3,
                };
                s.stack = (s.stack & !(3u128 << (2 * s.depth))) | (code << (2 * s.depth));
                s.depth += 1;
            }
            b')' | b']' | b'}' => {
                let want = match b {
                    b')' => 1u128,
                    b']' => 2,
                    _ => 3,
                };
                if s.depth == 0 || (s.stack >> (2 * (s.depth - 1))) & 3 != want {
                    return None;
                }
                s.depth -= 1;
            }
            b'"' | b'\'' => s.mode = CMode::Str(b, false),
            b'`' if !py => s.mode = CMode::Str(b, false),
            b'#' if py => s.mode = CMode::Line,
            b'/' if !py => s.mode = CMode::Slash,
            b'\n' => {
                if py && s.depth == 0 {
                    s.bol = true;
                    s.col = 0;
                }
                return Some(s);
            }
            _ => {}
        }
        if py && s.depth == 0 && !matches!(b, b' ' | b'\t' | b'\r') && s.mode == CMode::Code {
            s.colon = b == b':';
        }
        Some(s)
    }
}

impl Grammar for CodeGrammar {
    type State = CodeState;
    fn profile(&self) -> String {
        format!("codex-brackets-v1/{:?}/d{}", self.family, self.max_depth)
    }
    fn exact(&self) -> bool {
        false
    }
    fn start(&self) -> CodeState {
        CodeState { stack: 0, depth: 0, mode: CMode::Code, ind: [0; 16], nind: 0, col: 0, bol: true, colon: false }
    }
    fn step(&self, s: &CodeState, b: u8) -> Option<CodeState> {
        let mut s = *s;
        match s.mode {
            CMode::Code => self.code_byte(s, b),
            CMode::Slash => {
                s.mode = CMode::Code;
                match b {
                    b'/' => {
                        s.mode = CMode::Line;
                        Some(s)
                    }
                    b'*' => {
                        s.mode = CMode::Block(false);
                        Some(s)
                    }
                    _ => self.code_byte(s, b),
                }
            }
            CMode::Str(q, esc) => {
                s.mode = if esc {
                    CMode::Str(q, false)
                } else if b == b'\\' {
                    CMode::Str(q, true)
                } else if b == q {
                    CMode::Code
                } else if b == b'\n' && q != b'`' && self.family == CodeFamily::CLike {
                    return None; // C ailesinde tek satırlık string satır sonunda kapanmalı (Python: `"""` çiftleri)
                } else {
                    CMode::Str(q, false)
                };
                if s.mode == CMode::Code && self.family == CodeFamily::Python && s.depth == 0 {
                    s.colon = false;
                }
                Some(s)
            }
            CMode::Line => {
                if b == b'\n' {
                    s.mode = CMode::Code;
                    return self.code_byte(s, b);
                }
                Some(s)
            }
            CMode::Block(star) => {
                s.mode = if star && b == b'/' { CMode::Code } else { CMode::Block(b == b'*') };
                Some(s)
            }
        }
    }
    fn accepting(&self, s: &CodeState) -> bool {
        s.depth == 0 && matches!(s.mode, CMode::Code | CMode::Line | CMode::Slash) && !(self.family == CodeFamily::Python && s.colon && !s.bol)
    }
}

// ---------------------------------------------------------------------------
// Matematik / LaTeX yapısı: parantez + `$`/`$$`/`\(`/`\[` dengesi + `%` yorumu
// ---------------------------------------------------------------------------

/// LaTeX / matematik sözdizimi öneri grameri (`codex-math-v1`).
///
/// Dengeli `()`, `[]`, `{}`, `\{…\}`, satır içi `$…$` / `\(…\)`, blok `$$…$$` / `\[…\]`
/// bölgelerini, `%` satır yorumlarını ve `\$` / `\%` / `\\` kaçışlarını izler; türev
/// işareti `'` asla string açmaz ve belge sonunda açık kalan `\` veya ayraç reddedilir.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MathGrammar {
    pub max_depth: u8,
}

impl Default for MathGrammar {
    fn default() -> Self {
        MathGrammar { max_depth: 48 }
    }
}

/// Matematik grameri alt modu.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MMode {
    Normal,
    /// `\` görüldü: sonraki bayt komut veya kaçış.
    Backslash,
    /// Math dışındayken `$` görüldü: ikinci `$` ise `$$`, değilse tek `$` ile satır içi.
    OpenDollar,
    /// `$$` içindeyken ilk `$` görüldü: ikinci `$` ile kapanır.
    CloseDollar,
    /// `% … \n` LaTeX satır yorumu.
    Comment,
}

/// Matematik grameri durumu (24 bayt, kopyalanabilir).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MathState {
    /// 2 bit/düzey: 1 `(`, 2 `[`, 3 `{`.
    stack: u128,
    depth: u8,
    /// 0 = yok, 1 = `$`, 2 = `$$`, 3 = `\(`, 4 = `\[`.
    math: u8,
    mode: MMode,
}

impl MathState {
    pub fn depth(&self) -> u8 {
        self.depth
    }
    pub fn math_region(&self) -> u8 {
        self.math
    }
}

impl MathGrammar {
    fn push(&self, mut s: MathState, code: u128) -> Option<MathState> {
        if s.depth >= self.max_depth.min(64) {
            return None;
        }
        s.stack = (s.stack & !(3u128 << (2 * s.depth))) | (code << (2 * s.depth));
        s.depth += 1;
        Some(s)
    }
    fn pop(&self, mut s: MathState, want: u128) -> Option<MathState> {
        if s.depth == 0 || (s.stack >> (2 * (s.depth - 1))) & 3 != want {
            return None;
        }
        s.depth -= 1;
        Some(s)
    }
    fn normal_byte(&self, mut s: MathState, b: u8) -> Option<MathState> {
        match b {
            b'\\' => {
                s.mode = MMode::Backslash;
                Some(s)
            }
            b'%' => {
                s.mode = MMode::Comment;
                Some(s)
            }
            b'(' => self.push(s, 1),
            b'[' => self.push(s, 2),
            b'{' => self.push(s, 3),
            b')' => self.pop(s, 1),
            b']' => self.pop(s, 2),
            b'}' => self.pop(s, 3),
            b'$' => match s.math {
                0 => {
                    s.mode = MMode::OpenDollar;
                    Some(s)
                }
                1 => {
                    if s.depth != 0 {
                        return None;
                    }
                    s.math = 0;
                    Some(s)
                }
                2 => {
                    if s.depth != 0 {
                        return None;
                    }
                    s.mode = MMode::CloseDollar;
                    Some(s)
                }
                // `\(` veya `\[` içindeyken çıplak `$` açılmaz
                _ => None,
            },
            _ => Some(s),
        }
    }
}

impl Grammar for MathGrammar {
    type State = MathState;
    fn profile(&self) -> String {
        format!("codex-math-v1/d{}", self.max_depth)
    }
    fn exact(&self) -> bool {
        false
    }
    fn start(&self) -> MathState {
        MathState { stack: 0, depth: 0, math: 0, mode: MMode::Normal }
    }
    fn step(&self, s: &MathState, b: u8) -> Option<MathState> {
        let mut s = *s;
        match s.mode {
            MMode::Normal => self.normal_byte(s, b),
            MMode::Comment => {
                if b == b'\n' {
                    s.mode = MMode::Normal;
                }
                Some(s)
            }
            MMode::OpenDollar => {
                s.mode = MMode::Normal;
                if b == b'$' {
                    s.math = 2;
                    Some(s)
                } else {
                    s.math = 1;
                    self.normal_byte(s, b)
                }
            }
            MMode::CloseDollar => {
                if b == b'$' {
                    s.mode = MMode::Normal;
                    s.math = 0;
                    Some(s)
                } else {
                    None
                }
            }
            MMode::Backslash => {
                s.mode = MMode::Normal;
                match b {
                    b'{' => self.push(s, 3),
                    b'}' => self.pop(s, 3),
                    b'(' => {
                        if s.math != 0 {
                            return None;
                        }
                        s.math = 3;
                        self.push(s, 1)
                    }
                    b')' => {
                        if s.math != 3 {
                            return None;
                        }
                        let mut n = self.pop(s, 1)?;
                        if n.depth == 0 {
                            n.math = 0;
                            Some(n)
                        } else {
                            None
                        }
                    }
                    b'[' => {
                        if s.math != 0 {
                            return None;
                        }
                        s.math = 4;
                        self.push(s, 2)
                    }
                    b']' => {
                        if s.math != 4 {
                            return None;
                        }
                        let mut n = self.pop(s, 2)?;
                        if n.depth == 0 {
                            n.math = 0;
                            Some(n)
                        } else {
                            None
                        }
                    }
                    // `\n` veya `\r` kaçış olarak kabul edilmez, diğer tüm tek baytlar (`\\`, `\%`, `\$`, harf …) geçerli
                    b'\n' | b'\r' => None,
                    _ => Some(s),
                }
            }
        }
    }
    fn accepting(&self, s: &MathState) -> bool {
        s.depth == 0 && s.math == 0 && matches!(s.mode, MMode::Normal | MMode::Comment)
    }
}
