//! Dil paketleri: sözleşme, derlenmiş tablolar ve dil tespiti.
//!
//! Bir paket; dil kimliği, kural sürümü, anahtar sözcükler, operatörler, yorum/alıntı
//! biçimleri, string önekleri, ayraçlar ve ailesine özgü davranış bayraklarını bildirir.
//! Paket derleyicisi ([`compiled`]) operatör trie'ını, anahtar sözcük/önek kümelerini
//! kurar ve şu denetimleri yapar: operatör uzunluğu ≤ [`MAX_OP`], yinelenen operatör yok,
//! yorum açıcıları operatör kümesiyle çakışmıyor, anahtar sözcük ≤ [`KW_BUF`] bayt.
//!
//! Bütçeler (her akış için sabit, N'den bağımsız):
//! * mod/ayraç yığını: [`crate::lexer::MAX_STACK`] = 64 düzey,
//! * ileri bakış kuyruğu: [`crate::lexer::MAX_LA`] bayt,
//! * heredoc kuyruğu: 4 ayırıcı × 64 bayt, SQL dollar etiketi: 63 bayt,
//! * C++ raw ayırıcı: 16 bayt, URL/Path birimi: `max_url_bytes` (varsayılan 2048).

mod packs;

use crate::hash::Digest;
use crate::registry::{sub, Status};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub use packs::PACKS;

/// En uzun operatör/yorum açıcı.
pub const MAX_OP: usize = 4;
/// Anahtar sözcük denetimi için saklanan önek uzunluğu.
pub const KW_BUF: usize = 16;
/// Lexer kural sürümü (davranış değişince artırılır; pack hash'ine girer).
pub const LEXER_RULES: &str = "codex-lex-r1";

/// Dil kimliği (`core.lang` değeri ile aynı sayı).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[repr(u8)]
pub enum Lang {
    #[default]
    Generic = 0,
    Python = 1,
    Rust = 2,
    C = 3,
    Cpp = 4,
    JavaScript = 5,
    TypeScript = 6,
    Json = 7,
    Sql = 8,
    Bash = 9,
    Math = 10,
    PowerShell = 11,
    Batch = 12,
    Go = 13,
    Java = 14,
    CSharp = 15,
    Dockerfile = 16,
    Yaml = 17,
    Toml = 18,
    Html = 19,
    Css = 20,
    Markdown = 21,
}

pub const ALL_LANGS: [Lang; 22] = [
    Lang::Generic,
    Lang::Python,
    Lang::Rust,
    Lang::C,
    Lang::Cpp,
    Lang::JavaScript,
    Lang::TypeScript,
    Lang::Json,
    Lang::Sql,
    Lang::Bash,
    Lang::Math,
    Lang::PowerShell,
    Lang::Batch,
    Lang::Go,
    Lang::Java,
    Lang::CSharp,
    Lang::Dockerfile,
    Lang::Yaml,
    Lang::Toml,
    Lang::Html,
    Lang::Css,
    Lang::Markdown,
];

impl Lang {
    pub fn from_u8(v: u8) -> Option<Lang> {
        ALL_LANGS.get(v as usize).copied()
    }
    pub fn name(self) -> &'static str {
        crate::registry::LANG_VALUES[self as usize]
    }
    /// Ad ya da kısaltmadan dil (büyük/küçük harf duyarsız).
    pub fn from_name(s: &str) -> Option<Lang> {
        let s = s.trim().to_ascii_lowercase();
        Some(match s.as_str() {
            "generic" | "text" | "plain" | "txt" | "none" | "auto" => Lang::Generic,
            "python" | "py" | "python3" => Lang::Python,
            "rust" | "rs" => Lang::Rust,
            "c" => Lang::C,
            "cpp" | "c++" | "cxx" | "cc" => Lang::Cpp,
            "javascript" | "js" | "node" | "jsx" | "mjs" => Lang::JavaScript,
            "typescript" | "ts" | "tsx" => Lang::TypeScript,
            "json" => Lang::Json,
            "sql" | "postgres" | "postgresql" | "pgsql" => Lang::Sql,
            "bash" | "sh" | "shell" | "zsh" => Lang::Bash,
            "math" | "latex" | "tex" | "katex" | "ams" | "amslatex" => Lang::Math,
            "powershell" | "pwsh" | "ps1" | "ps" | "psh" => Lang::PowerShell,
            "batch" | "bat" | "cmd" | "dos" | "winbatch" => Lang::Batch,
            "go" | "golang" => Lang::Go,
            "java" => Lang::Java,
            "csharp" | "cs" | "c#" | "dotnet" => Lang::CSharp,
            "dockerfile" | "docker" | "containerfile" => Lang::Dockerfile,
            "yaml" | "yml" => Lang::Yaml,
            "toml" => Lang::Toml,
            "html" | "htm" | "xhtml" | "xml" | "svg" => Lang::Html,
            "css" | "scss" | "sass" | "less" => Lang::Css,
            "markdown" | "md" | "mdx" => Lang::Markdown,
            _ => return None,
        })
    }
    /// Dosya uzantısından dil ve kanıt durumu. `.h` C/C++ aday kümesi olduğu için `Ambiguous`.
    pub fn from_extension(ext: &str) -> Option<(Lang, Status)> {
        let e = ext.trim_start_matches('.').to_ascii_lowercase();
        Some(match e.as_str() {
            "py" | "pyi" | "pyw" => (Lang::Python, Status::Known),
            "rs" => (Lang::Rust, Status::Known),
            "c" => (Lang::C, Status::Known),
            "h" => (Lang::C, Status::Ambiguous),
            "cc" | "cpp" | "cxx" | "c++" | "hpp" | "hh" | "hxx" | "h++" | "ipp" | "tpp" | "inl" => (Lang::Cpp, Status::Known),
            "js" | "mjs" | "cjs" | "jsx" => (Lang::JavaScript, Status::Known),
            "ts" | "mts" | "cts" | "tsx" => (Lang::TypeScript, Status::Known),
            "json" | "jsonc" | "geojson" | "ipynb" => (Lang::Json, Status::Known),
            "sql" | "pgsql" | "psql" => (Lang::Sql, Status::Known),
            "sh" | "bash" | "zsh" | "ksh" => (Lang::Bash, Status::Known),
            "tex" | "latex" | "ltx" | "sty" | "cls" | "math" | "bib" => (Lang::Math, Status::Known),
            "ps1" | "psm1" | "psd1" => (Lang::PowerShell, Status::Known),
            "bat" | "cmd" => (Lang::Batch, Status::Known),
            "go" => (Lang::Go, Status::Known),
            "java" => (Lang::Java, Status::Known),
            "cs" | "csx" => (Lang::CSharp, Status::Known),
            "dockerfile" => (Lang::Dockerfile, Status::Known),
            "yaml" | "yml" => (Lang::Yaml, Status::Known),
            "toml" => (Lang::Toml, Status::Known),
            "html" | "htm" | "xhtml" | "xml" | "svg" => (Lang::Html, Status::Known),
            "css" | "scss" | "less" => (Lang::Css, Status::Known),
            "md" | "mdx" | "markdown" => (Lang::Markdown, Status::Known),
            _ => return None,
        })
    }
    /// Yoldan (uzantı ya da bilinen dosya adı) dil.
    pub fn from_path(path: &str) -> Option<(Lang, Status)> {
        let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
        match name {
            ".bashrc" | ".bash_profile" | ".profile" | ".zshrc" | "PKGBUILD" | "configure" => return Some((Lang::Bash, Status::Known)),
            "Dockerfile" | "Containerfile" => return Some((Lang::Dockerfile, Status::Known)),
            _ if name.starts_with("Dockerfile.") || name.starts_with("Containerfile.") => {
                return Some((Lang::Dockerfile, Status::Known));
            }
            _ => {}
        }
        let ext = name.rsplit_once('.').map(|(_, e)| e)?;
        Lang::from_extension(ext)
    }
    /// Shebang satırından yorumlayıcı (`#!/usr/bin/env python3`, `#!/bin/bash`).
    pub fn from_shebang(line: &[u8]) -> Option<Lang> {
        let s = std::str::from_utf8(line).ok()?;
        let s = s.strip_prefix("#!")?.trim();
        let mut parts = s.split_whitespace();
        let mut prog = parts.next()?.rsplit('/').next()?;
        if prog == "env" {
            prog = parts.find(|p| !p.starts_with('-'))?;
        }
        let prog = prog.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
        Some(match prog {
            "python" | "pypy" => Lang::Python,
            "bash" | "sh" | "zsh" | "ksh" | "dash" => Lang::Bash,
            "pwsh" | "powershell" => Lang::PowerShell,
            "node" | "nodejs" | "deno" | "bun" => Lang::JavaScript,
            "ts-node" | "tsx" => Lang::TypeScript,
            _ => return None,
        })
    }
}

/// Paket ailesi: lexer'ın aileye özgü davranışlarını seçer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Family {
    Generic,
    Python,
    Rust,
    C,
    Cpp,
    Js,
    Json,
    Sql,
    Bash,
    Math,
    PowerShell,
    Batch,
    Go,
    Java,
    CSharp,
    Dockerfile,
    Yaml,
    Toml,
    Markup,
    Css,
    Markdown,
}

/// Dil paketi bildirimi.
pub struct Pack {
    pub lang: Lang,
    pub family: Family,
    pub name: &'static str,
    /// Paket kural sürümü.
    pub version: &'static str,
    /// Dayandığı dil/lehçe başvurusu.
    pub spec: &'static str,
    pub keywords: &'static [&'static str],
    /// Bağlamsal anahtar sözcükler (kapanışta `Ambiguous`).
    pub soft_keywords: &'static [&'static str],
    /// Sabit değerler (`true`, `None` …): tür keyword, alt tür literal.
    pub literals: &'static [&'static str],
    /// Ardından gelen adı bildirim adı yapan anahtar sözcükler.
    pub decl_keywords: &'static [&'static str],
    pub keywords_case_insensitive: bool,
    /// Bütün operatörler (en uzun eşleşme). Yorum açıcıları ayrı listelerde.
    pub operators: &'static [&'static str],
    pub line_comments: &'static [&'static str],
    pub doc_line_comments: &'static [&'static str],
    /// `/* … */` blok yorumu var mı?
    pub block_comments: bool,
    pub doc_block_comments: &'static [&'static str],
    pub nested_block_comments: bool,
    /// Ayraç/ayırıcı baytları (ayraç koşusu parçaları).
    pub delimiters: &'static [u8],
    /// Kod modunda string başlatan tırnaklar.
    pub quotes: &'static [u8],
    /// Tırnaktan hemen önce gelebilen string önekleri.
    pub string_prefixes: &'static [&'static str],
    /// Tanımlayıcıda `$` geçerli mi (JS)?
    pub dollar_ident: bool,
    /// Girinti yapısal mı (Python offside kuralı)?
    pub offside: bool,
}

/// Operatör trie sonucu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    Op,
    LineComment,
    DocLineComment,
    BlockOpen,
    DocBlockOpen,
}

#[derive(Clone, Copy, Debug)]
pub struct OpTerm {
    pub kind: OpKind,
    pub sub: u8,
    pub len: u8,
}

#[derive(Default)]
struct OpNode {
    next: Vec<(u8, u32)>,
    term: Option<OpTerm>,
}

/// Operatör + yorum açıcı trie'ı (en uzun eşleşme).
pub struct OpTrie {
    nodes: Vec<OpNode>,
    /// İlk bayt hızlı süzgeci.
    first: [bool; 256],
}

impl OpTrie {
    fn build(entries: &[(&str, OpKind)]) -> OpTrie {
        let mut t = OpTrie { nodes: vec![OpNode::default()], first: [false; 256] };
        for &(s, kind) in entries {
            let b = s.as_bytes();
            assert!(!b.is_empty() && b.len() <= MAX_OP, "operatör uzunluğu 1..={MAX_OP}: {s:?}");
            t.first[b[0] as usize] = true;
            let mut n = 0u32;
            for &c in b {
                let found = t.nodes[n as usize].next.iter().find(|(x, _)| *x == c).map(|(_, i)| *i);
                n = match found {
                    Some(i) => i,
                    None => {
                        t.nodes.push(OpNode::default());
                        let i = (t.nodes.len() - 1) as u32;
                        t.nodes[n as usize].next.push((c, i));
                        i
                    }
                };
            }
            let node = &mut t.nodes[n as usize];
            if let Some(prev) = node.term {
                assert!(prev.kind == kind, "çakışan operatör tanımı: {s:?}");
            }
            node.term = Some(OpTerm { kind, sub: op_class(s, kind), len: b.len() as u8 });
        }
        t
    }
    #[inline]
    pub fn starts(&self, b: u8) -> bool {
        self.first[b as usize]
    }
    /// `bytes` öneklerinden en uzun terim (uzunluğu ve terimi) + daha uzun eşleşme hâlâ mümkün mü.
    pub fn longest(&self, bytes: &[u8]) -> (Option<OpTerm>, bool) {
        let mut n = 0usize;
        let mut best = None;
        for &c in bytes {
            match self.nodes[n].next.iter().find(|(x, _)| *x == c) {
                Some(&(_, i)) => {
                    n = i as usize;
                    if let Some(t) = self.nodes[n].term {
                        best = Some(t);
                    }
                }
                None => return (best, false),
            }
        }
        (best, !self.nodes[n].next.is_empty())
    }
}

/// Operatör sınıfı (`code.lex_subkind`).
pub fn op_class(s: &str, kind: OpKind) -> u8 {
    match kind {
        OpKind::LineComment | OpKind::BlockOpen => return sub::LINE,
        OpKind::DocLineComment | OpKind::DocBlockOpen => return sub::DOC,
        OpKind::Op => {}
    }
    match s {
        "==" | "!=" | "<" | ">" | "<=" | ">=" | "===" | "!==" | "<=>" | "<>" => sub::COMPARE,
        "&&" | "||" | "!" | "??" | "!~" | "~*" | "!~*" => sub::LOGICAL,
        "&" | "|" | "^" | "~" | "<<" | ">>" | ">>>" => sub::BITWISE,
        "+" | "-" | "*" | "/" | "%" | "**" | "//" | "++" | "--" | "@" => sub::ARITH,
        "." | "::" | "?." | "->*" | ".*" => sub::ACCESS,
        "=>" | "->" | "->>" | "<-" => sub::ARROW,
        ".." | "..=" | "..." => sub::RANGE,
        "=" | ":=" | "=:" => sub::ASSIGN,
        "2>" | "2>>" | "2>&1" | "*>&1" | "1>&2" | ">&1" => sub::REDIRECT,
        _ if s.len() >= 2 && s.ends_with('=') && !s.ends_with("==") => sub::ASSIGN,
        _ => sub::OTHER_OP,
    }
}

/// Derlenmiş paket (süreç başına bir kez kurulur, iş parçacıkları arasında paylaşılır).
pub struct Compiled {
    pub pack: &'static Pack,
    pub ops: OpTrie,
    /// Anahtar sözcük/literal/yumuşak/bildirim sözcükleri → `W_*` bit kümesi (tek arama).
    words: FxHashMap<&'static [u8], u8>,
    /// Hızlı ret süzgeci: `words` anahtarlarının (uzunluk, ilk bayt) bit eşlemi.
    wfilter: LenFirst,
    /// Anahtar sözcük ve string öneklerinin bütün önekleri (Pending kararı için).
    prefixes: FxHashSet<Vec<u8>>,
    pfilter: LenFirst,
    str_prefix: FxHashSet<Vec<u8>>,
    pub delim: [bool; 256],
    pub quote: [bool; 256],
    pub hash: String,
}

/// Tanımlayıcı sınıflandırması.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordClass {
    Ident,
    Keyword,
    Soft,
    Literal,
}

/// `Compiled::word_bits` bitleri.
pub const W_LIT: u8 = 1;
pub const W_KW: u8 = 2;
pub const W_SOFT: u8 = 4;
pub const W_DECL: u8 = 8;

impl WordClass {
    /// Öncelik: literal > anahtar sözcük > yumuşak anahtar sözcük > tanımlayıcı.
    #[inline]
    pub fn from_bits(b: u8) -> WordClass {
        if b & W_LIT != 0 {
            WordClass::Literal
        } else if b & W_KW != 0 {
            WordClass::Keyword
        } else if b & W_SOFT != 0 {
            WordClass::Soft
        } else {
            WordClass::Ident
        }
    }
}

/// (uzunluk ≤ `KW_BUF`, ilk bayt) bit eşlemi: kesin ret, olası kabul.
#[derive(Clone, Default)]
pub struct LenFirst([[u64; 4]; KW_BUF + 1]);

impl LenFirst {
    fn add(&mut self, w: &[u8]) {
        let b = w[0] as usize;
        self.0[w.len()][b >> 6] |= 1 << (b & 63);
    }
    #[inline]
    pub fn has(&self, w: &[u8]) -> bool {
        let b = w[0] as usize;
        self.0[w.len()][b >> 6] & (1 << (b & 63)) != 0
    }
}

impl Compiled {
    fn norm<'a>(&self, w: &'a [u8], buf: &'a mut [u8; KW_BUF]) -> &'a [u8] {
        if self.pack.keywords_case_insensitive && w.len() <= KW_BUF {
            for (i, &c) in w.iter().enumerate() {
                buf[i] = c.to_ascii_lowercase();
            }
            &buf[..w.len()]
        } else {
            w
        }
    }
    /// Sözcüğün `W_*` bitleri (0 = sıradan tanımlayıcı). Çoğu tanımlayıcı karma
    /// hesaplanmadan (uzunluk, ilk bayt) süzgecinde elenir.
    #[inline]
    pub fn word_bits(&self, w: &[u8]) -> u8 {
        if w.is_empty() || w.len() > KW_BUF {
            return 0;
        }
        let mut b = [0u8; KW_BUF];
        let w = self.norm(w, &mut b);
        if !self.wfilter.has(w) {
            return 0;
        }
        self.words.get(w).copied().unwrap_or(0)
    }
    /// Tamamlanmış bir tanımlayıcının sınıfı.
    #[inline]
    pub fn classify(&self, w: &[u8]) -> WordClass {
        WordClass::from_bits(self.word_bits(w))
    }
    /// Açık tanımlayıcı bir anahtar sözcüğe/önek kümesine dönüşebilir mi?
    pub fn may_change(&self, w: &[u8]) -> bool {
        if w.is_empty() || w.len() > KW_BUF {
            return false;
        }
        let mut b = [0u8; KW_BUF];
        let w = self.norm(w, &mut b);
        self.pfilter.has(w) && self.prefixes.contains(w)
    }
    #[inline]
    pub fn is_decl(&self, w: &[u8]) -> bool {
        self.word_bits(w) & W_DECL != 0
    }
    pub fn is_string_prefix(&self, w: &[u8]) -> bool {
        w.len() <= 3 && self.str_prefix.contains(w)
    }
}

fn compile(pack: &'static Pack) -> Compiled {
    let mut entries: Vec<(&str, OpKind)> = pack.operators.iter().map(|s| (*s, OpKind::Op)).collect();
    for s in pack.line_comments {
        entries.push((s, OpKind::LineComment));
    }
    for s in pack.doc_line_comments {
        entries.push((s, OpKind::DocLineComment));
    }
    if pack.block_comments {
        entries.push(("/*", OpKind::BlockOpen));
    }
    if pack.family == Family::PowerShell {
        entries.push(("<#", OpKind::BlockOpen));
    }
    if pack.family == Family::Markup {
        entries.push(("<!--", OpKind::BlockOpen));
    }
    for s in pack.doc_block_comments {
        entries.push((s, OpKind::DocBlockOpen));
    }
    // Paket denetimi: yinelenen operatör ve yorum/operatör çakışması.
    let mut seen = FxHashSet::default();
    for (s, _) in &entries {
        assert!(seen.insert(*s), "{}: yinelenen operatör {s:?}", pack.name);
    }
    let ops = OpTrie::build(&entries);
    let mut words: FxHashMap<&'static [u8], u8> = FxHashMap::default();
    let mut wfilter = LenFirst::default();
    for (list, bit) in [(pack.literals, W_LIT), (pack.keywords, W_KW), (pack.soft_keywords, W_SOFT), (pack.decl_keywords, W_DECL)] {
        for s in list {
            assert!(!s.is_empty() && s.len() <= KW_BUF, "{}: anahtar sözcük uzunluğu {s:?}", pack.name);
            *words.entry(s.as_bytes()).or_insert(0) |= bit;
            wfilter.add(s.as_bytes());
        }
    }
    let mut prefixes = FxHashSet::default();
    let mut pfilter = LenFirst::default();
    for w in pack.keywords.iter().chain(pack.soft_keywords).chain(pack.literals).chain(pack.string_prefixes) {
        let b = w.as_bytes();
        for i in 1..=b.len() {
            if i <= KW_BUF {
                pfilter.add(&b[..i]);
            }
            prefixes.insert(b[..i].to_vec());
        }
    }
    let str_prefix = pack.string_prefixes.iter().map(|s| s.as_bytes().to_vec()).collect();
    let mut delim = [false; 256];
    for &d in pack.delimiters {
        delim[d as usize] = true;
    }
    let mut quote = [false; 256];
    for &q in pack.quotes {
        quote[q as usize] = true;
    }
    let hash = pack_hash(pack);
    Compiled { pack, ops, words, wfilter, prefixes, pfilter, str_prefix, delim, quote, hash }
}

fn pack_hash(p: &Pack) -> String {
    let mut d = Digest::new();
    d.str("codex-pack").str(LEXER_RULES).u64(p.lang as u64).str(p.name).str(p.version);
    let lists: [&[&str]; 9] =
        [p.keywords, p.soft_keywords, p.literals, p.decl_keywords, p.operators, p.line_comments, p.doc_line_comments, p.doc_block_comments, p.string_prefixes];
    for l in lists {
        d.u64(l.len() as u64);
        for s in l {
            d.str(s);
        }
    }
    d.bytes(p.delimiters).bytes(p.quotes);
    d.u64(p.block_comments as u64).u64(p.nested_block_comments as u64).u64(p.keywords_case_insensitive as u64);
    d.u64(p.dollar_ident as u64).u64(p.offside as u64);
    d.finish_hex()
}

static COMPILED: [OnceLock<Compiled>; 22] = [const { OnceLock::new() }; 22];

/// Derlenmiş paket (ilk kullanımda kurulur).
pub fn compiled(lang: Lang) -> &'static Compiled {
    COMPILED[lang as usize].get_or_init(|| compile(PACKS[lang as usize]))
}

/// Bütün paketlerin birleşik özeti (sözlük manifesti ve plan özeti için).
pub fn packs_hash() -> String {
    let mut d = Digest::new();
    d.str("codex-packs");
    for l in ALL_LANGS {
        d.str(&compiled(l).hash);
    }
    d.finish_hex()
}

/// Bütün paketlerdeki korumalı operatör/yorum açıcı yüzeyleri (sözlük atomları).
pub fn all_protected_surfaces() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    for p in PACKS.iter() {
        v.extend(p.operators.iter().copied());
        v.extend(p.line_comments.iter().copied());
        v.extend(p.doc_line_comments.iter().copied());
        if p.block_comments {
            v.push("/*");
            v.push("*/");
        }
        if p.family == Family::PowerShell {
            v.push("<#");
            v.push("#>");
        }
        if p.family == Family::Markup {
            v.push("<!--");
            v.push("-->");
        }
        v.extend(p.doc_block_comments.iter().copied());
    }
    v.sort_unstable();
    v.dedup();
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packs_compile_and_detect() {
        for l in ALL_LANGS {
            let c = compiled(l);
            assert_eq!(c.pack.lang, l, "paket sırası dil kimliğiyle aynı olmalı");
        }
        let rs = compiled(Lang::Rust);
        assert_eq!(rs.ops.longest(b">>=").0.unwrap().len, 3);
        assert_eq!(rs.ops.longest(b"..").0.unwrap().len, 2);
        let (t, more) = rs.ops.longest(b".");
        assert_eq!(t.unwrap().len, 1);
        assert!(more);
        let js = compiled(Lang::JavaScript);
        assert_eq!(js.ops.longest(b"??=").0.unwrap().len, 3);
        assert_eq!(js.ops.longest(b"//").0.unwrap().kind, OpKind::LineComment);
        let cpp = compiled(Lang::Cpp);
        assert_eq!(cpp.ops.longest(b"::").0.unwrap().len, 2);
        assert_eq!(rs.classify(b"fn"), WordClass::Keyword);
        assert_eq!(rs.classify(b"format"), WordClass::Ident);
        assert!(rs.may_change(b"fo"));
        assert!(!rs.may_change(b"format"));
        let sql = compiled(Lang::Sql);
        assert_eq!(sql.classify(b"SeLeCt"), WordClass::Keyword);
        assert_eq!(Lang::from_extension("h"), Some((Lang::C, Status::Ambiguous)));
        assert_eq!(Lang::from_shebang(b"#!/usr/bin/env python3"), Some(Lang::Python));
        assert_eq!(Lang::from_shebang(b"#!/bin/bash -e"), Some(Lang::Bash));
        assert_eq!(Lang::from_path("src/main.rs"), Some((Lang::Rust, Status::Known)));
        assert_ne!(packs_hash(), "");
    }
}
