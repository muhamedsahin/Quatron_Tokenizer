//! Nedensel kanal kayıt defteri (`core.*` ve `code.*` ad alanları).
//!
//! # Sözleşme
//!
//! * Durum kodları KöktenV2 ile ortaktır: [`Status::Known`]=0, [`Status::Ambiguous`]=1,
//!   [`Status::Unknown`]=2, [`Status::Inapplicable`]=3, [`Status::Pending`]=4.
//!   Değer ve durum ayrı alanlardır; `Pending` ile `Unknown` asla aynı bit desenine inmez.
//! * Her kanalın **kalıcı sayısal kimliği** vardır. Yayımlanmış bir kimlik ya da değer
//!   başka anlama atanmaz; yeni değerler yalnız sona eklenir ve kayıt özeti değişir.
//! * Kanal ömrü iki türlüdür. **Durum** kanalları x\[t\] baytları işlendikten sonraki son
//!   görünür değeri taşır. **Anlık** kanallar yalnız kanıtın geldiği tokenda etkindir.
//! * Satır t, yalnız `available_at ≤ t` olaylarından hesaplanır (nedensel sözleşme).

use serde::Serialize;

/// Kanal değeri durumu (KöktenV2 `features::Status` ile birebir aynı sayılar).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, serde::Deserialize, Default)]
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
    pub fn name(self) -> &'static str {
        match self {
            Status::Known => "known",
            Status::Ambiguous => "ambiguous",
            Status::Unknown => "unknown",
            Status::Inapplicable => "inapplicable",
            Status::Pending => "pending",
        }
    }
    pub fn from_u8(v: u8) -> Option<Status> {
        Some(match v {
            0 => Status::Known,
            1 => Status::Ambiguous,
            2 => Status::Unknown,
            3 => Status::Inapplicable,
            4 => Status::Pending,
            _ => return None,
        })
    }
    /// İki kanıttan zayıf olanı (Known < Ambiguous < Pending < Unknown; Inapplicable ayrı).
    pub fn weaker(self, o: Status) -> Status {
        fn rank(s: Status) -> u8 {
            match s {
                Status::Known => 0,
                Status::Ambiguous => 1,
                Status::Pending => 2,
                Status::Unknown => 3,
                Status::Inapplicable => 4,
            }
        }
        if rank(o) > rank(self) {
            o
        } else {
            self
        }
    }
}

/// Kanal ömrü.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Lifetime {
    /// `x[t]` baytlarından sonraki son görünür değer.
    State,
    /// Yalnız kanıt tokenında etkin.
    Instant,
}

/// Kanal değer türü.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum ValueKind {
    Categorical,
    BitSet,
    /// Sınırlı sayı (derinlik); doygunluk değeri kayıtta belirtilir.
    Ordinal,
}

/// Kanal tanımı.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Channel {
    pub id: u8,
    pub name: &'static str,
    pub lifetime: Lifetime,
    pub kind: ValueKind,
    pub values: &'static [&'static str],
    pub since: &'static str,
    pub doc: &'static str,
}

impl Channel {
    pub fn namespace(&self) -> &'static str {
        self.name.split('.').next().unwrap_or("")
    }
}

/// Kanal kimlikleri (indeks = satırdaki sütun).
pub mod ch {
    pub const LANG: usize = 0;
    pub const UTF8: usize = 1;
    pub const CONTROL: usize = 2;
    pub const REGION: usize = 3;
    pub const LEX_KIND: usize = 4;
    pub const LEX_SUBKIND: usize = 5;
    pub const DELIM_DEPTH: usize = 6;
    pub const INDENT_DEPTH: usize = 7;
    pub const IDENT_SHAPE: usize = 8;
    pub const PIECE_ROLE: usize = 9;
    pub const SYMBOL_ROLE: usize = 10;
    pub const EVENT: usize = 11;
    pub const CLOSED_KIND: usize = 12;
    pub const LAYOUT: usize = 13;
}

/// Kanal sayısı (satır genişliği).
pub const NCH: usize = 14;

/// `core.lang` değerleri ([`crate::lang::Lang`] ile aynı sıra).
pub const LANG_VALUES: &[&str] = &[
    "generic", "python", "rust", "c", "cpp", "javascript", "typescript", "json", "sql", "bash", "math",
    "powershell", "batch", "go", "java", "csharp", "dockerfile", "yaml", "toml", "html", "css", "markdown",
];

pub mod utf8v {
    pub const ASCII: u8 = 0;
    pub const UTF8: u8 = 1;
    pub const PARTIAL: u8 = 2;
    pub const INVALID: u8 = 3;
}
pub const UTF8_VALUES: &[&str] = &["ascii", "utf8", "partial", "invalid"];

pub mod control {
    pub const CONTENT: u8 = 0;
    pub const PAD: u8 = 1;
    pub const UNK: u8 = 2;
    pub const BOS: u8 = 3;
    pub const EOS: u8 = 4;
    pub const OTHER: u8 = 5;
}
pub const CONTROL_VALUES: &[&str] = &["content", "pad", "unk", "bos", "eos", "other"];

/// `code.region` değerleri.
pub mod region {
    pub const CODE: u8 = 0;
    pub const LINE_COMMENT: u8 = 1;
    pub const BLOCK_COMMENT: u8 = 2;
    pub const DOC_COMMENT: u8 = 3;
    pub const STRING: u8 = 4;
    pub const RAW_STRING: u8 = 5;
    pub const TEMPLATE: u8 = 6;
    pub const FSTRING: u8 = 7;
    pub const CHAR: u8 = 8;
    pub const REGEX: u8 = 9;
    pub const HEREDOC: u8 = 10;
    pub const DOLLAR_QUOTE: u8 = 11;
    pub const PREPROC: u8 = 12;
    pub const TEXT: u8 = 13;
    pub const MATH_INLINE: u8 = 14;
    pub const MATH_DISPLAY: u8 = 15;
}
pub const REGION_VALUES: &[&str] = &[
    "code", "line_comment", "block_comment", "doc_comment", "string", "raw_string", "template", "fstring", "char", "regex", "heredoc",
    "dollar_quote", "preproc", "text", "math_inline", "math_display",
];

/// `code.lex_kind` ve `code.closed_kind` değerleri.
pub mod kind {
    pub const NONE: u8 = 0;
    pub const WHITESPACE: u8 = 1;
    pub const NEWLINE: u8 = 2;
    pub const INDENT: u8 = 3;
    pub const COMMENT: u8 = 4;
    pub const STRING: u8 = 5;
    pub const CHAR: u8 = 6;
    pub const NUMBER: u8 = 7;
    pub const IDENTIFIER: u8 = 8;
    pub const KEYWORD: u8 = 9;
    pub const OPERATOR: u8 = 10;
    pub const DELIMITER: u8 = 11;
    pub const REGEX: u8 = 12;
    pub const TEXT: u8 = 13;
    pub const CONTROL: u8 = 14;
    pub const ERROR: u8 = 15;
}
pub const KIND_VALUES: &[&str] = &[
    "none", "whitespace", "newline", "indent", "comment", "string", "char", "number", "identifier", "keyword", "operator", "delimiter", "regex",
    "text", "control", "error",
];

/// `code.lex_subkind` değerleri (tür ailesine göre gruplu).
pub mod sub {
    pub const NONE: u8 = 0;
    // sayılar
    pub const INT: u8 = 1;
    pub const FLOAT: u8 = 2;
    pub const HEX: u8 = 3;
    pub const BIN: u8 = 4;
    pub const OCT: u8 = 5;
    pub const BIGINT: u8 = 6;
    // string ailesi
    pub const PLAIN: u8 = 7;
    pub const RAW: u8 = 8;
    pub const BYTES: u8 = 9;
    pub const FSTRING: u8 = 10;
    pub const TEMPLATE: u8 = 11;
    pub const DOCSTRING: u8 = 12;
    pub const HEREDOC: u8 = 13;
    pub const DOLLAR: u8 = 14;
    pub const QUOTED_IDENT: u8 = 15;
    pub const HEADER_NAME: u8 = 16;
    // yorumlar
    pub const LINE: u8 = 17;
    pub const BLOCK: u8 = 18;
    pub const DOC: u8 = 19;
    // gövde içi alt birimler
    pub const URL: u8 = 20;
    pub const PATH: u8 = 21;
    pub const WORD: u8 = 22;
    pub const PUNCT: u8 = 23;
    // tanımlayıcı alt türleri
    pub const LIFETIME: u8 = 24;
    pub const RAW_IDENT: u8 = 25;
    pub const VARIABLE: u8 = 26;
    pub const SOFT_KEYWORD: u8 = 27;
    pub const DIRECTIVE: u8 = 28;
    pub const PRIVATE: u8 = 29;
    pub const LITERAL: u8 = 30;
    // operatör sınıfları
    pub const ARITH: u8 = 31;
    pub const COMPARE: u8 = 32;
    pub const ASSIGN: u8 = 33;
    pub const LOGICAL: u8 = 34;
    pub const BITWISE: u8 = 35;
    pub const ACCESS: u8 = 36;
    pub const ARROW: u8 = 37;
    pub const RANGE: u8 = 38;
    pub const OTHER_OP: u8 = 39;
    // ayraçlar
    pub const OPEN: u8 = 40;
    pub const CLOSE: u8 = 41;
    pub const SEPARATOR: u8 = 42;
    // boşluk
    pub const SPACE: u8 = 43;
    pub const TAB: u8 = 44;
    pub const LF: u8 = 45;
    pub const CRLF: u8 = 46;
    pub const CR: u8 = 47;
    pub const SPLICE: u8 = 48;
    pub const CHAR_LIT: u8 = 49;
    pub const ESCAPE: u8 = 50;
    pub const REDIRECT: u8 = 51;
    // matematik / LaTeX
    pub const LATEX_CMD: u8 = 52;
    pub const DIGIT: u8 = 53;
    pub const MATH_DELIM: u8 = 54;
}
pub const SUBKIND_VALUES: &[&str] = &[
    "none", "int", "float", "hex", "bin", "oct", "bigint", "plain", "raw", "bytes", "fstring", "template", "docstring", "heredoc", "dollar",
    "quoted_ident", "header_name", "line", "block", "doc", "url", "path", "word", "punct", "lifetime", "raw_ident", "variable", "soft_keyword",
    "directive", "private", "literal", "arith", "compare", "assign", "logical", "bitwise", "access", "arrow", "range", "other_op", "open",
    "close", "separator", "space", "tab", "lf", "crlf", "cr", "splice", "char", "escape", "redirect", "latex_cmd", "digit", "math_delim",
];

/// `code.ident_shape` değerleri.
pub mod shape {
    pub const NONE: u8 = 0;
    pub const LOWER: u8 = 1;
    pub const UPPER: u8 = 2;
    pub const CAPITALIZED: u8 = 3;
    pub const CAMEL: u8 = 4;
    pub const PASCAL: u8 = 5;
    pub const SNAKE: u8 = 6;
    pub const SCREAMING: u8 = 7;
    pub const DUNDER: u8 = 8;
    pub const MIXED: u8 = 9;
    pub const NON_ASCII: u8 = 10;
    pub const UNDERSCORE: u8 = 11;
}
pub const SHAPE_VALUES: &[&str] = &[
    "none", "lower", "upper", "capitalized", "camel", "pascal", "snake", "screaming", "dunder", "mixed", "non_ascii", "underscore",
];

pub mod role {
    pub const BEGIN: u8 = 0;
    pub const CONT: u8 = 1;
    pub const MULTI: u8 = 2;
}
pub const PIECE_ROLE_VALUES: &[&str] = &["begin", "cont", "multi"];

pub mod sym {
    pub const NONE: u8 = 0;
    pub const DECL: u8 = 1;
    pub const MEMBER: u8 = 2;
    pub const PATH: u8 = 3;
    pub const CALL: u8 = 4;
    pub const DECORATOR: u8 = 5;
    pub const MACRO: u8 = 6;
    pub const VARIABLE: u8 = 7;
}
pub const SYMBOL_ROLE_VALUES: &[&str] = &["none", "decl", "member", "path", "call", "decorator", "macro", "variable"];

/// `code.event` bitleri (anlık).
pub mod ev {
    pub const CLOSE: u8 = 1;
    pub const CALL: u8 = 2;
    pub const OPEN: u8 = 4;
    pub const SHUT: u8 = 8;
    pub const NEWLINE: u8 = 16;
    pub const INDENT: u8 = 32;
    pub const DEDENT: u8 = 64;
    pub const OVERFLOW: u8 = 128;
}
pub const EVENT_VALUES: &[&str] = &["close", "call", "open", "shut", "newline", "indent", "dedent", "overflow"];

pub mod layout {
    pub const FRESH: u8 = 0;
    pub const BODY: u8 = 1;
    pub const CONTINUED: u8 = 2;
}
pub const LAYOUT_VALUES: &[&str] = &["fresh", "body", "continued"];

/// Sıralı kanalların doygunluk değeri (yığın sınırı).
pub const DEPTH_CAP: u8 = 64;

/// Kayıt defteri (indeks = kanal kimliği).
pub static CHANNELS: [Channel; NCH] = [
    Channel { id: 0, name: "core.lang", lifetime: Lifetime::State, kind: ValueKind::Categorical, values: LANG_VALUES, since: "0.1", doc: "Etkin dil paketi; açık metaveri Known, genel profil Unknown, .h gibi aday kümeleri Ambiguous. Shebang ile tanınan geçiş yalnız ileriye etkilidir." },
    Channel { id: 1, name: "core.utf8", lifetime: Lifetime::Instant, kind: ValueKind::Categorical, values: UTF8_VALUES, since: "0.1", doc: "Token baytlarının UTF-8 durumu; kod noktası token sonunda yarımsa Pending." },
    Channel { id: 2, name: "core.control", lifetime: Lifetime::Instant, kind: ValueKind::Categorical, values: CONTROL_VALUES, since: "0.1", doc: "İçerik ya da kontrol kimliği (PAD/UNK/BOS/EOS/diğer 4–15)." },
    Channel { id: 3, name: "code.region", lifetime: Lifetime::State, kind: ValueKind::Categorical, values: REGION_VALUES, since: "0.1", doc: "Token sonrasındaki lexical bölge; çözülmemiş ileri bakışta Pending, taşmadan sonra Unknown." },
    Channel { id: 4, name: "code.lex_kind", lifetime: Lifetime::State, kind: ValueKind::Categorical, values: KIND_VALUES, since: "0.1", doc: "Son baytı taşıyan birimin türü; anahtar sözcük öneki ya da string öneki açıkken Pending." },
    Channel { id: 5, name: "code.lex_subkind", lifetime: Lifetime::State, kind: ValueKind::Categorical, values: SUBKIND_VALUES, since: "0.1", doc: "Alt tür: sayı tabanı, string/yorum türü, URL/Path, operatör sınıfı … URL şeması `://` ile Known olur." },
    Channel { id: 6, name: "code.delim_depth", lifetime: Lifetime::State, kind: ValueKind::Ordinal, values: &[], since: "0.1", doc: "Ayraç derinliği (64 düzey yığın); taşmada sayaç sürer, durum Unknown olur ve OVERFLOW biti yayımlanır." },
    Channel { id: 7, name: "code.indent_depth", lifetime: Lifetime::State, kind: ValueKind::Ordinal, values: &[], since: "0.1", doc: "Mantıksal satır girinti yığını derinliği (Python yapısal; diğer dillerde düzen düzeyi)." },
    Channel { id: 8, name: "code.ident_shape", lifetime: Lifetime::State, kind: ValueKind::Categorical, values: SHAPE_VALUES, since: "0.1", doc: "Açık tanımlayıcının biçimi; birim kapanana kadar Pending (gelecek sonek öneke taşınmaz)." },
    Channel { id: 9, name: "code.piece_role", lifetime: Lifetime::Instant, kind: ValueKind::Categorical, values: PIECE_ROLE_VALUES, since: "0.1", doc: "Token yeni birim mi başlatıyor, öncekini mi sürdürüyor, iç sınır mı taşıyor." },
    Channel { id: 10, name: "code.symbol_role", lifetime: Lifetime::State, kind: ValueKind::Categorical, values: SYMBOL_ROLE_VALUES, since: "0.1", doc: "Tanımlayıcının önceki anlamlı birimden çıkan rolü (bildirim, üye, yol, dekoratör, değişken)." },
    Channel { id: 11, name: "code.event", lifetime: Lifetime::Instant, kind: ValueKind::BitSet, values: EVENT_VALUES, since: "0.1", doc: "Bu tokenda görünür olan anlık olaylar (kapanış, çağrı biçimi, ayraç, satır, girinti, taşma)." },
    Channel { id: 12, name: "code.closed_kind", lifetime: Lifetime::Instant, kind: ValueKind::Categorical, values: KIND_VALUES, since: "0.1", doc: "Bu tokenda kapandığı öğrenilen son birimin kesinleşmiş türü (ör. `for` anahtar sözcüğü)." },
    Channel { id: 13, name: "code.layout", lifetime: Lifetime::State, kind: ValueKind::Categorical, values: LAYOUT_VALUES, since: "0.1", doc: "Mantıksal satır durumu: taze satır, gövde, devam (ayraç içi ya da satır birleştirme)." },
];

pub fn channel_by_name(name: &str) -> Option<usize> {
    CHANNELS.iter().position(|c| c.name == name)
}

/// Kayıt defterinin içerik özeti (manifestolarda `channel_registry_hash`).
pub fn registry_hash() -> String {
    let mut d = crate::hash::Digest::new();
    d.str("codex-channels-v1");
    for c in CHANNELS.iter() {
        d.u64(c.id as u64).str(c.name).u64(c.lifetime as u64).u64(c.kind as u64);
        for v in c.values {
            d.str(v);
        }
    }
    d.u64(DEPTH_CAP as u64);
    d.finish_hex()
}

/// Kayıt defteri JSON'u (Python `channels()` ve manifestolar için).
pub fn registry_json() -> serde_json::Value {
    serde_json::json!({
        "format": "codex-channel-registry",
        "hash": registry_hash(),
        "status": ["known", "ambiguous", "unknown", "inapplicable", "pending"],
        "channels": CHANNELS.iter().map(|c| serde_json::json!({
            "id": c.id, "name": c.name, "namespace": c.namespace(),
            "lifetime": format!("{:?}", c.lifetime).to_lowercase(),
            "kind": format!("{:?}", c.kind).to_lowercase(),
            "values": c.values, "since": c.since, "doc": c.doc,
        })).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registry_is_consistent() {
        for (i, c) in CHANNELS.iter().enumerate() {
            assert_eq!(c.id as usize, i);
            assert!(c.name.starts_with("core.") || c.name.starts_with("code."));
        }
        assert_eq!(SUBKIND_VALUES.len(), sub::MATH_DELIM as usize + 1);
        assert_eq!(KIND_VALUES.len(), kind::ERROR as usize + 1);
        assert_eq!(REGION_VALUES.len(), region::MATH_DISPLAY as usize + 1);
        assert_eq!(SHAPE_VALUES.len(), shape::UNDERSCORE as usize + 1);
        assert_eq!(Status::Pending as u8, 4);
        assert_eq!(registry_hash(), registry_hash());
    }
}
