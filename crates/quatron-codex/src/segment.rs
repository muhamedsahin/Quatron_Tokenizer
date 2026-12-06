//! Segmentasyon: lexer parçası → BPE birimleri → kimlikler (`codex-seg-v1` ve `codex-seg-v2`
//! aynı birim kuralını kullanır; v2 farkı lexer'ın satır sonu bağlamasıdır, bkz. [`crate::vocab::Profile`]).
//!
//! * `Atom` parçası sözlükte doğrudan bir kimliktir (yoksa BPE'ye düşer; kayıpsızlık korunur).
//! * `Ident` parçası tanımlayıcı alt bölümlemesinden geçer:
//!   küçük→BÜYÜK (`fooBar` → `foo|Bar`), kısaltma→sözcük (`HTTPServer` → `HTTP|Server`),
//!   rakam önceki bölümde kalır (`utf8Decode` → `utf8|Decode`), tek `_` sonraki bölüme
//!   önek olur (`get_value` → `get|_value`), `__` ve daha uzun koşular tek başına durur
//!   (`__init__` → `__|init|__`). Baştaki tek boşluk ilk bölüme bağlıdır.
//!   `strict_underscore` profilinde tek `_` de ayrı bölümdür (`get|_|value`).
//! * `Block` parçası doğrudan BPE birimidir.

use crate::bpe;
use crate::lexer::{LexEvent, LexSink, PieceClass};
use crate::vocab::Vocab;
use serde::{Deserialize, Serialize};

/// Token tüketicisi. `start` belge içi bayt başlangıcı, `len` yüzey uzunluğu.
pub trait TokenSink {
    fn token(&mut self, id: u32, start: u64, len: u32);
}

/// Yalnız kimlik (hızlı yol).
pub struct IdsSink<'a>(pub &'a mut Vec<u32>);
impl TokenSink for IdsSink<'_> {
    #[inline(always)]
    fn token(&mut self, id: u32, _: u64, _: u32) {
        self.0.push(id);
    }
}

/// Kimlik + bayt aralığı.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Offsets {
    pub ids: Vec<u32>,
    pub start: Vec<u64>,
    pub end: Vec<u64>,
}
impl TokenSink for Offsets {
    #[inline]
    fn token(&mut self, id: u32, start: u64, len: u32) {
        self.ids.push(id);
        self.start.push(start);
        self.end.push(start + len as u64);
    }
}

/// Segmentasyon seçenekleri (plan özetine girer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegConfig {
    pub strict_underscore: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cc {
    Upper,
    Lower,
    Digit,
}

#[inline]
fn cc(b: u8) -> Cc {
    match b {
        b'A'..=b'Z' => Cc::Upper,
        b'0'..=b'9' => Cc::Digit,
        _ => Cc::Lower,
    }
}

/// Tanımlayıcıyı bölümlere ayırır; `f(başlangıç, bitiş)` sırayla çağrılır.
pub fn split_ident(b: &[u8], strict: bool, mut f: impl FnMut(usize, usize)) {
    let n = b.len();
    if n == 0 {
        return;
    }
    let body = (b[0] == b' ') as usize;
    let mut seg = 0usize;
    let mut cut = |k: usize, seg: &mut usize| {
        if k > body && k > *seg {
            f(*seg, k);
            *seg = k;
        }
    };
    let mut i = body;
    while i < n {
        if b[i] == b'_' {
            let mut j = i;
            while j < n && b[j] == b'_' {
                j += 1;
            }
            if strict {
                for k in i..j {
                    cut(k, &mut seg);
                }
                if j < n {
                    cut(j, &mut seg);
                }
            } else if j - i >= 2 {
                cut(i, &mut seg);
                if j < n {
                    cut(j, &mut seg);
                }
            } else {
                // tek `_`: sonraki bölümün öneki
                cut(i, &mut seg);
            }
            i = j;
            continue;
        }
        if i > body && b[i - 1] != b'_' {
            let boundary = match (cc(b[i - 1]), cc(b[i])) {
                (Cc::Lower, Cc::Upper) | (Cc::Digit, Cc::Upper) => true,
                (Cc::Upper, Cc::Upper) => i + 1 < n && (b[i + 1].is_ascii_lowercase() || b[i + 1] >= 0x80),
                _ => false,
            };
            if boundary {
                cut(i, &mut seg);
            }
        }
        i += 1;
    }
    f(seg, n);
}

/// Bir parçanın BPE birimlerini sırayla verir: `(birim, atom_mu)`.
pub fn for_each_unit(v: &Vocab, cfg: SegConfig, bytes: &[u8], class: PieceClass, mut f: impl FnMut(&[u8], bool)) {
    match class {
        PieceClass::Atom if v.get(bytes).is_some() => f(bytes, true),
        PieceClass::Ident if v.profile().split_ident() => split_ident(bytes, cfg.strict_underscore, |a, b| f(&bytes[a..b], false)),
        _ => f(bytes, false),
    }
}

/// Bir parçayı kodlar ve tokenları `sink`e verir.
#[inline]
pub fn encode_piece<K: TokenSink>(v: &Vocab, cfg: SegConfig, bytes: &[u8], start: u64, class: PieceClass, sink: &mut K, scratch: &mut Vec<u32>) {
    let mut pos = start;
    let mut unit = |u: &[u8], atom: bool| {
        if atom {
            let id = v.get(u).unwrap();
            sink.token(id, pos, u.len() as u32);
            pos += u.len() as u64;
            return;
        }
        scratch.clear();
        bpe::encode(v, u, scratch);
        for &id in scratch.iter() {
            let l = v.surface_len(id) as u32;
            sink.token(id, pos, l);
            pos += l as u64;
        }
    };
    for_each_unit(v, cfg, bytes, class, &mut unit);
}

/// Lexer parçalarını doğrudan tokenlara çeviren tüketici.
///
/// `src[i]` mutlak `base + i` konumundaki bayttır; parçalar her zaman `src` içinde kalmalıdır.
pub struct PieceSink<'a, K: TokenSink> {
    pub vocab: &'a Vocab,
    pub cfg: SegConfig,
    pub src: &'a [u8],
    pub base: u64,
    pub sink: &'a mut K,
    pub scratch: Vec<u32>,
}

impl<K: TokenSink> LexSink for PieceSink<'_, K> {
    const PIECES: bool = true;
    const EVENTS: bool = false;
    #[inline]
    fn piece(&mut self, start: u64, end: u64, class: PieceClass) {
        let a = (start - self.base) as usize;
        let b = (end - self.base) as usize;
        encode_piece(self.vocab, self.cfg, &self.src[a..b], start, class, self.sink, &mut self.scratch);
    }
    fn event(&mut self, _: LexEvent) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segs(s: &str, strict: bool) -> Vec<String> {
        let b = s.as_bytes();
        let mut v = Vec::new();
        split_ident(b, strict, |x, y| v.push(String::from_utf8_lossy(&b[x..y]).into_owned()));
        assert_eq!(v.concat(), s, "kayıpsız");
        v
    }

    #[test]
    fn identifier_split_rules() {
        assert_eq!(segs("fooBar", false), ["foo", "Bar"]);
        assert_eq!(segs("HTTPServer", false), ["HTTP", "Server"]);
        assert_eq!(segs("utf8Decode", false), ["utf8", "Decode"]);
        assert_eq!(segs("get_value", false), ["get", "_value"]);
        assert_eq!(segs("get_valueOf", false), ["get", "_value", "Of"]);
        assert_eq!(segs("__init__", false), ["__", "init", "__"]);
        assert_eq!(segs("_private", false), ["_private"]);
        assert_eq!(segs(" _private", false), [" _private"]);
        assert_eq!(segs(" fooBar", false), [" foo", "Bar"]);
        assert_eq!(segs("type_", false), ["type", "_"]);
        assert_eq!(segs("MAX_VALUE", false), ["MAX", "_VALUE"]);
        assert_eq!(segs("x", false), ["x"]);
        assert_eq!(segs("_", false), ["_"]);
        assert_eq!(segs("__", false), ["__"]);
        assert_eq!(segs("get_value", true), ["get", "_", "value"]);
        assert_eq!(segs("a__b", true), ["a", "_", "_", "b"]);
        assert_eq!(segs("parseJSONResponse2X", false), ["parse", "JSON", "Response2", "X"]);
        assert_eq!(segs("çalışÖrnek", false), ["çalışÖrnek"]);
    }
}
