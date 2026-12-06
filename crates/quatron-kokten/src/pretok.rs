//! Kayıpsız ön bölütleme (v1 ile birebir; v2 öbek sınırı ve öbek API'si ekler).
//!
//! Ham metin, birleşimleri girdinin tamamını tam bir kez örten aralıklara
//! bölünür: sözcük, sayı, boşluk, satır sonu, noktalama, URL, e-posta,
//! kullanıcı adı, emoji/simge. Kesme işaretiyle ayrılmış ek (`Ankara'ya`,
//! `3'te`) üç parça olarak verilir: taban, kesme, ek. Hiçbir karakter
//! değiştirilmez ya da atılmaz.
//!
//! Hız: ASCII baytlar 128 girdilik sınıf tablosuyla, diğerleri elle UTF-8
//! çözümüyle sınıflanır; `@` içermeyen öbeklerde e-posta denetimi hiç yapılmaz.

use unicode_segmentation::UnicodeSegmentation;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SegKind {
    /// Harflerden oluşan sözcük.
    Word = 0,
    /// Kesmeden sonra gelen ek dizisi (`Ankara'ya` → `ya`).
    Suffix = 1,
    /// Ek ayıran kesme işareti.
    Apostrophe = 2,
    /// Rakamlı sayı (`2024`, `3,14`, `09.30`).
    Number = 3,
    /// U+0020 dizisi.
    Space = 4,
    /// Diğer boşluk karakterleri (satır sonu, sekme …).
    Whitespace = 5,
    /// Noktalama (aynı karakterin tekrarı tek parça: `...`).
    Punct = 6,
    Url = 7,
    Email = 8,
    /// `@kullanici`
    Mention = 9,
    /// Emoji ve diğer simgeler (grafem kümesi).
    Symbol = 10,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub kind: SegKind,
    pub start: u32,
    pub end: u32,
}

impl Segment {
    #[inline]
    pub fn text<'a>(&self, s: &'a str) -> &'a str {
        &s[self.start as usize..self.end as usize]
    }
    #[inline]
    pub fn len(&self) -> usize {
        (self.end - self.start) as usize
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.end == self.start
    }
}

#[inline]
pub fn is_apostrophe(c: char) -> bool {
    matches!(c, '\'' | '\u{2019}' | '\u{02BC}')
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic() || crate::alphabet::is_combining(c)
}

#[inline]
fn is_url_trailing(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '\'' | '"' | '»' | '”' | '’')
}

fn starts_with_ci(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len() && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// E-posta sınaması: yerel@alan.uzantı
fn email_len(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let at = s.find('@')?;
    if at == 0 {
        return None;
    }
    let local_ok = b[..at].iter().all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'%' | b'+' | b'-'));
    if !local_ok {
        return None;
    }
    let mut end = at + 1;
    while end < b.len() && (b[end].is_ascii_alphanumeric() || matches!(b[end], b'.' | b'-')) {
        end += 1;
    }
    while end > at + 1 && b[end - 1] == b'.' {
        end -= 1;
    }
    let domain = &s[at + 1..end];
    let dot = domain.rfind('.')?;
    if dot == 0 || domain.len() - dot - 1 < 2 {
        return None;
    }
    Some(end)
}

// ---------------------------------------------------------------------------
// karakter sınıfları
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Cl {
    Space,
    Ws,
    Letter,
    Mark,
    Digit,
    Punct,
    Other,
}

pub(crate) const ASCII_CLASS: [Cl; 128] = {
    let mut t = [Cl::Other; 128];
    let mut i = 0;
    while i < 128 {
        let b = i as u8;
        t[i] = if b == b' ' {
            Cl::Space
        } else if b == b'\t' || b == b'\n' || b == b'\r' || b == 0x0b || b == 0x0c {
            Cl::Ws
        } else if b.is_ascii_alphabetic() {
            Cl::Letter
        } else if b.is_ascii_digit() {
            Cl::Digit
        } else if b.is_ascii_punctuation() {
            Cl::Punct
        } else {
            Cl::Other
        };
        i += 1;
    }
    t
};

/// `bytes[i..]` başındaki karakter (geçerli UTF-8 varsayılır).
#[inline(always)]
pub(crate) fn decode_at(bytes: &[u8], i: usize) -> (char, usize) {
    let b0 = bytes[i] as u32;
    if b0 < 0x80 {
        return (b0 as u8 as char, 1);
    }
    if b0 < 0xE0 {
        let c = ((b0 & 0x1F) << 6) | (bytes[i + 1] as u32 & 0x3F);
        (char::from_u32(c).unwrap_or('\u{FFFD}'), 2)
    } else if b0 < 0xF0 {
        let c = ((b0 & 0x0F) << 12) | ((bytes[i + 1] as u32 & 0x3F) << 6) | (bytes[i + 2] as u32 & 0x3F);
        (char::from_u32(c).unwrap_or('\u{FFFD}'), 3)
    } else {
        let c = ((b0 & 0x07) << 18) | ((bytes[i + 1] as u32 & 0x3F) << 12) | ((bytes[i + 2] as u32 & 0x3F) << 6) | (bytes[i + 3] as u32 & 0x3F);
        (char::from_u32(c).unwrap_or('\u{FFFD}'), 4)
    }
}

#[inline(always)]
pub(crate) fn class_at(bytes: &[u8], i: usize) -> (Cl, usize, char) {
    let b = bytes[i];
    if b < 0x80 {
        return (ASCII_CLASS[b as usize], 1, b as char);
    }
    // Türkçe hızlı yolu: U+00C0–U+017F (C3/C4/C5 öncüllü iki bayt) harftir;
    // yalnız × (C3 97) ve ÷ (C3 B7) değildir.
    if (0xC3..=0xC5).contains(&b) {
        let b1 = bytes[i + 1];
        let c = char::from_u32((((b as u32) & 0x1F) << 6) | (b1 as u32 & 0x3F)).unwrap_or('\u{FFFD}');
        if b == 0xC3 && (b1 == 0x97 || b1 == 0xB7) {
            return (Cl::Other, 2, c);
        }
        return (Cl::Letter, 2, c);
    }
    let (c, l) = decode_at(bytes, i);
    let cl = if crate::alphabet::is_combining(c) {
        Cl::Mark
    } else if c.is_alphabetic() {
        Cl::Letter
    } else if c.is_whitespace() {
        Cl::Ws
    } else if is_unicode_punct(c) {
        Cl::Punct
    } else {
        Cl::Other
    };
    (cl, l, c)
}

/// Metni bölütler.
pub fn segment(text: &str) -> Vec<Segment> {
    let mut out = Vec::with_capacity(text.len() / 4 + 4);
    segment_into(text, &mut out);
    out
}

/// Metni verilen vektöre bölütler (yeniden kullanım için).
pub fn segment_into(text: &str, out: &mut Vec<Segment>) {
    out.clear();
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if b == b' ' {
            let s = i;
            i += 1;
            while i < n && bytes[i] == b' ' {
                i += 1;
            }
            out.push(Segment { kind: SegKind::Space, start: s as u32, end: i as u32 });
            continue;
        }
        let (cl, l, _) = class_at(bytes, i);
        if cl == Cl::Ws {
            let s = i;
            i += l;
            while i < n {
                let (c2, l2, _) = class_at(bytes, i);
                if c2 != Cl::Ws {
                    break;
                }
                i += l2;
            }
            out.push(Segment { kind: SegKind::Whitespace, start: s as u32, end: i as u32 });
            continue;
        }
        // boşluksuz öbek (v2: en çok MAX_CHUNK_BYTES; aşan öbek karakter sınırında bölünür)
        let chunk_start = i;
        let j = chunk_end(bytes, i);
        segment_chunk(text, chunk_start, j, out);
        i = j;
    }
}

/// Bir boşluksuz öbeğin en büyük bayt uzunluğu. Daha uzun öbekler (ör. dev bir
/// base64 dizisi) son karakter sınırından bölünür. Kural girdi paket boyutundan
/// bağımsızdır; akış kodlayıcısı ([`crate::stream`]) aynı noktadan böler.
pub const MAX_CHUNK_BYTES: usize = 1 << 20;

/// ASCII boşluk sınıfı tablosu (U+0020 ve \t \n \v \f \r).
const ASCII_WS: [bool; 128] = {
    let mut t = [false; 128];
    t[b' ' as usize] = true;
    t[b'\t' as usize] = true;
    t[b'\n' as usize] = true;
    t[0x0b] = true;
    t[0x0c] = true;
    t[b'\r' as usize] = true;
    t
};

/// Çok baytlı karakterin Unicode `White_Space` olup olmadığı ve uzunluğu.
/// `char::is_whitespace` ile aynı küme: U+0085, U+00A0, U+1680, U+2000–U+200A,
/// U+2028, U+2029, U+202F, U+205F, U+3000. (Hiçbiri harf ya da birleşen işaret değildir.)
#[inline(always)]
fn multibyte_ws(bytes: &[u8], j: usize) -> (bool, usize) {
    let b = bytes[j];
    match b {
        0xC2 => (matches!(bytes[j + 1], 0x85 | 0xA0), 2),
        0xC3..=0xDF => (false, 2),
        0xE1 => (bytes[j + 1] == 0x9A && bytes[j + 2] == 0x80, 3),
        0xE2 => {
            let (b1, b2) = (bytes[j + 1], bytes[j + 2]);
            (b1 == 0x80 && (b2 <= 0x8A || b2 == 0xA8 || b2 == 0xA9 || b2 == 0xAF) || (b1 == 0x81 && b2 == 0x9F), 3)
        }
        0xE3 => (bytes[j + 1] == 0x80 && bytes[j + 2] == 0x80, 3),
        0xE0..=0xEF => (false, 3),
        _ => (false, 4),
    }
}

/// `i` konumunda başlayan boşluksuz öbeğin sonu (dışlayıcı). `bytes[i]` boşluk
/// sınıfında olmamalıdır. Sıcak yol: ASCII ve iki baytlık harfler karakter
/// çözülmeden geçilir.
#[inline]
pub fn chunk_end(bytes: &[u8], i: usize) -> usize {
    let n = bytes.len();
    let limit = i.saturating_add(MAX_CHUNK_BYTES);
    if limit < n {
        return chunk_end_limited(bytes, i, limit);
    }
    let mut j = i;
    while j < n {
        let bj = bytes[j];
        if bj < 0x80 {
            if ASCII_WS[bj as usize] {
                break;
            }
            j += 1;
            continue;
        }
        let (ws, l2) = multibyte_ws(bytes, j);
        if ws {
            break;
        }
        j += l2;
    }
    j
}

#[cold]
fn chunk_end_limited(bytes: &[u8], i: usize, limit: usize) -> usize {
    let n = bytes.len();
    let mut j = i;
    while j < n {
        let bj = bytes[j];
        let l2 = if bj < 0x80 {
            if ASCII_WS[bj as usize] {
                break;
            }
            1
        } else {
            let (ws, l2) = multibyte_ws(bytes, j);
            if ws {
                break;
            }
            l2
        };
        if j + l2 > limit && j > i {
            break;
        }
        j += l2;
    }
    j
}

/// Bir karakterin (öbek başı olarak) boşluk sınıfında olup olmadığı:
/// 0 = boşluk değil, 1 = U+0020, 2 = diğer boşluk. Ayrıca karakter uzunluğu.
#[inline(always)]
pub fn space_class(bytes: &[u8], i: usize) -> (u8, usize) {
    let b = bytes[i];
    if b == b' ' {
        return (1, 1);
    }
    if b < 0x80 {
        return (if ASCII_WS[b as usize] { 2 } else { 0 }, 1);
    }
    let (ws, l) = multibyte_ws(bytes, i);
    debug_assert_eq!(ws, class_at(bytes, i).0 == Cl::Ws);
    (if ws { 2 } else { 0 }, l)
}

/// Tek bir boşluksuz öbeği verilen vektöre **ekleyerek** bölütler.
pub fn segment_chunk_into(text: &str, start: usize, end: usize, out: &mut Vec<Segment>) {
    if start < end {
        segment_chunk(text, start, end, out);
    }
}

fn segment_chunk(text: &str, start: usize, end: usize, out: &mut Vec<Segment>) {
    let chunk = &text[start..end];
    let b0 = chunk.as_bytes()[0];
    if matches!(b0, b'h' | b'H' | b'w' | b'W')
        && (starts_with_ci(chunk, "http://") || starts_with_ci(chunk, "https://") || starts_with_ci(chunk, "www."))
    {
        let mut e = chunk.len();
        while e > 0 {
            let c = chunk[..e].chars().next_back().unwrap();
            if is_url_trailing(c) {
                e -= c.len_utf8();
            } else {
                break;
            }
        }
        if e > 4 {
            out.push(Segment { kind: SegKind::Url, start: start as u32, end: (start + e) as u32 });
            if e < chunk.len() {
                segment_plain(text, start + e, end, out);
            }
            return;
        }
    }
    segment_plain(text, start, end, out);
}

fn segment_plain(text: &str, start: usize, end: usize, out: &mut Vec<Segment>) {
    let bytes = text.as_bytes();
    let has_at = bytes[start..end].contains(&b'@');
    let mut i = start;
    while i < end {
        let (cl, cl_len, c) = class_at(bytes, i);
        if has_at {
            if c.is_ascii_alphanumeric() {
                if let Some(at) = text[i..end].find('@') {
                    if text[i..i + at].bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')) {
                        if let Some(l) = email_len(&text[i..end]) {
                            out.push(Segment { kind: SegKind::Email, start: i as u32, end: (i + l) as u32 });
                            i += l;
                            continue;
                        }
                    }
                }
            }
            if c == '@' && (i == start || !is_letter(text[..i].chars().next_back().unwrap())) {
                let mut j = i + 1;
                while j < end {
                    let (c2l, l2, c2) = class_at(bytes, j);
                    let ok = matches!(c2l, Cl::Letter | Cl::Mark | Cl::Digit)
                        || c2 == '_'
                        || (c2 == '.' && j + 1 < end && matches!(class_at(bytes, j + 1).0, Cl::Letter | Cl::Digit));
                    if ok {
                        j += l2;
                    } else {
                        break;
                    }
                }
                if j > i + 1 {
                    out.push(Segment { kind: SegKind::Mention, start: i as u32, end: j as u32 });
                    i = j;
                    continue;
                }
            }
        }
        match cl {
            Cl::Letter => {
                let s = i;
                let mut j = i + cl_len;
                while j < end {
                    let bj = bytes[j];
                    if bj < 0x80 {
                        if ASCII_CLASS[bj as usize] == Cl::Letter {
                            j += 1;
                            continue;
                        }
                        break;
                    }
                    // ç ğ ı ö ş ü … : iki baytlık Latin harfleri doğrudan
                    if (0xC3..=0xC5).contains(&bj) && !(bj == 0xC3 && matches!(bytes[j + 1], 0x97 | 0xB7)) {
                        j += 2;
                        continue;
                    }
                    let (c2, l2, _) = class_at(bytes, j);
                    if matches!(c2, Cl::Letter | Cl::Mark) {
                        j += l2;
                    } else {
                        break;
                    }
                }
                out.push(Segment { kind: SegKind::Word, start: s as u32, end: j as u32 });
                i = apostrophe_suffix(text, j, end, out);
            }
            Cl::Digit => {
                let s = i;
                let mut j = i;
                while j < end {
                    let b = bytes[j];
                    if b.is_ascii_digit() {
                        j += 1;
                    } else if matches!(b, b'.' | b',' | b':') && j + 1 < end && bytes[j + 1].is_ascii_digit() && j > s {
                        j += 1;
                    } else {
                        break;
                    }
                }
                out.push(Segment { kind: SegKind::Number, start: s as u32, end: j as u32 });
                i = apostrophe_suffix(text, j, end, out);
            }
            Cl::Punct => {
                let s = i;
                let mut j = i + cl_len;
                while j + cl_len <= end && bytes[j..j + cl_len] == bytes[i..i + cl_len] {
                    j += cl_len;
                }
                out.push(Segment { kind: SegKind::Punct, start: s as u32, end: j as u32 });
                i = j;
            }
            _ => {
                // simge / emoji / öksüz birleşen işaret: grafem kümeleri
                let s = i;
                let mut j = i + cl_len;
                while j < end {
                    let (c2, l2, _) = class_at(bytes, j);
                    if matches!(c2, Cl::Letter | Cl::Digit | Cl::Punct) {
                        break;
                    }
                    j += l2;
                }
                for (off, g) in text[s..j].grapheme_indices(true) {
                    out.push(Segment { kind: SegKind::Symbol, start: (s + off) as u32, end: (s + off + g.len()) as u32 });
                }
                i = j;
            }
        }
    }
}

/// Sözcük/sayıdan sonra kesme + harf geliyorsa kesme ve ek parçalarını ekler.
fn apostrophe_suffix(text: &str, i: usize, end: usize, out: &mut Vec<Segment>) -> usize {
    if i >= end {
        return i;
    }
    let bytes = text.as_bytes();
    let (c, cl) = decode_at(bytes, i);
    if !is_apostrophe(c) {
        return i;
    }
    let a = i + cl;
    if a >= end {
        return i;
    }
    let (k, _, _) = class_at(bytes, a);
    if k != Cl::Letter {
        return i;
    }
    let mut j = a;
    while j < end {
        let (k2, l2, _) = class_at(bytes, j);
        if matches!(k2, Cl::Letter | Cl::Mark) {
            j += l2;
        } else {
            break;
        }
    }
    out.push(Segment { kind: SegKind::Apostrophe, start: i as u32, end: a as u32 });
    out.push(Segment { kind: SegKind::Suffix, start: a as u32, end: j as u32 });
    j
}

#[inline]
fn is_unicode_punct(c: char) -> bool {
    matches!(c as u32,
        0x00A1..=0x00BF | 0x2010..=0x2027 | 0x2030..=0x205E | 0x3000..=0x303F | 0xFE10..=0xFE19 | 0xFE30..=0xFE4F
        | 0xFF01..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65)
        && !matches!(c, '\u{00AA}' | '\u{00B2}' | '\u{00B3}' | '\u{00B5}' | '\u{00B9}' | '\u{00BA}' | '\u{00BC}'..='\u{00BE}')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(s: &str) -> Vec<(SegKind, String)> {
        segment(s).iter().map(|g| (g.kind, g.text(s).to_string())).collect()
    }

    fn covers(s: &str) {
        let segs = segment(s);
        let mut p = 0u32;
        for g in &segs {
            assert_eq!(g.start, p, "boşluk/örtüşme: {s:?}");
            assert!(g.end > g.start);
            p = g.end;
        }
        assert_eq!(p as usize, s.len());
    }

    #[test]
    fn apostrophe_and_numbers() {
        let k = kinds("Ankara’ya 3'te 2024'te gittik.");
        assert_eq!(k[0], (SegKind::Word, "Ankara".into()));
        assert_eq!(k[1], (SegKind::Apostrophe, "’".into()));
        assert_eq!(k[2], (SegKind::Suffix, "ya".into()));
        assert_eq!(k[4], (SegKind::Number, "3".into()));
        assert_eq!(k[6], (SegKind::Suffix, "te".into()));
        assert_eq!(k.last().unwrap(), &(SegKind::Punct, ".".into()));
    }

    #[test]
    fn special_spans() {
        let k = kinds("https://ornek.org/ki?x=de, ali@ornek.com @kitaplar #kitaplardan");
        assert_eq!(k[0], (SegKind::Url, "https://ornek.org/ki?x=de".into()));
        assert_eq!(k[1], (SegKind::Punct, ",".into()));
        assert!(k.contains(&(SegKind::Email, "ali@ornek.com".into())));
        assert!(k.contains(&(SegKind::Mention, "@kitaplar".into())));
        assert!(k.contains(&(SegKind::Punct, "#".into())));
        assert!(k.contains(&(SegKind::Word, "kitaplardan".into())));
    }

    #[test]
    fn numbers_with_separators() {
        let k = kinds("1.234,50 TL ve 3. madde, saat 09.30'da");
        assert_eq!(k[0], (SegKind::Number, "1.234,50".into()));
        assert!(k.contains(&(SegKind::Number, "3".into())));
        assert!(k.contains(&(SegKind::Number, "09.30".into())));
        assert!(k.contains(&(SegKind::Suffix, "da".into())));
    }

    #[test]
    fn decomposed_letters_stay_in_word() {
        let k = kinds("go\u{0308}l");
        assert_eq!(k, vec![(SegKind::Word, "go\u{0308}l".into())]);
    }

    #[test]
    fn lossless_coverage() {
        for s in [
            "",
            "  çok   boşluk\t\tve\r\nsatır",
            "“ev”...",
            "go\u{0308}l ve 🧑\u{200D}💻 geldi",
            "\u{0301}tek birleşen",
            "a'b' 'c' x’",
            "@ # @@ ## e@ @e",
            "\u{a0}\u{2003}ç\u{3000}",
        ] {
            covers(s);
        }
    }
}
