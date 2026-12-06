//! `en-seg-v1` yüzey tarayıcısı: O(N), sabit durumlu, bayt beslemeli parça (BPE birimi) kararı.
//!
//! Parça kuralları `cl100k_base` ön-bölümlemesine yakındır (İngilizce sıkıştırmada kanıtlanmış
//! denge); üstüne morfoloji için klitik/olumsuzluk ayrımı eklenir:
//!
//! | parça | örnek | not |
//! |---|---|---|
//! | `Word` | `the`, ` the`, `(foo`, `-in`, `“hello` | tek önek karakteri (boşluk/sekme/noktalama) + harf dizisi |
//! | `WordBlock` | çok uzun harf dizisinin devamı | [`MAX_PIECE`] baytta karakter sınırına hizalı bloklar |
//! | `Clitic` | `'s`, `’ll`, `'re`, `'ve`, `'m`, `'d` | yalnız sözcük benzeri parçanın hemen ardından ve sağı harf değilse |
//! | `Neg` | `n't`, `n’t` | `don't` → `do` · `n't`, `can't` → `ca` · `n't` |
//! | `Number` | `123`, `45` | ASCII rakamlar, soldan 3'lü gruplar |
//! | `Punct` | `.`, ` (`, `."\n` | isteğe bağlı tek boşluk + noktalama dizisi + satır sonları |
//! | `Space` | `   ` | yatay boşluk (son boşluk sonraki parçaya önek olur) |
//! | `Newline` | `\n`, ` \r\n\n` | boşluk dizisinin son satır sonuna kadarki kısmı |
//!
//! **Akış eşitliği.** [`decide`] saf bir fonksiyondur: tampon sonuna dek karar verilemiyorsa
//! (`eof` değilse) `None` döner; verdiği karar tamponun her uzantısında aynıdır (önek kapalı).
//! Akış sarmalayıcısı [`Scanner`] yalnız kararı verilmemiş kuyruğu tutar (en çok
//! `MAX_PIECE` + 8 bayt); bu yüzden tek atış, bayt bayt ve rastgele dilimler aynı parçaları üretir.

use serde::{Deserialize, Serialize};

/// Bir parçanın bayt sınırı (W = 256).
pub const MAX_PIECE: usize = 256;

/// Tarayıcı kural sürümü (plan özetine girer).
pub const SCAN_RULES: &str =
    "en-scan-v1: cl100k-like pieces; clitic 's 're 've 'm 'll 'd after lexical piece; n't split host[..-1]+n't; digits 1-3; W=256";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PieceKind {
    Word = 1,
    WordBlock = 2,
    Clitic = 3,
    Neg = 4,
    Number = 5,
    Punct = 6,
    Space = 7,
    Newline = 8,
}

impl PieceKind {
    pub const ALL: [PieceKind; 8] = [
        PieceKind::Word,
        PieceKind::WordBlock,
        PieceKind::Clitic,
        PieceKind::Neg,
        PieceKind::Number,
        PieceKind::Punct,
        PieceKind::Space,
        PieceKind::Newline,
    ];

    pub fn from_u8(v: u8) -> Option<PieceKind> {
        PieceKind::ALL.into_iter().find(|k| *k as u8 == v)
    }
    pub fn name(self) -> &'static str {
        use PieceKind::*;
        match self {
            Word => "word",
            WordBlock => "word_block",
            Clitic => "clitic",
            Neg => "neg",
            Number => "number",
            Punct => "punct",
            Space => "space",
            Newline => "newline",
        }
    }
    /// Harf içeren (sözcük benzeri) parça.
    pub fn is_lexical(self) -> bool {
        matches!(self, PieceKind::Word | PieceKind::WordBlock | PieceKind::Clitic | PieceKind::Neg)
    }
    /// Boşluk parçası.
    pub fn is_space(self) -> bool {
        matches!(self, PieceKind::Space | PieceKind::Newline)
    }
}

/// Karar verilmiş parça: `[start, end)` mutlak bayt aralığı, `prefix` öndeki tek karakterin bayt
/// uzunluğu (`Word`: boşluk/noktalama önek, `Punct`: öndeki boşluk; yoksa 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Piece {
    pub start: u64,
    pub end: u64,
    pub kind: PieceKind,
    pub prefix: u8,
    /// Ardından zorunlu `Neg` parçası gelir (`do` · `n't`): karar anında bilinir.
    pub neg_host: bool,
}

impl Piece {
    pub fn len(&self) -> usize {
        (self.end - self.start) as usize
    }
    pub fn is_empty(&self) -> bool {
        self.end == self.start
    }
}

/// Karakter sınıfı.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Harf (ASCII harfleri ve noktalama/simge olmayan bütün ASCII dışı karakterler).
    L,
    /// ASCII rakam.
    D,
    /// Kesme işareti: `'` ya da `’` (U+2019).
    A,
    /// Yatay boşluk: boşluk, sekme, VT, FF.
    S,
    /// Satır sonu: `\r`, `\n`.
    N,
    /// Diğer: noktalama, simge, denetim karakteri, geçersiz UTF-8 baytı.
    P,
}

/// ASCII dışı kod noktası noktalama/simge mi?
#[inline]
pub fn non_ascii_punct(cp: u32) -> bool {
    matches!(cp,
        0x80..=0xBF
        | 0xD7 | 0xF7
        | 0x2000..=0x2BFF
        | 0x2E00..=0x2E7F
        | 0x3000..=0x303F
        | 0xFE00..=0xFE0F
        | 0xFE30..=0xFE4F
        | 0xFF00..=0xFF0F
        | 0xFF1A..=0xFF20
        | 0xFF3B..=0xFF40
        | 0xFF5B..=0xFF65
        | 0xFFF0..=0xFFFF
        | 0x1F000..=0x1FAFF
        | 0xE0000..=0xE007F)
}

/// Çok baytlı karakterin bayt uzunluğu (geçersiz öncü bayt 0).
#[inline]
pub fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 0,
    }
}

/// `buf[i..]` başındaki karakter: `(sınıf, bayt uzunluğu)`. Çok baytlı karakter tampon sonunda
/// yarım kaldıysa ve `eof` değilse `None`. Geçersiz bayt tek baytlık `P` sayılır.
#[inline]
pub fn char_at(buf: &[u8], i: usize, eof: bool) -> Option<(Class, usize)> {
    let b = *buf.get(i)?;
    if b < 0x80 {
        let c = match b {
            b'a'..=b'z' | b'A'..=b'Z' => Class::L,
            b'0'..=b'9' => Class::D,
            b'\'' => Class::A,
            b' ' | b'\t' | 0x0B | 0x0C => Class::S,
            b'\n' | b'\r' => Class::N,
            _ => Class::P,
        };
        return Some((c, 1));
    }
    let n = utf8_len(b);
    if n == 0 {
        return Some((Class::P, 1));
    }
    if i + n > buf.len() {
        // yarım karakter: şimdiye dek gelen devam baytları geçerliyse bekle
        let ok = buf[i + 1..].iter().all(|&c| (0x80..0xC0).contains(&c));
        if ok && !eof {
            return None;
        }
        return Some((Class::P, 1));
    }
    match std::str::from_utf8(&buf[i..i + n]) {
        Ok(st) => {
            let cp = st.chars().next().map(|c| c as u32).unwrap_or(0);
            let c = if cp == 0x2019 {
                Class::A
            } else if non_ascii_punct(cp) {
                Class::P
            } else {
                Class::L
            };
            Some((c, n))
        }
        Err(_) => Some((Class::P, 1)),
    }
}

/// Tarayıcının parçalar arası durumu (checkpoint'e girer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScanState {
    /// Önceki sözcük kararında belirlenmiş zorunlu `Neg` parçasının bayt uzunluğu (0 = yok).
    pub neg: u8,
    /// Önceki parça uzun harf dizisinin sınırda kesilmiş bloğuydu (devam bloğu `WordBlock`).
    pub long: bool,
    /// Önceki parça sözcük benzeriydi ve harfle bitti (klitik yalnız bunun ardından).
    pub lex: bool,
}

/// Kararın sonucu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub len: usize,
    pub kind: PieceKind,
    pub prefix: u8,
    pub next: ScanState,
}

impl Decision {
    fn new(len: usize, kind: PieceKind, prefix: usize) -> Decision {
        Decision { len, kind, prefix: prefix as u8, next: ScanState::default() }
    }
}

const LEX: ScanState = ScanState { neg: 0, long: false, lex: true };

/// `buf` bir parça başındaysa sonraki parçayı karar verir. Karar için ileri bakış yetmiyorsa
/// (ve `eof` değilse) `None`; `buf` boşsa `None`.
pub fn decide(buf: &[u8], eof: bool, st: ScanState) -> Option<Decision> {
    if buf.is_empty() {
        return None;
    }
    if st.neg > 0 {
        let len = (st.neg as usize).min(buf.len());
        return Some(Decision { len, kind: PieceKind::Neg, prefix: 0, next: LEX });
    }
    let (c0, l0) = char_at(buf, 0, eof)?;
    match c0 {
        Class::L => word(buf, eof, 0, st.long),
        Class::D => {
            let mut i = 0;
            while i < 3 && i < buf.len() && buf[i].is_ascii_digit() {
                i += 1;
            }
            if i < 3 && i == buf.len() && !eof {
                return None;
            }
            Some(Decision::new(i, PieceKind::Number, 0))
        }
        Class::S => space(buf, eof),
        Class::N => newline(buf, eof, 0),
        Class::A | Class::P => {
            if c0 == Class::A && st.lex {
                if let Some(d) = clitic(buf, eof)? {
                    return Some(d);
                }
            }
            let c1 = match char_at(buf, l0, eof) {
                Some((c, _)) => c,
                None if l0 >= buf.len() && eof => Class::N,
                None => return None,
            };
            if c1 == Class::L {
                word(buf, eof, l0, false)
            } else {
                punct(buf, eof, 0)
            }
        }
    }
}

/// `buf[from..]` üzerinde `pred` sınıflı karakterleri mutlak `cap` bayta dek yürür.
/// `Some((bitiş, sonraki karakter, sınıra takıldı))`; `None`: tampon sonu (daha fazla bayt gerek).
/// `sonraki karakter = None`: belge sonu.
#[inline]
fn run(buf: &[u8], eof: bool, from: usize, cap: usize, pred: impl Fn(Class) -> bool) -> Option<(usize, Option<Class>, bool)> {
    let mut i = from;
    loop {
        if i >= buf.len() {
            return if eof { Some((i, None, false)) } else { None };
        }
        let (c, n) = char_at(buf, i, eof)?;
        if !pred(c) {
            return Some((i, Some(c), false));
        }
        if i + n > cap {
            return Some((i, Some(c), true));
        }
        i += n;
    }
}

/// Kesme işaretinden sonraki harf dizisi (en çok 3 bayt) ve sağında harf olmaması:
/// `Some(Some((harf başı, harf sonu)))`; biçime uymuyorsa `Some(None)`; ileri bakış yetmezse `None`.
fn after_apostrophe(buf: &[u8], at: usize, eof: bool) -> Option<Option<(usize, usize)>> {
    let (_, la) = char_at(buf, at, eof)?;
    let r0 = at + la;
    let (r1, _, capped) = run(buf, eof, r0, r0 + 3, |c| c == Class::L)?;
    if capped {
        return Some(None);
    }
    Some(Some((r0, r1)))
}

/// Klitik: `'s 're 've 'm 'll 'd` (düz ya da kıvrık kesme), yalnız sözcük benzeri parçanın ardından.
fn clitic(buf: &[u8], eof: bool) -> Option<Option<Decision>> {
    let Some((r0, r1)) = after_apostrophe(buf, 0, eof)? else { return Some(None) };
    let r = &buf[r0..r1];
    let ok = [&b"s"[..], b"re", b"ve", b"m", b"ll", b"d"].iter().any(|c| r.eq_ignore_ascii_case(c));
    Some(ok.then_some(Decision { len: r1, kind: PieceKind::Clitic, prefix: 0, next: LEX }))
}

fn word(buf: &[u8], eof: bool, prefix: usize, long: bool) -> Option<Decision> {
    let (end, next, capped) = run(buf, eof, prefix, MAX_PIECE, |c| c == Class::L)?;
    let kind = if long && prefix == 0 { PieceKind::WordBlock } else { PieceKind::Word };
    if capped {
        return Some(Decision { len: end, kind, prefix: prefix as u8, next: ScanState { neg: 0, long: true, lex: true } });
    }
    let plain = Decision { len: end, kind, prefix: prefix as u8, next: LEX };
    // olumsuzluk: harf dizisi `n` ile biter, ardından kesme + `t` + harf olmayan
    if next != Some(Class::A) || end - prefix < 2 || !matches!(buf[end - 1], b'n' | b'N') {
        return Some(plain);
    }
    let Some((r0, r1)) = after_apostrophe(buf, end, eof)? else { return Some(plain) };
    if r1 - r0 != 1 || !matches!(buf[r0], b't' | b'T') {
        return Some(plain);
    }
    let neg_len = r1 - (end - 1);
    Some(Decision { len: end - 1, kind, prefix: prefix as u8, next: ScanState { neg: neg_len as u8, long: false, lex: false } })
}

fn punct(buf: &[u8], eof: bool, lead: usize) -> Option<Decision> {
    let (end, next, capped) = run(buf, eof, lead, MAX_PIECE, |c| matches!(c, Class::P | Class::A))?;
    if capped || next != Some(Class::N) {
        return Some(Decision::new(end, PieceKind::Punct, lead));
    }
    // ardından gelen satır sonları parçaya katılır
    let (e2, _, _) = run(buf, eof, end, MAX_PIECE, |c| c == Class::N)?;
    Some(Decision::new(e2, PieceKind::Punct, lead))
}

fn newline(buf: &[u8], eof: bool, from: usize) -> Option<Decision> {
    // `\s*[\r\n]`: boşluk dizisinin son satır sonuna kadarki kısmı
    let mut i = from;
    let mut last_nl = None;
    loop {
        if i >= buf.len() {
            if !eof {
                return None;
            }
            break;
        }
        let (c, n) = char_at(buf, i, eof)?;
        if !matches!(c, Class::S | Class::N) || i + n > MAX_PIECE {
            break;
        }
        i += n;
        if c == Class::N {
            last_nl = Some(i);
        }
    }
    let end = last_nl.unwrap_or(i).max(1);
    Some(Decision::new(end, PieceKind::Newline, 0))
}

fn space(buf: &[u8], eof: bool) -> Option<Decision> {
    let (end, next, capped) = run(buf, eof, 0, MAX_PIECE, |c| c == Class::S)?;
    let sp = |len| Some(Decision::new(len, PieceKind::Space, 0));
    if capped {
        return sp(end);
    }
    match next {
        None => sp(end),
        Some(Class::N) => newline(buf, eof, 0),
        Some(_) if end > 1 => sp(end - 1),
        // tek boşluk karakteri: sonraki parçanın öneki olabilir
        Some(Class::L) => word(buf, eof, 1, false),
        Some(Class::P | Class::A) if buf[0] == b' ' => punct(buf, eof, 1),
        Some(_) => sp(1),
    }
}

/// Bütün tamponu tek atışta parçalar (`eof` = true). `f(parça)` mutlak ofsetlerle çağrılır.
pub fn scan_all(bytes: &[u8], base: u64, mut st: ScanState, mut f: impl FnMut(Piece)) -> ScanState {
    let mut pos = 0usize;
    while pos < bytes.len() {
        let d = decide(&bytes[pos..], true, st).expect("eof ile karar verilir");
        debug_assert!(d.len > 0);
        f(Piece { start: base + pos as u64, end: base + (pos + d.len) as u64, kind: d.kind, prefix: d.prefix, neg_host: d.next.neg > 0 });
        pos += d.len;
        st = d.next;
    }
    st
}

/// Akış tarayıcısı: kararı verilmemiş kuyruğu tutar.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scanner {
    /// Kararı bekleyen baytlar (mutlak konumu `base`).
    pub pending: Vec<u8>,
    pub base: u64,
    pub state: ScanState,
}

impl Scanner {
    pub fn new() -> Scanner {
        Scanner::default()
    }

    /// Mutlak bayt konumu (beslenen toplam).
    pub fn pos(&self) -> u64 {
        self.base + self.pending.len() as u64
    }

    /// Bayt ekler; kararı verilen parçaları `f(parça, baytlar)` ile yayımlar.
    pub fn push(&mut self, data: &[u8], mut f: impl FnMut(Piece, &[u8])) {
        if data.is_empty() {
            return;
        }
        if self.pending.is_empty() {
            // hızlı yol: bekleyen yoksa doğrudan veri üzerinde karar ver, yalnız kuyruğu sakla
            let used = self.drain(data, false, &mut f);
            self.pending.extend_from_slice(&data[used..]);
            self.base += used as u64;
            return;
        }
        self.pending.extend_from_slice(data);
        let mut buf = std::mem::take(&mut self.pending);
        let used = self.drain(&buf, false, &mut f);
        self.base += used as u64;
        buf.drain(..used); // ayırmayı yeniden kullan
        self.pending = buf;
    }

    /// Belge sonu: kalan baytlar için `eof` kararları; durum sıfırlanır.
    pub fn finish(&mut self, mut f: impl FnMut(Piece, &[u8])) {
        let buf = std::mem::take(&mut self.pending);
        let used = self.drain(&buf, true, &mut f);
        debug_assert_eq!(used, buf.len());
        self.base += used as u64;
        self.state = ScanState::default();
    }

    fn drain(&mut self, buf: &[u8], eof: bool, f: &mut impl FnMut(Piece, &[u8])) -> usize {
        let mut pos = 0usize;
        while pos < buf.len() {
            let Some(d) = decide(&buf[pos..], eof, self.state) else { break };
            let p = Piece {
                start: self.base + pos as u64,
                end: self.base + (pos + d.len) as u64,
                kind: d.kind,
                prefix: d.prefix,
                neg_host: d.next.neg > 0,
            };
            f(p, &buf[pos..pos + d.len]);
            pos += d.len;
            self.state = d.next;
        }
        pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::Rng;

    fn pieces(s: &str) -> Vec<(String, PieceKind)> {
        let mut v = Vec::new();
        scan_all(s.as_bytes(), 0, ScanState::default(), |p| v.push((s[p.start as usize..p.end as usize].to_string(), p.kind)));
        v
    }

    fn texts(s: &str) -> Vec<String> {
        pieces(s).into_iter().map(|p| p.0).collect()
    }

    #[test]
    fn cl100k_like_pretokenization() {
        assert_eq!(texts("Hello world"), ["Hello", " world"]);
        assert_eq!(texts("a   b"), ["a", "  ", " b"]);
        assert_eq!(texts("(foo) bar."), ["(foo", ")", " bar", "."]);
        assert_eq!(texts("x  (y"), ["x", " ", " (", "y"]);
        assert_eq!(texts("12345 67"), ["123", "45", " ", "67"]);
        assert_eq!(texts("end.\n\nNext"), ["end", ".\n\n", "Next"]);
        assert_eq!(texts("a\n    b"), ["a", "\n", "   ", " b"]);
        assert_eq!(texts("mother-in-law"), ["mother", "-in", "-law"]);
        assert_eq!(texts("\tfoo"), ["\tfoo"]);
        assert_eq!(texts("--foo"), ["--", "foo"]);
        assert_eq!(texts("“Hi,” she said"), ["“Hi", ",”", " she", " said"]);
        assert_eq!(texts("x \r\n y"), ["x", " \r\n", " y"]);
        assert_eq!(texts("https://example.com/a"), ["https", "://", "example", ".com", "/a"]);
    }

    #[test]
    fn clitics_and_negation() {
        assert_eq!(pieces("don't"), [("do".into(), PieceKind::Word), ("n't".into(), PieceKind::Neg)]);
        assert_eq!(texts("I can’t go"), ["I", " ca", "n’t", " go"]);
        assert_eq!(pieces("She's here")[1], ("'s".into(), PieceKind::Clitic));
        assert_eq!(texts("We'll see"), ["We", "'ll", " see"]);
        assert_eq!(
            pieces("I’d’ve gone").iter().map(|p| p.1).collect::<Vec<_>>()[..3],
            [PieceKind::Word, PieceKind::Clitic, PieceKind::Clitic]
        );
        assert_eq!(texts("couldn't've"), ["could", "n't", "'ve"]);
        assert_eq!(texts("the dogs' toys"), ["the", " dogs", "'", " toys"]);
        assert_eq!(texts("O'Neill"), ["O", "'Neill"]);
        assert_eq!(texts("'hello'"), ["'hello", "'"]);
        assert_eq!(texts("rock 'n' roll"), ["rock", " '", "n", "'", " roll"]);
        assert_eq!(texts("it's/its"), ["it", "'s", "/its"]);
        assert_eq!(texts("Isn't"), ["Is", "n't"]);
        assert_eq!(texts("n't"), ["n", "'t"]);
        assert_eq!(texts("'s"), ["'s"]);
        assert_eq!(pieces("'s")[0].1, PieceKind::Word, "baştaki 's klitik değil");
        assert_eq!(pieces("WON'T")[1].1, PieceKind::Neg);
        let mut hosts = Vec::new();
        scan_all(b"don't do", 0, ScanState::default(), |p| hosts.push(p.neg_host));
        assert_eq!(hosts, [true, false, false]);
    }

    #[test]
    fn long_runs_are_bounded_and_aligned() {
        let w = "a".repeat(1000);
        let p = pieces(&w);
        assert!(p.iter().all(|x| x.0.len() <= MAX_PIECE));
        assert_eq!(p[0].1, PieceKind::Word);
        assert!(p[1..].iter().all(|x| x.1 == PieceKind::WordBlock));
        assert_eq!(p.iter().map(|x| x.0.len()).sum::<usize>(), 1000);
        let sp = " ".repeat(600) + "x";
        assert!(pieces(&sp).iter().all(|x| x.0.len() <= MAX_PIECE));
        let mb = "ğ".repeat(300);
        assert!(pieces(&mb).iter().all(|x| std::str::from_utf8(x.0.as_bytes()).is_ok()), "blok karakter sınırına hizalı");
    }

    fn stream_pieces(bytes: &[u8], cuts: &[usize]) -> Vec<Piece> {
        let mut sc = Scanner::new();
        let mut v = Vec::new();
        let mut last = 0;
        for &c in cuts {
            sc.push(&bytes[last..c], |p, _| v.push(p));
            last = c;
        }
        sc.push(&bytes[last..], |p, _| v.push(p));
        sc.finish(|p, _| v.push(p));
        v
    }

    #[test]
    fn stream_equals_one_shot_on_random_splits() {
        let mut rng = Rng::new(5);
        let alpha: Vec<&str> = vec![
            "a", "B", "z", "'", "’", "n", "t", "s", "ll", " ", "  ", "\t", "\n", "\r\n", ".", ",", "(", "-", "1", "23", "ğ", "é", "“", "”",
            "…", "😀", "\u{a0}", "d", "re", "ve", "m", "n't", "'s",
        ];
        for round in 0..800 {
            let mut s = Vec::new();
            let n = rng.below(60) as usize + 1;
            for _ in 0..n {
                if rng.below(40) == 0 {
                    s.push(rng.below(256) as u8);
                } else {
                    s.extend_from_slice(alpha[rng.below(alpha.len() as u64) as usize].as_bytes());
                }
            }
            if round % 50 == 0 {
                s.extend(std::iter::repeat(b'q').take(700));
            }
            let mut one = Vec::new();
            scan_all(&s, 0, ScanState::default(), |p| one.push(p));
            // kapsama: boşluksuz, örtüşmesiz, sınırlı
            let mut at = 0;
            for p in &one {
                assert_eq!(p.start, at);
                assert!(p.end > p.start && p.len() <= MAX_PIECE);
                at = p.end;
            }
            assert_eq!(at as usize, s.len());
            let all: Vec<usize> = (1..s.len()).collect();
            assert_eq!(stream_pieces(&s, &all), one, "bayt bayt {:?}", String::from_utf8_lossy(&s));
            let mut cuts: Vec<usize> = (0..rng.below(6)).map(|_| rng.below(s.len() as u64 + 1) as usize).collect();
            cuts.sort();
            assert_eq!(stream_pieces(&s, &cuts), one);
        }
    }
}
