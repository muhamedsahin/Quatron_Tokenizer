//! Türkçe alfabe kodlaması.
//!
//! Çözümleyici, ham Unicode metin yerine küçük bir kod alfabesiyle çalışır:
//! her Türkçe harf tek bir `u8` koduna iner (`a`=1 … `ô`=37). Bu sayede kök
//! ağacı (double-array trie) küçük bir alfabe üzerinde kurulur, ek eşleştirme
//! `memcmp` hızındadır ve aynı tablolar GPU'ya olduğu gibi yüklenebilir.
//!
//! Büyük/küçük harf dönüşümü Türkçe kurallara göredir: `I → ı`, `İ → i`.
//! Ayrışık yazılmış harfler (ör. `o + U+0308`) tek koda birleştirilir; ham
//! bayt aralığı iki kod noktasını birlikte kapsar. Böylece biçimbirim sınırı
//! hiçbir zaman bir grafemin içine düşmez.

use smallvec::SmallVec;

pub const NONE: u8 = 0;
pub const A: u8 = 1;
pub const B: u8 = 2;
pub const C: u8 = 3;
pub const CC: u8 = 4; // ç
pub const D: u8 = 5;
pub const E: u8 = 6;
pub const F: u8 = 7;
pub const G: u8 = 8;
pub const GG: u8 = 9; // ğ
pub const H: u8 = 10;
pub const II: u8 = 11; // ı
pub const I: u8 = 12; // i
pub const J: u8 = 13;
pub const K: u8 = 14;
pub const L: u8 = 15;
pub const M: u8 = 16;
pub const N: u8 = 17;
pub const O: u8 = 18;
pub const OO: u8 = 19; // ö
pub const P: u8 = 20;
pub const R: u8 = 21;
pub const S: u8 = 22;
pub const SS: u8 = 23; // ş
pub const T: u8 = 24;
pub const U: u8 = 25;
pub const UU: u8 = 26; // ü
pub const V: u8 = 27;
pub const Y: u8 = 28;
pub const Z: u8 = 29;
pub const AH: u8 = 30; // â
pub const IH: u8 = 31; // î
pub const UH: u8 = 32; // û
pub const Q: u8 = 33;
pub const W: u8 = 34;
pub const X: u8 = 35;
pub const EH: u8 = 36; // ê
pub const OH: u8 = 37; // ô

/// Kod alfabesinin büyüklüğü (0 dahil).
pub const ALPHA: usize = 38;

/// Koddan küçük harfe.
pub const CHARS: [char; ALPHA] = [
    '\0', 'a', 'b', 'c', 'ç', 'd', 'e', 'f', 'g', 'ğ', 'h', 'ı', 'i', 'j', 'k', 'l', 'm', 'n', 'o',
    'ö', 'p', 'r', 's', 'ş', 't', 'u', 'ü', 'v', 'y', 'z', 'â', 'î', 'û', 'q', 'w', 'x', 'ê', 'ô',
];

/// Koddan büyük harfe (Türkçe kurallarıyla).
pub const UPPER: [char; ALPHA] = [
    '\0', 'A', 'B', 'C', 'Ç', 'D', 'E', 'F', 'G', 'Ğ', 'H', 'I', 'İ', 'J', 'K', 'L', 'M', 'N', 'O',
    'Ö', 'P', 'R', 'S', 'Ş', 'T', 'U', 'Ü', 'V', 'Y', 'Z', 'Â', 'Î', 'Û', 'Q', 'W', 'X', 'Ê', 'Ô',
];

pub const F_VOWEL: u8 = 1;
pub const F_BACK: u8 = 2;
pub const F_ROUND: u8 = 4;
pub const F_HIGH: u8 = 8;
pub const F_VOICELESS: u8 = 16;

/// Her kodun ses özellikleri.
pub const FLAGS: [u8; ALPHA] = {
    let mut t = [0u8; ALPHA];
    // ünlüler
    t[A as usize] = F_VOWEL | F_BACK;
    t[E as usize] = F_VOWEL;
    t[II as usize] = F_VOWEL | F_BACK | F_HIGH;
    t[I as usize] = F_VOWEL | F_HIGH;
    t[O as usize] = F_VOWEL | F_BACK | F_ROUND;
    t[OO as usize] = F_VOWEL | F_ROUND;
    t[U as usize] = F_VOWEL | F_BACK | F_ROUND | F_HIGH;
    t[UU as usize] = F_VOWEL | F_ROUND | F_HIGH;
    t[AH as usize] = F_VOWEL | F_BACK;
    t[IH as usize] = F_VOWEL | F_HIGH;
    t[UH as usize] = F_VOWEL | F_BACK | F_ROUND | F_HIGH;
    t[EH as usize] = F_VOWEL;
    t[OH as usize] = F_VOWEL | F_BACK | F_ROUND;
    // sert (ötümsüz) ünsüzler: f s t k ç ş h p (+ q x)
    t[F as usize] = F_VOICELESS;
    t[S as usize] = F_VOICELESS;
    t[T as usize] = F_VOICELESS;
    t[K as usize] = F_VOICELESS;
    t[CC as usize] = F_VOICELESS;
    t[SS as usize] = F_VOICELESS;
    t[H as usize] = F_VOICELESS;
    t[P as usize] = F_VOICELESS;
    t[Q as usize] = F_VOICELESS;
    t[X as usize] = F_VOICELESS;
    t
};

#[inline(always)]
pub fn is_vowel(c: u8) -> bool {
    FLAGS[c as usize] & F_VOWEL != 0
}

#[inline(always)]
pub fn is_voiceless(c: u8) -> bool {
    FLAGS[c as usize] & F_VOICELESS != 0
}

/// Bir karakteri (büyük ya da küçük) Türkçe küçük harf koduna indirger.
#[inline]
pub fn code_of(c: char) -> u8 {
    match c {
        'a' | 'A' => A,
        'b' | 'B' => B,
        'c' | 'C' => C,
        'ç' | 'Ç' => CC,
        'd' | 'D' => D,
        'e' | 'E' => E,
        'f' | 'F' => F,
        'g' | 'G' => G,
        'ğ' | 'Ğ' => GG,
        'h' | 'H' => H,
        'ı' | 'I' => II,
        'i' | 'İ' => I,
        'j' | 'J' => J,
        'k' | 'K' => K,
        'l' | 'L' => L,
        'm' | 'M' => M,
        'n' | 'N' => N,
        'o' | 'O' => O,
        'ö' | 'Ö' => OO,
        'p' | 'P' => P,
        'r' | 'R' => R,
        's' | 'S' => S,
        'ş' | 'Ş' => SS,
        't' | 'T' => T,
        'u' | 'U' => U,
        'ü' | 'Ü' => UU,
        'v' | 'V' => V,
        'y' | 'Y' => Y,
        'z' | 'Z' => Z,
        'â' | 'Â' => AH,
        'î' | 'Î' => IH,
        'û' | 'Û' => UH,
        'q' | 'Q' => Q,
        'w' | 'W' => W,
        'x' | 'X' => X,
        'ê' | 'Ê' => EH,
        'ô' | 'Ô' => OH,
        _ => NONE,
    }
}

/// Birleşen (combining) işaretle temel harfin bileşimi.
/// Yalnızca Türkçe için anlamlı bileşimler desteklenir.
#[inline]
pub fn compose(base: u8, mark: char) -> Option<u8> {
    match (mark, base) {
        ('\u{0307}', II) | ('\u{0307}', I) => Some(I), // I + nokta = İ, i + nokta = i
        ('\u{0308}', O) => Some(OO),
        ('\u{0308}', U) => Some(UU),
        ('\u{0327}', C) => Some(CC),
        ('\u{0327}', S) => Some(SS),
        ('\u{0306}', G) => Some(GG),
        ('\u{0302}', A) => Some(AH),
        ('\u{0302}', I) | ('\u{0302}', II) => Some(IH),
        ('\u{0302}', U) => Some(UH),
        ('\u{0302}', E) => Some(EH),
        ('\u{0302}', O) => Some(OH),
        _ => None,
    }
}

/// Birleşen işaret mi? (Unicode Mn bloklarının yaygın kısmı.)
#[inline]
pub fn is_combining(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

/// Katlanmış (küçük harfe indirgenmiş, birleştirilmiş) sözcük görünümü.
#[derive(Clone, Debug, Default)]
pub struct Folded {
    /// Alfabe kodları.
    pub codes: SmallVec<[u8; 32]>,
    /// `codes[i]`nin ham metindeki bayt başlangıcı (sözcüğe göreli). Uzunluk `codes.len()+1`.
    pub starts: SmallVec<[u32; 33]>,
    /// Büyük harfle yazılmış kodların bit maskesi (ilk 64 kod).
    pub upper: u64,
}

impl Folded {
    #[inline]
    pub fn len(&self) -> usize {
        self.codes.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }
    #[inline]
    pub fn first_upper(&self) -> bool {
        self.upper & 1 != 0
    }
    #[inline]
    pub fn all_upper(&self) -> bool {
        let n = self.codes.len().min(64);
        n > 0 && self.upper.count_ones() as usize == n
    }
    /// Kod aralığının ham bayt aralığı.
    #[inline]
    pub fn byte_range(&self, a: usize, b: usize) -> (usize, usize) {
        (self.starts[a] as usize, self.starts[b] as usize)
    }
}

/// Ham bir sözcüğü katlar. Alfabe dışı bir karakter varsa `None`.
pub fn fold(word: &str) -> Option<Folded> {
    let mut f = Folded::default();
    let bytes = word.as_bytes();
    // ASCII hızlı yolu
    if bytes.is_ascii() {
        for (i, &b) in bytes.iter().enumerate() {
            let c = b as char;
            let code = code_of(c);
            if code == NONE {
                return None;
            }
            if b.is_ascii_uppercase() && i < 64 {
                f.upper |= 1 << i;
            }
            f.codes.push(code);
            f.starts.push(i as u32);
        }
        f.starts.push(bytes.len() as u32);
        return Some(f);
    }
    let it = word.char_indices().peekable();
    for (pos, c) in it {
        if is_combining(c) {
            // önceki koda bileşim uygula
            let last = f.codes.last_mut()?;
            *last = compose(*last, c)?;
            continue;
        }
        let code = code_of(c);
        if code == NONE {
            return None;
        }
        let idx = f.codes.len();
        if c.is_uppercase() && idx < 64 {
            f.upper |= 1 << idx;
        }
        f.codes.push(code);
        f.starts.push(pos as u32);
    }
    f.starts.push(bytes.len() as u32);
    if f.codes.is_empty() {
        return None;
    }
    Some(f)
}

/// Kod dizisini küçük harfli dizgeye çevirir.
pub fn to_string(codes: &[u8]) -> String {
    codes.iter().map(|&c| CHARS[c as usize]).collect()
}

/// Küçük harfli bir dizgeyi kodlara çevirir (alfabe dışıysa `None`).
pub fn encode_str(s: &str) -> Option<SmallVec<[u8; 32]>> {
    fold(s).map(|f| f.codes)
}

/// Türkçe kurallarla küçük harfe çevirme (genel metin için).
pub fn turkish_lowercase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'I' => out.push('ı'),
            'İ' => out.push('i'),
            _ => out.extend(c.to_lowercase()),
        }
    }
    out
}

/// Türkçe kurallarla ilk harfi büyütme.
pub fn turkish_capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(c) => {
            let mut out = String::with_capacity(s.len() + 1);
            match c {
                'i' => out.push('İ'),
                'ı' => out.push('I'),
                _ => out.extend(c.to_uppercase()),
            }
            out.push_str(chars.as_str());
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_turkish_case() {
        let f = fold("IĞDIR").unwrap();
        assert_eq!(to_string(&f.codes), "ığdır");
        assert!(f.all_upper());
        let f = fold("İZMİR").unwrap();
        assert_eq!(to_string(&f.codes), "izmir");
    }

    #[test]
    fn fold_combining() {
        // o + U+0308 → ö, ham aralık iki kod noktasını kapsar
        let w = "go\u{0308}l";
        let f = fold(w).unwrap();
        assert_eq!(to_string(&f.codes), "göl");
        assert_eq!(f.byte_range(1, 2), (1, 4));
        assert_eq!(*f.starts.last().unwrap() as usize, w.len());
    }

    #[test]
    fn fold_rejects_foreign() {
        assert!(fold("naïve").is_none());
        assert!(fold("abc1").is_none());
    }
}
