//! Rakamlı sayıların ve kısaltmaların okunuşu.
//!
//! `2024'te`, `6'ya`, `TBMM'ye` gibi biçimlerde ekin ünlüsü yazıdan değil
//! okunuştan gelir. Bu modül yalnız okunuşun **son sözcüğünü** üretir (ör.
//! 2024 → "dört", 6 → "altı", TBMM → "me"); ham yazı hiçbir zaman değiştirilmez.

use crate::alphabet::{self as ab};
use crate::phon;

const ONES: [&str; 10] = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"];
const TENS: [&str; 10] = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"];
const BIG: [&str; 7] = ["bin", "milyon", "milyar", "trilyon", "katrilyon", "kentilyon", "seksilyon"];

/// Bir tam sayının okunuşundaki son sözcük.
pub fn last_word_of_int(digits: &str) -> &'static str {
    let ds: Vec<u8> = digits.bytes().filter(|b| b.is_ascii_digit()).map(|b| b - b'0').collect();
    if ds.iter().all(|&d| d == 0) {
        return "sıfır";
    }
    let n = ds.len();
    // sondan ilk sıfır olmayan basamak
    let mut k = 0usize; // sondan uzaklık
    while k < n && ds[n - 1 - k] == 0 {
        k += 1;
    }
    let d = ds[n - 1 - k] as usize;
    match k {
        0 => ONES[d],
        1 => TENS[d],
        2 => "yüz",
        _ => {
            // binlik grup: k=3..5 → bin, 6..8 → milyon …
            let g = k / 3 - 1;
            BIG[g.min(BIG.len() - 1)]
        }
    }
}

/// Rakamlı bir sayı (ayırıcılı olabilir: `1.234,50`, `09.30`, `3,14`) için son okunuş sözcüğü.
pub fn last_word_of_number(s: &str) -> &'static str {
    let last_group = s.rsplit(['.', ',', ':', '/']).find(|g| g.bytes().any(|b| b.is_ascii_digit())).unwrap_or(s);
    last_word_of_int(last_group)
}

/// Sayının ses anahtarı.
pub fn number_key(s: &str) -> u8 {
    let w = last_word_of_number(s);
    phon::key_of(&ab::encode_str(w).unwrap())
}

/// Harf adları (TDK okunuşu).
pub fn letter_name(c: u8) -> &'static str {
    match c {
        ab::A => "a",
        ab::B => "be",
        ab::C => "ce",
        ab::CC => "çe",
        ab::D => "de",
        ab::E => "e",
        ab::F => "fe",
        ab::G => "ge",
        ab::GG => "ge",
        ab::H => "he",
        ab::II => "ı",
        ab::I => "i",
        ab::J => "je",
        ab::K => "ke",
        ab::L => "le",
        ab::M => "me",
        ab::N => "ne",
        ab::O => "o",
        ab::OO => "ö",
        ab::P => "pe",
        ab::R => "re",
        ab::S => "se",
        ab::SS => "şe",
        ab::T => "te",
        ab::U => "u",
        ab::UU => "ü",
        ab::V => "ve",
        ab::Y => "ye",
        ab::Z => "ze",
        ab::Q => "kü",
        ab::W => "ve",
        ab::X => "iks",
        _ => "e",
    }
}

/// Kısaltmanın olası okunuş anahtarları: harf harf ve sözcük gibi.
pub fn abbreviation_keys(codes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if let Some(&last) = codes.last() {
        let ln = letter_name(last);
        out.push(phon::key_of(&ab::encode_str(ln).unwrap()));
    }
    let wk = phon::key_of(codes);
    if !out.contains(&wk) && codes.iter().any(|&c| ab::is_vowel(c)) {
        out.push(wk);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings() {
        assert_eq!(last_word_of_int("2024"), "dört");
        assert_eq!(last_word_of_int("6"), "altı");
        assert_eq!(last_word_of_int("30"), "otuz");
        assert_eq!(last_word_of_int("100"), "yüz");
        assert_eq!(last_word_of_int("1000"), "bin");
        assert_eq!(last_word_of_int("2000000"), "milyon");
        assert_eq!(last_word_of_int("0"), "sıfır");
        assert_eq!(last_word_of_number("09.30"), "otuz");
        assert_eq!(last_word_of_number("1.234,50"), "elli");
        assert_eq!(last_word_of_number("3,14"), "dört");
    }
}
