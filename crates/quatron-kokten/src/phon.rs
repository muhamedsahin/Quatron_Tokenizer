//! Ses bağlamı (fonolojik durum) gösterimi.
//!
//! Bir gövdenin sonuna gelecek ekin hangi yüzeyle yazılacağını belirleyen her
//! şey tek bir baytlık `key` ve tek baytlık `vclass` içinde tutulur:
//!
//! * `key`  — son etkili ünlünün kalınlık/yuvarlaklığı, gövdenin ünlüyle mi
//!   sert ünsüzle mi bittiği, zamir n'si ve özel sınıflar (su, ben/biz, o/bu/şu).
//! * `vclass` — fiil gövdesinin geniş zaman, ettirgen ve edilgen ek sınıfları
//!   (sözlükteki `VB-HL-AR-DHR` gibi etiketlerden gelir).
//!
//! Ek yüzey tabloları bu iki bayta göre önceden hesaplandığından arama
//! sırasında hiçbir ses kuralı yeniden işletilmez.

use crate::alphabet::{self as ab, FLAGS};

pub const K_BACK: u8 = 1;
pub const K_ROUND: u8 = 2;
/// Gövde ünlüyle bitiyor.
pub const K_VEND: u8 = 4;
/// Gövde sert ünsüzle bitiyor (f s t k ç ş h p).
pub const K_VLESS: u8 = 8;
/// Zamir n'si etkin (3. kişi iyeliği, -ki ve o/bu/şu sonrasında durum ekleri n alır).
pub const K_PN: u8 = 16;
/// Özel sınıf alanı (2 bit).
pub const K_SPEC: u8 = 0xC0;
pub const SPEC_NONE: u8 = 0x00;
/// `su` sınıfı: iyelik `-yu`, tamlayan `-yun`.
pub const SPEC_SU: u8 = 0x40;
/// `ben`/`biz`: tamlayan `-im`.
pub const SPEC_GENM: u8 = 0x80;
/// `o`/`bu`/`şu`: çoğul `-nlar` ve n'li durum ekleri.
pub const SPEC_PRON: u8 = 0xC0;

// --- vclass alanları ---
pub const AOR_AUTO: u8 = 0;
pub const AOR_IR: u8 = 1;
pub const AOR_AR: u8 = 2;
pub const AOR_R: u8 = 3;

pub const CAUS_AUTO: u8 = 0;
pub const CAUS_DIR: u8 = 1;
pub const CAUS_T: u8 = 2;
pub const CAUS_IR: u8 = 3;
pub const CAUS_AR: u8 = 4;
pub const CAUS_IT: u8 = 5;
pub const CAUS_NONE: u8 = 6;

pub const PASS_AUTO: u8 = 0;
pub const PASS_IL: u8 = 1;
pub const PASS_IN: u8 = 2;
pub const PASS_N: u8 = 3;

#[inline(always)]
pub const fn vclass(aor: u8, caus: u8, pass: u8) -> u8 {
    (aor & 3) | ((caus & 7) << 2) | ((pass & 3) << 5)
}
#[inline(always)]
pub const fn v_aor(v: u8) -> u8 {
    v & 3
}
#[inline(always)]
pub const fn v_caus(v: u8) -> u8 {
    (v >> 2) & 7
}
#[inline(always)]
pub const fn v_pass(v: u8) -> u8 {
    (v >> 5) & 3
}

/// Ünlü uyumu sınıfı: (kalın, yuvarlak).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Harmony {
    pub back: bool,
    pub round: bool,
}

impl Harmony {
    pub const FRONT: Harmony = Harmony { back: false, round: false };

    #[inline]
    pub fn of_vowel(c: u8) -> Harmony {
        let f = FLAGS[c as usize];
        Harmony { back: f & ab::F_BACK != 0, round: f & ab::F_ROUND != 0 }
    }
    #[inline]
    pub fn bits(self) -> u8 {
        ((self.back as u8) * K_BACK) | ((self.round as u8) * K_ROUND)
    }
    #[inline]
    pub fn from_key(key: u8) -> Harmony {
        Harmony { back: key & K_BACK != 0, round: key & K_ROUND != 0 }
    }
    /// İki yönlü (A) ünlü: a / e
    #[inline]
    pub fn a(self) -> u8 {
        if self.back {
            ab::A
        } else {
            ab::E
        }
    }
    /// Dört yönlü (I) ünlü: ı / i / u / ü
    #[inline]
    pub fn i(self) -> u8 {
        match (self.back, self.round) {
            (true, false) => ab::II,
            (false, false) => ab::I,
            (true, true) => ab::U,
            (false, true) => ab::UU,
        }
    }
}

/// Kod dizisinin son ünlüsünün uyum sınıfı (ünlü yoksa ön-düz).
pub fn last_harmony(codes: &[u8]) -> Harmony {
    for &c in codes.iter().rev() {
        if ab::is_vowel(c) {
            return Harmony::of_vowel(c);
        }
    }
    Harmony::FRONT
}

/// Bir yazılı gövdeden ses anahtarı (özel alanlar hariç).
pub fn key_of(codes: &[u8]) -> u8 {
    key_with_harmony(codes, last_harmony(codes))
}

/// Uyum sınıfı dışarıdan verilen (ör. `saat` → ince uyum) gövde anahtarı.
pub fn key_with_harmony(codes: &[u8], h: Harmony) -> u8 {
    let mut k = h.bits();
    if let Some(&last) = codes.last() {
        if ab::is_vowel(last) {
            k |= K_VEND;
        } else if ab::is_voiceless(last) {
            k |= K_VLESS;
        }
    }
    k
}

/// Okunuşa göre anahtar: son hece bilgisi (ör. kısaltmanın harf adı) verilir.
pub fn key_of_reading(reading: &[u8]) -> u8 {
    key_of(reading)
}

/// Sayısı kadar hece (ünlü) içeriyor mu?
pub fn syllables(codes: &[u8]) -> usize {
    codes.iter().filter(|&&c| ab::is_vowel(c)).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::encode_str;

    #[test]
    fn harmony_basic() {
        let k = key_of(&encode_str("kitap").unwrap());
        assert_eq!(k & K_BACK, K_BACK);
        assert_eq!(k & K_VLESS, K_VLESS);
        let k = key_of(&encode_str("köprü").unwrap());
        assert_eq!(k & (K_BACK | K_ROUND | K_VEND), K_ROUND | K_VEND);
    }

    #[test]
    fn vclass_roundtrip() {
        let v = vclass(AOR_AR, CAUS_IT, PASS_IN);
        assert_eq!(v_aor(v), AOR_AR);
        assert_eq!(v_caus(v), CAUS_IT);
        assert_eq!(v_pass(v), PASS_IN);
    }
}
