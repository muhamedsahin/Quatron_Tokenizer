//! Hızlı (kriptografik olmayan) bayt özeti ve içerik özetleri.
//!
//! * [`fast_hash`] — önbellek ve sözlük dizini için sabit tohumlu, 8 baytlık
//!   okumalarla çalışan çarpma-karıştırma özeti. Sonuç süreçten sürece aynıdır.
//! * [`Digest`] — SHA-256 sarmalayıcısı. Sözlük, dilbilgisi tabloları, plan ve
//!   parça dosyaları için içerik kimliği üretir (manifesto ve devam ettirme).

use sha2::{Digest as _, Sha256};

const K0: u64 = 0xa076_1d64_78bd_642f;
const K1: u64 = 0xe703_7ed1_a0b4_28db;
const K2: u64 = 0x8ebc_6af0_9c88_c6e3;

#[inline(always)]
fn mix(a: u64, b: u64) -> u64 {
    let r = (a as u128).wrapping_mul(b as u128);
    (r as u64) ^ ((r >> 64) as u64)
}

#[inline(always)]
fn read8(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[inline(always)]
fn read4(b: &[u8], i: usize) -> u64 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as u64
}

/// Kısa bayt dizileri için hızlı özet (wyhash ailesinden sadeleştirilmiş).
#[inline]
pub fn fast_hash(b: &[u8]) -> u64 {
    fast_hash_seeded(b, 0)
}

/// Tohumlu hızlı özet. `seed` ile aynı anahtar uzayında farklı ad alanları açılır
/// (ör. önünde birleşmiş boşluk olan ve olmayan öbek).
#[inline]
pub fn fast_hash_seeded(b: &[u8], seed: u64) -> u64 {
    let n = b.len();
    let mut s = seed ^ K0 ^ (n as u64).wrapping_mul(K1);
    let (a, c);
    if n <= 16 {
        if n >= 4 {
            let q = (n >> 3) << 2;
            a = (read4(b, 0) << 32) | read4(b, q);
            c = (read4(b, n - 4) << 32) | read4(b, n - 4 - q);
        } else if n > 0 {
            a = ((b[0] as u64) << 16) | ((b[n >> 1] as u64) << 8) | b[n - 1] as u64;
            c = 0;
        } else {
            a = 0;
            c = 0;
        }
    } else {
        let mut i = 0;
        let mut s1 = s;
        while i + 16 < n {
            s = mix(read8(b, i) ^ K1, read8(b, i + 8) ^ s);
            s1 = mix(s1 ^ K2, s);
            i += 16;
        }
        s ^= s1;
        a = read8(b, n - 16);
        c = read8(b, n - 8);
    }
    mix(K1 ^ (n as u64), mix(a ^ K1, c ^ s))
}

/// SHA-256 içerik özeti oluşturucusu.
#[derive(Clone, Default)]
pub struct Digest(Sha256);

impl Digest {
    pub fn new() -> Self {
        Digest(Sha256::new())
    }
    #[inline]
    pub fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.0.update((b.len() as u64).to_le_bytes());
        self.0.update(b);
        self
    }
    #[inline]
    pub fn raw(&mut self, b: &[u8]) -> &mut Self {
        self.0.update(b);
        self
    }
    pub fn str(&mut self, s: &str) -> &mut Self {
        self.bytes(s.as_bytes())
    }
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.0.update(v.to_le_bytes());
        self
    }
    /// Sabit genişlikli tamsayı dizisi (küçük endian, uzunluk önekli).
    pub fn slice<T: LeBytes>(&mut self, v: &[T]) -> &mut Self {
        self.0.update((v.len() as u64).to_le_bytes());
        let mut buf = Vec::with_capacity(v.len() * T::WIDTH);
        for x in v {
            x.extend_le(&mut buf);
        }
        self.0.update(&buf);
        self
    }
    pub fn finish(self) -> [u8; 32] {
        self.0.finalize().into()
    }
    pub fn finish_hex(self) -> String {
        hex(&self.finish())
    }
}

/// Küçük endian serileştirilebilen sabit genişlikli tür.
pub trait LeBytes: Copy {
    const WIDTH: usize;
    fn extend_le(self, out: &mut Vec<u8>);
}

macro_rules! le_impl {
    ($($t:ty),*) => {$(
        impl LeBytes for $t {
            const WIDTH: usize = std::mem::size_of::<$t>();
            #[inline]
            fn extend_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }
    )*};
}
le_impl!(u8, i8, u16, i16, u32, i32, u64, i64);

/// Tek seferlik SHA-256 (onaltılık).
pub fn sha256_hex(b: &[u8]) -> String {
    hex(Sha256::digest(b).as_slice())
}

pub fn hex(b: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        s.push(H[(x >> 4) as usize] as char);
        s.push(H[(x & 15) as usize] as char);
    }
    s
}

pub fn unhex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_hash_is_stable_and_spreads() {
        assert_eq!(fast_hash(b"kitap"), fast_hash(b"kitap"));
        assert_ne!(fast_hash(b"kitap"), fast_hash(b"kitab"));
        assert_ne!(fast_hash_seeded(b"ev", 0), fast_hash_seeded(b"ev", 1));
        let mut set = std::collections::HashSet::new();
        for i in 0..100_000u32 {
            set.insert(fast_hash(format!("sözcük{i}").as_bytes()));
        }
        assert_eq!(set.len(), 100_000);
        for n in 0..40 {
            let v: Vec<u8> = (0..n as u8).collect();
            let _ = fast_hash(&v);
        }
    }

    #[test]
    fn sha256_known() {
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
