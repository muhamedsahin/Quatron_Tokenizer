//! Segmentasyon: tarayıcı parçası → (kök|ek sınırlı) BPE → kimlikler.
//!
//! * Parçanın tamamı sözlükte bir yüzeyse doğrudan o kimlik verilir (tam eşleşme kısayolu).
//! * `en-seg-v1` profilinde `Word` parçasının gövdesi (önek karakterinden sonrası)
//!   [`crate::morph::boundary`] ile çözümlenir; bulunan kök|ek konumu sert BPE sınırıdır.
//! * `en-flat-v1` profilinde sınır yoktur (A/B deneyi).
//! * Kısa parçalar (≤ 64 bayt) için iş parçacığı başına sınırlı önbellek: anahtar = parça
//!   baytları + parça türü; sonuç baytların ve sözlüğün saf fonksiyonudur.

use crate::bpe;
use crate::morph::{self, StemCheck};
use crate::scan::{Piece, PieceKind};
use crate::vocab::Vocab;
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Token tüketicisi. `start` belge içi bayt başlangıcı, `len` yüzey uzunluğu.
pub trait TokenSink {
    fn token(&mut self, id: u32, start: u64, len: u32);
}

/// Yalnız kimlik (hızlı yol: gramer maliyeti yok).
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

pub const CACHE_MAX_LEN: usize = 64;
const CACHE_CAP: usize = 1 << 17;

static CACHE_ON: AtomicBool = AtomicBool::new(true);

/// Parça ve sözcük çözümleme önbelleklerini aç/kapat (ölçüm için; sonuçları değiştirmez).
pub fn set_cache(on: bool) {
    CACHE_ON.store(on, Ordering::Relaxed);
}

#[inline]
pub(crate) fn cache_enabled() -> bool {
    CACHE_ON.load(Ordering::Relaxed)
}

type Cache = (u64, FxHashMap<Box<[u8]>, Box<[u32]>>);

thread_local! {
    static CACHE: RefCell<Cache> = RefCell::new((0, FxHashMap::default()));
}

/// `Word` parçasının BPE sınır maskesi (bit `k` = parçanın `k`. baytında kök|ek sınırı).
pub fn boundary_mask(v: &Vocab, bytes: &[u8], kind: PieceKind, prefix: usize) -> u64 {
    if !v.profile().morph() || kind != PieceKind::Word || bytes.len() > bpe::SCAN_MAX || prefix >= bytes.len() {
        return 0;
    }
    let extra = |l: &[u8]| v.is_stem(l);
    let st = StemCheck { extra: &extra };
    match morph::boundary(&bytes[prefix..], &st) {
        Some(c) if prefix + c < 64 => 1u64 << (prefix + c),
        _ => 0,
    }
}

/// Bir parçayı kodlar; kimlikler `out`un sonuna eklenir.
#[inline]
pub fn encode_piece(v: &Vocab, bytes: &[u8], kind: PieceKind, prefix: usize, out: &mut Vec<u32>) {
    if let Some(id) = v.get(bytes) {
        out.push(id);
        return;
    }
    if bytes.len() <= CACHE_MAX_LEN && CACHE_ON.load(Ordering::Relaxed) {
        CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.0 != v.uid() {
                c.1.clear();
                c.0 = v.uid();
            }
            let mut key = [0u8; CACHE_MAX_LEN + 1];
            key[..bytes.len()].copy_from_slice(bytes);
            key[bytes.len()] = kind as u8;
            let key = &key[..bytes.len() + 1];
            if let Some(ids) = c.1.get(key) {
                out.extend_from_slice(ids);
                return;
            }
            let n0 = out.len();
            bpe::encode(v, bytes, boundary_mask(v, bytes, kind, prefix), out);
            if c.1.len() >= CACHE_CAP {
                c.1.clear();
            }
            c.1.insert(key.into(), out[n0..].into());
        });
        return;
    }
    bpe::encode(v, bytes, boundary_mask(v, bytes, kind, prefix), out);
}

/// Parça → token akışı: `sink`e belge içi bayt konumlarıyla verilir.
pub struct PieceEncoder<'a, K: TokenSink> {
    pub vocab: &'a Vocab,
    pub sink: &'a mut K,
    pub scratch: Vec<u32>,
}

impl<K: TokenSink> PieceEncoder<'_, K> {
    #[inline]
    pub fn piece(&mut self, p: &Piece, bytes: &[u8]) {
        self.scratch.clear();
        encode_piece(self.vocab, bytes, p.kind, p.prefix as usize, &mut self.scratch);
        let mut at = p.start;
        for &id in &self.scratch {
            let n = self.vocab.surface_len(id) as u32;
            self.sink.token(id, at, n);
            at += n as u64;
        }
        debug_assert_eq!(at, p.end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vocab::Profile;

    #[test]
    fn mask_only_for_seg_profile_words() {
        let seg = Vocab::base_with("s", Profile::SegV1);
        let flat = Vocab::base_with("f", Profile::FlatV1);
        assert_eq!(boundary_mask(&seg, b" playing", PieceKind::Word, 1), 1 << 5);
        assert_eq!(boundary_mask(&seg, b"(stopped", PieceKind::Word, 1), 1 << 5);
        assert_eq!(boundary_mask(&flat, b" playing", PieceKind::Word, 1), 0);
        assert_eq!(boundary_mask(&seg, b"playing", PieceKind::WordBlock, 0), 0);
        assert_eq!(boundary_mask(&seg, b" string", PieceKind::Word, 1), 0);
        let mut out = Vec::new();
        encode_piece(&seg, b" playing", PieceKind::Word, 1, &mut out);
        assert_eq!(seg.decode(&out), b" playing");
    }
}
