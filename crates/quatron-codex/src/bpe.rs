//! Sıra öncelikli BPE.
//!
//! * Birleştirme sırası = öncelik; eşit sırada en soldaki çift (deterministik).
//! * Birimin tamamı sözlükte bir yüzeyse doğrudan o kimlik verilir (tam eşleşme kısayolu).
//! * Kısa birimler (≤ [`SCAN_MAX`]) sıra önbellekli doğrusal tarama: çift tablosu başta bir kez,
//!   her birleştirmeden sonra yalnız iki komşu için aranır. Uzunlar yığın + bağlı liste: O(n log n).
//!   Birim en çok `block` (256) bayttır; hiçbir yol girdi uzunluğuyla karesel büyümez.
//! * Kısa birimler için iş parçacığı başına sınırlı önbellek ([`set_cache`] ile kapatılabilir).

use crate::vocab::{Vocab, BYTE_BASE};
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, Ordering};

pub const SCAN_MAX: usize = 64;
pub const CACHE_MAX_LEN: usize = 64;
const CACHE_CAP: usize = 1 << 17;

static CACHE_ON: AtomicBool = AtomicBool::new(true);

/// Kısa birim önbelleğini aç/kapat (ölçüm için; sonuçları değiştirmez).
pub fn set_cache(on: bool) {
    CACHE_ON.store(on, Ordering::Relaxed);
}

pub fn cache_enabled() -> bool {
    CACHE_ON.load(Ordering::Relaxed)
}

type Cache = (u64, FxHashMap<Box<[u8]>, Box<[u32]>>);

thread_local! {
    static CACHE: RefCell<Cache> = RefCell::new((0, FxHashMap::default()));
}

/// Bir BPE birimini kodlar; kimlikler `out`un sonuna eklenir.
#[inline]
pub fn encode(v: &Vocab, s: &[u8], out: &mut Vec<u32>) {
    match s.len() {
        0 => return,
        1 => {
            out.push(BYTE_BASE + s[0] as u32);
            return;
        }
        _ => {}
    }
    if let Some(id) = v.get(s) {
        out.push(id);
        return;
    }
    if s.len() <= CACHE_MAX_LEN && CACHE_ON.load(Ordering::Relaxed) {
        CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.0 != v.uid() {
                c.1.clear();
                c.0 = v.uid();
            }
            if let Some(ids) = c.1.get(s) {
                out.extend_from_slice(ids);
                return;
            }
            let n0 = out.len();
            encode_uncached(v, s, out);
            if c.1.len() >= CACHE_CAP {
                c.1.clear();
            }
            c.1.insert(s.into(), out[n0..].into());
        });
        return;
    }
    encode_uncached(v, s, out);
}

/// Önbelleksiz kodlama (testler ve ölçüm).
pub fn encode_uncached(v: &Vocab, s: &[u8], out: &mut Vec<u32>) {
    if s.len() <= SCAN_MAX {
        scan(v, s, out)
    } else {
        heap(v, s, out)
    }
}

const NONE: u32 = u32::MAX;

/// Sıra önbellekli doğrusal tarama: `rank[i]` = `(sym[i], sym[i+1])` çiftinin sırası.
/// Her adımda en küçük sıra (eşitlikte en sol) birleşir; yalnız iki komşu çift yeniden aranır.
fn scan(v: &Vocab, s: &[u8], out: &mut Vec<u32>) {
    let mut n = s.len();
    debug_assert!((2..=SCAN_MAX).contains(&n));
    let mut sym = [0u32; SCAN_MAX];
    let mut rank = [NONE; SCAN_MAX];
    let mut res = [0u32; SCAN_MAX];
    for (i, &b) in s.iter().enumerate() {
        sym[i] = BYTE_BASE + b as u32;
    }
    let pair = |a: u32, b: u32| v.merge(a, b).unwrap_or((NONE, 0));
    for i in 0..n - 1 {
        (rank[i], res[i]) = pair(sym[i], sym[i + 1]);
    }
    while n > 1 {
        let mut bi = 0;
        let mut best = rank[0];
        for (i, &r) in rank[1..n - 1].iter().enumerate() {
            if r < best {
                best = r;
                bi = i + 1;
            }
        }
        if best == NONE {
            break;
        }
        // (bi, bi+1) → bi; bi+1 silinir, sonraki çiftler bir sola kayar
        sym[bi] = res[bi];
        sym.copy_within(bi + 2..n, bi + 1);
        if bi + 2 < n {
            rank.copy_within(bi + 2..n - 1, bi + 1);
            res.copy_within(bi + 2..n - 1, bi + 1);
        }
        n -= 1;
        if bi + 1 < n {
            (rank[bi], res[bi]) = pair(sym[bi], sym[bi + 1]);
        } else {
            rank[bi] = NONE;
        }
        if bi > 0 {
            (rank[bi - 1], res[bi - 1]) = pair(sym[bi - 1], sym[bi]);
        }
    }
    out.extend_from_slice(&sym[..n]);
}

/// Başvuru uygulaması (testler): her adımda bütün çiftler yeniden aranır.
#[cfg(test)]
const NAIVE_MAX: usize = 24;

#[cfg(test)]
fn naive(v: &Vocab, s: &[u8], out: &mut Vec<u32>) {
    let mut sym = [0u32; NAIVE_MAX];
    let mut n = s.len();
    for (i, &b) in s.iter().enumerate() {
        sym[i] = BYTE_BASE + b as u32;
    }
    loop {
        let mut best = u32::MAX;
        let mut bi = usize::MAX;
        let mut br = 0;
        for i in 0..n - 1 {
            if let Some((r, res)) = v.merge(sym[i], sym[i + 1]) {
                if r < best {
                    best = r;
                    bi = i;
                    br = res;
                }
            }
        }
        if bi == usize::MAX {
            break;
        }
        sym[bi] = br;
        sym.copy_within(bi + 2..n, bi + 1);
        n -= 1;
        if n == 1 {
            break;
        }
    }
    out.extend_from_slice(&sym[..n]);
}

const DEAD: u32 = u32::MAX;
const NIL: u32 = u32::MAX;

/// Yığın yolunun yeniden kullanılan çalışma alanı (birim başına ayırma yok).
#[derive(Default)]
struct HeapScratch {
    sym: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    /// (sıra, sol konum, sol sembol, sağ sembol)
    h: BinaryHeap<Reverse<(u32, u32, u32, u32)>>,
}

thread_local! {
    static HEAP_SCRATCH: RefCell<HeapScratch> = RefCell::new(HeapScratch::default());
}

fn heap(v: &Vocab, s: &[u8], out: &mut Vec<u32>) {
    HEAP_SCRATCH.with(|c| match c.try_borrow_mut() {
        Ok(mut w) => heap_in(v, s, out, &mut w),
        // yeniden girişte (olmaması gerekir) geçici alan
        Err(_) => heap_in(v, s, out, &mut HeapScratch::default()),
    })
}

fn heap_in(v: &Vocab, s: &[u8], out: &mut Vec<u32>, w: &mut HeapScratch) {
    let n = s.len();
    let HeapScratch { sym, prev, next, h } = w;
    sym.clear();
    sym.extend(s.iter().map(|&b| BYTE_BASE + b as u32));
    prev.clear();
    prev.extend((0..n as u32).map(|i| if i == 0 { NIL } else { i - 1 }));
    next.clear();
    next.extend((0..n as u32).map(|i| if i + 1 == n as u32 { NIL } else { i + 1 }));
    h.clear();
    for i in 0..n - 1 {
        if let Some((r, _)) = v.merge(sym[i], sym[i + 1]) {
            h.push(Reverse((r, i as u32, sym[i], sym[i + 1])));
        }
    }
    while let Some(Reverse((_, i, a, b))) = h.pop() {
        let iu = i as usize;
        if sym[iu] != a {
            continue;
        }
        let j = next[iu];
        if j == NIL || sym[j as usize] != b {
            continue;
        }
        let (_, res) = v.merge(a, b).expect("yığındaki çift sözlükte");
        sym[iu] = res;
        let k = next[j as usize];
        next[iu] = k;
        if k != NIL {
            prev[k as usize] = i;
        }
        sym[j as usize] = DEAD;
        let p = prev[iu];
        if p != NIL {
            if let Some((r2, _)) = v.merge(sym[p as usize], res) {
                h.push(Reverse((r2, p, sym[p as usize], res)));
            }
        }
        if k != NIL {
            if let Some((r2, _)) = v.merge(res, sym[k as usize]) {
                h.push(Reverse((r2, i, res, sym[k as usize])));
            }
        }
    }
    let mut i = 0u32;
    while i != NIL {
        out.push(sym[i as usize]);
        i = next[i as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::Rng;
    use crate::vocab::protected_atoms;

    /// Küçük yapay sözlük: sık çiftlerden birleştirmeler.
    fn toy() -> Vocab {
        let base = Vocab::base("toy");
        let mut merges: Vec<[u32; 3]> = Vec::new();
        let mut next = base.len() as u32;
        let mut surf: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        let words: &[&[u8]] = &[b"th", b"he", b"the", b"in", b"ing", b"se", b"lf", b"self", b"aa", b"aaaa", b"ab", b"ba"];
        let get = |s: &[u8], surf: &FxHashMap<Vec<u8>, u32>| base.get(s).or_else(|| surf.get(s).copied());
        for w in words {
            // ikiye böl: en uzun bilinen önek + kalan
            let mut done = false;
            for cut in (1..w.len()).rev() {
                if let (Some(a), Some(b)) = (get(&w[..cut], &surf), get(&w[cut..], &surf)) {
                    let r = get(w, &surf).unwrap_or_else(|| {
                        let r = next;
                        next += 1;
                        surf.insert(w.to_vec(), r);
                        r
                    });
                    if !merges.iter().any(|m| m[0] == a && m[1] == b) {
                        merges.push([a, b, r]);
                    }
                    done = true;
                    break;
                }
            }
            assert!(done);
        }
        Vocab::from_parts("toy", crate::vocab::Profile::DEFAULT, &protected_atoms(), &merges, serde_json::Value::Null).unwrap()
    }

    #[test]
    fn naive_scan_and_heap_agree_and_are_lossless() {
        let v = toy();
        let mut rng = Rng::new(7);
        let alpha = b"thesilfngab ";
        for _ in 0..6000 {
            let n = rng.below(80) as usize + 2;
            let s: Vec<u8> = (0..n).map(|_| alpha[rng.below(alpha.len() as u64) as usize]).collect();
            let (mut a, mut b) = (Vec::new(), Vec::new());
            if n <= NAIVE_MAX {
                naive(&v, &s, &mut a);
            } else {
                a.clear();
            }
            heap(&v, &s, &mut b);
            if n <= NAIVE_MAX {
                assert_eq!(a, b, "{:?}", String::from_utf8_lossy(&s));
            }
            if n <= SCAN_MAX {
                let mut c = Vec::new();
                scan(&v, &s, &mut c);
                assert_eq!(c, b, "scan {:?}", String::from_utf8_lossy(&s));
            }
            assert_eq!(v.decode(&b), s);
            let mut c = Vec::new();
            encode(&v, &s, &mut c);
            assert_eq!(v.decode(&c), s);
        }
        let mut o = Vec::new();
        heap(&v, b"aaaaa", &mut o);
        assert_eq!(v.decode(&o[..1]), b"aaaa", "eşit sırada en sol");
        let mut o2 = Vec::new();
        scan(&v, b"aaaaa", &mut o2);
        assert_eq!(o2, o, "scan: eşit sırada en sol");
    }

    /// Gerçek 32K sözlükte üç uygulama aynı sonucu verir (kod benzeri rastgele birimler).
    #[test]
    fn implementations_agree_on_builtin_vocab() {
        let v = Vocab::builtin_owned();
        let mut rng = Rng::new(11);
        let alpha: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJ_0123456789 ()[]{}.,;:=+-*/<>\"'#\n\t";
        for _ in 0..20000 {
            let n = rng.below(120) as usize + 2;
            let s: Vec<u8> = (0..n)
                .map(|_| if rng.below(16) == 0 { rng.below(256) as u8 } else { alpha[rng.below(alpha.len() as u64) as usize] })
                .collect();
            let mut h = Vec::new();
            heap(&v, &s, &mut h);
            assert_eq!(v.decode(&h), s);
            if n <= SCAN_MAX {
                let mut c = Vec::new();
                scan(&v, &s, &mut c);
                assert_eq!(c, h, "{:?}", String::from_utf8_lossy(&s));
            }
            if n <= NAIVE_MAX {
                let mut a = Vec::new();
                naive(&v, &s, &mut a);
                assert_eq!(a, h);
            }
        }
    }
}
