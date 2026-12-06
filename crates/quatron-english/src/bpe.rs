//! Sıra öncelikli, **sınır kısıtlı** BPE.
//!
//! * Birleştirme sırası = öncelik; eşit sırada en soldaki çift (deterministik).
//! * `bmask` biti `k` (1 ≤ k < 64): birimin `k`. baytında sert kök|ek sınırı. Sınırı aşan çift
//!   yalnız birimde iki sembol kaldığında (sonuç bütün parçayı kapsar) birleşebilir; böylece
//!   `play·ing` ya da tek token ` playing` olur ama hiçbir zaman `pla·ying` olmaz.
//!   Eğitici ([`crate::train`]) aynı kuralı uygular.
//! * Kısa birimler (≤ [`SCAN_MAX`]) sıra önbellekli doğrusal tarama; uzunlar (yalnız sınırsız)
//!   yığın + bağlı liste: O(n log n). Hiçbir yol girdi uzunluğuyla karesel büyümez.

use crate::vocab::{Vocab, BYTE_BASE};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub const SCAN_MAX: usize = 64;

/// Bir BPE birimini kodlar; kimlikler `out`un sonuna eklenir.
#[inline]
pub fn encode(v: &Vocab, s: &[u8], bmask: u64, out: &mut Vec<u32>) {
    match s.len() {
        0 => {}
        1 => out.push(BYTE_BASE + s[0] as u32),
        n if n <= SCAN_MAX => scan(v, s, bmask, out),
        _ => {
            debug_assert_eq!(bmask, 0, "uzun birimde sınır yok");
            heap(v, s, out)
        }
    }
}

const NONE: u32 = u32::MAX;

/// Sıra önbellekli doğrusal tarama: `rank[i]` = `(sym[i], sym[i+1])` çiftinin sırası
/// (sınırı aşıyorsa ve ikiden çok sembol varsa `NONE`).
fn scan(v: &Vocab, s: &[u8], bmask: u64, out: &mut Vec<u32>) {
    let mut n = s.len();
    debug_assert!((2..=SCAN_MAX).contains(&n));
    let mut sym = [0u32; SCAN_MAX];
    let mut pos = [0u8; SCAN_MAX];
    let mut rank = [NONE; SCAN_MAX];
    let mut res = [0u32; SCAN_MAX];
    for (i, &b) in s.iter().enumerate() {
        sym[i] = BYTE_BASE + b as u32;
        pos[i] = i as u8;
    }
    let pair = |a: u32, b: u32| v.merge(a, b).unwrap_or((NONE, 0));
    // `j` sembolünün başı sınırda mı?
    let cut = |p: u8| bmask >> p & 1 == 1;
    let eval = |sym: &[u32; SCAN_MAX], pos: &[u8; SCAN_MAX], i: usize, n: usize| -> (u32, u32) {
        if n > 2 && cut(pos[i + 1]) {
            (NONE, 0)
        } else {
            pair(sym[i], sym[i + 1])
        }
    };
    for i in 0..n - 1 {
        (rank[i], res[i]) = eval(&sym, &pos, i, n);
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
        pos.copy_within(bi + 2..n, bi + 1);
        if bi + 2 < n {
            rank.copy_within(bi + 2..n - 1, bi + 1);
            res.copy_within(bi + 2..n - 1, bi + 1);
        }
        n -= 1;
        // `n == 2` olduğunda kalan tek çift (0) aşağıda her durumda yeniden değerlendirilir ve
        // `eval` sınır muafiyetini uygular (bütün parçayı kapsayan birleştirme)
        if bi + 1 < n {
            (rank[bi], res[bi]) = eval(&sym, &pos, bi, n);
        } else {
            rank[bi] = NONE;
        }
        if bi > 0 {
            (rank[bi - 1], res[bi - 1]) = eval(&sym, &pos, bi - 1, n);
        }
    }
    out.extend_from_slice(&sym[..n]);
}

/// Başvuru uygulaması (testler): her adımda bütün uygun çiftler yeniden aranır.
#[cfg(test)]
pub(crate) fn naive(v: &Vocab, s: &[u8], bmask: u64) -> Vec<u32> {
    let mut sym: Vec<(u32, usize)> = s.iter().enumerate().map(|(i, &b)| (BYTE_BASE + b as u32, i)).collect();
    loop {
        let n = sym.len();
        if n < 2 {
            break;
        }
        let mut best = (u32::MAX, usize::MAX, 0u32);
        for i in 0..n - 1 {
            if n > 2 && bmask >> sym[i + 1].1 & 1 == 1 {
                continue;
            }
            if let Some((r, res)) = v.merge(sym[i].0, sym[i + 1].0) {
                if r < best.0 {
                    best = (r, i, res);
                }
            }
        }
        if best.1 == usize::MAX {
            break;
        }
        let i = best.1;
        sym[i].0 = best.2;
        sym.remove(i + 1);
    }
    sym.into_iter().map(|x| x.0).collect()
}

const DEAD: u32 = u32::MAX;
const NIL: u32 = u32::MAX;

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
    use crate::vocab::Profile;
    use rustc_hash::FxHashMap;

    /// Küçük yapay sözlük: verilen yüzeyler için birleştirmeler (en uzun bilinen önek + kalan).
    pub(crate) fn toy(words: &[&[u8]]) -> Vocab {
        let base = Vocab::base("toy");
        let mut merges: Vec<[u32; 3]> = Vec::new();
        let mut next = base.len() as u32;
        let mut surf: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        let get = |s: &[u8], surf: &FxHashMap<Vec<u8>, u32>| base.get(s).or_else(|| surf.get(s).copied());
        for w in words {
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
                    break;
                }
            }
        }
        Vocab::from_parts("toy", Profile::SegV1, &merges, &[], serde_json::Value::Null).unwrap()
    }

    fn toy_default() -> Vocab {
        toy(&[
            b"th",
            b"he",
            b"the",
            b"in",
            b"ng",
            b"ing",
            b"pl",
            b"ay",
            b"play",
            b"yi",
            b"ying",
            b"lay",
            b"aa",
            b"aaaa",
            b"ab",
            b"ba",
            b" play",
            b" playing",
            b"se",
            b"lf",
        ])
    }

    #[test]
    fn scan_heap_and_naive_agree_and_are_lossless() {
        let v = toy_default();
        let mut rng = Rng::new(7);
        let alpha = b"theplayingsfab ";
        for _ in 0..6000 {
            let n = rng.below(80) as usize + 2;
            let s: Vec<u8> = (0..n).map(|_| alpha[rng.below(alpha.len() as u64) as usize]).collect();
            let mut h = Vec::new();
            heap(&v, &s, &mut h);
            assert_eq!(v.decode(&h), s);
            if n <= SCAN_MAX {
                let mut c = Vec::new();
                scan(&v, &s, 0, &mut c);
                assert_eq!(c, h, "scan {:?}", String::from_utf8_lossy(&s));
                assert_eq!(naive(&v, &s, 0), h);
                // rastgele sınırlarla scan = naive
                let mask = rng.next_u64() & ((1u64 << n.min(63)) - 2);
                let mut c2 = Vec::new();
                scan(&v, &s, mask, &mut c2);
                assert_eq!(c2, naive(&v, &s, mask), "maske {mask:b} {:?}", String::from_utf8_lossy(&s));
                assert_eq!(v.decode(&c2), s);
            }
        }
    }

    #[test]
    fn boundary_blocks_cross_merges_but_allows_whole_piece() {
        let v = toy_default();
        let toks = |s: &[u8], m: u64| {
            let mut o = Vec::new();
            encode(&v, s, m, &mut o);
            o.iter().map(|&i| String::from_utf8_lossy(v.surface(i)).into_owned()).collect::<Vec<_>>()
        };
        // sınırsız: "playing" → "pla" + "ying" olabilir; sınırla kök görünür kalır
        let free = toks(b"xplaying", 0);
        assert_eq!(free.concat(), "xplaying");
        let cut = toks(b"xplaying", 1 << 5);
        let mut at = 0;
        for t in &cut {
            assert!(!(at < 5 && at + t.len() > 5) || cut.len() <= 2, "sınırı aşan token {t:?} {cut:?}");
            at += t.len();
        }
        assert_eq!(cut, ["x", "play", "ing"]);
        // iki sembol kalınca bütün parça birleşebilir
        assert_eq!(toks(b" playing", 1 << 5), [" playing"]);
    }
}
