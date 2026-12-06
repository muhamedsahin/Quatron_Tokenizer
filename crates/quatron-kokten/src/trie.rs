//! Bit maskeli sıkıştırılmış önek ağacı (popcount trie).
//!
//! Alfabe 38 kod olduğundan her düğümün çocuk kümesi tek bir `u64` maskeye
//! sığar. Çocuklar düğüm dizisinde ardışık durur; `c` kodlu çocuğun indeksi
//!
//! ```text
//! first[s] + popcount(mask[s] & ((1 << c) - 1))
//! ```
//!
//! ile tek adımda bulunur (O(1), dallanmasız). Yapı üç düz diziden oluşur ve
//! GPU çekirdeğinde `__popcll` ile aynen kullanılır. Kurulum doğrusal zamanlıdır.

use crate::alphabet::ALPHA;

#[derive(Clone, Debug, Default)]
pub struct DaTrie {
    /// Çocuk kodlarının bit maskesi.
    pub mask: Vec<u64>,
    /// İlk çocuğun düğüm indeksi.
    pub first: Vec<u32>,
    /// Düğümde biten anahtarın değeri (-1 = yok).
    pub value: Vec<i32>,
}

struct Node {
    children: Vec<(u8, u32)>,
    value: i32,
}

impl DaTrie {
    /// (anahtar, değer) çiftlerinden kurar. Aynı anahtarın son değeri geçerlidir.
    pub fn build(entries: &[(Vec<u8>, i32)]) -> DaTrie {
        let mut nodes: Vec<Node> = vec![Node { children: Vec::new(), value: -1 }];
        for (key, val) in entries {
            let mut cur = 0u32;
            for &c in key {
                debug_assert!(c > 0 && (c as usize) < ALPHA);
                let found = nodes[cur as usize].children.iter().find(|(cc, _)| *cc == c).map(|x| x.1);
                cur = match found {
                    Some(n) => n,
                    None => {
                        let id = nodes.len() as u32;
                        nodes.push(Node { children: Vec::new(), value: -1 });
                        nodes[cur as usize].children.push((c, id));
                        id
                    }
                };
            }
            nodes[cur as usize].value = *val;
        }
        for n in nodes.iter_mut() {
            n.children.sort_unstable_by_key(|x| x.0);
        }
        // genişlik öncelikli numaralandırma: kardeşler ardışık
        let total = nodes.len();
        let mut mask = vec![0u64; total];
        let mut first = vec![0u32; total];
        let mut value = vec![-1i32; total];
        let mut order: Vec<u32> = Vec::with_capacity(total); // yeni indeks -> eski düğüm
        order.push(0);
        let mut head = 0usize;
        while head < order.len() {
            let old = order[head] as usize;
            let new = head;
            value[new] = nodes[old].value;
            let mut m = 0u64;
            first[new] = order.len() as u32;
            for &(c, child) in &nodes[old].children {
                m |= 1u64 << c;
                order.push(child);
            }
            mask[new] = m;
            head += 1;
        }
        DaTrie { mask, first, value }
    }

    #[inline(always)]
    pub fn child(&self, s: usize, c: u8) -> Option<usize> {
        let m = self.mask[s];
        let bit = 1u64 << c;
        if m & bit == 0 {
            return None;
        }
        Some(self.first[s] as usize + (m & (bit - 1)).count_ones() as usize)
    }

    /// Tam anahtar araması.
    #[inline]
    pub fn exact(&self, key: &[u8]) -> Option<i32> {
        let mut s = 0usize;
        for &c in key {
            s = self.child(s, c)?;
        }
        let v = self.value[s];
        if v >= 0 {
            Some(v)
        } else {
            None
        }
    }

    /// Anahtarın tüm önek eşleşmeleri: (önek uzunluğu, değer).
    #[inline]
    pub fn prefixes<'a>(&'a self, key: &'a [u8]) -> impl Iterator<Item = (usize, i32)> + 'a {
        let mut s = 0usize;
        let mut i = 0usize;
        let mut done = false;
        std::iter::from_fn(move || {
            while !done && i < key.len() {
                match self.child(s, key[i]) {
                    None => {
                        done = true;
                        return None;
                    }
                    Some(t) => {
                        s = t;
                        i += 1;
                        let v = self.value[s];
                        if v >= 0 {
                            return Some((i, v));
                        }
                    }
                }
            }
            None
        })
    }

    pub fn nodes(&self) -> usize {
        self.mask.len()
    }

    pub fn memory_bytes(&self) -> usize {
        self.mask.len() * 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_and_lookup() {
        let keys: Vec<(Vec<u8>, i32)> = vec![
            (vec![1, 2, 3], 10),
            (vec![1, 2], 11),
            (vec![4], 12),
            (vec![1, 5, 6, 7], 13),
            (vec![2, 2, 2, 2, 2], 14),
            (vec![37, 1], 15),
        ];
        let t = DaTrie::build(&keys);
        for (k, v) in &keys {
            assert_eq!(t.exact(k), Some(*v));
        }
        assert_eq!(t.exact(&[1]), None);
        assert_eq!(t.exact(&[1, 2, 3, 4]), None);
        let p: Vec<_> = t.prefixes(&[1, 2, 3, 9]).collect();
        assert_eq!(p, vec![(2, 11), (3, 10)]);
    }

    #[test]
    fn many_keys() {
        let mut keys = Vec::new();
        let mut x: u64 = 12345;
        for i in 0..20000 {
            let mut k = Vec::new();
            let len = 1 + (i % 9);
            for _ in 0..len {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                k.push(1 + ((x >> 33) % 37) as u8);
            }
            keys.push((k, i as i32));
        }
        let t = DaTrie::build(&keys);
        let mut last = std::collections::HashMap::new();
        for (k, v) in &keys {
            last.insert(k.clone(), *v);
        }
        for (k, v) in &last {
            assert_eq!(t.exact(k), Some(*v));
        }
    }
}
