//! Arena tabanlı öbek önbelleği.
//!
//! Anahtar: (önünde birleşmiş boşluk var mı, boşluksuz öbeğin baytları).
//! Değer: öbeğin token kayıtları ve yazı birimleri.
//!
//! Bellek düzeni isabet başına **iki** bağımlı erişime göre tasarlandı:
//! yuva (özet + konum + uzunluklar tek 24 baytlık kayıtta) → arena (anahtar
//! baytları ve hemen ardından token kayıtları aynı 8 bayt hizalı bölgede).
//! Yazı birimleri ayrı arenadadır; yalnız birim isteyen yazıcılar okur.
//! Giriş başına yığın ayırması yoktur. Bellek bayt bütçesiyle sınırlıdır; bütçe
//! dolunca tablo bir nesil olarak boşaltılır.

use crate::analyzer::UnitKind;
use crate::hash::fast_hash_seeded;

/// Önbellekteki token kaydı (8 bayt).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct TokRec {
    pub id: u32,
    /// Token bayt uzunluğu (birleşmiş boşluk dahil).
    pub len: u16,
    /// Parça türü ve bayrakları (bkz. [`crate::encoder::tk`]).
    pub kind: u8,
    /// Öbek içindeki yazı birimi sırası (`u8::MAX` = birimsiz saf boşluk).
    pub unit: u8,
}

const _: () = assert!(std::mem::size_of::<TokRec>() == 8);

/// Öbek içindeki yazı birimi (öbeğe göre bayt).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitRec {
    pub start: u32,
    pub end: u32,
    /// Taban sonu (kesmeli birimde kesmenin başı).
    pub base_end: u32,
    /// Kesme sonu.
    pub apos_end: u32,
    pub kind: UnitKind,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Slot {
    hash: u64,
    /// Arenadaki başlangıç (8 baytlık sözcük).
    off: u32,
    /// Anahtar uzunluğu; 31. bit = birleşmiş boşluk.
    key_len: u32,
    unit_off: u32,
    /// Token sayısı (0 = boş yuva; her öbek en az bir token üretir).
    ntok: u16,
    nunit: u16,
}

const SLOT_BYTES: usize = std::mem::size_of::<Slot>();

/// Önbellek isabetinde dönen görünüm.
#[derive(Clone, Copy)]
pub struct ChunkView<'a> {
    pub toks: &'a [TokRec],
    pub units: &'a [UnitRec],
}

/// Tek iş parçacığına ait ya da kilit altında paylaşılan öbek tablosu.
pub struct ChunkTable {
    slots: Vec<Slot>,
    mask: usize,
    len: usize,
    words: Vec<u64>,
    units: Vec<UnitRec>,
    budget: usize,
    /// Toplam nesil sıfırlaması sayısı.
    pub resets: u64,
}

#[inline(always)]
fn as_bytes(w: &[u64]) -> &[u8] {
    // SAFETY: u64 dilimi aynı bellek üzerinde 8 kat uzunlukta bayt dilimi olarak okunabilir.
    unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 8) }
}

#[inline(always)]
fn as_toks(w: &[u64]) -> &[TokRec] {
    // SAFETY: TokRec 8 bayt, hizalaması 4 ≤ 8; her u64 tam bir TokRec taşır.
    unsafe { std::slice::from_raw_parts(w.as_ptr() as *const TokRec, w.len()) }
}

impl ChunkTable {
    pub fn new(budget_bytes: usize) -> Self {
        let budget = budget_bytes.max(256 << 10);
        let cap = Self::slot_cap(budget).min(1 << 14);
        ChunkTable { slots: vec![Slot::default(); cap], mask: cap - 1, len: 0, words: Vec::new(), units: Vec::new(), budget, resets: 0 }
    }

    /// Bütçenin en çok dörtte birini yuvalara ayıran 2'nin kuvveti.
    fn slot_cap(budget: usize) -> usize {
        let c = (budget / (SLOT_BYTES * 4)).max(1024);
        if c.is_power_of_two() {
            c
        } else {
            c.next_power_of_two() / 2
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Kullanılan bayt (yaklaşık).
    pub fn used_bytes(&self) -> usize {
        self.slots.len() * SLOT_BYTES + self.words.len() * 8 + self.units.len() * std::mem::size_of::<UnitRec>()
    }

    #[inline]
    pub fn hash_key(space: bool, key: &[u8]) -> u64 {
        fast_hash_seeded(key, space as u64 + 0x5bd1)
    }

    #[inline]
    pub fn get(&self, h: u64, space: bool, key: &[u8]) -> Option<ChunkView<'_>> {
        let want = key.len() as u32 | ((space as u32) << 31);
        let mut i = h as usize & self.mask;
        loop {
            let s = &self.slots[i];
            if s.ntok == 0 {
                return None;
            }
            if s.hash == h && s.key_len == want {
                let kw = key.len().div_ceil(8);
                let o = s.off as usize;
                if &as_bytes(&self.words[o..o + kw])[..key.len()] == key {
                    let t = o + kw;
                    return Some(ChunkView {
                        toks: as_toks(&self.words[t..t + s.ntok as usize]),
                        units: &self.units[s.unit_off as usize..s.unit_off as usize + s.nunit as usize],
                    });
                }
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Ekler (anahtar zaten varsa hiçbir şey yapmaz). Bütçe dolarsa önce boşaltır.
    pub fn insert(&mut self, h: u64, space: bool, key: &[u8], toks: &[TokRec], units: &[UnitRec]) {
        if toks.is_empty() || toks.len() > u16::MAX as usize || units.len() > u16::MAX as usize || key.len() >= 1 << 31 {
            return;
        }
        let kw = key.len().div_ceil(8);
        let add = SLOT_BYTES * 2 + (kw + toks.len()) * 8 + units.len() * std::mem::size_of::<UnitRec>();
        if add * 4 > self.budget {
            return;
        }
        if self.used_bytes() + add > self.budget {
            self.reset();
        }
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let want = key.len() as u32 | ((space as u32) << 31);
        let mut i = h as usize & self.mask;
        loop {
            let s = &self.slots[i];
            if s.ntok == 0 {
                break;
            }
            if s.hash == h && s.key_len == want {
                let o = s.off as usize;
                if &as_bytes(&self.words[o..o + kw])[..key.len()] == key {
                    return;
                }
            }
            i = (i + 1) & self.mask;
        }
        if self.words.len() + kw + toks.len() >= u32::MAX as usize {
            self.reset();
            return;
        }
        let off = self.words.len();
        self.words.resize(off + kw, 0);
        // SAFETY: yeni ayrılan kw sözcüğe en çok kw*8 bayt kopyalanır.
        unsafe {
            std::ptr::copy_nonoverlapping(key.as_ptr(), self.words.as_mut_ptr().add(off) as *mut u8, key.len());
        }
        self.words.extend(toks.iter().map(|t| {
            let mut w = 0u64;
            // SAFETY: TokRec 8 bayttır.
            unsafe { std::ptr::copy_nonoverlapping(t as *const TokRec as *const u8, &mut w as *mut u64 as *mut u8, 8) };
            w
        }));
        let unit_off = self.units.len();
        self.units.extend_from_slice(units);
        self.slots[i] = Slot { hash: h, off: off as u32, key_len: want, unit_off: unit_off as u32, ntok: toks.len() as u16, nunit: units.len() as u16 };
        self.len += 1;
    }

    fn grow(&mut self) {
        let cap = self.slots.len() * 2;
        let mask = cap - 1;
        let mut slots = vec![Slot::default(); cap];
        for s in self.slots.iter().filter(|s| s.ntok != 0) {
            let mut i = s.hash as usize & mask;
            while slots[i].ntok != 0 {
                i = (i + 1) & mask;
            }
            slots[i] = *s;
        }
        self.slots = slots;
        self.mask = mask;
    }

    /// Nesil sıfırlaması (kapasite korunur; dev girdiden kalan fazlalık bırakılır).
    pub fn reset(&mut self) {
        self.resets += 1;
        self.len = 0;
        self.words.clear();
        self.units.clear();
        let keep = (Self::slot_cap(self.budget) / 2).clamp(1024, 1 << 22);
        if self.slots.len() > keep {
            self.slots = vec![Slot::default(); keep];
            self.mask = keep - 1;
        } else {
            self.slots.iter_mut().for_each(|s| *s = Slot::default());
        }
        if self.words.capacity() * 8 > self.budget {
            self.words.shrink_to(self.budget / 32);
        }
        if self.units.capacity() * std::mem::size_of::<UnitRec>() > self.budget {
            self.units.shrink_to(self.budget / 80);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_reset() {
        let mut t = ChunkTable::new(4 << 20);
        let toks = [TokRec { id: 5, len: 3, kind: 0, unit: 0 }, TokRec { id: 9, len: 1, kind: 6, unit: 1 }];
        let units = [UnitRec { start: 0, end: 3, base_end: 3, apos_end: 3, kind: UnitKind::Word }];
        for i in 0..10_000u32 {
            let k = format!("k{i}-uzun-bir-anahtar-{}", i % 7);
            let h = ChunkTable::hash_key(i % 2 == 0, k.as_bytes());
            t.insert(h, i % 2 == 0, k.as_bytes(), &toks, &units);
        }
        let k = "k42-uzun-bir-anahtar-0";
        let h = ChunkTable::hash_key(true, k.as_bytes());
        let v = t.get(h, true, k.as_bytes()).unwrap();
        assert_eq!(v.toks, &toks);
        assert_eq!(v.units, &units);
        let h2 = ChunkTable::hash_key(false, k.as_bytes());
        assert!(t.get(h2, false, k.as_bytes()).is_none());
        assert!(t.used_bytes() <= 4 << 20);
        let mut small = ChunkTable::new(256 << 10);
        for i in 0..50_000u32 {
            let k = format!("sözcük{i}");
            let h = ChunkTable::hash_key(false, k.as_bytes());
            small.insert(h, false, k.as_bytes(), &toks, &units);
        }
        assert!(small.resets > 0);
        assert!(small.used_bytes() <= 256 << 10);
        let k = "sözcük49999";
        assert!(small.get(ChunkTable::hash_key(false, k.as_bytes()), false, k.as_bytes()).is_some());
    }
}
