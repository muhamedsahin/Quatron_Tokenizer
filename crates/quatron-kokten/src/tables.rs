//! Derlenmiş düz tablolar.
//!
//! Söz varlığı, ek grafiği ve ses kuralları başlangıçta bir kez işlenip düz
//! dizilere (struct-of-arrays) dönüştürülür. Arama döngüsü yalnız bu dizileri
//! okur; hiçbir ses kuralı çalışma anında yeniden hesaplanmaz. CPU araması ile
//! GPU çekirdeği **aynı** dizileri kullanır, bu yüzden aynı sonucu verir.

use crate::trie::DaTrie;
use crate::grammar::{self, Graph, NUM_STATES};
use crate::lexicon::Lexicon;
use crate::morph::{self, first_class, NUM_MORPHS};
use crate::phon;
use rustc_hash::FxHashMap;

#[derive(Clone, Debug, Default)]
pub struct Tables {
    // ---- kök ağacı ----
    pub trie: DaTrie,
    /// Ağaç değeri → değişke aralığı.
    pub vr_start: Vec<u32>,
    pub vr_len: Vec<u16>,

    // ---- kök değişkeleri (ağaç anahtarına göre sıralı) ----
    pub v_entry: Vec<u32>,
    pub v_len: Vec<u8>,
    pub v_state: Vec<u8>,
    pub v_key: Vec<u8>,
    pub v_vclass: Vec<u8>,
    pub v_mask: Vec<u8>,
    pub v_req: Vec<u8>,
    pub v_forbid: Vec<u8>,
    pub v_cost: Vec<i16>,
    pub v_flags: Vec<u8>,
    pub v_posc: Vec<u8>,

    // ---- ek grafiği ----
    pub st_off: Vec<u16>,
    pub st_final: Vec<i16>,
    pub tr_morph: Vec<u8>,
    pub tr_to: Vec<u8>,
    pub tr_cost: Vec<i16>,
    pub tr_flags: Vec<u8>,

    // ---- ek yüzey dizini ----
    pub m_base: Vec<u32>,
    pub m_shift: Vec<u8>,
    pub m_mask: Vec<u8>,
    pub m_groups: Vec<u8>,
    pub slot_start: Vec<u32>,
    pub slot_count: Vec<u8>,

    // ---- ek yüzeyleri ----
    pub a_off: Vec<u32>,
    pub a_len: Vec<u8>,
    pub a_first: Vec<u8>,
    pub a_key: Vec<u8>,
    pub a_vclass: Vec<u8>,
    pub a_mask: Vec<u8>,
    pub a_req: Vec<u8>,
    pub a_forbid: Vec<u8>,
    pub a_pen: Vec<i16>,
    pub a_morph: Vec<u8>,
    pub a_chars: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ARec {
    surf: Vec<u8>,
    key: u8,
    vclass: u8,
    mask: u8,
    req: u8,
    forbid: u8,
    pen: i16,
    morph: u8,
}

impl Tables {
    pub fn build(lx: &Lexicon, g: &Graph) -> Tables {
        let mut t = Tables::default();

        // ---- değişkeler: yüzeye göre sırala, grupla, ağaca koy ----
        let mut order: Vec<u32> = (0..lx.variants.len() as u32).collect();
        order.sort_by(|&a, &b| {
            let va = &lx.variants[a as usize];
            let vb = &lx.variants[b as usize];
            va.codes.cmp(&vb.codes).then(va.cost.cmp(&vb.cost)).then(a.cmp(&b))
        });
        let mut trie_entries: Vec<(Vec<u8>, i32)> = Vec::new();
        let mut i = 0;
        while i < order.len() {
            let codes = &lx.variants[order[i] as usize].codes;
            let start = t.v_entry.len() as u32;
            let mut j = i;
            while j < order.len() && lx.variants[order[j] as usize].codes == *codes {
                let v = &lx.variants[order[j] as usize];
                t.v_entry.push(v.entry);
                t.v_len.push(v.codes.len().min(255) as u8);
                t.v_state.push(v.state);
                t.v_key.push(v.key);
                t.v_vclass.push(v.vclass);
                t.v_mask.push(v.mask);
                t.v_req.push(v.req);
                t.v_forbid.push(v.forbid);
                t.v_cost.push(v.cost);
                t.v_flags.push(v.flags);
                t.v_posc.push(v.posc);
                j += 1;
            }
            let gid = t.vr_start.len() as i32;
            t.vr_start.push(start);
            t.vr_len.push((j - i) as u16);
            trie_entries.push((codes.to_vec(), gid));
            i = j;
        }
        t.trie = DaTrie::build(&trie_entries);

        // ---- grafik ----
        for s in 0..NUM_STATES {
            t.st_off.push(t.tr_morph.len() as u16);
            t.st_final.push(g.final_cost[s]);
            for tr in &g.trans[s] {
                t.tr_morph.push(tr.morph);
                t.tr_to.push(tr.to);
                t.tr_cost.push(tr.cost);
                t.tr_flags.push(tr.flags);
            }
        }
        t.st_off.push(t.tr_morph.len() as u16);

        // ---- ek yüzeyleri ----
        let mut surf_pool: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        let mut range_pool: FxHashMap<Vec<ARec>, (u32, u8)> = FxHashMap::default();
        t.m_base = vec![0; NUM_MORPHS];
        t.m_shift = vec![0; NUM_MORPHS];
        t.m_mask = vec![0; NUM_MORPHS];
        t.m_groups = vec![0; NUM_MORPHS];
        for m in 1..NUM_MORPHS as u8 {
            let (shift, mask) = morph::class_selector(m);
            t.m_base[m as usize] = t.slot_start.len() as u32;
            t.m_shift[m as usize] = shift;
            t.m_mask[m as usize] = mask;
            t.m_groups[m as usize] = morph::info(m).groups;
            // Sonucu etkileyen anahtar bitleri: uyum, son ses ve (gerekiyorsa) n / özel sınıf.
            let mi = morph::info(m);
            let mut rel: u8 = phon::K_BACK | phon::K_ROUND | phon::K_VEND | phon::K_VLESS;
            if !mi.tpl_pn.is_empty() {
                rel |= phon::K_PN;
            }
            if !mi.tpl_su.is_empty() || !mi.tpl_genm.is_empty() || !mi.tpl_pron.is_empty() {
                rel |= phon::K_SPEC;
            }
            let base = t.m_base[m as usize] as usize;
            for cls in 0..=(mask as u32) {
                for key in 0..256u32 {
                    let rkey = (key as u8 & rel) as usize;
                    if rkey != key as usize {
                        let src = base + rkey + ((cls as usize) << 8);
                        let (s0, c0) = (t.slot_start[src], t.slot_count[src]);
                        t.slot_start.push(s0);
                        t.slot_count.push(c0);
                        continue;
                    }
                    let allos = morph::realize(m, key as u8, cls as u8);
                    let recs: Vec<ARec> = allos
                        .iter()
                        .map(|a| ARec {
                            surf: a.surface.to_vec(),
                            key: morph::key_after(key as u8, m, &a.surface),
                            vclass: morph::vclass_after(m, &a.surface),
                            mask: a.next_mask,
                            req: a.req,
                            forbid: a.forbid,
                            pen: a.penalty,
                            morph: m,
                        })
                        .collect();
                    let (start, count) = match range_pool.get(&recs) {
                        Some(&r) => r,
                        None => {
                            let start = t.a_off.len() as u32;
                            for r in &recs {
                                let off = match surf_pool.get(&r.surf) {
                                    Some(&o) => o,
                                    None => {
                                        let o = t.a_chars.len() as u32;
                                        t.a_chars.extend_from_slice(&r.surf);
                                        surf_pool.insert(r.surf.clone(), o);
                                        o
                                    }
                                };
                                t.a_off.push(off);
                                t.a_len.push(r.surf.len() as u8);
                                t.a_first.push(first_class(r.surf[0]));
                                t.a_key.push(r.key);
                                t.a_vclass.push(r.vclass);
                                t.a_mask.push(r.mask);
                                t.a_req.push(r.req);
                                t.a_forbid.push(r.forbid);
                                t.a_pen.push(r.pen);
                                t.a_morph.push(r.morph);
                            }
                            let v = (start, recs.len() as u8);
                            range_pool.insert(recs, v);
                            v
                        }
                    };
                    t.slot_start.push(start);
                    t.slot_count.push(count);
                }
            }
        }
        t
    }

    /// Bir ekin verilen bağlamdaki yüzey aralığı.
    #[inline(always)]
    pub fn slot(&self, m: u8, key: u8, vclass: u8) -> usize {
        let mi = m as usize;
        let cls = ((vclass >> self.m_shift[mi]) & self.m_mask[mi]) as usize;
        self.m_base[mi] as usize + key as usize + (cls << 8)
    }

    #[inline(always)]
    pub fn allo_surface(&self, a: usize) -> &[u8] {
        let o = self.a_off[a] as usize;
        &self.a_chars[o..o + self.a_len[a] as usize]
    }

    /// Tam anahtarla değişke aralığı.
    #[inline]
    pub fn variants_exact(&self, codes: &[u8]) -> Option<std::ops::Range<usize>> {
        let gid = self.trie.exact(codes)? as usize;
        let s = self.vr_start[gid] as usize;
        Some(s..s + self.vr_len[gid] as usize)
    }

    /// Derlenmiş dilbilgisinin içerik özeti (SHA-256, onaltılık).
    ///
    /// Sözlük değişkeleri, ek grafiği ve ek yüzey tabloları kapsanır. CPU ve GPU
    /// aynı özetli tablolarla çalışır; manifestolarda `grammar_hash` olarak yer alır.
    pub fn content_hash(&self) -> String {
        let mut d = crate::hash::Digest::new();
        d.str("kokten2-tables-v1");
        d.slice(&self.trie.mask).slice(&self.trie.first).slice(&self.trie.value);
        d.slice(&self.vr_start).slice(&self.vr_len);
        d.slice(&self.v_entry).slice(&self.v_len).slice(&self.v_state).slice(&self.v_key);
        d.slice(&self.v_vclass).slice(&self.v_mask).slice(&self.v_req).slice(&self.v_forbid);
        d.slice(&self.v_cost).slice(&self.v_flags).slice(&self.v_posc);
        d.slice(&self.st_off).slice(&self.st_final).slice(&self.tr_morph).slice(&self.tr_to);
        d.slice(&self.tr_cost).slice(&self.tr_flags);
        d.slice(&self.m_base).slice(&self.m_shift).slice(&self.m_mask).slice(&self.m_groups);
        d.slice(&self.slot_start).slice(&self.slot_count);
        d.slice(&self.a_off).slice(&self.a_len).slice(&self.a_first).slice(&self.a_key);
        d.slice(&self.a_vclass).slice(&self.a_mask).slice(&self.a_req).slice(&self.a_forbid);
        d.slice(&self.a_pen).slice(&self.a_morph).slice(&self.a_chars);
        d.finish_hex()
    }

    /// GPU'ya yüklenen dizilerin tam bayt toplamı.
    pub fn device_bytes(&self) -> usize {
        fn b<T>(v: &[T]) -> usize {
            std::mem::size_of_val(v)
        }
        b(&self.trie.mask) + b(&self.trie.first) + b(&self.trie.value) + b(&self.vr_start) + b(&self.vr_len)
            + b(&self.v_state) + b(&self.v_key) + b(&self.v_vclass) + b(&self.v_mask) + b(&self.v_req) + b(&self.v_forbid)
            + b(&self.v_cost) + b(&self.v_flags) + b(&self.v_posc) + b(&self.st_off) + b(&self.st_final) + b(&self.tr_morph)
            + b(&self.tr_to) + b(&self.tr_cost) + b(&self.tr_flags) + b(&self.m_base) + b(&self.m_shift) + b(&self.m_mask)
            + b(&self.m_groups) + b(&self.slot_start) + b(&self.slot_count) + b(&self.a_off) + b(&self.a_len) + b(&self.a_first)
            + b(&self.a_key) + b(&self.a_vclass) + b(&self.a_mask) + b(&self.a_req) + b(&self.a_forbid) + b(&self.a_pen)
            + b(&self.a_chars)
    }

    /// Bellek kullanımı (yaklaşık, bayt).
    pub fn memory_bytes(&self) -> usize {
        self.trie.memory_bytes()
            + self.vr_start.len() * 6
            + self.v_entry.len() * 16
            + self.tr_morph.len() * 5
            + self.slot_start.len() * 5
            + self.a_off.len() * 14
            + self.a_chars.len()
    }

    pub fn stats(&self) -> String {
        format!(
            "kök anahtarı: {}, kök değişkesi: {}, durum: {}, geçiş: {}, ek yuvası: {}, ek yüzeyi: {}, bellek: {:.1} MB",
            self.vr_start.len(),
            self.v_entry.len(),
            self.st_final.len(),
            self.tr_morph.len(),
            self.slot_start.len(),
            self.a_off.len(),
            self.memory_bytes() as f64 / 1e6
        )
    }
}

/// Varsayılan tabloları kurar (sözlük + grafik).
pub fn build_default() -> (Lexicon, Tables) {
    let lx = Lexicon::load_default();
    let g = grammar::build();
    let t = Tables::build(&lx, &g);
    (lx, t)
}
