//! Çözüm araması: kök ağacı + ek grafiği üzerinde açık yığınlı derinlik öncelikli arama.
//!
//! Özyineleme kullanılmaz; her çerçeve sabit boyutludur. Bu yapı GPU
//! çekirdeğine (`gpu/kernel.cu`) birebir taşınmıştır. `best` kipi ile çekirdek
//! aynı sırayla aynı adayları dener ve eşitlikte ilk bulunanı seçer; bu sayede
//! CPU ve GPU sonuçları bit düzeyinde aynıdır.

use crate::grammar::{CONFIRMED_DERIV_COST, NEG_BOUND, NOT_FINAL, TF_DERIV, TF_VERBAL_OUT};
use crate::lexicon::{POSC_NOMINAL, POSC_VERBAL, VF_ABBR, VF_COMMON, VF_NONSTD, VF_OPAQUE, VF_PROPER};
use crate::morph::NX_E;
use crate::tables::Tables;
use smallvec::SmallVec;

pub const MAX_DEPTH: usize = 20;
pub const MAX_STEPS: u32 = 60_000;
/// Büyük harfle yazılmamış özel ad/kısaltma cezası.
pub const CAP_PENALTY: i32 = 300;

/// Büyük harf bilgisi.
pub const CAP_FIRST: u8 = 1;
pub const CAP_ALL: u8 = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub morph: u8,
    /// Ekin bittiği kod konumu (dışlayıcı).
    pub end: u8,
}

/// Ham çözüm: kök değişkesi + ek adımları.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Raw {
    /// Değişke indeksi (`u32::MAX` = sentetik/tahmini kök).
    pub variant: u32,
    pub root_end: u8,
    pub steps: SmallVec<[Step; 12]>,
    pub cost: i32,
}

/// Aramanın başlangıç noktası.
#[derive(Clone, Copy, Debug)]
pub struct Start {
    pub variant: u32,
    pub pos: u8,
    pub state: u8,
    pub key: u8,
    pub vclass: u8,
    pub mask: u8,
    pub req: u8,
    pub forbid: u8,
    pub cost: i32,
}

#[derive(Clone, Copy)]
struct Frame {
    pos: u8,
    key: u8,
    vclass: u8,
    mask: u8,
    req: u8,
    forbid: u8,
    cost: i32,
    next_t: u16,
    tend: u16,
    cur_t: u16,
    ai: u32,
    aend: u32,
}

/// Toplayıcı kipi.
///
/// `All` kipinin anlamı v1 ile birebir aynıdır; v2 yalnız `dropped` sayacını
/// ekler: tampon (`4 × max`) dolduğu için kabul edilmeyen, pencere içindeki
/// çözüm sayısı. Sıfırdan büyükse aday listesi **eksik** sayılır. GPU top-k
/// çekirdeği bu toplayıcının adım adım aynısıdır.
pub enum Collect<'a> {
    /// Yalnız en iyi çözüm.
    Best(&'a mut Option<Raw>),
    /// En iyiye `margin` uzaklıktaki tüm çözümler (en çok `4 × max` tampon).
    All { out: &'a mut Vec<Raw>, margin: i32, max: usize, best: i32, dropped: u32 },
}

impl Collect<'_> {
    #[inline]
    fn bound(&self) -> i32 {
        match self {
            Collect::Best(b) => b.as_ref().map(|r| r.cost).unwrap_or(i32::MAX),
            Collect::All { margin, best, .. } => best.saturating_add(*margin + 1),
        }
    }
    #[inline]
    fn record(&mut self, variant: u32, root_end: u8, steps: &[Step], cost: i32) {
        match self {
            Collect::Best(b) => {
                if b.as_ref().map(|r| cost < r.cost).unwrap_or(true) {
                    **b = Some(Raw { variant, root_end, steps: steps.iter().copied().collect(), cost });
                }
            }
            Collect::All { out, margin, max, best, dropped } => {
                if cost < *best {
                    *best = cost;
                    let lim = cost + *margin;
                    out.retain(|r| r.cost <= lim);
                }
                if cost <= *best + *margin {
                    if out.len() < *max * 4 {
                        out.push(Raw { variant, root_end, steps: steps.iter().copied().collect(), cost });
                    } else {
                        *dropped += 1;
                    }
                }
            }
        }
    }
}

/// Toplu aday araması sonucu (CPU kanonik referansı; GPU top-k bununla birebir eşleşir).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TopK {
    /// Maliyete göre sıralı (kararlı), ardışık özdeşleri ayıklanmış, `max` ile kesilmiş adaylar.
    pub cands: Vec<Raw>,
    /// Adım bütçesi tükendi mi?
    pub exhausted: bool,
    /// Tampon taşması nedeniyle düşen pencere içi çözüm var mı?
    pub overflow: bool,
}

impl TopK {
    /// Arama bütçesi ve tampon sınırına takılmadan tamamlandı mı?
    #[inline]
    pub fn complete(&self) -> bool {
        !self.exhausted && !self.overflow
    }
}

/// Sözlükteki bir gövde türetimi doğruluyor mu? Doğruluyorsa o girdinin en
/// düşük maliyeti döner.
#[inline]
pub fn confirmed(t: &Tables, stem: &[u8], verbal: bool) -> Option<i32> {
    let r = t.variants_exact(stem)?;
    let want = if verbal { POSC_VERBAL } else { POSC_NOMINAL };
    let mut best: Option<i32> = None;
    for v in r {
        if t.v_posc[v] == want
            && t.v_req[v] == 0
            && t.v_forbid[v] == 0
            && t.v_flags[v] & (VF_NONSTD | VF_PROPER | VF_ABBR | VF_OPAQUE) == 0
        {
            let c = t.v_cost[v] as i32;
            best = Some(best.map_or(c, |b: i32| b.min(c)));
        }
    }
    best
}

/// Türetim doğrulama kipi: yok.
pub const CONFIRM_NONE: u8 = 0;
/// Yalnız ad/sıfat yapan türetimler (her sözlük kökü).
pub const CONFIRM_NOMINAL: u8 = 1;
/// Tüm türetimler (sık kökler: `iş+le`, `seç+im`).
pub const CONFIRM_ALL: u8 = 2;

/// Yaygın olmayan köklerde doğrulama için en kısa kök (rastlantısal
/// eşleşmeleri önler: a+cı, de+li, es+ki).
pub const MIN_CONFIRM_ROOT: usize = 3;

/// Kök değişkesi için doğrulama kipi.
#[inline]
pub fn confirm_mode(flags: u8, root_len: usize) -> u8 {
    if flags & (VF_PROPER | VF_ABBR) != 0 {
        CONFIRM_NONE
    } else if flags & VF_COMMON != 0 {
        CONFIRM_ALL
    } else if root_len >= MIN_CONFIRM_ROOT {
        CONFIRM_NOMINAL
    } else {
        CONFIRM_NONE
    }
}

/// Bir başlangıçtan derinlik öncelikli arama.
///
/// `w` sözcüğün kodları, `confirm` türetim gövdelerinin sözlükle doğrulanma
/// kipi ([`CONFIRM_NONE`], [`CONFIRM_NOMINAL`], [`CONFIRM_ALL`]).
pub fn dfs(t: &Tables, w: &[u8], st: Start, confirm: u8, col: &mut Collect, steps_budget: &mut u32) {
    let n = w.len();
    let mut path: [Step; MAX_DEPTH] = [Step::default(); MAX_DEPTH];
    let mut stack: [Frame; MAX_DEPTH + 1] = [Frame {
        pos: 0,
        key: 0,
        vclass: 0,
        mask: 0,
        req: 0,
        forbid: 0,
        cost: 0,
        next_t: 0,
        tend: 0,
        cur_t: 0,
        ai: 0,
        aend: 0,
    }; MAX_DEPTH + 1];
    let mut sp: usize = 0;

    // kök çerçevesi
    let s0 = st.state as usize;
    stack[0] = Frame {
        pos: st.pos,
        key: st.key,
        vclass: st.vclass,
        mask: st.mask,
        req: st.req,
        forbid: st.forbid,
        cost: st.cost,
        next_t: t.st_off[s0],
        tend: t.st_off[s0 + 1],
        cur_t: 0,
        ai: 0,
        aend: 0,
    };
    if st.pos as usize == n {
        let fc = t.st_final[s0];
        if fc != NOT_FINAL && st.mask & NX_E != 0 && st.req == 0 {
            let total = st.cost + fc as i32;
            if total < col.bound() {
                col.record(st.variant, st.pos, &path[..0], total);
            }
        }
        return;
    }

    loop {
        if *steps_budget == 0 {
            return;
        }
        *steps_budget -= 1;
        let f = &mut stack[sp];
        if f.ai < f.aend {
            let a = f.ai as usize;
            f.ai += 1;
            let pos = f.pos as usize;
            let len = t.a_len[a] as usize;
            if pos + len > n || t.a_first[a] & f.mask == 0 {
                continue;
            }
            let off = t.a_off[a] as usize;
            if w[pos..pos + len] != t.a_chars[off..off + len] {
                continue;
            }
            let ti = f.cur_t as usize;
            let mut cost = f.cost + t.tr_cost[ti] as i32 + t.a_pen[a] as i32;
            let tf = t.tr_flags[ti];
            // Sözlükselleşmiş türetim: yaygın taban + en az iki harfli yapım eki.
            // Türetim yolu, sözlükteki bütün girdiden hiçbir zaman daha pahalı
            // değildir ve eşitlikte türetim yapısı (kök + ek) tercih edilir.
            let allow = confirm == CONFIRM_ALL || (confirm == CONFIRM_NOMINAL && tf & TF_VERBAL_OUT == 0);
            if allow && tf & TF_DERIV != 0 && len >= 2 {
                if let Some(vc) = confirmed(t, &w[..pos + len], tf & TF_VERBAL_OUT != 0) {
                    cost = (f.cost + CONFIRMED_DERIV_COST as i32).min(vc - 1) + t.a_pen[a] as i32;
                }
            }
            if cost - NEG_BOUND >= col.bound() {
                continue;
            }
            if sp >= MAX_DEPTH {
                continue;
            }
            let to = t.tr_to[ti];
            let end = pos + len;
            path[sp] = Step { morph: t.tr_morph[ti], end: end as u8 };
            if end == n {
                // sözcük bitti: son durum mu?
                let fc = t.st_final[to as usize];
                if fc != NOT_FINAL && t.a_mask[a] & NX_E != 0 && t.a_req[a] == 0 {
                    let total = cost + fc as i32;
                    if total < col.bound() {
                        col.record(st.variant, st.pos, &path[..sp + 1], total);
                    }
                }
                continue;
            }
            let ts = to as usize;
            sp += 1;
            stack[sp] = Frame {
                pos: end as u8,
                key: t.a_key[a],
                vclass: t.a_vclass[a],
                mask: t.a_mask[a],
                req: t.a_req[a],
                forbid: t.a_forbid[a],
                cost,
                next_t: t.st_off[ts],
                tend: t.st_off[ts + 1],
                cur_t: 0,
                ai: 0,
                aend: 0,
            };
        } else if f.next_t < f.tend {
            let ti = f.next_t as usize;
            f.next_t += 1;
            f.cur_t = ti as u16;
            let m = t.tr_morph[ti];
            let g = t.m_groups[m as usize];
            if (f.req != 0 && g & f.req == 0) || (f.forbid & g != 0) {
                f.ai = 0;
                f.aend = 0;
                continue;
            }
            let slot = t.slot(m, f.key, f.vclass);
            f.ai = t.slot_start[slot];
            f.aend = f.ai + t.slot_count[slot] as u32;
        } else {
            if sp == 0 {
                return;
            }
            sp -= 1;
        }
    }
}

/// Kök değişkesinin büyük harf cezası.
#[inline]
pub fn cap_penalty(flags: u8, caps: u8) -> i32 {
    if flags & VF_ABBR != 0 {
        if caps & CAP_ALL == 0 {
            return CAP_PENALTY;
        }
        return 0;
    }
    if flags & VF_PROPER != 0 && caps & CAP_FIRST == 0 {
        return CAP_PENALTY;
    }
    0
}

/// Sözlük köklerinden başlayan tüm aramalar.
pub fn search_word(t: &Tables, w: &[u8], caps: u8, col: &mut Collect) -> u32 {
    let mut budget = MAX_STEPS;
    let mut s = 0usize;
    for (i, &c) in w.iter().enumerate() {
        match t.trie.child(s, c) {
            None => break,
            Some(nx) => {
                s = nx;
                let gid = t.trie.value[s];
                if gid < 0 {
                    continue;
                }
                let start = t.vr_start[gid as usize] as usize;
                let len = t.vr_len[gid as usize] as usize;
                for v in start..start + len {
                    let st = Start {
                        variant: v as u32,
                        pos: (i + 1) as u8,
                        state: t.v_state[v],
                        key: t.v_key[v],
                        vclass: t.v_vclass[v],
                        mask: t.v_mask[v],
                        req: t.v_req[v],
                        forbid: t.v_forbid[v],
                        cost: t.v_cost[v] as i32 + cap_penalty(t.v_flags[v], caps),
                    };
                    dfs(t, w, st, confirm_mode(t.v_flags[v], i + 1), col, &mut budget);
                }
            }
        }
    }
    MAX_STEPS - budget
}

/// En iyi çözüm (bağlamsız). GPU çekirdeği bu işlevin birebir karşılığıdır.
pub fn best(t: &Tables, w: &[u8], caps: u8) -> Option<Raw> {
    if w.is_empty() || w.len() > MAX_WORD_CODES {
        return None;
    }
    let mut b = None;
    search_word(t, w, caps, &mut Collect::Best(&mut b));
    b
}

/// En iyiye `margin` uzaklıktaki çözümler, maliyete göre sıralı.
pub fn all(t: &Tables, w: &[u8], caps: u8, margin: i32, max: usize) -> Vec<Raw> {
    topk(t, w, caps, margin, max).cands
}

/// [`all`] ile aynı adaylar ve aramanın tamlık bilgisi.
pub fn topk(t: &Tables, w: &[u8], caps: u8, margin: i32, max: usize) -> TopK {
    if w.is_empty() || w.len() > MAX_WORD_CODES {
        return TopK::default();
    }
    let mut out = Vec::new();
    let mut col = Collect::All { out: &mut out, margin, max, best: i32::MAX, dropped: 0 };
    let used = search_word(t, w, caps, &mut col);
    let dropped = match col {
        Collect::All { dropped, .. } => dropped,
        _ => 0,
    };
    out.sort_by_key(|r| r.cost);
    out.dedup();
    out.truncate(max);
    TopK { cands: out, exhausted: used >= MAX_STEPS, overflow: dropped > 0 }
}

/// Aramanın kabul ettiği en uzun sözcük (alfabe kodu).
pub const MAX_WORD_CODES: usize = 250;
