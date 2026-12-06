//! Derlem sayımı, kök sözlüğü çıkarımı ve **sınır kısıtlı** BPE eğitimi.
//!
//! 1. Belgeler tarayıcıdan geçer; parçalar (bayt + tür + önek uzunluğu) paralel ve sıradan
//!    bağımsız sayılır (toplama değişmeli).
//! 2. Kök sözlüğü yalnız eğitim sayımından türetilir: küçük harfli ASCII gövde, ≥ 3 harf, ünlü,
//!    kapalı sınıf değil, sıklık ≥ `stem_min_freq`; en sık `max_stems` kök. Eski yazım gürültüsü
//!    süzülür: çoğunlukla büyük harfle geçen özel adlar, çoğunlukla `'d` kısaltmasıyla geçen gövdeler
//!    (`believ'd`) ve çok daha sık eşi olan e'li/e'siz varyantlar (`classe` ↔ `class`, `wast` ↔
//!    `waste`) kök sayılmaz ([`StemFilter`]).
//! 3. `en-seg-v1`: her parçanın kök|ek sınırı bir kez hesaplanır ([`crate::segment::boundary_mask`]).
//!    Çift uygunluğu kodlayıcıyla aynıdır: kavşak sınırda değilse ya da sözcükte iki sembol kaldıysa.
//! 4. Artımlı çift sayımı + tembel geçersizlemeli yığın: en sık uygun çift (eşitlikte küçük
//!    `(a, b)`) birleşir; sonuç yüzeyi zaten varsa aynı kimlik kullanılır; `size` kimlikte durur.

use crate::error::{EnError, Result};
use crate::lexicon::lexicon;
use crate::scan::{scan_all, PieceKind, ScanState};
use crate::segment::boundary_mask;
use crate::vocab::{Profile, Vocab, BYTE_BASE, N_SPECIAL};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use std::collections::BinaryHeap;

/// Parça sayacı: anahtar = parça baytları + [tür, önek uzunluğu].
#[derive(Default)]
pub struct Counts {
    pub map: FxHashMap<Box<[u8]>, u64>,
    /// Hemen ardından eski yazım `'d` / `’d` kısaltması gelen sözcük gövdeleri (küçük harf):
    /// `believ'd` → `believ`. Bu gövdeler kök sözlüğüne alınmaz ([`derive_stems`]).
    pub elided: FxHashMap<Box<[u8]>, u64>,
    pub bytes: u64,
    pub docs: u64,
}

fn merge_map(dst: &mut FxHashMap<Box<[u8]>, u64>, src: FxHashMap<Box<[u8]>, u64>) {
    let src = if src.len() > dst.len() { std::mem::replace(dst, src) } else { src };
    for (k, v) in src {
        *dst.entry(k).or_insert(0) += v;
    }
}

impl Counts {
    pub fn merge(&mut self, o: Counts) {
        merge_map(&mut self.map, o.map);
        merge_map(&mut self.elided, o.elided);
        self.bytes += o.bytes;
        self.docs += o.docs;
    }

    /// Bir belgenin parçalarını sayar.
    pub fn add_doc(&mut self, bytes: &[u8]) {
        let mut key = Vec::with_capacity(64);
        let mut prev_word: Option<(usize, usize)> = None; // son sözcük gövdesi (başlangıç, bitiş)
        scan_all(bytes, 0, ScanState::default(), |p| {
            let (s, e) = (p.start as usize, p.end as usize);
            if p.kind == PieceKind::Clitic {
                if let Some((ws, we)) = prev_word {
                    let t = &bytes[s..e];
                    if we == s && (t.eq_ignore_ascii_case(b"'d") || t == "’d".as_bytes() || t == "’D".as_bytes()) {
                        let host: Box<[u8]> = bytes[ws..we].to_ascii_lowercase().into();
                        *self.elided.entry(host).or_insert(0) += 1;
                    }
                }
            }
            prev_word = (p.kind == PieceKind::Word).then_some((s + p.prefix as usize, e));
            if p.len() < 2 {
                return;
            }
            key.clear();
            key.extend_from_slice(&bytes[p.start as usize..p.end as usize]);
            key.push(p.kind as u8);
            key.push(p.prefix);
            if let Some(x) = self.map.get_mut(key.as_slice()) {
                *x += 1;
            } else {
                self.map.insert(key.as_slice().into(), 1);
            }
        });
        self.bytes += bytes.len() as u64;
        self.docs += 1;
    }
}

/// Belgeleri paralel sayar.
pub fn count_docs(docs: &[Vec<u8>]) -> Counts {
    docs.par_chunks(256)
        .map(|ch| {
            let mut c = Counts::default();
            for d in ch {
                c.add_doc(d);
            }
            c
        })
        .reduce(Counts::default, |mut a, b| {
            a.merge(b);
            a
        })
}

/// Eğitim ayarları.
#[derive(Clone, Debug, Serialize)]
pub struct TrainConfig {
    /// Hedef sözlük boyutu (kontrol + bayt + birleştirme).
    pub size: u32,
    /// Bu sıklığın altındaki parçalar çift istatistiğine girmez.
    pub min_freq: u64,
    /// Öğrenilen yüzeyin bayt sınırı.
    pub max_token_len: usize,
    pub profile: Profile,
    /// Kök sözlüğü eşiği ve üst sınırı.
    pub stem_min_freq: u64,
    pub max_stems: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig { size: 49152, min_freq: 2, max_token_len: 32, profile: Profile::DEFAULT, stem_min_freq: 3, max_stems: 60000 }
    }
}

/// Eğitim sayımından kök sözlüğü (deterministik sıra).
pub fn derive_stems(counts: &Counts, min_freq: u64, max: usize) -> Vec<String> {
    derive_stems_report(counts, min_freq, max).0
}

/// Kök sözlüğü süzgeci istatistikleri. El sözlüğündeki sözcükler hiçbir süzgeçle atılmaz.
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
pub struct StemFilter {
    /// Çoğunlukla büyük harfle geçen sözcükler (özel adlar: `Carrie`, `Starr`, `Calle`); küçük harf oranı < 1/10.
    pub dropped_capitalized: usize,
    /// Çoğunlukla `'d` kısaltmasıyla geçen gövdeler (`believ'd` → `believ`).
    pub dropped_elided: usize,
    /// Seyrek e'li eşler: `classe` ↔ `class`, `remaine` ↔ `remain` (e'siz biçim ≥ 20× sık ve
    /// ünsüz-ünlü-ünsüzle bitmiyor; `stare` ↔ `star` gibi CVC çiftleri korunur).
    pub dropped_rare_e_variant: usize,
    /// Seyrek e'siz eşler: `wast` ↔ `waste`, `hors` ↔ `horse` (e'li biçim ≥ 10× sık).
    pub dropped_rare_bare_variant: usize,
    /// Seyrek çift ünsüzlü eşler: `sett` ↔ `set` (tek ünsüzlü biçim ≥ 20× sık; `setting` → `set`).
    pub dropped_rare_doubled_variant: usize,
    /// Seyrek `-ie` eşleri: `partie` ↔ `party`, `industrie` ↔ `industry` (`y` biçimi ≥ 20× sık).
    pub dropped_rare_ie_variant: usize,
    /// e'li fiille çakışan çekimli biçimler: `brows` (`brow`+`s`) ↔ `browse`.
    pub dropped_inflected_s: usize,
}

/// [`derive_stems`] + süzgeç istatistikleri.
pub fn derive_stems_report(counts: &Counts, min_freq: u64, max: usize) -> (Vec<String>, StemFilter) {
    let lx = lexicon();
    // küçük harfe katlanmış sözcük → (toplam, yalnız küçük harfli geçiş)
    let mut freq: FxHashMap<String, (u64, u64)> = FxHashMap::default();
    for (k, &c) in &counts.map {
        let n = k.len();
        if PieceKind::from_u8(k[n - 2]) != Some(PieceKind::Word) {
            continue;
        }
        let body = &k[k[n - 1] as usize..n - 2];
        if body.len() < 3 || body.len() > 24 || !body.iter().all(|b| b.is_ascii_alphabetic()) {
            continue;
        }
        // tamamı büyük harf kısaltmalar kök değildir
        if body.iter().all(|b| b.is_ascii_uppercase()) {
            continue;
        }
        let e = freq.entry(String::from_utf8_lossy(body).to_ascii_lowercase()).or_insert((0, 0));
        e.0 += c;
        if body.iter().all(|b| b.is_ascii_lowercase()) {
            e.1 += c;
        }
    }
    let total = |w: &str| freq.get(w).map_or(0, |x| x.0);
    let mut stats = StemFilter::default();
    let mut v: Vec<(String, u64)> = freq
        .iter()
        .filter(|(w, &(c, low))| {
            if c < min_freq || !w.bytes().any(|b| b"aeiouy".contains(&b)) || lx.is_function_word(w) || lx.no_inflect.contains(w.as_str()) {
                return false;
            }
            if lx.class_of(w) != 0 {
                return true;
            }
            // özel adlar ≤ %9 küçük harf (Carrie, Maine, Calle); başlıkta büyük yazılan ortak adlar
            // ≥ %13 (victor, rust, grant) — eşik %10
            if low * 10 < c {
                stats.dropped_capitalized += 1;
                return false;
            }
            if counts.elided.get(w.as_bytes()).is_some_and(|&x| x * 2 >= c) {
                stats.dropped_elided += 1;
                return false;
            }
            if let Some(bare) = w.strip_suffix('e') {
                // kısa CVC çiftleri gerçek e-düşmesidir (star/stare, hop/hope); uzun gövdelerde
                // e'li biçim arkaik ya da yabancıdır (develope, honore, referre)
                let cvc_pair = bare.len() <= 4 && crate::morph::cvc(bare.as_bytes());
                if bare.len() >= 3 && !cvc_pair && total(bare) >= 20 * c {
                    stats.dropped_rare_e_variant += 1;
                    return false;
                }
            }
            if let Some(stem) = w.strip_suffix("ie") {
                if stem.len() >= 3 && total(&format!("{stem}y")) >= 20 * c {
                    stats.dropped_rare_ie_variant += 1;
                    return false;
                }
            }
            if let Some(x) = w.strip_suffix('s') {
                // çekimli biçim e'li fiille çakışıyor: brows (brow+s) ↔ browse
                if !x.ends_with('s') && x.len() >= 3 && total(x) >= min_freq && total(&format!("{w}e")) >= min_freq {
                    stats.dropped_inflected_s += 1;
                    return false;
                }
            }
            if total(&format!("{w}e")) >= 10 * c {
                stats.dropped_rare_bare_variant += 1;
                return false;
            }
            let b = w.as_bytes();
            let n = b.len();
            if n >= 4 && b[n - 1] == b[n - 2] && !b"aeiouy".contains(&b[n - 1]) && {
                let short = &w[..n - 1]; // kapalı sınıf kısa biçim sayılmaz: `butt` ↔ `but` korunur
                !lx.is_function_word(short) && (lx.class_of(short) != 0 || total(short) >= 20 * c)
            } {
                stats.dropped_rare_doubled_variant += 1;
                return false;
            }
            true
        })
        .map(|(w, &(c, _))| (w.clone(), c))
        .collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v.truncate(max);
    let mut s: Vec<String> = v.into_iter().map(|x| x.0).collect();
    s.sort();
    (s, stats)
}

#[inline]
fn key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

struct Word {
    sym: Vec<u32>,
    /// Sembol başlangıç baytları (yalnız sınırlı sözcüklerde dolu).
    pos: Vec<u8>,
    mask: u64,
}

impl Word {
    #[inline]
    fn eligible(&self, i: usize) -> bool {
        self.mask == 0 || self.sym.len() == 2 || self.mask >> self.pos[i + 1] & 1 == 0
    }
    fn pairs(&self, mut f: impl FnMut(u64)) {
        for i in 0..self.sym.len().saturating_sub(1) {
            if self.eligible(i) {
                f(key(self.sym[i], self.sym[i + 1]));
            }
        }
    }
}

/// Sayımlardan BPE öğrenir.
pub fn train_bpe(name: &str, counts: &Counts, cfg: &TrainConfig, mut meta: serde_json::Value) -> Result<Vocab> {
    let (stems, stem_filter) = derive_stems_report(counts, cfg.stem_min_freq, cfg.max_stems);
    let base = Vocab::from_parts(name, cfg.profile, &[], &stems, serde_json::Value::Null)?;
    if (cfg.size as usize) < base.len() {
        return Err(EnError::Config(format!("sözlük boyutu en az {} olmalı", base.len())));
    }
    let mut units: Vec<(&[u8], u64)> = counts.map.iter().filter(|(_, &c)| c >= cfg.min_freq).map(|(k, &c)| (&k[..], c)).collect();
    units.par_sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut words: Vec<Word> = units
        .par_iter()
        .map(|(k, _)| {
            let n = k.len();
            let (bytes, kind, prefix) = (&k[..n - 2], PieceKind::from_u8(k[n - 2]).unwrap_or(PieceKind::Punct), k[n - 1] as usize);
            let mask = boundary_mask(&base, bytes, kind, prefix);
            Word {
                sym: bytes.iter().map(|&b| BYTE_BASE + b as u32).collect(),
                pos: if mask != 0 { (0..bytes.len() as u8).collect() } else { Vec::new() },
                mask,
            }
        })
        .collect();
    let freq: Vec<i64> = units.iter().map(|&(_, c)| c as i64).collect();
    let masked = words.iter().filter(|w| w.mask != 0).count();

    let mut surfaces: Vec<Vec<u8>> = (0..base.len() as u32).map(|i| base.surface(i).to_vec()).collect();
    let mut lookup: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
    for (i, s) in surfaces.iter().enumerate().skip(N_SPECIAL as usize) {
        lookup.insert(s.clone(), i as u32);
    }
    let mut pc: FxHashMap<u64, i64> = FxHashMap::default();
    let mut wh: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
    for (wi, w) in words.iter().enumerate() {
        w.pairs(|k| {
            *pc.entry(k).or_insert(0) += freq[wi];
            let v = wh.entry(k).or_default();
            if v.last() != Some(&(wi as u32)) {
                v.push(wi as u32);
            }
        });
    }
    let mut heap: BinaryHeap<(i64, std::cmp::Reverse<u64>)> = pc.iter().map(|(&k, &c)| (c, std::cmp::Reverse(k))).collect();
    let mut merges: Vec<[u32; 3]> = Vec::new();
    let mut banned: FxHashSet<u64> = FxHashSet::default();
    let mut size = base.len() as u32;
    let mut delta: FxHashMap<u64, i64> = FxHashMap::default();
    let lens = |s: &[Vec<u8>], id: u32| s[id as usize].len();
    while size < cfg.size {
        let Some((c, std::cmp::Reverse(k))) = heap.pop() else { break };
        let cur = pc.get(&k).copied().unwrap_or(0);
        if c != cur || c <= 0 || banned.contains(&k) {
            continue;
        }
        let (a, b) = ((k >> 32) as u32, k as u32);
        let mut cat = surfaces[a as usize].clone();
        cat.extend_from_slice(&surfaces[b as usize]);
        if cat.len() > cfg.max_token_len {
            banned.insert(k);
            continue;
        }
        let r = match lookup.get(&cat) {
            Some(&r) => r,
            None => {
                let r = surfaces.len() as u32;
                surfaces.push(cat.clone());
                lookup.insert(cat, r);
                size += 1;
                r
            }
        };
        merges.push([a, b, r]);
        let ws = wh.remove(&k).unwrap_or_default();
        delta.clear();
        for wi in ws {
            let w = &words[wi as usize];
            if w.sym.len() < 2 {
                continue;
            }
            let f = freq[wi as usize];
            let mut out: Vec<u32> = Vec::with_capacity(w.sym.len());
            let mut opos: Vec<u8> = Vec::with_capacity(w.pos.len());
            let mut i = 0;
            let mut changed = false;
            while i < w.sym.len() {
                if i + 1 < w.sym.len() && w.sym[i] == a && w.sym[i + 1] == b && w.eligible(i) {
                    out.push(r);
                    if w.mask != 0 {
                        opos.push(w.pos[i]);
                    }
                    i += 2;
                    changed = true;
                } else {
                    out.push(w.sym[i]);
                    if w.mask != 0 {
                        opos.push(w.pos[i]);
                    }
                    i += 1;
                }
            }
            if !changed {
                continue;
            }
            w.pairs(|kk| *delta.entry(kk).or_insert(0) -= f);
            let nw = Word { sym: out, pos: opos, mask: w.mask };
            nw.pairs(|kk| {
                *delta.entry(kk).or_insert(0) += f;
                let (x, y) = ((kk >> 32) as u32, kk as u32);
                if x == r || y == r || nw.sym.len() == 2 {
                    let v = wh.entry(kk).or_default();
                    if v.last() != Some(&wi) {
                        v.push(wi);
                    }
                }
            });
            debug_assert!(nw.mask == 0 || nw.pos.len() == nw.sym.len());
            debug_assert_eq!(nw.sym.iter().map(|&s| lens(&surfaces, s)).sum::<usize>(), units[wi as usize].0.len() - 2);
            words[wi as usize] = nw;
        }
        for (&kk, &d) in delta.iter() {
            if d == 0 {
                continue;
            }
            let e = pc.entry(kk).or_insert(0);
            *e += d;
            if *e > 0 {
                heap.push((*e, std::cmp::Reverse(kk)));
            }
        }
        pc.remove(&k);
    }
    if let serde_json::Value::Object(m) = &mut meta {
        m.insert("pieces".into(), serde_json::json!(units.len()));
        m.insert("pieces_with_boundary".into(), serde_json::json!(masked));
        m.insert("stems".into(), serde_json::json!(stems.len()));
        m.insert("stem_filter".into(), serde_json::to_value(stem_filter).unwrap());
        m.insert("config".into(), serde_json::to_value(cfg).unwrap());
    }
    Vocab::from_parts(name, cfg.profile, &merges, &stems, meta)
}

/// Belge kümesinde bayt/token.
pub fn bytes_per_token(tok: &crate::Tokenizer, docs: &[Vec<u8>]) -> (u64, u64) {
    docs.par_iter().map(|d| (d.len() as u64, tok.encode_ids(d).len() as u64)).reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// JSONL dosyasından `text` alanlarını okur.
pub fn read_jsonl(path: &std::path::Path, field: &str) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    for r in crate::shard::read_records(path, field)? {
        match r {
            crate::shard::Record::Doc(d) => out.push(d),
            crate::shard::Record::Bad(l, why) => return Err(EnError::Schema(format!("{}: satır {l}: {why}", path.display()))),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::Tokenizer;
    use std::sync::Arc;

    fn corpus() -> Vec<Vec<u8>> {
        let s = "She was playing in the garden while they played cards. He plays the piano and is playing it now. \
                 The players were working; she works hard and worked late. Cities and studies: the city studied it. \
                 We stopped, he stops, they are stopping. I don't know what you're making, but he makes cakes. ";
        (0..60).map(|i| format!("{s} Document {i}.").into_bytes()).collect()
    }

    #[test]
    fn stem_filter_drops_elided_and_archaic_e_forms() {
        let mut docs = Vec::new();
        for i in 0..40 {
            // eski yazım: believ'd / receiv’d; modern sık biçimler: believe, remain, appear
            docs.push(format!("He believ'd it and receiv’d them. They believe, remain and appear {i}.").into_bytes());
        }
        for i in 0..60 {
            docs.push(format!("We remain, you remain, they remain here and appear there, we believe {i}.").into_bytes());
        }
        docs.push(b"It shall remaine so; remaine, remaine.".to_vec()); // 3 eski yazım (remain ≥ 20×)
        for i in 0..10 {
            // özel adlar (hep büyük harf) ve seyrek e'siz eş: wast ↔ waste; CVC çifti stare ↔ star korunur
            let wast = if i < 3 { "Thou wast there." } else { "" }; // 3 × wast, 40 × waste (≥ 10×)
            docs.push(format!("Carrie met Starr by the lake {i}. {wast} Waste, waste, waste, waste.").into_bytes());
            docs.push(b"They stare at the star, star, star; a star.".to_vec());
            // set el sözlüğünde düzensiz fiil: seyrek `sett` kök olmaz; `butt` ↔ `but` (kapalı sınıf) korunur
            docs.push(b"Set it on the sett; set, set. A butt, a butt.".to_vec());
        }
        let counts = count_docs(&docs);
        assert_eq!(counts.elided.get(&b"believ"[..]), Some(&40));
        assert_eq!(counts.elided.get(&b"receiv"[..]), Some(&40));
        let (stems, f) = derive_stems_report(&counts, 2, 1000);
        for gone in ["believ", "receiv", "remaine", "carrie", "starr", "wast", "sett"] {
            assert!(!stems.iter().any(|s| s == gone), "{gone} kök olmamalı");
        }
        for kept in ["believe", "remain", "appear", "lake", "waste", "stare", "star", "butt"] {
            assert!(stems.iter().any(|s| s == kept), "{kept} kök olmalı");
        }
        // büyük harfli: carrie, starr ve yalnız cümle başında geçen thou
        assert_eq!(
            f,
            StemFilter {
                dropped_capitalized: 3,
                dropped_elided: 2,
                dropped_rare_e_variant: 1,
                dropped_rare_bare_variant: 1,
                dropped_rare_doubled_variant: 1,
                dropped_rare_ie_variant: 0,
                dropped_inflected_s: 0
            }
        );
    }

    #[test]
    fn trainer_learns_respects_boundaries_and_is_deterministic() {
        let docs = corpus();
        let c = count_docs(&docs);
        let cfg = TrainConfig { size: 272 + 300, min_freq: 2, stem_min_freq: 2, ..Default::default() };
        let v = train_bpe("t", &c, &cfg, serde_json::json!({})).unwrap();
        let v2 = train_bpe("t", &c, &cfg, serde_json::json!({})).unwrap();
        assert_eq!(v.hash(), v2.hash(), "deterministik");
        assert!(v.len() > 272 + 100);
        assert!(v.is_stem(b"garden") && v.is_stem(b"piano") && !v.is_stem(b"the"), "{:?}", &v.stems()[..v.stems().len().min(20)]);
        let tok = Tokenizer::new(Arc::new(v));
        for d in &docs {
            assert_eq!(tok.decode(&tok.encode_ids(d)), *d);
        }
        // hiçbir token kök|ek sınırını (bütün parça dışında) aşmaz
        let text = b" playing working stopped studies";
        let o = tok.encode_offsets(text);
        let toks: Vec<String> = o.ids.iter().map(|&i| String::from_utf8_lossy(tok.vocab().surface(i)).into_owned()).collect();
        for w in [" playing", " working", " stopped", " studies"] {
            let s = toks.concat();
            assert!(s.contains(w));
        }
        let stems: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
        for bad in ["layi", "ying", "rkin", "ppe"] {
            assert!(!stems.iter().any(|t| t.contains(bad) && !t.starts_with(' ')), "{stems:?} sınırı aşıyor: {bad}");
        }
        let base_ids = Tokenizer::new(Arc::new(Vocab::base("b"))).encode_ids(&docs[0]);
        assert!(tok.encode_ids(&docs[0]).len() * 3 < base_ids.len());
    }
}
