//! Sözlük: 16 kontrol kimliği + 256 bayt yedeği + öğrenilmiş birleştirmeler + gömülü kök sözlüğü.
//!
//! Kimlik düzeni (KoktenV2 ile aynı kontrol bölgesi):
//!
//! | aralık        | içerik |
//! |---------------|--------|
//! | `0..16`       | `<pad>`=0, `<unk>`=1, `<s>`=2, `</s>`=3, `<mask>`, `<sep>`, `<cls>`, `<\|endoftext\|>`, `<extra_0..7>` |
//! | `16..272`     | tek bayt `b` → `16 + b` (kayıpsız yedek) |
//! | `272..`       | öğrenilmiş BPE birleştirmeleri (sıra = öncelik) |
//!
//! Her yüzey sözlükte tektir: bir birleştirmenin sonucu zaten var olan bir yüzeyse sonuç o kimliği
//! gösterir. **Kök sözlüğü** (`stems`) eğitim derleminden türetilir (yalnız eğitim bölümü) ve
//! morfoloji sınırlarını belirler; bu yüzden sözlük özetine girer.

use crate::error::{EnError, Result};
use crate::hash::Digest;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

pub const PAD: u32 = 0;
pub const UNK: u32 = 1;
pub const BOS: u32 = 2;
pub const EOS: u32 = 3;
pub const N_SPECIAL: u32 = 16;
pub const BYTE_BASE: u32 = 16;
pub const N_BASE: u32 = BYTE_BASE + 256;

pub const SPECIALS: [&str; 16] = [
    "<pad>",
    "<unk>",
    "<s>",
    "</s>",
    "<mask>",
    "<sep>",
    "<cls>",
    "<|endoftext|>",
    "<extra_0>",
    "<extra_1>",
    "<extra_2>",
    "<extra_3>",
    "<extra_4>",
    "<extra_5>",
    "<extra_6>",
    "<extra_7>",
];

/// `<|endoftext|>`: belge sınırı metin sonu kontrolü.
pub const EOT: u32 = 7;
/// Kökten chat rolleri (KoktenV2 ile ortak: `<extra_0..2>`).
pub const CHAT_USER: u32 = 8;
pub const CHAT_ASSISTANT: u32 = 9;
pub const CHAT_SYSTEM: u32 = 10;

/// Kontrol rolü kaydı: `(kimlik, yuva adı, rol adı, görev)`.
pub const CONTROL_ROLES: [(u32, &str, &str, &str); 3] = [
    (CHAT_USER, "<extra_0>", "<|user|>", "chat"),
    (CHAT_ASSISTANT, "<extra_1>", "<|assistant|>", "chat"),
    (CHAT_SYSTEM, "<extra_2>", "<|system|>", "chat"),
];

/// Segmentasyon profili: sözlük hangi parçalamayla eğitildiyse onunla kodlanmalıdır.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Profile {
    /// Kök/ek duyarlı: güvenilir çekim sınırları sert BPE sınırıdır; sınırı aşan birleştirme yalnız
    /// bütün parçayı kapsıyorsa (son iki sembol) yapılır (`play·ing` ya da ` playing`).
    #[serde(rename = "en-seg-v1")]
    SegV1,
    /// Serbest BPE (aynı tarayıcı, morfoloji sınırı yok): sözlük ekonomisi A/B deneyi için.
    #[serde(rename = "en-flat-v1")]
    FlatV1,
}

impl Profile {
    pub const DEFAULT: Profile = Profile::SegV1;
    pub const ALL: [Profile; 2] = [Profile::SegV1, Profile::FlatV1];

    pub fn as_str(self) -> &'static str {
        match self {
            Profile::SegV1 => "en-seg-v1",
            Profile::FlatV1 => "en-flat-v1",
        }
    }
    /// `seg`, `flat` ya da tam ad.
    pub fn parse(s: &str) -> Option<Profile> {
        Profile::ALL.into_iter().find(|p| s == p.as_str() || p.as_str().strip_prefix("en-").and_then(|x| x.strip_suffix("-v1")) == Some(s))
    }
    /// Morfoloji sınırları etkin mi?
    pub fn morph(self) -> bool {
        self == Profile::SegV1
    }
}

impl std::fmt::Display for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

pub const VOCAB_FORMAT: &str = "english-vocab";

#[derive(Serialize, Deserialize)]
struct VocabFile {
    format: String,
    version: u32,
    name: String,
    profile: String,
    size: u32,
    specials: Vec<String>,
    merges: Vec<[u32; 3]>,
    #[serde(default)]
    stems: Vec<String>,
    #[serde(default)]
    lexicon: String,
    #[serde(default)]
    hash: String,
    #[serde(default)]
    training: serde_json::Value,
}

static NEXT_UID: AtomicU64 = AtomicU64::new(1);

/// Satır içi anahtarlı kısa yüzey sınırı.
pub const SHORT_MAX: usize = 7;

#[inline]
fn short_key(s: &[u8]) -> u64 {
    debug_assert!(!s.is_empty() && s.len() <= SHORT_MAX);
    let mut b = [0u8; 8];
    b[..s.len()].copy_from_slice(s);
    u64::from_le_bytes(b) | ((s.len() as u64) << 56)
}

/// Kararlı 32 bit FNV-1a (sözlük dışı lemma kimliği).
pub fn fnv32(s: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in s {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Sözlük dışı lemma kimliklerinin işaret biti.
pub const OOV_LEMMA: u32 = 0x8000_0000;

/// Değişmez sözlük.
pub struct Vocab {
    name: String,
    profile: Profile,
    surfaces: Vec<Box<[u8]>>,
    merges: Vec<[u32; 3]>,
    /// `(a << 32) | b` → `(rank << 32) | sonuç`
    pairs: FxHashMap<u64, u64>,
    lookup: FxHashMap<Box<[u8]>, u32>,
    short: FxHashMap<u64, u32>,
    lens: Vec<u16>,
    stems: FxHashSet<Box<[u8]>>,
    stem_list: Vec<String>,
    /// Lemma tablosu: el yapımı lemmalar ∪ kökler, sıralı (kimlik = indeks).
    lemmas: Vec<Box<str>>,
    /// Lemma → kimlik (O(1) arama; `lemmas` ile birebir).
    lemma_index: FxHashMap<Box<str>, u32>,
    lexicon: String,
    hash: String,
    training: serde_json::Value,
    max_len: usize,
    uid: u64,
}

impl std::fmt::Debug for Vocab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Vocab({}, {}, {} kimlik, {} kök, {})", self.name, self.profile, self.surfaces.len(), self.stems.len(), &self.hash[..12])
    }
}

impl Vocab {
    /// Birleştirmesiz temel sözlük (varsayılan profil).
    pub fn base(name: &str) -> Vocab {
        Self::base_with(name, Profile::DEFAULT)
    }

    /// Birleştirmesiz temel sözlük, verilen profille (kök sözlüğü boş: yalnız el yapımı lemmalar).
    pub fn base_with(name: &str, profile: Profile) -> Vocab {
        Self::build(name, profile, &[], &[], serde_json::Value::Null).expect("temel sözlük")
    }

    fn build(name: &str, profile: Profile, merges: &[[u32; 3]], stems: &[String], training: serde_json::Value) -> Result<Vocab> {
        let mut surfaces: Vec<Box<[u8]>> = Vec::with_capacity(N_BASE as usize + merges.len());
        for _ in 0..N_SPECIAL {
            surfaces.push(Box::new([]));
        }
        for b in 0..=255u8 {
            surfaces.push(Box::new([b]));
        }
        let mut lookup: FxHashMap<Box<[u8]>, u32> = FxHashMap::default();
        for (i, s) in surfaces.iter().enumerate().skip(N_SPECIAL as usize) {
            lookup.insert(s.clone(), i as u32);
        }
        let mut pairs: FxHashMap<u64, u64> = FxHashMap::default();
        for (rank, &[a, b, r]) in merges.iter().enumerate() {
            let n = surfaces.len() as u32;
            if a < N_SPECIAL || b < N_SPECIAL || a >= n || b >= n {
                return Err(EnError::Vocab(format!("birleştirme {rank}: geçersiz girdi ({a},{b})")));
            }
            let mut cat = surfaces[a as usize].to_vec();
            cat.extend_from_slice(&surfaces[b as usize]);
            match lookup.get(cat.as_slice()) {
                Some(&e) => {
                    if e != r {
                        return Err(EnError::Vocab(format!("birleştirme {rank}: yüzey {e} kimliğinde, dosyada {r}")));
                    }
                }
                None => {
                    if r != n {
                        return Err(EnError::Vocab(format!("birleştirme {rank}: yeni kimlik {n} beklenirken {r}")));
                    }
                    surfaces.push(cat.clone().into_boxed_slice());
                    lookup.insert(cat.into_boxed_slice(), r);
                }
            }
            let key = ((a as u64) << 32) | b as u64;
            if pairs.insert(key, ((rank as u64) << 32) | r as u64).is_some() {
                return Err(EnError::Vocab(format!("birleştirme {rank}: yinelenen çift ({a},{b})")));
            }
        }
        let mut stem_list: Vec<String> = stems.to_vec();
        stem_list.sort_unstable();
        stem_list.dedup();
        if let Some(bad) = stem_list.iter().find(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_lowercase())) {
            return Err(EnError::Vocab(format!("kök küçük harfli ASCII olmalı: {bad:?}")));
        }
        let mut d = Digest::new();
        d.str("english-vocab-v1");
        d.str(profile.as_str());
        for s in SPECIALS {
            d.str(s);
        }
        d.u64(surfaces.len() as u64);
        for s in &surfaces {
            d.bytes(s);
        }
        d.u64(merges.len() as u64);
        for m in merges {
            d.u64(m[0] as u64).u64(m[1] as u64).u64(m[2] as u64);
        }
        d.u64(stem_list.len() as u64);
        for s in &stem_list {
            d.str(s);
        }
        let max_len = surfaces.iter().map(|s| s.len()).max().unwrap_or(1);
        let short = lookup.iter().filter(|(k, _)| k.len() <= SHORT_MAX).map(|(k, &v)| (short_key(k), v)).collect();
        let lens = surfaces.iter().map(|s| s.len() as u16).collect();
        let stems_set: FxHashSet<Box<[u8]>> = stem_list.iter().map(|s| s.as_bytes().into()).collect();
        let lx = crate::lexicon::lexicon();
        let mut lemmas: Vec<Box<str>> = lx.lemmas.iter().map(|s| Box::from(*s)).collect();
        lemmas.extend(stem_list.iter().map(|s| Box::from(s.as_str())));
        lemmas.sort_unstable();
        lemmas.dedup();
        let lemma_index = lemmas.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
        Ok(Vocab {
            name: name.to_string(),
            profile,
            surfaces,
            merges: merges.to_vec(),
            pairs,
            lookup,
            short,
            lens,
            stems: stems_set,
            stem_list,
            lemmas,
            lemma_index,
            lexicon: crate::lexicon::lexicon_hash().to_string(),
            hash: d.finish_hex(),
            training,
            max_len,
            uid: NEXT_UID.fetch_add(1, Ordering::Relaxed),
        })
    }

    /// Eğitici çıktısından sözlük.
    pub fn from_parts(name: &str, profile: Profile, merges: &[[u32; 3]], stems: &[String], training: serde_json::Value) -> Result<Vocab> {
        Self::build(name, profile, merges, stems, training)
    }

    pub fn from_json(s: &str) -> Result<Vocab> {
        let f: VocabFile = serde_json::from_str(s)?;
        if f.format != VOCAB_FORMAT || f.version != 1 {
            return Err(EnError::Vocab(format!("desteklenmeyen sözlük biçimi {} v{}", f.format, f.version)));
        }
        let Some(profile) = Profile::parse(&f.profile).filter(|p| p.as_str() == f.profile) else {
            return Err(EnError::Vocab(format!("bilinmeyen segmentasyon profili: {}", f.profile)));
        };
        if f.specials.iter().map(|s| s.as_str()).ne(SPECIALS.iter().copied()) {
            return Err(EnError::Vocab("kontrol kimlikleri KoktenV2 düzeniyle uyuşmuyor".into()));
        }
        let mut v = Self::build(&f.name, profile, &f.merges, &f.stems, f.training)?;
        if v.len() as u32 != f.size {
            return Err(EnError::Vocab(format!("boyut {} beklenirken {}", f.size, v.len())));
        }
        if !f.hash.is_empty() && f.hash != v.hash {
            return Err(EnError::Vocab(format!("sözlük özeti uyuşmuyor ({} ≠ {})", f.hash, v.hash)));
        }
        if !f.lexicon.is_empty() {
            v.lexicon = f.lexicon;
        }
        Ok(v)
    }

    pub fn load(path: &std::path::Path) -> Result<Vocab> {
        let s = std::fs::read_to_string(path).map_err(|e| EnError::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&s)
    }

    pub fn to_json(&self) -> String {
        let f = VocabFile {
            format: VOCAB_FORMAT.into(),
            version: 1,
            name: self.name.clone(),
            profile: self.profile.as_str().into(),
            size: self.len() as u32,
            specials: SPECIALS.iter().map(|s| s.to_string()).collect(),
            merges: self.merges.clone(),
            stems: self.stem_list.clone(),
            lexicon: self.lexicon.clone(),
            hash: self.hash.clone(),
            training: self.training.clone(),
        };
        compact_lists(&serde_json::to_string_pretty(&f).unwrap())
    }

    /// Gömülü 100K İngilizce sözlük (`english-100k-seg-mix`; dosya boşsa temel sözlük).
    pub fn builtin_owned() -> Vocab {
        let raw: &[u8] = include_bytes!("../vocab/english-100k.json");
        if raw.is_empty() {
            return Vocab::base("english-base");
        }
        Vocab::from_json(std::str::from_utf8(raw).expect("UTF-8")).expect("gömülü sözlük geçerli olmalı")
    }

    pub fn profile(&self) -> Profile {
        self.profile
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn len(&self) -> usize {
        self.surfaces.len()
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn hash(&self) -> &str {
        &self.hash
    }
    pub fn uid(&self) -> u64 {
        self.uid
    }
    pub fn n_merges(&self) -> usize {
        self.merges.len()
    }
    pub fn merges(&self) -> &[[u32; 3]] {
        &self.merges
    }
    pub fn max_token_len(&self) -> usize {
        self.max_len
    }
    pub fn training(&self) -> &serde_json::Value {
        &self.training
    }
    /// Eğitim anındaki el yapımı sözlük özeti.
    pub fn lexicon_at_training(&self) -> &str {
        &self.lexicon
    }
    /// Sözlük eğitildiğinden beri el yapımı tablolar değişmedi mi?
    pub fn lexicon_matches(&self) -> bool {
        self.lexicon == crate::lexicon::lexicon_hash()
    }
    pub fn stems(&self) -> &[String] {
        &self.stem_list
    }
    #[inline]
    pub fn is_stem(&self, s: &[u8]) -> bool {
        self.stems.contains(s)
    }

    /// Lemma kimliği: lemma tablosundaki indeks; yoksa `fnv32 | OOV_LEMMA`.
    pub fn lemma_id(&self, lemma: &str) -> u32 {
        match self.lemma_index.get(lemma) {
            Some(&i) => i,
            None => fnv32(lemma.as_bytes()) | OOV_LEMMA,
        }
    }
    /// Lemma kimliğinden yazım (tablodaysa).
    pub fn lemma_str(&self, id: u32) -> Option<&str> {
        if id & OOV_LEMMA != 0 {
            return None;
        }
        self.lemmas.get(id as usize).map(|s| &**s)
    }
    pub fn n_lemmas(&self) -> usize {
        self.lemmas.len()
    }

    #[inline]
    pub fn surface(&self, id: u32) -> &[u8] {
        self.surfaces.get(id as usize).map(|s| &s[..]).unwrap_or(&[])
    }

    /// Yüzey → kimlik (kontrol adları içerikte aranmaz).
    #[inline]
    pub fn get(&self, s: &[u8]) -> Option<u32> {
        if s.len() <= SHORT_MAX {
            if s.is_empty() {
                return None;
            }
            return self.short.get(&short_key(s)).copied();
        }
        if s.len() > self.max_len {
            return None;
        }
        self.lookup.get(s).copied()
    }

    #[inline]
    pub fn surface_len(&self, id: u32) -> usize {
        self.lens.get(id as usize).copied().unwrap_or(0) as usize
    }

    /// Kontrol adı ya da rol adından kimlik.
    pub fn special_id(&self, name: &str) -> Option<u32> {
        SPECIALS.iter().position(|&s| s == name).map(|i| i as u32).or_else(|| CONTROL_ROLES.iter().find(|r| r.2 == name).map(|r| r.0))
    }

    #[inline]
    pub fn is_special(id: u32) -> bool {
        id < N_SPECIAL
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        if (id as usize) >= self.surfaces.len() {
            return None;
        }
        if id < N_SPECIAL {
            return Some(SPECIALS[id as usize].to_string());
        }
        Some(String::from_utf8_lossy(self.surface(id)).into_owned())
    }

    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.special_id(tok).or_else(|| self.get(tok.as_bytes()))
    }

    /// `(a, b)` birleştirmesi: `(sıra, sonuç)`.
    #[inline]
    pub fn merge(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        self.pairs.get(&(((a as u64) << 32) | b as u64)).map(|&v| ((v >> 32) as u32, v as u32))
    }

    /// Kimlikleri baytlara çevirir (kontrol kimlikleri atlanır → içerik kayıpsız).
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &i in ids {
            out.extend_from_slice(self.surface(i));
        }
        out
    }
}

/// serde pretty çıktısında 3'lü sayı dizilerini (`merges`) tek satıra, `stems` dizisini satır
/// başına 16 öğeye sıkıştırır (diff dostu, küçük dosya).
fn compact_lists(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let lines: Vec<&str> = s.lines().collect();
    let mut i = 0;
    let mut in_stems = false;
    let mut row: Vec<&str> = Vec::new();
    while i < lines.len() {
        let l = lines[i];
        let t = l.trim();
        if in_stems {
            if t == "]" || t == "]," {
                if !row.is_empty() {
                    out.push_str("    ");
                    out.push_str(&row.join(" "));
                    out.push('\n');
                    row.clear();
                }
                out.push_str(l);
                out.push('\n');
                in_stems = false;
            } else {
                row.push(t);
                if row.len() == 16 {
                    out.push_str("    ");
                    out.push_str(&row.join(" "));
                    out.push('\n');
                    row.clear();
                }
            }
            i += 1;
            continue;
        }
        if t == "\"stems\": [" {
            in_stems = true;
            out.push_str(l);
            out.push('\n');
            i += 1;
            continue;
        }
        if l.trim_end().ends_with('[') && i + 4 < lines.len() {
            let nums: Vec<&str> = lines[i + 1..i + 4].iter().map(|x| x.trim().trim_end_matches(',')).collect();
            let close = lines[i + 4].trim();
            if nums.iter().all(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit())) && (close == "]" || close == "],") {
                out.push_str(l.trim_end());
                out.push_str(&format!("{}, {}, {}{}", nums[0], nums[1], nums[2], close));
                out.push('\n');
                i += 5;
                continue;
            }
        }
        out.push_str(l);
        out.push('\n');
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_layout_and_roundtrip() {
        let v = Vocab::base("t");
        assert_eq!(v.len(), N_BASE as usize);
        assert_eq!(v.get(b"a"), Some(BYTE_BASE + b'a' as u32));
        assert_eq!(v.get(b"<s>"), None, "kontrol adı içerikte aranmaz");
        assert_eq!(v.special_id("<s>"), Some(BOS));
        assert_eq!(v.special_id("<|user|>"), Some(CHAT_USER));
        let ab = (v.get(b"a").unwrap(), v.get(b"b").unwrap());
        let merges = vec![[ab.0, ab.1, v.len() as u32]];
        let stems = vec!["play".to_string(), "debug".to_string()];
        let v2 = Vocab::from_parts("t2", Profile::SegV1, &merges, &stems, serde_json::Value::Null).unwrap();
        let js = v2.to_json();
        let v3 = Vocab::from_json(&js).unwrap();
        assert_eq!(v3.hash(), v2.hash());
        assert_eq!(v3.get(b"ab"), Some(v.len() as u32));
        assert_eq!(v3.merge(ab.0, ab.1), Some((0, v.len() as u32)));
        assert!(v3.is_stem(b"debug") && !v3.is_stem(b"xyz"));
        assert!(v3.lexicon_matches());
        let id = v3.lemma_id("debug");
        assert_eq!(v3.lemma_str(id), Some("debug"));
        assert!(v3.lemma_id("qqqzz") & OOV_LEMMA != 0);
        let flat = Vocab::from_parts("t2", Profile::FlatV1, &merges, &stems, serde_json::Value::Null).unwrap();
        assert_ne!(flat.hash(), v2.hash(), "profil özete girer");
        assert_eq!(Profile::parse("seg"), Some(Profile::SegV1));
        assert_eq!(Profile::parse("en-flat-v1"), Some(Profile::FlatV1));
    }
}
