//! Sözlük: 16 kontrol kimliği + 256 bayt yedeği + korumalı atomlar + öğrenilmiş birleştirmeler.
//!
//! Kimlik düzeni (KoktenV2 ile aynı kontrol bölgesi):
//!
//! | aralık        | içerik |
//! |---------------|--------|
//! | `0..16`       | `<pad>`=0, `<unk>`=1, `<s>`=2, `</s>`=3, `<mask>`, `<sep>`, `<cls>`, `<\|endoftext\|>`, `<extra_0..7>` |
//! | `16..272`     | tek bayt `b` → `16 + b` (kayıpsız yedek) |
//! | `272..`       | korumalı atomlar (operatörler, yorum açıcılar, `␠`-varyantları, 4/8 boşluk girinti, `\r\n`, URL şemaları …) |
//! | sonrası       | öğrenilmiş BPE birleştirmeleri (sıra = öncelik) |
//!
//! Her yüzey sözlükte tektir: bir birleştirmenin sonucu zaten var olan bir yüzeyse
//! (atom ya da önceki birleştirme), sonuç o kimliği gösterir ve yeni kimlik açılmaz.

use crate::error::{CodexError, Result};
use crate::hash::Digest;
use rustc_hash::FxHashMap;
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
    "<pad>", "<unk>", "<s>", "</s>", "<mask>", "<sep>", "<cls>", "<|endoftext|>", "<extra_0>", "<extra_1>", "<extra_2>", "<extra_3>", "<extra_4>",
    "<extra_5>", "<extra_6>", "<extra_7>",
];

/// `<|endoftext|>`: FIM örneğinin ve belge sınırının metin sonu kontrolü.
pub const EOT: u32 = 7;
/// Kökten chat rolleri (KoktenV2 ile ortak: `<extra_0..2>`).
pub const CHAT_USER: u32 = 8;
pub const CHAT_ASSISTANT: u32 = 9;
pub const CHAT_SYSTEM: u32 = 10;
/// FIM kontrolleri (`codex-fim-v1`): `<extra_3..6>` yuvalarına rol eşlemesiyle atanır. `SPECIALS`
/// adları ve sözlük özetleri değişmez; kullanıcı metnindeki aynı yazı içerik olarak kalır.
pub const FIM_PREFIX: u32 = 11;
pub const FIM_MIDDLE: u32 = 12;
pub const FIM_SUFFIX: u32 = 13;
pub const FIM_PAD: u32 = 14;

/// Kontrol rolü kaydı: `(kimlik, yuva adı, rol adı, görev)`.
pub const CONTROL_ROLES: [(u32, &str, &str, &str); 7] = [
    (CHAT_USER, "<extra_0>", "<|user|>", "chat"),
    (CHAT_ASSISTANT, "<extra_1>", "<|assistant|>", "chat"),
    (CHAT_SYSTEM, "<extra_2>", "<|system|>", "chat"),
    (FIM_PREFIX, "<extra_3>", "<fim_prefix>", "fim"),
    (FIM_MIDDLE, "<extra_4>", "<fim_middle>", "fim"),
    (FIM_SUFFIX, "<extra_5>", "<fim_suffix>", "fim"),
    (FIM_PAD, "<extra_6>", "<fim_pad>", "fim"),
];

/// Kimliğin kontrol rolü adı (`<fim_prefix>` …), yoksa `None`.
pub fn control_role(id: u32) -> Option<&'static str> {
    CONTROL_ROLES.iter().find(|r| r.0 == id).map(|r| r.2)
}

/// Kontrol rolü kaydının çakışma denetimi: kimlikler 4..15 aralığında ve benzersiz, yuva adları
/// `SPECIALS` ile aynı, chat ve FIM görevleri ayrık, PAD/UNK/BOS/EOS/EOT'ye dokunulmaz.
pub fn validate_control_roles() -> std::result::Result<(), String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut names = std::collections::BTreeSet::new();
    for &(id, slot, name, task) in CONTROL_ROLES.iter() {
        if !(4..N_SPECIAL).contains(&id) || id == EOT {
            return Err(format!("{name}: kimlik {id} kontrol aralığı 4..15 dışında ya da ayrılmış"));
        }
        if !seen.insert(id) {
            return Err(format!("{name}: kimlik {id} iki kez atanmış"));
        }
        if !names.insert(name) || SPECIALS.contains(&name) {
            return Err(format!("{name}: rol adı çakışıyor"));
        }
        if SPECIALS[id as usize] != slot {
            return Err(format!("{name}: yuva adı {slot} SPECIALS[{id}] ile tutmuyor"));
        }
        if task != "chat" && task != "fim" {
            return Err(format!("{name}: bilinmeyen görev {task}"));
        }
    }
    Ok(())
}

/// Segmentasyon profili: sözlük hangi parçalamayla eğitildiyse onunla kodlanmalıdır.
/// Sözlük dosyasında saklanır; sözlük ve plan özetine girer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Profile {
    /// Satır sonu her zaman ayrı parça.
    #[serde(rename = "codex-seg-v1")]
    V1,
    /// Satır sonu (ve ardışık satır sonları) noktalamayla biten önceki parçaya bağlanır
    /// (`{` + `\n`, `;` + `\n\n`, `"..."` + `\n`); tanımlayıcı, sözcük ve boşluk parçalarına
    /// bağlanmaz. Birleşik parça blok olarak BPE'ye girer.
    #[serde(rename = "codex-seg-v2")]
    V2,
    /// Kod dostu sıkıştırma profili:
    /// * ardışık noktalama/operatör/ayraç parçaları ve tek baştaki boşluk+noktalama (` *`) birleşir;
    /// * tek baytlık noktalama önekleri (`.`, `#`, `(`, `[`, `<`, `@`, `=`, `"`, `'`, `-` …) hemen
    ///   ardından gelen sözcüğe/tanımlayıcıya bağlanır (`.h`, `#include`, `(self`, `.len`, `@pytest`);
    /// * satır sonları önceki noktalamaya ve ardından gelen girintiye bağlanır (`;\n    `, `{\n    `);
    /// * girinti boşlukları 8/4 atomlarına bölünmeden tek blok olur;
    /// * tanımlayıcılar zorla camelCase/snake_case bölünmeden doğrudan BPE'ye girer (`uint32_t`, `HashMap`).
    #[serde(rename = "codex-seg-v3")]
    V3,
}

impl Profile {
    /// Açıkça istenmediğinde eğitim ve temel sözlük profili.
    pub const DEFAULT: Profile = Profile::V3;
    pub const ALL: [Profile; 3] = [Profile::V1, Profile::V2, Profile::V3];

    pub fn as_str(self) -> &'static str {
        match self {
            Profile::V1 => "codex-seg-v1",
            Profile::V2 => "codex-seg-v2",
            Profile::V3 => "codex-seg-v3",
        }
    }

    /// `v1`, `v2`, `v3` ya da tam ad (`codex-seg-v3`).
    pub fn parse(s: &str) -> Option<Profile> {
        Profile::ALL.into_iter().find(|p| s == p.as_str() || p.as_str().strip_prefix("codex-seg-") == Some(s))
    }

    /// Lexer'ın satır sonu bağlama anahtarı.
    pub fn nl_attach(self) -> bool {
        matches!(self, Profile::V2 | Profile::V3)
    }

    /// Lexer'ın kod dostu parça birleştirme anahtarı (`codex-seg-v3`).
    pub fn code_merge(self) -> bool {
        self == Profile::V3
    }

    /// Tanımlayıcıları BPE öncesinde camelCase/snake_case olarak böl (`v1`/`v2`).
    pub fn split_ident(self) -> bool {
        !matches!(self, Profile::V3)
    }
}

impl std::fmt::Display for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
pub const VOCAB_FORMAT: &str = "codex-vocab";

/// URL şemaları (korumalı atom: `https://` ve ` https://`).
pub const SCHEMES: [&str; 9] = ["http", "https", "file", "ws", "wss", "ftp", "ftps", "ssh", "git"];

/// Lexer'ın `Atom` olarak yayımlayabileceği bütün yüzeyler (deterministik sıra).
pub fn protected_atoms() -> Vec<Vec<u8>> {
    let mut base: Vec<Vec<u8>> = crate::lang::all_protected_surfaces().iter().map(|s| s.as_bytes().to_vec()).collect();
    for s in ["/*", "*/", "${", "$(", "$(("] {
        base.push(s.as_bytes().to_vec());
    }
    // Matematik / LaTeX korumalı ayraç ve kontrol sembolleri
    for s in ["$$", r"\\", r"\(", r"\)", r"\[", r"\]", r"\{", r"\}", r"\,", r"\;", r"\!", r"\:", r"\%", r"\$", r"\_", "```"] {
        base.push(s.as_bytes().to_vec());
    }
    for s in SCHEMES {
        base.push(format!("{s}://").into_bytes());
    }
    let mut v: Vec<Vec<u8>> = Vec::new();
    for s in &base {
        v.push(s.clone());
        let mut sp = vec![b' '];
        sp.extend_from_slice(s);
        v.push(sp);
    }
    v.push(b"    ".to_vec());
    v.push(b"        ".to_vec());
    v.push(b"\r\n".to_vec());
    v.retain(|s| s.len() > 1);
    v.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    v.dedup();
    v
}

#[derive(Serialize, Deserialize)]
struct VocabFile {
    format: String,
    version: u32,
    name: String,
    profile: String,
    size: u32,
    specials: Vec<String>,
    atoms: Vec<String>,
    merges: Vec<[u32; 3]>,
    #[serde(default)]
    hash: String,
    #[serde(default)]
    training: serde_json::Value,
}

static NEXT_UID: AtomicU64 = AtomicU64::new(1);

/// Değişmez sözlük.
/// Satır içi anahtarlı kısa yüzey sınırı.
pub const SHORT_MAX: usize = 7;

/// 1..=7 baytlık yüzeyin çakışmasız u64 anahtarı: baytlar (küçük uçlu) | uzunluk << 56.
#[inline]
fn short_key(s: &[u8]) -> u64 {
    debug_assert!(!s.is_empty() && s.len() <= SHORT_MAX);
    let mut b = [0u8; 8];
    b[..s.len()].copy_from_slice(s);
    u64::from_le_bytes(b) | ((s.len() as u64) << 56)
}

pub struct Vocab {
    name: String,
    profile: Profile,
    surfaces: Vec<Box<[u8]>>,
    n_atoms: u32,
    merges: Vec<[u32; 3]>,
    /// `(a << 32) | b` → `(rank << 32) | sonuç`
    pairs: FxHashMap<u64, u64>,
    lookup: FxHashMap<Box<[u8]>, u32>,
    /// ≤ [`SHORT_MAX`] baytlık yüzeyler: anahtar satır içi (`short_key`), işaretçi takibi yok.
    short: FxHashMap<u64, u32>,
    /// Kimlik → yüzey uzunluğu (sıcak yolda yüzeye inmeden).
    lens: Vec<u16>,
    hash: String,
    training: serde_json::Value,
    max_len: usize,
    /// Süreç içi benzersiz kimlik (iş parçacığı önbelleği anahtarı).
    uid: u64,
}

impl std::fmt::Debug for Vocab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Vocab({}, {} kimlik, {})", self.name, self.surfaces.len(), &self.hash[..12])
    }
}

impl Vocab {
    /// Birleştirmesiz temel sözlük (varsayılan profil): kontrol + baytlar + atomlar.
    pub fn base(name: &str) -> Vocab {
        Self::base_with(name, Profile::DEFAULT)
    }

    /// Birleştirmesiz temel sözlük, verilen profille.
    pub fn base_with(name: &str, profile: Profile) -> Vocab {
        let atoms = protected_atoms();
        Self::build(name, profile, &atoms, &[], serde_json::Value::Null).expect("temel sözlük")
    }

    fn build(name: &str, profile: Profile, atoms: &[Vec<u8>], merges: &[[u32; 3]], training: serde_json::Value) -> Result<Vocab> {
        let mut surfaces: Vec<Box<[u8]>> = Vec::with_capacity(N_BASE as usize + atoms.len() + merges.len());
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
        for a in atoms {
            if a.len() < 2 {
                return Err(CodexError::Vocab(format!("atom en az iki bayt olmalı: {a:?}")));
            }
            if lookup.contains_key(a.as_slice()) {
                return Err(CodexError::Vocab(format!("yinelenen atom: {:?}", String::from_utf8_lossy(a))));
            }
            let id = surfaces.len() as u32;
            surfaces.push(a.clone().into_boxed_slice());
            lookup.insert(a.clone().into_boxed_slice(), id);
        }
        let n_atoms = atoms.len() as u32;
        let mut pairs: FxHashMap<u64, u64> = FxHashMap::default();
        for (rank, &[a, b, r]) in merges.iter().enumerate() {
            let n = surfaces.len() as u32;
            if a < N_SPECIAL || b < N_SPECIAL || a >= n || b >= n {
                return Err(CodexError::Vocab(format!("birleştirme {rank}: geçersiz girdi ({a},{b})")));
            }
            let mut cat = surfaces[a as usize].to_vec();
            cat.extend_from_slice(&surfaces[b as usize]);
            match lookup.get(cat.as_slice()) {
                Some(&e) => {
                    if e != r {
                        return Err(CodexError::Vocab(format!("birleştirme {rank}: yüzey {e} kimliğinde, dosyada {r}")));
                    }
                }
                None => {
                    if r != n {
                        return Err(CodexError::Vocab(format!("birleştirme {rank}: yeni kimlik {n} beklenirken {r}")));
                    }
                    surfaces.push(cat.clone().into_boxed_slice());
                    lookup.insert(cat.into_boxed_slice(), r);
                }
            }
            let key = ((a as u64) << 32) | b as u64;
            if pairs.insert(key, ((rank as u64) << 32) | r as u64).is_some() {
                return Err(CodexError::Vocab(format!("birleştirme {rank}: yinelenen çift ({a},{b})")));
            }
        }
        let mut d = Digest::new();
        d.str("codex-vocab-v1");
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
            d.u64(m[0] as u64);
            d.u64(m[1] as u64);
            d.u64(m[2] as u64);
        }
        let max_len = surfaces.iter().map(|s| s.len()).max().unwrap_or(1);
        let short = lookup.iter().filter(|(k, _)| k.len() <= SHORT_MAX).map(|(k, &v)| (short_key(k), v)).collect();
        let lens = surfaces.iter().map(|s| s.len() as u16).collect();
        Ok(Vocab {
            name: name.to_string(),
            profile,
            surfaces,
            n_atoms,
            merges: merges.to_vec(),
            pairs,
            lookup,
            short,
            lens,
            hash: d.finish_hex(),
            training,
            max_len,
            uid: NEXT_UID.fetch_add(1, Ordering::Relaxed),
        })
    }

    /// Eğitici çıktısından sözlük.
    pub fn from_parts(name: &str, profile: Profile, atoms: &[Vec<u8>], merges: &[[u32; 3]], training: serde_json::Value) -> Result<Vocab> {
        Self::build(name, profile, atoms, merges, training)
    }

    pub fn from_json(s: &str) -> Result<Vocab> {
        let f: VocabFile = serde_json::from_str(s)?;
        if f.format != VOCAB_FORMAT || f.version != 1 {
            return Err(CodexError::Vocab(format!("desteklenmeyen sözlük biçimi {} v{}", f.format, f.version)));
        }
        let Some(profile) = Profile::parse(&f.profile).filter(|p| p.as_str() == f.profile) else {
            return Err(CodexError::Vocab(format!("bilinmeyen segmentasyon profili: {}", f.profile)));
        };
        if f.specials.iter().map(|s| s.as_str()).ne(SPECIALS.iter().copied()) {
            return Err(CodexError::Vocab("kontrol kimlikleri KoktenV2 düzeniyle uyuşmuyor".into()));
        }
        let atoms: Vec<Vec<u8>> = f.atoms.iter().map(|s| s.as_bytes().to_vec()).collect();
        let v = Self::build(&f.name, profile, &atoms, &f.merges, f.training)?;
        if v.len() as u32 != f.size {
            return Err(CodexError::Vocab(format!("boyut {} beklenirken {}", f.size, v.len())));
        }
        if !f.hash.is_empty() && f.hash != v.hash {
            return Err(CodexError::Vocab(format!("sözlük özeti uyuşmuyor ({} ≠ {})", f.hash, v.hash)));
        }
        Ok(v)
    }

    pub fn load(path: &std::path::Path) -> Result<Vocab> {
        let s = std::fs::read_to_string(path).map_err(|e| CodexError::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&s)
    }

    pub fn to_json(&self) -> String {
        let atoms = (N_BASE..N_BASE + self.n_atoms).map(|i| String::from_utf8(self.surfaces[i as usize].to_vec()).expect("atomlar ASCII")).collect();
        let f = VocabFile {
            format: VOCAB_FORMAT.into(),
            version: 1,
            name: self.name.clone(),
            profile: self.profile.as_str().into(),
            size: self.len() as u32,
            specials: SPECIALS.iter().map(|s| s.to_string()).collect(),
            atoms,
            merges: self.merges.clone(),
            hash: self.hash.clone(),
            training: self.training.clone(),
        };
        // birleştirmeler satır başına bir öğe: diff dostu
        let mut s = serde_json::to_string_pretty(&f).unwrap();
        s = compact_triples(&s);
        s
    }

    /// Gömülü 32K kod sözlüğünü çözümler (paylaşımlı örnek için `Tokenizer::builtin`).
    pub fn builtin_owned() -> Vocab {
        let raw: &[u8] = include_bytes!("../vocab/codex-32k.json");
        if raw.is_empty() {
            return Vocab::base("codex-base");
        }
        Vocab::from_json(std::str::from_utf8(raw).expect("UTF-8")).expect("gömülü sözlük geçerli olmalı")
    }

    /// Sözlüğün eğitildiği segmentasyon profili.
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
    pub fn n_atoms(&self) -> u32 {
        self.n_atoms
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
    /// Atom kimlik aralığı.
    pub fn atom_range(&self) -> std::ops::Range<u32> {
        N_BASE..N_BASE + self.n_atoms
    }

    /// Kimliğin bayt yüzeyi (kontrol kimlikleri boş).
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

    /// Kimliğin yüzey uzunluğu (bilinmeyen kimlik 0).
    #[inline]
    pub fn surface_len(&self, id: u32) -> usize {
        self.lens.get(id as usize).copied().unwrap_or(0) as usize
    }

    /// Kontrol adı ya da rol adından kimlik (`<s>`, `<extra_3>`, `<fim_prefix>` …).
    pub fn special_id(&self, name: &str) -> Option<u32> {
        SPECIALS.iter().position(|&s| s == name).map(|i| i as u32).or_else(|| CONTROL_ROLES.iter().find(|r| r.2 == name).map(|r| r.0))
    }

    #[inline]
    pub fn is_special(id: u32) -> bool {
        id < N_SPECIAL
    }

    /// Görüntüleme adı (kontrol adı ya da kayıplı UTF-8).
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        if (id as usize) >= self.surfaces.len() {
            return None;
        }
        if id < N_SPECIAL {
            if (FIM_PREFIX..=FIM_PAD).contains(&id) {
                return control_role(id).map(str::to_string);
            }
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

fn compact_triples(s: &str) -> String {
    // serde pretty `[\n  a,\n  b,\n  c\n]` → `[a, b, c]` (yalnız 3'lü sayı dizileri)
    let mut out = String::with_capacity(s.len());
    let lines: Vec<&str> = s.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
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
        assert_eq!(v.get(b"a"), Some(BYTE_BASE + b'a' as u32));
        assert_eq!(v.get(b"<s>"), None, "kontrol adı içerikte aranmaz");
        assert_eq!(v.special_id("<s>"), Some(BOS));
        assert!(v.get(b" https://").is_some());
        assert!(v.get(b"        ").is_some());
        assert!(v.get(b" ->").is_some());
        let atoms = protected_atoms();
        let ab = (v.get(b"a").unwrap(), v.get(b"b").unwrap());
        let merges = vec![[ab.0, ab.1, v.len() as u32]];
        let v2 = Vocab::from_parts("t2", Profile::DEFAULT, &atoms, &merges, serde_json::Value::Null).unwrap();
        let js = v2.to_json();
        let v3 = Vocab::from_json(&js).unwrap();
        assert_eq!(v3.hash(), v2.hash());
        assert_eq!(v3.get(b"ab"), Some(v.len() as u32));
        assert_eq!(v3.merge(ab.0, ab.1), Some((0, v.len() as u32)));
    }
}
