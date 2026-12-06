//! Üçlü birleşik sözlük (`quatron-unified-v1`, Quatron Typer V3): Codex `code.*` + KoktenV2
//! `tr.*` + EnglishTokenizer `en.*`.
//!
//! Bu modül Codex'teki birleştirme algoritmasının (`codex_core::unified`) İngilizce tarafta
//! bağımsız, **bayt bayt aynı** çıktı veren yeniden uygulamasıdır; Codex ve Kökten sözlükleri
//! yalnız **okunur** (kendi biçimlerinde, özetleri yeniden hesaplanarak doğrulanır).
//!
//! Düzen:
//!
//! * `0..16` ortak kontrol satırları (adlar üç projede aynı); rol kaydı üç projenin birleşimidir
//!   ([`UNIFIED_CONTROL_ROLES`]: Kökten chat 8–10, Codex FIM 11–14). İngilizce yalnız chat
//!   rollerini kullanır; Faz 1 kontrol düzeni değişmez.
//! * `16..272` 256 tek-bayt satırı (her alan paylaşır, tam bayt geri dönüşü).
//! * İçerik blokları sabit sırada `code | tr | en`; blok boyutları hedef boyut ve ağırlıklardan
//!   (`[50, 35, 15]`) gelir, hedef 128'e hizalıdır ([`TARGETS`]: 65.536 / 81.920 / 97.920).
//! * Aynı bayt yüzeyi tek satırdır: sonraki alanın adayı önceki bloktaki satırı paylaşır
//!   (`domains` bit maskesi) ve satır harcamaz. Doldurulamayan satırlar **yedek**tir (yüzeysiz,
//!   örneklemede/kayıpta maskelenir).
//!
//! İngilizce alanı: aday listesi İngilizce sözlüğün içerik yüzeyleridir (kimlik sırası = ilk
//! oluşturan birleştirmenin rank sırası). Blok dolana dek açılan satırlar bir **rank öneki**
//! oluşturur; [`UnifiedVocab::en_adapter`] bu öneki kesilmiş, geçerli bir `english-vocab`
//! sözlüğü olarak dışa aktarır (kimlikler kaynakla aynı) ve indirgenmiş kimlik → birleşik satır
//! tablosunu verir. İngilizce kodlama kendi tarayıcı + sınır kısıtlı BPE'siyle yapılır, kimlikler
//! tabloyla birleşik satırlara eşlenir; kanal tensörü (`T × C`) aynı tokenlara hizalıdır.
//!
//! KOKTEN2S: [`write_unified_shard`] Codex'in kimlik yolu yazıcısıyla aynı baytları üretir;
//! [`write_unified_en_shard`] buna `core.token_start/end` ve `en.feat_value/status` (`T × C`)
//! ekler. [`parse_quatron`] Codex'in okuyucusuyla aynı kuralları denetler.

use crate::encoder::{Tokenizer, VectorOptions};
use crate::error::{EnError, Result};
use crate::ext::{ExtOptions, NCH_V2};
use crate::hash::{hex, sha256_hex, unhex, Digest};
use crate::registry::NCH;
use crate::shard::{ColumnInfo, SHARD_MAGIC, SHARD_VERSION};
use crate::vocab::{Vocab, N_BASE, N_SPECIAL, SPECIALS};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const UNIFIED_FORMAT: &str = "quatron-unified-vocab";
pub const UNIFIED_PROFILE: &str = "quatron-unified-v1";
/// Aday boyutları (128 satırlık grup: 512 / 640 / 765).
pub const TARGETS: [u32; 3] = [65_536, 81_920, 97_920];
pub const ALIGN: u32 = 128;
pub const DEFAULT_WEIGHTS: [u32; 3] = [50, 35, 15];
/// Eşlenmemiş kaynak kimliği.
pub const UNMAPPED: u32 = u32::MAX;

/// Birleşik kontrol rolü kaydı `(kimlik, yuva adı, rol adı, görev)`: Kökten chat + Codex FIM.
pub const UNIFIED_CONTROL_ROLES: [(u32, &str, &str, &str); 7] = [
    (8, "<extra_0>", "<|user|>", "chat"),
    (9, "<extra_1>", "<|assistant|>", "chat"),
    (10, "<extra_2>", "<|system|>", "chat"),
    (11, "<extra_3>", "<fim_prefix>", "fim"),
    (12, "<extra_4>", "<fim_middle>", "fim"),
    (13, "<extra_5>", "<fim_suffix>", "fim"),
    (14, "<extra_6>", "<fim_pad>", "fim"),
];

fn verr(m: impl Into<String>) -> EnError {
    EnError::Vocab(m.into())
}

fn serr(m: impl Into<String>) -> EnError {
    EnError::Schema(m.into())
}

/// Birleşik rol kaydının İngilizce Faz 1 kaydıyla ve kontrol adlarıyla uyumu: kimlikler 4..15
/// aralığında ve benzersiz, yuva adları `SPECIALS` ile aynı, İngilizce roller kayıtta aynen var.
pub fn validate_unified_roles() -> std::result::Result<(), String> {
    let mut seen = BTreeSet::new();
    for &(id, slot, role, task) in &UNIFIED_CONTROL_ROLES {
        if !(4..16).contains(&id) || id == 7 || !seen.insert(id) {
            return Err(format!("rol kimliği {id} geçersiz ya da yinelenmiş"));
        }
        if SPECIALS[id as usize] != slot || role.is_empty() || !matches!(task, "chat" | "fim") {
            return Err(format!("rol {id}: yuva {slot} / {role} / {task} tutarsız"));
        }
    }
    for r in crate::vocab::CONTROL_ROLES {
        if !UNIFIED_CONTROL_ROLES.iter().any(|u| u.0 == r.0 && u.1 == r.1 && u.2 == r.2 && u.3 == r.3) {
            return Err(format!("İngilizce rolü {} birleşik kayıtta yok", r.2));
        }
    }
    Ok(())
}

/// İçerik alanı.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Domain {
    #[serde(rename = "code")]
    Code,
    #[serde(rename = "tr")]
    Tr,
    #[serde(rename = "en")]
    En,
}

impl Domain {
    pub const ALL: [Domain; 3] = [Domain::Code, Domain::Tr, Domain::En];
    pub fn ns(self) -> &'static str {
        match self {
            Domain::Code => "code",
            Domain::Tr => "tr",
            Domain::En => "en",
        }
    }
    pub fn parse(s: &str) -> Option<Domain> {
        Domain::ALL.into_iter().find(|d| d.ns() == s)
    }
    pub fn idx(self) -> usize {
        self as usize
    }
    pub fn bit(self) -> u8 {
        1 << self.idx()
    }
}

/// Bütün alanlar (kontrol ve bayt satırları).
pub const ALL_DOMAINS: u8 = 0b111;

// ---------------------------------------------------------------------------
// Salt okunur kaynaklar: Codex `codex-vocab` v1 ve KoktenV2 `kokten-vocab` v1
// ---------------------------------------------------------------------------

pub const CODEX_VOCAB_FORMAT: &str = "codex-vocab";

#[derive(Deserialize)]
struct CodexFile {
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
}

/// Codex sözlüğünün salt okunur görünümü (yüzeyler, atomlar, birleştirmeler). Özet Codex'in
/// `codex-vocab-v1` tanımıyla yeniden hesaplanır ve dosyadakiyle karşılaştırılır.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodexVocab {
    pub name: String,
    pub profile: String,
    pub surfaces: Vec<Vec<u8>>,
    pub n_atoms: u32,
    pub merges: Vec<[u32; 3]>,
    pub hash: String,
}

impl CodexVocab {
    pub fn from_json(s: &str) -> Result<CodexVocab> {
        let f: CodexFile = serde_json::from_str(s).map_err(|e| verr(format!("codex-vocab: {e}")))?;
        if f.format != CODEX_VOCAB_FORMAT || f.version != 1 {
            return Err(verr(format!("desteklenmeyen Codex sözlük biçimi {} v{}", f.format, f.version)));
        }
        if f.specials.iter().map(|s| s.as_str()).ne(SPECIALS.iter().copied()) {
            return Err(verr("Codex kontrol adları ortak düzenle uyuşmuyor"));
        }
        let mut surfaces: Vec<Vec<u8>> = (0..N_SPECIAL).map(|_| Vec::new()).collect();
        surfaces.extend((0..=255u8).map(|b| vec![b]));
        let mut lookup: FxHashMap<Vec<u8>, u32> =
            surfaces.iter().enumerate().skip(N_SPECIAL as usize).map(|(i, s)| (s.clone(), i as u32)).collect();
        for a in &f.atoms {
            let a = a.as_bytes().to_vec();
            if a.len() < 2 || lookup.contains_key(&a) {
                return Err(verr(format!("Codex atomu geçersiz ya da yinelenmiş: {:?}", String::from_utf8_lossy(&a))));
            }
            lookup.insert(a.clone(), surfaces.len() as u32);
            surfaces.push(a);
        }
        let mut pairs: FxHashMap<u64, ()> = FxHashMap::default();
        for (rank, &[a, b, r]) in f.merges.iter().enumerate() {
            let n = surfaces.len() as u32;
            if a < N_SPECIAL || b < N_SPECIAL || a >= n || b >= n {
                return Err(verr(format!("Codex birleştirme {rank}: geçersiz girdi ({a},{b})")));
            }
            let mut cat = surfaces[a as usize].clone();
            cat.extend_from_slice(&surfaces[b as usize]);
            match lookup.get(&cat) {
                Some(&e) if e != r => return Err(verr(format!("Codex birleştirme {rank}: yüzey {e} kimliğinde, dosyada {r}"))),
                Some(_) => {}
                None => {
                    if r != n {
                        return Err(verr(format!("Codex birleştirme {rank}: yeni kimlik {n} beklenirken {r}")));
                    }
                    lookup.insert(cat.clone(), r);
                    surfaces.push(cat);
                }
            }
            if pairs.insert(((a as u64) << 32) | b as u64, ()).is_some() {
                return Err(verr(format!("Codex birleştirme {rank}: yinelenen çift")));
            }
        }
        let mut d = Digest::new();
        d.str("codex-vocab-v1");
        d.str(&f.profile);
        for s in SPECIALS {
            d.str(s);
        }
        d.u64(surfaces.len() as u64);
        for s in &surfaces {
            d.bytes(s);
        }
        d.u64(f.merges.len() as u64);
        for m in &f.merges {
            d.u64(m[0] as u64).u64(m[1] as u64).u64(m[2] as u64);
        }
        let hash = d.finish_hex();
        if surfaces.len() as u32 != f.size {
            return Err(verr(format!("Codex sözlüğü: boyut {} beklenirken {}", f.size, surfaces.len())));
        }
        if !f.hash.is_empty() && f.hash != hash {
            return Err(verr(format!("Codex sözlük özeti uyuşmuyor ({} ≠ {hash})", f.hash)));
        }
        Ok(CodexVocab { name: f.name, profile: f.profile, n_atoms: f.atoms.len() as u32, surfaces, merges: f.merges, hash })
    }

    pub fn load(path: &std::path::Path) -> Result<CodexVocab> {
        let s = std::fs::read_to_string(path).map_err(|e| EnError::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&s)
    }
    pub fn len(&self) -> usize {
        self.surfaces.len()
    }
    pub fn is_empty(&self) -> bool {
        self.surfaces.is_empty()
    }
    pub fn atom_range(&self) -> std::ops::Range<u32> {
        N_BASE..N_BASE + self.n_atoms
    }
    pub fn surface(&self, id: u32) -> &[u8] {
        self.surfaces.get(id as usize).map(|s| &s[..]).unwrap_or(&[])
    }
}

pub const KOKTEN_FORMAT: &str = "kokten-vocab";
pub const KOKTEN_KINDS: [&str; 9] = ["special", "byte", "char", "space", "punct", "digit", "suffix", "root", "subword"];
/// Kökten'de korumalı (her hedefte tutulan) türler.
pub const KOKTEN_PROTECTED: [&str; 5] = ["char", "space", "punct", "digit", "suffix"];

#[derive(Serialize, Deserialize)]
struct KTok {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    t: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    b: Option<String>,
    k: String,
}

#[derive(Serialize, Deserialize)]
struct KFile {
    format: String,
    version: u32,
    name: String,
    tokens: Vec<KTok>,
    merges: Vec<[u32; 3]>,
}

/// KoktenV2 sözlüğünün salt okunur görünümü (yüzeyler, türler, `[a, b, sonuç]` birleştirmeleri).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KoktenVocab {
    pub name: String,
    pub surfaces: Vec<Vec<u8>>,
    pub kinds: Vec<String>,
    pub merges: Vec<[u32; 3]>,
    /// Kaynak JSON'un SHA-256'sı.
    pub sha256: String,
}

impl KoktenVocab {
    pub fn from_json(s: &str) -> Result<KoktenVocab> {
        let f: KFile = serde_json::from_str(s).map_err(|e| verr(format!("kokten-vocab: {e}")))?;
        if f.format != KOKTEN_FORMAT || f.version != 1 {
            return Err(verr(format!("bilinmeyen Kökten sözlük biçimi {} v{}", f.format, f.version)));
        }
        let n = f.tokens.len();
        if n < N_BASE as usize {
            return Err(verr(format!("Kökten sözlüğü {n} satır: kontrol + bayt satırları eksik")));
        }
        let mut surfaces = Vec::with_capacity(n);
        let mut kinds = Vec::with_capacity(n);
        for (i, t) in f.tokens.into_iter().enumerate() {
            let s = match (t.t, t.b) {
                (Some(t), _) => t.into_bytes(),
                (None, Some(b)) => unhex(&b).ok_or_else(|| verr(format!("Kökten kimlik {i}: bozuk onaltılık")))?,
                _ => return Err(verr(format!("Kökten kimlik {i} yüzeysiz"))),
            };
            if !KOKTEN_KINDS.contains(&t.k.as_str()) {
                return Err(verr(format!("Kökten kimlik {i}: bilinmeyen tür {}", t.k)));
            }
            surfaces.push(s);
            kinds.push(t.k);
        }
        let v = KoktenVocab { name: f.name, surfaces, kinds, merges: f.merges, sha256: sha256_hex(s.as_bytes()) };
        v.check()?;
        Ok(v)
    }

    pub fn load(path: &std::path::Path) -> Result<KoktenVocab> {
        let s = std::fs::read_to_string(path).map_err(|e| EnError::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&s)
    }

    /// Ortak sözleşme: 0..16 kontrol (adları `SPECIALS`), 16..272 bayt 0..255, içerik boş değil
    /// ve tekil, kontrol içerikten sonra gelmez, birleştirme kimlikleri geçerli.
    fn check(&self) -> Result<()> {
        for (i, name) in SPECIALS.iter().enumerate() {
            if self.kinds[i] != "special" || self.surfaces[i] != name.as_bytes() {
                return Err(verr(format!("Kökten kontrol {i}: {:?} beklenen {name}", String::from_utf8_lossy(&self.surfaces[i]))));
            }
        }
        for b in 0..256usize {
            let i = N_SPECIAL as usize + b;
            if self.surfaces[i] != [b as u8] {
                return Err(verr(format!("Kökten kimlik {i}: bayt {b:#04x} bekleniyordu")));
            }
        }
        let mut seen: FxHashMap<&[u8], u32> = FxHashMap::default();
        for i in N_SPECIAL as usize..self.surfaces.len() {
            if self.kinds[i] == "special" {
                return Err(verr(format!("Kökten kontrol kimliği {i} içerikten sonra")));
            }
            if self.surfaces[i].is_empty() {
                return Err(verr(format!("Kökten kimlik {i} boş yüzeyli")));
            }
            if let Some(j) = seen.insert(&self.surfaces[i], i as u32) {
                return Err(verr(format!("Kökten yinelenen yüzey: {j} ve {i}")));
            }
        }
        let n = self.surfaces.len() as u32;
        for (r, m) in self.merges.iter().enumerate() {
            if m.iter().any(|&x| x >= n) || m[2] < N_BASE {
                return Err(verr(format!("Kökten birleştirme {r}: geçersiz kimlik {m:?}")));
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.surfaces.len()
    }
    pub fn is_empty(&self) -> bool {
        self.surfaces.is_empty()
    }

    /// Kökten'in kendi `to_json` biçimi: geçerli UTF-8 (bayt türünde yalnız ASCII) `t`,
    /// diğerleri onaltılık `b`.
    pub fn to_json(&self) -> String {
        let tokens = self
            .surfaces
            .iter()
            .zip(&self.kinds)
            .map(|(s, k)| match std::str::from_utf8(s) {
                Ok(t) if k != "byte" || s.is_ascii() => KTok { t: Some(t.to_string()), b: None, k: k.clone() },
                _ => KTok { t: None, b: Some(hex(s)), k: k.clone() },
            })
            .collect();
        serde_json::to_string(&KFile {
            format: KOKTEN_FORMAT.into(),
            version: 1,
            name: self.name.clone(),
            tokens,
            merges: self.merges.clone(),
        })
        .expect("json")
    }
}

/// İngilizce sözlüğün birleşik adayları: içerik yüzeyleri kimlik sırasıyla (`N_BASE..`).
pub fn en_surfaces(v: &Vocab) -> Vec<Vec<u8>> {
    (N_BASE..v.len() as u32).map(|id| v.surface(id).to_vec()).collect()
}

fn en_digest(surfaces: &[Vec<u8>]) -> String {
    let mut d = Digest::new();
    for s in surfaces {
        d.bytes(s);
    }
    d.finish_hex()
}

// ---------------------------------------------------------------------------
// Birleşik sözlük
// ---------------------------------------------------------------------------

/// Birleştirme ayarları.
#[derive(Clone, Debug)]
pub struct UnifiedConfig {
    pub name: String,
    pub target: u32,
    /// İçerik satırlarının alanlara bölünüşü: `[code, tr, en]`.
    pub weights: [u32; 3],
    /// İsteğe bağlı Türkçe öncelik listesi (derlem frekansına göre sıralı yüzeyler).
    pub tr_priority: Vec<Vec<u8>>,
}

impl UnifiedConfig {
    pub fn new(target: u32) -> UnifiedConfig {
        UnifiedConfig { name: format!("quatron-unified-{target}"), target, weights: DEFAULT_WEIGHTS, tr_priority: Vec::new() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RowKind {
    Control,
    Byte,
    Content,
    /// Hizalama/doldurulamayan blok satırı: örneklemede ve kayıpta maskelenir.
    Reserved,
}

/// Birleşik satır.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct URow {
    pub surface: Vec<u8>,
    /// Satırı kullanan alanlar (yedek satırda: bloğun sahibi).
    pub domains: u8,
    pub kind: RowKind,
}

/// Kaynak sözlük özeti.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceInfo {
    pub domain: Domain,
    pub name: String,
    pub hash: String,
    pub len: u64,
    pub mapped: u64,
    pub merges_total: u64,
    pub merges_kept: u64,
}

/// Birleşik sözlük istatistikleri.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnifiedStats {
    pub size: u32,
    pub content_rows: u32,
    /// Alan başına açılan yeni satır (`code`, `tr`, `en`).
    pub introduced: [u32; 3],
    /// Alan başına yedek (maskeli) satır.
    pub reserved: [u32; 3],
    /// En az iki alanın paylaştığı içerik satırı.
    pub shared_rows: u32,
    /// Alan başına kullanılan satır (paylaşılanlar dahil).
    pub used_by: [u32; 3],
}

/// Birleşik sözlük.
#[derive(Clone, Debug)]
pub struct UnifiedVocab {
    pub name: String,
    pub size: u32,
    pub weights: [u32; 3],
    pub rows: Vec<URow>,
    /// Alan blokları `[code, tr, en]` (yarı açık).
    pub blocks: [(u32, u32); 3],
    /// Codex kimliği → birleşik satır.
    pub code_map: Vec<u32>,
    /// Kökten kimliği → birleşik satır.
    pub tr_map: Vec<u32>,
    /// İngilizce aday sırası (İngilizce kimlik − `N_BASE`) → birleşik satır.
    pub en_map: Vec<u32>,
    /// Codex segmentasyon profili ve tutulan birleştirme öneki.
    pub code_profile: String,
    pub code_merges_kept: usize,
    /// Tutulan Kökten birleştirmeleri (Kökten kimlikleriyle, rank sırası).
    pub tr_merges: Vec<[u32; 3]>,
    pub sources: Vec<SourceInfo>,
    pub hash: String,
    index: FxHashMap<Vec<u8>, u32>,
}

struct Builder {
    rows: Vec<URow>,
    index: FxHashMap<Vec<u8>, u32>,
}

impl Builder {
    fn new() -> Builder {
        let mut rows = Vec::new();
        for _ in 0..N_SPECIAL {
            rows.push(URow { surface: Vec::new(), domains: ALL_DOMAINS, kind: RowKind::Control });
        }
        let mut index = FxHashMap::default();
        for b in 0..=255u8 {
            index.insert(vec![b], rows.len() as u32);
            rows.push(URow { surface: vec![b], domains: ALL_DOMAINS, kind: RowKind::Byte });
        }
        Builder { rows, index }
    }

    /// Var olan yüzeyi paylaşır ya da blokta yer varsa yeni satır açar.
    fn place(&mut self, s: &[u8], d: Domain, end: u32) -> Option<u32> {
        if let Some(&id) = self.index.get(s) {
            self.rows[id as usize].domains |= d.bit();
            return Some(id);
        }
        if s.is_empty() || self.rows.len() as u32 >= end {
            return None;
        }
        let id = self.rows.len() as u32;
        self.rows.push(URow { surface: s.to_vec(), domains: d.bit(), kind: RowKind::Content });
        self.index.insert(s.to_vec(), id);
        Some(id)
    }

    fn pad(&mut self, d: Domain, end: u32) {
        while (self.rows.len() as u32) < end {
            self.rows.push(URow { surface: Vec::new(), domains: d.bit(), kind: RowKind::Reserved });
        }
    }
}

/// Hedef boyut ve ağırlıklardan alan blokları.
pub fn blocks_for(target: u32, w: [u32; 3]) -> Result<[(u32, u32); 3]> {
    if target % ALIGN != 0 || target <= N_BASE {
        return Err(verr(format!("hedef boyut {target} 128'e hizalı ve {N_BASE}'den büyük olmalı")));
    }
    let sum: u64 = w.iter().map(|&x| x as u64).sum();
    if sum == 0 {
        return Err(verr("ağırlıkların toplamı sıfır"));
    }
    let content = (target - N_BASE) as u64;
    let c = (content * w[0] as u64 / sum) as u32;
    let t = (content * w[1] as u64 / sum) as u32;
    let a = N_BASE;
    Ok([(a, a + c), (a + c, a + c + t), (a + c + t, target)])
}

/// Birleştirme önekinin kapsadığı Codex kimlik sınırı (bazı birleştirmeler var olan atoma çıkar ve
/// yeni kimlik açmaz; yeni kimlikler rank sırasıyla ardışıktır).
fn code_limit(atom_end: u32, merges: &[[u32; 3]]) -> usize {
    atom_end as usize + merges.iter().filter(|m| m[2] >= atom_end).count()
}

fn trimmed_len(s: &[u8]) -> usize {
    s.len() - usize::from(s.first() == Some(&b' '))
}

/// Codex + Kökten + İngilizce adaylarından birleşik sözlük kurar (deterministik; Codex
/// `merge_unified_vocab` ile aynı girdi → bayt bayt aynı çıktı).
pub fn merge_unified_vocab(
    code: &CodexVocab,
    tr: Option<&KoktenVocab>,
    en: Option<&[Vec<u8>]>,
    cfg: &UnifiedConfig,
) -> Result<UnifiedVocab> {
    validate_unified_roles().map_err(verr)?;
    let blocks = blocks_for(cfg.target, cfg.weights)?;
    let mut b = Builder::new();
    let mut sources = Vec::new();

    // code: atomlar + birleştirme rank öneki.
    let mut code_map = vec![UNMAPPED; code.len()];
    for (id, m) in code_map.iter_mut().enumerate().take(N_BASE as usize) {
        *m = id as u32;
    }
    for id in code.atom_range() {
        code_map[id as usize] = b
            .place(code.surface(id), Domain::Code, blocks[0].1)
            .ok_or_else(|| verr(format!("hedef {} çok küçük: Codex korumalı atomları kod bloğuna sığmıyor", cfg.target)))?;
    }
    let mut kept = 0usize;
    for m in &code.merges {
        match b.place(code.surface(m[2]), Domain::Code, blocks[0].1) {
            Some(u) => {
                code_map[m[2] as usize] = u;
                kept += 1;
            }
            None => break,
        }
    }
    b.pad(Domain::Code, blocks[0].1);
    sources.push(SourceInfo {
        domain: Domain::Code,
        name: code.name.clone(),
        hash: code.hash.clone(),
        len: code.len() as u64,
        mapped: code_map.iter().filter(|&&x| x != UNMAPPED).count() as u64,
        merges_total: code.merges.len() as u64,
        merges_kept: kept as u64,
    });

    // tr: korumalı türler → birleştirme kapanışı → öncelik → kalan kökler.
    let mut tr_map = Vec::new();
    let mut tr_merges = Vec::new();
    if let Some(tr) = tr {
        let n = tr.len();
        tr_map = vec![UNMAPPED; n];
        for (id, m) in tr_map.iter_mut().enumerate().take(N_BASE as usize) {
            *m = id as u32;
        }
        let mut seen = vec![false; n];
        let mut order: Vec<u32> = Vec::with_capacity(n);
        let mut push = |id: u32, order: &mut Vec<u32>| {
            if id >= N_BASE && !seen[id as usize] {
                seen[id as usize] = true;
                order.push(id);
            }
        };
        for id in N_BASE..n as u32 {
            if KOKTEN_PROTECTED.contains(&tr.kinds[id as usize].as_str()) {
                push(id, &mut order);
            }
        }
        for m in &tr.merges {
            push(m[0], &mut order);
            push(m[1], &mut order);
            push(m[2], &mut order);
        }
        if !cfg.tr_priority.is_empty() {
            let look: FxHashMap<&[u8], u32> =
                tr.surfaces.iter().enumerate().skip(N_BASE as usize).map(|(i, s)| (&s[..], i as u32)).collect();
            for s in &cfg.tr_priority {
                if let Some(&id) = look.get(&s[..]) {
                    push(id, &mut order);
                }
            }
        }
        let mut rest: Vec<u32> = (N_BASE..n as u32).filter(|&id| !seen[id as usize]).collect();
        rest.sort_by_key(|&id| (trimmed_len(&tr.surfaces[id as usize]), id));
        order.extend(rest);
        for id in order {
            if let Some(u) = b.place(&tr.surfaces[id as usize], Domain::Tr, blocks[1].1) {
                tr_map[id as usize] = u;
            }
        }
        tr_merges = tr.merges.iter().copied().filter(|m| m.iter().all(|&x| tr_map[x as usize] != UNMAPPED)).collect();
        sources.push(SourceInfo {
            domain: Domain::Tr,
            name: tr.name.clone(),
            hash: tr.sha256.clone(),
            len: n as u64,
            mapped: tr_map.iter().filter(|&&x| x != UNMAPPED).count() as u64,
            merges_total: tr.merges.len() as u64,
            merges_kept: tr_merges.len() as u64,
        });
    }
    b.pad(Domain::Tr, blocks[1].1);

    // en: sıralı yüzey listesi.
    let mut en_map = Vec::new();
    if let Some(en) = en {
        en_map = vec![UNMAPPED; en.len()];
        for (i, s) in en.iter().enumerate() {
            if let Some(u) = b.place(s, Domain::En, blocks[2].1) {
                en_map[i] = u;
            }
        }
        sources.push(SourceInfo {
            domain: Domain::En,
            name: "en-surfaces".into(),
            hash: en_digest(en),
            len: en.len() as u64,
            mapped: en_map.iter().filter(|&&x| x != UNMAPPED).count() as u64,
            merges_total: 0,
            merges_kept: 0,
        });
    }
    b.pad(Domain::En, blocks[2].1);

    let mut uv = UnifiedVocab {
        name: cfg.name.clone(),
        size: cfg.target,
        weights: cfg.weights,
        rows: b.rows,
        blocks,
        code_map,
        tr_map,
        en_map,
        code_profile: code.profile.clone(),
        code_merges_kept: kept,
        tr_merges,
        sources,
        hash: String::new(),
        index: b.index,
    };
    uv.hash = uv.compute_hash();
    uv.validate()?;
    Ok(uv)
}

#[derive(Serialize, Deserialize)]
struct URowFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    t: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    b: Option<String>,
    d: u8,
    k: RowKind,
}

#[derive(Serialize, Deserialize)]
struct UFile {
    format: String,
    version: u32,
    profile: String,
    name: String,
    size: u32,
    weights: [u32; 3],
    blocks: [(u32, u32); 3],
    specials: Vec<String>,
    control_roles: Vec<(u32, String, String, String)>,
    code_profile: String,
    code_merges_kept: usize,
    sources: Vec<SourceInfo>,
    rows: Vec<URowFile>,
    code_map: Vec<i64>,
    tr_map: Vec<i64>,
    en_map: Vec<i64>,
    tr_merges: Vec<[u32; 3]>,
    hash: String,
}

fn enc_map(m: &[u32]) -> Vec<i64> {
    m.iter().map(|&x| if x == UNMAPPED { -1 } else { x as i64 }).collect()
}

fn dec_map(m: &[i64]) -> Result<Vec<u32>> {
    m.iter().map(|&x| if x == -1 { Ok(UNMAPPED) } else { u32::try_from(x).map_err(|_| verr(format!("bozuk eşleme değeri {x}"))) }).collect()
}

impl UnifiedVocab {
    /// Codex kaynağı + isteğe bağlı Kökten + İngilizce sözlüğünden birleşik sözlük.
    pub fn build(code: &CodexVocab, tr: Option<&KoktenVocab>, en: Option<&Vocab>, cfg: &UnifiedConfig) -> Result<UnifiedVocab> {
        let surf = en.map(en_surfaces);
        merge_unified_vocab(code, tr, surf.as_deref(), cfg)
    }

    fn compute_hash(&self) -> String {
        let mut d = Digest::new();
        d.str(UNIFIED_PROFILE).u64(self.size as u64);
        for w in self.weights {
            d.u64(w as u64);
        }
        for (a, e) in self.blocks {
            d.u64(a as u64).u64(e as u64);
        }
        for r in &self.rows {
            d.u64(r.kind as u64).u64(r.domains as u64).bytes(&r.surface);
        }
        d.str(&self.code_profile).u64(self.code_merges_kept as u64);
        for s in &self.sources {
            d.str(s.domain.ns()).str(&s.name).str(&s.hash).u64(s.merges_kept);
        }
        for m in [&self.code_map, &self.tr_map, &self.en_map] {
            d.u64(m.len() as u64);
            for &x in m.iter() {
                d.u64(x as u64);
            }
        }
        for m in &self.tr_merges {
            d.u64(m[0] as u64).u64(m[1] as u64).u64(m[2] as u64);
        }
        d.finish_hex()
    }

    /// Yapısal doğrulama (kaynaklar olmadan): boyut/hizalama, kontrol ve bayt satırları, blok
    /// sınırları, içerik tekilliği, yedek satırlar, eşleme hedefleri ve özet.
    pub fn validate(&self) -> Result<UnifiedStats> {
        if self.size % ALIGN != 0 || self.rows.len() != self.size as usize {
            return Err(verr(format!("boyut {} / satır {} (128 hizası)", self.size, self.rows.len())));
        }
        validate_unified_roles().map_err(verr)?;
        if blocks_for(self.size, self.weights)? != self.blocks {
            return Err(verr("blok sınırları ağırlıklarla tutmuyor"));
        }
        let mut st = UnifiedStats { size: self.size, ..Default::default() };
        let mut seen: FxHashMap<&[u8], u32> = FxHashMap::default();
        for (i, r) in self.rows.iter().enumerate() {
            let i = i as u32;
            let want = if i < N_SPECIAL {
                RowKind::Control
            } else if i < N_BASE {
                RowKind::Byte
            } else if r.kind == RowKind::Reserved {
                RowKind::Reserved
            } else {
                RowKind::Content
            };
            if r.kind != want {
                return Err(verr(format!("satır {i}: tür {:?}, beklenen {want:?}", r.kind)));
            }
            match r.kind {
                RowKind::Control => {
                    if !r.surface.is_empty() || r.domains != ALL_DOMAINS {
                        return Err(verr(format!("kontrol satırı {i} bozuk")));
                    }
                }
                RowKind::Byte => {
                    if r.surface != [(i - N_SPECIAL) as u8] || r.domains != ALL_DOMAINS {
                        return Err(verr(format!("bayt satırı {i} bozuk")));
                    }
                }
                RowKind::Reserved | RowKind::Content => {
                    let blk =
                        self.blocks.iter().position(|&(a, e)| i >= a && i < e).ok_or_else(|| verr(format!("satır {i} blok dışında")))?;
                    let owner = Domain::ALL[blk];
                    if r.kind == RowKind::Reserved {
                        if !r.surface.is_empty() || r.domains != owner.bit() {
                            return Err(verr(format!("yedek satır {i} bozuk")));
                        }
                        st.reserved[blk] += 1;
                        continue;
                    }
                    if r.surface.is_empty() || r.domains & owner.bit() == 0 || r.domains & !ALL_DOMAINS != 0 {
                        return Err(verr(format!("içerik satırı {i}: yüzey boş ya da blok sahibi {} yok", owner.ns())));
                    }
                    if (0..blk).any(|j| r.domains & Domain::ALL[j].bit() != 0) {
                        return Err(verr(format!("içerik satırı {i}: önceki alan bu yüzeyi kendi bloğunda açmalıydı")));
                    }
                    st.content_rows += 1;
                    st.introduced[blk] += 1;
                    if r.domains.count_ones() > 1 {
                        st.shared_rows += 1;
                    }
                    for d in Domain::ALL {
                        if r.domains & d.bit() != 0 {
                            st.used_by[d.idx()] += 1;
                        }
                    }
                }
            }
            if !r.surface.is_empty() {
                if let Some(j) = seen.insert(&r.surface, i) {
                    return Err(verr(format!("yinelenen yüzey: satır {j} ve {i}")));
                }
            }
        }
        for (d, m) in [(Domain::Code, &self.code_map), (Domain::Tr, &self.tr_map), (Domain::En, &self.en_map)] {
            for (src, &u) in m.iter().enumerate() {
                if u == UNMAPPED {
                    continue;
                }
                let r = self.rows.get(u as usize).ok_or_else(|| verr(format!("{} eşlemesi {src} → {u} aralık dışı", d.ns())))?;
                let ok = match r.kind {
                    RowKind::Control | RowKind::Byte => {
                        (d != Domain::En && src as u32 == u) || (d == Domain::En && r.kind == RowKind::Byte)
                    }
                    RowKind::Content => r.domains & d.bit() != 0,
                    RowKind::Reserved => false,
                };
                if !ok {
                    return Err(verr(format!("{} eşlemesi {src} → {u} geçersiz satıra", d.ns())));
                }
            }
        }
        for m in &self.tr_merges {
            if m.iter().any(|&x| !matches!(self.tr_map.get(x as usize), Some(&u) if u != UNMAPPED)) {
                return Err(verr(format!("tutulan Kökten birleştirmesi {m:?} eşlenmemiş kimlik içeriyor")));
            }
        }
        if self.compute_hash() != self.hash {
            return Err(verr("birleşik sözlük özeti tutmuyor"));
        }
        Ok(st)
    }

    /// Codex kaynağıyla çapraz denetim: eşlenen her kimliğin yüzeyi aynı, eşlenenler tam olarak
    /// atomlar + birleştirme öneki.
    pub fn check_code(&self, code: &CodexVocab) -> Result<()> {
        let src = self.source(Domain::Code).ok_or_else(|| verr("kod kaynağı yok"))?;
        if src.hash != code.hash || self.code_map.len() != code.len() {
            return Err(verr(format!("Codex sözlüğü uyuşmuyor ({} / {})", src.hash, code.hash)));
        }
        let limit = code_limit(code.atom_range().end, &code.merges[..self.code_merges_kept.min(code.merges.len())]);
        for (id, &u) in self.code_map.iter().enumerate() {
            let want_mapped = id < limit;
            if want_mapped != (u != UNMAPPED) {
                return Err(verr(format!("Codex kimliği {id}: önek dışında eşleme")));
            }
            if id >= N_SPECIAL as usize && want_mapped && self.rows[u as usize].surface != code.surface(id as u32) {
                return Err(verr(format!("Codex kimliği {id}: yüzey farklı")));
            }
        }
        Ok(())
    }

    /// Kökten kaynağıyla çapraz denetim (yüzeyler ve kontrol adları).
    pub fn check_tr(&self, tr: &KoktenVocab) -> Result<()> {
        let src = self.source(Domain::Tr).ok_or_else(|| verr("tr kaynağı yok"))?;
        if src.hash != tr.sha256 || self.tr_map.len() != tr.len() {
            return Err(verr("Kökten sözlüğü uyuşmuyor"));
        }
        for (id, &u) in self.tr_map.iter().enumerate() {
            if u != UNMAPPED && id >= N_SPECIAL as usize && self.rows[u as usize].surface != tr.surfaces[id] {
                return Err(verr(format!("Kökten kimliği {id}: yüzey farklı")));
            }
        }
        Ok(())
    }

    /// İngilizce kaynağıyla çapraz denetim: aday özeti, eşleme uzunluğu, yüzeyler ve rank öneki.
    pub fn check_en(&self, en: &Vocab) -> Result<usize> {
        let src = self.source(Domain::En).ok_or_else(|| verr("en kaynağı yok"))?;
        let surf = en_surfaces(en);
        if src.hash != en_digest(&surf) || self.en_map.len() != surf.len() {
            return Err(verr(format!("İngilizce sözlüğü ({}) bu birleşik sözlüğün en kaynağı değil", en.name())));
        }
        for (i, &u) in self.en_map.iter().enumerate() {
            if u != UNMAPPED && self.rows[u as usize].surface != surf[i] {
                return Err(verr(format!("İngilizce kimliği {}: yüzey farklı", i as u32 + N_BASE)));
            }
        }
        Ok(self.en_prefix(en))
    }

    /// Bütün sonuçları eşlenmiş en uzun İngilizce birleştirme öneki.
    fn en_prefix(&self, en: &Vocab) -> usize {
        en.merges()
            .iter()
            .take_while(|m| m.iter().all(|&x| x < N_BASE || self.en_map.get((x - N_BASE) as usize).is_some_and(|&u| u != UNMAPPED)))
            .count()
    }

    pub fn source(&self, d: Domain) -> Option<&SourceInfo> {
        self.sources.iter().find(|s| s.domain == d)
    }
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    /// Yüzey → birleşik satır.
    pub fn get(&self, s: &[u8]) -> Option<u32> {
        self.index.get(s).copied()
    }
    /// `1`: yedek satır (örneklemede ve kayıpta maskelenir).
    pub fn reserved_mask(&self) -> Vec<u8> {
        self.rows.iter().map(|r| u8::from(r.kind == RowKind::Reserved)).collect()
    }
    pub fn map_of(&self, d: Domain) -> &[u32] {
        match d {
            Domain::Code => &self.code_map,
            Domain::Tr => &self.tr_map,
            Domain::En => &self.en_map,
        }
    }

    /// Alan kimliklerini birleşik satırlara çevirir; eşlenmemiş kimlik hatadır. İngilizce
    /// kimlikleri kaynak kimlik uzayındadır (`< N_BASE` kontrol/bayt aynen geçer).
    pub fn map_ids(&self, d: Domain, ids: &[u32]) -> Result<Vec<u32>> {
        let m = self.map_of(d);
        ids.iter()
            .map(|&id| {
                let u = match d {
                    Domain::En if id < N_BASE => Some(id),
                    Domain::En => m.get((id - N_BASE) as usize).copied(),
                    _ => m.get(id as usize).copied(),
                };
                match u {
                    Some(u) if u != UNMAPPED => Ok(u),
                    _ => Err(verr(format!("{} kimliği {id} birleşik sözlükte yok", d.ns()))),
                }
            })
            .collect()
    }

    /// Birleşik kimlikleri baytlara çözer; kontrol satırları boş, yedek satır hatadır.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            let r = self.rows.get(id as usize).ok_or_else(|| verr(format!("kimlik {id} aralık dışı")))?;
            if r.kind == RowKind::Reserved {
                return Err(verr(format!("kimlik {id} yedek (maskeli) satır")));
            }
            out.extend_from_slice(&r.surface);
        }
        Ok(out)
    }

    /// Kökten adaptörü: tutulan Kökten kimlikleri (özgün sırada sıkıştırılmış) ile indirgenmiş
    /// `kokten-vocab` ve indirgenmiş kimlik → birleşik satır tablosu (Codex ile aynı).
    pub fn tr_adapter(&self, tr: &KoktenVocab) -> Result<(KoktenVocab, Vec<u32>)> {
        self.check_tr(tr)?;
        let mut newid = vec![UNMAPPED; tr.len()];
        let mut v = KoktenVocab { name: format!("{}+tr", tr.name), surfaces: vec![], kinds: vec![], merges: vec![], sha256: String::new() };
        let mut adapter = Vec::new();
        for (id, &u) in self.tr_map.iter().enumerate() {
            if u != UNMAPPED {
                newid[id] = v.surfaces.len() as u32;
                v.surfaces.push(tr.surfaces[id].clone());
                v.kinds.push(tr.kinds[id].clone());
                adapter.push(u);
            }
        }
        v.merges = self.tr_merges.iter().map(|m| [newid[m[0] as usize], newid[m[1] as usize], newid[m[2] as usize]]).collect();
        let v = KoktenVocab::from_json(&v.to_json())?;
        Ok((v, adapter))
    }

    /// İngilizce adaptörü: birleşik sözlükte tamamen eşlenen rank önekiyle kesilmiş, geçerli bir
    /// `english-vocab` (kimlikler kaynakla aynı; kökler ve profil korunur) ve kimlik → birleşik
    /// satır tablosu. Bu sözlükle kodlanan her kimlik birleşik sözlükte vardır.
    pub fn en_adapter(&self, en: &Vocab) -> Result<(Vocab, Vec<u32>)> {
        let kept = self.check_en(en)?;
        let training = json!({
            "unified": self.name,
            "unified_hash": self.hash,
            "source_vocab": en.name(),
            "source_hash": en.hash(),
            "merges_kept": kept,
            "merges_total": en.n_merges(),
        });
        let red = Vocab::from_parts(&format!("{}+en", en.name()), en.profile(), &en.merges()[..kept], en.stems(), training)?;
        let mut adapter = Vec::with_capacity(red.len());
        for id in 0..red.len() as u32 {
            if id < N_BASE {
                adapter.push(id);
                continue;
            }
            if red.surface(id) != en.surface(id) {
                return Err(verr(format!("İngilizce adaptörü: kimlik {id} kaynakla aynı değil")));
            }
            match self.en_map.get((id - N_BASE) as usize) {
                Some(&u) if u != UNMAPPED => adapter.push(u),
                _ => return Err(verr(format!("İngilizce adaptörü: kimlik {id} eşlenmemiş"))),
            }
        }
        Ok((red, adapter))
    }

    pub fn stats(&self) -> UnifiedStats {
        self.validate().unwrap_or_default()
    }

    pub fn to_json(&self) -> String {
        let rows = self
            .rows
            .iter()
            .skip(N_BASE as usize)
            .map(|r| {
                let (t, b) = match std::str::from_utf8(&r.surface) {
                    Ok(s) => (Some(s.to_string()), None),
                    Err(_) => (None, Some(hex(&r.surface))),
                };
                let (t, b) = if r.kind == RowKind::Reserved { (None, None) } else { (t, b) };
                URowFile { t, b, d: r.domains, k: r.kind }
            })
            .collect();
        let f = UFile {
            format: UNIFIED_FORMAT.into(),
            version: 1,
            profile: UNIFIED_PROFILE.into(),
            name: self.name.clone(),
            size: self.size,
            weights: self.weights,
            blocks: self.blocks,
            specials: SPECIALS.iter().map(|s| s.to_string()).collect(),
            control_roles: UNIFIED_CONTROL_ROLES.iter().map(|r| (r.0, r.1.to_string(), r.2.to_string(), r.3.to_string())).collect(),
            code_profile: self.code_profile.clone(),
            code_merges_kept: self.code_merges_kept,
            sources: self.sources.clone(),
            rows,
            code_map: enc_map(&self.code_map),
            tr_map: enc_map(&self.tr_map),
            en_map: enc_map(&self.en_map),
            tr_merges: self.tr_merges.clone(),
            hash: self.hash.clone(),
        };
        serde_json::to_string(&f).expect("json")
    }

    pub fn from_json(s: &str) -> Result<UnifiedVocab> {
        let f: UFile = serde_json::from_str(s).map_err(|e| verr(format!("{UNIFIED_FORMAT}: {e}")))?;
        if f.format != UNIFIED_FORMAT || f.version != 1 || f.profile != UNIFIED_PROFILE {
            return Err(verr(format!("desteklenmeyen birleşik sözlük {} v{} {}", f.format, f.version, f.profile)));
        }
        if f.specials != SPECIALS
            || f.control_roles.len() != UNIFIED_CONTROL_ROLES.len()
            || f.control_roles.iter().zip(UNIFIED_CONTROL_ROLES.iter()).any(|(a, b)| a.0 != b.0 || a.1 != b.1 || a.2 != b.2 || a.3 != b.3)
        {
            return Err(verr("kontrol adları/rol kaydı bu sürümle uyuşmuyor"));
        }
        let mut b = Builder::new();
        for (i, r) in f.rows.into_iter().enumerate() {
            let surface = match (r.t, r.b) {
                (Some(t), _) => t.into_bytes(),
                (None, Some(h)) => unhex(&h).ok_or_else(|| verr(format!("satır {}: bozuk onaltılık", i + N_BASE as usize)))?,
                _ => Vec::new(),
            };
            let id = b.rows.len() as u32;
            if r.k == RowKind::Content && b.index.insert(surface.clone(), id).is_some() {
                return Err(verr(format!("yinelenen yüzey satır {id}")));
            }
            b.rows.push(URow { surface, domains: r.d, kind: r.k });
        }
        let uv = UnifiedVocab {
            name: f.name,
            size: f.size,
            weights: f.weights,
            rows: b.rows,
            blocks: f.blocks,
            code_map: dec_map(&f.code_map)?,
            tr_map: dec_map(&f.tr_map)?,
            en_map: dec_map(&f.en_map)?,
            code_profile: f.code_profile,
            code_merges_kept: f.code_merges_kept,
            tr_merges: f.tr_merges,
            sources: f.sources,
            hash: f.hash,
            index: b.index,
        };
        uv.validate()?;
        Ok(uv)
    }

    pub fn load(path: &std::path::Path) -> Result<UnifiedVocab> {
        let s = std::fs::read_to_string(path).map_err(|e| EnError::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&s)
    }
}

// ---------------------------------------------------------------------------
// İngilizce kodlama: birleşik kimlikler + T × C kanal tensörü
// ---------------------------------------------------------------------------

/// Birleşik kimlikler ve onlara hizalı İngilizce kanal tensörü.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnifiedTensor {
    /// Birleşik satır kimlikleri (`T`).
    pub ids: Vec<u32>,
    /// Token bayt aralıkları (belge içi).
    pub start: Vec<u64>,
    pub end: Vec<u64>,
    /// Kanal sayısı (`C`): Faz 1 = 11, Faz 2 = 18.
    pub nch: usize,
    /// `T × C` satır öncelikli değer/durum.
    pub value: Vec<u8>,
    pub status: Vec<u8>,
}

impl UnifiedTensor {
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Birleşik sözlükle İngilizce kodlayıcı: indirgenmiş `english-vocab` + adaptör tablosu.
#[derive(Clone)]
pub struct UnifiedEn {
    pub uv: Arc<UnifiedVocab>,
    pub tok: Tokenizer,
    pub adapter: Vec<u32>,
}

impl UnifiedEn {
    pub fn new(uv: Arc<UnifiedVocab>, en: &Vocab) -> Result<UnifiedEn> {
        let (red, adapter) = uv.en_adapter(en)?;
        Ok(UnifiedEn { uv, tok: Tokenizer::new(Arc::new(red)), adapter })
    }

    /// Kaynak İngilizce kimliklerini (indirgenmiş sözlük uzayı) birleşik satırlara çevirir.
    pub fn map(&self, ids: &[u32]) -> Result<Vec<u32>> {
        ids.iter()
            .map(|&i| self.adapter.get(i as usize).copied().ok_or_else(|| verr(format!("İngilizce kimliği {i} adaptörde yok"))))
            .collect()
    }

    /// Metni birleşik kimliklere kodlar (kayıpsız: `uv.decode(encode(x)) == x`).
    pub fn encode(&self, bytes: &[u8]) -> Vec<u32> {
        self.tok.encode_ids(bytes).into_iter().map(|i| self.adapter[i as usize]).collect()
    }

    /// Birleşik kimlikler + `T × C` kanal tensörü. `ext = None` → Faz 1 kanalları (C = 11),
    /// `Some` → Faz 2 birleşik kanalları (C = 18; ilk 11 sütun Faz 1 ile bit bit aynı).
    pub fn encode_tensor(&self, bytes: &[u8], vopts: VectorOptions, ext: Option<ExtOptions>) -> UnifiedTensor {
        let (base, nch, value, status) = match ext {
            None => {
                let v = self.tok.encode_vectors(bytes, vopts);
                let crate::encoder::Vectors { ids, start, end, value, status, .. } = v;
                ((ids, start, end), NCH, value, status)
            }
            Some(o) => {
                let v = self.tok.encode_vectors_ext(bytes, vopts, o);
                let (value, status) = (v.full_value(), v.full_status());
                ((v.base.ids, v.base.start, v.base.end), NCH_V2, value, status)
            }
        };
        let (ids, start, end) = base;
        UnifiedTensor { ids: ids.iter().map(|&i| self.adapter[i as usize]).collect(), start, end, nch, value, status }
    }

    /// Plan özeti: birleşik sözlük + indirgenmiş İngilizce planı.
    pub fn plan_hash(&self, ext: Option<ExtOptions>) -> String {
        let mut d = Digest::new();
        d.str("quatron-en-plan-v1").str(&self.uv.hash);
        match ext {
            None => d.str(&self.tok.plan_hash()),
            Some(o) => d.str(&self.tok.plan_hash_v2(o)),
        };
        d.finish_hex()
    }
}

// ---------------------------------------------------------------------------
// KOKTEN2S `quatron-shard` yazıcı/okuyucu
// ---------------------------------------------------------------------------

pub const QUATRON_FORMAT: &str = "quatron-shard";
pub const NAMESPACES: [&str; 4] = ["core", "tr", "code", "en"];
/// Bu okuyucunun desteklediği zorunlu yetenekler (Codex okuyucusuyla aynı küme + İngilizce
/// özellik yeteneği).
pub const CAPABILITIES: [&str; 6] =
    ["core.ids-v1", "core.offsets-v1", "code.channels-v1", "tr.features-v1", "en.reserved-v1", "en.features-v1"];

/// Uzunluk kuralı.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Len {
    DocsPlus1,
    Docs,
    Tokens,
    /// `T · k` (`k`: başlıktaki `nch` ya da tam bölünme).
    TokensTimes,
}

/// Bu okuyucunun bildiği mantıksal sütunlar `(ad, tür, uzunluk)`; diğer ad alanlı sütunlar
/// isteğe bağlıdır ve atlanır.
pub const SPECS: [(&str, &str, Len); 10] = [
    ("core.doc_offsets", "u64", Len::DocsPlus1),
    ("core.token_id", "u32", Len::Tokens),
    ("core.token_start", "u32", Len::Tokens),
    ("core.token_end", "u32", Len::Tokens),
    ("core.doc_lang", "u8", Len::Docs),
    ("core.doc_lang_status", "u8", Len::Docs),
    ("core.doc_bytes", "u64", Len::Docs),
    ("en.token_kind", "u8", Len::Tokens),
    ("en.feat_value", "u8", Len::TokensTimes),
    ("en.feat_status", "u8", Len::TokensTimes),
];

fn spec(logical: &str) -> Option<(&'static str, Len)> {
    SPECS.iter().find(|s| s.0 == logical).map(|s| (s.1, s.2))
}

fn dtype_width(dt: &str) -> Option<usize> {
    Some(match dt {
        "u8" => 1,
        "u16" => 2,
        "u32" | "i32" | "f32" => 4,
        "u64" => 8,
        _ => return None,
    })
}

/// Yazılacak sütun.
pub struct KCol {
    pub name: String,
    pub dtype: &'static str,
    pub data: Vec<u8>,
}

macro_rules! kcol {
    ($f:ident, $t:ty, $dt:literal) => {
        pub fn $f(name: &str, v: &[$t]) -> KCol {
            let mut data = Vec::with_capacity(v.len() * std::mem::size_of::<$t>());
            for x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            KCol { name: name.to_string(), dtype: $dt, data }
        }
    };
}
kcol!(kcol_u8, u8, "u8");
kcol!(kcol_u32, u32, "u32");
kcol!(kcol_u64, u64, "u64");

/// Genel KOKTEN2S yazıcı (KoktenV2/Codex ile aynı fiziksel düzen: 64 hizalı veri bölgesi, başlık
/// uzunluğu sabitlenene dek deneme).
pub fn encode_k2s(fields: Map<String, Value>, cols: &[KCol]) -> Vec<u8> {
    let mut rel = Vec::with_capacity(cols.len());
    let mut at = 0u64;
    for c in cols {
        at = at.div_ceil(64) * 64;
        let w = dtype_width(c.dtype).unwrap() as u64;
        rel.push(ColumnInfo {
            name: c.name.clone(),
            dtype: c.dtype.into(),
            offset: at,
            len: c.data.len() as u64 / w,
            sha256: sha256_hex(&c.data),
        });
        at += c.data.len() as u64;
    }
    let mut base = 64u64;
    let json = loop {
        let shifted: Vec<ColumnInfo> = rel.iter().map(|c| ColumnInfo { offset: c.offset + base, ..c.clone() }).collect();
        let mut h = fields.clone();
        h.insert("columns".into(), serde_json::to_value(&shifted).unwrap());
        let json = serde_json::to_vec(&Value::Object(h)).unwrap();
        let need = (16 + json.len() as u64).div_ceil(64) * 64;
        if need <= base {
            break json;
        }
        base = need;
    };
    let mut out = Vec::with_capacity((base + at) as usize);
    out.extend_from_slice(SHARD_MAGIC);
    out.extend_from_slice(&SHARD_VERSION.to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&json);
    for (c, r) in cols.iter().zip(&rel) {
        out.resize((r.offset + base) as usize, 0);
        out.extend_from_slice(&c.data);
    }
    out
}

fn check_ids(uv: &UnifiedVocab, ids: &[u32]) -> Result<()> {
    for &id in ids {
        match uv.rows.get(id as usize) {
            Some(r) if r.kind != RowKind::Reserved => {}
            _ => return Err(serr(format!("kimlik {id} birleşik sözlükte geçerli satır değil"))),
        }
    }
    Ok(())
}

/// Kimlik yolu `quatron-shard` (`core.doc_offsets`, `core.token_id`): Codex yazıcısıyla aynı
/// baytlar. Kimlikler sözlük içinde ve yedek satır dışında olmalıdır.
pub fn write_unified_shard(uv: &UnifiedVocab, domain: Option<Domain>, shard_id: u64, docs: &[Vec<u32>]) -> Result<Vec<u8>> {
    let mut off = vec![0u64];
    let mut ids = Vec::new();
    for d in docs {
        check_ids(uv, d)?;
        ids.extend_from_slice(d);
        off.push(ids.len() as u64);
    }
    let mut f = Map::new();
    f.insert("format".into(), json!(QUATRON_FORMAT));
    f.insert("shard_id".into(), json!(shard_id));
    f.insert("docs".into(), json!(docs.len()));
    f.insert("tokens".into(), json!(ids.len()));
    f.insert("words".into(), json!(0));
    f.insert("plan_hash".into(), json!(uv.hash));
    f.insert("vocab_hash".into(), json!(uv.hash));
    f.insert("vocab_size".into(), json!(uv.size));
    f.insert("domain".into(), json!(domain.map_or("unified", |d| d.ns())));
    f.insert("requires".into(), json!(["core.ids-v1"]));
    Ok(encode_k2s(f, &[kcol_u64("core.doc_offsets", &off), kcol_u32("core.token_id", &ids)]))
}

/// İngilizce `quatron-shard`: kimlikler + token aralıkları + `T × C` kanal tensörü
/// (`en.feat_value`, `en.feat_status`). Başlık `nch`, kanal kaydı özeti ve plan özetini taşır.
pub fn write_unified_en_shard(en: &UnifiedEn, shard_id: u64, docs: &[UnifiedTensor], plan_hash: &str) -> Result<Vec<u8>> {
    let nch = docs.first().map_or(NCH, |d| d.nch);
    let mut off = vec![0u64];
    let (mut ids, mut start, mut end, mut val, mut st) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for d in docs {
        if d.nch != nch
            || d.value.len() != d.ids.len() * nch
            || d.status.len() != d.value.len()
            || d.start.len() != d.ids.len()
            || d.end.len() != d.ids.len()
        {
            return Err(serr("tensör boyutları tutarsız"));
        }
        check_ids(&en.uv, &d.ids)?;
        ids.extend_from_slice(&d.ids);
        for (&s, &e) in d.start.iter().zip(&d.end) {
            if e > u32::MAX as u64 {
                return Err(serr("belge 4 GiB'tan büyük: token aralıkları u32'ye sığmıyor"));
            }
            start.push(s as u32);
            end.push(e as u32);
        }
        val.extend_from_slice(&d.value);
        st.extend_from_slice(&d.status);
        off.push(ids.len() as u64);
    }
    let reg = if nch == NCH_V2 { crate::ext::registry_hash_v2() } else { crate::registry::registry_hash() };
    let mut f = Map::new();
    f.insert("format".into(), json!(QUATRON_FORMAT));
    f.insert("shard_id".into(), json!(shard_id));
    f.insert("docs".into(), json!(docs.len()));
    f.insert("tokens".into(), json!(ids.len()));
    f.insert("words".into(), json!(0));
    f.insert("plan_hash".into(), json!(plan_hash));
    f.insert("vocab_hash".into(), json!(en.uv.hash));
    f.insert("vocab_size".into(), json!(en.uv.size));
    f.insert("domain".into(), json!("en"));
    f.insert("requires".into(), json!(["core.ids-v1", "core.offsets-v1"]));
    f.insert("nch".into(), json!(nch));
    f.insert("en_channel_registry_hash".into(), json!(reg));
    f.insert("en_vocab_hash".into(), json!(en.tok.vocab().hash()));
    Ok(encode_k2s(
        f,
        &[
            kcol_u64("core.doc_offsets", &off),
            kcol_u32("core.token_id", &ids),
            kcol_u32("core.token_start", &start),
            kcol_u32("core.token_end", &end),
            kcol_u8("en.feat_value", &val),
            kcol_u8("en.feat_status", &st),
        ],
    ))
}

/// Okuma beklentileri.
#[derive(Clone, Debug, Default)]
pub struct Expect {
    pub vocab_size: Option<u64>,
    pub vocab_hash: Option<String>,
    pub domain: Option<Domain>,
}

/// Doğrulanmış `quatron-shard`.
#[derive(Clone, Debug)]
pub struct QuatronShard {
    pub header: Value,
    /// `None`: alanlar arası birleşik parça.
    pub domain: Option<Domain>,
    pub docs: u64,
    pub tokens: u64,
    pub columns: BTreeMap<String, ColumnInfo>,
    /// Atlanan isteğe bağlı sütunlar.
    pub skipped: Vec<String>,
    pub requires: Vec<String>,
    data: Vec<u8>,
}

fn rd_u64(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn rd_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// `quatron-shard` ayrıştırır ve doğrular: magic/sürüm, başlık sınırı, sütun hizası, çakışmama,
/// dosya sınırı, tür genişliği, SHA-256, uzunluk kuralları, monoton ofsetler, `start <= end`,
/// kimlik aralığı, bilinmeyen zorunlu yetenek reddi, sözlük kimliği ve alan.
pub fn parse_quatron(data: Vec<u8>, name: &str, expect: &Expect) -> Result<QuatronShard> {
    if data.len() < 16 || &data[..8] != SHARD_MAGIC {
        return Err(serr(format!("{name}: KOKTEN2S parçası değil")));
    }
    let v = u32::from_le_bytes(data[8..12].try_into().unwrap());
    if v != SHARD_VERSION {
        return Err(serr(format!("{name}: desteklenmeyen fiziksel sürüm {v}")));
    }
    let hl = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    if 16 + hl > data.len() {
        return Err(serr(format!("{name}: başlık dosya sınırını aşıyor")));
    }
    let header: Value = serde_json::from_slice(&data[16..16 + hl]).map_err(|e| serr(format!("{name}: başlık JSON'u: {e}")))?;
    let format = header.get("format").and_then(Value::as_str).unwrap_or("");
    if format != QUATRON_FORMAT {
        return Err(serr(format!("{name}: biçim '{format}', beklenen {QUATRON_FORMAT}")));
    }
    let hu = |k: &str| header.get(k).and_then(Value::as_u64).ok_or_else(|| serr(format!("{name}: başlıkta '{k}' yok ya da sayı değil")));
    let docs = hu("docs")?;
    let tokens = hu("tokens")?;
    let cols: Vec<ColumnInfo> = serde_json::from_value(header.get("columns").cloned().unwrap_or(Value::Null))
        .map_err(|e| serr(format!("{name}: sütun listesi: {e}")))?;
    let mut spans = Vec::new();
    let mut names = BTreeSet::new();
    for c in &cols {
        if !names.insert(c.name.clone()) {
            return Err(serr(format!("{name}: '{}' sütunu iki kez", c.name)));
        }
        let w = dtype_width(&c.dtype).ok_or_else(|| serr(format!("{name}: '{}' bilinmeyen tür {}", c.name, c.dtype)))?;
        let s = c.offset as usize;
        let e = c
            .len
            .checked_mul(w as u64)
            .and_then(|n| n.checked_add(c.offset))
            .ok_or_else(|| serr(format!("{name}: '{}' uzunluk taşması", c.name)))? as usize;
        if s % 64 != 0 || s < 16 + hl {
            return Err(serr(format!("{name}: '{}' ofseti {s} hizasız ya da başlıkla çakışıyor", c.name)));
        }
        if e > data.len() {
            return Err(serr(format!("{name}: '{}' dosya sınırını aşıyor", c.name)));
        }
        if sha256_hex(&data[s..e]) != c.sha256 {
            return Err(serr(format!("{name}: '{}' sütunu bozuk (SHA-256)", c.name)));
        }
        spans.push((s, e, c.name.clone()));
    }
    spans.sort();
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(serr(format!("{name}: '{}' ve '{}' sütunları çakışıyor", w[0].2, w[1].2)));
        }
    }
    let domain = match header.get("domain").and_then(Value::as_str) {
        None | Some("unified") => None,
        Some(s) => Some(Domain::parse(s).ok_or_else(|| serr(format!("{name}: bilinmeyen alan {s}")))?),
    };
    let mut requires = Vec::new();
    for r in header.get("requires").and_then(Value::as_array).cloned().unwrap_or_default() {
        let r = r.as_str().ok_or_else(|| serr(format!("{name}: 'requires' metin değil")))?.to_string();
        if !CAPABILITIES.contains(&r.as_str()) {
            return Err(serr(format!("{name}: bilinmeyen zorunlu yetenek '{r}'")));
        }
        requires.push(r);
    }
    if let Some(want) = expect.domain {
        if domain != Some(want) {
            return Err(serr(format!("{name}: alan {:?}, beklenen {}", domain.map(|d| d.ns()), want.ns())));
        }
    }
    let mut columns = BTreeMap::new();
    let mut skipped = Vec::new();
    for c in cols {
        let ns = c.name.split_once('.').map(|x| x.0).unwrap_or("");
        if !NAMESPACES.contains(&ns) {
            return Err(serr(format!("{name}: '{}' ad alanı bilinmiyor (core/tr/code/en)", c.name)));
        }
        match spec(&c.name) {
            Some((dt, _)) => {
                if c.dtype != dt {
                    return Err(serr(format!("{name}: '{}' türü {}, beklenen {dt}", c.name, c.dtype)));
                }
                columns.insert(c.name.clone(), c);
            }
            None => skipped.push(c.name),
        }
    }
    let sh = QuatronShard { header, domain, docs, tokens, columns, skipped, requires, data };
    sh.check_semantics(name, expect)?;
    Ok(sh)
}

impl QuatronShard {
    fn check_semantics(&self, name: &str, expect: &Expect) -> Result<()> {
        for l in ["core.doc_offsets", "core.token_id"] {
            if !self.columns.contains_key(l) {
                return Err(serr(format!("{name}: zorunlu '{l}' sütunu yok")));
            }
        }
        for r in &self.requires {
            let has = |a: &str, b: &str| self.columns.contains_key(a) && self.columns.contains_key(b);
            let ok = match r.as_str() {
                "core.offsets-v1" => has("core.token_start", "core.token_end"),
                "en.features-v1" => has("en.feat_value", "en.feat_status"),
                _ => true,
            };
            if !ok {
                return Err(serr(format!("{name}: '{r}' yeteneğinin sütunları eksik")));
            }
        }
        let t = self.columns["core.token_id"].len;
        if t != self.tokens {
            return Err(serr(format!("{name}: token_id {t} öğe, başlık {} token", self.tokens)));
        }
        let off = rd_u64(self.raw("core.doc_offsets").unwrap());
        if off.len() as u64 != self.docs + 1 || off.first() != Some(&0) || off.windows(2).any(|w| w[1] < w[0]) || off.last() != Some(&t) {
            return Err(serr(format!("{name}: 'core.doc_offsets' monoton D+1 ofset dizisi değil")));
        }
        let nch = self.header.get("nch").and_then(Value::as_u64).filter(|&n| n > 0);
        for (l, c) in &self.columns {
            let (_, rule) = spec(l).unwrap();
            let ok = match rule {
                Len::DocsPlus1 => c.len == self.docs + 1,
                Len::Docs => c.len == self.docs,
                Len::Tokens => c.len == t,
                Len::TokensTimes => match nch {
                    Some(k) => c.len == t * k,
                    None => (t == 0 && c.len == 0) || (t > 0 && c.len % t == 0),
                },
            };
            if !ok {
                return Err(serr(format!("{name}: '{l}' uzunluğu {} kurala ({rule:?}) uymuyor", c.len)));
            }
        }
        if let (Some(a), Some(b)) = (self.raw("core.token_start"), self.raw("core.token_end")) {
            if rd_u32(a).iter().zip(rd_u32(b)).any(|(x, y)| *x > y) {
                return Err(serr(format!("{name}: core.token_start > core.token_end")));
            }
        }
        let hdr_size = self.header.get("vocab_size").and_then(Value::as_u64);
        let hdr_hash = self.header.get("vocab_hash").and_then(Value::as_str);
        if hdr_size.is_none() || hdr_hash.is_none() {
            return Err(serr(format!("{name}: quatron-shard başlığı vocab_size/vocab_hash taşımalı")));
        }
        let max = self.ids().into_iter().max();
        for lim in [expect.vocab_size, hdr_size].into_iter().flatten() {
            if let Some(m) = max {
                if m as u64 >= lim {
                    return Err(serr(format!("{name}: kimlik {m} sözlük boyutu {lim} dışında")));
                }
            }
        }
        if let (Some(a), Some(b)) = (expect.vocab_size, hdr_size) {
            if a != b {
                return Err(serr(format!("{name}: sözlük boyutu {b}, beklenen {a}")));
            }
        }
        if let Some(want) = &expect.vocab_hash {
            if hdr_hash != Some(want.as_str()) {
                return Err(serr(format!("{name}: sözlük kimliği {hdr_hash:?}, beklenen {want}")));
            }
        }
        Ok(())
    }

    pub fn raw(&self, logical: &str) -> Option<&[u8]> {
        let c = self.columns.get(logical)?;
        let s = c.offset as usize;
        Some(&self.data[s..s + c.len as usize * dtype_width(&c.dtype).unwrap()])
    }
    pub fn ids(&self) -> Vec<u32> {
        rd_u32(self.raw("core.token_id").unwrap_or(&[]))
    }
    pub fn doc_offsets(&self) -> Vec<u64> {
        rd_u64(self.raw("core.doc_offsets").unwrap_or(&[]))
    }
    pub fn u32s(&self, logical: &str) -> Option<Vec<u32>> {
        Some(rd_u32(self.raw(logical)?))
    }

    /// Kimlikleri birleşik sözlüğe göre doğrular (aynı sözlük kimliği, yedek satır yok).
    pub fn to_unified(&self, uv: &UnifiedVocab) -> Result<Vec<u32>> {
        if self.header.get("vocab_hash").and_then(Value::as_str) != Some(uv.hash.as_str()) {
            return Err(serr("birleşik parça başka bir sözlüğe ait"));
        }
        let ids = self.ids();
        check_ids(uv, &ids)?;
        Ok(ids)
    }
}

pub fn read_quatron(path: &std::path::Path, expect: &Expect) -> Result<QuatronShard> {
    let data = std::fs::read(path).map_err(|e| EnError::Io(format!("{}: {e}", path.display())))?;
    parse_quatron(data, &path.display().to_string(), expect)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_codex() -> CodexVocab {
        // korumalı atomlar + birkaç birleştirme
        let json = format!(
            r#"{{"format":"codex-vocab","version":1,"name":"tiny-code","profile":"codex-seg-v1","size":{},"specials":{},"atoms":["    ","=>"],"merges":[[118,117,274],[132,120,275],[275,117,276]]}}"#,
            277,
            serde_json::to_string(&SPECIALS).unwrap()
        );
        CodexVocab::from_json(&json).unwrap()
    }

    #[test]
    fn blocks_and_alignment() {
        for t in TARGETS {
            let b = blocks_for(t, DEFAULT_WEIGHTS).unwrap();
            assert_eq!(b[0].0, N_BASE);
            assert_eq!(b[2].1, t);
            assert!(b[0].1 == b[1].0 && b[1].1 == b[2].0);
            assert_eq!(t % ALIGN, 0);
        }
        assert!(blocks_for(1000, DEFAULT_WEIGHTS).is_err());
        validate_unified_roles().unwrap();
    }

    #[test]
    fn tiny_merge_roundtrip_adapter_and_shards() {
        let code = tiny_codex();
        assert_eq!(code.surface(274), b"fe");
        assert_eq!(code.surface(276), b"the");
        let en = Tokenizer::builtin();
        let mut cfg = UnifiedConfig::new(1024);
        cfg.weights = [10, 10, 80];
        let uv = UnifiedVocab::build(&code, None, Some(en.vocab()), &cfg).unwrap();
        let st = uv.validate().unwrap();
        assert_eq!(uv.len(), 1024);
        assert!(st.introduced[2] > 0 && st.shared_rows > 0, "{st:?}");
        // the: önce kod bloğunda açıldı, İngilizce paylaşır
        let the = uv.get(b"the").unwrap();
        assert!(the < uv.blocks[0].1 && uv.rows[the as usize].domains == (Domain::Code.bit() | Domain::En.bit()));
        let back = UnifiedVocab::from_json(&uv.to_json()).unwrap();
        assert_eq!(back.hash, uv.hash);
        assert_eq!(back.to_json(), uv.to_json());
        uv.check_code(&code).unwrap();
        let ue = UnifiedEn::new(Arc::new(uv.clone()), en.vocab()).unwrap();
        let text = "The players weren't replaying it; naïve café — 1999!\n";
        let ids = ue.encode(text.as_bytes());
        assert_eq!(uv.decode(&ids).unwrap(), text.as_bytes());
        let tens = ue.encode_tensor(text.as_bytes(), VectorOptions { bos: true, eos: true }, Some(ExtOptions::default()));
        assert_eq!(tens.nch, NCH_V2);
        assert_eq!(tens.value.len(), tens.ids.len() * NCH_V2);
        assert_eq!(&tens.ids[1..tens.ids.len() - 1], &ids[..]);
        let sh = write_unified_en_shard(&ue, 3, std::slice::from_ref(&tens), &ue.plan_hash(Some(ExtOptions::default()))).unwrap();
        let q =
            parse_quatron(sh.clone(), "t", &Expect { vocab_size: Some(1024), vocab_hash: Some(uv.hash.clone()), domain: Some(Domain::En) })
                .unwrap();
        assert_eq!(q.ids(), tens.ids);
        assert_eq!(q.raw("en.feat_value").unwrap(), &tens.value[..]);
        assert!(parse_quatron(sh.clone(), "t", &Expect { vocab_hash: Some("x".into()), ..Default::default() }).is_err());
        let mut bad = sh;
        let n = bad.len();
        bad[n - 1] ^= 1;
        assert!(parse_quatron(bad, "t", &Expect::default()).is_err());
        let ids_only = write_unified_shard(&uv, Some(Domain::En), 0, std::slice::from_ref(&ids)).unwrap();
        assert_eq!(parse_quatron(ids_only, "t", &Expect::default()).unwrap().to_unified(&uv).unwrap(), ids);
        // yedek satır yazılamaz
        let reserved = uv.rows.iter().position(|r| r.kind == RowKind::Reserved).map(|x| x as u32);
        if let Some(r) = reserved {
            assert!(write_unified_shard(&uv, None, 0, &[vec![r]]).is_err());
        }
    }
}
