//! Üçlü birleşik sözlük (`quatron-unified-v1`): Kökten `tr.*` + Codex `code.*` + `en.*`.
//!
//! Düzen (plan 04):
//!
//! * `0..16` ortak kontrol satırları: `PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`, 4–15 Kökten kontrol
//!   aralığı (Codex rol kaydı: chat 8–10, FIM 11–14). Adlar iki projede aynıdır ve doğrulanır.
//! * `16..272` 256 tek-bayt satırı (tam bayt geri dönüşü; her alan paylaşır).
//! * İçerik **blokları** sabit sırada: `code | tr | en`. Blok boyutları hedef boyut ve
//!   ağırlıklardan hesaplanır; hedef 128'e hizalıdır (65.536 / 81.920 / 97.920).
//! * Aynı bayt yüzeyi tek satırdır: sonraki alanın adayı önceki bloktaki satırı paylaşır ve
//!   satır harcamaz (`domains` bit maskesi). Bloğun doldurulamayan kısmı **yedek** satırdır:
//!   yüzeysizdir ve örneklemede/kayıpta maskelenir ([`UnifiedVocab::reserved_mask`]).
//! * `en.*` bloğu kaynak yokken yedek kalır; İngilizce sonradan eklendiğinde kod/tr
//!   kimlikleri **değişmez** (blok sınırları ağırlıklardan gelir, içerikten değil).
//!
//! Alan seçimi:
//!
//! * `code`: korumalı atomlar (4/8 boşluk, operatörler) + Codex birleştirmelerinin **rank
//!   öneki**. Önek BPE'yi geçerli tutar: kesilmiş Codex sözlüğü
//!   ([`UnifiedVocab::code_tokenizer`]) aynı kimliklerle kodlar, kimlikler eşlenir.
//! * `tr`: Kökten korumalı türleri (karakter, boşluk, noktalama, rakam, ek) → BPE birleştirme
//!   kapanışı (rank sırası) → isteğe bağlı öncelik listesi → kalan kökler (önde boşluksuz
//!   uzunluk, sonra kimlik; derlem frekansı verilmezse Zipf vekili). Kökten tarafı
//!   [`UnifiedVocab::tr_adapter`] ile üretilen indirgenmiş `kokten-vocab` dosyasıyla kendi
//!   kodlayıcısında çalışır; kimlikler adaptör tablosuyla birleşik satırlara eşlenir.
//! * `en`: sıralı yüzey listesi (gelecekteki İngilizce sözlük).

use crate::encoder::{Doc, TokConfig, Tokenizer};
use crate::error::{CodexError, Result};
use crate::hash::{sha256_hex, Digest};
use crate::vocab::{validate_control_roles, Vocab, CONTROL_ROLES, N_BASE, N_SPECIAL, SPECIALS};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const UNIFIED_FORMAT: &str = "quatron-unified-vocab";
pub const UNIFIED_PROFILE: &str = "quatron-unified-v1";
/// Plan 04 aday boyutları (128 satırlık grup: 512 / 640 / 765).
pub const TARGETS: [u32; 3] = [65_536, 81_920, 97_920];
pub const ALIGN: u32 = 128;
/// Eşlenmemiş kaynak kimliği.
pub const UNMAPPED: u32 = u32::MAX;

fn verr(m: impl Into<String>) -> CodexError {
    CodexError::Vocab(m.into())
}

/// Ad alanı / içerik alanı.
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
// Kökten `kokten-vocab` v1 (salt okunur referans biçimi)
// ---------------------------------------------------------------------------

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

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

/// KoktenV2 sözlüğü (`{"format":"kokten-vocab","version":1,...}`): yüzeyler, türler ve
/// `[a, b, sonuç]` birleştirmeleri. Köprü yalnız okur; ortak satır sözleşmesini doğrular.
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
        let s = std::fs::read_to_string(path).map_err(|e| CodexError::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&s)
    }

    /// Ortak sözleşme: 0..16 kontrol (adları `SPECIALS`), 16..272 bayt 0..255, içerik boş
    /// değil ve tekil, kontrol içerikten sonra gelmez, birleştirme kimlikleri geçerli.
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

    /// Kökten'in kendi `to_json` biçimiyle aynı: geçerli UTF-8 (bayt türünde yalnız ASCII)
    /// `t`, diğerleri onaltılık `b`.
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
        serde_json::to_string(&KFile { format: KOKTEN_FORMAT.into(), version: 1, name: self.name.clone(), tokens, merges: self.merges.clone() }).expect("json")
    }

    /// İçerik baytları (kontrol kimlikleri boş).
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if id >= N_SPECIAL {
                if let Some(s) = self.surfaces.get(id as usize) {
                    out.extend_from_slice(s);
                }
            }
        }
        out
    }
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
        UnifiedConfig { name: format!("quatron-unified-{target}"), target, weights: [50, 35, 15], tr_priority: Vec::new() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RowKind {
    Control,
    Byte,
    Content,
    /// Hizalama/gelecek alan için boş satır: örneklemede ve kayıpta maskelenir.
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
    /// `en` liste sırası → birleşik satır.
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

fn blocks_for(target: u32, w: [u32; 3]) -> Result<[(u32, u32); 3]> {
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

/// Birleştirme önekinin kapsadığı Codex kimlik sınırı. Codex'te bazı birleştirmeler var olan
/// bir atoma çıkar (`/` + `*` → `/*`) ve yeni kimlik açmaz; yeni kimlikler rank sırasıyla
/// ardışıktır, bu yüzden eşlenen kimlikler tam olarak `0..sınır` aralığıdır.
fn code_limit(atom_end: u32, merges: &[[u32; 3]]) -> usize {
    atom_end as usize + merges.iter().filter(|m| m[2] >= atom_end).count()
}

fn trimmed_len(s: &[u8]) -> usize {
    s.len() - usize::from(s.first() == Some(&b' '))
}

/// Codex + Kökten + İngilizce kaynaklarından birleşik sözlük kurar (deterministik).
pub fn merge_unified_vocab(code: &Vocab, tr: Option<&KoktenVocab>, en: Option<&[Vec<u8>]>, cfg: &UnifiedConfig) -> Result<UnifiedVocab> {
    validate_control_roles().map_err(verr)?;
    let blocks = blocks_for(cfg.target, cfg.weights)?;
    let mut b = Builder::new();
    let mut sources = Vec::new();

    // code: atomlar + birleştirme rank öneki.
    let mut code_map = vec![UNMAPPED; code.len()];
    for (id, m) in code_map.iter_mut().enumerate().take(N_BASE as usize) {
        *m = id as u32;
    }
    for id in code.atom_range() {
        code_map[id as usize] = b.place(code.surface(id), Domain::Code, blocks[0].1).ok_or_else(|| verr(format!("hedef {} çok küçük: Codex korumalı atomları kod bloğuna sığmıyor", cfg.target)))?;
    }
    let mut kept = 0usize;
    for m in code.merges() {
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
        name: code.name().to_string(),
        hash: code.hash().to_string(),
        len: code.len() as u64,
        mapped: code_map.iter().filter(|&&x| x != UNMAPPED).count() as u64,
        merges_total: code.n_merges() as u64,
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
            let look: FxHashMap<&[u8], u32> = tr.surfaces.iter().enumerate().skip(N_BASE as usize).map(|(i, s)| (&s[..], i as u32)).collect();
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
        let mut d = Digest::new();
        for s in en {
            d.bytes(s);
        }
        sources.push(SourceInfo {
            domain: Domain::En,
            name: "en-surfaces".into(),
            hash: d.finish_hex(),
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
        code_profile: code.profile().as_str().to_string(),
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
        validate_control_roles().map_err(verr)?;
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
                    let blk = self.blocks.iter().position(|&(a, e)| i >= a && i < e).ok_or_else(|| verr(format!("satır {i} blok dışında")))?;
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
                    // Paylaşan alan, satırın bloğundan önceki bir alan olamaz (önce gelen alan
                    // yüzeyi kendi bloğunda açardı).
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
                    RowKind::Control | RowKind::Byte => (d != Domain::En && src as u32 == u) || (d == Domain::En && r.kind == RowKind::Byte),
                    RowKind::Content => r.domains & d.bit() != 0,
                    RowKind::Reserved => false,
                };
                if !ok {
                    return Err(verr(format!("{} eşlemesi {src} → {u} geçersiz satıra", d.ns())));
                }
            }
        }
        for m in &self.tr_merges {
            if m.iter().any(|&x| self.tr_map.get(x as usize).map_or(true, |&u| u == UNMAPPED)) {
                return Err(verr(format!("tutulan Kökten birleştirmesi {m:?} eşlenmemiş kimlik içeriyor")));
            }
        }
        if self.compute_hash() != self.hash {
            return Err(verr("birleşik sözlük özeti tutmuyor"));
        }
        Ok(st)
    }

    /// Codex kaynağıyla çapraz denetim: eşlenen her kimliğin yüzeyi aynı, eşlenenler tam
    /// olarak atomlar + birleştirme öneki.
    pub fn check_code(&self, code: &Vocab) -> Result<()> {
        let src = self.source(Domain::Code).ok_or_else(|| verr("kod kaynağı yok"))?;
        if src.hash != code.hash() || self.code_map.len() != code.len() {
            return Err(verr(format!("Codex sözlüğü uyuşmuyor ({} / {})", src.hash, code.hash())));
        }
        let limit = code_limit(code.atom_range().end, &code.merges()[..self.code_merges_kept.min(code.n_merges())]);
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

    /// Alan kimliklerini birleşik satırlara çevirir; eşlenmemiş kimlik hatadır (yeniden
    /// tokenize edilmesi gerekir).
    pub fn map_ids(&self, d: Domain, ids: &[u32]) -> Result<Vec<u32>> {
        let m = self.map_of(d);
        ids.iter()
            .map(|&id| match m.get(id as usize) {
                Some(&u) if u != UNMAPPED => Ok(u),
                _ => Err(verr(format!("{} kimliği {id} birleşik sözlükte yok", d.ns()))),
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

    /// Kod alanı kodlayıcısı: Codex atomları + tutulan birleştirme öneki. Kimlikleri kaynak
    /// Codex kimlikleriyle aynıdır; [`Self::encode_code`] onları birleşik satırlara eşler.
    pub fn code_tokenizer(&self, code: &Vocab, cfg: TokConfig) -> Result<Tokenizer> {
        self.check_code(code)?;
        let atoms: Vec<Vec<u8>> = code.atom_range().map(|id| code.surface(id).to_vec()).collect();
        let v = Vocab::from_parts(&format!("{}+code", self.name), code.profile(), &atoms, &code.merges()[..self.code_merges_kept], serde_json::Value::Null)?;
        Ok(Tokenizer::new(Arc::new(v), cfg))
    }

    /// Kod belgesini birleşik kimliklere kodlar.
    pub fn encode_code(&self, code_tok: &Tokenizer, doc: Doc<'_>) -> Result<Vec<u32>> {
        let v = code_tok.vocab();
        let limit = code_limit(v.atom_range().end, v.merges());
        let last_ok = v.len() <= N_BASE as usize || self.code_map.get(v.len() - 1).is_some_and(|&u| u != UNMAPPED && self.rows[u as usize].surface == v.surface(v.len() as u32 - 1));
        if v.len() != limit || v.n_merges() != self.code_merges_kept || !last_ok {
            return Err(verr("kod kodlayıcısı bu birleşik sözlüğün kesilmiş Codex sözlüğü değil"));
        }
        self.map_ids(Domain::Code, &code_tok.encode_doc_ids(doc))
    }

    /// Kökten adaptörü: tutulan Kökten kimlikleri (özgün sırada sıkıştırılmış) ile
    /// indirgenmiş `kokten-vocab` ve indirgenmiş kimlik → birleşik satır tablosu. KoktenV2'nin
    /// kendi yükleyicisi bu dosyayı açar; Türkçe kodlama Kökten'de kalır.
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
        let json = v.to_json();
        let v = KoktenVocab::from_json(&json)?;
        Ok((v, adapter))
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
            control_roles: CONTROL_ROLES.iter().map(|r| (r.0, r.1.to_string(), r.2.to_string(), r.3.to_string())).collect(),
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
        if f.specials != SPECIALS || f.control_roles.len() != CONTROL_ROLES.len() || f.control_roles.iter().zip(CONTROL_ROLES.iter()).any(|(a, b)| a.0 != b.0 || a.1 != b.1 || a.2 != b.2 || a.3 != b.3) {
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
}
