//! Ortak KOKTEN2S okuyucu/doğrulayıcı: `core.*`, `tr.*`, `code.*`, `en.*` ad alanları.
//!
//! Fiziksel biçim KoktenV2 ile aynıdır (`KOKTEN2S` | u32 sürüm=1 | u32 başlık uzunluğu |
//! başlık JSON'u | 64 bayt hizalı küçük endian sütunlar, her sütunun SHA-256'sı başlıkta).
//! Üç başlık biçimi okunur:
//!
//! * `kokten2-shard` (KoktenV2): fiziksel adlar `core.*` / `tr.*` mantıksal adlarına eşlenir.
//! * `codex-shard` (Codex Faz 1): `core.*` / `code.*`.
//! * `quatron-shard` (birleşik sözlük): sütun adları zaten ad alanlıdır (`core.token_id`),
//!   başlık `vocab_hash`, `vocab_size`, `domain` ve `requires` taşır. Ad alanlı adlar eski
//!   okuyucunun `token_id` sütununu **bulamamasını** sağlar: KoktenV2'nin Python okuyucusu
//!   sürüm denetlemediği için yeni dosyayı açar, ama yanlış sözlükle kimlik okuyamaz.
//!
//! Doğrulama: magic/sürüm, başlık sınırı, sütun hizası, çakışmama, dosya sınırı, tür
//! genişliği, SHA-256, uzunluk kuralları (`D+1`, `T`, `T·k`, `W`, `U`, `E`), monoton ofsetler
//! (ilk 0, son = ilgili sütun uzunluğu), `token_start <= token_end`, kimlik aralığı, bilinmeyen
//! **zorunlu** yetenek reddi, bilinmeyen isteğe bağlı sütun atlama ve fiziksel sürüm + sözlük
//! kimliğinin birlikte denetimi.

use crate::error::{CodexError, Result};
use crate::hash::sha256_hex;
use crate::shard::{ColumnInfo, SHARD_MAGIC, SHARD_VERSION};
use crate::unified::{Domain, RowKind, UnifiedVocab};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const QUATRON_FORMAT: &str = "quatron-shard";
pub const KOKTEN_SHARD_FORMAT: &str = "kokten2-shard";
pub const CODEX_SHARD_FORMAT: &str = "codex-shard";
pub const NAMESPACES: [&str; 4] = ["core", "tr", "code", "en"];
/// Bu okuyucunun desteklediği zorunlu yetenekler.
pub const CAPABILITIES: [&str; 5] = ["core.ids-v1", "core.offsets-v1", "code.channels-v1", "tr.features-v1", "en.reserved-v1"];

fn serr(m: impl Into<String>) -> CodexError {
    CodexError::Schema(m.into())
}

/// Uzunluk kuralı.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Len {
    DocsPlus1,
    Docs,
    Tokens,
    /// `T · k` (k: başlıktaki `nch` ya da tam bölünmeyle çıkarılır).
    TokensTimes,
    Words,
    WordsTimes,
    Units,
    Events,
}

/// Bilinen mantıksal sütunlar: `(ad, tür, uzunluk)`.
pub const SPECS: [(&str, &str, Len); 33] = [
    ("core.doc_offsets", "u64", Len::DocsPlus1),
    ("core.token_id", "u32", Len::Tokens),
    ("core.token_start", "u32", Len::Tokens),
    ("core.token_end", "u32", Len::Tokens),
    ("core.doc_lang", "u8", Len::Docs),
    ("core.doc_lang_status", "u8", Len::Docs),
    ("core.doc_bytes", "u64", Len::Docs),
    ("code.chan_value", "u8", Len::TokensTimes),
    ("code.chan_status", "u8", Len::TokensTimes),
    ("code.unit_offsets", "u64", Len::DocsPlus1),
    ("code.unit_start", "u32", Len::Units),
    ("code.unit_end", "u32", Len::Units),
    ("code.unit_kind", "u8", Len::Units),
    ("code.unit_sub", "u8", Len::Units),
    ("code.unit_status", "u8", Len::Units),
    ("code.unit_inner", "u8", Len::Units),
    ("code.unit_available_at", "u32", Len::Units),
    ("code.event_offsets", "u64", Len::DocsPlus1),
    ("code.event_at", "u32", Len::Events),
    ("code.event_kind", "u8", Len::Events),
    ("code.event_arg", "u32", Len::Events),
    ("tr.token_kind", "u8", Len::Tokens),
    ("tr.word_offsets", "u64", Len::DocsPlus1),
    ("tr.token_word", "i32", Len::Tokens),
    ("tr.word_start", "u32", Len::Words),
    ("tr.word_end", "u32", Len::Words),
    ("tr.word_kind", "u8", Len::Words),
    ("tr.token_morph_fn", "u8", Len::Tokens),
    ("tr.word_available_at", "u32", Len::Words),
    ("tr.feat_value", "u8", Len::WordsTimes),
    ("tr.feat_status", "u8", Len::WordsTimes),
    ("en.token_kind", "u8", Len::Tokens),
    ("en.feat_value", "u8", Len::TokensTimes),
];

const CORE_PHYS: [&str; 7] = ["doc_offsets", "token_id", "token_start", "token_end", "doc_lang", "doc_lang_status", "doc_bytes"];
/// Fiziksel sütun adını mantıksal (ad alanlı) ada çeviren eşleyici; bilinmeyen ad → `None`.
type NameMapper = Box<dyn Fn(&str) -> Option<String>>;

fn spec(logical: &str) -> Option<(&'static str, Len)> {
    SPECS.iter().find(|s| s.0 == logical).map(|s| (s.1, s.2))
}

pub fn dtype_width(dt: &str) -> Option<usize> {
    Some(match dt {
        "u8" => 1,
        "u16" => 2,
        "u32" | "i32" | "f32" => 4,
        "u64" => 8,
        _ => return None,
    })
}

/// Okuma beklentileri.
#[derive(Clone, Debug, Default)]
pub struct Expect {
    /// Kimliklerin üst sınırı (sözlük boyutu).
    pub vocab_size: Option<u64>,
    /// Başlıktaki `vocab_hash` ile birlikte doğrulanacak sözlük kimliği.
    pub vocab_hash: Option<String>,
    pub domain: Option<Domain>,
}

/// Doğrulanmış parça.
#[derive(Clone, Debug)]
pub struct K2sShard {
    pub header: Value,
    pub format: String,
    /// `None`: alanlar arası birleşik parça.
    pub domain: Option<Domain>,
    pub docs: u64,
    pub tokens: u64,
    /// Mantıksal ad → sütun.
    pub columns: BTreeMap<String, ColumnInfo>,
    /// Atlanan isteğe bağlı sütunlar (fiziksel adlar).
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

fn hu64(h: &Value, k: &str, name: &str) -> Result<u64> {
    h.get(k).and_then(Value::as_u64).ok_or_else(|| serr(format!("{name}: başlıkta '{k}' yok ya da sayı değil")))
}

/// Parçayı ayrıştırır ve doğrular.
pub fn parse_k2s(data: Vec<u8>, name: &str, expect: &Expect) -> Result<K2sShard> {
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
    let format = header.get("format").and_then(Value::as_str).ok_or_else(|| serr(format!("{name}: başlıkta 'format' yok")))?.to_string();
    let docs = hu64(&header, "docs", name)?;
    let tokens = hu64(&header, "tokens", name)?;
    let cols: Vec<ColumnInfo> = serde_json::from_value(header.get("columns").cloned().unwrap_or(Value::Null)).map_err(|e| serr(format!("{name}: sütun listesi: {e}")))?;

    // Fiziksel denetimler.
    let mut spans = Vec::new();
    let mut names = BTreeSet::new();
    for c in &cols {
        if !names.insert(c.name.clone()) {
            return Err(serr(format!("{name}: '{}' sütunu iki kez", c.name)));
        }
        let w = dtype_width(&c.dtype).ok_or_else(|| serr(format!("{name}: '{}' bilinmeyen tür {}", c.name, c.dtype)))?;
        let s = c.offset as usize;
        let e = c.len.checked_mul(w as u64).and_then(|n| n.checked_add(c.offset)).ok_or_else(|| serr(format!("{name}: '{}' uzunluk taşması", c.name)))? as usize;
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

    // Biçim → alan ve ad eşlemesi.
    let mut requires = Vec::new();
    let (domain, mapper): (Option<Domain>, NameMapper) = match format.as_str() {
        KOKTEN_SHARD_FORMAT => (Some(Domain::Tr), Box::new(|p: &str| if CORE_PHYS.contains(&p) { Some(format!("core.{p}")) } else { spec(&format!("tr.{p}")).map(|_| format!("tr.{p}")) })),
        CODEX_SHARD_FORMAT => (Some(Domain::Code), Box::new(|p: &str| if CORE_PHYS.contains(&p) { Some(format!("core.{p}")) } else { spec(&format!("code.{p}")).map(|_| format!("code.{p}")) })),
        QUATRON_FORMAT => {
            let d = match header.get("domain").and_then(Value::as_str) {
                None | Some("unified") => None,
                Some(s) => Some(Domain::parse(s).ok_or_else(|| serr(format!("{name}: bilinmeyen alan {s}")))?),
            };
            for r in header.get("requires").and_then(Value::as_array).cloned().unwrap_or_default() {
                let r = r.as_str().ok_or_else(|| serr(format!("{name}: 'requires' metin değil")))?.to_string();
                if !CAPABILITIES.contains(&r.as_str()) {
                    return Err(serr(format!("{name}: bilinmeyen zorunlu yetenek '{r}'")));
                }
                requires.push(r);
            }
            for c in &cols {
                let ns = c.name.split_once('.').map(|x| x.0).unwrap_or("");
                if !NAMESPACES.contains(&ns) {
                    return Err(serr(format!("{name}: '{}' ad alanı bilinmiyor (core/tr/code/en)", c.name)));
                }
            }
            (d, Box::new(|p: &str| spec(p).map(|_| p.to_string())))
        }
        f => return Err(serr(format!("{name}: bilinmeyen parça biçimi '{f}'"))),
    };
    if let (Some(want), got) = (expect.domain, domain) {
        if got != Some(want) {
            return Err(serr(format!("{name}: alan {:?}, beklenen {}", got.map(|d| d.ns()), want.ns())));
        }
    }
    let mut columns = BTreeMap::new();
    let mut skipped = Vec::new();
    for c in cols {
        match mapper(&c.name) {
            Some(l) => {
                let (dt, _) = spec(&l).unwrap();
                if c.dtype != dt {
                    return Err(serr(format!("{name}: '{}' türü {}, beklenen {dt}", c.name, c.dtype)));
                }
                if columns.insert(l.clone(), c).is_some() {
                    return Err(serr(format!("{name}: '{l}' iki kez eşlendi")));
                }
            }
            None => skipped.push(c.name),
        }
    }
    let sh = K2sShard { header, format, domain, docs, tokens, columns, skipped, requires, data };
    sh.check_semantics(name, expect)?;
    Ok(sh)
}

impl K2sShard {
    fn check_semantics(&self, name: &str, expect: &Expect) -> Result<()> {
        let need = |l: &str| self.columns.get(l).ok_or_else(|| serr(format!("{name}: zorunlu '{l}' sütunu yok")));
        need("core.doc_offsets")?;
        need("core.token_id")?;
        for r in &self.requires {
            let ok = match r.as_str() {
                "core.ids-v1" => true,
                "core.offsets-v1" => self.columns.contains_key("core.token_start") && self.columns.contains_key("core.token_end"),
                "code.channels-v1" => self.columns.contains_key("code.chan_value") && self.columns.contains_key("code.chan_status"),
                "tr.features-v1" => self.columns.contains_key("tr.feat_value") && self.columns.contains_key("tr.feat_status"),
                _ => true,
            };
            if !ok {
                return Err(serr(format!("{name}: '{r}' yeteneğinin sütunları eksik")));
            }
        }
        let offs = |l: &str, total: Option<u64>| -> Result<Option<u64>> {
            let Some(c) = self.columns.get(l) else { return Ok(None) };
            let v = rd_u64(self.raw(l).unwrap());
            if c.len != self.docs + 1 || v.first() != Some(&0) || v.windows(2).any(|w| w[1] < w[0]) {
                return Err(serr(format!("{name}: '{l}' monoton D+1 ofset dizisi değil")));
            }
            let last = *v.last().unwrap();
            if let Some(t) = total {
                if last != t {
                    return Err(serr(format!("{name}: '{l}' son ofseti {last}, beklenen {t}")));
                }
            }
            Ok(Some(last))
        };
        let t = self.columns["core.token_id"].len;
        if t != self.tokens {
            return Err(serr(format!("{name}: token_id {t} öğe, başlık {} token", self.tokens)));
        }
        offs("core.doc_offsets", Some(t))?;
        let w = offs("tr.word_offsets", None)?;
        let u = offs("code.unit_offsets", None)?;
        let e = offs("code.event_offsets", None)?;
        let nch = self.header.get("nch").and_then(Value::as_u64).filter(|&n| n > 0);
        for (l, c) in &self.columns {
            let (_, rule) = spec(l).unwrap();
            let times = |base: Option<u64>, k: Option<u64>| -> bool {
                match (base, k) {
                    (Some(b), Some(k)) => c.len == b * k,
                    (Some(0), None) => c.len == 0,
                    (Some(b), None) => c.len % b == 0,
                    (None, _) => false,
                }
            };
            let ok = match rule {
                Len::DocsPlus1 => c.len == self.docs + 1,
                Len::Docs => c.len == self.docs,
                Len::Tokens => c.len == t,
                Len::TokensTimes => times(Some(t), if l.starts_with("code.") { nch } else { None }),
                Len::Words => Some(c.len) == w,
                Len::WordsTimes => times(w, None),
                Len::Units => Some(c.len) == u,
                Len::Events => Some(c.len) == e,
            };
            if !ok {
                return Err(serr(format!("{name}: '{l}' uzunluğu {} kurala ({rule:?}) uymuyor", c.len)));
            }
        }
        for pair in [("core.token_start", "core.token_end"), ("tr.word_start", "tr.word_end"), ("code.unit_start", "code.unit_end")] {
            if let (Some(a), Some(b)) = (self.raw(pair.0), self.raw(pair.1)) {
                if rd_u32(a).iter().zip(rd_u32(b)).any(|(x, y)| *x > y) {
                    return Err(serr(format!("{name}: {} > {}", pair.0, pair.1)));
                }
            }
        }
        let hdr_size = self.header.get("vocab_size").and_then(Value::as_u64);
        let ids = self.ids();
        let max = ids.iter().copied().max();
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
            match self.header.get("vocab_hash").and_then(Value::as_str) {
                Some(h) if h == want => {}
                Some(h) => return Err(serr(format!("{name}: sözlük kimliği {h}, beklenen {want}"))),
                None => return Err(serr(format!("{name}: başlıkta sözlük kimliği yok (manifestle doğrulayın)"))),
            }
        }
        if self.format == QUATRON_FORMAT && (hdr_size.is_none() || self.header.get("vocab_hash").and_then(Value::as_str).is_none()) {
            return Err(serr(format!("{name}: quatron-shard başlığı vocab_size/vocab_hash taşımalı")));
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

    pub fn u64s(&self, logical: &str) -> Option<Vec<u64>> {
        Some(rd_u64(self.raw(logical)?))
    }

    /// Kimlikleri birleşik sözlüğe taşır: alan parçası alan eşlemesiyle, birleşik parça
    /// sözlük kimliği tutuyorsa olduğu gibi. Eşlenemeyen kimlik varsa hata (belge yeniden
    /// tokenize edilmelidir); kaç kimliğin eşlenemediği iletide yer alır.
    pub fn to_unified(&self, uv: &UnifiedVocab) -> Result<Vec<u32>> {
        let ids = self.ids();
        match (self.format.as_str(), self.domain) {
            (QUATRON_FORMAT, _) => {
                if self.header.get("vocab_hash").and_then(Value::as_str) != Some(uv.hash.as_str()) {
                    return Err(serr("birleşik parça başka bir sözlüğe ait"));
                }
                Ok(ids)
            }
            (_, Some(d)) => {
                let m = uv.map_of(d);
                let bad = ids.iter().filter(|&&i| m.get(i as usize).map_or(true, |&u| u == crate::unified::UNMAPPED)).count();
                if bad > 0 {
                    return Err(serr(format!("{} parçasında {bad}/{} kimlik birleşik sözlükte yok: yeniden tokenize edin", d.ns(), ids.len())));
                }
                uv.map_ids(d, &ids)
            }
            _ => Err(serr("alan bilinmiyor")),
        }
    }
}

pub fn read_k2s(path: &std::path::Path, expect: &Expect) -> Result<K2sShard> {
    let data = std::fs::read(path).map_err(|e| CodexError::Io(format!("{}: {e}", path.display())))?;
    parse_k2s(data, &path.display().to_string(), expect)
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
kcol!(kcol_i32, i32, "i32");
kcol!(kcol_u64, u64, "u64");

/// Genel KOKTEN2S yazıcı: KoktenV2 `encode_shard` ile aynı fiziksel düzen (64 hizalı veri
/// bölgesi, başlık uzunluğu sabitlenene dek deneme).
pub fn encode_k2s(fields: Map<String, Value>, cols: &[KCol]) -> Vec<u8> {
    let mut rel = Vec::with_capacity(cols.len());
    let mut at = 0u64;
    for c in cols {
        at = at.div_ceil(64) * 64;
        let w = dtype_width(c.dtype).unwrap() as u64;
        rel.push(ColumnInfo { name: c.name.clone(), dtype: c.dtype.into(), offset: at, len: c.data.len() as u64 / w, sha256: sha256_hex(&c.data) });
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

/// Birleşik sözlükle `quatron-shard` yazar (yalnız kimlik yolu: `core.doc_offsets`,
/// `core.token_id`). Kimlikler sözlük içinde ve yedek satır dışında olmalıdır.
pub fn write_unified_shard(uv: &UnifiedVocab, domain: Option<Domain>, shard_id: u64, docs: &[Vec<u32>]) -> Result<Vec<u8>> {
    let mut off = vec![0u64];
    let mut ids = Vec::new();
    for d in docs {
        for &id in d {
            match uv.rows.get(id as usize) {
                Some(r) if r.kind != RowKind::Reserved => ids.push(id),
                _ => return Err(serr(format!("kimlik {id} birleşik sözlükte geçerli satır değil"))),
            }
        }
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
