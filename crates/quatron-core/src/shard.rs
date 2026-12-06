//! KOKTEN2S uyumlu atomik korpus parça yazıcısı, doğrulayıcısı (`--replay`),
//! kaldığı yerden devam (`--resume`) ve `ShardSampler`.
//!
//! Fiziksel biçim `KoktenV2` / `Codex` ile birebir aynıdır:
//! `KOKTEN2S` (8 B) | `u32` sürüm (`1`) | `u32` başlık uzunluğu | JSON başlık |
//! 64 bayt hizalı küçük-endian sütunlar (her sütunun SHA-256'sı başlıkta).

use crate::channels::UNCH;
use crate::error::{QuatronError, Result};
use crate::hash::{sha256_hex, Rng};
use crate::router::{DomainHint, Route};
use crate::tokenizer::{QuatronTokenizer, VectorOptions};
use crate::unified::RowKind;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

pub const SHARD_MAGIC: &[u8; 8] = b"KOKTEN2S";
pub const SHARD_VERSION: u32 = 1;
pub const QUATRON_SHARD_FORMAT: &str = "quatron-shard";

fn serr(m: impl Into<String>) -> QuatronError {
    QuatronError::Schema(m.into())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnInfo {
    pub name: String,
    pub dtype: String,
    pub offset: u64,
    pub len: u64,
    pub sha256: String,
}

pub struct KCol {
    pub name: String,
    pub dtype: &'static str,
    pub data: Vec<u8>,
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

pub fn kcol_u8(name: &str, v: &[u8]) -> KCol {
    KCol { name: name.to_string(), dtype: "u8", data: v.to_vec() }
}

pub fn kcol_u32(name: &str, v: &[u32]) -> KCol {
    let mut data = Vec::with_capacity(v.len() * 4);
    for &x in v {
        data.extend_from_slice(&x.to_le_bytes());
    }
    KCol { name: name.to_string(), dtype: "u32", data }
}

pub fn kcol_u64(name: &str, v: &[u64]) -> KCol {
    let mut data = Vec::with_capacity(v.len() * 8);
    for &x in v {
        data.extend_from_slice(&x.to_le_bytes());
    }
    KCol { name: name.to_string(), dtype: "u64", data }
}

/// 64 bayt hizalı KOKTEN2S ikili tamponu üretir.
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
    let json_bytes = loop {
        let shifted: Vec<ColumnInfo> = rel.iter().map(|c| ColumnInfo { offset: c.offset + base, ..c.clone() }).collect();
        let mut h = fields.clone();
        h.insert("columns".into(), serde_json::to_value(&shifted).unwrap());
        let jb = serde_json::to_vec(&Value::Object(h)).unwrap();
        let need = (16 + jb.len() as u64).div_ceil(64) * 64;
        if need <= base {
            break jb;
        }
        base = need;
    };
    let mut out = Vec::with_capacity((base + at) as usize);
    out.extend_from_slice(SHARD_MAGIC);
    out.extend_from_slice(&SHARD_VERSION.to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    for (c, r) in cols.iter().zip(&rel) {
        out.resize((r.offset + base) as usize, 0);
        out.extend_from_slice(&c.data);
    }
    out
}

/// Doğrulanmış okunan KOKTEN2S parçası.
#[derive(Clone, Debug)]
pub struct Shard {
    pub header: Value,
    pub format: String,
    pub docs: u64,
    pub tokens: u64,
    pub nch: usize,
    pub vocab_size: u64,
    pub vocab_hash: String,
    pub plan_hash: String,
    pub columns: BTreeMap<String, ColumnInfo>,
    data: Vec<u8>,
}

impl Shard {
    pub fn parse(data: Vec<u8>, name: &str) -> Result<Self> {
        if data.len() < 16 || &data[..8] != SHARD_MAGIC {
            return Err(serr(format!("{name}: KOKTEN2S sihirli baytları uyuşmuyor")));
        }
        let ver = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if ver != SHARD_VERSION {
            return Err(serr(format!("{name}: desteklenmeyen sürüm {ver}")));
        }
        let hl = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        if 16 + hl > data.len() {
            return Err(serr(format!("{name}: başlık dosya sınırını aşıyor")));
        }
        let header: Value = serde_json::from_slice(&data[16..16 + hl]).map_err(|e| serr(format!("{name}: başlık JSON: {e}")))?;
        let format = header.get("format").and_then(Value::as_str).ok_or_else(|| serr(format!("{name}: format yok")))?.to_string();
        let docs = header.get("docs").and_then(Value::as_u64).ok_or_else(|| serr(format!("{name}: docs yok")))?;
        let tokens = header.get("tokens").and_then(Value::as_u64).ok_or_else(|| serr(format!("{name}: tokens yok")))?;
        let nch = header.get("nch").and_then(Value::as_u64).unwrap_or(0) as usize;
        let vocab_size = header.get("vocab_size").and_then(Value::as_u64).unwrap_or(0);
        let vocab_hash = header.get("vocab_hash").and_then(Value::as_str).unwrap_or("").to_string();
        let plan_hash = header.get("plan_hash").and_then(Value::as_str).unwrap_or("").to_string();
        let cols: Vec<ColumnInfo> = serde_json::from_value(header.get("columns").cloned().unwrap_or(Value::Null))
            .map_err(|e| serr(format!("{name}: columns: {e}")))?;

        let mut spans = Vec::with_capacity(cols.len());
        let mut seen = BTreeSet::new();
        let mut columns = BTreeMap::new();
        for c in cols {
            if !seen.insert(c.name.clone()) {
                return Err(serr(format!("{name}: yinelenen sütun {}", c.name)));
            }
            let w = dtype_width(&c.dtype).ok_or_else(|| serr(format!("{name}: bilinmeyen tür {}", c.dtype)))?;
            let s = c.offset as usize;
            let e = c
                .len
                .checked_mul(w as u64)
                .and_then(|n| n.checked_add(c.offset))
                .ok_or_else(|| serr(format!("{name}: uzunluk taşması")))? as usize;
            if !s.is_multiple_of(64) || s < 16 + hl || e > data.len() {
                return Err(serr(format!("{name}: '{}' hizasız veya sınır dışı", c.name)));
            }
            if sha256_hex(&data[s..e]) != c.sha256 {
                return Err(serr(format!("{name}: '{}' SHA-256 bozuk", c.name)));
            }
            spans.push((s, e, c.name.clone()));
            columns.insert(c.name.clone(), c);
        }
        spans.sort();
        for w in spans.windows(2) {
            if w[1].0 < w[0].1 {
                return Err(serr(format!("{name}: '{}' ve '{}' çakışıyor", w[0].2, w[1].2)));
            }
        }
        let sh = Shard { header, format, docs, tokens, nch, vocab_size, vocab_hash, plan_hash, columns, data };
        sh.check_invariants(name)?;
        Ok(sh)
    }

    fn check_invariants(&self, name: &str) -> Result<()> {
        let doc_off = self.u64s("core.doc_offsets").ok_or_else(|| serr(format!("{name}: core.doc_offsets yok")))?;
        if doc_off.len() as u64 != self.docs + 1 || doc_off.first() != Some(&0) || doc_off.last() != Some(&self.tokens) {
            return Err(serr(format!("{name}: core.doc_offsets tutarsız")));
        }
        if doc_off.windows(2).any(|w| w[1] < w[0]) {
            return Err(serr(format!("{name}: core.doc_offsets monoton değil")));
        }
        let ids = self.u32s("core.token_id").ok_or_else(|| serr(format!("{name}: core.token_id yok")))?;
        if ids.len() as u64 != self.tokens {
            return Err(serr(format!("{name}: token_id uzunluğu tutmuyor")));
        }
        if self.vocab_size > 0 && ids.iter().any(|&id| id as u64 >= self.vocab_size) {
            return Err(serr(format!("{name}: kimlik vocab_size={} dışında", self.vocab_size)));
        }
        if let (Some(st), Some(en)) = (self.u32s("core.token_start"), self.u32s("core.token_end")) {
            if st.len() != ids.len() || en.len() != ids.len() || st.iter().zip(&en).any(|(a, b)| a > b) {
                return Err(serr(format!("{name}: token_start > token_end")));
            }
        }
        Ok(())
    }

    pub fn read(path: &Path) -> Result<Self> {
        let data = fs::read(path).map_err(|e| QuatronError::Io(format!("{}: {e}", path.display())))?;
        Self::parse(data, &path.display().to_string())
    }

    pub fn raw(&self, name: &str) -> Option<&[u8]> {
        let c = self.columns.get(name)?;
        let s = c.offset as usize;
        let w = dtype_width(&c.dtype)?;
        Some(&self.data[s..s + c.len as usize * w])
    }

    pub fn u32s(&self, name: &str) -> Option<Vec<u32>> {
        let b = self.raw(name)?;
        Some(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn u64s(&self, name: &str) -> Option<Vec<u64>> {
        let b = self.raw(name)?;
        Some(b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// Korpus kodlama yapılandırması.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorpusConfig {
    pub docs_per_shard: usize,
    pub with_vectors: bool,
    pub bos: bool,
    pub eos: bool,
    pub resume: bool,
    pub text_field: String,
    pub default_hint: DomainHint,
}

impl Default for CorpusConfig {
    fn default() -> Self {
        CorpusConfig {
            docs_per_shard: 4096,
            with_vectors: true,
            bos: false,
            eos: true,
            resume: false,
            text_field: "text".into(),
            default_hint: DomainHint::Auto,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardMeta {
    pub shard_id: usize,
    pub file: String,
    pub docs: u64,
    pub tokens: u64,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub version: u32,
    pub vocab_name: String,
    pub vocab_size: u32,
    pub vocab_hash: String,
    pub plan_hash: String,
    pub nch: usize,
    pub with_vectors: bool,
    pub input_hash: String,
    pub docs: u64,
    pub tokens: u64,
    pub shards: Vec<ShardMeta>,
}

/// JSONL veya dizinden korpusu paralel kodlar, atomik KOKTEN2S parçaları + `manifest.json` yazar.
pub fn encode_corpus(tok: &QuatronTokenizer, input: &Path, out_dir: &Path, cfg: &CorpusConfig) -> Result<Manifest> {
    fs::create_dir_all(out_dir).map_err(|e| QuatronError::Io(format!("{}: {e}", out_dir.display())))?;
    let docs = load_input_docs(input, &cfg.text_field, cfg.default_hint)?;
    let input_hash = {
        let mut d = crate::hash::Digest::new();
        d.str("quatron-corpus-in-v1").u64(docs.len() as u64);
        for (b, h) in &docs {
            d.bytes(b).str(h.name());
        }
        d.finish_hex()
    };

    let existing: Option<Manifest> = if cfg.resume {
        let mp = out_dir.join("manifest.json");
        fs::read_to_string(&mp).ok().and_then(|s| serde_json::from_str(&s).ok())
    } else {
        None
    };

    let per = cfg.docs_per_shard.max(1);
    let mut shard_metas = Vec::new();
    let mut total_docs = 0u64;
    let mut total_tokens = 0u64;

    for (sid, chunk) in docs.chunks(per).enumerate() {
        let fname = format!("shard_{sid:05}.k2s");
        let path = out_dir.join(&fname);
        if let Some(ref em) = existing {
            if em.plan_hash == tok.plan_hash() && em.input_hash == input_hash {
                if let Some(sm) = em.shards.iter().find(|s| s.shard_id == sid && s.file == fname) {
                    if let Ok(raw) = fs::read(&path) {
                        if sha256_hex(&raw) == sm.sha256 {
                            total_docs += sm.docs;
                            total_tokens += sm.tokens;
                            shard_metas.push(sm.clone());
                            continue;
                        }
                    }
                }
            }
        }

        struct EncodedDoc {
            ids: Vec<u32>,
            st: Vec<u32>,
            en: Vec<u32>,
            val: Vec<u8>,
            cst: Vec<u8>,
            rts: Vec<u8>,
            nb: u64,
        }
        let vopts = VectorOptions { bos: cfg.bos, eos: cfg.eos };
        let encoded: Vec<EncodedDoc> = chunk
            .par_iter()
            .map(|(bytes, hint)| {
                if cfg.with_vectors {
                    let v = tok.encode_vectors(bytes, *hint, vopts);
                    let st: Vec<u32> = v.start.iter().map(|&x| x.min(u32::MAX as u64) as u32).collect();
                    let en: Vec<u32> = v.end.iter().map(|&x| x.min(u32::MAX as u64) as u32).collect();
                    let rts: Vec<u8> = v.routes.iter().map(|r| encode_route_u8(*r)).collect();
                    EncodedDoc { ids: v.ids, st, en, val: v.value, cst: v.status, rts, nb: bytes.len() as u64 }
                } else {
                    let o = tok.encode_offsets(bytes, *hint);
                    let extra = usize::from(cfg.bos) + usize::from(cfg.eos);
                    let mut ids = Vec::with_capacity(o.ids.len() + extra);
                    let mut st = Vec::with_capacity(o.ids.len() + extra);
                    let mut en = Vec::with_capacity(o.ids.len() + extra);
                    if cfg.bos {
                        ids.push(crate::control::BOS);
                        st.push(0);
                        en.push(0);
                    }
                    ids.extend_from_slice(&o.ids);
                    st.extend(o.start.iter().map(|&x| x.min(u32::MAX as u64) as u32));
                    en.extend(o.end.iter().map(|&x| x.min(u32::MAX as u64) as u32));
                    if cfg.eos {
                        let n = bytes.len().min(u32::MAX as usize) as u32;
                        ids.push(crate::control::EOS);
                        st.push(n);
                        en.push(n);
                    }
                    EncodedDoc { ids, st, en, val: Vec::new(), cst: Vec::new(), rts: Vec::new(), nb: bytes.len() as u64 }
                }
            })
            .collect();

        let dcount = encoded.len() as u64;
        let tcount: usize = encoded.iter().map(|e| e.ids.len()).sum();
        let mut doc_off = Vec::with_capacity(encoded.len() + 1);
        let mut doc_bytes = Vec::with_capacity(encoded.len());
        let mut token_id = Vec::with_capacity(tcount);
        let mut token_start = Vec::with_capacity(tcount);
        let mut token_end = Vec::with_capacity(tcount);
        let mut chan_val = Vec::with_capacity(if cfg.with_vectors { tcount * UNCH } else { 0 });
        let mut chan_st = Vec::with_capacity(if cfg.with_vectors { tcount * UNCH } else { 0 });
        let mut token_route = Vec::with_capacity(if cfg.with_vectors { tcount } else { 0 });
        doc_off.push(0u64);
        let mut sbytes = 0u64;
        for EncodedDoc { ids, st, en, val, cst, rts, nb } in encoded {
            token_id.extend_from_slice(&ids);
            token_start.extend_from_slice(&st);
            token_end.extend_from_slice(&en);
            if cfg.with_vectors {
                chan_val.extend_from_slice(&val);
                chan_st.extend_from_slice(&cst);
                token_route.extend_from_slice(&rts);
            }
            doc_off.push(token_id.len() as u64);
            doc_bytes.push(nb);
            sbytes += nb;
        }

        let mut cols = vec![
            kcol_u64("core.doc_offsets", &doc_off),
            kcol_u32("core.token_id", &token_id),
            kcol_u32("core.token_start", &token_start),
            kcol_u32("core.token_end", &token_end),
            kcol_u64("core.doc_bytes", &doc_bytes),
        ];
        let mut requires = vec!["core.ids-v1", "core.offsets-v1"];
        if cfg.with_vectors {
            cols.push(kcol_u8("core.chan_value", &chan_val));
            cols.push(kcol_u8("core.chan_status", &chan_st));
            cols.push(kcol_u8("core.token_route", &token_route));
            requires.push("core.channels-v1");
        }

        let mut fields = Map::new();
        fields.insert("format".into(), json!(QUATRON_SHARD_FORMAT));
        fields.insert("shard_id".into(), json!(sid));
        fields.insert("domain".into(), json!("unified"));
        fields.insert("docs".into(), json!(dcount));
        fields.insert("tokens".into(), json!(token_id.len() as u64));
        fields.insert("nch".into(), json!(if cfg.with_vectors { UNCH } else { 0 }));
        fields.insert("vocab_size".into(), json!(tok.vocab_size() as u64));
        fields.insert("vocab_hash".into(), json!(tok.vocab().hash));
        fields.insert("plan_hash".into(), json!(tok.plan_hash()));
        fields.insert("requires".into(), json!(requires));

        let raw = encode_k2s(fields, &cols);
        let file_sha = sha256_hex(&raw);
        // Atomik yazım: tmp -> fsync -> rename -> yeniden okuyup doğrula
        let tmp = out_dir.join(format!("{fname}.tmp"));
        {
            let mut f = File::create(&tmp).map_err(|e| QuatronError::Io(format!("{}: {e}", tmp.display())))?;
            f.write_all(&raw).map_err(|e| QuatronError::Io(e.to_string()))?;
            f.sync_all().map_err(|e| QuatronError::Io(e.to_string()))?;
        }
        fs::rename(&tmp, &path).map_err(|e| QuatronError::Io(format!("{}: {e}", path.display())))?;
        let _ = Shard::read(&path)?;

        total_docs += dcount;
        total_tokens += token_id.len() as u64;
        shard_metas.push(ShardMeta {
            shard_id: sid,
            file: fname,
            docs: dcount,
            tokens: token_id.len() as u64,
            bytes: sbytes,
            sha256: file_sha,
        });
    }

    let manifest = Manifest {
        format: QUATRON_SHARD_FORMAT.into(),
        version: SHARD_VERSION,
        vocab_name: tok.vocab().name.clone(),
        vocab_size: tok.vocab().size,
        vocab_hash: tok.vocab().hash.clone(),
        plan_hash: tok.plan_hash().to_string(),
        nch: if cfg.with_vectors { UNCH } else { 0 },
        with_vectors: cfg.with_vectors,
        input_hash,
        docs: total_docs,
        tokens: total_tokens,
        shards: shard_metas,
    };
    let mp = out_dir.join("manifest.json");
    let mtmp = out_dir.join("manifest.json.tmp");
    {
        let mut f = File::create(&mtmp).map_err(|e| QuatronError::Io(e.to_string()))?;
        f.write_all(serde_json::to_string_pretty(&manifest).unwrap().as_bytes())
            .map_err(|e| QuatronError::Io(e.to_string()))?;
        f.sync_all().map_err(|e| QuatronError::Io(e.to_string()))?;
    }
    fs::rename(&mtmp, &mp).map_err(|e| QuatronError::Io(e.to_string()))?;
    Ok(manifest)
}

/// Korpus dizinini doğrular; `replay == true` iken kanalları kimliklerden yeniden oynatır.
pub fn verify_corpus(tok: &QuatronTokenizer, dir: &Path, replay: bool) -> Result<Manifest> {
    let mp = dir.join("manifest.json");
    let s = fs::read_to_string(&mp).map_err(|e| QuatronError::Io(format!("{}: {e}", mp.display())))?;
    let m: Manifest = serde_json::from_str(&s)?;
    if m.vocab_hash != tok.vocab().hash || m.plan_hash != tok.plan_hash() {
        return Err(serr("manifest sözlük/plan özeti tokenizer ile uyuşmuyor"));
    }
    for sm in &m.shards {
        let p = dir.join(&sm.file);
        let raw = fs::read(&p).map_err(|e| QuatronError::Io(format!("{}: {e}", p.display())))?;
        if sha256_hex(&raw) != sm.sha256 {
            return Err(serr(format!("{}: dosya SHA-256 özeti bozuk", sm.file)));
        }
        let sh = Shard::parse(raw, &sm.file)?;
        if sh.docs != sm.docs || sh.tokens != sm.tokens {
            return Err(serr(format!("{}: belge/token sayısı manifest ile tutmuyor", sm.file)));
        }
        if sh.vocab_hash != tok.vocab().hash || sh.plan_hash != tok.plan_hash() {
            return Err(serr(format!("{}: başlık sözlük/plan özeti uyuşmuyor", sm.file)));
        }
        let ids = sh.u32s("core.token_id").unwrap();
        for &id in &ids {
            if tok.vocab().kind(id) == Some(RowKind::Reserved) {
                return Err(serr(format!("{}: yasaklı yedek kimlik {id}", sm.file)));
            }
        }
        if replay && m.with_vectors {
            let doc_off = sh.u64s("core.doc_offsets").unwrap();
            let want_val = sh.raw("core.chan_value").ok_or_else(|| serr("core.chan_value yok"))?;
            let want_st = sh.raw("core.chan_status").ok_or_else(|| serr("core.chan_status yok"))?;
            let raw_routes = sh.raw("core.token_route").ok_or_else(|| serr("core.token_route yok"))?;
            let mut got_val = Vec::with_capacity(want_val.len());
            let mut got_st = Vec::with_capacity(want_st.len());
            for w in doc_off.windows(2) {
                let (a, b) = (w[0] as usize, w[1] as usize);
                let routes: Vec<Route> = raw_routes[a..b].iter().map(|&x| decode_route_u8(x)).collect();
                let (v, st, _) = tok.observe_ids(&ids[a..b], &routes, true);
                got_val.extend_from_slice(&v);
                got_st.extend_from_slice(&st);
            }
            if got_val != want_val || got_st != want_st {
                return Err(serr(format!("{}: replay kanal tensörü uyuşmuyor", sm.file)));
            }
        }
    }
    Ok(m)
}

#[inline]
fn encode_route_u8(r: Route) -> u8 {
    match r {
        Route::Tr => 0,
        Route::En => 1,
        Route::Math => 2,
        Route::ThinkOpen => 3,
        Route::ThinkClose => 4,
        Route::Code(l) => 16 + (l as u8),
    }
}

#[inline]
fn decode_route_u8(x: u8) -> Route {
    match x {
        0 => Route::Tr,
        1 => Route::En,
        2 => Route::Math,
        3 => Route::ThinkOpen,
        4 => Route::ThinkClose,
        v if v >= 16 => Route::Code(codex_core::Lang::from_u8(v - 16).unwrap_or(codex_core::Lang::Generic)),
        _ => Route::En,
    }
}

fn load_input_docs(input: &Path, text_field: &str, default_hint: DomainHint) -> Result<Vec<(Vec<u8>, DomainHint)>> {
    let mut out = Vec::new();
    if input.is_dir() {
        let mut paths = Vec::new();
        collect_dir(input, &mut paths);
        paths.sort();
        for p in paths {
            let b = fs::read(&p).map_err(|e| QuatronError::Io(format!("{}: {e}", p.display())))?;
            if !b.is_empty() {
                let hint = if matches!(default_hint, DomainHint::Auto) {
                    p.to_str()
                        .and_then(codex_core::Lang::from_path)
                        .map(|(l, _)| DomainHint::Code(l))
                        .unwrap_or(DomainHint::Auto)
                } else {
                    default_hint
                };
                out.push((b, hint));
            }
        }
        return Ok(out);
    }
    let f = File::open(input).map_err(|e| QuatronError::Io(format!("{}: {e}", input.display())))?;
    for line in BufReader::new(f).lines() {
        let line = line.map_err(|e| QuatronError::Io(e.to_string()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            if let Some(txt) = v.get(text_field).and_then(Value::as_str) {
                if !txt.is_empty() {
                    let hint = v
                        .get("domain")
                        .or_else(|| v.get("lang"))
                        .and_then(Value::as_str)
                        .and_then(DomainHint::parse)
                        .unwrap_or(default_hint);
                    out.push((txt.as_bytes().to_vec(), hint));
                }
            }
        }
    }
    Ok(out)
}

fn collect_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_dir(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

/// Örneklenmiş eğitim yığını (`[B, L]`).
#[derive(Clone, Debug)]
pub struct SampleBatch {
    pub batch: usize,
    pub seq_len: usize,
    pub ids: Vec<u32>,
    pub value: Vec<u8>,
    pub status: Vec<u8>,
}

/// Deterministik tohumlu KOKTEN2S parça örnekleyicisi.
pub struct ShardSampler {
    pub manifest: Manifest,
    shards: Vec<Shard>,
}

impl ShardSampler {
    pub fn open(dir: &Path) -> Result<Self> {
        let mp = dir.join("manifest.json");
        let s = fs::read_to_string(&mp).map_err(|e| QuatronError::Io(format!("{}: {e}", mp.display())))?;
        let manifest: Manifest = serde_json::from_str(&s)?;
        let mut shards = Vec::with_capacity(manifest.shards.len());
        for sm in &manifest.shards {
            shards.push(Shard::read(&dir.join(&sm.file))?);
        }
        if shards.is_empty() {
            return Err(serr("korpus dizininde hiç parça yok"));
        }
        Ok(ShardSampler { manifest, shards })
    }

    pub fn sample(&self, batch: usize, seq_len: usize, seed: u64, step: u64) -> Result<SampleBatch> {
        let mut rng = Rng::new(seed ^ step.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut ids = Vec::with_capacity(batch * seq_len);
        let with_vec = self.manifest.with_vectors;
        let mut value = Vec::with_capacity(if with_vec { batch * seq_len * UNCH } else { 0 });
        let mut status = Vec::with_capacity(if with_vec { batch * seq_len * UNCH } else { 0 });
        for _ in 0..batch {
            let si = rng.below(self.shards.len() as u64) as usize;
            let sh = &self.shards[si];
            let sids = sh.u32s("core.token_id").unwrap();
            let sval = sh.raw("core.chan_value");
            let sst = sh.raw("core.chan_status");
            let n = sids.len();
            if n == 0 {
                ids.extend(std::iter::repeat_n(crate::control::PAD, seq_len));
                if with_vec {
                    value.extend(std::iter::repeat_n(0u8, seq_len * UNCH));
                    status.extend(std::iter::repeat_n(3u8, seq_len * UNCH));
                }
                continue;
            }
            let start = if n > seq_len { rng.below((n - seq_len) as u64) as usize } else { 0 };
            for i in 0..seq_len {
                let idx = start + i;
                if idx < n {
                    ids.push(sids[idx]);
                    if let (Some(sv), Some(ss)) = (sval, sst) {
                        value.extend_from_slice(&sv[idx * UNCH..(idx + 1) * UNCH]);
                        status.extend_from_slice(&ss[idx * UNCH..(idx + 1) * UNCH]);
                    }
                } else {
                    ids.push(crate::control::PAD);
                    if with_vec {
                        value.extend_from_slice(&[0u8; UNCH]);
                        status.extend_from_slice(&[3u8; UNCH]);
                    }
                }
            }
        }
        Ok(SampleBatch { batch, seq_len, ids, value, status })
    }
}
