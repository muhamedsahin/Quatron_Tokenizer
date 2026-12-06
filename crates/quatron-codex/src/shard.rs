//! KOKTEN2S uyumlu parçalı derlem: yazıcı, okuyucu, doğrulayıcı ve örnekleyici.
//!
//! * Fiziksel biçim KoktenV2 ile birebir aynıdır: `KOKTEN2S` | u32 sürüm | u32 başlık
//!   uzunluğu | başlık JSON'u | 64 bayt hizalı küçük endian sütunlar (her sütunun SHA-256'sı
//!   başlıkta). KoktenV2'nin Rust/Python okuyucuları bu parçaları değiştirilmeden açar.
//! * Ad alanları: `core.*` (dil, UTF-8, kontrol) ve `code.*` kanalları; kontrol kimlikleri
//!   PAD=0, UNK=1, BOS=2, EOS=3 ve 4–15 korunur.
//! * Her parça `*.tmp`ye yazılır, `fsync`, yeniden okunup özeti doğrulanır, sonra atomik
//!   olarak yeniden adlandırılır; manifesto da aynı yolla güncellenir. `resume`: plan
//!   özeti ve girdi özeti tutan parçalar atlanır.

use crate::encoder::{Doc, Tokenizer, VectorOptions};
use crate::error::{CodexError, Result};
use crate::hash::{sha256_hex, Digest, Rng};
use crate::lang::{packs_hash, Lang, LEXER_RULES};
use crate::registry::{registry_hash, Status, CHANNELS, NCH};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const SHARD_MAGIC: &[u8; 8] = b"KOKTEN2S";
pub const SHARD_VERSION: u32 = 1;
pub const SHARD_FORMAT: &str = "codex-shard";
pub const CORPUS_FORMAT: &str = "codex-corpus";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ColumnInfo {
    pub name: String,
    pub dtype: String,
    pub offset: u64,
    pub len: u64,
    pub sha256: String,
}

/// Parça başlığı (KoktenV2 `ShardHeader` alanlarının üst kümesi).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShardHeader {
    pub format: String,
    pub shard_id: u64,
    pub docs: u64,
    pub tokens: u64,
    /// KoktenV2 uyumu: kod derleminde kapanmış lexical birim sayısı.
    pub words: u64,
    pub plan_hash: String,
    pub columns: Vec<ColumnInfo>,
    #[serde(default)]
    pub nch: u32,
}

pub struct Column {
    pub name: &'static str,
    pub dtype: &'static str,
    pub data: Vec<u8>,
    pub elem: usize,
}

macro_rules! col_fn {
    ($fn:ident, $t:ty, $dt:literal) => {
        pub fn $fn(name: &'static str, v: &[$t]) -> Column {
            let mut data = Vec::with_capacity(v.len() * std::mem::size_of::<$t>());
            for x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            Column { name, dtype: $dt, data, elem: std::mem::size_of::<$t>() }
        }
    };
}
col_fn!(col_u8, u8, "u8");
col_fn!(col_u32, u32, "u32");
col_fn!(col_u64, u64, "u64");

fn dtype_width(dt: &str) -> usize {
    match dt {
        "u8" => 1,
        "u16" => 2,
        "u32" | "i32" | "f32" => 4,
        _ => 8,
    }
}

/// Parçayı belleğe serileştirir (KoktenV2 `encode_shard` ile aynı yerleşim).
pub fn encode_shard(shard_id: u64, docs: u64, tokens: u64, words: u64, plan_hash: &str, cols: &[Column]) -> Vec<u8> {
    let mut infos = Vec::with_capacity(cols.len());
    let mut rel = 0u64;
    for c in cols {
        rel = rel.div_ceil(64) * 64;
        infos.push(ColumnInfo { name: c.name.into(), dtype: c.dtype.into(), offset: rel, len: (c.data.len() / c.elem.max(1)) as u64, sha256: sha256_hex(&c.data) });
        rel += c.data.len() as u64;
    }
    let rel_hdr = ShardHeader { format: SHARD_FORMAT.into(), shard_id, docs, tokens, words, plan_hash: plan_hash.into(), columns: infos, nch: NCH as u32 };
    let mut base = 64u64;
    let (hdr, json) = loop {
        let shifted: Vec<ColumnInfo> = rel_hdr.columns.iter().map(|c| ColumnInfo { offset: c.offset + base, ..c.clone() }).collect();
        let h2 = ShardHeader { columns: shifted, ..rel_hdr.clone() };
        let json = serde_json::to_vec(&h2).unwrap();
        let need = (16 + json.len() as u64).div_ceil(64) * 64;
        if need <= base {
            break (h2, json);
        }
        base = need;
    };
    let mut out = Vec::with_capacity(base as usize + rel as usize);
    out.extend_from_slice(SHARD_MAGIC);
    out.extend_from_slice(&SHARD_VERSION.to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&json);
    for (c, info) in cols.iter().zip(&hdr.columns) {
        out.resize(info.offset as usize, 0);
        out.extend_from_slice(&c.data);
    }
    out
}

/// Okunmuş parça.
pub struct Shard {
    pub header: ShardHeader,
    pub data: Vec<u8>,
}

impl Shard {
    pub fn parse(data: Vec<u8>, name: &str) -> Result<Shard> {
        if data.len() < 16 || &data[..8] != SHARD_MAGIC {
            return Err(CodexError::Schema(format!("{name}: KOKTEN2S parçası değil")));
        }
        let v = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if v != SHARD_VERSION {
            return Err(CodexError::Schema(format!("{name}: desteklenmeyen parça sürümü {v}")));
        }
        let hl = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        if 16 + hl > data.len() {
            return Err(CodexError::Schema(format!("{name}: başlık kesik")));
        }
        let header: ShardHeader = serde_json::from_slice(&data[16..16 + hl]).map_err(|e| CodexError::Schema(format!("{name}: {e}")))?;
        for c in &header.columns {
            let s = c.offset as usize;
            let e = s + c.len as usize * dtype_width(&c.dtype);
            if s % 64 != 0 || e > data.len() || sha256_hex(&data[s..e]) != c.sha256 {
                return Err(CodexError::Schema(format!("{name}: '{}' sütunu bozuk", c.name)));
            }
        }
        Ok(Shard { header, data })
    }

    pub fn column(&self, name: &str) -> Option<&ColumnInfo> {
        self.header.columns.iter().find(|c| c.name == name)
    }

    pub fn raw(&self, name: &str) -> Option<&[u8]> {
        let c = self.column(name)?;
        let s = c.offset as usize;
        Some(&self.data[s..s + c.len as usize * dtype_width(&c.dtype)])
    }

    pub fn u8s(&self, name: &str) -> Option<&[u8]> {
        self.raw(name)
    }

    pub fn u32s(&self, name: &str) -> Option<Vec<u32>> {
        Some(self.raw(name)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    pub fn u64s(&self, name: &str) -> Option<Vec<u64>> {
        Some(self.raw(name)?.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// Parça dosyasını okur ve sütun özetlerini doğrular.
pub fn read_shard(path: &Path) -> Result<Shard> {
    let data = fs::read(path).map_err(|e| CodexError::Io(format!("{}: {e}", path.display())))?;
    Shard::parse(data, &path.display().to_string())
}

/// Atomik dosya yazımı: tmp → fsync → yeniden okuma doğrulaması → yeniden adlandırma.
pub fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", path.extension().and_then(|e| e.to_str()).unwrap_or("")));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    let back = fs::read(&tmp)?;
    if back.len() != data.len() || sha256_hex(&back) != sha256_hex(data) {
        let _ = fs::remove_file(&tmp);
        return Err(CodexError::Io(format!("{}: yazılan içerik doğrulanamadı", tmp.display())));
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShardEntry {
    pub id: u64,
    pub file: String,
    pub docs: u64,
    pub tokens: u64,
    pub words: u64,
    pub raw_bytes: u64,
    pub doc_seq: (u64, u64),
    pub input_sha256: String,
    pub sha256: String,
    pub megatron: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Totals {
    pub input_records: u64,
    pub published_docs: u64,
    pub excluded_empty: u64,
    pub quarantined: u64,
    pub tokens: u64,
    pub raw_bytes: u64,
}

/// Manifesto (KoktenV2 `Manifest` alanlarının üst kümesi).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Manifest {
    pub format: String,
    pub producer: String,
    pub schema_major: u32,
    pub schema_minor: u32,
    pub plan_hash: String,
    pub vocab_hash: String,
    /// KoktenV2 alan adı; kod derleminde dil paketi özeti.
    pub grammar_hash: String,
    pub channel_registry_hash: String,
    pub channels: Vec<String>,
    pub context: String,
    pub docs_per_shard: u64,
    pub input: String,
    pub shards: Vec<ShardEntry>,
    pub totals: Totals,
    pub complete: bool,
    #[serde(default)]
    pub packs_hash: String,
    #[serde(default)]
    pub lexer_rules: String,
    #[serde(default)]
    pub profile: String,
    #[serde(default)]
    pub vectors: bool,
    #[serde(default)]
    pub bos: bool,
    #[serde(default)]
    pub eos: bool,
    #[serde(default)]
    pub vocab_size: u64,
}

/// Derlem işi ayarları.
#[derive(Clone, Debug)]
pub struct CorpusConfig {
    pub out_dir: PathBuf,
    pub docs_per_shard: usize,
    pub vectors: bool,
    pub opts: VectorOptions,
    pub resume: bool,
    pub text_field: String,
    pub keep_empty: bool,
}

impl Default for CorpusConfig {
    fn default() -> Self {
        CorpusConfig {
            out_dir: PathBuf::from("codex-derlem"),
            docs_per_shard: 4096,
            vectors: true,
            opts: VectorOptions { bos: false, eos: true },
            resume: false,
            text_field: "text".into(),
            keep_empty: false,
        }
    }
}

/// Girdi belgesi.
#[derive(Clone, Debug)]
pub struct InDoc {
    pub lang: Lang,
    pub lang_st: Status,
    pub bytes: Vec<u8>,
}

/// Girdi kaydı: belge ya da karantina (satır, neden).
pub enum Record {
    Doc(InDoc),
    Bad(u64, String),
}

/// JSONL (`{"text": ..., "lang"?: ..., "path"?: ...}`) ya da kaynak dosya dizini.
pub fn read_records(input: &Path, text_field: &str) -> Result<Box<dyn Iterator<Item = Record>>> {
    if input.is_dir() {
        let files = crate::train::collect_sources(&[input.to_path_buf()], 64 << 20, &["md", "rst", "txt", "toml", "yaml", "yml"]);
        return Ok(Box::new(files.into_iter().enumerate().map(|(i, f)| match fs::read(&f.path) {
            Ok(bytes) => Record::Doc(InDoc { lang: f.lang, lang_st: f.lang_st, bytes }),
            Err(e) => Record::Bad(i as u64 + 1, format!("{}: {e}", f.path.display())),
        })));
    }
    let f = fs::File::open(input).map_err(|e| CodexError::Io(format!("{}: {e}", input.display())))?;
    let r = std::io::BufReader::with_capacity(1 << 20, f);
    let field = text_field.to_string();
    let mut lineno = 0u64;
    Ok(Box::new(r.split(b'\n').filter_map(move |line| {
        lineno += 1;
        let line = match line {
            Ok(l) => l,
            Err(e) => return Some(Record::Bad(lineno, e.to_string())),
        };
        if line.iter().all(|b| b.is_ascii_whitespace()) {
            return None;
        }
        let v: serde_json::Value = match serde_json::from_slice(&line) {
            Ok(v) => v,
            Err(e) => return Some(Record::Bad(lineno, format!("JSON: {e}"))),
        };
        let Some(text) = v.get(&field).and_then(|x| x.as_str()) else {
            return Some(Record::Bad(lineno, format!("'{field}' alanı yok")));
        };
        let (lang, st) = match (v.get("lang").and_then(|x| x.as_str()), v.get("path").and_then(|x| x.as_str())) {
            (Some(l), _) => match Lang::from_name(l) {
                Some(l) => (l, if l == Lang::Generic { Status::Unknown } else { Status::Known }),
                None => return Some(Record::Bad(lineno, format!("bilinmeyen dil '{l}'"))),
            },
            (None, Some(p)) => Lang::from_path(p).unwrap_or((Lang::Generic, Status::Unknown)),
            _ => (Lang::Generic, Status::Unknown),
        };
        Some(Record::Doc(InDoc { lang, lang_st: st, bytes: text.as_bytes().to_vec() }))
    })))
}

/// İş raporu.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CorpusReport {
    pub shards_written: u64,
    pub shards_skipped: u64,
    pub totals: Totals,
    pub seconds: f64,
    pub mb_per_s: f64,
}

pub fn channel_names() -> Vec<String> {
    CHANNELS.iter().map(|c| c.name.to_string()).collect()
}

/// Belge dizisini parça sütunlarına çevirir.
fn build_shard(tok: &Tokenizer, docs: &[InDoc], vectors: bool, opts: VectorOptions) -> (Vec<Column>, u64, u64, u64) {
    struct One {
        ids: Vec<u32>,
        start: Vec<u32>,
        end: Vec<u32>,
        value: Vec<u8>,
        status: Vec<u8>,
        units: Vec<crate::observe::UnitOut>,
        events: Vec<crate::observe::EventOut>,
    }
    let ones: Vec<One> = docs
        .par_iter()
        .map(|d| {
            let doc = Doc { lang: d.lang, lang_st: d.lang_st, bytes: &d.bytes };
            if vectors {
                let v = tok.encode_vectors(doc, opts);
                One {
                    ids: v.ids,
                    start: v.start.iter().map(|&x| x as u32).collect(),
                    end: v.end.iter().map(|&x| x as u32).collect(),
                    value: v.value,
                    status: v.status,
                    units: v.obs.units,
                    events: v.obs.events,
                }
            } else {
                let mut ids = Vec::new();
                if opts.bos {
                    ids.push(crate::vocab::BOS);
                }
                ids.extend(tok.encode_doc_ids(doc));
                if opts.eos {
                    ids.push(crate::vocab::EOS);
                }
                One { ids, start: vec![], end: vec![], value: vec![], status: vec![], units: vec![], events: vec![] }
            }
        })
        .collect();
    let mut doc_off = vec![0u64];
    let mut ids = Vec::new();
    let (mut ts, mut te, mut cv, mut cs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut unit_off = vec![0u64];
    let (mut us, mut ue, mut uk, mut usb, mut ust, mut ui, mut ua) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ev_off = vec![0u64];
    let (mut ea, mut ek, mut eg) = (Vec::new(), Vec::new(), Vec::new());
    let mut raw = 0u64;
    for (o, d) in ones.iter().zip(docs) {
        ids.extend_from_slice(&o.ids);
        doc_off.push(ids.len() as u64);
        raw += d.bytes.len() as u64;
        if vectors {
            ts.extend_from_slice(&o.start);
            te.extend_from_slice(&o.end);
            cv.extend_from_slice(&o.value);
            cs.extend_from_slice(&o.status);
            for u in &o.units {
                us.push(u.start as u32);
                ue.push(u.end as u32);
                uk.push(u.kind);
                usb.push(u.sub);
                ust.push(u.status);
                ui.push(u.inner as u8);
                ua.push(u.available_at);
            }
            unit_off.push(us.len() as u64);
            for e in &o.events {
                ea.push(e.at);
                ek.push(e.kind);
                eg.push(e.arg.min(u32::MAX as u64) as u32);
            }
            ev_off.push(ea.len() as u64);
        }
    }
    let lang: Vec<u8> = docs.iter().map(|d| d.lang as u8).collect();
    let lang_st: Vec<u8> = docs.iter().map(|d| d.lang_st as u8).collect();
    let dbytes: Vec<u64> = docs.iter().map(|d| d.bytes.len() as u64).collect();
    let mut cols = vec![col_u64("doc_offsets", &doc_off), col_u32("token_id", &ids)];
    if vectors {
        cols.push(col_u32("token_start", &ts));
        cols.push(col_u32("token_end", &te));
        cols.push(col_u8("chan_value", &cv));
        cols.push(col_u8("chan_status", &cs));
        cols.push(col_u64("unit_offsets", &unit_off));
        cols.push(col_u32("unit_start", &us));
        cols.push(col_u32("unit_end", &ue));
        cols.push(col_u8("unit_kind", &uk));
        cols.push(col_u8("unit_sub", &usb));
        cols.push(col_u8("unit_status", &ust));
        cols.push(col_u8("unit_inner", &ui));
        cols.push(col_u32("unit_available_at", &ua));
        cols.push(col_u64("event_offsets", &ev_off));
        cols.push(col_u32("event_at", &ea));
        cols.push(col_u8("event_kind", &ek));
        cols.push(col_u32("event_arg", &eg));
    }
    cols.push(col_u8("doc_lang", &lang));
    cols.push(col_u8("doc_lang_status", &lang_st));
    cols.push(col_u64("doc_bytes", &dbytes));
    (cols, ids.len() as u64, us.len() as u64, raw)
}

fn input_digest(docs: &[InDoc]) -> String {
    let mut d = Digest::new();
    d.str("codex-input-v1");
    for x in docs {
        d.u64(x.lang as u64).u64(x.lang_st as u64).bytes(&x.bytes);
    }
    d.finish_hex()
}

/// Derlemi parçalara kodlar.
pub fn encode_corpus(tok: &Tokenizer, cfg: &CorpusConfig, input: &Path) -> Result<CorpusReport> {
    let t0 = Instant::now();
    fs::create_dir_all(&cfg.out_dir)?;
    let man_path = cfg.out_dir.join("manifest.json");
    let plan = {
        let mut d = Digest::new();
        d.str(&tok.plan_hash()).u64(cfg.vectors as u64).u64(cfg.opts.bos as u64).u64(cfg.opts.eos as u64).u64(cfg.docs_per_shard as u64);
        d.finish_hex()
    };
    let old: Option<Manifest> = if cfg.resume && man_path.exists() {
        let m: Manifest = serde_json::from_str(&fs::read_to_string(&man_path)?)?;
        if m.plan_hash != plan {
            return Err(CodexError::Config("resume: plan özeti farklı (sözlük/paket/ayar değişmiş)".into()));
        }
        Some(m)
    } else {
        None
    };
    let mut man = Manifest {
        format: CORPUS_FORMAT.into(),
        producer: format!("codex {}", crate::VERSION),
        schema_major: 1,
        schema_minor: 0,
        plan_hash: plan.clone(),
        vocab_hash: tok.vocab().hash().into(),
        grammar_hash: packs_hash(),
        channel_registry_hash: registry_hash(),
        channels: if cfg.vectors { channel_names() } else { vec![] },
        context: "code".into(),
        docs_per_shard: cfg.docs_per_shard as u64,
        input: input.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        shards: vec![],
        totals: Totals::default(),
        complete: false,
        packs_hash: packs_hash(),
        lexer_rules: LEXER_RULES.into(),
        profile: tok.vocab().profile().as_str().into(),
        vectors: cfg.vectors,
        bos: cfg.opts.bos,
        eos: cfg.opts.eos,
        vocab_size: tok.vocab().len() as u64,
    };
    let mut rep = CorpusReport::default();
    let mut recs = read_records(input, &cfg.text_field)?;
    let mut seq = 0u64;
    let mut shard_id = 0u64;
    loop {
        let mut batch: Vec<InDoc> = Vec::with_capacity(cfg.docs_per_shard);
        for r in recs.by_ref() {
            man.totals.input_records += 1;
            match r {
                Record::Doc(d) => {
                    if d.bytes.is_empty() && !cfg.keep_empty {
                        man.totals.excluded_empty += 1;
                        continue;
                    }
                    batch.push(d);
                    if batch.len() == cfg.docs_per_shard {
                        break;
                    }
                }
                Record::Bad(line, why) => {
                    man.totals.quarantined += 1;
                    eprintln!("[karantina] kayıt {line}: {why}");
                }
            }
        }
        if batch.is_empty() {
            break;
        }
        let in_sha = input_digest(&batch);
        let file = format!("shard-{shard_id:06}.k2s");
        let path = cfg.out_dir.join(&file);
        let reuse = old.as_ref().and_then(|m| m.shards.iter().find(|e| e.id == shard_id && e.input_sha256 == in_sha)).filter(|e| {
            fs::read(&path).map(|b| sha256_hex(&b) == e.sha256).unwrap_or(false)
        });
        let entry = if let Some(e) = reuse {
            rep.shards_skipped += 1;
            e.clone()
        } else {
            let (cols, tokens, words, raw) = build_shard(tok, &batch, cfg.vectors, cfg.opts);
            let bytes = encode_shard(shard_id, batch.len() as u64, tokens, words, &plan, &cols);
            write_atomic(&path, &bytes)?;
            rep.shards_written += 1;
            ShardEntry {
                id: shard_id,
                file,
                docs: batch.len() as u64,
                tokens,
                words,
                raw_bytes: raw,
                doc_seq: (seq, seq + batch.len() as u64),
                input_sha256: in_sha,
                sha256: sha256_hex(&bytes),
                megatron: false,
            }
        };
        man.totals.published_docs += entry.docs;
        man.totals.tokens += entry.tokens;
        man.totals.raw_bytes += entry.raw_bytes;
        seq += entry.docs;
        man.shards.push(entry);
        shard_id += 1;
        write_atomic(&man_path, serde_json::to_string_pretty(&man).unwrap().as_bytes())?;
    }
    man.complete = true;
    write_atomic(&man_path, serde_json::to_string_pretty(&man).unwrap().as_bytes())?;
    rep.totals = man.totals.clone();
    rep.seconds = t0.elapsed().as_secs_f64();
    rep.mb_per_s = man.totals.raw_bytes as f64 / 1e6 / rep.seconds.max(1e-9);
    Ok(rep)
}

/// Doğrulama raporu.
#[derive(Clone, Debug, Default, Serialize)]
pub struct VerifyReport {
    pub ok: bool,
    pub shards: u64,
    pub docs: u64,
    pub tokens: u64,
    pub units: u64,
    pub replayed: bool,
    pub errors: Vec<String>,
}

fn read_manifest(dir: &Path) -> Result<Manifest> {
    let p = dir.join("manifest.json");
    let s = fs::read_to_string(&p).map_err(|e| CodexError::Io(format!("{}: {e}", p.display())))?;
    Ok(serde_json::from_str(&s)?)
}

/// Derlemi doğrular: özetler, sayılar, ofsetler, nedensellik (`unit_end ≤ token_end[available_at]`)
/// ve `replay` ile kanalların kimliklerden bit bit yeniden üretimi.
pub fn verify_corpus(dir: &Path, tok: Option<&Tokenizer>, replay: bool) -> Result<VerifyReport> {
    let man = read_manifest(dir)?;
    let mut r = VerifyReport::default();
    let mut err = |m: String| r.errors.push(m);
    if man.format != CORPUS_FORMAT {
        err(format!("manifesto biçimi '{}'", man.format));
    }
    if !man.complete {
        err("manifesto tamamlanmamış (yarım iş)".into());
    }
    if let Some(t) = tok {
        if t.vocab().hash() != man.vocab_hash {
            err("sözlük özeti manifestoyla uyuşmuyor".into());
        }
    }
    let can_replay = replay && tok.map(|t| t.vocab().hash() == man.vocab_hash).unwrap_or(false) && man.vectors;
    let mut totals = (0u64, 0u64, 0u64);
    let mut errors = Vec::new();
    for e in &man.shards {
        let path = dir.join(&e.file);
        let sh = match read_shard(&path) {
            Ok(s) => s,
            Err(x) => {
                errors.push(x.to_string());
                continue;
            }
        };
        let mut bad = |m: String| errors.push(format!("{}: {m}", e.file));
        if sha256_hex(&sh.data) != e.sha256 {
            bad("dosya özeti manifestoyla uyuşmuyor".into());
        }
        let h = &sh.header;
        if h.docs != e.docs || h.tokens != e.tokens || h.words != e.words || h.shard_id != e.id || h.plan_hash != man.plan_hash {
            bad("başlık sayıları/özeti manifestoyla uyuşmuyor".into());
        }
        let off = sh.u64s("doc_offsets").unwrap_or_default();
        let ids = sh.u32s("token_id").unwrap_or_default();
        if off.len() as u64 != h.docs + 1 || off.first() != Some(&0) || off.last() != Some(&(ids.len() as u64)) || off.windows(2).any(|w| w[0] > w[1]) {
            bad("doc_offsets tutarsız".into());
        }
        if man.vocab_size > 0 && ids.iter().any(|&i| i as u64 >= man.vocab_size) {
            bad("sözlük dışı kimlik".into());
        }
        if man.vectors {
            let nch = h.nch as usize;
            let cv = sh.u8s("chan_value").unwrap_or_default();
            let cs = sh.u8s("chan_status").unwrap_or_default();
            if nch != NCH || cv.len() != ids.len() * nch || cs.len() != ids.len() * nch {
                bad("kanal sütunları T×NCH değil".into());
            }
            if cs.iter().any(|&s| s > 4) {
                bad("durum kodu 0..4 dışında".into());
            }
            let tend = sh.u32s("token_end").unwrap_or_default();
            let uo = sh.u64s("unit_offsets").unwrap_or_default();
            let ue = sh.u32s("unit_end").unwrap_or_default();
            let us = sh.u32s("unit_start").unwrap_or_default();
            let ua = sh.u32s("unit_available_at").unwrap_or_default();
            if uo.len() != off.len() || uo.last() != Some(&(ue.len() as u64)) {
                bad("unit_offsets tutarsız".into());
            } else {
                for d in 0..h.docs as usize {
                    let (t0, t1) = (off[d] as usize, off[d + 1] as usize);
                    let n = (t1 - t0) as u32;
                    for u in uo[d] as usize..uo[d + 1] as usize {
                        let at = ua[u];
                        if us[u] > ue[u] || at > n {
                            bad(format!("belge {d}: birim {u} aralık/zaman dışı"));
                            break;
                        }
                        if at < n && ue[u] > tend[t0 + at as usize] {
                            bad(format!("belge {d}: birim {u} kanıttan önce yayımlanmış (nedensel sızıntı)"));
                            break;
                        }
                    }
                }
            }
            if can_replay {
                let t = tok.unwrap();
                let langs = sh.u8s("doc_lang").unwrap_or_default();
                let lsts = sh.u8s("doc_lang_status").unwrap_or_default();
                let mismatch = (0..h.docs as usize).into_par_iter().find_first(|&d| {
                    let (t0, t1) = (off[d] as usize, off[d + 1] as usize);
                    let lang = Lang::from_u8(langs[d]).unwrap_or(Lang::Generic);
                    let lst = Status::from_u8(lsts[d]).unwrap_or(Status::Unknown);
                    let (v, s, o) = t.observe_ids(lang, lst, &ids[t0..t1], true);
                    let nu = (uo[d + 1] - uo[d]) as usize;
                    v != cv[t0 * NCH..t1 * NCH] || s != cs[t0 * NCH..t1 * NCH] || o.units.len() != nu || o.units.iter().zip(uo[d] as usize..).any(|(x, i)| x.available_at != ua[i] || x.end as u32 != ue[i])
                });
                if let Some(d) = mismatch {
                    bad(format!("belge {d}: replay kanalları kayıtla bit bit aynı değil"));
                }
            }
            totals.2 += ue.len() as u64;
        }
        totals.0 += h.docs;
        totals.1 += ids.len() as u64;
    }
    r.errors.extend(errors);
    if totals.0 != man.totals.published_docs || totals.1 != man.totals.tokens {
        r.errors.push("manifesto toplamları parçalarla uyuşmuyor".into());
    }
    r.shards = man.shards.len() as u64;
    r.docs = totals.0;
    r.tokens = totals.1;
    r.units = totals.2;
    r.replayed = can_replay;
    r.ok = r.errors.is_empty();
    Ok(r)
}

/// Deterministik pencere örnekleyici (tüm derlem tek token akışı gibi görülür).
pub struct ShardSampler {
    ids: Vec<u32>,
    value: Vec<u8>,
    status: Vec<u8>,
    vectors: bool,
    pub manifest: Manifest,
}

/// Örnek grubu: `batch × seq_len` kimlik ve (varsa) `batch × seq_len × NCH` kanal.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Batch {
    pub batch: usize,
    pub seq_len: usize,
    pub ids: Vec<u32>,
    pub value: Vec<u8>,
    pub status: Vec<u8>,
    pub starts: Vec<u64>,
}

impl ShardSampler {
    pub fn open(dir: &Path) -> Result<ShardSampler> {
        let manifest = read_manifest(dir)?;
        let (mut ids, mut value, mut status) = (Vec::new(), Vec::new(), Vec::new());
        for e in &manifest.shards {
            let sh = read_shard(&dir.join(&e.file))?;
            ids.extend(sh.u32s("token_id").unwrap_or_default());
            if manifest.vectors {
                value.extend_from_slice(sh.u8s("chan_value").unwrap_or_default());
                status.extend_from_slice(sh.u8s("chan_status").unwrap_or_default());
            }
        }
        Ok(ShardSampler { ids, value, status, vectors: manifest.vectors, manifest })
    }

    pub fn total_tokens(&self) -> u64 {
        self.ids.len() as u64
    }

    /// `(seed, step)` için deterministik grup.
    pub fn sample(&self, batch: usize, seq_len: usize, seed: u64, step: u64) -> Result<Batch> {
        let n = self.ids.len();
        if seq_len == 0 || seq_len > n {
            return Err(CodexError::Config(format!("seq_len {seq_len} derlemden ({n} token) uzun")));
        }
        let mut out = Batch { batch, seq_len, ..Default::default() };
        for b in 0..batch {
            let mut rng = Rng::new(seed ^ crate::hash::splitmix64(step.wrapping_mul(1_000_003).wrapping_add(b as u64)));
            let s = rng.below((n - seq_len + 1) as u64) as usize;
            out.starts.push(s as u64);
            out.ids.extend_from_slice(&self.ids[s..s + seq_len]);
            if self.vectors {
                out.value.extend_from_slice(&self.value[s * NCH..(s + seq_len) * NCH]);
                out.status.extend_from_slice(&self.status[s * NCH..(s + seq_len) * NCH]);
            }
        }
        Ok(out)
    }
}
