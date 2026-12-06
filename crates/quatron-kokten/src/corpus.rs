//! Parçalı, sürdürülebilir derlem yazıcısı.
//!
//! * **Mantıksal parça** belge sırasından türetilir (`docs_per_shard`); aygıt ve
//!   iş parçacığı sayısından bağımsızdır. Aynı girdi ve plan her donanımda aynı
//!   parça kimliklerini ve aynı içeriği üretir.
//! * Her parça önce `*.tmp` dosyasına yazılır, `fsync` edilir, sayı ve özet
//!   doğrulanır, sonra aynı dizinde atomik olarak yeniden adlandırılır. Manifesto
//!   da aynı yolla güncellenir; yarım parça hiçbir zaman yayımlanmaz.
//! * `resume`: plan özeti aynıysa, girdi özeti ve dosya özeti tutan parçalar atlanır.
//! * Parça biçimi `KOKTEN2S`: başlık JSON'u + 64 bayt hizalı küçük endian sütunlar.
//!   Her sütun `numpy.memmap` ile doğrudan açılabilir. İsteğe bağlı Megatron-Core
//!   `MMIDIDX` `.bin/.idx` çıktısı da yazılır.

use crate::doc::{Channels, VectorOptions};
use crate::encoder::Tokenizer;
use crate::error::KoktenError;
use crate::features::NCH;
use crate::hash::{sha256_hex, Digest};
use crate::solve::{BatchSolver, SolveReport};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const SHARD_MAGIC: &[u8; 8] = b"KOKTEN2S";
pub const SHARD_VERSION: u32 = 1;

/// Sütun tanımı (parça başlığında).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ColumnInfo {
    pub name: String,
    pub dtype: String,
    pub offset: u64,
    pub len: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardHeader {
    pub format: String,
    pub shard_id: u64,
    pub docs: u64,
    pub tokens: u64,
    pub words: u64,
    pub plan_hash: String,
    pub columns: Vec<ColumnInfo>,
}

/// Bir sütun (tür adı + ham küçük endian baytlar).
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
col_fn!(col_u16, u16, "u16");
col_fn!(col_u32, u32, "u32");
col_fn!(col_i32, i32, "i32");
col_fn!(col_u64, u64, "u64");

/// Parçayı belleğe serileştirir.
pub fn encode_shard(shard_id: u64, docs: u64, tokens: u64, words: u64, plan_hash: &str, cols: &[Column]) -> Vec<u8> {
    let mut infos = Vec::with_capacity(cols.len());
    // başlık boyutunu bilmek için iki geçiş: önce göreli ofsetler
    let mut rel = 0u64;
    for c in cols {
        rel = rel.div_ceil(64) * 64;
        infos.push(ColumnInfo { name: c.name.into(), dtype: c.dtype.into(), offset: rel, len: (c.data.len() / c.elem.max(1)) as u64, sha256: sha256_hex(&c.data) });
        rel += c.data.len() as u64;
    }
    let rel_hdr = ShardHeader { format: "kokten2-shard".into(), shard_id, docs, tokens, words, plan_hash: plan_hash.into(), columns: infos };
    // Veri bölgesinin başı (64 hizalı) başlık uzunluğuna bağlıdır: sabitlenene kadar dene.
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

/// Parça dosyasını okur ve sütun özetlerini doğrular.
pub fn read_shard(path: &Path) -> Result<(ShardHeader, Vec<u8>), KoktenError> {
    let data = fs::read(path)?;
    if data.len() < 16 || &data[..8] != SHARD_MAGIC {
        return Err(KoktenError::Schema(format!("{}: KOKTEN2S parçası değil", path.display())));
    }
    let v = u32::from_le_bytes(data[8..12].try_into().unwrap());
    if v != SHARD_VERSION {
        return Err(KoktenError::Schema(format!("desteklenmeyen parça sürümü {v}")));
    }
    let hl = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let hdr: ShardHeader = serde_json::from_slice(&data[16..16 + hl]).map_err(|e| KoktenError::Schema(e.to_string()))?;
    for c in &hdr.columns {
        let w = match c.dtype.as_str() {
            "u8" => 1,
            "u16" => 2,
            "u32" | "i32" | "f32" => 4,
            _ => 8,
        };
        let s = c.offset as usize;
        let e = s + c.len as usize * w;
        if e > data.len() || sha256_hex(&data[s..e]) != c.sha256 {
            return Err(KoktenError::Schema(format!("{}: '{}' sütunu bozuk", path.display(), c.name)));
        }
    }
    Ok((hdr, data))
}

/// Megatron-Core `MMIDIDX` dizin dosyası (int32 kimlik, belge = dizi).
pub fn megatron_idx(doc_lens: &[u32]) -> Vec<u8> {
    let n = doc_lens.len();
    let mut out = Vec::with_capacity(34 + n * 20 + 8);
    out.extend_from_slice(b"MMIDIDX\x00\x00");
    out.extend_from_slice(&1u64.to_le_bytes());
    out.push(4); // int32
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend_from_slice(&((n + 1) as u64).to_le_bytes());
    for &l in doc_lens {
        out.extend_from_slice(&(l as i32).to_le_bytes());
    }
    let mut p = 0i64;
    for &l in doc_lens {
        out.extend_from_slice(&p.to_le_bytes());
        p += l as i64 * 4;
    }
    for i in 0..=n {
        out.extend_from_slice(&(i as i64).to_le_bytes());
    }
    out
}

/// Atomik dosya yazımı: tmp → fsync → yeniden adlandırma.
pub fn write_atomic(path: &Path, data: &[u8]) -> Result<(), KoktenError> {
    let tmp = path.with_extension(format!("{}.tmp", path.extension().and_then(|e| e.to_str()).unwrap_or("")));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub producer: String,
    pub schema_major: u32,
    pub schema_minor: u32,
    pub plan_hash: String,
    pub vocab_hash: String,
    pub grammar_hash: String,
    pub channel_registry_hash: String,
    pub channels: Vec<String>,
    pub context: String,
    pub docs_per_shard: u64,
    pub input: String,
    pub shards: Vec<ShardEntry>,
    pub totals: Totals,
    pub complete: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Totals {
    pub input_records: u64,
    pub published_docs: u64,
    pub excluded_empty: u64,
    pub quarantined: u64,
    pub tokens: u64,
    pub raw_bytes: u64,
}

/// Derlem işi ayarları.
#[derive(Clone, Debug)]
pub struct CorpusConfig {
    pub out_dir: PathBuf,
    pub docs_per_shard: usize,
    pub channels: Channels,
    pub vector: VectorOptions,
    pub resume: bool,
    pub megatron: bool,
    /// JSONL'de metin alanı.
    pub text_field: String,
    pub keep_empty: bool,
}

impl Default for CorpusConfig {
    fn default() -> Self {
        CorpusConfig {
            out_dir: PathBuf::from("derlem-v2"),
            docs_per_shard: 65_536,
            channels: Channels(0),
            vector: VectorOptions::default(),
            resume: false,
            megatron: false,
            text_field: "text".into(),
            keep_empty: false,
        }
    }
}

/// Girdi kaydı.
pub enum Record {
    Doc(String),
    /// Bozuk kayıt (satır, neden).
    Bad(u64, String),
}

/// JSONL (`{"text": ...}`) ya da düz metin (satır başına belge) okuyucusu.
pub fn read_records(path: &Path, text_field: &str) -> Result<Box<dyn Iterator<Item = Record>>, KoktenError> {
    let f = fs::File::open(path).map_err(|e| KoktenError::Io(format!("{}: {e}", path.display())))?;
    let r = std::io::BufReader::with_capacity(1 << 20, f);
    let jsonl = path.extension().map(|e| e == "jsonl" || e == "json").unwrap_or(false);
    let field = text_field.to_string();
    let mut lineno = 0u64;
    Ok(Box::new(r.split(b'\n').map(move |line| {
        lineno += 1;
        let mut line = match line {
            Ok(l) => l,
            Err(e) => return Record::Bad(lineno, e.to_string()),
        };
        if line.last() == Some(&b'\r') && !jsonl {
            // düz metinde CRLF satır sonu belgeye dahil değildir
            line.pop();
        }
        let s = match String::from_utf8(line) {
            Ok(s) => s,
            Err(e) => return Record::Bad(lineno, format!("geçersiz UTF-8: {e}")),
        };
        if jsonl {
            match serde_json::from_str::<serde_json::Value>(&s) {
                Ok(v) => match v.get(&field).and_then(|x| x.as_str()) {
                    Some(t) => Record::Doc(t.to_string()),
                    None => Record::Bad(lineno, format!("'{field}' alanı yok")),
                },
                Err(e) => {
                    if s.trim().is_empty() {
                        Record::Doc(String::new())
                    } else {
                        Record::Bad(lineno, format!("JSON: {e}"))
                    }
                }
            }
        } else {
            Record::Doc(s)
        }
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
    pub tokens_per_s: f64,
    pub solve: Vec<SolveReport>,
    pub out_dir: String,
}

impl Tokenizer {
    /// Planın özeti: sözlük + dilbilgisi + kanal + bağlam + kodlama ayarları.
    pub fn plan_hash(&self, channels: Channels, ctx: crate::context::Context) -> String {
        let mut d = Digest::new();
        d.str("kokten2-plan-v1");
        d.str(self.vocab.content_hash());
        d.str(self.analyzer.grammar_hash());
        d.str(&crate::features::registry_hash());
        d.u64(channels.0 as u64).str(ctx.name());
        let c = &self.config;
        d.u64(c.merge_space as u64).u64(c.split_digits as u64).u64(c.add_bos as u64).u64(c.add_eos as u64);
        d.u64(crate::pretok::MAX_CHUNK_BYTES as u64);
        d.finish_hex()
    }

    /// Derlemi parçalara kodlar.
    pub fn encode_corpus(
        &self,
        records: impl Iterator<Item = Record>,
        input_desc: &str,
        cfg: &CorpusConfig,
        solver: Option<&dyn BatchSolver>,
        mut progress: impl FnMut(&ShardEntry, bool),
    ) -> Result<CorpusReport, KoktenError> {
        let t0 = Instant::now();
        fs::create_dir_all(&cfg.out_dir)?;
        let ctx = cfg.vector.context;
        let plan = self.plan_hash(cfg.channels, ctx);
        let man_path = cfg.out_dir.join("manifest.json");
        let mut man = Manifest {
            format: "kokten2-corpus".into(),
            producer: format!("kokten2 {}", crate::VERSION),
            schema_major: crate::doc::SCHEMA_MAJOR,
            schema_minor: crate::doc::SCHEMA_MINOR,
            plan_hash: plan.clone(),
            vocab_hash: self.vocab.content_hash().into(),
            grammar_hash: self.analyzer.grammar_hash().into(),
            channel_registry_hash: crate::features::registry_hash(),
            channels: cfg.channels.names().iter().map(|s| s.to_string()).collect(),
            context: ctx.name().into(),
            docs_per_shard: cfg.docs_per_shard as u64,
            input: input_desc.into(),
            ..Default::default()
        };
        let mut previous: Vec<ShardEntry> = Vec::new();
        if man_path.exists() {
            let old: Manifest = serde_json::from_slice(&fs::read(&man_path)?).map_err(|e| KoktenError::Schema(e.to_string()))?;
            if !cfg.resume {
                return Err(KoktenError::Config(format!("{} zaten var; devam için --resume, yeniden yazmak için dizini temizleyin", man_path.display())));
            }
            if old.plan_hash != plan {
                return Err(KoktenError::Schema(format!("plan özeti farklı (eski {}, yeni {}); aynı sözlük/kanal/ayarlarla devam edilmeli", old.plan_hash, plan)));
            }
            previous = old.shards;
        }
        let mut report = CorpusReport { out_dir: cfg.out_dir.display().to_string(), ..Default::default() };
        let mut docs: Vec<String> = Vec::with_capacity(cfg.docs_per_shard);
        let mut seq = 0u64;
        let mut shard_id = 0u64;
        let mut records = records.peekable();
        loop {
            docs.clear();
            while docs.len() < cfg.docs_per_shard {
                match records.next() {
                    None => break,
                    Some(Record::Doc(s)) => {
                        man.totals.input_records += 1;
                        if s.is_empty() && !cfg.keep_empty {
                            man.totals.excluded_empty += 1;
                            continue;
                        }
                        docs.push(s);
                    }
                    Some(Record::Bad(_, _)) => {
                        man.totals.input_records += 1;
                        man.totals.quarantined += 1;
                    }
                }
            }
            if docs.is_empty() {
                break;
            }
            let mut ih = Digest::new();
            for d in &docs {
                ih.str(d);
            }
            let input_sha = ih.finish_hex();
            let file = format!("shard-{shard_id:06}.kts");
            let path = cfg.out_dir.join(&file);
            let raw_bytes: u64 = docs.iter().map(|d| d.len() as u64).sum();
            let reuse = previous.iter().find(|e| e.id == shard_id && e.input_sha256 == input_sha).filter(|e| {
                fs::read(&path).map(|b| sha256_hex(&b) == e.sha256).unwrap_or(false)
            });
            let entry = if let Some(e) = reuse {
                report.shards_skipped += 1;
                progress(e, true);
                e.clone()
            } else {
                let refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
                if let Some(sv) = solver {
                    report.solve.push(self.prefill(&refs, sv)?);
                }
                let (data, tokens, words, doc_lens) = self.build_shard(shard_id, &refs, cfg, &plan)?;
                write_atomic(&path, &data)?;
                let sha = sha256_hex(&data);
                if cfg.megatron {
                    // .bin: int32 kimlikler (shard ile aynı sıra)
                    let (hdr, bytes) = read_shard(&path)?;
                    let tid = hdr.columns.iter().find(|c| c.name == "token_id").unwrap();
                    let s = tid.offset as usize;
                    let ids = &bytes[s..s + tid.len as usize * 4];
                    write_atomic(&cfg.out_dir.join(format!("shard-{shard_id:06}.bin")), ids)?;
                    write_atomic(&cfg.out_dir.join(format!("shard-{shard_id:06}.idx")), &megatron_idx(&doc_lens))?;
                }
                report.shards_written += 1;
                let e = ShardEntry {
                    id: shard_id,
                    file: file.clone(),
                    docs: docs.len() as u64,
                    tokens,
                    words,
                    raw_bytes,
                    doc_seq: (seq, seq + docs.len() as u64),
                    input_sha256: input_sha,
                    sha256: sha,
                    megatron: cfg.megatron,
                };
                progress(&e, false);
                e
            };
            man.totals.published_docs += entry.docs;
            man.totals.tokens += entry.tokens;
            man.totals.raw_bytes += entry.raw_bytes;
            seq += entry.docs;
            man.shards.retain(|s| s.id != shard_id);
            man.shards.push(entry);
            write_atomic(&man_path, &serde_json::to_vec_pretty(&man).unwrap())?;
            shard_id += 1;
        }
        man.complete = true;
        write_atomic(&man_path, &serde_json::to_vec_pretty(&man).unwrap())?;
        report.totals = man.totals.clone();
        report.seconds = t0.elapsed().as_secs_f64();
        report.mb_per_s = man.totals.raw_bytes as f64 / 1e6 / report.seconds.max(1e-9);
        report.tokens_per_s = man.totals.tokens as f64 / report.seconds.max(1e-9);
        Ok(report)
    }

    /// Tek bir parçanın sütunlarını üretir.
    fn build_shard(&self, shard_id: u64, docs: &[&str], cfg: &CorpusConfig, plan: &str) -> Result<(Vec<u8>, u64, u64, Vec<u32>), KoktenError> {
        let ch = cfg.channels;
        let needs_vectors = ch.0 & !Channels::IDS != 0;
        let mut cols: Vec<Column> = Vec::new();
        if !needs_vectors {
            let flat = self.encode_batch_flat(docs);
            let lens: Vec<u32> = flat.offsets.windows(2).map(|w| (w[1] - w[0]) as u32).collect();
            let t = flat.ids.len() as u64;
            cols.push(col_u64("doc_offsets", &flat.offsets));
            cols.push(col_u32("token_id", &flat.ids));
            let data = encode_shard(shard_id, docs.len() as u64, t, 0, plan, &cols);
            return Ok((data, t, 0, lens));
        }
        let mut opts = cfg.vector.clone();
        opts.channels = ch;
        let vecs: Vec<crate::doc::DocVectors> = docs.par_iter().map(|d| self.encode_vectors(d, &opts)).collect::<Result<_, _>>()?;
        let mut doc_off = vec![0u64];
        let mut word_off = vec![0u64];
        let mut ids = Vec::new();
        let mut t_start = Vec::new();
        let mut t_end = Vec::new();
        let mut t_kind = Vec::new();
        let mut t_word = Vec::new();
        let mut t_morph_fn = Vec::new();
        let mut w_start = Vec::new();
        let mut w_end = Vec::new();
        let mut w_kind = Vec::new();
        let mut w_avail = Vec::new();
        let mut f_val = Vec::new();
        let mut f_st = Vec::new();
        let mut lens = Vec::with_capacity(docs.len());
        for v in &vecs {
            ids.extend_from_slice(&v.token_id);
            lens.push(v.token_id.len() as u32);
            doc_off.push(ids.len() as u64);
            t_start.extend_from_slice(&v.token_start);
            t_end.extend_from_slice(&v.token_end);
            t_kind.extend_from_slice(&v.token_kind);
            t_word.extend_from_slice(&v.token_word);
            if !v.token_morph.is_empty() {
                t_morph_fn.extend(v.token_morph.iter().map(|&m| if m < 0 { u8::MAX } else { v.morph_id[m as usize] }));
            }
            w_start.extend_from_slice(&v.word_start);
            w_end.extend_from_slice(&v.word_end);
            w_kind.extend_from_slice(&v.word_kind);
            w_avail.extend_from_slice(&v.word_available_at);
            word_off.push(w_start.len() as u64);
            f_val.extend_from_slice(&v.feat_value);
            f_st.extend_from_slice(&v.feat_status);
        }
        let t = ids.len() as u64;
        let w = w_start.len() as u64;
        cols.push(col_u64("doc_offsets", &doc_off));
        cols.push(col_u32("token_id", &ids));
        if ch.has(Channels::OFFSETS) {
            cols.push(col_u32("token_start", &t_start));
            cols.push(col_u32("token_end", &t_end));
        }
        if ch.has(Channels::KINDS) {
            cols.push(col_u8("token_kind", &t_kind));
        }
        if ch.has(Channels::WORDS) {
            cols.push(col_u64("word_offsets", &word_off));
            cols.push(col_i32("token_word", &t_word));
            cols.push(col_u32("word_start", &w_start));
            cols.push(col_u32("word_end", &w_end));
            cols.push(col_u8("word_kind", &w_kind));
        }
        if ch.has(Channels::MORPH) && t_morph_fn.len() == ids.len() {
            cols.push(col_u8("token_morph_fn", &t_morph_fn));
        }
        if ch.has(Channels::CAUSAL) {
            cols.push(col_u32("word_available_at", &w_avail));
        }
        if ch.has(Channels::FEATURES) {
            debug_assert_eq!(f_val.len() as u64, w * NCH as u64);
            cols.push(col_u8("feat_value", &f_val));
            cols.push(col_u8("feat_status", &f_st));
        }
        let _ = col_u16;
        let data = encode_shard(shard_id, docs.len() as u64, t, w, plan, &cols);
        Ok((data, t, w, lens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_roundtrip_and_megatron() {
        let cols = vec![col_u64("doc_offsets", &[0, 2, 5]), col_u32("token_id", &[1, 2, 3, 4, 5]), col_u8("x", &[9, 9, 9])];
        let data = encode_shard(7, 2, 5, 0, "plan", &cols);
        let dir = std::env::temp_dir().join(format!("kokten2-shard-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.kts");
        write_atomic(&p, &data).unwrap();
        let (h, bytes) = read_shard(&p).unwrap();
        assert_eq!(h.shard_id, 7);
        let c = h.columns.iter().find(|c| c.name == "token_id").unwrap();
        assert_eq!(c.offset % 64, 0);
        let s = c.offset as usize;
        assert_eq!(u32::from_le_bytes(bytes[s + 8..s + 12].try_into().unwrap()), 3);
        let idx = megatron_idx(&[2, 3]);
        assert_eq!(&idx[..9], b"MMIDIDX\x00\x00");
        assert_eq!(idx.len(), 9 + 8 + 1 + 8 + 8 + 2 * 4 + 2 * 8 + 3 * 8);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn corpus_resume_is_idempotent() {
        let tok = Tokenizer::new();
        let dir = std::env::temp_dir().join(format!("kokten2-corpus-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let docs: Vec<String> = (0..50).map(|i| format!("Belge {i}: evlerimizden çıktık ve {i}'de döndük.")).collect();
        let mut cfg = CorpusConfig { out_dir: dir.clone(), docs_per_shard: 16, megatron: true, ..Default::default() };
        let r1 = tok.encode_corpus(docs.iter().map(|d| Record::Doc(d.clone())), "test", &cfg, None, |_, _| {}).unwrap();
        assert_eq!(r1.shards_written, 4);
        assert!(tok.encode_corpus(docs.iter().map(|d| Record::Doc(d.clone())), "test", &cfg, None, |_, _| {}).is_err());
        cfg.resume = true;
        let r2 = tok.encode_corpus(docs.iter().map(|d| Record::Doc(d.clone())), "test", &cfg, None, |_, _| {}).unwrap();
        assert_eq!(r2.shards_written, 0);
        assert_eq!(r2.shards_skipped, 4);
        assert_eq!(r1.totals.tokens, r2.totals.tokens);
        // içerik: ilk parçanın kimlikleri tek belge kodlamasıyla aynı
        let (h, bytes) = read_shard(&dir.join("shard-000000.kts")).unwrap();
        let off = h.columns.iter().find(|c| c.name == "doc_offsets").unwrap();
        let tid = h.columns.iter().find(|c| c.name == "token_id").unwrap();
        let o = |i: usize| u64::from_le_bytes(bytes[off.offset as usize + 8 * i..off.offset as usize + 8 * i + 8].try_into().unwrap()) as usize;
        let id = |i: usize| u32::from_le_bytes(bytes[tid.offset as usize + 4 * i..tid.offset as usize + 4 * i + 4].try_into().unwrap());
        let got: Vec<u32> = (o(3)..o(4)).map(id).collect();
        assert_eq!(got, tok.encode_ids(&docs[3]));
        fs::remove_dir_all(&dir).ok();
    }
}
