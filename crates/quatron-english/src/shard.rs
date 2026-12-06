//! KOKTEN2S uyumlu parçalı derlem: yazıcı, okuyucu ve doğrulayıcı.
//!
//! * Fiziksel biçim KoktenV2 ile birebir aynıdır: `KOKTEN2S` | u32 sürüm | u32 başlık uzunluğu |
//!   başlık JSON'u | 64 bayt hizalı küçük endian sütunlar (her sütunun SHA-256'sı başlıkta).
//!   KoktenV2'nin okuyucuları sütunları adla açar; ad alanları `core.*` ve `en.*`.
//! * Kontrol kimlikleri PAD=0, UNK=1, BOS=2, EOS=3 ve 4–15 korunur.
//! * Her parça `*.tmp`ye yazılır, `fsync`, yeniden okunup özeti doğrulanır, sonra atomik olarak
//!   yeniden adlandırılır; manifesto da aynı yolla güncellenir. `resume`: plan ve girdi özeti
//!   tutan parçalar atlanır.
//! * Faz 2 (`CorpusConfig.ext`): Faz 1 sütunları bit bit aynı kalır; ek kanallar `en.ext_*`,
//!   ek birim/olay sütunları `en.xunit_*` / `en.xevent_*` olarak eklenir. Yalnız eğitim için
//!   isteğe bağlı öğretmen (`teacher`) `en.teacher_*` sütunlarını yazar. Varsayılan (ext yok)
//!   derlem, plan özeti ve manifesto Faz 1 ile aynıdır.

use crate::analyze::NU;
use crate::cand::K;
use crate::encoder::{Tokenizer, VectorOptions};
use crate::error::{EnError, Result};
use crate::ext::{ExtOptions, NX};
use crate::hash::{sha256_hex, Digest};
use crate::lexicon::lexicon_hash;
use crate::morph::MORPH_RULES;
use crate::registry::{registry_hash, CHANNELS, NCH};
use crate::scan::SCAN_RULES;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const SHARD_MAGIC: &[u8; 8] = b"KOKTEN2S";
pub const SHARD_VERSION: u32 = 1;
pub const SHARD_FORMAT: &str = "english-shard";
pub const CORPUS_FORMAT: &str = "english-corpus";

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
    /// KoktenV2 uyumu: kapanmış sözcük benzeri birim sayısı.
    pub words: u64,
    pub plan_hash: String,
    pub columns: Vec<ColumnInfo>,
    #[serde(default)]
    pub nch: u32,
    #[serde(default)]
    pub nu: u32,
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
    // sütun özetleri paralel (büyük vektör sütunları)
    let sums: Vec<String> = cols.par_iter().map(|c| sha256_hex(&c.data)).collect();
    for (c, sum) in cols.iter().zip(sums) {
        rel = rel.div_ceil(64) * 64;
        infos.push(ColumnInfo {
            name: c.name.into(),
            dtype: c.dtype.into(),
            offset: rel,
            len: (c.data.len() / c.elem.max(1)) as u64,
            sha256: sum,
        });
        rel += c.data.len() as u64;
    }
    let rel_hdr = ShardHeader {
        format: SHARD_FORMAT.into(),
        shard_id,
        docs,
        tokens,
        words,
        plan_hash: plan_hash.into(),
        columns: infos,
        nch: NCH as u32,
        nu: NU as u32,
    };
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
            return Err(EnError::Schema(format!("{name}: KOKTEN2S parçası değil")));
        }
        let v = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if v != SHARD_VERSION {
            return Err(EnError::Schema(format!("{name}: desteklenmeyen parça sürümü {v}")));
        }
        let hl = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        if 16 + hl > data.len() {
            return Err(EnError::Schema(format!("{name}: başlık kesik")));
        }
        let header: ShardHeader = serde_json::from_slice(&data[16..16 + hl]).map_err(|e| EnError::Schema(format!("{name}: {e}")))?;
        for c in &header.columns {
            let s = c.offset as usize;
            let e = s + c.len as usize * dtype_width(&c.dtype);
            if s % 64 != 0 || e > data.len() || sha256_hex(&data[s..e]) != c.sha256 {
                return Err(EnError::Schema(format!("{name}: '{}' sütunu bozuk", c.name)));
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
    let data = fs::read(path).map_err(|e| EnError::Io(format!("{}: {e}", path.display())))?;
    Shard::parse(data, &path.display().to_string())
}

/// Atomik dosya yazımı: tmp → fsync → yeniden okuma doğrulaması → yeniden adlandırma.
pub fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    write_atomic_hashed(path, data).map(|_| ())
}

/// [`write_atomic`] + içeriğin SHA-256 özeti (manifesto için yeniden hesaplanmaz).
pub fn write_atomic_hashed(path: &Path, data: &[u8]) -> Result<String> {
    let tmp = path.with_extension(format!("{}.tmp", path.extension().and_then(|e| e.to_str()).unwrap_or("")));
    let want = sha256_hex(data);
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    let back = fs::read(&tmp)?;
    if back.len() != data.len() || sha256_hex(&back) != want {
        let _ = fs::remove_file(&tmp);
        return Err(EnError::Io(format!("{}: yazılan içerik doğrulanamadı", tmp.display())));
    }
    fs::rename(&tmp, path)?;
    Ok(want)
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
    /// KoktenV2 alan adı; burada el yapımı sözlük (`en-lex-v1`) özeti.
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
    pub scan_rules: String,
    #[serde(default)]
    pub morph_rules: String,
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
    /// Faz 2 ek kanalları (yoksa derlem Faz 1 ile bit bit aynıdır).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ext: Option<ExtManifest>,
}

/// Faz 2 manifesto eki.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExtManifest {
    pub plan_hash_v2: String,
    pub channel_registry_hash_v2: String,
    /// Ek kanallar (kimlik 11..17); `en.ext_value` sütunu `T × NX`.
    pub channels: Vec<String>,
    pub noise: String,
    pub calib_hash: String,
    pub teacher: bool,
    #[serde(default)]
    pub teacher_rules: String,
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
    /// Faz 2 ek kanalları (yok = Faz 1 derlemi, bit bit aynı).
    pub ext: Option<ExtOptions>,
    /// Yalnız eğitim: belge düzeyi öğretmen sütunları (`ext` gerektirir; yoksa varsayılan açılır).
    pub teacher: bool,
}

impl Default for CorpusConfig {
    fn default() -> Self {
        CorpusConfig {
            out_dir: PathBuf::from("english-derlem"),
            docs_per_shard: 4096,
            vectors: true,
            opts: VectorOptions { bos: false, eos: true },
            resume: false,
            text_field: "text".into(),
            keep_empty: false,
            ext: None,
            teacher: false,
        }
    }
}

/// Girdi kaydı: belge ya da karantina (satır, neden).
pub enum Record {
    Doc(Vec<u8>),
    Bad(u64, String),
}

/// JSONL (`{"text": ...}`) ya da metin dosyası dizini (`.txt`, `.md`).
pub fn read_records(input: &Path, text_field: &str) -> Result<Box<dyn Iterator<Item = Record>>> {
    if input.is_dir() {
        let mut files = Vec::new();
        let mut stack = vec![input.to_path_buf()];
        while let Some(d) = stack.pop() {
            let mut ents: Vec<_> = fs::read_dir(&d)?.filter_map(|e| e.ok()).collect();
            ents.sort_by_key(|e| e.file_name());
            for e in ents {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if matches!(p.extension().and_then(|x| x.to_str()), Some("txt" | "md" | "text")) {
                    files.push(p);
                }
            }
        }
        files.sort();
        return Ok(Box::new(files.into_iter().enumerate().map(|(i, f)| match fs::read(&f) {
            Ok(b) => Record::Doc(b),
            Err(e) => Record::Bad(i as u64 + 1, format!("{}: {e}", f.display())),
        })));
    }
    let f = fs::File::open(input).map_err(|e| EnError::Io(format!("{}: {e}", input.display())))?;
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
        match v.get(&field).and_then(|x| x.as_str()) {
            Some(text) => Some(Record::Doc(text.as_bytes().to_vec())),
            None => Some(Record::Bad(lineno, format!("'{field}' alanı yok"))),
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
}

pub fn channel_names() -> Vec<String> {
    CHANNELS.iter().map(|c| c.name.to_string()).collect()
}

type ExtDoc = (Vec<u8>, Vec<u8>, crate::ext::ExtOut, Option<crate::teacher::TeacherOut>);

/// Belge dizisini parça sütunlarına çevirir.
fn build_shard(
    tok: &Tokenizer,
    docs: &[Vec<u8>],
    vectors: bool,
    opts: VectorOptions,
    ext: Option<ExtOptions>,
    teacher: bool,
) -> (Vec<Column>, u64, u64, u64) {
    let pairs: Vec<(crate::encoder::Vectors, Option<ExtDoc>)> = docs
        .par_iter()
        .map(|d| {
            if let (true, Some(x)) = (vectors, ext) {
                let v = tok.encode_vectors_ext(d, opts, x);
                let t = teacher.then(|| crate::teacher::teach(&v, None, &mut crate::teacher::TeacherStats::default()));
                (v.base, Some((v.value, v.status, v.ext, t)))
            } else if vectors {
                (tok.encode_vectors(d, opts), None)
            } else {
                let mut ids = Vec::new();
                if opts.bos {
                    ids.push(crate::vocab::BOS);
                }
                ids.extend(tok.encode_ids(d));
                if opts.eos {
                    ids.push(crate::vocab::EOS);
                }
                (crate::encoder::Vectors { ids, ..Default::default() }, None)
            }
        })
        .collect();
    let (ones, exts): (Vec<crate::encoder::Vectors>, Vec<Option<ExtDoc>>) = pairs.into_iter().unzip();
    let mut doc_off = vec![0u64];
    let mut ids = Vec::new();
    let (mut ts, mut te, mut cv, mut cs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut unit_off = vec![0u64];
    let (mut us, mut ue, mut uk, mut uv, mut ust, mut ul, mut uc, mut ud, mut ua) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ev_off = vec![0u64];
    let (mut ea, mut evp, mut est, mut eu) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut raw = 0u64;
    let mut words = 0u64;
    for (o, d) in ones.iter().zip(docs) {
        ids.extend_from_slice(&o.ids);
        doc_off.push(ids.len() as u64);
        raw += d.len() as u64;
        if vectors {
            ts.extend(o.start.iter().map(|&x| x as u32));
            te.extend(o.end.iter().map(|&x| x as u32));
            cv.extend_from_slice(&o.value);
            cs.extend_from_slice(&o.status);
            for x in &o.obs.units {
                us.push(x.start as u32);
                ue.push(x.end as u32);
                uk.push(x.kind);
                uv.extend_from_slice(&x.val);
                ust.extend_from_slice(&x.st);
                ul.push(x.lemma);
                uc.push(x.cut);
                ud.push(x.deriv);
                ua.push(x.available_at);
                if x.kind <= crate::scan::PieceKind::Neg as u8 {
                    words += 1;
                }
            }
            unit_off.push(us.len() as u64);
            for e in &o.obs.events {
                ea.push(e.at);
                evp.push(e.vp);
                est.push(e.status);
                eu.push(e.unit);
            }
            ev_off.push(ea.len() as u64);
        }
    }
    let dbytes: Vec<u64> = docs.iter().map(|d| d.len() as u64).collect();
    let mut cols = vec![col_u64("core.doc_offsets", &doc_off), col_u32("core.token_id", &ids), col_u64("core.doc_bytes", &dbytes)];
    if vectors {
        cols.extend([
            col_u32("core.token_start", &ts),
            col_u32("core.token_end", &te),
            col_u8("en.chan_value", &cv),
            col_u8("en.chan_status", &cs),
            col_u64("en.unit_offsets", &unit_off),
            col_u32("en.unit_start", &us),
            col_u32("en.unit_end", &ue),
            col_u8("en.unit_kind", &uk),
            col_u8("en.unit_value", &uv),
            col_u8("en.unit_status", &ust),
            col_u32("en.unit_lemma", &ul),
            col_u8("en.unit_cut", &uc),
            col_u8("en.unit_deriv", &ud),
            col_u32("en.unit_available_at", &ua),
            col_u64("en.event_offsets", &ev_off),
            col_u32("en.event_at", &ea),
            col_u8("en.event_vp", &evp),
            col_u8("en.event_status", &est),
            col_u32("en.event_unit", &eu),
        ]);
    }
    if vectors && ext.is_some() {
        cols.extend(ext_columns(&exts, teacher));
    }
    (cols, ids.len() as u64, words, raw)
}

/// Faz 2 sütunları (Faz 1 sütunlarından sonra; Faz 1 okuyucuları bunları yok sayar).
fn ext_columns(exts: &[Option<ExtDoc>], teacher: bool) -> Vec<Column> {
    let (mut xv, mut xs) = (Vec::new(), Vec::new());
    let (mut uval, mut ust, mut ucn, mut ucp, mut ucf, mut ucw, mut ucr, mut uctx, mut uhead) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ev_off = vec![0u64];
    let (mut ea, mut ek, mut el, mut eu, mut eb, mut es) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut tp, mut tr, mut td, mut th, mut tc) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (value, status, xo, t) in exts.iter().flatten() {
        xv.extend_from_slice(value);
        xs.extend_from_slice(status);
        for u in &xo.units {
            uval.extend_from_slice(&u.val);
            ust.extend_from_slice(&u.st);
            ucn.push(u.cand.n);
            for j in 0..K {
                ucp.push(u.cand.c[j].pos);
                ucf.push(u.cand.c[j].vf);
                ucw.push(u.cand.w[j] as u32);
            }
            ucr.push(u.cand.pruned as u32 | (u.cand.source as u32) << 16 | (u.cand.bucket as u32) << 24);
            uctx.push(u.ctx);
            uhead.push(u.head as u32);
        }
        for e in &xo.events {
            ea.push(e.at);
            ek.push(e.kind);
            el.push(e.label);
            eu.push(e.unit);
            eb.push(e.back);
            es.push(e.status);
        }
        ev_off.push(ea.len() as u64);
        if let Some(t) = t {
            tp.extend_from_slice(&t.pos);
            tr.extend_from_slice(&t.reading);
            td.extend_from_slice(&t.dep);
            th.extend_from_slice(&t.head);
            tc.extend_from_slice(&t.clause);
        }
    }
    let mut cols = vec![
        col_u8("en.ext_value", &xv),
        col_u8("en.ext_status", &xs),
        col_u8("en.xunit_value", &uval),
        col_u8("en.xunit_status", &ust),
        col_u8("en.xunit_cand_n", &ucn),
        col_u8("en.xunit_cand_pos", &ucp),
        col_u8("en.xunit_cand_vf", &ucf),
        col_u32("en.xunit_cand_w", &ucw),
        col_u32("en.xunit_cand_meta", &ucr),
        col_u8("en.xunit_ctx", &uctx),
        col_u32("en.xunit_head", &uhead),
        col_u64("en.xevent_offsets", &ev_off),
        col_u32("en.xevent_at", &ea),
        col_u8("en.xevent_kind", &ek),
        col_u8("en.xevent_label", &el),
        col_u32("en.xevent_unit", &eu),
        col_u32("en.xevent_back", &eb),
        col_u8("en.xevent_status", &es),
    ];
    if teacher {
        cols.extend([
            col_u8("en.teacher_pos", &tp),
            col_u8("en.teacher_reading", &tr),
            col_u8("en.teacher_dep", &td),
            col_u32("en.teacher_head", &th),
            col_u8("en.teacher_clause", &tc),
        ]);
    }
    cols
}

fn input_digest(docs: &[Vec<u8>]) -> String {
    let mut d = Digest::new();
    d.str("english-input-v1");
    for x in docs {
        d.bytes(x);
    }
    d.finish_hex()
}

type Inflight<'s> = Option<(std::thread::ScopedJoinHandle<'s, Result<String>>, ShardEntry)>;

/// Yazımı doğrulanmış parçayı manifestoya ekler ve manifestoyu atomik yazar.
fn publish(man: &mut Manifest, man_path: &Path, entry: ShardEntry) -> Result<()> {
    man.totals.published_docs += entry.docs;
    man.totals.tokens += entry.tokens;
    man.totals.raw_bytes += entry.raw_bytes;
    man.shards.push(entry);
    write_atomic(man_path, serde_json::to_string_pretty(&*man).unwrap().as_bytes())
}

/// Uçuştaki yazımı bekler; başarılıysa özetiyle yayımlar.
fn settle(inflight: &mut Inflight<'_>, man: &mut Manifest, man_path: &Path) -> Result<()> {
    if let Some((h, mut e)) = inflight.take() {
        e.sha256 = h.join().map_err(|_| EnError::Io("parça yazıcı iş parçacığı çöktü".into()))??;
        publish(man, man_path, e)?;
    }
    Ok(())
}

/// Derlemi parçalara kodlar.
pub fn encode_corpus(tok: &Tokenizer, cfg: &CorpusConfig, input: &Path) -> Result<CorpusReport> {
    let t0 = Instant::now();
    fs::create_dir_all(&cfg.out_dir)?;
    let man_path = cfg.out_dir.join("manifest.json");
    let ext = if cfg.teacher { Some(cfg.ext.unwrap_or_default()) } else { cfg.ext };
    if ext.is_some() && !cfg.vectors {
        return Err(EnError::Config(
            "Faz 2 ek kanalları (--ext/--teacher) kanal vektörleri gerektirir (--ids-only ile birlikte olmaz)".into(),
        ));
    }
    let plan = {
        let mut d = Digest::new();
        d.str(&tok.plan_hash()).u64(cfg.vectors as u64).u64(cfg.opts.bos as u64).u64(cfg.opts.eos as u64).u64(cfg.docs_per_shard as u64);
        if let Some(x) = ext {
            // Faz 2: plan özeti ek kanal planını ve öğretmeni içerir (Faz 1 derlemi etkilenmez)
            d.str(&tok.plan_hash_v2(x)).u64(cfg.teacher as u64);
            if cfg.teacher {
                d.str(crate::teacher::TEACHER_RULES);
            }
        }
        d.finish_hex()
    };
    let old: Option<Manifest> = if cfg.resume && man_path.exists() {
        let m: Manifest = serde_json::from_str(&fs::read_to_string(&man_path)?)?;
        if m.plan_hash != plan {
            return Err(EnError::Config("resume: plan özeti farklı (sözlük/kural/ayar değişmiş)".into()));
        }
        Some(m)
    } else {
        None
    };
    let mut man = Manifest {
        format: CORPUS_FORMAT.into(),
        producer: format!("english-tokenizer {}", crate::VERSION),
        schema_major: 1,
        schema_minor: 0,
        plan_hash: plan.clone(),
        vocab_hash: tok.vocab().hash().into(),
        grammar_hash: lexicon_hash().into(),
        channel_registry_hash: registry_hash(),
        channels: if cfg.vectors { channel_names() } else { vec![] },
        context: "english".into(),
        docs_per_shard: cfg.docs_per_shard as u64,
        input: input.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        shards: vec![],
        totals: Totals::default(),
        complete: false,
        scan_rules: SCAN_RULES.into(),
        morph_rules: MORPH_RULES.into(),
        profile: tok.vocab().profile().as_str().into(),
        vectors: cfg.vectors,
        bos: cfg.opts.bos,
        eos: cfg.opts.eos,
        vocab_size: tok.vocab().len() as u64,
        ext: ext.map(|x| ExtManifest {
            plan_hash_v2: tok.plan_hash_v2(x),
            channel_registry_hash_v2: crate::ext::registry_hash_v2(),
            channels: crate::ext::EXT_CHANNELS.iter().map(|c| c.name.to_string()).collect(),
            noise: x.noise.as_str().into(),
            calib_hash: crate::cand::calib_hash(),
            teacher: cfg.teacher,
            teacher_rules: if cfg.teacher { crate::teacher::TEACHER_RULES.into() } else { String::new() },
        }),
    };
    let mut rep = CorpusReport::default();
    let mut recs = read_records(input, &cfg.text_field)?;
    let mut seq = 0u64;
    let mut shard_id = 0u64;
    // Yazma (fsync + geri okuma doğrulaması) bir sonraki parçanın üretimiyle örtüşür; manifesto
    // yalnız yazımı doğrulanmış parçaları, sırayla listeler (çökme sonrası devam güvenli kalır).
    std::thread::scope(|sc| -> Result<()> {
        let mut inflight: Inflight<'_> = None;
        loop {
            let mut batch: Vec<Vec<u8>> = Vec::with_capacity(cfg.docs_per_shard);
            for r in recs.by_ref() {
                man.totals.input_records += 1;
                match r {
                    Record::Doc(d) => {
                        if d.is_empty() && !cfg.keep_empty {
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
            let reuse = old
                .as_ref()
                .and_then(|m| m.shards.iter().find(|e| e.id == shard_id && e.input_sha256 == in_sha))
                .filter(|e| fs::read(&path).map(|b| sha256_hex(&b) == e.sha256).unwrap_or(false));
            if let Some(e) = reuse {
                settle(&mut inflight, &mut man, &man_path)?;
                rep.shards_skipped += 1;
                seq += e.docs;
                publish(&mut man, &man_path, e.clone())?;
            } else {
                let (cols, tokens, words, raw) = build_shard(tok, &batch, cfg.vectors, cfg.opts, ext, cfg.teacher);
                let bytes = encode_shard(shard_id, batch.len() as u64, tokens, words, &plan, &cols);
                drop(cols);
                settle(&mut inflight, &mut man, &man_path)?;
                rep.shards_written += 1;
                let entry = ShardEntry {
                    id: shard_id,
                    file,
                    docs: batch.len() as u64,
                    tokens,
                    words,
                    raw_bytes: raw,
                    doc_seq: (seq, seq + batch.len() as u64),
                    input_sha256: in_sha,
                    sha256: String::new(),
                    megatron: false,
                };
                seq += entry.docs;
                inflight = Some((sc.spawn(move || write_atomic_hashed(&path, &bytes)), entry));
            }
            shard_id += 1;
        }
        settle(&mut inflight, &mut man, &man_path)
    })?;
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
    pub events: u64,
    pub replayed: bool,
    pub errors: Vec<String>,
}

pub fn read_manifest(dir: &Path) -> Result<Manifest> {
    let p = dir.join("manifest.json");
    let s = fs::read_to_string(&p).map_err(|e| EnError::Io(format!("{}: {e}", p.display())))?;
    Ok(serde_json::from_str(&s)?)
}

/// Derlemi doğrular: özetler, sayılar, ofsetler, nedensellik (`unit_end ≤ token_end[available_at]`,
/// olay zamanı ≥ baş birimin zamanı) ve `replay` ile kanalların kimliklerden bit bit yeniden üretimi.
pub fn verify_corpus(dir: &Path, tok: Option<&Tokenizer>, replay: bool) -> Result<VerifyReport> {
    let man = read_manifest(dir)?;
    let mut r = VerifyReport::default();
    if man.format != CORPUS_FORMAT {
        r.errors.push(format!("manifesto biçimi '{}'", man.format));
    }
    if !man.complete {
        r.errors.push("manifesto tamamlanmamış (yarım iş)".into());
    }
    if let Some(t) = tok {
        if t.vocab().hash() != man.vocab_hash {
            r.errors.push("sözlük özeti manifestoyla uyuşmuyor".into());
        }
    }
    let can_replay = replay && tok.map(|t| t.vocab().hash() == man.vocab_hash).unwrap_or(false) && man.vectors;
    let mut totals = (0u64, 0u64, 0u64, 0u64);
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
        let off = sh.u64s("core.doc_offsets").unwrap_or_default();
        let ids = sh.u32s("core.token_id").unwrap_or_default();
        if off.len() as u64 != h.docs + 1
            || off.first() != Some(&0)
            || off.last() != Some(&(ids.len() as u64))
            || off.windows(2).any(|w| w[0] > w[1])
        {
            bad("core.doc_offsets tutarsız".into());
        }
        if man.vocab_size > 0 && ids.iter().any(|&i| i as u64 >= man.vocab_size) {
            bad("sözlük dışı kimlik".into());
        }
        if man.vectors {
            let nch = h.nch as usize;
            let nu = h.nu as usize;
            let cv = sh.u8s("en.chan_value").unwrap_or_default();
            let cs = sh.u8s("en.chan_status").unwrap_or_default();
            if nch != NCH || nu != NU || cv.len() != ids.len() * nch || cs.len() != ids.len() * nch {
                bad("kanal sütunları T×NCH değil".into());
            }
            if cs.iter().any(|&s| s > 4) {
                bad("durum kodu 0..4 dışında".into());
            }
            let tend = sh.u32s("core.token_end").unwrap_or_default();
            let uo = sh.u64s("en.unit_offsets").unwrap_or_default();
            let ue = sh.u32s("en.unit_end").unwrap_or_default();
            let us = sh.u32s("en.unit_start").unwrap_or_default();
            let ua = sh.u32s("en.unit_available_at").unwrap_or_default();
            let ust = sh.u8s("en.unit_status").unwrap_or_default();
            let eo = sh.u64s("en.event_offsets").unwrap_or_default();
            let eat = sh.u32s("en.event_at").unwrap_or_default();
            let eun = sh.u32s("en.event_unit").unwrap_or_default();
            if ust.iter().any(|&s| s > 4) || ust.len() != ue.len() * NU {
                bad("birim durum sütunu tutarsız".into());
            }
            if uo.len() != off.len()
                || uo.last() != Some(&(ue.len() as u64))
                || eo.len() != off.len()
                || eo.last() != Some(&(eat.len() as u64))
            {
                bad("en.unit_offsets/en.event_offsets tutarsız".into());
            } else {
                for d in 0..h.docs as usize {
                    let (t0, t1) = (off[d] as usize, off[d + 1] as usize);
                    let n = (t1 - t0) as u32;
                    let base_unit = uo[d] as usize;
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
                    let nunits = uo[d + 1] as usize - base_unit;
                    for k in eo[d] as usize..eo[d + 1] as usize {
                        let ui = eun[k] as usize;
                        if eat[k] > n || ui >= nunits || ua[base_unit + ui] > eat[k] {
                            bad(format!("belge {d}: olay {k} baş biriminden önce (nedensel sızıntı)"));
                            break;
                        }
                    }
                }
            }
            if can_replay {
                let t = tok.unwrap();
                let uv = sh.u8s("en.unit_value").unwrap_or_default();
                let mismatch = (0..h.docs as usize).into_par_iter().find_first(|&d| {
                    let (t0, t1) = (off[d] as usize, off[d + 1] as usize);
                    let (v, s, o) = t.observe_ids(&ids[t0..t1], true);
                    let (u0, u1) = (uo[d] as usize, uo[d + 1] as usize);
                    v != cv[t0 * NCH..t1 * NCH]
                        || s != cs[t0 * NCH..t1 * NCH]
                        || o.units.len() != u1 - u0
                        || o.units
                            .iter()
                            .zip(u0..)
                            .any(|(x, i)| x.available_at != ua[i] || x.end as u32 != ue[i] || x.val[..] != uv[i * NU..(i + 1) * NU])
                        || o.events.len() != (eo[d + 1] - eo[d]) as usize
                });
                if let Some(d) = mismatch {
                    bad(format!("belge {d}: replay kanalları kayıtla bit bit aynı değil"));
                }
            }
            if let Some(xm) = &man.ext {
                verify_ext(&sh, xm, &off, &uo, &ua, &ids, if can_replay { tok } else { None }, &mut bad);
            }
            totals.2 += ue.len() as u64;
            totals.3 += eat.len() as u64;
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
    r.events = totals.3;
    r.replayed = can_replay;
    r.ok = r.errors.is_empty();
    Ok(r)
}

/// Faz 2 sütunlarının doğrulaması: boyutlar, durum kodları, birim hizası, olay nedenselliği ve
/// (`tok` verilirse) ek kanalların kimliklerden bit bit yeniden üretimi.
#[allow(clippy::too_many_arguments)]
fn verify_ext(
    sh: &Shard,
    xm: &ExtManifest,
    off: &[u64],
    uo: &[u64],
    ua: &[u32],
    ids: &[u32],
    tok: Option<&Tokenizer>,
    bad: &mut dyn FnMut(String),
) {
    let xv = sh.u8s("en.ext_value").unwrap_or_default();
    let xs = sh.u8s("en.ext_status").unwrap_or_default();
    let uval = sh.u8s("en.xunit_value").unwrap_or_default();
    let ust = sh.u8s("en.xunit_status").unwrap_or_default();
    let ucn = sh.u8s("en.xunit_cand_n").unwrap_or_default();
    let ucw = sh.u32s("en.xunit_cand_w").unwrap_or_default();
    let ucm = sh.u32s("en.xunit_cand_meta").unwrap_or_default();
    let eo = sh.u64s("en.xevent_offsets").unwrap_or_default();
    let eat = sh.u32s("en.xevent_at").unwrap_or_default();
    let eu = sh.u32s("en.xevent_unit").unwrap_or_default();
    let eb = sh.u32s("en.xevent_back").unwrap_or_default();
    let nunit = ua.len();
    if xv.len() != ids.len() * NX || xs.len() != ids.len() * NX {
        bad("en.ext_value/en.ext_status T×NX değil".into());
        return;
    }
    if xs.iter().chain(ust).any(|&s| s > 4) {
        bad("ek durum kodu 0..4 dışında".into());
    }
    if uval.len() != nunit * NX || ust.len() != nunit * NX || ucn.len() != nunit || ucw.len() != nunit * K || ucm.len() != nunit {
        bad("en.xunit_* sütunları Faz 1 birimleriyle hizalı değil".into());
        return;
    }
    // bilgi-kuramsal kütle korunumu (kayıtlı demetlerde)
    for u in 0..nunit {
        let applicable = ucm[u] >> 16 & 0xFF != 0 || ucn[u] > 0 || ucm[u] & 0xFFFF != 0;
        let mass: u32 = ucw[u * K..(u + 1) * K].iter().sum::<u32>() + (ucm[u] & 0xFFFF);
        if applicable && mass != crate::cand::SCALE {
            bad(format!("birim {u}: aday kütlesi {mass} ≠ {}", crate::cand::SCALE));
            break;
        }
    }
    if eo.len() != off.len() || eo.last() != Some(&(eat.len() as u64)) || eu.len() != eat.len() || eb.len() != eat.len() {
        bad("en.xevent_offsets tutarsız".into());
        return;
    }
    for d in 0..off.len() - 1 {
        let n = (off[d + 1] - off[d]) as u32;
        let nunits = (uo[d + 1] - uo[d]) as u32;
        for k in eo[d] as usize..eo[d + 1] as usize {
            // olay yalnız kanıt birimine ve geçmiş birimlere bakar; zamanı belge içindedir
            if eat[k] > n || eu[k] > nunits || eb[k] > eu[k] + 1 {
                bad(format!("belge {d}: ek olay {k} nedensel sınır dışında"));
                break;
            }
        }
    }
    if xm.teacher {
        let tp = sh.u8s("en.teacher_pos").map(|x| x.len()).unwrap_or(usize::MAX);
        let th = sh.u32s("en.teacher_head").map(|x| x.len()).unwrap_or(usize::MAX);
        if tp != nunit || th != nunit {
            bad("en.teacher_* sütunları birimlerle hizalı değil".into());
        }
    }
    if let Some(t) = tok {
        let noise = crate::ext::NoiseMode::parse(&xm.noise).unwrap_or_default();
        let opts = ExtOptions { noise };
        let mismatch = (0..off.len() - 1).into_par_iter().find_first(|&d| {
            let (t0, t1) = (off[d] as usize, off[d + 1] as usize);
            let (_, _, _, v2, s2, xo) = t.observe_ids_ext(&ids[t0..t1], true, opts);
            let (u0, u1) = (uo[d] as usize, uo[d + 1] as usize);
            v2 != xv[t0 * NX..t1 * NX]
                || s2 != xs[t0 * NX..t1 * NX]
                || xo.units.len() != u1 - u0
                || xo.units.iter().zip(u0..).any(|(x, i)| x.val[..] != uval[i * NX..(i + 1) * NX] || x.cand.n != ucn[i])
                || xo.events.len() != (eo[d + 1] - eo[d]) as usize
        });
        if let Some(d) = mismatch {
            bad(format!("belge {d}: Faz 2 replay kanalları kayıtla bit bit aynı değil"));
        }
    }
}
