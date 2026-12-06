//! İçerik adresli kimlik önbelleği ve revizyonlar arası yeniden kullanım (`codex-cache-v1`).
//!
//! * **Anahtar** = SHA-256(profil ‖ plan özeti ‖ dil ‖ dil durumu ‖ içerik SHA-256). Plan özeti
//!   sözlük/merge hash'ini, dil paketlerini, kanal kaydını, lexer kurallarını, bölümleme profilini
//!   ve yapılandırmayı kapsar ([`Tokenizer::plan_hash`]). Aynı baytlı dosya başka dil/lehçeyle
//!   açılırsa (ör. uzantı değişimi) anahtar değişir; yalnız ad değişimi anahtarı değiştirmez.
//! * **Kayıt** `<kök>/<hex[..2]>/<hex>.ids`: sihirli sayı, anahtar, kimlik sayısı, metin uzunluğu,
//!   kimliklerin SHA-256'sı ve kimlikler (LE `u32`). Okunan her kayıt doğrulanır; bozuk/kesik kayıt
//!   yok sayılır (`corrupt`) ve yeniden hesaplanıp onarılır.
//! * **Revizyon yeniden kullanımı:** büyük dosyalar (`snapshot_min_bytes`) için `<hex>.cks.json`
//!   yan dosyası artımlı düzenleme checkpoint'lerini tutar. Yeni revizyon önceki revizyonun
//!   kaydından **tek düzenleme** (ortak önek/sonek dışındaki aralık) olarak güncellenir; sonuç
//!   [`IncrementalDoc`] sözleşmesiyle soğuk kodlamayla bit düzeyinde aynıdır.
//! * **Yayım:** geçici dosyaya tam yazılıp yeniden adlandırılır (atomik görünürlük). Hazır ve
//!   geçerli bir kayıt varsa yeniden yazılmaz: eşzamanlı işçilerden ilk tamamlanan yayımlanır
//!   (içerik zaten aynıdır). Kesik yazım görünür kaydı bozamaz.

use crate::edit::IncrementalDoc;
use crate::encoder::{Doc, Tokenizer};
use crate::hash::{hex, Digest};
use crate::lang::Lang;
use crate::registry::Status;
use serde::Serialize;
use sha2::{Digest as _, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const CACHE_PROFILE: &str = "codex-cache-v1";
const MAGIC: &[u8; 8] = b"CDXIDS01";
const HEADER: usize = 8 + 32 + 8 + 8 + 32;

/// Önbellek anahtarı.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey(pub [u8; 32]);

impl CacheKey {
    pub fn new(plan: &str, lang: Lang, lang_st: Status, bytes: &[u8]) -> CacheKey {
        let content: [u8; 32] = Sha256::digest(bytes).into();
        let mut d = Digest::new();
        d.str(CACHE_PROFILE).str(plan).str(lang.name()).u64(lang_st as u64).bytes(&content);
        CacheKey(d.finish())
    }
    pub fn hex(&self) -> String {
        hex(&self.0)
    }
}

/// Yeniden kullanım türü.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Reuse {
    /// Tam dosya isabeti (hiç tarama yok).
    Hit,
    /// Önceki revizyondan tek düzenleme; yalnız `rescanned` bayt yeniden tarandı.
    Revision { rescanned: u64 },
    /// Soğuk kodlama.
    Miss,
}

/// Önbellek ölçüleri.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CacheStats {
    pub hits: u64,
    pub revision_reuse: u64,
    pub misses: u64,
    /// Doğrulamadan geçemeyen (bozuk/kesik/yanlış anahtar) kayıt.
    pub corrupt: u64,
    pub bytes_total: u64,
    /// Gerçekten taranmadan atlanan bayt.
    pub bytes_skipped: u64,
    /// Gerçekten (yeniden) taranan bayt.
    pub bytes_scanned: u64,
    /// Diske yazılan bayt (kimlik kayıtları + yan dosyalar).
    pub bytes_written: u64,
    pub files_written: u64,
}

/// İçerik adresli kimlik önbelleği.
pub struct IdCache {
    root: PathBuf,
    plan: String,
    /// Bu boyuttan büyük dosyalar için checkpoint yan dosyası yazılır.
    pub snapshot_min_bytes: usize,
    /// Yan dosyadaki checkpoint aralığı.
    pub snapshot_every: usize,
    stats: CacheStats,
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn atomic_write(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().expect("kayıt dizini");
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        ".{}.tmp-{}-{}",
        path.file_name().unwrap().to_string_lossy(),
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.flush()?;
    }
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            // Windows: hedef başka işçide açıksa yeniden adlandırma reddedilebilir; hedef geçerli
            // bir kayıtsa yayım zaten yapılmıştır.
            if path.exists() {
                Ok(())
            } else {
                Err(e)
            }
        }
    }
}

impl IdCache {
    pub fn open(root: impl AsRef<Path>, tok: &Tokenizer) -> std::io::Result<IdCache> {
        let root = root.as_ref().to_path_buf();
        std::fs::create_dir_all(&root)?;
        Ok(IdCache { root, plan: tok.plan_hash(), snapshot_min_bytes: 256 << 10, snapshot_every: 16 << 10, stats: CacheStats::default() })
    }

    pub fn plan(&self) -> &str {
        &self.plan
    }
    pub fn stats(&self) -> &CacheStats {
        &self.stats
    }
    pub fn key(&self, lang: Lang, lang_st: Status, bytes: &[u8]) -> CacheKey {
        CacheKey::new(&self.plan, lang, lang_st, bytes)
    }
    fn path(&self, key: &CacheKey, ext: &str) -> PathBuf {
        let h = key.hex();
        self.root.join(&h[..2]).join(format!("{h}.{ext}"))
    }

    fn decode_entry(key: &CacheKey, data: &[u8]) -> Option<(Vec<u32>, u64)> {
        if data.len() < HEADER || &data[..8] != MAGIC || data[8..40] != key.0 {
            return None;
        }
        let n = u64::from_le_bytes(data[40..48].try_into().ok()?) as usize;
        let text_len = u64::from_le_bytes(data[48..56].try_into().ok()?);
        if data.len() != HEADER + 4 * n {
            return None;
        }
        let body = &data[HEADER..];
        let sum: [u8; 32] = Sha256::digest(body).into();
        if sum[..] != data[56..88] {
            return None;
        }
        Some((body.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), text_len))
    }

    /// Doğrulanmış kayıt (yoksa ya da geçersizse `None`; geçersiz kayıt `corrupt` sayılır).
    pub fn get(&mut self, key: &CacheKey) -> Option<Vec<u32>> {
        let data = std::fs::read(self.path(key, "ids")).ok()?;
        match Self::decode_entry(key, &data) {
            Some((ids, _)) => Some(ids),
            None => {
                self.stats.corrupt += 1;
                None
            }
        }
    }

    /// Kaydı yayımlar; geçerli bir kayıt zaten varsa yazmaz (`false`).
    pub fn put(&mut self, key: &CacheKey, ids: &[u32], text_len: u64) -> std::io::Result<bool> {
        let path = self.path(key, "ids");
        if let Ok(old) = std::fs::read(&path) {
            if Self::decode_entry(key, &old).is_some() {
                return Ok(false);
            }
        }
        let mut data = Vec::with_capacity(HEADER + 4 * ids.len());
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&key.0);
        data.extend_from_slice(&(ids.len() as u64).to_le_bytes());
        data.extend_from_slice(&text_len.to_le_bytes());
        data.extend_from_slice(&[0u8; 32]);
        for id in ids {
            data.extend_from_slice(&id.to_le_bytes());
        }
        let sum: [u8; 32] = Sha256::digest(&data[HEADER..]).into();
        data[56..88].copy_from_slice(&sum);
        atomic_write(&path, &data)?;
        self.stats.bytes_written += data.len() as u64;
        self.stats.files_written += 1;
        Ok(true)
    }

    fn put_snapshot(&mut self, key: &CacheKey, snap: &[u8]) -> std::io::Result<()> {
        atomic_write(&self.path(key, "cks.json"), snap)?;
        self.stats.bytes_written += snap.len() as u64;
        self.stats.files_written += 1;
        Ok(())
    }

    fn store(&mut self, key: &CacheKey, d: Option<&IncrementalDoc>, ids: &[u32], text_len: u64) {
        // önbellek yazımı başarısız olsa da sonuç doğrudur; yalnız yeniden kullanım kaybolur
        let _ = self.put(key, ids, text_len);
        if let Some(d) = d {
            let _ = self.put_snapshot(key, &d.snapshot());
        }
    }

    /// Belgeyi önbellekle kodlar. `prev`: aynı yolun önceki revizyonunun baytları (varsa).
    /// Sonuç her durumda soğuk kodlamayla bit düzeyinde aynıdır.
    pub fn encode(&mut self, tok: &Tokenizer, doc: Doc<'_>, prev: Option<&[u8]>) -> (Vec<u32>, Reuse) {
        debug_assert_eq!(tok.plan_hash(), self.plan, "önbellek başka bir plan için açılmış");
        let n = doc.bytes.len() as u64;
        self.stats.bytes_total += n;
        let key = self.key(doc.lang, doc.lang_st, doc.bytes);
        if let Some(ids) = self.get(&key) {
            self.stats.hits += 1;
            self.stats.bytes_skipped += n;
            return (ids, Reuse::Hit);
        }
        if let Some(prev) = prev.filter(|p| p.len() >= self.snapshot_min_bytes / 2 && *p != doc.bytes) {
            let pkey = self.key(doc.lang, doc.lang_st, prev);
            let snap = std::fs::read(self.path(&pkey, "cks.json")).ok();
            if let (Some(snap), Some(pids)) = (snap, self.get(&pkey)) {
                if let Ok(mut d) = IncrementalDoc::from_parts(tok, prev.to_vec(), pids, &snap) {
                    if d.lang() == doc.lang && d.lang_st() == doc.lang_st {
                        let new = doc.bytes;
                        let p = prev.iter().zip(new).take_while(|(a, b)| a == b).count();
                        let room = prev.len().min(new.len()) - p;
                        let s = prev.iter().rev().zip(new.iter().rev()).take(room).take_while(|(a, b)| a == b).count();
                        let st = d.edit(p, prev.len() - s, &new[p..new.len() - s]);
                        debug_assert_eq!(d.text(), new);
                        self.stats.revision_reuse += 1;
                        self.stats.bytes_scanned += st.rescanned_bytes;
                        self.stats.bytes_skipped += n.saturating_sub(st.rescanned_bytes);
                        let ids = d.ids().to_vec();
                        self.store(&key, Some(&d), &ids, n);
                        return (ids, Reuse::Revision { rescanned: st.rescanned_bytes });
                    }
                }
            }
        }
        self.stats.misses += 1;
        self.stats.bytes_scanned += n;
        if doc.bytes.len() >= self.snapshot_min_bytes {
            let d = IncrementalDoc::with_interval(tok, doc.lang, doc.lang_st, doc.bytes, self.snapshot_every);
            let ids = d.ids().to_vec();
            self.store(&key, Some(&d), &ids, n);
            (ids, Reuse::Miss)
        } else {
            let ids = tok.encode_doc_ids(doc);
            self.store(&key, None, &ids, n);
            (ids, Reuse::Miss)
        }
    }
}
