//! Kayıpsız model sözlüğü (v1 sözleşmesi, v2 bellek düzeni).
//!
//! Sözleşme: **her kimliğin sabit bir bayt yüzeyi vardır**, hiçbir kimlik başka
//! bir bayta yeniden atanmaz ve yalnız kimliklerden özgün UTF-8 metin bire bir
//! kurulur. Kontrol kimlikleri (`<s>`, `<pad>` …) içerik ad alanının dışındadır;
//! metinde `<s>` yazısı geçerse harf harf taşınır.
//!
//! v2 düzeni:
//!
//! * Bütün yüzeyler tek bir bayt havuzunda, `offs` sınır dizisiyle adreslenir
//!   (kimlik başına ayrı yığın ayırması yok).
//! * Arama dizini açık adresli, 2'nin kuvveti boyutlu bir tablodur; anahtar
//!   karşılaştırması havuz üzerinde yapılır.
//! * v1 JSON biçimi aynen okunur/yazılır; ayrıca hızlı açılan ikili biçim
//!   (`KOKTEN2V`) ve içerik özeti (`content_hash`) vardır.

use crate::bpe::Merges;
use crate::hash::{fast_hash, hex, unhex, Digest};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Hash)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum TokenKind {
    Special = 0,
    Byte = 1,
    Char = 2,
    Space = 3,
    Punct = 4,
    Digit = 5,
    Suffix = 6,
    Root = 7,
    Subword = 8,
}

impl TokenKind {
    pub fn code(self) -> u8 {
        self as u8
    }
    pub fn from_code(c: u8) -> Option<TokenKind> {
        Some(match c {
            0 => TokenKind::Special,
            1 => TokenKind::Byte,
            2 => TokenKind::Char,
            3 => TokenKind::Space,
            4 => TokenKind::Punct,
            5 => TokenKind::Digit,
            6 => TokenKind::Suffix,
            7 => TokenKind::Root,
            8 => TokenKind::Subword,
            _ => return None,
        })
    }
}

pub const SPECIALS: &[&str] = &[
    "<pad>", "<unk>", "<s>", "</s>", "<mask>", "<sep>", "<cls>", "<|endoftext|>", "<extra_0>", "<extra_1>",
    "<extra_2>", "<extra_3>", "<extra_4>", "<extra_5>", "<extra_6>", "<extra_7>",
];
pub const PAD: u32 = 0;
pub const UNK: u32 = 1;
pub const BOS: u32 = 2;
pub const EOS: u32 = 3;

const EMPTY: u32 = u32::MAX;

/// Model sözlüğü.
#[derive(Clone, Debug, Default)]
pub struct Vocab {
    pub name: String,
    pool: Vec<u8>,
    offs: Vec<u32>,
    kinds: Vec<TokenKind>,
    /// Açık adresli dizin: kimlik ya da `EMPTY`.
    slots: Vec<u32>,
    slot_hash: Vec<u32>,
    mask: usize,
    pub byte_ids: Vec<u32>,
    pub merges: Merges,
    pub max_len: usize,
    pub num_special: u32,
    /// İçerik özeti (yüzeyler, türler, birleştirmeler; dosya biçiminden bağımsız).
    content_hash: String,
    /// Yüklendiği dosyanın SHA-256 özeti (varsa).
    pub source_sha256: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct TokFile {
    #[serde(skip_serializing_if = "Option::is_none")]
    t: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    b: Option<String>,
    k: TokenKind,
}

#[derive(Serialize, Deserialize)]
struct VocabFile {
    format: String,
    version: u32,
    name: String,
    tokens: Vec<TokFile>,
    merges: Vec<(u32, u32, u32)>,
}

const BIN_MAGIC: &[u8; 8] = b"KOKTEN2V";
const BIN_VERSION: u32 = 1;

impl Vocab {
    /// Yüzey listesinden sözlük kurar. Özel kimlikler `kinds == Special` ile işaretlenir
    /// ve baştan ardışık olmalıdır.
    pub fn from_parts(name: String, surfaces: Vec<Vec<u8>>, kinds: Vec<TokenKind>, merges: Vec<(u32, u32, u32)>) -> Result<Vocab, String> {
        if surfaces.len() != kinds.len() {
            return Err("yüzey ve tür sayıları farklı".into());
        }
        if surfaces.len() >= u32::MAX as usize - 1 {
            return Err("sözlük çok büyük".into());
        }
        let n = surfaces.len();
        let total: usize = surfaces.iter().map(|s| s.len()).sum();
        if total > u32::MAX as usize {
            return Err("yüzey havuzu 4 GiB sınırını aşıyor".into());
        }
        let mut v = Vocab { name, ..Default::default() };
        v.pool.reserve(total);
        v.offs.reserve(n + 1);
        v.offs.push(0);
        let mut num_special = 0u32;
        let mut seen_content = false;
        for (i, (s, k)) in surfaces.iter().zip(&kinds).enumerate() {
            if *k == TokenKind::Special {
                if seen_content {
                    return Err(format!("kontrol kimliği {i} içerik kimliklerinden sonra geliyor"));
                }
                num_special = i as u32 + 1;
            } else {
                seen_content = true;
                if s.is_empty() {
                    return Err(format!("kimlik {i} boş yüzeyli"));
                }
            }
            v.pool.extend_from_slice(s);
            v.offs.push(v.pool.len() as u32);
        }
        // hızlı çözme: her yüzeyden 16 bayt okunabilsin diye havuz sonuna dolgu
        v.pool.extend_from_slice(&[0u8; 16]);
        v.kinds = kinds;
        v.num_special = num_special;
        let cap = (n * 2).next_power_of_two().max(16);
        v.slots = vec![EMPTY; cap];
        v.slot_hash = vec![0; cap];
        v.mask = cap - 1;
        v.byte_ids = vec![EMPTY; 256];
        let (pool, offs) = (&v.pool, &v.offs);
        let surf = |id: u32| &pool[offs[id as usize] as usize..offs[id as usize + 1] as usize];
        for id in num_special..n as u32 {
            let s = surf(id);
            let h = fast_hash(s);
            let mut i = h as usize & v.mask;
            loop {
                let cur = v.slots[i];
                if cur == EMPTY {
                    v.slots[i] = id;
                    v.slot_hash[i] = (h >> 32) as u32;
                    break;
                }
                if v.slot_hash[i] == (h >> 32) as u32 && surf(cur) == s {
                    return Err(format!("yinelenen yüzey: kimlik {id} ve {cur}"));
                }
                i = (i + 1) & v.mask;
            }
            if s.len() == 1 {
                v.byte_ids[s[0] as usize] = id;
            }
            v.max_len = v.max_len.max(s.len());
        }
        if v.byte_ids.contains(&EMPTY) {
            return Err("256 bayt kimliğinin tümü bulunmalı".into());
        }
        for &(a, b, c) in &merges {
            if a as usize >= n || b as usize >= n || c as usize >= n {
                return Err(format!("birleştirme kuralı sözlük dışı kimlik içeriyor: ({a},{b},{c})"));
            }
        }
        v.merges = Merges::new(merges);
        v.content_hash = v.compute_content_hash();
        Ok(v)
    }

    fn compute_content_hash(&self) -> String {
        let mut d = Digest::new();
        d.str("kokten2-vocab-v1");
        d.u64(self.len() as u64);
        for id in 0..self.len() as u32 {
            d.bytes(self.bytes_of(id));
        }
        let kinds: Vec<u8> = self.kinds.iter().map(|k| *k as u8).collect();
        d.slice(&kinds);
        let flat: Vec<u32> = self.merges.rules.iter().flat_map(|&(a, b, c)| [a, b, c]).collect();
        d.slice(&flat);
        d.finish_hex()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.kinds.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    /// İçerik özeti (SHA-256, onaltılık).
    pub fn content_hash(&self) -> &str {
        &self.content_hash
    }

    /// İçerik kimliği araması (kontrol kimlikleri dahil değildir).
    #[inline]
    pub fn get(&self, bytes: &[u8]) -> Option<u32> {
        let h = fast_hash(bytes);
        let tag = (h >> 32) as u32;
        let mut i = h as usize & self.mask;
        loop {
            let id = *self.slots.get(i)?;
            if id == EMPTY {
                return None;
            }
            if self.slot_hash[i] == tag && self.bytes_of(id) == bytes {
                return Some(id);
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Önünde tek boşluk bulunan yüzeyin (`" " + bytes`) kimliği.
    #[inline]
    pub fn get_spaced(&self, bytes: &[u8]) -> Option<u32> {
        let mut buf = [0u8; 64];
        if bytes.len() < 64 {
            buf[0] = b' ';
            buf[1..=bytes.len()].copy_from_slice(bytes);
            self.get(&buf[..=bytes.len()])
        } else {
            let mut v = Vec::with_capacity(bytes.len() + 1);
            v.push(b' ');
            v.extend_from_slice(bytes);
            self.get(&v)
        }
    }

    #[inline]
    pub fn bytes_of(&self, id: u32) -> &[u8] {
        let i = id as usize;
        &self.pool[self.offs[i] as usize..self.offs[i + 1] as usize]
    }

    #[inline]
    pub fn token_len(&self, id: u32) -> usize {
        let i = id as usize;
        (self.offs[i + 1] - self.offs[i]) as usize
    }

    #[inline]
    pub fn kind(&self, id: u32) -> TokenKind {
        self.kinds[id as usize]
    }

    pub fn kinds(&self) -> &[TokenKind] {
        &self.kinds
    }

    /// Ham havuz ve sınırlar (GPU/disk kopyası için; havuz sonunda 16 bayt dolgu vardır).
    pub fn pool(&self) -> (&[u8], &[u32]) {
        (&self.pool, &self.offs)
    }

    /// Kimlikleri baytlara çözer (kontrol ve sözlük dışı kimlikler atlanır).
    ///
    /// 16 bayta kadar olan yüzeyler sabit genişlikli tek kopya ile yazılır
    /// (token başına `memcpy` çağrısı yok).
    pub fn decode_into(&self, ids: &[u32], out: &mut Vec<u8>) {
        let n = self.len() as u32;
        let ns = self.num_special;
        out.reserve(ids.len() * 4 + 32);
        for &id in ids {
            if id >= n || id < ns {
                continue;
            }
            let i = id as usize;
            let (a, b) = (self.offs[i] as usize, self.offs[i + 1] as usize);
            let l = b - a;
            if l <= 16 {
                if out.capacity() - out.len() < 16 {
                    out.reserve(4096);
                }
                // SAFETY: havuzda a+16 ≤ pool.len() (16 bayt dolgu), çıktıda 16 bayt boş kapasite var.
                unsafe {
                    let dst = out.as_mut_ptr().add(out.len());
                    std::ptr::copy_nonoverlapping(self.pool.as_ptr().add(a), dst, 16);
                    out.set_len(out.len() + l);
                }
            } else {
                out.extend_from_slice(&self.pool[a..b]);
            }
        }
    }

    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        id < self.num_special
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        SPECIALS.iter().position(|s| *s == name).map(|i| i as u32).filter(|&i| i < self.num_special)
    }

    /// Kimliğin okunur gösterimi.
    pub fn token_str(&self, id: u32) -> String {
        let b = self.bytes_of(id);
        if self.kind(id) == TokenKind::Special {
            return String::from_utf8_lossy(b).into_owned();
        }
        match std::str::from_utf8(b) {
            Ok(s) => s.to_string(),
            Err(_) => format!("<0x{}>", hex(b).to_uppercase()),
        }
    }

    /// Bir parçanın karakter sembolleri (sözlükte olmayan karakter → baytlar).
    pub fn char_symbols(&self, bytes: &[u8], out: &mut Vec<u32>) {
        out.clear();
        let s = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                out.extend(bytes.iter().map(|&b| self.byte_ids[b as usize]));
                return;
            }
        };
        for (i, c) in s.char_indices() {
            let cb = &bytes[i..i + c.len_utf8()];
            match self.get(cb) {
                Some(id) => out.push(id),
                None => out.extend(cb.iter().map(|&b| self.byte_ids[b as usize])),
            }
        }
    }

    /// Bir bayt dizisini sözlük kimliklerine çevirir (tam eşleşme, yoksa parça içi BPE
    /// ve en son bayt geri dönüşü). Dönüş: BPE/bayt yoluna düşüldü mü?
    pub fn encode_fallback(&self, bytes: &[u8], out: &mut Vec<u32>, tmp: &mut Vec<u32>) -> bool {
        if let Some(id) = self.get(bytes) {
            out.push(id);
            return false;
        }
        self.char_symbols(bytes, tmp);
        self.merges.apply(tmp);
        out.extend_from_slice(tmp);
        true
    }

    // ------------------------------------------------------------------
    // JSON (v1 biçimi)
    // ------------------------------------------------------------------

    pub fn to_json(&self) -> String {
        let tokens = (0..self.len() as u32)
            .map(|id| {
                let b = self.bytes_of(id);
                let k = self.kind(id);
                match std::str::from_utf8(b) {
                    Ok(s) if k != TokenKind::Byte || b.is_ascii() => TokFile { t: Some(s.to_string()), b: None, k },
                    _ => TokFile { t: None, b: Some(hex(b)), k },
                }
            })
            .collect();
        let f = VocabFile { format: "kokten-vocab".into(), version: 1, name: self.name.clone(), tokens, merges: self.merges.rules.clone() };
        serde_json::to_string(&f).expect("json")
    }

    pub fn from_json(s: &str) -> Result<Vocab, String> {
        let f: VocabFile = serde_json::from_str(s).map_err(|e| e.to_string())?;
        if f.format != "kokten-vocab" {
            return Err(format!("bilinmeyen sözlük biçimi: {}", f.format));
        }
        let mut surfaces = Vec::with_capacity(f.tokens.len());
        let mut kinds = Vec::with_capacity(f.tokens.len());
        for (i, tf) in f.tokens.into_iter().enumerate() {
            let bytes: Vec<u8> = match (tf.t, tf.b) {
                (Some(t), _) => t.into_bytes(),
                (None, Some(b)) => unhex(&b).ok_or("bozuk onaltılık")?,
                _ => return Err(format!("kimlik {i} yüzeysiz")),
            };
            surfaces.push(bytes);
            kinds.push(tf.k);
        }
        let mut v = Vocab::from_parts(f.name, surfaces, kinds, f.merges)?;
        v.source_sha256 = Some(crate::hash::sha256_hex(s.as_bytes()));
        Ok(v)
    }

    // ------------------------------------------------------------------
    // ikili biçim
    // ------------------------------------------------------------------

    /// Hızlı açılan ikili biçim: başlık + türler + sınırlar + havuz + kurallar + SHA-256.
    pub fn to_bin(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pool.len() + self.len() * 5 + 64);
        out.extend_from_slice(BIN_MAGIC);
        out.extend_from_slice(&BIN_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.num_special.to_le_bytes());
        out.extend_from_slice(&(self.merges.rules.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.name.len() as u32).to_le_bytes());
        out.extend_from_slice(self.name.as_bytes());
        out.extend(self.kinds.iter().map(|k| *k as u8));
        for o in &self.offs {
            out.extend_from_slice(&o.to_le_bytes());
        }
        out.extend_from_slice(&self.pool[..*self.offs.last().unwrap() as usize]);
        for &(a, b, c) in &self.merges.rules {
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
            out.extend_from_slice(&c.to_le_bytes());
        }
        let digest = crate::hash::sha256_hex(&out);
        out.extend_from_slice(&unhex(&digest).unwrap());
        out
    }

    pub fn from_bin(data: &[u8]) -> Result<Vocab, String> {
        if data.len() < 32 + 28 || &data[..8] != BIN_MAGIC {
            return Err("KOKTEN2V ikili sözlüğü değil".into());
        }
        let (body, sum) = data.split_at(data.len() - 32);
        if crate::hash::sha256_hex(body) != hex(sum) {
            return Err("ikili sözlük özeti tutmuyor (bozuk dosya)".into());
        }
        let rd = |o: usize| -> Result<u32, String> {
            body.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or_else(|| "kısa dosya".to_string())
        };
        if rd(8)? != BIN_VERSION {
            return Err(format!("desteklenmeyen ikili sözlük sürümü {}", rd(8)?));
        }
        let n = rd(12)? as usize;
        let _num_special = rd(16)?;
        let nm = rd(20)? as usize;
        let name_len = rd(24)? as usize;
        let mut p = 28;
        let name = String::from_utf8(body.get(p..p + name_len).ok_or("kısa dosya")?.to_vec()).map_err(|e| e.to_string())?;
        p += name_len;
        let kinds: Vec<TokenKind> = body
            .get(p..p + n)
            .ok_or("kısa dosya")?
            .iter()
            .map(|&c| TokenKind::from_code(c).ok_or("bilinmeyen tür kodu"))
            .collect::<Result<_, _>>()?;
        p += n;
        let mut offs = Vec::with_capacity(n + 1);
        for i in 0..=n {
            offs.push(rd(p + 4 * i)?);
        }
        p += 4 * (n + 1);
        let pool_len = *offs.last().unwrap() as usize;
        let pool = body.get(p..p + pool_len).ok_or("kısa dosya")?;
        p += pool_len;
        let surfaces: Vec<Vec<u8>> = (0..n).map(|i| pool[offs[i] as usize..offs[i + 1] as usize].to_vec()).collect();
        let mut merges = Vec::with_capacity(nm);
        for i in 0..nm {
            merges.push((rd(p + 12 * i)?, rd(p + 12 * i + 4)?, rd(p + 12 * i + 8)?));
        }
        let mut v = Vocab::from_parts(name, surfaces, kinds, merges)?;
        v.source_sha256 = Some(crate::hash::sha256_hex(data));
        Ok(v)
    }

    /// Dosyadan yükler (uzantıya bakmadan içerikten biçim tanınır).
    pub fn load(path: &std::path::Path) -> Result<Vocab, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if data.starts_with(BIN_MAGIC) {
            Self::from_bin(&data)
        } else {
            Self::from_json(std::str::from_utf8(&data).map_err(|e| e.to_string())?)
        }
    }

    pub fn save_json(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_json())
    }

    pub fn save_bin(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_bin())
    }

    /// Tür dağılımı.
    pub fn stats(&self) -> String {
        let mut c = [0usize; 9];
        for k in &self.kinds {
            c[*k as usize] += 1;
        }
        let names = ["special", "byte", "char", "space", "punct", "digit", "suffix", "root", "subword"];
        let parts: Vec<String> = names.iter().zip(c).filter(|(_, n)| *n > 0).map(|(k, n)| format!("{k}={n}")).collect();
        format!("{} kimlik ({}), {} BPE birleştirmesi", self.len(), parts.join(", "), self.merges.len())
    }
}

/// Paketle gelen v1 sözlüğü (SHA-256 `c527302c…` ile aynı dosya).
pub const EMBEDDED_VOCAB_JSON: &str = include_str!("../data/vocab/kokten-tr.json");

/// Gömülü varsayılan sözlük (süreç boyu tek kopya).
pub fn default_vocab() -> &'static std::sync::Arc<Vocab> {
    static V: std::sync::OnceLock<std::sync::Arc<Vocab>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::sync::Arc::new(Vocab::from_json(EMBEDDED_VOCAB_JSON).expect("gömülü sözlük bozuk")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_matches_v1_file() {
        let v = default_vocab();
        assert_eq!(
            v.source_sha256.as_deref(),
            Some("c527302c1e4c099ff15835429016f0103a40b12802be729c756d9aefcfcca268")
        );
        assert_eq!(v.len(), 108_733);
        assert_eq!(v.get(b"Elma"), Some(1735));
        assert_eq!(v.get_spaced("düş".as_bytes()), Some(1668));
        assert_eq!(v.get(b"<s>"), None, "kontrol kimliği içerikte aranmaz");
        assert_eq!(v.special_id("<s>"), Some(BOS));
    }

    #[test]
    fn json_and_bin_roundtrip() {
        let v = default_vocab();
        let w = Vocab::from_json(&v.to_json()).unwrap();
        assert_eq!(v.content_hash(), w.content_hash());
        let b = Vocab::from_bin(&v.to_bin()).unwrap();
        assert_eq!(v.content_hash(), b.content_hash());
        for id in [0u32, 5, 300, 1735, 50_000, 108_732] {
            assert_eq!(v.bytes_of(id), b.bytes_of(id));
            assert_eq!(v.kind(id), b.kind(id));
        }
        let mut bad = v.to_bin();
        let k = bad.len() / 2;
        bad[k] ^= 1;
        assert!(Vocab::from_bin(&bad).is_err());
    }
}
