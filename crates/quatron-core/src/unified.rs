//! Üçlü birleşik sözlük (`quatron-unified-v1`):
//! `Codex_Tokenizer` (`code+math`) + `KoktenV2` (`tr`) + `English_Tokenizer` (`en`).
//!
//! Bellek ve hız düzeni:
//! * Tüm yüzeyler tek bir ardışık `pool: Vec<u8>` + `offs: Vec<u32>` havuzunda tutulur
//!   (token başına ayrı `Vec<u8>` ayırması yoktur; 16 bayt son dolgu ile sabit genişlikli
//!   kopya desteklenir).
//! * Her alt motorun yerel kimlik uzayından birleşik kimlik uzayına dönüşüm **düz
//!   `Vec<u32>` arama tablosu (`lut[local_id]`)** ile tek bellek erişiminde `O(1)` yapılır.
//! * `0..16` ortak kontrol kimlikleri, `16..272` 256 tek bayt yedeği, ardından 128 hizalı
//!   sabit sırada `code | tr | en` içerik blokları (`65_536`, `81_920`, `97_920`).
//! * Yinelenen yüzeyler tekilleştirilir (`domains` bit maskesi, `shared_rows`).
//! * `<think>` ve `</think>` V3 düşünme sınırları içerik uzayında garantili tekil yüzey
//!   satırları olarak kaydedilir (`think_open_id`, `think_close_id`).

use crate::control::{
    validate_controls, CONTROL_ROLES, N_BASE, N_SPECIAL, SPECIALS, THINK_CLOSE_SURFACE, THINK_OPEN_SURFACE, ThinkContract,
};
use crate::error::{QuatronError, Result};
use crate::hash::{hex, sha256_hex, unhex, Digest};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

pub const UNIFIED_FORMAT: &str = "quatron-unified-vocab";
pub const UNIFIED_PROFILE: &str = "quatron-unified-v1";
/// Hedef sözlük boyutları (128 hizalı: 512 / 640 / 765 grup).
pub const TARGETS: [u32; 3] = [65_536, 81_920, 97_920];
pub const ALIGN: u32 = 128;
pub const DEFAULT_WEIGHTS: [u32; 3] = [50, 35, 15];
pub const UNMAPPED: u32 = u32::MAX;
pub const ALL_DOMAINS: u8 = 0b111;

const KOKTEN_PROTECTED: [kokten2::vocab::TokenKind; 5] = [
    kokten2::vocab::TokenKind::Char,
    kokten2::vocab::TokenKind::Space,
    kokten2::vocab::TokenKind::Punct,
    kokten2::vocab::TokenKind::Digit,
    kokten2::vocab::TokenKind::Suffix,
];

fn verr(m: impl Into<String>) -> QuatronError {
    QuatronError::Vocab(m.into())
}

/// Birleşik sözlük içerik bloğu alanı.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VocabDomain {
    #[serde(rename = "code")]
    Code = 0,
    #[serde(rename = "tr")]
    Tr = 1,
    #[serde(rename = "en")]
    En = 2,
}

impl VocabDomain {
    pub const ALL: [VocabDomain; 3] = [VocabDomain::Code, VocabDomain::Tr, VocabDomain::En];

    #[inline]
    pub const fn ns(self) -> &'static str {
        match self {
            VocabDomain::Code => "code",
            VocabDomain::Tr => "tr",
            VocabDomain::En => "en",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.ns() == s)
    }

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Birleşik satır türü.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum RowKind {
    Control = 0,
    Byte = 1,
    Content = 2,
    Reserved = 3,
}

/// Kaynak sözlük özeti.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceInfo {
    pub domain: VocabDomain,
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
    /// Alan başına yeni açılan satır `[code, tr, en]`.
    pub introduced: [u32; 3],
    /// Alan başına yedek (maskelenen) satır `[code, tr, en]`.
    pub reserved: [u32; 3],
    /// En az iki alan tarafından paylaşılan içerik satırı sayısı.
    pub shared_rows: u32,
    /// Alan başına kullanılan toplam içerik satırı (paylaşılanlar dahil).
    pub used_by: [u32; 3],
}

/// Birleşik sözlük kurulum ayarları.
#[derive(Clone, Debug)]
pub struct UnifiedConfig {
    pub name: String,
    pub target: u32,
    /// İçerik blok ağırlıkları `[code, tr, en]`.
    pub weights: [u32; 3],
    /// V3 `<think>` ve `</think>` yüzeylerini garantili tekil satır olarak ekle.
    pub include_think_tokens: bool,
}

impl UnifiedConfig {
    pub fn new(target: u32) -> Self {
        UnifiedConfig {
            name: format!("quatron-unified-{target}"),
            target,
            weights: DEFAULT_WEIGHTS,
            include_think_tokens: true,
        }
    }
}

/// Sıfır gereksiz ayırmalı tek-havuzlu birleşik sözlük.
#[derive(Clone, Debug)]
pub struct UnifiedVocab {
    pub name: String,
    pub size: u32,
    pub weights: [u32; 3],
    /// Blok aralıkları `[code, tr, en]` (yarı açık `[start, end)`).
    pub blocks: [(u32, u32); 3],
    /// Tüm yüzey baytları tek düz havuzda (+16 bayt son dolgu).
    pool: Vec<u8>,
    /// `size + 1` uzunlukta yüzey başlangıç ofsetleri.
    offs: Vec<u32>,
    /// Satır türleri (`len == size`).
    kinds: Vec<RowKind>,
    /// Alan paylaşım bit maskeleri (`len == size`).
    domains: Vec<u8>,
    /// Kaynak Codex kimliği → birleşik kimlik (`UNMAPPED` olabilir).
    pub code_map: Vec<u32>,
    /// Kaynak KoktenV2 kimliği → birleşik kimlik (`UNMAPPED` olabilir).
    pub tr_map: Vec<u32>,
    /// Kaynak English içerik dizini (`id - N_BASE`) → birleşik kimlik (`UNMAPPED` olabilir).
    pub en_map: Vec<u32>,
    pub code_profile: String,
    pub code_merges_kept: usize,
    pub tr_merges: Vec<[u32; 3]>,
    pub en_merges_kept: usize,
    pub sources: Vec<SourceInfo>,
    pub think: ThinkContract,
    pub hash: String,
    /// Yüzey → birleşik kimlik (yalnız kurulum/arama için).
    index: FxHashMap<Box<[u8]>, u32>,
}

/// Her alt motor için indirgenmiş sözlük ve doğrudan `O(1)` düz `Vec<u32>` LUT paketleri.
pub struct ReducedEngines {
    pub code_tok: codex_core::Tokenizer,
    pub code_lut: Vec<u32>,
    pub tr_tok: kokten2::Tokenizer,
    pub tr_lut: Vec<u32>,
    pub en_tok: english_core::Tokenizer,
    pub en_lut: Vec<u32>,
}

pub fn blocks_for(target: u32, w: [u32; 3]) -> Result<[(u32, u32); 3]> {
    if !target.is_multiple_of(ALIGN) || target <= N_BASE {
        return Err(verr(format!("hedef boyut {target} 128'e hizalı ve {N_BASE}'den büyük olmalı")));
    }
    let sum: u64 = w.iter().map(|&x| x as u64).sum();
    if sum == 0 {
        return Err(verr("ağırlık toplamı sıfır olamaz"));
    }
    let content = (target - N_BASE) as u64;
    let c = (content * w[0] as u64 / sum) as u32;
    let t = (content * w[1] as u64 / sum) as u32;
    let a = N_BASE;
    Ok([(a, a + c), (a + c, a + c + t), (a + c + t, target)])
}

struct PoolBuilder {
    pool: Vec<u8>,
    offs: Vec<u32>,
    kinds: Vec<RowKind>,
    domains: Vec<u8>,
    index: FxHashMap<Box<[u8]>, u32>,
}

impl PoolBuilder {
    fn new(cap: usize) -> Self {
        let mut pool = Vec::with_capacity(cap * 6 + 16);
        let mut offs = Vec::with_capacity(cap + 1);
        let mut kinds = Vec::with_capacity(cap);
        let mut domains = Vec::with_capacity(cap);
        let mut index = FxHashMap::default();
        index.reserve(cap);
        offs.push(0);
        for _ in 0..N_SPECIAL {
            offs.push(pool.len() as u32);
            kinds.push(RowKind::Control);
            domains.push(ALL_DOMAINS);
        }
        for b in 0..=255u8 {
            let id = kinds.len() as u32;
            pool.push(b);
            offs.push(pool.len() as u32);
            kinds.push(RowKind::Byte);
            domains.push(ALL_DOMAINS);
            index.insert(Box::from([b].as_slice()), id);
        }
        PoolBuilder { pool, offs, kinds, domains, index }
    }

    #[inline]
    fn len(&self) -> u32 {
        self.kinds.len() as u32
    }

    fn place(&mut self, s: &[u8], d: VocabDomain, end: u32) -> Option<u32> {
        if let Some(&id) = self.index.get(s) {
            self.domains[id as usize] |= d.bit();
            return Some(id);
        }
        if s.is_empty() || self.len() >= end {
            return None;
        }
        let id = self.len();
        self.pool.extend_from_slice(s);
        self.offs.push(self.pool.len() as u32);
        self.kinds.push(RowKind::Content);
        self.domains.push(d.bit());
        self.index.insert(Box::from(s), id);
        Some(id)
    }

    fn pad(&mut self, d: VocabDomain, end: u32) {
        let cur_end = self.pool.len() as u32;
        while self.len() < end {
            self.offs.push(cur_end);
            self.kinds.push(RowKind::Reserved);
            self.domains.push(d.bit());
        }
    }

    fn finish(mut self) -> BuiltPool {
        // 16 bayt dolgu: hızlı sabit genişlikli `decode_into` kopyası için güvenli kuyruk.
        self.pool.extend_from_slice(&[0u8; 16]);
        BuiltPool {
            pool: self.pool,
            offs: self.offs,
            kinds: self.kinds,
            domains: self.domains,
            index: self.index,
        }
    }
}

struct BuiltPool {
    pool: Vec<u8>,
    offs: Vec<u32>,
    kinds: Vec<RowKind>,
    domains: Vec<u8>,
    index: FxHashMap<Box<[u8]>, u32>,
}

#[inline]
fn trimmed_len(s: &[u8]) -> usize {
    s.len() - usize::from(s.first() == Some(&b' '))
}

impl UnifiedVocab {
    /// Üç yerleşik (gömülü) motor sözlüğünden doğrudan birleşik sözlük kurar.
    pub fn build_builtin(target: u32) -> Result<(Self, ReducedEngines)> {
        let code = codex_core::Vocab::builtin_owned();
        let tr = kokten2::vocab::default_vocab();
        let en = english_core::Vocab::builtin_owned();
        let cfg = UnifiedConfig::new(target);
        let uv = Self::build(&code, tr, &en, &cfg)?;
        let engines = uv.build_engines(&code, tr, &en)?;
        Ok((uv, engines))
    }

    /// Üç motor sözlüğünden (`Codex`, `KoktenV2`, `English`) deterministik birleşik sözlük kurar.
    pub fn build(
        code: &codex_core::Vocab,
        tr: &kokten2::Vocab,
        en: &english_core::Vocab,
        cfg: &UnifiedConfig,
    ) -> Result<Self> {
        validate_controls().map_err(verr)?;
        let blocks = blocks_for(cfg.target, cfg.weights)?;
        let mut b = PoolBuilder::new(cfg.target as usize);
        let mut sources = Vec::with_capacity(3);

        // V3 <think> ve </think> sınır yüzeyleri: içerik uzayında garantili tekil satırlar.
        let mut think = ThinkContract { open_id: None, close_id: None };
        if cfg.include_think_tokens {
            think.open_id = b.place(THINK_OPEN_SURFACE.as_bytes(), VocabDomain::Code, blocks[0].1);
            think.close_id = b.place(THINK_CLOSE_SURFACE.as_bytes(), VocabDomain::Code, blocks[0].1);
            if think.open_id.is_none() || think.close_id.is_none() {
                return Err(verr("hedef boyut <think>/</think> sınırları için çok küçük"));
            }
        }

        // 1) CODE bloğu: korumalı atomlar + rank öneki birleştirmeler.
        let mut code_map = vec![UNMAPPED; code.len()];
        for (id, m) in code_map.iter_mut().enumerate().take(N_BASE as usize) {
            *m = id as u32;
        }
        for id in code.atom_range() {
            code_map[id as usize] = b
                .place(code.surface(id), VocabDomain::Code, blocks[0].1)
                .ok_or_else(|| verr(format!("hedef {} çok küçük: Codex korumalı atomları sığmıyor", cfg.target)))?;
        }
        let mut code_kept = 0usize;
        for m in code.merges() {
            match b.place(code.surface(m[2]), VocabDomain::Code, blocks[0].1) {
                Some(u) => {
                    code_map[m[2] as usize] = u;
                    code_kept += 1;
                }
                None => break,
            }
        }
        b.pad(VocabDomain::Code, blocks[0].1);
        sources.push(SourceInfo {
            domain: VocabDomain::Code,
            name: code.name().to_string(),
            hash: code.hash().to_string(),
            len: code.len() as u64,
            mapped: code_map.iter().filter(|&&x| x != UNMAPPED).count() as u64,
            merges_total: code.n_merges() as u64,
            merges_kept: code_kept as u64,
        });

        // 2) TR bloğu: KoktenV2 korumalı türler → BPE birleştirme kapanışı → kısa kökler.
        let tr_n = tr.len();
        let mut tr_map = vec![UNMAPPED; tr_n];
        for (id, m) in tr_map.iter_mut().enumerate().take(N_BASE as usize) {
            *m = id as u32;
        }
        let mut seen = vec![false; tr_n];
        let mut order: Vec<u32> = Vec::with_capacity(tr_n);
        let mut push_tr = |id: u32, order: &mut Vec<u32>| {
            if id >= N_BASE && (id as usize) < tr_n && !seen[id as usize] {
                seen[id as usize] = true;
                order.push(id);
            }
        };
        for id in N_BASE..tr_n as u32 {
            if KOKTEN_PROTECTED.contains(&tr.kind(id)) {
                push_tr(id, &mut order);
            }
        }
        for &(a, x, r) in &tr.merges.rules {
            push_tr(a, &mut order);
            push_tr(x, &mut order);
            push_tr(r, &mut order);
        }
        let mut rest: Vec<u32> = (N_BASE..tr_n as u32).filter(|&id| !seen[id as usize]).collect();
        rest.sort_by_key(|&id| (trimmed_len(tr.bytes_of(id)), id));
        order.extend(rest);
        for id in order {
            if let Some(u) = b.place(tr.bytes_of(id), VocabDomain::Tr, blocks[1].1) {
                tr_map[id as usize] = u;
            }
        }
        let tr_merges: Vec<[u32; 3]> = tr
            .merges
            .rules
            .iter()
            .filter(|&&(a, x, r)| tr_map[a as usize] != UNMAPPED && tr_map[x as usize] != UNMAPPED && tr_map[r as usize] != UNMAPPED)
            .map(|&(a, x, r)| [a, x, r])
            .collect();
        b.pad(VocabDomain::Tr, blocks[1].1);
        sources.push(SourceInfo {
            domain: VocabDomain::Tr,
            name: tr.name.clone(),
            hash: tr.content_hash().to_string(),
            len: tr_n as u64,
            mapped: tr_map.iter().filter(|&&x| x != UNMAPPED).count() as u64,
            merges_total: tr.merges.len() as u64,
            merges_kept: tr_merges.len() as u64,
        });

        // 3) EN bloğu: English içerik yüzeyleri rank/kimlik sırasıyla (geçerli BPE öneki).
        let en_content = en.len().saturating_sub(N_BASE as usize);
        let mut en_map = vec![UNMAPPED; en_content];
        for (i, slot) in en_map.iter_mut().enumerate() {
            let local_id = N_BASE + i as u32;
            match b.place(en.surface(local_id), VocabDomain::En, blocks[2].1) {
                Some(u) => *slot = u,
                None => break,
            }
        }
        let en_merges_kept = en
            .merges()
            .iter()
            .take_while(|m| {
                m.iter().all(|&x| x < N_BASE || en_map.get((x - N_BASE) as usize).is_some_and(|&u| u != UNMAPPED))
            })
            .count();
        b.pad(VocabDomain::En, blocks[2].1);
        sources.push(SourceInfo {
            domain: VocabDomain::En,
            name: en.name().to_string(),
            hash: en.hash().to_string(),
            len: en.len() as u64,
            mapped: N_BASE as u64 + en_map.iter().filter(|&&x| x != UNMAPPED).count() as u64,
            merges_total: en.n_merges() as u64,
            merges_kept: en_merges_kept as u64,
        });

        let BuiltPool { pool, offs, kinds, domains, index } = b.finish();
        if think.open_id.is_none() {
            think.open_id = index.get(THINK_OPEN_SURFACE.as_bytes()).copied();
        }
        if think.close_id.is_none() {
            think.close_id = index.get(THINK_CLOSE_SURFACE.as_bytes()).copied();
        }

        let mut uv = UnifiedVocab {
            name: cfg.name.clone(),
            size: cfg.target,
            weights: cfg.weights,
            blocks,
            pool,
            offs,
            kinds,
            domains,
            code_map,
            tr_map,
            en_map,
            code_profile: code.profile().as_str().to_string(),
            code_merges_kept: code_kept,
            tr_merges,
            en_merges_kept,
            sources,
            think,
            hash: String::new(),
            index,
        };
        uv.hash = uv.compute_hash();
        uv.validate()?;
        Ok(uv)
    }

    /// Her üç alt motor için indirgenmiş sözlükleri ve doğrudan `O(1)` düz `Vec<u32>` LUT'larını kurar.
    pub fn build_engines(
        &self,
        code: &codex_core::Vocab,
        tr: &kokten2::Vocab,
        en: &english_core::Vocab,
    ) -> Result<ReducedEngines> {
        // 1) Codex indirgenmiş sözlük + düz O(1) LUT
        let code_src = self.source(VocabDomain::Code).ok_or_else(|| verr("kod kaynağı yok"))?;
        if code_src.hash != code.hash() {
            return Err(verr(format!("Codex sözlük özeti uyuşmuyor ({} != {})", code_src.hash, code.hash())));
        }
        let atoms: Vec<Vec<u8>> = code.atom_range().map(|id| code.surface(id).to_vec()).collect();
        let red_code = codex_core::Vocab::from_parts(
            &format!("{}+code", self.name),
            code.profile(),
            &atoms,
            &code.merges()[..self.code_merges_kept.min(code.n_merges())],
            serde_json::Value::Null,
        )?;
        let mut code_lut = Vec::with_capacity(red_code.len());
        for id in 0..red_code.len() as u32 {
            let u = *self
                .code_map
                .get(id as usize)
                .ok_or_else(|| verr(format!("Codex kimliği {id} eşleme dışında")))?;
            if u == UNMAPPED {
                return Err(verr(format!("Codex kimliği {id} eşlenmemiş")));
            }
            code_lut.push(u);
        }
        let code_tok = codex_core::Tokenizer::new(Arc::new(red_code), codex_core::TokConfig::default());

        // 2) KoktenV2 indirgenmiş sözlük (düşük RSS önbellek yapılandırması) + düz O(1) LUT
        let tr_src = self.source(VocabDomain::Tr).ok_or_else(|| verr("tr kaynağı yok"))?;
        if tr_src.hash != tr.content_hash() {
            return Err(verr(format!("KoktenV2 sözlük özeti uyuşmuyor ({} != {})", tr_src.hash, tr.content_hash())));
        }
        let mut tr_newid = vec![UNMAPPED; tr.len()];
        let mut tr_surfaces: Vec<Vec<u8>> = Vec::with_capacity(tr.len());
        let mut tr_kinds: Vec<kokten2::vocab::TokenKind> = Vec::with_capacity(tr.len());
        let mut tr_lut: Vec<u32> = Vec::with_capacity(tr.len());
        for (id, &u) in self.tr_map.iter().enumerate() {
            if u != UNMAPPED {
                tr_newid[id] = tr_surfaces.len() as u32;
                tr_surfaces.push(tr.bytes_of(id as u32).to_vec());
                tr_kinds.push(tr.kind(id as u32));
                tr_lut.push(u);
            }
        }
        let tr_merges: Vec<(u32, u32, u32)> = self
            .tr_merges
            .iter()
            .map(|&[a, b, r]| (tr_newid[a as usize], tr_newid[b as usize], tr_newid[r as usize]))
            .collect();
        let red_tr = kokten2::Vocab::from_parts(format!("{}+tr", self.name), tr_surfaces, tr_kinds, tr_merges)
            .map_err(verr)?;
        // Düşük RSS bellek ayak izi: varsayılan 512MB L2 + 32MB/thread yerine kompakt L1/L2!
        let lean_tr_cfg = kokten2::TokenizerConfig {
            l1_bytes: 2 << 20,
            l2_bytes: 16 << 20,
            bounds_entries: 1 << 16,
            ..kokten2::TokenizerConfig::default()
        };
        let tr_tok = kokten2::Tokenizer::with_vocab(Arc::new(red_tr), lean_tr_cfg);

        // 3) English indirgenmiş sözlük + düz O(1) LUT
        let en_src = self.source(VocabDomain::En).ok_or_else(|| verr("en kaynağı yok"))?;
        if en_src.hash != en.hash() {
            return Err(verr(format!("English sözlük özeti uyuşmuyor ({} != {})", en_src.hash, en.hash())));
        }
        let kept_en = self.en_merges_kept.min(en.n_merges());
        let red_en = english_core::Vocab::from_parts(
            &format!("{}+en", self.name),
            en.profile(),
            &en.merges()[..kept_en],
            en.stems(),
            serde_json::Value::Null,
        )?;
        let mut en_lut = Vec::with_capacity(red_en.len());
        for id in 0..red_en.len() as u32 {
            if id < N_BASE {
                en_lut.push(id);
            } else {
                let u = *self
                    .en_map
                    .get((id - N_BASE) as usize)
                    .ok_or_else(|| verr(format!("English kimliği {id} eşleme dışında")))?;
                if u == UNMAPPED {
                    return Err(verr(format!("English kimliği {id} eşlenmemiş")));
                }
                en_lut.push(u);
            }
        }
        let en_tok = english_core::Tokenizer::new(Arc::new(red_en));

        Ok(ReducedEngines { code_tok, code_lut, tr_tok, tr_lut, en_tok, en_lut })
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
        for i in 0..self.size as usize {
            d.u64(self.kinds[i] as u64).u64(self.domains[i] as u64).bytes(self.surface(i as u32));
        }
        d.str(&self.code_profile)
            .u64(self.code_merges_kept as u64)
            .u64(self.en_merges_kept as u64);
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

    /// Yapısal doğrulama: 128 hizalama, kontrol/bayt satırları, blok sınırları, tekillik,
    /// yedek satırlar, eşleme hedefleri ve SHA-256 özet.
    pub fn validate(&self) -> Result<UnifiedStats> {
        if !self.size.is_multiple_of(ALIGN) || self.kinds.len() != self.size as usize || self.offs.len() != self.size as usize + 1 {
            return Err(verr(format!("boyut {} / satır {} (128 hizası)", self.size, self.kinds.len())));
        }
        validate_controls().map_err(verr)?;
        if blocks_for(self.size, self.weights)? != self.blocks {
            return Err(verr("blok sınırları ağırlıklarla tutmuyor"));
        }
        let mut st = UnifiedStats { size: self.size, ..Default::default() };
        let mut seen: FxHashMap<&[u8], u32> = FxHashMap::default();
        seen.reserve(self.size as usize);
        for i in 0..self.size {
            let k = self.kinds[i as usize];
            let dom = self.domains[i as usize];
            let surf = self.surface(i);
            let want = if i < N_SPECIAL {
                RowKind::Control
            } else if i < N_BASE {
                RowKind::Byte
            } else if k == RowKind::Reserved {
                RowKind::Reserved
            } else {
                RowKind::Content
            };
            if k != want {
                return Err(verr(format!("satır {i}: tür {k:?}, beklenen {want:?}")));
            }
            match k {
                RowKind::Control => {
                    if !surf.is_empty() || dom != ALL_DOMAINS {
                        return Err(verr(format!("kontrol satırı {i} bozuk")));
                    }
                }
                RowKind::Byte => {
                    if surf != [(i - N_SPECIAL) as u8] || dom != ALL_DOMAINS {
                        return Err(verr(format!("bayt satırı {i} bozuk")));
                    }
                }
                RowKind::Reserved | RowKind::Content => {
                    let blk = self
                        .blocks
                        .iter()
                        .position(|&(a, e)| i >= a && i < e)
                        .ok_or_else(|| verr(format!("satır {i} blok dışında")))?;
                    let owner = VocabDomain::ALL[blk];
                    if k == RowKind::Reserved {
                        if !surf.is_empty() || dom != owner.bit() {
                            return Err(verr(format!("yedek satır {i} bozuk")));
                        }
                        st.reserved[blk] += 1;
                        continue;
                    }
                    if surf.is_empty() || dom & owner.bit() == 0 || dom & !ALL_DOMAINS != 0 {
                        return Err(verr(format!("içerik satırı {i}: yüzey boş ya da blok sahibi eksik")));
                    }
                    if (0..blk).any(|j| dom & VocabDomain::ALL[j].bit() != 0) {
                        return Err(verr(format!("içerik satırı {i}: önceki alan yüzeyi kendi bloğunda açmalıydı")));
                    }
                    st.content_rows += 1;
                    st.introduced[blk] += 1;
                    if dom.count_ones() > 1 {
                        st.shared_rows += 1;
                    }
                    for d in VocabDomain::ALL {
                        if dom & d.bit() != 0 {
                            st.used_by[d.idx()] += 1;
                        }
                    }
                }
            }
            if !surf.is_empty() {
                if let Some(j) = seen.insert(surf, i) {
                    return Err(verr(format!("yinelenen yüzey: satır {j} ve {i}")));
                }
            }
        }
        if self.compute_hash() != self.hash {
            return Err(verr("birleşik sözlük SHA-256 özeti tutmuyor"));
        }
        Ok(st)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.size as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    #[inline]
    pub fn surface(&self, id: u32) -> &[u8] {
        let i = id as usize;
        if i >= self.size as usize {
            return &[];
        }
        let a = self.offs[i] as usize;
        let b = self.offs[i + 1] as usize;
        &self.pool[a..b]
    }

    #[inline]
    pub fn kind(&self, id: u32) -> Option<RowKind> {
        self.kinds.get(id as usize).copied()
    }

    #[inline]
    pub fn domains_of(&self, id: u32) -> u8 {
        self.domains.get(id as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn get(&self, surface: &[u8]) -> Option<u32> {
        self.index.get(surface).copied()
    }

    pub fn source(&self, d: VocabDomain) -> Option<&SourceInfo> {
        self.sources.iter().find(|s| s.domain == d)
    }

    /// `1`: yedek satır (örneklemede/kayıpta maskelenir), `0`: etkin satır.
    pub fn reserved_mask(&self) -> Vec<u8> {
        self.kinds.iter().map(|&k| u8::from(k == RowKind::Reserved)).collect()
    }

    pub fn stats(&self) -> UnifiedStats {
        self.validate().unwrap_or_default()
    }

    #[inline]
    pub fn think_open_id(&self) -> Option<u32> {
        self.think.open_id
    }

    #[inline]
    pub fn think_close_id(&self) -> Option<u32> {
        self.think.close_id
    }

    /// Kimliğin okunur adı (kontrol rol adı veya kayıplı UTF-8).
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        if id >= self.size {
            return None;
        }
        if id < N_SPECIAL {
            return Some(SPECIALS[id as usize].to_string());
        }
        if self.kinds[id as usize] == RowKind::Reserved {
            return Some(format!("<reserved_{id}>"));
        }
        let s = self.surface(id);
        Some(match std::str::from_utf8(s) {
            Ok(t) => t.to_string(),
            Err(_) => format!("<0x{}>", hex(s).to_uppercase()),
        })
    }

    /// Tek bir ön-ayrılmış `Vec<u8>` içine sıfır ek tahsisle çözer.
    /// Kontrol kimlikleri (`0..16`) atlanır, `Reserved` satır hata verir.
    pub fn decode_into(&self, ids: &[u32], out: &mut Vec<u8>) -> Result<()> {
        let n = self.size;
        out.reserve(ids.len().saturating_mul(4).saturating_add(32));
        for &id in ids {
            if id >= n {
                return Err(verr(format!("kimlik {id} sözlük aralığı ({n}) dışında")));
            }
            if id < N_SPECIAL {
                continue;
            }
            let i = id as usize;
            if self.kinds[i] == RowKind::Reserved {
                return Err(verr(format!("kimlik {id} yedek (maskeli) satır")));
            }
            let a = self.offs[i] as usize;
            let b = self.offs[i + 1] as usize;
            let l = b - a;
            if l <= 16 {
                if out.capacity() - out.len() < 16 {
                    out.reserve(4096);
                }
                // SAFETY: `pool` sonunda 16 bayt dolgu vardır; `out` içinde en az 16 bayt kapasite ayrıldı.
                unsafe {
                    let dst = out.as_mut_ptr().add(out.len());
                    std::ptr::copy_nonoverlapping(self.pool.as_ptr().add(a), dst, 16);
                    out.set_len(out.len() + l);
                }
            } else {
                out.extend_from_slice(&self.pool[a..b]);
            }
        }
        Ok(())
    }

    /// Tek tahsisli bayt çözümleme (`decode(encode(x)) == x`).
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(ids.len().saturating_mul(4).saturating_add(32));
        self.decode_into(ids, &mut out)?;
        Ok(out)
    }

    /// Havuz + meta veri toplam yığın bellek kullanımı (bayt).
    pub fn approx_heap_bytes(&self) -> usize {
        self.pool.capacity()
            + self.offs.capacity() * 4
            + self.kinds.capacity()
            + self.domains.capacity()
            + (self.code_map.capacity() + self.tr_map.capacity() + self.en_map.capacity()) * 4
            + self.tr_merges.capacity() * 12
    }

    pub fn to_json(&self) -> String {
        let mut rows = Vec::with_capacity((self.size - N_BASE) as usize);
        for id in N_BASE..self.size {
            let k = self.kinds[id as usize];
            let d = self.domains[id as usize];
            let s = self.surface(id);
            let (t, b) = if k == RowKind::Reserved {
                (None, None)
            } else {
                match std::str::from_utf8(s) {
                    Ok(txt) => (Some(txt.to_string()), None),
                    Err(_) => (None, Some(hex(s))),
                }
            };
            rows.push(URowFile { t, b, d, k });
        }
        let f = UFile {
            format: UNIFIED_FORMAT.into(),
            version: 1,
            profile: UNIFIED_PROFILE.into(),
            name: self.name.clone(),
            size: self.size,
            weights: self.weights,
            blocks: self.blocks,
            specials: SPECIALS.iter().map(|s| (*s).to_string()).collect(),
            control_roles: CONTROL_ROLES.iter().map(|r| (r.0, r.1.to_string(), r.2.to_string(), r.3.to_string())).collect(),
            code_profile: self.code_profile.clone(),
            code_merges_kept: self.code_merges_kept,
            en_merges_kept: self.en_merges_kept,
            think: self.think,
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

    pub fn from_json(s: &str) -> Result<Self> {
        let f: UFile = serde_json::from_str(s)?;
        if f.format != UNIFIED_FORMAT || f.version != 1 || f.profile != UNIFIED_PROFILE {
            return Err(verr(format!("desteklenmeyen birleşik sözlük {} v{} {}", f.format, f.version, f.profile)));
        }
        if f.specials != SPECIALS {
            return Err(verr("kontrol adları ortak düzenle uyuşmuyor"));
        }
        let mut pb = PoolBuilder::new(f.size as usize);
        for (i, r) in f.rows.into_iter().enumerate() {
            let id = pb.len();
            if r.k == RowKind::Reserved {
                let cur_end = pb.pool.len() as u32;
                pb.offs.push(cur_end);
                pb.kinds.push(RowKind::Reserved);
                pb.domains.push(r.d);
                continue;
            }
            let surface = match (r.t, r.b) {
                (Some(t), _) => t.into_bytes(),
                (None, Some(h)) => unhex(&h).ok_or_else(|| verr(format!("satır {}: bozuk onaltılık", i + N_BASE as usize)))?,
                _ => return Err(verr(format!("satır {}: yüzey eksik", i + N_BASE as usize))),
            };
            pb.pool.extend_from_slice(&surface);
            pb.offs.push(pb.pool.len() as u32);
            pb.kinds.push(r.k);
            pb.domains.push(r.d);
            if pb.index.insert(surface.into_boxed_slice(), id).is_some() {
                return Err(verr(format!("yinelenen yüzey satır {id}")));
            }
        }
        let BuiltPool { pool, offs, kinds, domains, index } = pb.finish();
        let think = ThinkContract {
            open_id: f.think.open_id.or_else(|| index.get(THINK_OPEN_SURFACE.as_bytes()).copied()),
            close_id: f.think.close_id.or_else(|| index.get(THINK_CLOSE_SURFACE.as_bytes()).copied()),
        };
        let uv = UnifiedVocab {
            name: f.name,
            size: f.size,
            weights: f.weights,
            blocks: f.blocks,
            pool,
            offs,
            kinds,
            domains,
            code_map: dec_map(&f.code_map)?,
            tr_map: dec_map(&f.tr_map)?,
            en_map: dec_map(&f.en_map)?,
            code_profile: f.code_profile,
            code_merges_kept: f.code_merges_kept,
            tr_merges: f.tr_merges,
            en_merges_kept: f.en_merges_kept,
            sources: f.sources,
            think,
            hash: f.hash,
            index,
        };
        uv.validate()?;
        Ok(uv)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p).map_err(|e| QuatronError::Io(format!("{}: {e}", p.display())))?;
            }
        }
        let tmp = path.with_extension("json.tmp");
        let data = self.to_json();
        std::fs::write(&tmp, data.as_bytes()).map_err(|e| QuatronError::Io(format!("{}: {e}", tmp.display())))?;
        std::fs::rename(&tmp, path).map_err(|e| QuatronError::Io(format!("{}: {e}", path.display())))?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).map_err(|e| QuatronError::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&s)
    }

    /// SHA-256 plan özeti yardımcı (dış doğrulama için).
    pub fn file_sha256(&self) -> String {
        sha256_hex(self.to_json().as_bytes())
    }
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
    #[serde(default)]
    en_merges_kept: usize,
    #[serde(default = "default_think")]
    think: ThinkContract,
    sources: Vec<SourceInfo>,
    rows: Vec<URowFile>,
    code_map: Vec<i64>,
    tr_map: Vec<i64>,
    en_map: Vec<i64>,
    tr_merges: Vec<[u32; 3]>,
    hash: String,
}

fn default_think() -> ThinkContract {
    ThinkContract { open_id: None, close_id: None }
}

fn enc_map(m: &[u32]) -> Vec<i64> {
    m.iter().map(|&x| if x == UNMAPPED { -1 } else { x as i64 }).collect()
}

fn dec_map(m: &[i64]) -> Result<Vec<u32>> {
    m.iter()
        .map(|&x| if x == -1 { Ok(UNMAPPED) } else { u32::try_from(x).map_err(|_| verr(format!("bozuk eşleme değeri {x}"))) })
        .collect()
}
