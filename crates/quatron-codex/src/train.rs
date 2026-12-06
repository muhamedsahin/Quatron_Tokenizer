//! BPE eğiticisi ve eğitim derlemi toplayıcısı.
//!
//! 1. Dosyalar dil paketine göre lexer'dan geçirilir; parçalar sözlüğün segmentasyon profiliyle BPE
//!    birimlerine bölünür (atomlar sabit kimliktir, sayılmaz). Sayım paralel ve
//!    sıradan bağımsızdır (toplama değişmeli).
//! 2. Birimler `min_freq` altında elenir, bayt sırasıyla dizilir (deterministik dizin).
//! 3. Artımlı çift sayımı + tembel geçersizlemeli yığın: en sık çift (eşitlikte küçük
//!    `(a, b)`) birleştirilir. Sonuç yüzeyi zaten varsa (atom/önceki birleştirme) aynı
//!    kimlik kullanılır; sözlük `size` kimliğe ulaşınca durur.
//! 4. Eğitim/test ayrımı grup (ör. paket/crate dizini) özetine göredir; aynı paketin
//!    dosyaları asla iki tarafa bölünmez.

use crate::encoder::{Doc, TokConfig};
use crate::error::{CodexError, Result};
use crate::hash::{splitmix64, Digest};
use crate::lang::Lang;
use crate::lexer::{LexConfig, LexEvent, LexSink, Lexer, PieceClass};
use crate::registry::Status;
use crate::segment::{for_each_unit, SegConfig};
use crate::vocab::{protected_atoms, Profile, Vocab};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use std::collections::BinaryHeap;
use std::path::{Path, PathBuf};

/// Birim sayacı.
#[derive(Default)]
pub struct UnitCounts {
    pub map: FxHashMap<Box<[u8]>, u64>,
    pub bytes: u64,
    pub docs: u64,
    pub atom_tokens: u64,
}

impl UnitCounts {
    pub fn merge(&mut self, o: UnitCounts) {
        if o.map.len() > self.map.len() {
            let mine = std::mem::replace(&mut self.map, o.map);
            for (k, v) in mine {
                *self.map.entry(k).or_insert(0) += v;
            }
        } else {
            for (k, v) in o.map {
                *self.map.entry(k).or_insert(0) += v;
            }
        }
        self.bytes += o.bytes;
        self.docs += o.docs;
        self.atom_tokens += o.atom_tokens;
    }
}

struct CountSink<'a> {
    base: &'a Vocab,
    seg: SegConfig,
    src: &'a [u8],
    c: &'a mut UnitCounts,
}

impl LexSink for CountSink<'_> {
    const PIECES: bool = true;
    const EVENTS: bool = false;
    fn piece(&mut self, a: u64, b: u64, class: PieceClass) {
        let bytes = &self.src[a as usize..b as usize];
        let c = &mut *self.c;
        for_each_unit(self.base, self.seg, bytes, class, |u, atom| {
            if atom {
                c.atom_tokens += 1;
            } else if u.len() >= 2 {
                if let Some(x) = c.map.get_mut(u) {
                    *x += 1;
                } else {
                    c.map.insert(u.into(), 1);
                }
            }
        });
    }
    fn event(&mut self, _: LexEvent) {}
}

/// Bir belgenin birimlerini sayar (parçalama anahtarları `base` sözlüğün profilinden gelir).
pub fn count_doc(base: &Vocab, cfg: TokConfig, doc: Doc<'_>, c: &mut UnitCounts) {
    let p = base.profile();
    let lex = LexConfig { nl_attach: p.nl_attach(), code_merge: p.code_merge(), ..cfg.lex };
    let mut lx = Lexer::new(doc.lang, doc.lang_st, lex);
    let mut s = CountSink { base, seg: cfg.seg, src: doc.bytes, c };
    lx.feed_all(doc.bytes, &mut s);
    lx.finish(&mut s);
    c.bytes += doc.bytes.len() as u64;
    c.docs += 1;
}

/// Eğitim ayarları.
#[derive(Clone, Debug, Serialize)]
pub struct TrainConfig {
    /// Hedef sözlük boyutu (kontrol + bayt + atom + birleştirme).
    pub size: u32,
    /// Bu sıklığın altındaki birimler çift istatistiğine girmez.
    pub min_freq: u64,
    /// Öğrenilen yüzeyin bayt sınırı.
    pub max_token_len: usize,
    /// Segmentasyon profili (sayım ve sözlük aynı parçalamayı kullanır).
    pub profile: Profile,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig { size: 32768, min_freq: 2, max_token_len: 32, profile: Profile::DEFAULT }
    }
}

#[inline]
fn key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

/// Sayımlardan BPE öğrenir.
pub fn train_bpe(name: &str, counts: &UnitCounts, cfg: &TrainConfig, meta: serde_json::Value) -> Result<Vocab> {
    let base = Vocab::base_with(name, cfg.profile);
    let atoms = protected_atoms();
    if (cfg.size as usize) < base.len() {
        return Err(CodexError::Config(format!("sözlük boyutu en az {} olmalı", base.len())));
    }
    // birimler: deterministik sıra
    let mut units: Vec<(&[u8], u64)> = counts.map.iter().filter(|(_, &c)| c >= cfg.min_freq).map(|(k, &c)| (&k[..], c)).collect();
    units.par_sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut words: Vec<Vec<u32>> = units.iter().map(|(u, _)| u.iter().map(|&b| crate::vocab::BYTE_BASE + b as u32).collect()).collect();
    let freq: Vec<i64> = units.iter().map(|&(_, c)| c as i64).collect();

    let mut surfaces: Vec<Vec<u8>> = (0..base.len() as u32).map(|i| base.surface(i).to_vec()).collect();
    let mut lookup: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
    for (i, s) in surfaces.iter().enumerate().skip(crate::vocab::N_SPECIAL as usize) {
        lookup.insert(s.clone(), i as u32);
    }

    let mut pc: FxHashMap<u64, i64> = FxHashMap::default();
    let mut wh: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
    for (wi, w) in words.iter().enumerate() {
        for p in w.windows(2) {
            let k = key(p[0], p[1]);
            *pc.entry(k).or_insert(0) += freq[wi];
            let v = wh.entry(k).or_default();
            if v.last() != Some(&(wi as u32)) {
                v.push(wi as u32);
            }
        }
    }
    // (sayı, ters anahtar) — eşitlikte küçük (a,b) önce
    let mut heap: BinaryHeap<(i64, std::cmp::Reverse<u64>)> = pc.iter().map(|(&k, &c)| (c, std::cmp::Reverse(k))).collect();
    let mut merges: Vec<[u32; 3]> = Vec::new();
    let mut banned: FxHashSet<u64> = FxHashSet::default();
    let mut size = base.len() as u32;
    let mut delta: FxHashMap<u64, i64> = FxHashMap::default();
    while size < cfg.size {
        let Some((c, std::cmp::Reverse(k))) = heap.pop() else { break };
        let cur = pc.get(&k).copied().unwrap_or(0);
        if c != cur || c <= 0 || banned.contains(&k) {
            continue;
        }
        let (a, b) = ((k >> 32) as u32, k as u32);
        let mut cat = surfaces[a as usize].clone();
        cat.extend_from_slice(&surfaces[b as usize]);
        if cat.len() > cfg.max_token_len {
            banned.insert(k);
            continue;
        }
        let r = match lookup.get(&cat) {
            Some(&r) => r,
            None => {
                let r = surfaces.len() as u32;
                surfaces.push(cat.clone());
                lookup.insert(cat, r);
                size += 1;
                r
            }
        };
        merges.push([a, b, r]);
        // etkilenen sözcükler
        let ws = wh.remove(&k).unwrap_or_default();
        delta.clear();
        for wi in ws {
            let w = &mut words[wi as usize];
            if w.len() < 2 {
                continue;
            }
            let f = freq[wi as usize];
            let mut i = 0;
            let mut changed = false;
            let mut out: Vec<u32> = Vec::with_capacity(w.len());
            while i < w.len() {
                if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
                    out.push(r);
                    i += 2;
                    changed = true;
                } else {
                    out.push(w[i]);
                    i += 1;
                }
            }
            if !changed {
                continue;
            }
            for p in w.windows(2) {
                *delta.entry(key(p[0], p[1])).or_insert(0) -= f;
            }
            for p in out.windows(2) {
                let kk = key(p[0], p[1]);
                *delta.entry(kk).or_insert(0) += f;
                if p[0] == r || p[1] == r {
                    let v = wh.entry(kk).or_default();
                    if v.last() != Some(&wi) {
                        v.push(wi);
                    }
                }
            }
            *w = out;
        }
        for (&kk, &d) in delta.iter() {
            if d == 0 {
                continue;
            }
            let e = pc.entry(kk).or_insert(0);
            *e += d;
            // sayı değişti (artış ya da azalış): güncel değerle yeniden kuyruğa
            if *e > 0 {
                heap.push((*e, std::cmp::Reverse(kk)));
            }
        }
        pc.remove(&k);
    }
    let _ = atoms.len();
    Vocab::from_parts(name, cfg.profile, &atoms, &merges, meta)
}

// ---------------------------------------------------------------------------
// Derlem toplama
// ---------------------------------------------------------------------------

/// Eğitim dosyası.
#[derive(Clone, Debug)]
pub struct SourceFile {
    pub path: PathBuf,
    pub lang: Lang,
    pub lang_st: Status,
    /// Grup (kök altındaki ilk dizin) — eğitim/test ayrımı bu özetle yapılır.
    pub group: String,
    pub size: u64,
}

const CONTAINER_DIRS: &[&str] = &["site-packages", "dist-packages", "node_modules", "packages", "components", "extension", "libraries", "src", "lib", "Lib"];

const SKIP_DIRS: &[&str] =&[".git", "target", "__pycache__", ".hg", ".svn", "dist", "build", ".venv", "venv"];

/// Kökleri gezer; tanınan uzantılı dosyaları döndürür (deterministik sıra).
pub fn collect_sources(roots: &[PathBuf], max_file: u64, text_exts: &[&str]) -> Vec<SourceFile> {
    let mut out = Vec::new();
    for root in roots {
        let root_name = root.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let mut stack = vec![root.clone()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            let mut ents: Vec<_> = rd.filter_map(|e| e.ok()).collect();
            ents.sort_by_key(|e| e.file_name());
            for e in ents {
                let p = e.path();
                let Ok(ft) = e.file_type() else { continue };
                if ft.is_symlink() {
                    continue;
                }
                let name = e.file_name().to_string_lossy().into_owned();
                if ft.is_dir() {
                    if !SKIP_DIRS.contains(&name.as_str()) {
                        stack.push(p);
                    }
                    continue;
                }
                let Ok(md) = e.metadata() else { continue };
                if md.len() == 0 || md.len() > max_file {
                    continue;
                }
                let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
                let (lang, st) = match Lang::from_path(&name) {
                    Some(x) => x,
                    None if text_exts.contains(&ext.as_str()) => (Lang::Generic, Status::Unknown),
                    None if !name.contains('.') => match shebang_lang(&p) {
                        Some(l) => (l, Status::Known),
                        None => continue,
                    },
                    None => continue,
                };
                if name.ends_with(".min.js") || name.ends_with(".map") || name == "package-lock.json" {
                    continue;
                }
                let rel = p.strip_prefix(root).unwrap_or(&p);
                // kapsayıcı dizinler (site-packages, node_modules, components …) atlanır:
                // grup gerçek paket/bileşen dizinidir
                let first = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .find(|c| !CONTAINER_DIRS.contains(&c.as_str()))
                    .unwrap_or_default();
                let group = format!("{root_name}/{first}");
                out.push(SourceFile { path: p, lang, lang_st: st, group, size: md.len() });
            }
        }
    }
    out
}

fn shebang_lang(p: &Path) -> Option<Lang> {
    use std::io::Read;
    let mut f = std::fs::File::open(p).ok()?;
    let mut buf = [0u8; 128];
    let n = f.read(&mut buf).ok()?;
    let line = buf[..n].split(|&b| b == b'\n').next()?;
    if !line.starts_with(b"#!") {
        return None;
    }
    Lang::from_shebang(line)
}

/// Grup özetiyle test tarafı mı? (`1/test_mod` oranında).
pub fn is_test_group(group: &str, test_mod: u64) -> bool {
    let mut d = Digest::new();
    d.str("codex-split-v1").str(group);
    let h = d.finish();
    let x = u64::from_le_bytes(h[..8].try_into().unwrap());
    splitmix64(x) % test_mod == 0
}

/// Dil başına bayt bütçesiyle (deterministik, grup karışık) seçim.
pub fn select_budget(files: &[SourceFile], budget: &FxHashMap<Lang, u64>, seed: u64) -> Vec<SourceFile> {
    let mut by: FxHashMap<Lang, Vec<&SourceFile>> = FxHashMap::default();
    for f in files {
        by.entry(f.lang).or_default().push(f);
    }
    let mut out = Vec::new();
    let mut langs: Vec<_> = by.keys().copied().collect();
    langs.sort_by_key(|l| *l as u8);
    for l in langs {
        let mut v = by.remove(&l).unwrap();
        // dosya yolu özetine göre karıştır (deterministik)
        v.sort_by_key(|f| {
            let mut d = Digest::new();
            d.u64(seed).str(&f.path.to_string_lossy());
            u64::from_le_bytes(d.finish()[..8].try_into().unwrap())
        });
        let cap = budget.get(&l).copied().unwrap_or(0);
        let mut used = 0u64;
        for f in v {
            if used >= cap {
                break;
            }
            used += f.size;
            out.push(f.clone());
        }
    }
    out
}

/// Dosyaları paralel sayar.
pub fn count_files(base: &Vocab, cfg: TokConfig, files: &[SourceFile]) -> UnitCounts {
    files
        .par_chunks(64)
        .map(|ch| {
            let mut c = UnitCounts::default();
            for f in ch {
                if let Ok(bytes) = std::fs::read(&f.path) {
                    count_doc(base, cfg, Doc { lang: f.lang, lang_st: f.lang_st, bytes: &bytes }, &mut c);
                }
            }
            c
        })
        .reduce(UnitCounts::default, |mut a, b| {
            a.merge(b);
            a
        })
}

/// Bir dosya kümesinde bayt/token ölçümü (dil başına).
pub fn bytes_per_token(tok: &crate::Tokenizer, files: &[SourceFile]) -> Vec<(Lang, u64, u64)> {
    let per: Vec<(Lang, u64, u64)> = files
        .par_iter()
        .filter_map(|f| {
            let bytes = std::fs::read(&f.path).ok()?;
            let n = tok.encode_doc_ids(Doc { lang: f.lang, lang_st: f.lang_st, bytes: &bytes }).len() as u64;
            Some((f.lang, bytes.len() as u64, n))
        })
        .collect();
    let mut m: FxHashMap<Lang, (u64, u64)> = FxHashMap::default();
    for (l, b, n) in per {
        let e = m.entry(l).or_insert((0, 0));
        e.0 += b;
        e.1 += n;
    }
    let mut v: Vec<_> = m.into_iter().map(|(l, (b, n))| (l, b, n)).collect();
    v.sort_by_key(|x| x.0 as u8);
    v
}

pub fn path_display(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::Tokenizer;
    use std::sync::Arc;

    #[test]
    fn trainer_learns_and_roundtrips() {
        let src = "def get_value(self):\n    return self.value\n\ndef set_value(self, v):\n    self.value = v\n".repeat(50);
        let base = Vocab::base("t");
        let mut c = UnitCounts::default();
        count_doc(&base, TokConfig::default(), Doc::new(Lang::Python, src.as_bytes()), &mut c);
        let cfg = TrainConfig { size: base.len() as u32 + 40, min_freq: 2, max_token_len: 32, ..Default::default() };
        let v = train_bpe("t", &c, &cfg, serde_json::Value::Null).unwrap();
        assert!(v.len() as u32 <= cfg.size && v.len() > base.len() + 10, "{}", v.len());
        let v2 = train_bpe("t", &c, &cfg, serde_json::Value::Null).unwrap();
        assert_eq!(v.hash(), v2.hash(), "deterministik");
        let tok = Tokenizer::new(Arc::new(v), TokConfig::default());
        let ids = tok.encode_ids(Lang::Python, src.as_bytes());
        assert_eq!(tok.decode(&ids), src.as_bytes());
        let base_ids = Tokenizer::new(Arc::new(base), TokConfig::default()).encode_ids(Lang::Python, src.as_bytes());
        assert!(ids.len() * 2 < base_ids.len(), "öğrenilmiş birleştirmeler sıkıştırmalı: {} vs {}", ids.len(), base_ids.len());
        assert!(tok.vocab().get(b" self").is_some() || tok.vocab().get(b"self").is_some());
    }
}
