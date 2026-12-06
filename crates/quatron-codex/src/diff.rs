//! Unified diff gömülü dil olarak (`codex-diff-v1`).
//!
//! Dış yüzey (başlıklar, hunk satırları, satır önekleri, satır sonları) her zaman **kayıpsız**
//! kodlanır: `decode(ids) == diff`. Hunk gövdesinde eski ve yeni taraf için **iki bağımsız lexer
//! akışı** tutulur. Bağlam satırı iki tarafa, silme yalnız eskiye, ekleme yalnız yeniye ilerler.
//! Dıştaki işaret baytı (` `, `-`, `+`) kendi tokenıdır ve kaynak satırının lexer girdisine
//! katılmaz. Her satır sonunda iki akış da kesilir (`commit`): bir satırın tokenları yalnız o
//! satıra ve **daha önce görülen** diff satırlarına bağlıdır.
//!
//! * Bağlam ve silme satırlarının tokenları eski taraftan, ekleme satırlarınınki yeni taraftan
//!   gelir. Diğer taraf aynı baytlarla ilerler (durumu ayrıca izlenir); iki tarafın bölgesi ve
//!   durumu satır üstverisinde ayrı verilir.
//! * Başlık satırları (`diff --git`, `index`, `---`, `+++`, `@@ … @@`, `\ No newline…`) satır
//!   başına bağımsız genel metin olarak kodlanır.
//! * **Başlangıç durumu:** hunk dosya başından başlıyorsa (ya da yeni/silinen dosya) iki taraf
//!   doğrulanmış (Known) başlar. Ortadan başlayan ya da arada atlanan satırları olan hunk'ta
//!   yalnız erişilebilen **temel görünümden** (görev anında verilmiş eski revizyon) atlanan
//!   satırlar iki akışa beslenir (çıktısı atılır); temel yoksa taraflar temiz lexer'la ve
//!   **Unknown** durumla sürer. Hunk başlığındaki satır numarası tek başına kapsam kanıtı değildir.
//! * **Sızıntı yok:** yeni revizyon hiçbir zaman girdi değildir; temel görünümden yalnız o ana
//!   kadarki hunk başlangıcına dek olan satırlar okunur. Bu yüzden önek kodlaması tam kodlamanın
//!   önekidir ve temel dosyanın ilerideki satırları önceki tokenları etkilemez.
//! * Combined diff (`@@@`), binary diff ve tanınmayan lehçe dış yüzeyde kayıpsız saklanır ve
//!   `supported = false` bildirilir; iki taraflı kurallar sessizce uygulanmaz.

use crate::encoder::{Doc, Tokenizer};
use crate::lang::Lang;
use crate::lexer::Lexer;
use crate::registry::Status;
use crate::stream::{Stream, StreamOptions};
use crate::vocab::BYTE_BASE;
use serde::Serialize;
use std::collections::BTreeMap;

pub const DIFF_PROFILE: &str = "codex-diff-v1";

/// Token bölümü.
pub mod section {
    pub const HEADER: u8 = 0;
    pub const HUNK: u8 = 1;
    pub const MARKER: u8 = 2;
    pub const CONTEXT: u8 = 3;
    pub const DEL: u8 = 4;
    pub const ADD: u8 = 5;
    pub const META: u8 = 6;
    pub const UNSUPPORTED: u8 = 7;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum LineKind {
    Header,
    Hunk,
    Context,
    Del,
    Add,
    NoNewline,
    Unsupported,
}

/// Diff satırı üstverisi.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DiffLine {
    pub kind: LineKind,
    pub file: Option<u32>,
    /// Diff içindeki yarı açık bayt aralığı.
    pub start: u64,
    pub end: u64,
    /// Yarı açık token aralığı.
    pub tok_start: u32,
    pub tok_end: u32,
    /// 1 tabanlı eski/yeni satır numarası (satırın dokunduğu taraf).
    pub old_line: Option<u32>,
    pub new_line: Option<u32>,
    /// Satır sonunda tarafın lexical bölgesi (`registry::region`), taraf etkinse.
    pub old_region: Option<u8>,
    pub new_region: Option<u8>,
    /// Tarafın başlangıç durumu doğrulanmış mı (Known) yoksa varsayım mı (Unknown)?
    pub old_st: Status,
    pub new_st: Status,
    /// Taraf akışının satır sonundaki bayt konumu (o tarafın dosyasında).
    pub old_pos: Option<u64>,
    pub new_pos: Option<u64>,
}

/// Diff içindeki dosya.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DiffFile {
    pub old_path: Option<String>,
    pub new_path: Option<String>,
    pub lang: Lang,
    pub lang_st: Status,
    pub rename: bool,
    pub binary: bool,
    pub combined: bool,
    pub no_newline_old: bool,
    pub no_newline_new: bool,
    /// İki taraflı unified gövde kuralları uygulandı mı?
    pub supported: bool,
    pub hunks: u32,
}

/// Seçenekler.
#[derive(Clone, Copy, Debug, Default)]
pub struct DiffOptions {
    /// Her gövde satırı sonunda tarafların kanonik lexer anahtarlarını kaydet (doğrulama için).
    pub record_keys: bool,
}

/// Bir taraf lexer'ının kaydedilmiş kanonik anahtarı.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SideKey {
    pub line: usize,
    pub new_side: bool,
    pub pos: u64,
    pub key: Lexer,
}

/// Kodlama sonucu.
#[derive(Clone, Debug, Default)]
pub struct DiffEncoding {
    pub ids: Vec<u32>,
    pub section: Vec<u8>,
    pub lines: Vec<DiffLine>,
    pub files: Vec<DiffFile>,
    pub keys: Vec<SideKey>,
}

/// Görev anında verilmiş temel görünüm (eski revizyon): eski yol → dosya baytları.
pub trait BaseView {
    fn old_file(&self, path: &str) -> Option<&[u8]>;
}

/// Temel görünüm yok.
pub struct NoBase;
impl BaseView for NoBase {
    fn old_file(&self, _: &str) -> Option<&[u8]> {
        None
    }
}

impl BaseView for BTreeMap<String, Vec<u8>> {
    fn old_file(&self, path: &str) -> Option<&[u8]> {
        self.get(path).map(|v| &v[..])
    }
}

struct Side {
    stream: Stream,
    st: Status,
    /// Sıradaki 1 tabanlı satır numarası.
    next: u32,
    active: bool,
}

impl Side {
    fn new(tok: &Tokenizer, lang: Lang, lang_st: Status, st: Status) -> Side {
        Side { stream: Stream::new(tok, lang, lang_st, StreamOptions::default()), st, next: 1, active: true }
    }
    fn feed(&mut self, bytes: &[u8], out: &mut Vec<u32>) {
        self.stream.push_bytes(bytes, out).expect("taraf akışı açık");
        self.stream.commit(out).expect("taraf akışı açık");
    }
    fn region(&self) -> Option<u8> {
        self.active.then(|| self.stream.lexer().region().0)
    }
    fn pos(&self) -> Option<u64> {
        self.active.then(|| self.stream.lexer().pos())
    }
}

struct FileState {
    idx: u32,
    old: Side,
    new: Side,
    base: Option<Vec<u8>>,
    /// Temel dosyanın satır başları.
    base_lines: Vec<usize>,
    old_rem: u32,
    new_rem: u32,
    in_hunk: bool,
    combined: bool,
    last_kind: Option<LineKind>,
}

fn strip_path(p: &str) -> Option<String> {
    let p = p.trim_end_matches(['\r', '\n']);
    let p = p.split('\t').next().unwrap_or(p);
    if p == "/dev/null" {
        return None;
    }
    let p = p.strip_prefix("a/").or_else(|| p.strip_prefix("b/")).unwrap_or(p);
    Some(p.to_string())
}

/// `@@ -a[,b] +c[,d] @@` → (a, b, c, d).
pub fn parse_hunk_header(line: &[u8]) -> Option<(u32, u32, u32, u32)> {
    let s = std::str::from_utf8(line).ok()?;
    let rest = s.strip_prefix("@@ -")?;
    let end = rest.find(" @@")?;
    let mut parts = rest[..end].split(" +");
    let range = |r: &str| -> Option<(u32, u32)> {
        let mut it = r.split(',');
        let a = it.next()?.parse().ok()?;
        let b = match it.next() {
            Some(x) => x.parse().ok()?,
            None => 1,
        };
        Some((a, b))
    };
    let (a, b) = range(parts.next()?)?;
    let (c, d) = range(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some((a, b, c, d))
}

fn line_starts(b: &[u8]) -> Vec<usize> {
    let mut v = vec![0];
    for (i, &c) in b.iter().enumerate() {
        if c == b'\n' && i + 1 < b.len() {
            v.push(i + 1);
        }
    }
    v
}

fn marker_id(tok: &Tokenizer, b: u8) -> u32 {
    tok.vocab().get(&[b]).unwrap_or(BYTE_BASE + b as u32)
}

/// Unified diff'i kodlar. `base`: görev anında verilmiş eski revizyon (yalnız atlanan satırlar
/// için ve yalnız o ana kadarki hunk başlangıcına dek okunur).
pub fn encode_diff(tok: &Tokenizer, diff: &[u8], base: &dyn BaseView, opts: DiffOptions) -> DiffEncoding {
    let mut out = DiffEncoding::default();
    let mut cur: Option<FileState> = None;
    let mut pending_old: Option<String> = None;
    let mut scratch = Vec::new();
    let mut at = 0usize;
    while at < diff.len() {
        let end = diff[at..].iter().position(|&c| c == b'\n').map_or(diff.len(), |p| at + p + 1);
        let line = &diff[at..end];
        let t0 = out.ids.len() as u32;
        let mut meta = DiffLine {
            kind: LineKind::Header,
            file: cur.as_ref().map(|f| f.idx),
            start: at as u64,
            end: end as u64,
            tok_start: t0,
            tok_end: t0,
            old_line: None,
            new_line: None,
            old_region: None,
            new_region: None,
            old_st: Status::Inapplicable,
            new_st: Status::Inapplicable,
            old_pos: None,
            new_pos: None,
        };
        let generic = |out: &mut DiffEncoding, sec: u8| {
            let ids = tok.encode_doc_ids(Doc { lang: Lang::Generic, lang_st: Status::Known, bytes: line });
            out.section.extend(std::iter::repeat(sec).take(ids.len()));
            out.ids.extend(ids);
        };
        let body = cur.as_ref().is_some_and(|f| f.in_hunk);
        if body && !line.is_empty() && matches!(line[0], b' ' | b'-' | b'+') && !cur.as_ref().unwrap().combined {
            let f = cur.as_mut().unwrap();
            let content = &line[1..];
            out.ids.push(marker_id(tok, line[0]));
            out.section.push(section::MARKER);
            scratch.clear();
            match line[0] {
                b' ' => {
                    meta.kind = LineKind::Context;
                    meta.old_line = Some(f.old.next);
                    meta.new_line = Some(f.new.next);
                    f.old.feed(content, &mut scratch);
                    let mut discard = Vec::new();
                    f.new.feed(content, &mut discard);
                    out.section.extend(std::iter::repeat(section::CONTEXT).take(scratch.len()));
                    f.old.next += 1;
                    f.new.next += 1;
                    f.old_rem = f.old_rem.saturating_sub(1);
                    f.new_rem = f.new_rem.saturating_sub(1);
                }
                b'-' => {
                    meta.kind = LineKind::Del;
                    meta.old_line = Some(f.old.next);
                    f.old.feed(content, &mut scratch);
                    out.section.extend(std::iter::repeat(section::DEL).take(scratch.len()));
                    f.old.next += 1;
                    f.old_rem = f.old_rem.saturating_sub(1);
                }
                _ => {
                    meta.kind = LineKind::Add;
                    meta.new_line = Some(f.new.next);
                    f.new.feed(content, &mut scratch);
                    out.section.extend(std::iter::repeat(section::ADD).take(scratch.len()));
                    f.new.next += 1;
                    f.new_rem = f.new_rem.saturating_sub(1);
                }
            }
            out.ids.extend_from_slice(&scratch);
            meta.old_region = f.old.region();
            meta.new_region = f.new.region();
            meta.old_pos = f.old.pos();
            meta.new_pos = f.new.pos();
            meta.old_st = if f.old.active { f.old.st } else { Status::Inapplicable };
            meta.new_st = if f.new.active { f.new.st } else { Status::Inapplicable };
            if opts.record_keys {
                let li = out.lines.len();
                for (new_side, s) in [(false, &f.old), (true, &f.new)] {
                    if s.active {
                        out.keys.push(SideKey { line: li, new_side, pos: s.stream.lexer().pos(), key: s.stream.lexer().sync_key() });
                    }
                }
            }
            f.last_kind = Some(meta.kind);
            if f.old_rem == 0 && f.new_rem == 0 {
                f.in_hunk = false;
            }
        } else if line.starts_with(b"\\ ") && cur.as_ref().is_some_and(|f| f.last_kind.is_some()) {
            // `\ No newline at end of file`: önceki satırın tarafı(ları) için
            meta.kind = LineKind::NoNewline;
            let f = cur.as_mut().unwrap();
            let fi = f.idx as usize;
            match f.last_kind {
                Some(LineKind::Del) => out.files[fi].no_newline_old = true,
                Some(LineKind::Add) => out.files[fi].no_newline_new = true,
                Some(LineKind::Context) => {
                    out.files[fi].no_newline_old = true;
                    out.files[fi].no_newline_new = true;
                }
                _ => {}
            }
            generic(&mut out, section::META);
        } else if let (true, Some(f)) = (line.starts_with(b"@@"), cur.as_mut()) {
            meta.kind = LineKind::Hunk;
            let fi = f.idx as usize;
            out.files[fi].hunks += 1;
            if line.starts_with(b"@@@") {
                f.combined = true;
                f.in_hunk = true; // gövde satırları desteklenmeyen olarak geçer
                out.files[fi].combined = true;
                out.files[fi].supported = false;
                meta.kind = LineKind::Unsupported;
                generic(&mut out, section::UNSUPPORTED);
            } else if let Some((a, b, c, d)) = parse_hunk_header(line) {
                generic(&mut out, section::HUNK);
                let (lang, lang_st) = (out.files[fi].lang, out.files[fi].lang_st);
                let (old_on, new_on) = (out.files[fi].old_path.is_some(), out.files[fi].new_path.is_some());
                // `-a,0`: a. satırdan sonra ekleme (sıradaki eski satır a+1); `-a,b>0`: a. satırdan
                let first_old = if b == 0 { a + 1 } else { a.max(1) };
                let first_new = if d == 0 { c + 1 } else { c.max(1) };
                if first_old > f.old.next {
                    // atlanan satırlar: yalnız temel görünümden doğrulanabilir
                    let skip = first_old - f.old.next;
                    match &f.base {
                        Some(bb) if (first_old as usize) <= f.base_lines.len() + 1 => {
                            let from = f.base_lines.get(f.old.next as usize - 1).copied().unwrap_or(bb.len());
                            let to = f.base_lines.get(first_old as usize - 1).copied().unwrap_or(bb.len());
                            let mut discard = Vec::new();
                            f.old.feed(&bb[from..to], &mut discard);
                            f.new.feed(&bb[from..to], &mut discard);
                            f.old.next = first_old;
                            f.new.next += skip;
                        }
                        _ => {
                            f.old = Side::new(tok, lang, lang_st, Status::Unknown);
                            f.new = Side::new(tok, lang, lang_st, Status::Unknown);
                            f.old.active = old_on;
                            f.new.active = new_on;
                            f.old.next = first_old;
                            f.new.next = first_new;
                        }
                    }
                }
                if f.new.next != first_new && f.new.active {
                    // tutarsız numaralandırma: yeni taraf varsayıma düşer
                    f.new.st = Status::Unknown;
                    f.new.next = first_new;
                }
                f.old_rem = b;
                f.new_rem = d;
                f.in_hunk = b > 0 || d > 0;
                f.last_kind = None;
            } else {
                meta.kind = LineKind::Unsupported;
                out.files[fi].supported = false;
                generic(&mut out, section::UNSUPPORTED);
            }
        } else if body {
            // combined gövde ya da beklenmeyen satır: dış yüzey kayıpsız, desteklenmiyor
            let f = cur.as_mut().unwrap();
            if !f.combined {
                f.in_hunk = false;
            }
            meta.kind = LineKind::Unsupported;
            out.files[f.idx as usize].supported = false;
            generic(&mut out, section::UNSUPPORTED);
        } else {
            // dosya başlıkları
            let s = String::from_utf8_lossy(line);
            let new_file = |out: &mut DiffEncoding, cur: &mut Option<FileState>, old: Option<String>, new: Option<String>| {
                let path = new.clone().or_else(|| old.clone()).unwrap_or_default();
                let (lang, lang_st) = Lang::from_path(&path).unwrap_or((Lang::Generic, Status::Ambiguous));
                let idx = out.files.len() as u32;
                out.files.push(DiffFile { old_path: old.clone(), new_path: new, lang, lang_st, supported: true, ..Default::default() });
                let based = old.as_deref().and_then(|p| base.old_file(p)).map(|b| b.to_vec());
                let base_lines = based.as_deref().map(line_starts).unwrap_or_default();
                let mut os = Side::new(tok, lang, lang_st, Status::Known);
                let mut ns = Side::new(tok, lang, lang_st, Status::Known);
                os.active = old.is_some();
                ns.active = out.files[idx as usize].new_path.is_some();
                *cur = Some(FileState {
                    idx,
                    old: os,
                    new: ns,
                    base: based,
                    base_lines,
                    old_rem: 0,
                    new_rem: 0,
                    in_hunk: false,
                    combined: false,
                    last_kind: None,
                });
            };
            if let Some(rest) = s.strip_prefix("diff --git ") {
                let mut it = rest.trim_end().splitn(2, " b/");
                let old = it.next().and_then(strip_path);
                let new = it.next().map(|p| p.to_string());
                new_file(&mut out, &mut cur, old, new);
                pending_old = None;
            } else if let Some(p) = s.strip_prefix("--- ") {
                pending_old = Some(p.to_string());
            } else if let Some(p) = s.strip_prefix("+++ ") {
                let old = pending_old.take().and_then(|o| strip_path(&o));
                let new = strip_path(p);
                let reuse = cur.as_ref().is_some_and(|f| out.files[f.idx as usize].hunks == 0 && out.files[f.idx as usize].old_path.as_deref().map(strip_path) == old.as_deref().map(|o| Some(o.to_string())));
                if reuse {
                    // `diff --git` başlığının dosyası: yolları kesinleştir
                    let f = cur.as_mut().unwrap();
                    let fi = f.idx as usize;
                    f.old.active = old.is_some();
                    f.new.active = new.is_some();
                    if old.is_none() {
                        f.base = None;
                        f.base_lines.clear();
                    }
                    out.files[fi].old_path = old;
                    out.files[fi].new_path = new;
                } else {
                    new_file(&mut out, &mut cur, old, new);
                }
            } else if let Some(f) = cur.as_ref() {
                let fi = f.idx as usize;
                if s.starts_with("rename from ") || s.starts_with("rename to ") || s.starts_with("copy from ") || s.starts_with("copy to ") {
                    out.files[fi].rename = true;
                } else if s.starts_with("Binary files ") || s.starts_with("GIT binary patch") {
                    out.files[fi].binary = true;
                    out.files[fi].supported = false;
                }
            }
            meta.file = cur.as_ref().map(|f| f.idx);
            generic(&mut out, section::HEADER);
        }
        meta.tok_end = out.ids.len() as u32;
        out.lines.push(meta);
        at = end;
    }
    debug_assert_eq!(out.ids.len(), out.section.len());
    out
}

/// Tek dosyalık unified diff'i eski içeriğe uygular (eğitim dışı denetleyici).
pub fn apply_unified(old: &[u8], diff: &[u8]) -> Result<Vec<u8>, String> {
    let starts = line_starts(old);
    let old_line = |i: usize| -> &[u8] {
        let a = starts[i];
        let b = starts.get(i + 1).copied().unwrap_or(old.len());
        &old[a..b]
    };
    let n_old = if old.is_empty() { 0 } else { starts.len() };
    let mut out = Vec::with_capacity(old.len() + diff.len());
    let mut next = 0usize; // 0 tabanlı sıradaki eski satır
    let mut at = 0usize;
    let mut last_new_line_end: Option<usize> = None;
    let mut last_kind = b' ';
    let (mut rem_old, mut rem_new) = (0u32, 0u32);
    while at < diff.len() {
        let end = diff[at..].iter().position(|&c| c == b'\n').map_or(diff.len(), |p| at + p + 1);
        let line = &diff[at..end];
        at = end;
        if rem_old > 0 || rem_new > 0 {
            if line.is_empty() {
                return Err("boş gövde satırı".into());
            }
            let content = &line[1..];
            match line[0] {
                b' ' => {
                    if next >= n_old || old_line(next) != content {
                        return Err(format!("bağlam uyuşmuyor (eski satır {})", next + 1));
                    }
                    out.extend_from_slice(content);
                    last_new_line_end = Some(out.len());
                    next += 1;
                    rem_old -= 1;
                    rem_new -= 1;
                }
                b'-' => {
                    if next >= n_old || old_line(next) != content {
                        return Err(format!("silinen satır uyuşmuyor (eski satır {})", next + 1));
                    }
                    next += 1;
                    rem_old -= 1;
                }
                b'+' => {
                    out.extend_from_slice(content);
                    last_new_line_end = Some(out.len());
                    rem_new -= 1;
                }
                _ => return Err("beklenmeyen gövde satırı".into()),
            }
            last_kind = line[0];
            continue;
        }
        if line.starts_with(b"\\ ") {
            if matches!(last_kind, b' ' | b'+') && last_new_line_end == Some(out.len()) && out.last() == Some(&b'\n') {
                out.pop();
            }
            continue;
        }
        if line.starts_with(b"@@") {
            let (a, b, _c, d) = parse_hunk_header(line).ok_or("hunk başlığı okunamadı")?;
            let first = if b == 0 { a as usize } else { a as usize - 1 };
            if first < next || first > n_old {
                return Err("hunk sırası geçersiz".into());
            }
            for i in next..first {
                out.extend_from_slice(old_line(i));
            }
            next = first;
            rem_old = b;
            rem_new = d;
        }
    }
    for i in next..n_old {
        out.extend_from_slice(old_line(i));
    }
    Ok(out)
}

fn split_lines(b: &[u8]) -> Vec<&[u8]> {
    if b.is_empty() {
        return Vec::new();
    }
    let s = line_starts(b);
    (0..s.len()).map(|i| &b[s[i]..s.get(i + 1).copied().unwrap_or(b.len())]).collect()
}

/// İki içerik arasında unified diff üretir (satır LCS; büyük girdide tek hunk).
pub fn unified_diff(old_path: &str, new_path: &str, old: &[u8], new: &[u8], context: usize) -> Vec<u8> {
    let a = split_lines(old);
    let b = split_lines(new);
    // ortak önek/sonek, ortası LCS
    let mut p = 0;
    while p < a.len() && p < b.len() && a[p] == b[p] {
        p += 1;
    }
    let mut s = 0;
    while s < a.len() - p && s < b.len() - p && a[a.len() - 1 - s] == b[b.len() - 1 - s] {
        s += 1;
    }
    let (am, bm) = (&a[p..a.len() - s], &b[p..b.len() - s]);
    // işlemler: (tür, eski idx, yeni idx)
    let mut ops: Vec<(u8, usize, usize)> = (0..p).map(|i| (b' ', i, i)).collect();
    if am.len().saturating_mul(bm.len()) <= 4_000_000 {
        let (n, m) = (am.len(), bm.len());
        let mut dp = vec![0u32; (n + 1) * (m + 1)];
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                dp[i * (m + 1) + j] = if am[i] == bm[j] { dp[(i + 1) * (m + 1) + j + 1] + 1 } else { dp[(i + 1) * (m + 1) + j].max(dp[i * (m + 1) + j + 1]) };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < n || j < m {
            if i < n && j < m && am[i] == bm[j] {
                ops.push((b' ', p + i, p + j));
                i += 1;
                j += 1;
            } else if j < m && (i == n || dp[i * (m + 1) + j + 1] >= dp[(i + 1) * (m + 1) + j]) {
                ops.push((b'+', p + i, p + j));
                j += 1;
            } else {
                ops.push((b'-', p + i, p + j));
                i += 1;
            }
        }
    } else {
        ops.extend((0..am.len()).map(|i| (b'-', p + i, p)));
        ops.extend((0..bm.len()).map(|j| (b'+', p + am.len(), p + j)));
    }
    ops.extend((0..s).map(|k| (b' ', a.len() - s + k, b.len() - s + k)));
    let mut out = format!("--- a/{old_path}\n+++ b/{new_path}\n").into_bytes();
    let changed: Vec<usize> = ops.iter().enumerate().filter(|(_, o)| o.0 != b' ').map(|(i, _)| i).collect();
    let mut k = 0;
    while k < changed.len() {
        let lo = changed[k].saturating_sub(context);
        let mut hi = changed[k];
        while k < changed.len() && changed[k] <= hi + 2 * context {
            hi = changed[k];
            k += 1;
        }
        let hi = (hi + context + 1).min(ops.len());
        let seg = &ops[lo..hi];
        let old_n = seg.iter().filter(|o| o.0 != b'+').count();
        let new_n = seg.iter().filter(|o| o.0 != b'-').count();
        let old_start = if old_n == 0 { seg[0].1 } else { seg.iter().find(|o| o.0 != b'+').unwrap().1 + 1 };
        let new_start = if new_n == 0 { seg[0].2 } else { seg.iter().find(|o| o.0 != b'-').unwrap().2 + 1 };
        out.extend_from_slice(format!("@@ -{old_start},{old_n} +{new_start},{new_n} @@\n").as_bytes());
        for &(t, i, j) in seg {
            let l = if t == b'+' { b[j] } else { a[i] };
            out.push(t);
            out.extend_from_slice(l);
            if !l.ends_with(b"\n") {
                out.extend_from_slice(b"\n\\ No newline at end of file\n");
            }
        }
    }
    out
}
