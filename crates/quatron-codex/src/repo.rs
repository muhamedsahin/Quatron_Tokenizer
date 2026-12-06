//! Depo bağlamı: çapraz dosya imzaları ve örnek manifesti (`codex-repo-v1`).
//!
//! Temel belge tokenizer'ına depo taraması eklenmez: örnekleyici, **dondurulmuş bir depo
//! görünümünden** ([`RepoView`]: revizyon anlık görüntüsü + kaydedilmemiş açık tamponlar)
//! görünür kaynakları seçip bir [`Manifest`] ile kaydeder. Her kaynak kendi baytları ve kendi
//! lexer durumuyla açılır. Hedef dosya imleçte kesilir (`commit`): istem kimlikleri gizli
//! devamdan bağımsızdır.
//!
//! * **İki zaman ekseni:** depo görünümü isteğin bildiği revizyondur (sonraki revizyon, yeni
//!   test sonucu ya da sonradan eklenen imza bu görünüme giremez); model zamanı manifestteki
//!   gösterim sırasıdır.
//! * **Seçim:** görünür önekten türetilen tanımlayıcılar, görünümdeki diğer dosyaların
//!   imzalarıyla eşleştirilir ([`Policy::Retrieved`]); karşılaştırma kolları yalnız hedef,
//!   açıkça içe aktarılan dosyalar ve aynı bütçede ilgisiz imzalar (kontrol) kullanır.
//! * Dosya yolu modele verilecekse (`show_paths`) açık içerik olarak kodlanır; nesne hash'i,
//!   gelecekteki diff başlığı ya da hedef uzunluğu kendiliğinden kanal olmaz.

use crate::encoder::{Doc, Tokenizer};
use crate::hash::{sha256_hex, Digest};
use crate::lang::Lang;
use crate::lexer::{Lexer, NullSink};
use crate::observe::Row;
use crate::registry::{region, Status};
use crate::stream::{Stream, StreamOptions};
use crate::vocab::EOT;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

pub const REPO_PROFILE: &str = "codex-repo-v1";
/// Kaynaklar arası ayırıcı kontrol (`<sep>`).
pub const SEP: u32 = 5;

/// Dondurulmuş depo görünümü.
#[derive(Clone, Debug, Default)]
pub struct RepoView {
    pub rev: String,
    files: BTreeMap<String, Vec<u8>>,
    overlays: BTreeMap<String, Vec<u8>>,
}

impl RepoView {
    pub fn new(rev: &str) -> RepoView {
        RepoView { rev: rev.to_string(), ..Default::default() }
    }
    pub fn insert(&mut self, path: &str, bytes: &[u8]) {
        self.files.insert(path.to_string(), bytes.to_vec());
    }
    /// Kaydedilmemiş açık tampon (görünümdeki dosyanın üzerine yazar).
    pub fn overlay(&mut self, path: &str, bytes: &[u8]) {
        self.overlays.insert(path.to_string(), bytes.to_vec());
    }
    pub fn get(&self, path: &str) -> Option<&[u8]> {
        self.overlays.get(path).or_else(|| self.files.get(path)).map(|v| &v[..])
    }
    pub fn paths(&self) -> Vec<&str> {
        let mut s: BTreeSet<&str> = self.files.keys().map(|k| k.as_str()).collect();
        s.extend(self.overlays.keys().map(|k| k.as_str()));
        s.into_iter().collect()
    }
    /// Görünümün içerik özeti (sıralı yol + içerik SHA-256).
    pub fn content_hash(&self) -> String {
        self.visible_hash(None)
    }
    /// Örneğin görebildiği içeriğin özeti: hedef dosyanın yalnız imleçten önceki baytları
    /// sayılır (gizli devam manifest kimliğine sızmaz).
    pub fn visible_hash(&self, target: Option<(&str, usize)>) -> String {
        let mut d = Digest::new();
        d.str(REPO_PROFILE).str(&self.rev);
        for p in self.paths() {
            let b = self.get(p).unwrap();
            match target {
                Some((t, cur)) if t == p => d.str(p).str("cursor").u64(cur as u64).str(&sha256_hex(&b[..cur.min(b.len())])),
                _ => d.str(p).str(&sha256_hex(b)),
            };
        }
        d.finish_hex()
    }
}

/// Bir bildirimin imzası.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Signature {
    pub path: String,
    pub name: String,
    pub kind: String,
    /// Dosyadaki yarı açık bayt aralığı (imza metni; gövde hariç).
    pub start: u64,
    pub end: u64,
}

fn ident_at(s: &[u8]) -> Option<&[u8]> {
    let n = s.iter().take_while(|&&c| c == b'_' || c.is_ascii_alphanumeric() || c >= 0x80).count();
    (n > 0 && !s[0].is_ascii_digit()).then(|| &s[..n])
}

fn strip_words<'a>(mut s: &'a [u8], words: &[&str]) -> &'a [u8] {
    loop {
        let mut hit = false;
        for w in words {
            if s.starts_with(w.as_bytes()) && s.get(w.len()).is_some_and(|c| c.is_ascii_whitespace()) {
                s = s[w.len()..].trim_ascii_start();
                hit = true;
            }
        }
        if !hit {
            return s;
        }
    }
}

/// Satır başı bildirim kalıbı → (tür, ad).
fn decl(lang: Lang, line: &[u8]) -> Option<(&'static str, Vec<u8>)> {
    let t = line.trim_ascii_start();
    match lang {
        Lang::Rust => {
            let t = strip_words(t, &["pub", "pub(crate)", "pub(super)", "async", "unsafe", "const", "extern", "default"]);
            for (kw, kind) in [("fn", "fn"), ("struct", "struct"), ("enum", "enum"), ("trait", "trait"), ("type", "type"), ("mod", "mod"), ("static", "static")] {
                if let Some(r) = t.strip_prefix(kw.as_bytes()) {
                    if r.first().is_some_and(|c| *c == b' ') {
                        return ident_at(r.trim_ascii_start()).map(|n| (kind, n.to_vec()));
                    }
                }
            }
            None
        }
        Lang::Python => {
            let t = strip_words(t, &["async"]);
            for (kw, kind) in [("def", "def"), ("class", "class")] {
                if let Some(r) = t.strip_prefix(kw.as_bytes()) {
                    if r.first() == Some(&b' ') {
                        return ident_at(r.trim_ascii_start()).map(|n| (kind, n.to_vec()));
                    }
                }
            }
            None
        }
        Lang::TypeScript | Lang::JavaScript => {
            let t = strip_words(t, &["export", "default", "declare", "async", "abstract"]);
            for (kw, kind) in [("function", "function"), ("class", "class"), ("interface", "interface"), ("type", "type"), ("enum", "enum")] {
                if let Some(r) = t.strip_prefix(kw.as_bytes()) {
                    if r.first().is_some_and(|c| *c == b' ' || *c == b'*') {
                        return ident_at(r.trim_start_matches_star()).map(|n| (kind, n.to_vec()));
                    }
                }
            }
            for kw in ["const", "let"] {
                if let Some(r) = t.strip_prefix(kw.as_bytes()) {
                    let r = r.trim_ascii_start();
                    if let Some(n) = ident_at(r) {
                        let rest = &r[n.len()..];
                        if rest.windows(2).any(|w| w == b"=>") || rest.trim_ascii_start().starts_with(b"= function") {
                            return Some(("function", n.to_vec()));
                        }
                    }
                }
            }
            None
        }
        Lang::C | Lang::Cpp => {
            if line.first().map_or(true, |c| c.is_ascii_whitespace()) || t.starts_with(b"#") || t.starts_with(b"return") {
                return None;
            }
            let p = t.iter().position(|&c| c == b'(')?;
            let head = t[..p].trim_ascii_end();
            let start = head.iter().rposition(|&c| !(c == b'_' || c.is_ascii_alphanumeric())).map_or(0, |i| i + 1);
            let name = &head[start..];
            const KW: [&[u8]; 8] = [b"if", b"for", b"while", b"switch", b"return", b"sizeof", b"do", b"else"];
            // Tanım ya da prototip (`;` ile biten başlık bildirimleri dahil); `=` içeren
            // dosya kapsamı ilklendirmeleri ve denetim sözcükleri imza değildir.
            let typeish = head.iter().all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b' ' | b'\t' | b'*' | b'&' | b':' | b'<' | b'>' | b','));
            (start > 0 && typeish && ident_at(name).is_some() && !KW.contains(&name)).then(|| ("function", name.to_vec()))
        }
        _ => None,
    }
}

trait TrimStar {
    fn trim_start_matches_star(&self) -> &[u8];
}
impl TrimStar for [u8] {
    fn trim_start_matches_star(&self) -> &[u8] {
        let mut s = self.trim_ascii_start();
        while let Some(r) = s.strip_prefix(b"*") {
            s = r.trim_ascii_start();
        }
        s
    }
}

/// Dosyadaki bildirim imzaları. Yalnız **kod bölgesinde** başlayan satırlar incelenir (lexer
/// durumuyla: yorum/string içindeki benzer metin imza sayılmaz). İmza, gövde açılışına (`{`,
/// `:` (Python)) ya da `;`'e dek sürer; parantezler en çok 8 satır boyunca dengelenir.
pub fn extract_signatures(path: &str, bytes: &[u8]) -> Vec<Signature> {
    let Some((lang, st)) = Lang::from_path(path) else { return Vec::new() };
    let mut lx = Lexer::new(lang, st, crate::lexer::LexConfig::default());
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        let end = bytes[at..].iter().position(|&c| c == b'\n').map_or(bytes.len(), |p| at + p + 1);
        let in_code = matches!(lx.region().0, region::CODE);
        if in_code {
            if let Some((kind, name)) = decl(lang, &bytes[at..end]) {
                let indent = bytes[at..end].iter().take_while(|c| c.is_ascii_whitespace() && **c != b'\n').count();
                let s0 = at + indent;
                let mut depth = 0i32;
                let mut e = s0;
                let limit = {
                    let mut l = end;
                    for _ in 0..8 {
                        if l >= bytes.len() {
                            break;
                        }
                        l = bytes[l..].iter().position(|&c| c == b'\n').map_or(bytes.len(), |p| l + p + 1);
                    }
                    l
                };
                while e < limit {
                    let c = bytes[e];
                    match c {
                        b'(' | b'[' | b'<' => depth += 1,
                        b')' | b']' | b'>' => depth -= 1,
                        b'{' | b';' if depth <= 0 => break,
                        b':' if depth <= 0 && lang == Lang::Python && kind != "type" => {
                            e += 1;
                            break;
                        }
                        b'\n' if depth <= 0 && e + 1 >= end => break,
                        _ => {}
                    }
                    e += 1;
                }
                let sig_end = s0 + bytes[s0..e].trim_ascii_end().len();
                out.push(Signature { path: path.to_string(), name: String::from_utf8_lossy(&name).into_owned(), kind: kind.into(), start: s0 as u64, end: sig_end as u64 });
            }
        }
        lx.feed_all(&bytes[at..end], &mut NullSink);
        at = end;
    }
    out
}

/// Bağlam seçim politikası (eşit istem bütçesinde karşılaştırılan dört kol).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Policy {
    TargetOnly,
    Imports,
    Retrieved,
    /// Aynı bütçede, görünür önekle eşleşmeyen imzalar.
    Control,
}

/// Manifestteki görünür kaynak.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SourceRef {
    pub path: String,
    pub start: u64,
    pub end: u64,
    pub order: u32,
    /// Seçim gerekçesi (ör. eşleşen tanımlayıcı); modele gösterilmez.
    pub why: String,
}

/// Örnek manifesti.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Manifest {
    pub profile: String,
    pub task_id: String,
    pub base_rev: String,
    pub view_hash: String,
    pub policy: Policy,
    pub budget_bytes: usize,
    pub sources: Vec<SourceRef>,
    pub target_path: String,
    pub cursor: u64,
    pub show_paths: bool,
}

fn identifiers(b: &[u8]) -> Vec<(usize, String)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'_' || b[i].is_ascii_alphabetic() {
            let n = ident_at(&b[i..]).map_or(1, |x| x.len());
            v.push((i, String::from_utf8_lossy(&b[i..i + n]).into_owned()));
            i += n;
        } else {
            i += 1;
        }
    }
    v
}

fn imports(lang: Lang, prefix: &[u8], view: &RepoView, target: &str) -> Vec<String> {
    let dir = target.rsplit_once('/').map_or("", |x| x.0);
    let mut out = Vec::new();
    for line in prefix.split(|&c| c == b'\n') {
        let t = String::from_utf8_lossy(line.trim_ascii());
        let cands: Vec<String> = match lang {
            Lang::TypeScript | Lang::JavaScript => t.split(['"', '\'']).nth(1).filter(|_| t.starts_with("import ")).map(|m| {
                let m = m.trim_start_matches("./");
                vec![format!("{dir}/{m}.ts"), format!("{dir}/{m}.js"), format!("{dir}/{m}.tsx"), format!("{dir}/{m}")]
            }).unwrap_or_default(),
            Lang::Python => {
                let m = t.strip_prefix("from ").or_else(|| t.strip_prefix("import ")).and_then(|r| r.split_whitespace().next()).unwrap_or("");
                if m.is_empty() { vec![] } else { let p = m.replace('.', "/"); vec![format!("{p}.py"), format!("{dir}/{p}.py")] }
            }
            Lang::Rust => t.strip_prefix("use crate::").or_else(|| t.strip_prefix("mod ")).map(|r| {
                let m = r.split([':', ';', ' ', '{']).next().unwrap_or("");
                vec![format!("{dir}/{m}.rs"), format!("src/{m}.rs"), format!("{dir}/{m}/mod.rs")]
            }).unwrap_or_default(),
            _ => vec![],
        };
        for c in cands {
            let c = c.trim_start_matches('/').to_string();
            if c != target && view.get(&c).is_some() && !out.contains(&c) {
                out.push(c);
            }
        }
    }
    out
}

/// Görünür önekten bağlam seçer. Yalnız `view` okunur (sonraki revizyonlar görünmez); çıktı
/// deterministiktir (sıra: eşleşen tanımlayıcının görünür önekteki son konumu, yol, konum).
pub fn select_context(view: &RepoView, task_id: &str, target: &str, cursor: usize, budget_bytes: usize, policy: Policy, show_paths: bool) -> Manifest {
    let index = SigIndex::build(view);
    select_context_with(view, &index, task_id, target, cursor, budget_bytes, policy, show_paths)
}

/// Dondurulmuş görünümün imza dizini (görünüm başına bir kez kurulur; aynı görünümden çok
/// örnek seçerken yeniden lex maliyetini kaldırır). Dizin görünümün `content_hash`'ine bağlıdır.
#[derive(Clone, Debug)]
pub struct SigIndex {
    pub view_hash: String,
    /// (yol, başlangıç) sıralı.
    pub sigs: Vec<Signature>,
}

impl SigIndex {
    pub fn build(view: &RepoView) -> SigIndex {
        let mut sigs: Vec<Signature> = view.paths().into_iter().flat_map(|p| extract_signatures(p, view.get(p).unwrap())).collect();
        sigs.sort_by(|a, b| (&a.path, a.start).cmp(&(&b.path, b.start)));
        SigIndex { view_hash: view.content_hash(), sigs }
    }
}

/// [`select_context`] ile aynı; önceden kurulmuş dizinle. Dizin başka bir görünüme aitse
/// panikler (yanlış revizyonun imzaları sessizce kullanılamaz).
#[allow(clippy::too_many_arguments)]
pub fn select_context_with(view: &RepoView, index: &SigIndex, task_id: &str, target: &str, cursor: usize, budget_bytes: usize, policy: Policy, show_paths: bool) -> Manifest {
    assert_eq!(index.view_hash, view.content_hash(), "imza dizini bu görünüme ait değil");
    let tb = view.get(target).unwrap_or(&[]);
    let prefix = &tb[..cursor.min(tb.len())];
    let lang = Lang::from_path(target).map_or(Lang::Generic, |x| x.0);
    let mut sources = Vec::new();
    let mut used = 0usize;
    let mut push = |sources: &mut Vec<SourceRef>, path: &str, a: u64, b: u64, why: String| -> bool {
        let n = (b - a) as usize + if show_paths { path.len() + 12 } else { 0 };
        if used + n > budget_bytes {
            return false;
        }
        used += n;
        let order = sources.len() as u32;
        sources.push(SourceRef { path: path.to_string(), start: a, end: b, order, why });
        true
    };
    match policy {
        Policy::TargetOnly => {}
        Policy::Imports => {
            for p in imports(lang, prefix, view, target) {
                let n = view.get(&p).unwrap().len() as u64;
                if !push(&mut sources, &p, 0, n, "import".into()) {
                    break;
                }
            }
        }
        Policy::Retrieved | Policy::Control => {
            let ids = identifiers(prefix);
            let mut last: BTreeMap<String, usize> = BTreeMap::new();
            for (pos, name) in ids.iter().rev().take(256) {
                last.entry(name.clone()).or_insert(*pos);
            }
            let sigs = index.sigs.iter().filter(|s| s.path != target).cloned();
            let mut ranked: Vec<(usize, Signature)> = if policy == Policy::Retrieved {
                sigs.into_iter().filter_map(|s| last.get(&s.name).map(|&p| (usize::MAX - p, s))).collect()
            } else {
                sigs.into_iter().filter(|s| !last.contains_key(&s.name)).enumerate().collect()
            };
            ranked.sort_by(|a, b| (a.0, &a.1.path, a.1.start).cmp(&(b.0, &b.1.path, b.1.start)));
            for (_, s) in ranked {
                let why = if policy == Policy::Retrieved { format!("tanımlayıcı:{}", s.name) } else { "kontrol".into() };
                if !push(&mut sources, &s.path, s.start, s.end, why) {
                    break;
                }
            }
        }
    }
    Manifest {
        profile: REPO_PROFILE.into(),
        task_id: task_id.into(),
        base_rev: view.rev.clone(),
        view_hash: view.visible_hash(Some((target, cursor))),
        policy,
        budget_bytes,
        sources,
        target_path: target.into(),
        cursor: cursor as u64,
        show_paths,
    }
}

/// Token bölümleri.
pub mod part {
    pub const PATH: u8 = 0;
    pub const SOURCE: u8 = 1;
    pub const SEP: u8 = 2;
    pub const PROMPT: u8 = 3;
    pub const TARGET: u8 = 4;
    pub const END: u8 = 5;
}

/// Kodlanmış depo bağlamı örneği.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoExample {
    pub ids: Vec<u32>,
    pub part: Vec<u8>,
    /// Token başına kaynak sırası (`-1`: hedef/ayırıcı).
    pub source_of: Vec<i32>,
    pub loss_mask: Vec<u8>,
    pub prompt_len: usize,
    /// Hedef dosyanın imleçten önceki (görünür) kimlikleri ve gizli devamın kimlikleri.
    pub target_prefix_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    /// Hedef dosyanın nedensel kanal satırları (gözlemci yalnız hedef dosyanın kimliklerini
    /// görür): görünür önek ve gizli devam tokenları için.
    pub prefix_rows: Vec<Row>,
    pub target_rows: Vec<Row>,
}

/// Manifesti kodlar: `[yol?] kaynak <sep> … [yol?] hedef_önek | hedef_devam <eot>`.
/// Her kaynak kendi dil lexer'ıyla açılır (aralık dosya başından değilse durum Ambiguous).
/// Hedef imleçte kesilir; `target_len` bayt gizli devam kayıp maskesiyle eklenir.
pub fn encode_repo_example(tok: &Tokenizer, view: &RepoView, m: &Manifest, target_len: usize) -> RepoExample {
    let mut ex = RepoExample {
        ids: vec![],
        part: vec![],
        source_of: vec![],
        loss_mask: vec![],
        prompt_len: 0,
        target_prefix_ids: vec![],
        target_ids: vec![],
        prefix_rows: vec![],
        target_rows: vec![],
    };
    let add = |ex: &mut RepoExample, ids: &[u32], part: u8, src: i32, loss: u8| {
        ex.ids.extend_from_slice(ids);
        ex.part.extend(std::iter::repeat(part).take(ids.len()));
        ex.source_of.extend(std::iter::repeat(src).take(ids.len()));
        ex.loss_mask.extend(std::iter::repeat(loss).take(ids.len()));
    };
    let header = |p: &str| tok.encode_doc_ids(Doc { lang: Lang::Generic, lang_st: Status::Known, bytes: format!("// path: {p}\n").as_bytes() });
    for s in &m.sources {
        let b = view.get(&s.path).unwrap_or(&[]);
        let (a, e) = ((s.start as usize).min(b.len()), (s.end as usize).min(b.len()));
        let (lang, st) = Lang::from_path(&s.path).unwrap_or((Lang::Generic, Status::Ambiguous));
        let st = if a == 0 { st } else { st.weaker(Status::Ambiguous) };
        if m.show_paths {
            add(&mut ex, &header(&s.path), part::PATH, s.order as i32, 0);
        }
        let mut bytes = b[a..e].to_vec();
        if !bytes.ends_with(b"\n") {
            bytes.push(b'\n');
        }
        add(&mut ex, &tok.encode_doc_ids(Doc { lang, lang_st: st, bytes: &bytes }), part::SOURCE, s.order as i32, 0);
        add(&mut ex, &[SEP], part::SEP, -1, 0);
    }
    let tb = view.get(&m.target_path).unwrap_or(&[]);
    let cur = (m.cursor as usize).min(tb.len());
    let (lang, st) = Lang::from_path(&m.target_path).unwrap_or((Lang::Generic, Status::Ambiguous));
    if m.show_paths {
        add(&mut ex, &header(&m.target_path), part::PATH, -1, 0);
    }
    let mut stream = Stream::new(tok, lang, st, StreamOptions::default());
    let mut pre = Vec::new();
    stream.push_bytes(&tb[..cur], &mut pre).expect("akış");
    stream.commit(&mut pre).expect("akış");
    add(&mut ex, &pre, part::PROMPT, -1, 0);
    ex.prompt_len = ex.ids.len();
    let mut mid = Vec::new();
    stream.push_bytes(&tb[cur..(cur + target_len).min(tb.len())], &mut mid).expect("akış");
    stream.finish_document(&mut mid).expect("akış");
    add(&mut ex, &mid, part::TARGET, -1, 1);
    add(&mut ex, &[EOT], part::END, -1, 1);
    let mut obs = Stream::new(tok, lang, st, StreamOptions::default());
    ex.prefix_rows = pre.iter().map(|&id| obs.observe_token(id).row).collect();
    ex.target_rows = mid.iter().map(|&id| obs.observe_token(id).row).collect();
    ex.target_prefix_ids = pre;
    ex.target_ids = mid;
    ex
}
