//! Tek dev dosyada paralel tarama (`codex-par-v1`).
//!
//! Bir bloğun başındaki tırnağın string açıp açmadığı önceki bloğa bağlıdır; bu yüzden bloklar
//! doğrudan bağımsız kodlanamaz. Yöntem (spekülatif tarama + tam durum eşitlemesi):
//!
//! 1. Dosya `chunk_bytes` boyunda bloklara bölünür (varsayılan: satır başına hizalı; doğruluk
//!    hizalamaya bağlı değildir).
//! 2. **Tahmin (paralel + seri bileşik):** her blok önce yalnız lexer ile "temiz üst düzey"
//!    tahmininden taranır; blok sonu durumu ve boş yığında eşleşmeyen kapanış sayısı bloğun
//!    yığın etkisidir; girinti kararı verilen satırların en küçük genişliği `m` de girinti
//!    yığınının etkisidir (`{t ∈ I : t < m} ++ blok sonu girinti yığını`; alttaki yığında satır
//!    devamı ayracı açıksa gerçek lexer girinti kararı vermez, yığın aynen kalır). Etkiler soldan sağa
//!    bileşiklenerek her blok başı için yığınları (ayraç derinliği, gömülü ifade çerçeveleri,
//!    girinti düzeyleri) doğru tahmin edilmiş bir başlangıç durumu kurulur:
//!    dev JSON, küçültülmüş JS ya da `impl`/`class` içindeki kod gibi tamamen iç içe dosyalar
//!    da paralelleşir.
//! 3. **Paralel spekülasyon:** blok 0 gerçek başlangıç durumundan, diğerleri tahminden tam
//!    (lexer + BPE) taranır; her blok için kimlikler ve blok içi göreli konumlarda (64, 128, …,
//!    4096, sonra her `every` bayt) kanonik lexer anahtarları saklanır.
//! 4. **Seri dikiş:** gerçek lexer blok sınırından ileri yürütülür; ilk spekülatif checkpoint'te
//!    anahtar **tam eşitse** (aynı metin üzerinde: tam lexical/BPE durumu, bekleyen parça başlangıcı,
//!    64 baytlık halka) bloğun o noktadan sonraki kimlikleri aynen alınır ve blok sonu durumu
//!    kimlik/`opens` kaydırmasıyla gerçek duruma yeniden tabanlanır. Hiçbir checkpoint eşitlenmezse
//!    blok seri olarak taranır (ör. blok başında açık kalan dev string/yorum).
//!
//! Eşitlik anahtar karşılaştırmasıyla (hash değil) yapıldığından sonuç **seri kodlamayla bit
//! düzeyinde aynıdır**; blok sınırlarındaki kanonik checkpoint'ler de seri lexer'ınkilerle aynıdır
//! ([`serial_checkpoints`] ile doğrulanır).

use crate::encoder::{Doc, Tokenizer};
use crate::lexer::{Frame, Lexer, NullSink};
use crate::segment::{IdsSink, PieceSink};
use rayon::prelude::*;
use serde::Serialize;
use std::time::Instant;

pub const PAR_PROFILE: &str = "codex-par-v1";

/// Paralel tarama ayarları.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ParConfig {
    /// Hedef blok boyu (bayt).
    pub chunk_bytes: usize,
    /// İlk 4 KiB'den sonra spekülatif checkpoint aralığı.
    pub every: usize,
    /// Blok sınırını sonraki satır başına kaydır (en çok 4 KiB ileri bakılır).
    pub align_lines: bool,
    /// Başlangıç durumu tahmin stratejisi.
    pub strategy: Strategy,
}

/// Blok başı durum tahmini.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Strategy {
    /// Her blok "temiz üst düzey" tahmininden (tek geçiş). Üst düzeyi sık olan kodda en hızlısı;
    /// tamamen iç içe dosyalarda (dev JSON, IIFE paketi) seri yedeğe düşer.
    Fresh,
    /// Önce yalnız-lexer geçişi, yığın etkileri bileşiklenir, sonra tam spekülasyon (iki geçiş).
    Compose,
    /// Önce temiz tahminle tam spekülasyon; blok başındaki bağlamı (ayraç/girinti) blok boyunca
    /// açık kalan bloklar, ilk geçişin blok sonu durumlarından bileşik tahminle yeniden taranır.
    Auto,
}

impl Default for ParConfig {
    fn default() -> Self {
        ParConfig { chunk_bytes: 1 << 20, every: 4096, align_lines: true, strategy: Strategy::Auto }
    }
}

/// Konum/kimlik/`opens` tabanlı kanonik checkpoint (karşılaştırma için).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonCheckpoint {
    pub pos: u64,
    pub next_uid: u64,
    pub opens: u64,
    pub key: Lexer,
}

impl CanonCheckpoint {
    fn of(lx: &Lexer) -> CanonCheckpoint {
        CanonCheckpoint { pos: lx.pos(), next_uid: lx.next_uid(), opens: lx.opens(), key: lx.sync_key() }
    }
}

/// Paralel taramanın maliyet ve yeniden kullanım ölçüleri.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ParReport {
    pub profile: &'static str,
    pub bytes: u64,
    pub chunks: usize,
    pub threads: usize,
    /// Spekülatif sonucu benimsenen blok sayısı (blok 0 hariç).
    pub adopted: usize,
    /// Tamamen seri yeniden taranan blok sayısı.
    pub fallback: usize,
    /// Dikişte seri taranan toplam bayt.
    pub stitch_bytes: u64,
    /// Benimsenen bloklarda sınırdan eşitlenen checkpoint'e uzaklık (bayt): en büyük.
    pub max_sync_distance: u64,
    /// `Auto`: bileşik tahminle yeniden taranan blok sayısı.
    pub respecced: usize,
    /// `Auto`: yeniden taranıp bileşik tahmini tutmayan, ilk (temiz tahminli) taraması
    /// benimsenen blok sayısı. Bir sınır ham string gibi bir bölgeye düşüp bileşik yığını
    /// bozduğunda sonraki blokları korur.
    pub rescued: usize,
    /// `Compose`: yalnız-lexer tahmin geçişi süresi.
    pub pass1_ms: f64,
    pub spec_ms: f64,
    /// `Auto`: yeniden tarama süresi.
    pub respec_ms: f64,
    pub stitch_ms: f64,
    pub total_ms: f64,
}

/// Paralel kodlama sonucu.
pub struct ParOutput {
    pub ids: Vec<u32>,
    /// Her iç blok sınırındaki gerçek (dikilmiş) kanonik durum.
    pub boundaries: Vec<CanonCheckpoint>,
    pub report: ParReport,
}

struct SpecCk {
    pos: u64,
    key: Lexer,
    uid: u64,
    opens: u64,
    emitted: usize,
}

struct ChunkOut {
    ids: Vec<u32>,
    cks: Vec<SpecCk>,
    end: Lexer,
}

#[inline]
fn feed(tok: &Tokenizer, lx: &mut Lexer, text: &[u8], a: u64, b: u64, ids: &mut Vec<u32>, scratch: &mut Vec<u32>) {
    if b <= a {
        return;
    }
    let mut sink = IdsSink(ids);
    let mut ps = PieceSink { vocab: tok.vocab(), cfg: tok.config().seg, src: text, base: 0, sink: &mut sink, scratch: std::mem::take(scratch) };
    lx.feed_all(&text[a as usize..b as usize], &mut ps);
    *scratch = ps.scratch;
}

fn finish(tok: &Tokenizer, lx: &mut Lexer, text: &[u8], ids: &mut Vec<u32>, scratch: Vec<u32>) {
    let mut sink = IdsSink(ids);
    let mut ps = PieceSink { vocab: tok.vocab(), cfg: tok.config().seg, src: text, base: 0, sink: &mut sink, scratch };
    lx.finish(&mut ps);
}

/// Blok sınırları (`[0, …, n]`).
pub fn chunk_bounds(text: &[u8], cfg: &ParConfig) -> Vec<u64> {
    let n = text.len();
    let c = cfg.chunk_bytes.max(1);
    let mut b = vec![0u64];
    let mut at = c;
    while at < n {
        let mut p = at;
        if cfg.align_lines {
            let end = (p + 4096).min(n);
            if let Some(off) = text[p..end].iter().position(|&x| x == b'\n') {
                p += off + 1;
            }
        }
        if p >= n {
            break;
        }
        b.push(p as u64);
        at = p + c;
    }
    b.push(n as u64);
    b
}

/// Blok içi spekülatif checkpoint göreli konumları (`< len`): halka (64 B) dolduktan sonra
/// sık, 4 KiB'den sonra her `every` bayt.
fn spec_offsets(len: u64, every: u64) -> impl Iterator<Item = u64> {
    let dense = [64u64, 128, 256, 512, 1024, 2048, 4096];
    let every = every.max(1);
    dense.into_iter().chain((1..).map(move |j| 4096 + j * every)).take_while(move |&o| o < len)
}

/// Bileşik tahmin sonucu.
pub struct Composed {
    /// `[None, G₁, …, G_{k−1}]` (blok 0 gerçek başlangıçtan taranır).
    pub guesses: Vec<Option<Lexer>>,
    /// Blok başındaki bağlam (alttaki ayraç çerçeveleri, satır devamı ya da girinti düzeyleri)
    /// blok boyunca açık kalıyor mu? Öyleyse temiz tahminli spekülasyon hiç eşitlenemez.
    pub persist: Vec<bool>,
}

/// Blok sonu durumlarından (blok 0 gerçek, diğerleri temiz tahminden) bileşik tahmin kurar.
/// `ends.len()` = `k − 1` ya da `k` (son bloğun sonu yalnız `persist` için kullanılır).
pub fn compose(ends: Vec<Lexer>, bounds: &[u64]) -> Composed {
    let k = bounds.len() - 1;
    let mut guesses: Vec<Option<Lexer>> = vec![None; k];
    let mut persist = vec![false; k];
    if k < 2 || ends.is_empty() {
        return Composed { guesses, persist };
    }
    let mut stack: Vec<Frame> = ends[0].frames().to_vec();
    let mut istack: Vec<u16> = ends[0].indent_stack().to_vec();
    let mut cont = ends[0].line_cont();
    let mut it = ends.into_iter();
    guesses[1] = it.next();
    for (j, e) in it.enumerate() {
        let i = j + 1;
        // ayraçlar: alttaşan kapanışlar alttaki çerçeveleri kapatır
        let keep = stack.len().saturating_sub(e.spec_underflows() as usize);
        // girinti: alttaki (blok boyunca açık kalan) yığında satır devamı ayracı varsa gerçek
        // lexer blok boyunca girinti kararı vermez: yığın aynen kalır. Yoksa bloğun en küçük
        // genişliği m'den küçük alt düzeyler kalır, üstü blok sonu girinti yığınıdır.
        let mut g = e;
        let cont_bottom = stack[..keep].iter().any(|f| g.is_cont_frame(f));
        let ikept: Vec<u16> = match (cont_bottom, g.spec_indent_min()) {
            (true, _) | (false, None) => istack.clone(),
            (false, Some(m)) => istack.iter().copied().filter(|&t| t < m).collect(),
        };
        // alttaki bağlam blok sonuna dek açık ya da geç kapanıyor (bloğun 1/8'inden sonra):
        // temiz tahminli spekülasyon ya hiç ya da uzun bir seri dikişten sonra eşitlenir
        let late = g.spec_last_underflow().is_some_and(|u| u.saturating_sub(bounds[i]) > (bounds[i + 1] - bounds[i]) / 8);
        persist[i] = keep > 0 || cont_bottom || !ikept.is_empty() || (late && !stack.is_empty());
        if i + 1 >= k {
            break;
        }
        let inext: Vec<u16> = if cont_bottom || g.spec_indent_min().is_none() { ikept } else { ikept.into_iter().chain(g.indent_stack().iter().copied()).collect() };
        // satır devamı: blokta satır sonu yoksa önceki karar sürer; varsa son satır sonundaki
        // karar = bloğun kendi kararı ∨ alttaki yığında devam ayracı
        let gcont = if g.spec_newline_seen() { g.line_cont() || cont_bottom } else { cont };
        g.spec_rebase(&stack[..keep], &inext, gcont);
        cont = g.line_cont();
        stack.clear();
        stack.extend_from_slice(g.frames());
        istack.clear();
        istack.extend_from_slice(g.indent_stack());
        guesses[i + 1] = Some(g);
    }
    Composed { guesses, persist }
}

/// `Compose` stratejisinin bileşik tahminleri (yalnız-lexer geçişi + [`compose`]).
pub fn composed_guesses(doc: Doc<'_>, bounds: &[u64], fresh: &Lexer) -> Vec<Option<Lexer>> {
    let text = doc.bytes;
    let k = bounds.len() - 1;
    if k < 2 {
        return vec![None; k];
    }
    let guess = fresh.sync_key();
    let ends: Vec<Lexer> = (0..k - 1)
        .into_par_iter()
        .map(|i| {
            let (a, b) = (bounds[i], bounds[i + 1]);
            let mut lx = if i == 0 { fresh.clone() } else { Lexer::from_sync_key(&guess, a, 0) };
            lx.feed_all(&text[a as usize..b as usize], &mut NullSink);
            lx
        })
        .collect();
    compose(ends, bounds).guesses
}

/// Tek belgeyi bloklara bölerek paralel kodlar; sonuç seri kodlamayla bit düzeyinde aynıdır.
pub fn encode_parallel(tok: &Tokenizer, doc: Doc<'_>, cfg: ParConfig) -> ParOutput {
    let t0 = Instant::now();
    let text = doc.bytes;
    let bounds = chunk_bounds(text, &cfg);
    let k = bounds.len() - 1;
    let fresh = Lexer::new(doc.lang, doc.lang_st, tok.config().lex);
    let guess = fresh.sync_key();
    let mut report = ParReport { profile: PAR_PROFILE, bytes: text.len() as u64, chunks: k, threads: rayon::current_num_threads(), ..Default::default() };
    let every = cfg.every as u64;

    // 1) (bileşik tahmin) yalnız-lexer geçişi: her blok temiz tahminden taranır; blok sonu
    //    durumu ve boş yığında eşleşmeyen kapanış sayısı yığın etkisini verir. Seri bileşik:
    //    S(b₁) = blok 0'ın gerçek yığını; S(bᵢ₊₁) = S(bᵢ)[..len − alttaşmaᵢ] ++ Eᵢ.yığın.
    //    Tahmin Gᵢ₊₁ = Eᵢ (yığını bileşikle değiştirilmiş). Yalnız tahmindir: dikiş tam anahtar
    //    eşitliğiyle doğrular, yanlış tahmin yalnız seri yedeğe düşürür.
    let guesses: Vec<Option<Lexer>> = if cfg.strategy == Strategy::Compose { composed_guesses(doc, &bounds, &fresh) } else { vec![None; k] };
    let tp = Instant::now();
    report.pass1_ms = (tp - t0).as_secs_f64() * 1e3;

    // 2) paralel spekülatif tarama (tam: lexer + BPE)
    let spec = |i: usize, g: Option<Lexer>| -> ChunkOut {
        let (a, b) = (bounds[i], bounds[i + 1]);
        let mut lx = match (i, g) {
            (0, _) => fresh.clone(),
            (_, Some(g)) => g,
            (_, None) => Lexer::from_sync_key(&guess, a, 0),
        };
        debug_assert_eq!(lx.pos(), a);
        let mut ids = Vec::with_capacity(((b - a) / 3) as usize + 8);
        let mut cks = Vec::new();
        let mut scratch = Vec::new();
        let mut pos = a;
        if i > 0 {
            for off in spec_offsets(b - a, every) {
                feed(tok, &mut lx, text, pos, a + off, &mut ids, &mut scratch);
                pos = a + off;
                cks.push(SpecCk { pos, key: lx.sync_key(), uid: lx.next_uid(), opens: lx.opens(), emitted: ids.len() });
            }
        }
        feed(tok, &mut lx, text, pos, b, &mut ids, &mut scratch);
        ChunkOut { ids, cks, end: lx }
    };
    let mut outs: Vec<ChunkOut> = guesses.into_par_iter().enumerate().map(|(i, g)| spec(i, g)).collect();
    let t1 = Instant::now();
    report.spec_ms = (t1 - tp).as_secs_f64() * 1e3;

    // 3) (Auto) bağlamı blok boyunca açık kalan bloklar bileşik tahminden yeniden taranır;
    //    bileşik, ilk geçişin (temiz tahminli, tam) blok sonu durumlarından kurulur. İlk tarama
    //    atılmaz, yedek aday olarak kalır: bir sınır ham string ya da yorum içine düşerse o
    //    bloğun temiz tahminli sonu bileşik yığını bozar ve sonraki tüm bileşik tahminler
    //    yanlış olur. Dikiş iki adayı da tam anahtar eşitliğiyle dener; sonuç değişmez.
    let mut alts: Vec<Option<ChunkOut>> = (0..k).map(|_| None).collect();
    if cfg.strategy == Strategy::Auto && k > 1 {
        let ends: Vec<Lexer> = outs.iter().map(|c| c.end.clone()).collect();
        let Composed { mut guesses, persist } = compose(ends, &bounds);
        let redo: Vec<(usize, Lexer)> = (1..k).filter(|&i| persist[i]).filter_map(|i| guesses[i].take().map(|g| (i, g))).collect();
        report.respecced = redo.len();
        let fresh_outs: Vec<(usize, ChunkOut)> = redo.into_par_iter().map(|(i, g)| (i, spec(i, Some(g)))).collect();
        for (i, c) in fresh_outs {
            alts[i] = Some(std::mem::replace(&mut outs[i], c));
        }
    }
    let t1 = Instant::now();
    report.respec_ms = (t1 - t0).as_secs_f64() * 1e3 - report.pass1_ms - report.spec_ms;

    // 2) seri dikiş
    let total: usize = outs.iter().map(|c| c.ids.len()).sum();
    let mut ids = Vec::with_capacity(total + 16);
    let mut boundaries = Vec::with_capacity(k.saturating_sub(1));
    let mut scratch = Vec::new();
    let mut it = outs.into_iter().zip(alts);
    let (c0, _) = it.next().expect("en az bir blok");
    ids.extend_from_slice(&c0.ids);
    let mut lx = c0.end;
    for (j, (c, alt)) in it.enumerate() {
        let i = j + 1;
        boundaries.push(CanonCheckpoint::of(&lx));
        let (a, b) = (bounds[i], bounds[i + 1]);
        // adaylar aynı göreli konumlarda checkpoint taşır (aynı blok, aynı `every`)
        let mut cands: Vec<Option<ChunkOut>> = vec![Some(c)];
        cands.extend(alt.map(Some));
        let positions: Vec<u64> = cands[0].as_ref().map(|c| c.cks.iter().map(|ck| ck.pos).collect()).unwrap_or_default();
        debug_assert!(cands.iter().flatten().all(|c| c.cks.len() == positions.len()));
        let mut adopted = false;
        let mut pos = a;
        for (ci, &cpos) in positions.iter().enumerate() {
            feed(tok, &mut lx, text, pos, cpos, &mut ids, &mut scratch);
            report.stitch_bytes += cpos - pos;
            pos = cpos;
            let key = lx.sync_key();
            let Some(w) = cands.iter().position(|c| c.as_ref().is_some_and(|c| c.cks.get(ci).is_some_and(|ck| ck.key == key))) else { continue };
            let ChunkOut { ids: cids, cks, end: mut e } = cands[w].take().expect("aday");
            let ck = &cks[ci];
            ids.extend_from_slice(&cids[ck.emitted..]);
            e.shift(0, lx.next_uid().wrapping_sub(ck.uid));
            e.shift_opens(lx.opens().wrapping_sub(ck.opens));
            lx = e;
            report.adopted += 1;
            report.rescued += usize::from(w > 0);
            report.max_sync_distance = report.max_sync_distance.max(cpos - a);
            adopted = true;
            break;
        }
        if !adopted {
            feed(tok, &mut lx, text, pos, b, &mut ids, &mut scratch);
            report.stitch_bytes += b - pos;
            report.fallback += 1;
        }
    }
    finish(tok, &mut lx, text, &mut ids, scratch);
    let t2 = Instant::now();
    report.stitch_ms = (t2 - t1).as_secs_f64() * 1e3;
    report.total_ms = (t2 - t0).as_secs_f64() * 1e3;
    ParOutput { ids, boundaries, report }
}

/// Seri lexer'ın verilen (artan) konumlardaki kanonik checkpoint'leri (doğrulama referansı).
pub fn serial_checkpoints(tok: &Tokenizer, doc: Doc<'_>, positions: &[u64]) -> Vec<CanonCheckpoint> {
    let mut lx = Lexer::new(doc.lang, doc.lang_st, tok.config().lex);
    let mut ids = Vec::new();
    let mut scratch = Vec::new();
    let mut pos = 0u64;
    let mut out = Vec::with_capacity(positions.len());
    for &p in positions {
        assert!(p >= pos && p as usize <= doc.bytes.len(), "konumlar artan ve belge içinde olmalı");
        feed(tok, &mut lx, doc.bytes, pos, p, &mut ids, &mut scratch);
        pos = p;
        out.push(CanonCheckpoint::of(&lx));
    }
    out
}
