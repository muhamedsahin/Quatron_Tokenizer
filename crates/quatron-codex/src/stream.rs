//! Artımlı akış: `push_bytes` / `finish_document` (kodlama), `observe_token` (gözlem)
//! ve bayt düzeyinde aynı sonucu veren `checkpoint` / `restore`.
//!
//! * Kodlama tarafı yalnız kapanmış lexer parçalarını kimliğe çevirir; verilen kimlik asla
//!   geri alınmaz. Tampon yalnız açık parça + ileri bakış kadardır (≤ `block` + 16 bayt).
//! * Bayt bölünmesi sonucu değiştirmez: lexer önek fonksiyonudur.
//! * Checkpoint zarfı: `CODEXCK1` | sürüm | tür | sözlük özeti | paket özeti | plan özeti |
//!   JSON durum | SHA-256 bütünlük özeti. Farklı sözlük/paket/plan ile geri yükleme reddedilir.
//! * **Üretime geçiş** ([`Stream::commit`], kesme profili [`CUT_PROFILE`]): yalnız gözlenmiş
//!   baytlar sürümlü bir sınırda kimliğe çevrilir; açık string/yorum/kapsam durumu taşınır ve
//!   sonraki parçalar kesmeden başlar. Belge sonu ([`Stream::finish_document`]) ayrı bir olaydır.
//! * **Dallanma** ([`Stream::branch`]): spekülatif üretim/beam için bağımsız kopya; sözlük ve salt
//!   okunur tablolar paylaşılır, reddedilen dal ana akışı değiştiremez.

use crate::encoder::{TokConfig, Tokenizer};
use crate::error::{CodexError, Result};
use crate::hash::{sha256_hex, unhex};
use crate::lang::{packs_hash, Lang};
use crate::lexer::{LexEvent, LexSink, Lexer, PieceClass};
use crate::observe::{ObsOut, Observer, Row};
use crate::registry::Status;
use crate::segment::{IdsSink, PieceSink};
use crate::vocab::{BOS, EOS};
use serde::{Deserialize, Serialize};

pub const CKPT_MAGIC: &[u8; 8] = b"CODEXCK1";
pub const CKPT_VERSION: u32 = 1;

/// İmleç kesmesi profili: bekleyen baytlar en çok iki parça olarak yayımlanır — bekletilen parça
/// kendi sınıfıyla, kalan açık parça + ileri bakış `Block` BPE olarak. Kesmeden önce başlayan
/// sonraki parçalar kesmeye kırpılır (kesme öncesi baytlar ikinci kez kodlanmaz).
pub const CUT_PROFILE: &str = "codex-cut-v1";

fn is_zero(x: &u64) -> bool {
    *x == 0
}

/// Kesmeden önceki baytları süzen parça tüketicisi.
pub struct CutSink<'a, S: LexSink> {
    pub inner: &'a mut S,
    pub cut: u64,
}

impl<S: LexSink> LexSink for CutSink<'_, S> {
    const PIECES: bool = S::PIECES;
    const EVENTS: bool = S::EVENTS;
    #[inline]
    fn piece(&mut self, start: u64, end: u64, class: PieceClass) {
        if end <= self.cut {
            return;
        }
        self.inner.piece(start.max(self.cut), end, class);
    }
    #[inline]
    fn event(&mut self, ev: LexEvent) {
        self.inner.event(ev);
    }
}

/// Akış seçenekleri.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamOptions {
    pub bos: bool,
    pub eos: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct State {
    lang: Lang,
    lang_st: Status,
    opts: StreamOptions,
    cfg: TokConfig,
    lx: Lexer,
    /// `base` mutlak konumundan lexer konumuna kadar bekleyen baytlar.
    buf: Vec<u8>,
    base: u64,
    bos_sent: bool,
    finished: bool,
    emitted: u64,
    obs: Observer,
    obs_tokens: u64,
    /// Son imleç kesmesi (mutlak bayt); 0 = kesme yok (Faz 1 checkpoint biçimi aynen korunur).
    #[serde(default, skip_serializing_if = "is_zero")]
    cut: u64,
}

/// Bir `observe_token` çağrısının sonucu.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Observed {
    pub row: Row,
    pub out: ObsOut,
}

#[derive(Clone)]
pub struct Stream {
    tok: Tokenizer,
    st: State,
}

impl Stream {
    pub fn new(tok: &Tokenizer, lang: Lang, lang_st: Status, opts: StreamOptions) -> Stream {
        let cfg = tok.config();
        Stream {
            tok: tok.clone(),
            st: State {
                lang,
                lang_st,
                opts,
                cfg,
                lx: Lexer::new(lang, lang_st, cfg.lex),
                buf: Vec::with_capacity(cfg.lex.block as usize + 64),
                base: 0,
                bos_sent: false,
                finished: false,
                emitted: 0,
                obs: Observer::new(lang, lang_st, cfg.lex),
                obs_tokens: 0,
                cut: 0,
            },
        }
    }

    pub fn lang(&self) -> Lang {
        self.st.lang
    }
    /// Beslenen bayt sayısı.
    pub fn bytes_in(&self) -> u64 {
        self.st.lx.pos()
    }
    /// Verilen kimlik sayısı.
    pub fn tokens_out(&self) -> u64 {
        self.st.emitted
    }
    /// Bekleyen (henüz kimliğe çevrilmemiş) bayt sayısı.
    pub fn pending_bytes(&self) -> usize {
        self.st.buf.len()
    }
    pub fn is_finished(&self) -> bool {
        self.st.finished
    }

    /// Baytları besler; kesinleşen kimlikleri `out`a ekler.
    pub fn push_bytes(&mut self, data: &[u8], out: &mut Vec<u32>) -> Result<()> {
        if self.st.finished {
            return Err(CodexError::Config("belge bitti; yeni belge için reset_document".into()));
        }
        let n0 = out.len();
        if self.st.opts.bos && !self.st.bos_sent {
            out.push(BOS);
            self.st.bos_sent = true;
        }
        let st = &mut self.st;
        let start = st.buf.len();
        st.buf.extend_from_slice(data);
        {
            let mut sink = IdsSink(out);
            let mut ps = PieceSink { vocab: self.tok.vocab(), cfg: st.cfg.seg, src: &st.buf, base: st.base, sink: &mut sink, scratch: Vec::new() };
            if st.cut == 0 {
                for &b in &st.buf[start..] {
                    st.lx.feed(b, &mut ps);
                }
            } else {
                let mut cs = CutSink { inner: &mut ps, cut: st.cut };
                for &b in &st.buf[start..] {
                    st.lx.feed(b, &mut cs);
                }
            }
        }
        // tüketilen baytları bırak (kesme öncesi baytlar zaten kimliğe çevrildi)
        let keep_from = st.lx.pending_start().max(st.cut);
        let drop = (keep_from - st.base) as usize;
        if drop > 0 {
            st.buf.drain(..drop);
            st.base = keep_from;
        }
        st.emitted += (out.len() - n0) as u64;
        Ok(())
    }

    /// Belgeyi bitirir: bekleyen parçalar ve (isteğe bağlı) EOS.
    pub fn finish_document(&mut self, out: &mut Vec<u32>) -> Result<()> {
        if self.st.finished {
            return Ok(());
        }
        let n0 = out.len();
        if self.st.opts.bos && !self.st.bos_sent {
            out.push(BOS);
            self.st.bos_sent = true;
        }
        let st = &mut self.st;
        {
            let mut sink = IdsSink(out);
            let mut ps = PieceSink { vocab: self.tok.vocab(), cfg: st.cfg.seg, src: &st.buf, base: st.base, sink: &mut sink, scratch: Vec::new() };
            if st.cut == 0 {
                st.lx.finish(&mut ps);
            } else {
                st.lx.finish(&mut CutSink { inner: &mut ps, cut: st.cut });
            }
        }
        st.buf.clear();
        st.base = st.lx.pos();
        if st.opts.eos {
            out.push(EOS);
        }
        st.finished = true;
        st.emitted += (out.len() - n0) as u64;
        Ok(())
    }

    /// **Üretime geçiş**: şimdiye kadar beslenen bütün baytları kimliğe çevirir (kesme profili
    /// [`CUT_PROFILE`]); lexer durumu (açık string/yorum/kapsam, girinti) aynen taşınır. Sonraki
    /// kimlikler kesmeden başlar; verilen kimliklerin yüzeyleri tam olarak beslenen baytlardır.
    /// Belge sonu değildir: EOS yazılmaz, birimler kapanmaz.
    pub fn commit(&mut self, out: &mut Vec<u32>) -> Result<()> {
        if self.st.finished {
            return Err(CodexError::Config("belge bitti; kesme yapılamaz".into()));
        }
        let n0 = out.len();
        if self.st.opts.bos && !self.st.bos_sent {
            out.push(BOS);
            self.st.bos_sent = true;
        }
        let st = &mut self.st;
        let pos = st.lx.pos();
        let from = st.lx.pending_start().max(st.cut);
        if from < pos {
            let mut sink = IdsSink(out);
            let mut ps = PieceSink { vocab: self.tok.vocab(), cfg: st.cfg.seg, src: &st.buf, base: st.base, sink: &mut sink, scratch: Vec::new() };
            let mut a = from;
            if let Some((hs, he, hc)) = st.lx.held_piece() {
                if he > from {
                    ps.piece(hs.max(from), he, hc);
                }
                a = a.max(he);
            }
            if a < pos {
                ps.piece(a, pos, PieceClass::Block);
            }
        }
        st.cut = pos;
        let drop = (pos - st.base) as usize;
        st.buf.drain(..drop);
        st.base = pos;
        st.emitted += (out.len() - n0) as u64;
        Ok(())
    }

    /// Son imleç kesmesi (mutlak bayt; 0 = yok).
    pub fn cut(&self) -> u64 {
        self.st.cut
    }

    /// Spekülatif dal: bağımsız kopya (sözlük paylaşılır). Kabul edilen dal ana akışın yerine
    /// konur; reddedilen dal atılır ve ana akışı hiçbir şekilde değiştirmez.
    pub fn branch(&self) -> Stream {
        self.clone()
    }

    /// Gözlemci durumu (dallar/eşitlik testleri için).
    pub fn observer(&self) -> &Observer {
        &self.st.obs
    }

    /// Kodlama tarafının lexer'ı.
    pub fn lexer(&self) -> &Lexer {
        &self.st.lx
    }

    /// Yeni belge (aynı akış nesnesiyle).
    pub fn reset_document(&mut self, lang: Lang, lang_st: Status) {
        let opts = self.st.opts;
        *self = Stream::new(&self.tok, lang, lang_st, opts);
    }

    /// Gözlem tarafı: kimliği nedensel gözlemciden geçirir.
    pub fn observe_token(&mut self, id: u32) -> Observed {
        let mut out = ObsOut::default();
        let row = self.st.obs.observe(self.tok.vocab(), id, &mut out);
        self.st.obs_tokens += 1;
        Observed { row, out }
    }

    /// EOS gözlenmeden belge biterse: bekleyen birimler/olaylar (`available_at = T`).
    pub fn observe_finish(&mut self) -> ObsOut {
        let mut out = ObsOut::default();
        self.st.obs.finish(&mut out);
        out
    }

    /// Bayt düzeyinde aynı devam için durum zarfı.
    pub fn checkpoint(&self) -> Vec<u8> {
        let json = serde_json::to_vec(&self.st).expect("durum serileşir");
        let mut out = Vec::with_capacity(json.len() + 160);
        out.extend_from_slice(CKPT_MAGIC);
        out.extend_from_slice(&CKPT_VERSION.to_le_bytes());
        out.push(3); // kodlama + gözlem
        for h in [self.tok.vocab().hash().to_string(), packs_hash(), self.tok.plan_hash()] {
            out.extend_from_slice(&unhex(&h).expect("onaltılık özet"));
        }
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&json);
        let sum = unhex(&sha256_hex(&out)).unwrap();
        out.extend_from_slice(&sum);
        out
    }

    /// Checkpoint'ten geri yükler; sözlük, paket ve plan özetleri tutmalıdır.
    pub fn restore(tok: &Tokenizer, data: &[u8]) -> Result<Stream> {
        let bad = |m: &str| CodexError::Checkpoint(m.to_string());
        if data.len() < 8 + 4 + 1 + 96 + 4 + 32 || &data[..8] != CKPT_MAGIC {
            return Err(bad("checkpoint zarfı değil"));
        }
        let (body, sum) = data.split_at(data.len() - 32);
        if unhex(&sha256_hex(body)).unwrap() != sum {
            return Err(bad("bütünlük özeti tutmuyor (bozuk checkpoint)"));
        }
        let ver = u32::from_le_bytes(body[8..12].try_into().unwrap());
        if ver != CKPT_VERSION {
            return Err(bad(&format!("desteklenmeyen checkpoint sürümü {ver}")));
        }
        let mut p = 13;
        let want = [tok.vocab().hash().to_string(), packs_hash(), tok.plan_hash()];
        for (i, w) in want.iter().enumerate() {
            if body[p..p + 32] != unhex(w).unwrap()[..] {
                let what = ["sözlük", "dil paketi", "plan"][i];
                return Err(bad(&format!("{what} özeti uyuşmuyor")));
            }
            p += 32;
        }
        let n = u32::from_le_bytes(body[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        if p + n != body.len() {
            return Err(bad("uzunluk alanı tutarsız"));
        }
        let st: State = serde_json::from_slice(&body[p..p + n]).map_err(|e| bad(&e.to_string()))?;
        if st.cfg != tok.config() {
            return Err(bad("tokenizer yapılandırması uyuşmuyor"));
        }
        Ok(Stream { tok: tok.clone(), st })
    }
}

impl PartialEq for Stream {
    fn eq(&self, o: &Self) -> bool {
        self.st == o.st && self.tok.vocab().hash() == o.tok.vocab().hash()
    }
}
