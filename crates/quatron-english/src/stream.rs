//! Artımlı akış: `push_bytes` / `finish_document` (kodlama), `observe_token` (gözlem) ve bayt
//! düzeyinde aynı sonucu veren `checkpoint` / `restore`.
//!
//! * Kodlama tarafı yalnız kararı verilmiş tarayıcı parçalarını kimliğe çevirir; verilen kimlik
//!   asla geri alınmaz. Tampon yalnız açık parça + ileri bakış kadardır (≤ 256 + 8 bayt).
//! * Bayt bölünmesi sonucu değiştirmez: tarayıcı kararı önek kapalıdır.
//! * Checkpoint zarfı: `ENGLSHCK` | sürüm | tür | sözlük özeti | plan özeti | JSON durum |
//!   SHA-256 bütünlük özeti. Farklı sözlük/plan ile geri yükleme reddedilir.
//! * [`Stream::branch`]: spekülatif üretim için bağımsız kopya; reddedilen dal ana akışı değiştirmez.

use crate::encoder::Tokenizer;
use crate::error::{EnError, Result};
use crate::hash::{sha256_hex, unhex};
use crate::observe::{ObsOut, Observer, Row};
use crate::scan::Scanner;
use crate::segment::{IdsSink, PieceEncoder};
use crate::vocab::{BOS, EOS};
use serde::{Deserialize, Serialize};

pub const CKPT_MAGIC: &[u8; 8] = b"ENGLSHCK";
pub const CKPT_VERSION: u32 = 1;

/// Akış seçenekleri.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamOptions {
    pub bos: bool,
    pub eos: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct State {
    opts: StreamOptions,
    sc: Scanner,
    bos_sent: bool,
    finished: bool,
    emitted: u64,
    obs: Observer,
    obs_tokens: u64,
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
    pub fn new(tok: &Tokenizer, opts: StreamOptions) -> Stream {
        Stream {
            tok: tok.clone(),
            st: State { opts, sc: Scanner::new(), bos_sent: false, finished: false, emitted: 0, obs: Observer::new(), obs_tokens: 0 },
        }
    }

    /// Beslenen bayt sayısı.
    pub fn bytes_in(&self) -> u64 {
        self.st.sc.pos()
    }
    /// Verilen kimlik sayısı.
    pub fn tokens_out(&self) -> u64 {
        self.st.emitted
    }
    /// Bekleyen (henüz kimliğe çevrilmemiş) bayt sayısı.
    pub fn pending_bytes(&self) -> usize {
        self.st.sc.pending.len()
    }
    pub fn is_finished(&self) -> bool {
        self.st.finished
    }
    /// Gözlenen token sayısı.
    pub fn tokens_observed(&self) -> u64 {
        self.st.obs_tokens
    }

    fn bos(&mut self, out: &mut Vec<u32>) {
        if self.st.opts.bos && !self.st.bos_sent {
            out.push(BOS);
            self.st.bos_sent = true;
        }
    }

    /// Baytları besler; kesinleşen kimlikleri `out`a ekler.
    pub fn push_bytes(&mut self, data: &[u8], out: &mut Vec<u32>) -> Result<()> {
        if self.st.finished {
            return Err(EnError::Config("belge bitti; yeni belge için reset_document".into()));
        }
        let n0 = out.len();
        self.bos(out);
        let mut sink = IdsSink(out);
        let mut pe = PieceEncoder { vocab: self.tok.vocab(), sink: &mut sink, scratch: Vec::new() };
        self.st.sc.push(data, |p, b| pe.piece(&p, b));
        self.st.emitted += (out.len() - n0) as u64;
        Ok(())
    }

    /// Belgeyi bitirir: bekleyen parçalar ve (isteğe bağlı) EOS.
    pub fn finish_document(&mut self, out: &mut Vec<u32>) -> Result<()> {
        if self.st.finished {
            return Ok(());
        }
        let n0 = out.len();
        self.bos(out);
        {
            let mut sink = IdsSink(out);
            let mut pe = PieceEncoder { vocab: self.tok.vocab(), sink: &mut sink, scratch: Vec::new() };
            self.st.sc.finish(|p, b| pe.piece(&p, b));
        }
        if self.st.opts.eos {
            out.push(EOS);
        }
        self.st.finished = true;
        self.st.emitted += (out.len() - n0) as u64;
        Ok(())
    }

    /// Spekülatif dal: bağımsız kopya (sözlük paylaşılır).
    pub fn branch(&self) -> Stream {
        self.clone()
    }

    /// Gözlemci durumu.
    pub fn observer(&self) -> &Observer {
        &self.st.obs
    }

    /// Yeni belge (aynı akış nesnesiyle).
    pub fn reset_document(&mut self) {
        let opts = self.st.opts;
        *self = Stream::new(&self.tok, opts);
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
        self.st.obs.finish(self.tok.vocab(), &mut out);
        out
    }

    /// Durumun JSON değeri (Faz 2 zarfı [`crate::ext::Stream2`] içine gömülür; Faz 1 zarfı değişmez).
    pub(crate) fn state_value(&self) -> serde_json::Value {
        serde_json::to_value(&self.st).expect("durum serileşir")
    }

    /// [`Stream::state_value`] çıktısından akış.
    pub(crate) fn from_state_value(tok: &Tokenizer, v: serde_json::Value) -> Result<Stream> {
        let st: State = serde_json::from_value(v).map_err(|e| EnError::Checkpoint(e.to_string()))?;
        Ok(Stream { tok: tok.clone(), st })
    }

    /// Bayt düzeyinde aynı devam için durum zarfı.
    pub fn checkpoint(&self) -> Vec<u8> {
        let json = serde_json::to_vec(&self.st).expect("durum serileşir");
        let mut out = Vec::with_capacity(json.len() + 128);
        out.extend_from_slice(CKPT_MAGIC);
        out.extend_from_slice(&CKPT_VERSION.to_le_bytes());
        out.push(3); // kodlama + gözlem
        for h in [self.tok.vocab().hash().to_string(), self.tok.plan_hash()] {
            out.extend_from_slice(&unhex(&h).expect("onaltılık özet"));
        }
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&json);
        let sum = unhex(&sha256_hex(&out)).unwrap();
        out.extend_from_slice(&sum);
        out
    }

    /// Checkpoint'ten geri yükler; sözlük ve plan özetleri tutmalıdır.
    pub fn restore(tok: &Tokenizer, data: &[u8]) -> Result<Stream> {
        let bad = |m: &str| EnError::Checkpoint(m.to_string());
        if data.len() < 8 + 4 + 1 + 64 + 4 + 32 || &data[..8] != CKPT_MAGIC {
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
        let want = [tok.vocab().hash().to_string(), tok.plan_hash()];
        for (i, w) in want.iter().enumerate() {
            if body[p..p + 32] != unhex(w).unwrap()[..] {
                return Err(bad(&format!("{} özeti uyuşmuyor", ["sözlük", "plan"][i])));
            }
            p += 32;
        }
        let n = u32::from_le_bytes(body[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        if p + n != body.len() {
            return Err(bad("uzunluk alanı tutarsız"));
        }
        let st: State = serde_json::from_slice(&body[p..p + n]).map_err(|e| bad(&e.to_string()))?;
        Ok(Stream { tok: tok.clone(), st })
    }
}

impl PartialEq for Stream {
    fn eq(&self, o: &Self) -> bool {
        self.st == o.st && self.tok.vocab().hash() == o.tok.vocab().hash()
    }
}
