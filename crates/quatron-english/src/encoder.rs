//! [`Tokenizer`]: tek atış ve toplu kodlama, çözme, kanal vektörleri, çözümleme görünümü.

use crate::analyze::{u, NU};
use crate::error::Result;
use crate::hash::Digest;
use crate::lexicon::lexicon_hash;
use crate::morph::{self, StemCheck, MORPH_RULES};
use crate::observe::{ObsOut, Observer, Row};
use crate::registry::{registry_hash, NCH, POS_VALUES, VF_VALUES};
use crate::scan::{scan_all, PieceKind, ScanState, SCAN_RULES};
use crate::segment::{IdsSink, Offsets, PieceEncoder, TokenSink};
use crate::vocab::{Vocab, BOS, EOS};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// Vektör seçenekleri.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorOptions {
    pub bos: bool,
    pub eos: bool,
}

/// Kimlikler + token aralıkları + T×NCH kanal tensörü + birimler + olaylar.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vectors {
    pub ids: Vec<u32>,
    pub start: Vec<u64>,
    pub end: Vec<u64>,
    /// `T × NCH` satır öncelikli.
    pub value: Vec<u8>,
    pub status: Vec<u8>,
    pub obs: ObsOut,
}

impl Vectors {
    pub fn len(&self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
    pub fn row(&self, t: usize) -> Row {
        let mut r = Row::default();
        r.value.copy_from_slice(&self.value[t * NCH..(t + 1) * NCH]);
        r.status.copy_from_slice(&self.status[t * NCH..(t + 1) * NCH]);
        r
    }
}

/// İnsan okunur birim çözümlemesi (`analyze` komutu).
#[derive(Clone, Debug, Serialize)]
pub struct UnitView {
    pub text: String,
    pub kind: &'static str,
    pub start: u64,
    pub end: u64,
    pub available_at: u32,
    pub lemma: String,
    pub pos: &'static str,
    pub pos_status: &'static str,
    pub verbform: &'static str,
    pub morphemes: Vec<String>,
    pub values: [u8; NU],
    pub status: [u8; NU],
}

#[derive(Clone, Debug)]
pub struct Tokenizer {
    vocab: Arc<Vocab>,
}

impl Tokenizer {
    pub fn new(vocab: Arc<Vocab>) -> Tokenizer {
        Tokenizer { vocab }
    }

    /// Gömülü 100K sözlükle (`english-100k-seg-mix`) varsayılan tokenizer.
    pub fn builtin() -> Tokenizer {
        static V: OnceLock<Arc<Vocab>> = OnceLock::new();
        Tokenizer::new(V.get_or_init(|| Arc::new(Vocab::builtin_owned())).clone())
    }

    pub fn from_vocab_file(path: &std::path::Path) -> Result<Tokenizer> {
        Ok(Tokenizer::new(Arc::new(Vocab::load(path)?)))
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }
    pub fn vocab_arc(&self) -> Arc<Vocab> {
        self.vocab.clone()
    }

    /// Plan özeti: sözlük + tarayıcı + morfoloji + el yapımı sözlük + kanal kaydı.
    pub fn plan_hash(&self) -> String {
        let mut d = Digest::new();
        d.str("english-plan-v1");
        d.str(self.vocab.hash());
        d.str(SCAN_RULES);
        d.str(MORPH_RULES);
        d.str(lexicon_hash());
        d.str(&registry_hash());
        d.str(self.vocab.profile().as_str());
        d.finish_hex()
    }

    /// Belgeyi kodlar, tokenları `sink`e verir (bayt konumları belge içidir).
    pub fn encode_into<K: TokenSink>(&self, bytes: &[u8], sink: &mut K) {
        let mut pe = PieceEncoder { vocab: &self.vocab, sink, scratch: Vec::with_capacity(16) };
        scan_all(bytes, 0, ScanState::default(), |p| pe.piece(&p, &bytes[p.start as usize..p.end as usize]));
    }

    /// Yalnız kimlik (hızlı yol: gramer maliyeti yok).
    pub fn encode_ids(&self, bytes: &[u8]) -> Vec<u32> {
        let mut ids = Vec::with_capacity(bytes.len() / 4 + 8);
        self.encode_into(bytes, &mut IdsSink(&mut ids));
        ids
    }

    /// Kimlik + bayt aralıkları.
    pub fn encode_offsets(&self, bytes: &[u8]) -> Offsets {
        let mut o = Offsets::default();
        self.encode_into(bytes, &mut o);
        o
    }

    /// Paralel toplu kodlama; düz kimlik dizisi + belge ofsetleri (`len = n + 1`).
    pub fn encode_batch_flat(&self, docs: &[&[u8]]) -> (Vec<u32>, Vec<u64>) {
        let parts: Vec<Vec<u32>> = docs.par_iter().map(|d| self.encode_ids(d)).collect();
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let mut ids = Vec::with_capacity(total);
        let mut off = Vec::with_capacity(docs.len() + 1);
        off.push(0u64);
        for p in parts {
            ids.extend_from_slice(&p);
            off.push(ids.len() as u64);
        }
        (ids, off)
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        self.vocab.decode(ids)
    }

    /// Kimlik dizisini nedensel gözlemciyle yeniden oynatır (yalnız kimliklerden).
    pub fn observe_ids(&self, ids: &[u32], finish: bool) -> (Vec<u8>, Vec<u8>, ObsOut) {
        let mut ob = Observer::new();
        let mut out = ObsOut::default();
        let mut value = Vec::with_capacity(ids.len() * NCH);
        let mut status = Vec::with_capacity(ids.len() * NCH);
        for &id in ids {
            let r = ob.observe(&self.vocab, id, &mut out);
            value.extend_from_slice(&r.value);
            status.extend_from_slice(&r.status);
        }
        if finish {
            ob.finish(&self.vocab, &mut out);
        }
        (value, status, out)
    }

    /// Kimlikler + kanal tensörü + birimler + olaylar.
    pub fn encode_vectors(&self, bytes: &[u8], opts: VectorOptions) -> Vectors {
        let o = self.encode_offsets(bytes);
        let mut ids = Vec::with_capacity(o.ids.len() + 2);
        let mut start = Vec::with_capacity(o.ids.len() + 2);
        let mut end = Vec::with_capacity(o.ids.len() + 2);
        if opts.bos {
            ids.push(BOS);
            start.push(0);
            end.push(0);
        }
        ids.extend_from_slice(&o.ids);
        start.extend_from_slice(&o.start);
        end.extend_from_slice(&o.end);
        if opts.eos {
            let n = bytes.len() as u64;
            ids.push(EOS);
            start.push(n);
            end.push(n);
        }
        let (value, status, obs) = self.observe_ids(&ids, true);
        Vectors { ids, start, end, value, status, obs }
    }

    /// Okunur birim çözümlemesi (CLI `analyze`, Python `analyze`).
    pub fn analyze(&self, text: &[u8]) -> Vec<UnitView> {
        let v = self.encode_vectors(text, VectorOptions::default());
        let extra = |l: &[u8]| self.vocab.is_stem(l);
        let st = StemCheck { extra: &extra };
        v.obs
            .units
            .iter()
            .map(|x| {
                let s = String::from_utf8_lossy(&text[x.start as usize..x.end as usize]).into_owned();
                let kind = PieceKind::from_u8(x.kind).map(|k| k.name()).unwrap_or("?");
                let morphemes = if x.kind == PieceKind::Word as u8 { morph::morphemes(&s, &st) } else { vec![s.clone()] };
                UnitView {
                    // OOV lemma kimliği (özet) metne geri çevrilemez: çekim çözümlemesinden yeniden kur
                    lemma: self.vocab.lemma_str(x.lemma).map(str::to_string).unwrap_or_else(|| {
                        if x.kind == PieceKind::Word as u8 {
                            let low = s.to_ascii_lowercase();
                            morph::inflect(low.as_bytes(), &st).map(|r| r.lemma).unwrap_or(low)
                        } else {
                            String::new()
                        }
                    }),
                    text: s,
                    kind,
                    start: x.start,
                    end: x.end,
                    available_at: x.available_at,
                    pos: POS_VALUES.get(x.val[u::POS] as usize).copied().unwrap_or("?"),
                    pos_status: crate::registry::Status::from_u8(x.st[u::POS]).map(|s| s.name()).unwrap_or("?"),
                    verbform: if x.st[u::VF] == crate::registry::Status::Inapplicable as u8 {
                        "-"
                    } else {
                        VF_VALUES.get(x.val[u::VF] as usize).copied().unwrap_or("?")
                    },
                    morphemes,
                    values: x.val,
                    status: x.st,
                }
            })
            .collect()
    }
}
