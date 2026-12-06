//! [`Tokenizer`]: tek atış ve toplu kodlama, çözme, kanal vektörleri.

use crate::error::Result;
use crate::hash::Digest;
use crate::lang::{packs_hash, Lang, LEXER_RULES};
use crate::lexer::{LexConfig, Lexer};
use crate::observe::{ObsOut, Observer, Row};
use crate::registry::{registry_hash, Status, NCH};
use crate::segment::{IdsSink, Offsets, PieceSink, SegConfig, TokenSink};
use crate::vocab::{Vocab, BOS, EOS};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// Kodlama yapılandırması (plan özetine girer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokConfig {
    pub lex: LexConfig,
    pub seg: SegConfig,
}

/// Belge girdisi.
#[derive(Clone, Copy, Debug)]
pub struct Doc<'a> {
    pub lang: Lang,
    pub lang_st: Status,
    pub bytes: &'a [u8],
}

impl<'a> Doc<'a> {
    pub fn new(lang: Lang, bytes: &'a [u8]) -> Doc<'a> {
        Doc { lang, lang_st: if lang == Lang::Generic { Status::Unknown } else { Status::Known }, bytes }
    }
}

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

#[derive(Clone, Debug)]
pub struct Tokenizer {
    vocab: Arc<Vocab>,
    cfg: TokConfig,
}

impl Tokenizer {
    /// Satır sonu/parça birleştirme sözlüğün profilinden gelir (`cfg.lex.nl_attach` ve
    /// `cfg.lex.code_merge` yok sayılır): sözlük hangi parçalamayla eğitildiyse o kullanılır.
    pub fn new(vocab: Arc<Vocab>, cfg: TokConfig) -> Tokenizer {
        let p = vocab.profile();
        let lex = LexConfig { nl_attach: p.nl_attach(), code_merge: p.code_merge(), ..cfg.lex };
        let cfg = TokConfig { lex: Lexer::new(Lang::Generic, Status::Unknown, lex).config(), seg: cfg.seg };
        Tokenizer { vocab, cfg }
    }

    /// Gömülü 32K sözlükle varsayılan tokenizer.
    pub fn builtin() -> Tokenizer {
        static V: OnceLock<Arc<Vocab>> = OnceLock::new();
        let v = V.get_or_init(|| Arc::new(Vocab::builtin_owned())).clone();
        Tokenizer::new(v, TokConfig::default())
    }

    pub fn from_vocab_file(path: &std::path::Path, cfg: TokConfig) -> Result<Tokenizer> {
        Ok(Tokenizer::new(Arc::new(Vocab::load(path)?), cfg))
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }
    pub fn vocab_arc(&self) -> Arc<Vocab> {
        self.vocab.clone()
    }
    pub fn config(&self) -> TokConfig {
        self.cfg
    }

    /// Plan özeti: sözlük + dil paketleri + kanal kaydı + lexer kuralları + profil + yapılandırma.
    pub fn plan_hash(&self) -> String {
        let mut d = Digest::new();
        d.str("codex-plan-v1");
        d.str(self.vocab.hash());
        d.str(&packs_hash());
        d.str(&registry_hash());
        d.str(LEXER_RULES);
        d.str(self.vocab.profile().as_str());
        d.str(&serde_json::to_string(&self.cfg).unwrap());
        d.finish_hex()
    }

    /// Belgeyi kodlar, tokenları `sink`e verir (bayt konumları belge içidir).
    pub fn encode_into<K: TokenSink>(&self, doc: Doc<'_>, sink: &mut K) {
        let mut lx = Lexer::new(doc.lang, doc.lang_st, self.cfg.lex);
        let mut ps = PieceSink { vocab: &self.vocab, cfg: self.cfg.seg, src: doc.bytes, base: 0, sink, scratch: Vec::with_capacity(64) };
        lx.feed_all(doc.bytes, &mut ps);
        lx.finish(&mut ps);
    }

    /// Yalnız kimlik (hızlı yol).
    pub fn encode_ids(&self, lang: Lang, bytes: &[u8]) -> Vec<u32> {
        let mut ids = Vec::with_capacity(bytes.len() / 3 + 8);
        self.encode_into(Doc::new(lang, bytes), &mut IdsSink(&mut ids));
        ids
    }

    pub fn encode_doc_ids(&self, doc: Doc<'_>) -> Vec<u32> {
        let mut ids = Vec::with_capacity(doc.bytes.len() / 3 + 8);
        self.encode_into(doc, &mut IdsSink(&mut ids));
        ids
    }

    /// Kimlik + bayt aralıkları.
    pub fn encode_offsets(&self, doc: Doc<'_>) -> Offsets {
        let mut o = Offsets::default();
        self.encode_into(doc, &mut o);
        o
    }

    /// Paralel toplu kodlama; düz kimlik dizisi + belge ofsetleri (`len = n + 1`).
    pub fn encode_batch_flat(&self, docs: &[Doc<'_>]) -> (Vec<u32>, Vec<u64>) {
        let parts: Vec<Vec<u32>> = docs
            .par_iter()
            .map_init(
                || Vec::with_capacity(64),
                |scratch, d| {
                    let mut ids = Vec::with_capacity(d.bytes.len() / 3 + 8);
                    let mut sink = IdsSink(&mut ids);
                    let mut lx = Lexer::new(d.lang, d.lang_st, self.cfg.lex);
                    let mut ps = PieceSink {
                        vocab: &self.vocab,
                        cfg: self.cfg.seg,
                        src: d.bytes,
                        base: 0,
                        sink: &mut sink,
                        scratch: std::mem::take(scratch),
                    };
                    lx.feed_all(d.bytes, &mut ps);
                    lx.finish(&mut ps);
                    *scratch = ps.scratch;
                    ids
                },
            )
            .collect();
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
    pub fn observe_ids(&self, lang: Lang, lang_st: Status, ids: &[u32], finish: bool) -> (Vec<u8>, Vec<u8>, ObsOut) {
        let mut ob = Observer::new(lang, lang_st, self.cfg.lex);
        let mut out = ObsOut::default();
        let mut value = Vec::with_capacity(ids.len() * NCH);
        let mut status = Vec::with_capacity(ids.len() * NCH);
        for &id in ids {
            let r = ob.observe(&self.vocab, id, &mut out);
            value.extend_from_slice(&r.value);
            status.extend_from_slice(&r.status);
        }
        if finish {
            ob.finish(&mut out);
        }
        (value, status, out)
    }

    /// Kimlikler + kanal tensörü + birimler + olaylar.
    pub fn encode_vectors(&self, doc: Doc<'_>, opts: VectorOptions) -> Vectors {
        let o = self.encode_offsets(doc);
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
            let n = doc.bytes.len() as u64;
            ids.push(EOS);
            start.push(n);
            end.push(n);
        }
        let (value, status, obs) = self.observe_ids(doc.lang, doc.lang_st, &ids, true);
        Vectors { ids, start, end, value, status, obs }
    }
}
