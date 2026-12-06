//! Ortayı doldurma (FIM, profil [`FIM_PROFILE`]) ve spekülatif dallanma.
//!
//! Serileştirme (kontrol kimlikleri `vocab::FIM_*`, rol eşlemesiyle 11–14):
//! * **PSM**: `<fim_prefix> P <fim_suffix> S <fim_middle> M <|endoftext|>`
//! * **SPM**: `<fim_suffix> S <fim_prefix> P <fim_middle> M <|endoftext|>`
//!
//! Sızıntı sözleşmesi:
//! * `P` kimlikleri yalnız `P`'nin fonksiyonudur: sol bölge akışla kodlanır ve imleçte
//!   [`Stream::commit`] ile kesilir (gizli orta ya da sağ bölge baytı görülmez).
//! * `S` kendi sınırıyla, taze bir lexer'la kodlanır (dosya sonu gerçektir, `finish` yasaldır);
//!   gizli ortayı okumuş bir lexer'ın sağ bölge durumu kullanılmaz. Sağ bölgenin dil durumu
//!   bilinmiyorsa `Ambiguous`/`Unknown` verilebilir.
//! * `M`, sol öneğin yasal checkpoint'inden (kesmeden sonraki akış) devam eder ve sonunda yine
//!   kesilir; `M` kimlikleri `(P, M)`'nin fonksiyonudur.
//! * Gözlem saati serileştirilmiş token sırasıdır: [`FimObserver`] sol ve sağ bölge için iki
//!   gözlemci tutar, ikisi de küresel saati kullanır (`available_at <= t`). Sağ bölge birimlerinin
//!   kimlik ve bayt konumları [`SUFFIX_TAG`] tabanıyla etiketlenir (sol bölgeyle çakışmaz).
//! * Aynı sol/sağ baytları ve farklı gizli ortaları olan iki örnekte üretime kadar olan model
//!   girdileri (kimlikler + kanal satırları + olaylar) bit düzeyinde eşittir.

use crate::encoder::Tokenizer;
use crate::error::Result;
use crate::lang::Lang;
use crate::observe::{ObsOut, Observer, Row};
use crate::registry::{Status, NCH};
use crate::stream::{Stream, StreamOptions};
use crate::vocab::{Vocab, EOT, FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX};
use serde::{Deserialize, Serialize};

/// FIM serileştirme profili (kontrol kimlikleri + kesme profili `codex-cut-v1`).
pub const FIM_PROFILE: &str = "codex-fim-v1";
/// Sağ bölge gözlemcisinin bayt konumu ve birim kimliği tabanı.
pub const SUFFIX_TAG: u64 = 1 << 62;

/// Bölüm kodları (token başına).
pub mod section {
    /// Kontrol tokenı.
    pub const CONTROL: u8 = 0;
    pub const PREFIX: u8 = 1;
    pub const SUFFIX: u8 = 2;
    pub const MIDDLE: u8 = 3;
}

/// FIM sırası.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FimMode {
    /// prefix, suffix, middle
    #[default]
    Psm,
    /// suffix, prefix, middle
    Spm,
}

impl FimMode {
    pub fn parse(s: &str) -> Option<FimMode> {
        match s.to_ascii_lowercase().as_str() {
            "psm" => Some(FimMode::Psm),
            "spm" => Some(FimMode::Spm),
            _ => None,
        }
    }
}

/// FIM isteği / örneği tanımı.
#[derive(Clone, Copy, Debug)]
pub struct FimSpec {
    pub lang: Lang,
    pub lang_st: Status,
    /// Sağ bölgenin dil durumu (`None`: sol bölgeyle aynı).
    pub suffix_lang_st: Option<Status>,
    pub mode: FimMode,
}

impl FimSpec {
    pub fn new(lang: Lang, mode: FimMode) -> FimSpec {
        FimSpec { lang, lang_st: Status::Known, suffix_lang_st: None, mode }
    }
}

/// İki bölgeli nedensel gözlemci (küresel saat).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FimObserver {
    left: Observer,
    right: Observer,
    sec: u8,
    t: u32,
}

impl FimObserver {
    pub fn new(spec: FimSpec, cfg: crate::lexer::LexConfig) -> FimObserver {
        let mut right = Observer::new(spec.lang, spec.suffix_lang_st.unwrap_or(spec.lang_st), cfg);
        right.shift(SUFFIX_TAG, SUFFIX_TAG);
        FimObserver { left: Observer::new(spec.lang, spec.lang_st, cfg), right, sec: section::CONTROL, t: 0 }
    }

    /// Bir token gözler: `(satır, bölüm)`. FIM kontrolleri etkin bölgeyi değiştirir; içerik
    /// tokenları etkin bölgenin gözlemcisine küresel saatle gider.
    pub fn observe(&mut self, v: &Vocab, id: u32, out: &mut ObsOut) -> (Row, u8) {
        let sec = match id {
            FIM_PREFIX => {
                self.sec = section::PREFIX;
                section::CONTROL
            }
            FIM_SUFFIX => {
                self.sec = section::SUFFIX;
                section::CONTROL
            }
            FIM_MIDDLE => {
                self.sec = section::MIDDLE;
                section::CONTROL
            }
            _ if id < crate::vocab::N_SPECIAL => section::CONTROL,
            _ => self.sec,
        };
        let ob = if self.sec == section::SUFFIX { &mut self.right } else { &mut self.left };
        ob.set_clock(self.t);
        let row = ob.observe(v, id, out);
        self.t += 1;
        (row, sec)
    }

    /// Küresel saat (gözlenen token sayısı).
    pub fn tokens(&self) -> u32 {
        self.t
    }
    /// Etkin bölge.
    pub fn active(&self) -> u8 {
        self.sec
    }
    pub fn left(&self) -> &Observer {
        &self.left
    }
    pub fn right(&self) -> &Observer {
        &self.right
    }
}

/// Kodlanmış FIM örneği.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FimExample {
    pub ids: Vec<u32>,
    /// Token başına bölüm ([`section`]).
    pub section: Vec<u8>,
    /// Eğitim hedef maskesi: orta içerik tokenları ve kapanış `<|endoftext|>` = 1.
    pub loss_mask: Vec<u8>,
    /// Üretime kadar olan önek uzunluğu (`<fim_middle>` dahil).
    pub prompt_len: usize,
    /// `T × NCH` kanal değerleri / durumları ve birimler/olaylar (küresel saat).
    pub value: Vec<u8>,
    pub status: Vec<u8>,
    pub obs: ObsOut,
    /// Bölge kimlikleri (kayıpsızlık ve sızıntı denetimi için).
    pub prefix_ids: Vec<u32>,
    pub suffix_ids: Vec<u32>,
    pub middle_ids: Vec<u32>,
}

/// Sol bölge akışı: `P` beslenir ve imleçte kesilir.
fn prefix_stream(tok: &Tokenizer, spec: FimSpec, prefix: &[u8]) -> Result<(Stream, Vec<u32>)> {
    let mut s = Stream::new(tok, spec.lang, spec.lang_st, StreamOptions::default());
    let mut ids = Vec::new();
    s.push_bytes(prefix, &mut ids)?;
    s.commit(&mut ids)?;
    Ok((s, ids))
}

/// Sağ bölge: kendi sınırıyla, taze lexer (dosya sonu gerçek).
fn suffix_ids(tok: &Tokenizer, spec: FimSpec, suffix: &[u8]) -> Vec<u32> {
    let st = spec.suffix_lang_st.unwrap_or(spec.lang_st);
    tok.encode_doc_ids(crate::Doc { lang: spec.lang, lang_st: st, bytes: suffix })
}

/// Üretime kadar olan istem: `(kimlikler, bölümler)`.
fn prompt(spec: FimSpec, p: &[u32], s: &[u32]) -> (Vec<u32>, Vec<u8>) {
    let mut ids = Vec::with_capacity(p.len() + s.len() + 3);
    let mut sec = Vec::with_capacity(ids.capacity());
    let put = |ids: &mut Vec<u32>, sec: &mut Vec<u8>, x: &[u32], code: u8| {
        ids.extend_from_slice(x);
        sec.extend(std::iter::repeat(code).take(x.len()));
    };
    match spec.mode {
        FimMode::Psm => {
            put(&mut ids, &mut sec, &[FIM_PREFIX], section::CONTROL);
            put(&mut ids, &mut sec, p, section::PREFIX);
            put(&mut ids, &mut sec, &[FIM_SUFFIX], section::CONTROL);
            put(&mut ids, &mut sec, s, section::SUFFIX);
        }
        FimMode::Spm => {
            put(&mut ids, &mut sec, &[FIM_SUFFIX], section::CONTROL);
            put(&mut ids, &mut sec, s, section::SUFFIX);
            put(&mut ids, &mut sec, &[FIM_PREFIX], section::CONTROL);
            put(&mut ids, &mut sec, p, section::PREFIX);
        }
    }
    ids.push(FIM_MIDDLE);
    sec.push(section::CONTROL);
    (ids, sec)
}

/// Kimlik dizisini FIM gözlemcisinden geçirir.
pub fn observe_fim(tok: &Tokenizer, spec: FimSpec, ids: &[u32]) -> (Vec<u8>, Vec<u8>, Vec<u8>, ObsOut) {
    let mut ob = FimObserver::new(spec, tok.config().lex);
    let mut out = ObsOut::default();
    let mut value = Vec::with_capacity(ids.len() * NCH);
    let mut status = Vec::with_capacity(ids.len() * NCH);
    let mut secs = Vec::with_capacity(ids.len());
    for &id in ids {
        let (r, s) = ob.observe(tok.vocab(), id, &mut out);
        value.extend_from_slice(&r.value);
        status.extend_from_slice(&r.status);
        secs.push(s);
    }
    (value, status, secs, out)
}

/// Eğitim örneği: `P` (önek), `M` (gizli orta), `S` (sonek) → serileştirilmiş FIM dizisi.
pub fn encode_fim(tok: &Tokenizer, spec: FimSpec, prefix: &[u8], middle: &[u8], suffix: &[u8]) -> Result<FimExample> {
    let (mut ps, p_ids) = prefix_stream(tok, spec, prefix)?;
    let s_ids = suffix_ids(tok, spec, suffix);
    let mut m_ids = Vec::new();
    ps.push_bytes(middle, &mut m_ids)?;
    ps.commit(&mut m_ids)?;
    let (mut ids, mut sec) = prompt(spec, &p_ids, &s_ids);
    let prompt_len = ids.len();
    ids.extend_from_slice(&m_ids);
    sec.extend(std::iter::repeat(section::MIDDLE).take(m_ids.len()));
    ids.push(EOT);
    sec.push(section::CONTROL);
    let mut loss_mask = vec![0u8; ids.len()];
    for m in &mut loss_mask[prompt_len..] {
        *m = 1;
    }
    let (value, status, osec, obs) = observe_fim(tok, spec, &ids);
    debug_assert_eq!(osec, sec, "gözlemci bölümleri serileştirmeyle aynı");
    Ok(FimExample { ids, section: sec, loss_mask, prompt_len, value, status, obs, prefix_ids: p_ids, suffix_ids: s_ids, middle_ids: m_ids })
}

/// Canlı FIM oturumu: istem kimlikleri, sol öneğin yasal checkpoint'i ve gözlemci.
#[derive(Clone)]
pub struct FimSession {
    tok: Tokenizer,
    spec: FimSpec,
    /// Sol bölge akışı (kesmeden sonra; ortayı bayt olarak kodlamak için).
    stream: Stream,
    obs: FimObserver,
    prompt: Vec<u32>,
    prompt_rows: Vec<Row>,
    prompt_obs: ObsOut,
    generated: Vec<u32>,
}

impl FimSession {
    /// İstem kurar ve gözlemciyi `<fim_middle>`a kadar ilerletir.
    pub fn new(tok: &Tokenizer, spec: FimSpec, prefix: &[u8], suffix: &[u8]) -> Result<FimSession> {
        let (stream, p_ids) = prefix_stream(tok, spec, prefix)?;
        let s_ids = suffix_ids(tok, spec, suffix);
        let (prompt, _) = prompt(spec, &p_ids, &s_ids);
        let mut obs = FimObserver::new(spec, tok.config().lex);
        let mut prompt_obs = ObsOut::default();
        let prompt_rows = prompt.iter().map(|&id| obs.observe(tok.vocab(), id, &mut prompt_obs).0).collect();
        Ok(FimSession { tok: tok.clone(), spec, stream, obs, prompt, prompt_rows, prompt_obs, generated: Vec::new() })
    }

    pub fn prompt_ids(&self) -> &[u32] {
        &self.prompt
    }
    pub fn prompt_rows(&self) -> &[Row] {
        &self.prompt_rows
    }
    pub fn prompt_obs(&self) -> &ObsOut {
        &self.prompt_obs
    }
    pub fn generated(&self) -> &[u32] {
        &self.generated
    }
    pub fn spec(&self) -> FimSpec {
        self.spec
    }

    /// Üretilen bir kimliği gözler (satır `t = istem + üretilen` küresel saatinde).
    pub fn observe_token(&mut self, id: u32) -> (Row, ObsOut) {
        let mut out = ObsOut::default();
        let (row, _) = self.obs.observe(self.tok.vocab(), id, &mut out);
        self.generated.push(id);
        (row, out)
    }

    /// Ortayı bayt olarak kodlar (editörde kabul edilen metin): sol öneğin checkpoint'inden devam
    /// eder ve kesilir. Dönen kimlikler gözlemciye verilmez; gerekiyorsa `observe_token` ile verin.
    pub fn encode_middle(&mut self, bytes: &[u8]) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        self.stream.push_bytes(bytes, &mut ids)?;
        self.stream.commit(&mut ids)?;
        Ok(ids)
    }

    /// Spekülatif dal (taslak/beam): kendi gözlemci durumu ve olay kuyruğu; ana oturum değişmez.
    pub fn branch(&self) -> FimSession {
        self.clone()
    }

    /// Sol bölge akışı (yasal checkpoint için `stream().checkpoint()`).
    pub fn stream(&self) -> &Stream {
        &self.stream
    }
    pub fn observer(&self) -> &FimObserver {
        &self.obs
    }
}
