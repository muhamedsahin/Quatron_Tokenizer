//! Nedensel akış durum makinesi.
//!
//! İki giriş biçimi **aynı** bayt düzeyi durum makinesini paylaşır:
//!
//! * [`Stream::push_bytes`] — metin akışı. Eksik UTF-8, kapanmamış öbek ve
//!   birleşebilir boşluk bekletilir; yalnız **kesinleşmiş** tokenlar yayımlanır.
//!   Yayımlanan dizi, aynı metnin tek parça kodlamasıyla her bölmede birebir aynıdır.
//! * [`Stream::observe_token`] — model üretimi. Kabul edilen kimliğin sabit
//!   baytları işlenir, örneklenmiş kimlik **yeniden tokenize edilmez**.
//!
//! Bir yazı birimi, öbeği kapandığında (sonraki boşluk karakteri, öbek sınırı ya da
//! açık [`Stream::finish_document`] olayı) [`StreamEvent::WordClosed`] üretir.
//! `available_at`, kapanma baytını taşıyan tokenın konumudur: dil modeli bu bilgiyi
//! `x[available_at]` gözlendikten sonra kullanabilir. Bir ağ paketinin bitmesi belge
//! sonu sayılmaz. Akış `Clone`'dur; spekülatif üretimde kontrol noktası bir kopyadır.

use crate::analyzer::{UnitKind, UnitParts};
use crate::cache::UnitRec;
use crate::encoder::{tk, TokenSink, Tokenizer};
use crate::error::KoktenError;
use crate::features::{self, FeatureRow};
use crate::pretok::{self, MAX_CHUNK_BYTES};
use crate::vocab::{BOS, EOS};

/// Akış olayı.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    /// Kesinleşmiş token (yalnız metin akışında).
    Token { index: u64, id: u32, start: u64, len: u32, kind: u8, word: i64 },
    /// Bir yazı biriminin kapanması.
    WordClosed { word: u64, start: u64, end: u64, kind: UnitKind, available_at: u64, features: Option<Box<FeatureRow>> },
    /// `finish_document` sonrası.
    Finished { tokens: u64, bytes: u64, words: u64 },
}

#[derive(Clone, Debug, Default)]
pub struct StreamOptions {
    /// Kapanan birimler için (bağlamsız) kanal satırı üret.
    pub features: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Open {
    None,
    Space { start: u64 },
    Ws { start: u64 },
    Chunk { start: u64, space: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Unset,
    Text,
    Observe,
}

/// Nedensel akış.
#[derive(Clone)]
pub struct Stream<'t> {
    tok: &'t Tokenizer,
    opts: StreamOptions,
    buf: Vec<u8>,
    base: u64,
    scan: u64,
    open: Open,
    tokens: u64,
    words: u64,
    mode: Mode,
    started: bool,
    finished: bool,
    /// Gözlem kipinde işlenmekte olan tokenın konumu.
    cur_token: u64,
    /// Metin kipinde kapanma tokenı henüz yayımlanmamış birimler: (olay, kapanma baytı).
    waiting: Vec<(StreamEvent, u64)>,
}

struct Collect<'a> {
    out: &'a mut Vec<StreamEvent>,
    base: u64,
    next_index: u64,
    emit_tokens: bool,
    units: Vec<(UnitRec, u32, u32)>,
}

impl TokenSink for Collect<'_> {
    const UNITS: bool = true;
    fn token(&mut self, id: u32, start: u32, len: u32, kind: u8, unit: i32) {
        if self.emit_tokens {
            self.out.push(StreamEvent::Token { index: self.next_index, id, start: self.base + start as u64, len, kind, word: unit as i64 });
            self.next_index += 1;
        }
    }
    fn unit(&mut self, chunk_start: u32, chunk_end: u32, rec: &UnitRec) -> i32 {
        self.units.push((*rec, chunk_start, chunk_end));
        -1
    }
}

#[inline]
fn utf8_len(b: u8) -> Option<usize> {
    match b {
        0x00..=0x7F => Some(1),
        0xC2..=0xDF => Some(2),
        0xE0..=0xEF => Some(3),
        0xF0..=0xF4 => Some(4),
        _ => None,
    }
}

impl<'t> Stream<'t> {
    pub fn new(tok: &'t Tokenizer, opts: StreamOptions) -> Self {
        Stream {
            tok,
            opts,
            buf: Vec::new(),
            base: 0,
            scan: 0,
            open: Open::None,
            tokens: 0,
            words: 0,
            mode: Mode::Unset,
            started: false,
            finished: false,
            cur_token: 0,
            waiting: Vec::new(),
        }
    }

    /// Şimdiye kadar yayımlanan/gözlenen token sayısı.
    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    /// Şimdiye kadar kapanan yazı birimi sayısı.
    pub fn words(&self) -> u64 {
        self.words
    }

    /// Bekleyen (henüz kesinleşmemiş) bayt sayısı.
    pub fn pending_bytes(&self) -> usize {
        self.buf.len() - self.keep_from_rel()
    }

    fn set_mode(&mut self, m: Mode) -> Result<(), KoktenError> {
        if self.finished {
            return Err(KoktenError::Stream("belge bitti; yeni belge için yeni akış açın".into()));
        }
        if self.mode == Mode::Unset {
            self.mode = m;
        } else if self.mode != m {
            return Err(KoktenError::Stream("metin akışı ve token gözlemi aynı akışta karıştırılamaz".into()));
        }
        Ok(())
    }

    fn start(&mut self, out: &mut Vec<StreamEvent>) {
        if !self.started {
            self.started = true;
            // Gözlem kipinde BOS, kullanıcının gözlemlediği tokenlardan biridir.
            if self.tok.config.add_bos && self.mode == Mode::Text {
                out.push(StreamEvent::Token { index: 0, id: BOS, start: 0, len: 0, kind: tk::CONTROL, word: -1 });
                self.tokens = 1;
            }
        }
    }

    /// Metin baytları ekler; kesinleşen tokenlar ve kapanan birimler `out`'a yazılır.
    pub fn push_bytes(&mut self, bytes: &[u8], out: &mut Vec<StreamEvent>) -> Result<(), KoktenError> {
        self.set_mode(Mode::Text)?;
        self.start(out);
        self.buf.extend_from_slice(bytes);
        self.advance(out, false)
    }

    pub fn push_str(&mut self, s: &str, out: &mut Vec<StreamEvent>) -> Result<(), KoktenError> {
        self.push_bytes(s.as_bytes(), out)
    }

    /// Model üretiminde kabul edilen kimliği gözlemler.
    pub fn observe_token(&mut self, id: u32, out: &mut Vec<StreamEvent>) -> Result<(), KoktenError> {
        self.set_mode(Mode::Observe)?;
        self.start(out);
        let v = &self.tok.vocab;
        if (id as usize) >= v.len() {
            return Err(KoktenError::Stream(format!("sözlük dışı kimlik {id}")));
        }
        self.cur_token = self.tokens;
        if !v.is_special(id) {
            let b = v.bytes_of(id).to_vec();
            self.buf.extend_from_slice(&b);
            self.advance(out, false)?;
        }
        self.tokens += 1;
        Ok(())
    }

    /// Açık belge sonu olayı.
    pub fn finish_document(&mut self, out: &mut Vec<StreamEvent>) -> Result<(), KoktenError> {
        if self.finished {
            return Ok(());
        }
        if self.mode == Mode::Unset {
            self.mode = Mode::Text;
        }
        self.start(out);
        self.cur_token = self.tokens;
        self.advance(out, true)?;
        if self.tok.config.add_eos && self.mode == Mode::Text {
            out.push(StreamEvent::Token { index: self.tokens, id: EOS, start: self.scan, len: 0, kind: tk::CONTROL, word: -1 });
            self.tokens += 1;
        }
        self.finished = true;
        out.push(StreamEvent::Finished { tokens: self.tokens, bytes: self.scan, words: self.words });
        Ok(())
    }

    fn keep_from_rel(&self) -> usize {
        let keep = match self.open {
            Open::None => self.scan,
            Open::Space { start } | Open::Ws { start } => start,
            Open::Chunk { start, space } => start - space as u64,
        };
        (keep - self.base) as usize
    }

    fn advance(&mut self, out: &mut Vec<StreamEvent>, finishing: bool) -> Result<(), KoktenError> {
        loop {
            let rel = (self.scan - self.base) as usize;
            if rel >= self.buf.len() {
                break;
            }
            let b0 = self.buf[rel];
            let need = utf8_len(b0).ok_or(KoktenError::InvalidUtf8 { position: self.scan })?;
            if rel + need > self.buf.len() {
                if finishing {
                    return Err(KoktenError::InvalidUtf8 { position: self.scan });
                }
                break;
            }
            if std::str::from_utf8(&self.buf[rel..rel + need]).is_err() {
                return Err(KoktenError::InvalidUtf8 { position: self.scan });
            }
            let (cls, l) = pretok::space_class(&self.buf, rel);
            let c = self.scan;
            match self.open {
                Open::None => {
                    self.open = match cls {
                        1 => Open::Space { start: c },
                        2 => Open::Ws { start: c },
                        _ => Open::Chunk { start: c, space: false },
                    }
                }
                Open::Space { start } => {
                    if cls == 2 {
                        self.close_space(start, c, false, out);
                        self.open = Open::Ws { start: c };
                    } else if cls == 0 {
                        let merge = self.tok.config.merge_space;
                        self.close_space(start, c, merge, out);
                        self.open = Open::Chunk { start: c, space: merge };
                    }
                }
                Open::Ws { start } => {
                    if cls != 2 {
                        self.close_ws(start, c, out);
                        self.open = if cls == 1 { Open::Space { start: c } } else { Open::Chunk { start: c, space: false } };
                    }
                }
                Open::Chunk { start, space } => {
                    if cls == 0 {
                        if c + l as u64 > start + MAX_CHUNK_BYTES as u64 && c > start {
                            self.close_chunk(start, c, space, Some(c + l as u64 - 1), out);
                            self.open = Open::Chunk { start: c, space: false };
                        }
                    } else {
                        self.close_chunk(start, c, space, Some(c + l as u64 - 1), out);
                        self.open = if cls == 1 { Open::Space { start: c } } else { Open::Ws { start: c } };
                    }
                }
            }
            self.scan += l as u64;
        }
        if finishing {
            let end = self.scan;
            match self.open {
                Open::None => {}
                Open::Space { start } => self.close_space(start, end, false, out),
                Open::Ws { start } => self.close_ws(start, end, out),
                Open::Chunk { start, space } => self.close_chunk(start, end, space, None, out),
            }
            self.open = Open::None;
        }
        // kesinleşen baytları bırak
        let keep = self.keep_from_rel();
        if keep > 4096 || (keep > 0 && keep == self.buf.len()) {
            self.buf.drain(..keep);
            self.base += keep as u64;
        }
        Ok(())
    }

    fn rel(&self, abs: u64) -> usize {
        (abs - self.base) as usize
    }

    fn close_space(&mut self, start: u64, end: u64, mergeable: bool, out: &mut Vec<StreamEvent>) {
        if self.mode != Mode::Text {
            return;
        }
        let emit = (end - start) as usize - mergeable as usize;
        if emit == 0 {
            return;
        }
        let (a, b) = (self.rel(start), self.rel(start) + emit);
        let bytes = self.buf[a..b].to_vec();
        let first = out.len();
        let mut col = Collect { out, base: start, next_index: self.tokens, emit_tokens: true, units: Vec::new() };
        self.tok.encode_ws_run(&bytes, 0, &mut col);
        self.tokens = col.next_index;
        self.resolve_waiting(out, first);
    }

    /// Yeni yayımlanan tokenlar arasında kapanma baytını taşıyanı bulunan birimleri yayımlar.
    fn resolve_waiting(&mut self, out: &mut Vec<StreamEvent>, first: usize) {
        while let Some((_, cb)) = self.waiting.first() {
            let cb = *cb;
            let hit = out[first..].iter().find_map(|e| match e {
                StreamEvent::Token { index, start, len, .. } if *start <= cb && cb < *start + *len as u64 => Some(*index),
                _ => None,
            });
            let Some(idx) = hit else { break };
            let (mut ev, _) = self.waiting.remove(0);
            if let StreamEvent::WordClosed { available_at, .. } = &mut ev {
                *available_at = idx;
            }
            out.push(ev);
        }
    }

    fn close_ws(&mut self, start: u64, end: u64, out: &mut Vec<StreamEvent>) {
        self.close_space(start, end, false, out);
    }

    fn close_chunk(&mut self, start: u64, end: u64, space: bool, close_byte: Option<u64>, out: &mut Vec<StreamEvent>) {
        let from = start - space as u64;
        let (a, b) = (self.rel(from), self.rel(end));
        // geçerli UTF-8: karakterler tek tek doğrulandı
        let text = std::str::from_utf8(&self.buf[a..b]).expect("doğrulanmış UTF-8").to_string();
        let text_mode = self.mode == Mode::Text;
        let first = out.len();
        let mut col = Collect { out, base: from, next_index: self.tokens, emit_tokens: text_mode, units: Vec::new() };
        self.tok.encode_chunk_at(&text, space as usize, text.len(), space, &mut col);
        let units = std::mem::take(&mut col.units);
        if text_mode {
            self.tokens = col.next_index;
            // önceki öbeğin kapanma karakteri bu öbeğin ilk tokenında olabilir (" kapı")
            self.resolve_waiting(out, first);
        }
        // metin kipinde kapanma tokenı sonra yayımlanır (bekletilir); gözlem kipinde şimdiki token
        let available_at = if text_mode { self.tokens } else { self.cur_token };
        let wait = text_mode && close_byte.is_some();
        let feats = self.opts.features;
        for (u, cs, _) in units {
            let (us, ue) = (u.start + cs, u.end + cs);
            let f = if feats {
                let ut = &text[us as usize..ue as usize];
                let parts = UnitParts { kind: u.kind, base_end: u.base_end - u.start, apos_end: u.apos_end - u.start, len: u.end - u.start };
                let ua = self.tok.analyze_unit_cached(ut, &parts);
                let mut row = FeatureRow::default();
                features::word_features(&ua, ut, &mut row);
                Some(Box::new(row))
            } else {
                None
            };
            let ev = StreamEvent::WordClosed { word: self.words, start: from + us as u64, end: from + ue as u64, kind: u.kind, available_at, features: f };
            if wait {
                self.waiting.push((ev, close_byte.unwrap()));
            } else {
                out.push(ev);
            }
            self.words += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::{Channels, VectorOptions};

    fn tok() -> &'static Tokenizer {
        static T: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
        T.get_or_init(Tokenizer::new)
    }

    type Closed = Vec<(u64, u64, u64, UnitKind, u64)>;

    fn split_run(text: &str, cuts: &[usize]) -> (Vec<u32>, Closed) {
        let mut s = Stream::new(tok(), StreamOptions::default());
        let mut ev = Vec::new();
        let b = text.as_bytes();
        let mut prev = 0;
        for &c in cuts {
            s.push_bytes(&b[prev..c], &mut ev).unwrap();
            prev = c;
        }
        s.push_bytes(&b[prev..], &mut ev).unwrap();
        s.finish_document(&mut ev).unwrap();
        collect(&ev)
    }

    fn collect(ev: &[StreamEvent]) -> (Vec<u32>, Closed) {
        let mut ids = Vec::new();
        let mut closed = Vec::new();
        for e in ev {
            match e {
                StreamEvent::Token { index, id, .. } => {
                    assert_eq!(*index as usize, ids.len());
                    ids.push(*id);
                }
                StreamEvent::WordClosed { word, start, end, kind, available_at, .. } => closed.push((*word, *start, *end, *kind, *available_at)),
                _ => {}
            }
        }
        (ids, closed)
    }

    fn offline(text: &str) -> (Vec<u32>, Closed) {
        let o = VectorOptions { channels: Channels::parse("causal").unwrap(), ..Default::default() };
        let d = tok().encode_vectors(text, &o).unwrap();
        let closed = (0..d.num_words())
            .map(|w| (w as u64, d.word_start[w] as u64, d.word_end[w] as u64, crate::analyzer::UnitKind::from_code(d.word_kind[w]).unwrap(), d.word_available_at[w] as u64))
            .collect();
        (d.token_id, closed)
    }

    const TEXTS: &[&str] = &[
        "Elma düştü. Elma yedim.",
        "yazar ",
        "yazar burada",
        "yazar!",
        "eve geldim kapı açıktı",
        "  Ankara’ya  3'te   gittik.\r\n\tTBMM'ye   ",
        "go\u{0308}l 🧑\u{200D}💻 https://ornek.org/a?b=c, ali@ornek.com @ada #etiket",
        "1.234,50 TL… “Kitabı” aldım!? ﷽ \u{a0}x\u{3000}y",
        "",
        "   ",
        "\n\n",
        "gel gelecek geleceğim",
    ];

    #[test]
    fn every_split_point_matches_offline() {
        for text in TEXTS {
            let reference = offline(text);
            assert_eq!(reference.0, tok().encode_ids(text));
            for cut in 0..=text.len() {
                assert_eq!(split_run(text, &[cut]), reference, "metin {text:?}, bölme {cut}");
            }
            // bayt bayt
            let all: Vec<usize> = (1..text.len()).collect();
            assert_eq!(split_run(text, &all), reference, "bayt bayt {text:?}");
        }
    }

    #[test]
    fn observe_replay_matches_text_mode() {
        for text in TEXTS {
            let (ids, closed) = offline(text);
            let mut s = Stream::new(tok(), StreamOptions::default());
            let mut ev = Vec::new();
            for &id in &ids {
                s.observe_token(id, &mut ev).unwrap();
            }
            s.finish_document(&mut ev).unwrap();
            let (_, c2) = collect(&ev);
            assert_eq!(c2, closed, "{text:?}");
        }
    }

    #[test]
    fn common_prefix_is_invariant() {
        // aynı token önekine farklı devamlar: ortak önekte yayımlanan olaylar aynı
        let a = "Ece kitabı aldı ve okudu";
        let b = "Ece kitabı aldı ve gitti";
        let pa = tok().encode_ids(a);
        let pb = tok().encode_ids(b);
        let common = pa.iter().zip(&pb).take_while(|(x, y)| x == y).count();
        assert!(common >= 4);
        let run = |ids: &[u32]| {
            let mut s = Stream::new(tok(), StreamOptions { features: true });
            let mut ev = Vec::new();
            for &id in ids {
                s.observe_token(id, &mut ev).unwrap();
            }
            ev
        };
        assert_eq!(run(&pa[..common]), run(&pb[..common]));
    }

    #[test]
    fn mixing_modes_is_rejected_and_utf8_checked() {
        let mut s = Stream::new(tok(), StreamOptions::default());
        let mut ev = Vec::new();
        s.push_str("ev", &mut ev).unwrap();
        assert!(s.observe_token(5, &mut ev).is_err());
        let mut s = Stream::new(tok(), StreamOptions::default());
        assert!(matches!(s.push_bytes(&[0x66, 0xFF], &mut ev), Err(KoktenError::InvalidUtf8 { position: 1 })));
        let mut s = Stream::new(tok(), StreamOptions::default());
        s.push_bytes(&[0xC3], &mut ev).unwrap();
        assert!(s.finish_document(&mut ev).is_err());
    }
}
