//! Artımlı belge: düzenlemeden sonra yalnız etkilenen bölge yeniden kodlanır.
//!
//! Seyrek checkpoint'ler (yaklaşık her [`CKPT_INTERVAL`] baytta) **varsayılan tarayıcı durumlu
//! parça başlarıdır**: `(bayt, token sırası)`. Tarayıcı kararları yalnız ileri bakar ve ileri
//! bakış bir parça başından en çok [`LOOKAHEAD`] bayttır; bu yüzden
//!
//! * düzenleme başlangıcından en az `LOOKAHEAD` bayt gerideki checkpoint'ten önceki bütün parçalar
//!   değişmez (kimlikleri olduğu gibi kalır);
//! * yeniden tarama, düzenlenmiş bölgenin sonrasında eski bir checkpoint'e (aynı varsayılan
//!   durumla, `delta` kaydırmasıyla) denk gelen parça başında durur ve kalan eski kimlikler aynen
//!   yeniden kullanılır (yeniden eşitleme).
//!
//! Sonuç her zaman [`Tokenizer::encode_ids`] ile bit bit aynıdır (testler bunu rastgele
//! düzenlemelerle denetler). Bellek: metin + kimlikler + `O(N / CKPT_INTERVAL)` checkpoint.

use crate::encoder::Tokenizer;
use crate::scan::{decide, Piece, ScanState, MAX_PIECE};
use crate::segment::{IdsSink, PieceEncoder};
use serde::Serialize;

/// Checkpoint aralığı (bayt).
pub const CKPT_INTERVAL: usize = 512;
/// Bir parça kararının parça başından itibaren en uzun ileri bakışı (+ pay).
pub const LOOKAHEAD: usize = MAX_PIECE + 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cp {
    byte: u64,
    tok: u32,
}

/// Son düzenlemenin maliyeti.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EditStats {
    pub rescanned_bytes: u64,
    pub reencoded_tokens: u64,
    pub reused_prefix_tokens: u64,
    pub reused_suffix_tokens: u64,
    /// Eski bir checkpoint'e yeniden eşitlendi (sonek yeniden kullanıldı).
    pub resynced: bool,
    pub checkpoints: usize,
}

/// Artımlı düzenlenebilir belge.
#[derive(Clone)]
pub struct IncrementalDoc {
    tok: Tokenizer,
    text: Vec<u8>,
    ids: Vec<u32>,
    cps: Vec<Cp>,
    interval: usize,
    last: EditStats,
}

impl IncrementalDoc {
    pub fn new(tok: &Tokenizer, text: &[u8]) -> IncrementalDoc {
        IncrementalDoc::with_interval(tok, text, CKPT_INTERVAL)
    }

    pub fn with_interval(tok: &Tokenizer, text: &[u8], interval: usize) -> IncrementalDoc {
        let mut d = IncrementalDoc {
            tok: tok.clone(),
            text: text.to_vec(),
            ids: Vec::new(),
            cps: Vec::new(),
            interval: interval.max(1),
            last: EditStats::default(),
        };
        let text = std::mem::take(&mut d.text);
        let mut ids = Vec::with_capacity(text.len() / 4 + 8);
        let mut cps = vec![Cp { byte: 0, tok: 0 }];
        d.scan(&text, 0, &mut ids, &mut cps, None);
        d.text = text;
        d.ids = ids;
        d.cps = cps;
        d.last = EditStats {
            rescanned_bytes: d.text.len() as u64,
            reencoded_tokens: d.ids.len() as u64,
            checkpoints: d.cps.len(),
            ..Default::default()
        };
        d
    }

    pub fn text(&self) -> &[u8] {
        &self.text
    }
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
    pub fn checkpoints(&self) -> usize {
        self.cps.len()
    }
    pub fn last_stats(&self) -> EditStats {
        self.last
    }

    /// `text[from..]`'yu varsayılan durumdan tarar; kimlikleri ve checkpoint'leri ekler.
    /// `resync = Some((eşitleme alt sınırı, delta, eski checkpoint'ler, eski kimlikler))`: alt sınırdan
    /// sonra eski bir checkpoint'e denk gelinirse durur ve `(eski checkpoint sırası)` döner.
    fn scan(&self, text: &[u8], from: usize, ids: &mut Vec<u32>, cps: &mut Vec<Cp>, resync: Option<(usize, i64, &[Cp])>) -> Option<usize> {
        let mut pos = from;
        let mut st = ScanState::default();
        let mut sink = IdsSink(ids);
        let mut pe = PieceEncoder { vocab: self.tok.vocab(), sink: &mut sink, scratch: Vec::with_capacity(16) };
        while pos < text.len() {
            if st == ScanState::default() && pos > from {
                if let Some((lo, delta, old)) = resync {
                    if pos >= lo {
                        let want = pos as i64 - delta;
                        if let Ok(k) = old.binary_search_by_key(&want, |c| c.byte as i64) {
                            return Some(k);
                        }
                    }
                }
                let last = cps.last().map(|c| c.byte as usize).unwrap_or(0);
                if pos - last >= self.interval {
                    cps.push(Cp { byte: pos as u64, tok: pe.sink.0.len() as u32 });
                }
            }
            let d = decide(&text[pos..], true, st).expect("eof ile karar verilir");
            let p = Piece { start: pos as u64, end: (pos + d.len) as u64, kind: d.kind, prefix: d.prefix, neg_host: d.next.neg > 0 };
            pe.piece(&p, &text[pos..pos + d.len]);
            pos += d.len;
            st = d.next;
        }
        None
    }

    /// `text[start..end]` aralığını `repl` ile değiştirir; kimlikleri artımlı günceller.
    pub fn edit(&mut self, start: usize, end: usize, repl: &[u8]) -> EditStats {
        assert!(start <= end && end <= self.text.len(), "düzenleme aralığı belge dışında");
        let delta = repl.len() as i64 - (end - start) as i64;
        let mut text = Vec::with_capacity((self.text.len() as i64 + delta).max(0) as usize);
        text.extend_from_slice(&self.text[..start]);
        text.extend_from_slice(repl);
        text.extend_from_slice(&self.text[end..]);
        // düzenlemeden en az LOOKAHEAD bayt gerideki son checkpoint
        let ci = self.cps.iter().rposition(|c| c.byte as usize + LOOKAHEAD <= start).unwrap_or(0);
        let base = self.cps[ci];
        let mut ids: Vec<u32> = self.ids[..base.tok as usize].to_vec();
        let mut cps: Vec<Cp> = self.cps[..=ci].to_vec();
        let old_after: Vec<Cp> = self.cps[ci + 1..].iter().copied().filter(|c| c.byte as usize >= end).collect();
        let n0 = ids.len();
        let hit = self.scan(&text, base.byte as usize, &mut ids, &mut cps, Some((start + repl.len(), delta, &old_after)));
        let mut st = EditStats { reused_prefix_tokens: n0 as u64, ..Default::default() };
        st.reencoded_tokens = (ids.len() - n0) as u64;
        match hit {
            Some(k) => {
                let c = old_after[k];
                let new_byte = (c.byte as i64 + delta) as u64;
                st.rescanned_bytes = new_byte - base.byte;
                let shift = ids.len() as i64 - c.tok as i64;
                st.reused_suffix_tokens = (self.ids.len() - c.tok as usize) as u64;
                ids.extend_from_slice(&self.ids[c.tok as usize..]);
                if cps.last().map(|x| x.byte) != Some(new_byte) {
                    cps.push(Cp { byte: new_byte, tok: (c.tok as i64 + shift) as u32 });
                }
                let rest = self.cps.iter().filter(|x| x.byte > c.byte);
                cps.extend(rest.map(|x| Cp { byte: (x.byte as i64 + delta) as u64, tok: (x.tok as i64 + shift) as u32 }));
                st.resynced = true;
            }
            None => st.rescanned_bytes = text.len() as u64 - base.byte,
        }
        self.text = text;
        self.ids = ids;
        self.cps = cps;
        st.checkpoints = self.cps.len();
        self.last = st;
        st
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::Rng;

    #[test]
    fn random_edits_match_full_reencode() {
        let t = Tokenizer::builtin();
        let base = "The quick brown fox didn't jump over the lazy dog.\nThey've been working since 1999; it's done!\n  Indented line\twith tabs.\n";
        let mut rng = Rng::new(5);
        for interval in [16usize, 64, 512] {
            let mut d = IncrementalDoc::with_interval(&t, base.repeat(40).as_bytes(), interval);
            assert_eq!(d.ids(), &t.encode_ids(d.text())[..]);
            for _ in 0..300 {
                let n = d.text().len();
                let s = rng.below(n as u64 + 1) as usize;
                let e = (s + rng.below(12) as usize).min(n);
                let pieces: [&[u8]; 8] = [b"", b"x", b" ", b"\n", b"n't", b"'s ", b"word ", "café—\n".as_bytes()];
                let r = pieces[rng.below(8) as usize];
                let st = d.edit(s, e, r);
                assert_eq!(d.ids(), &t.encode_ids(d.text())[..], "interval={interval} edit {s}..{e} -> {r:?}");
                assert!(st.reencoded_tokens as usize <= d.ids().len());
            }
        }
        // büyük belge: yerel düzenleme yalnız küçük bir bölgeyi yeniden tarar
        let mut d = IncrementalDoc::new(&t, base.repeat(2000).as_bytes());
        let mid = d.text().len() / 2;
        let st = d.edit(mid, mid + 3, b"XYZ");
        assert!(st.resynced && st.rescanned_bytes < 4 * (LOOKAHEAD + CKPT_INTERVAL) as u64, "{st:?}");
        assert_eq!(d.ids(), &t.encode_ids(d.text())[..]);
    }
}
