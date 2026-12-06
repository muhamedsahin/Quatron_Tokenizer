//! Bit eşit paralel kodlama.
//!
//! Tek bir büyük belge, **güvenli bölme noktalarından** parçalara ayrılıp paralel kodlanır:
//! `p` noktası, `bytes[p-1] == '\n'` ve `bytes[p]` yatay boşluk/satır sonu (S/N) sınıfında değilse
//! güvenlidir. Gerekçe (`scan.rs`): satır sonu ile biten parça (`Newline` ya da satır sonlarını
//! yutan `Punct`) tam `p`'de biter, kararı tarayıcı durumunu varsayılana döndürür, `'\n'` hiçbir
//! parçanın öneki olamaz ve kararlar yalnız ileriye bakar. Dolayısıyla
//! `encode(a ‖ b) = encode(a) ‖ encode(b)` olur. Dikiş doğrulaması: her sol parçanın taraması
//! varsayılan durumla bitmelidir; bitmezse (kural dışı bir durum) bütün belge seri kodlanır.

use crate::encoder::Tokenizer;
use crate::scan::{char_at, scan_all, Class, ScanState};
use crate::segment::{IdsSink, Offsets, PieceEncoder};
use rayon::prelude::*;
use serde::Serialize;

/// Varsayılan hedef parça boyutu.
pub const DEFAULT_CHUNK: usize = 1 << 16;

pub const PAR_RULES: &str =
    "en-par-v1: split only at p with bytes[p-1]=='\\n' and class(bytes[p]) not in {S,N}; every left chunk must end in the default scan state, otherwise serial fallback";

/// Paralel kodlama istatistiği.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ParStats {
    pub chunks: usize,
    /// Dikiş doğrulaması başarısız oldu ve seri kodlamaya düşüldü.
    pub fallback: bool,
}

/// `p` güvenli bölme noktası mı?
pub fn is_safe_split(bytes: &[u8], p: usize) -> bool {
    p > 0 && p < bytes.len() && bytes[p - 1] == b'\n' && !matches!(char_at(bytes, p, true).map(|c| c.0), Some(Class::S | Class::N))
}

/// Güvenli bölme noktaları (`0` ve `len` dahil); parçalar yaklaşık `target` bayt.
pub fn split_points(bytes: &[u8], target: usize) -> Vec<usize> {
    let target = target.max(1);
    let mut cuts = vec![0usize];
    let mut want = target;
    while want < bytes.len() {
        let from = want - 1;
        let mut next = None;
        for i in memchr::memchr_iter(b'\n', &bytes[from..]) {
            let p = from + i + 1;
            if is_safe_split(bytes, p) {
                next = Some(p);
                break;
            }
        }
        match next {
            Some(p) => {
                cuts.push(p);
                want = p + target;
            }
            None => break,
        }
    }
    if *cuts.last().unwrap() != bytes.len() {
        cuts.push(bytes.len());
    }
    cuts
}

impl Tokenizer {
    /// Paralel kodlama (varsayılan parça boyutu); [`Tokenizer::encode_ids`] ile bit bit aynı.
    pub fn encode_parallel(&self, bytes: &[u8]) -> Vec<u32> {
        self.encode_parallel_with(bytes, DEFAULT_CHUNK).0
    }

    /// Paralel kodlama, parça boyutu verilerek.
    pub fn encode_parallel_with(&self, bytes: &[u8], chunk: usize) -> (Vec<u32>, ParStats) {
        let cuts = split_points(bytes, chunk);
        let n = cuts.len() - 1;
        if n <= 1 {
            return (self.encode_ids(bytes), ParStats { chunks: n, fallback: false });
        }
        let parts: Vec<(Vec<u32>, ScanState)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (a, b) = (cuts[i], cuts[i + 1]);
                let mut ids = Vec::with_capacity((b - a) / 4 + 8);
                let mut sink = IdsSink(&mut ids);
                let mut pe = PieceEncoder { vocab: self.vocab(), sink: &mut sink, scratch: Vec::with_capacity(16) };
                let st = scan_all(&bytes[a..b], a as u64, ScanState::default(), |p| pe.piece(&p, &bytes[p.start as usize..p.end as usize]));
                (ids, st)
            })
            .collect();
        if parts[..n - 1].iter().any(|p| p.1 != ScanState::default()) {
            return (self.encode_ids(bytes), ParStats { chunks: n, fallback: true });
        }
        let total = parts.iter().map(|p| p.0.len()).sum();
        let mut out = Vec::with_capacity(total);
        for (ids, _) in parts {
            out.extend_from_slice(&ids);
        }
        (out, ParStats { chunks: n, fallback: false })
    }

    /// Paralel kodlama + bayt aralıkları ([`Tokenizer::encode_offsets`] ile bit bit aynı).
    pub fn encode_offsets_parallel(&self, bytes: &[u8], chunk: usize) -> Offsets {
        let cuts = split_points(bytes, chunk);
        let n = cuts.len() - 1;
        if n <= 1 {
            return self.encode_offsets(bytes);
        }
        let parts: Vec<(Offsets, ScanState)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (a, b) = (cuts[i], cuts[i + 1]);
                let mut o = Offsets::default();
                let mut pe = PieceEncoder { vocab: self.vocab(), sink: &mut o, scratch: Vec::with_capacity(16) };
                let st = scan_all(&bytes[a..b], a as u64, ScanState::default(), |p| pe.piece(&p, &bytes[p.start as usize..p.end as usize]));
                (o, st)
            })
            .collect();
        if parts[..n - 1].iter().any(|p| p.1 != ScanState::default()) {
            return self.encode_offsets(bytes);
        }
        let mut out = Offsets::default();
        for (o, _) in parts {
            out.ids.extend_from_slice(&o.ids);
            out.start.extend_from_slice(&o.start);
            out.end.extend_from_slice(&o.end);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_points_and_bit_equality() {
        let t = Tokenizer::builtin();
        let text = "line one\nline two\n\n  indented\n\tTab\nx\r\ny\n'quoted'\n\n\n.end\n";
        assert!(is_safe_split(text.as_bytes(), 9));
        assert!(!is_safe_split(text.as_bytes(), 18), "boş satır: sonraki bayt N");
        let cuts = split_points(text.as_bytes(), 1);
        assert!(cuts.windows(2).all(|w| w[0] < w[1]));
        for &c in &cuts[1..cuts.len() - 1] {
            assert!(is_safe_split(text.as_bytes(), c));
        }
        for chunk in [1, 3, 8, 64, 1 << 20] {
            let (ids, st) = t.encode_parallel_with(text.as_bytes(), chunk);
            assert_eq!(ids, t.encode_ids(text.as_bytes()), "chunk={chunk}");
            assert!(!st.fallback);
            assert_eq!(t.encode_offsets_parallel(text.as_bytes(), chunk), t.encode_offsets(text.as_bytes()));
        }
    }
}
