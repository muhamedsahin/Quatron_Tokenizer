//! # Kökten v1 uyumluluk katmanı
//!
//! v1 için yazılmış Rust kodu tek satır değişiklikle v2'de çalışır:
//!
//! ```no_run
//! use kokten2::v1 as kokten;           // önceden: (crate) kokten
//! use kokten::{Analyzer, Profile, Tokenizer, TokenizerConfig};
//!
//! let a = Analyzer::global().best("Gözlükçülerimizden");
//! assert_eq!(a.segmentation(), "Göz+lük+çü+ler+imiz+den");
//! let tok = Tokenizer::new();
//! assert_eq!(tok.encode("Elma yedim.").ids, vec![1735, 3465, 600, 125, 62]);
//! let ua = Analyzer::global().analyze_text("Senin defterin masada.", Profile::Document);
//! ```
//!
//! Sonuçlar v1 ile birebir aynıdır (aday listeleri, olasılıklar, bağlam profilleri,
//! `causal`/`document` yüzey kimlikleri, sözlük kurma/eğitme). Sözlük ve dilbilgisi
//! tabloları v2 ile tek kopya paylaşılır; kodlama v2'nin hızlı motorunda yapılır.
//! v2'nin yeni özelliklerine `Tokenizer::v2()` ve `Analyzer::v2()` ile geçilir.
//! GPU için `kokten2_gpu::v1::Gpu` kullanılır.

pub use crate::trie as datrie;
pub use crate::{alphabet, bpe, grammar, lexicon, morph, numbers, phon, pretok, search, tables};

pub mod analyzer;
pub mod encoder;
pub mod rank;
pub mod train;
pub mod vocab;

pub use analyzer::{Analysis, Analyzer, Piece, PieceKind, UnitAnalysis};
pub use encoder::{Encoding, GpuPrefill, Tokenizer, TokenizerConfig};
pub use rank::Profile;
pub use train::{train_vocab, TrainConfig};
pub use vocab::Vocab;

/// Kütüphane sürümü.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
