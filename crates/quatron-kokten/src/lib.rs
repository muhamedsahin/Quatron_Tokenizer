//! # Kökten v2 — büyük dil modelleri için Türkçe tokenizer
//!
//! Aynı metinden iki ürün:
//!
//! 1. **Yüzey kimlikleri** — kök ve ek sınırlarına duyarlı, kayıpsız, v1 `stable`
//!    sözleşmesiyle birebir aynı token dizisi (eski checkpoint'ler yeniden eğitilmez).
//! 2. **Dilbilgisi vektörleri** — aynı dizinin üzerinde okunabilen biçimbilim,
//!    UD kanalları, durum/güven bilgisi, cümle sınırı adayları ve her bilginin
//!    nedensel erişim anı (`available_at`).
//!
//! ## Katmanlar
//!
//! | Modül | Görev |
//! |---|---|
//! | [`alphabet`], [`phon`], [`morph`], [`grammar`], [`lexicon`] | Türkçe ses, ek envanteri ve ek dizilimi (v1) |
//! | [`trie`], [`tables`], [`search`] | Düz tablolar, açık yığınlı arama, kanonik top-k (CPU = GPU) |
//! | [`analyzer`] | Kompakt aday kayıtları, yüzeyle tutarlı seçim |
//! | [`pretok`], [`vocab`], [`bpe`], [`cache`], [`encoder`] | Birleşik tarayıcı, öbek önbelleği, sıfır kopyalı yazıcılar |
//! | [`features`], [`context`], [`boundary`], [`doc`] | Kanal kayıt defteri, bağlam, sınır, şema v2 sütunları |
//! | [`stream`] | Nedensel akış durum makinesi (`push_bytes` / `observe_token`) |
//! | [`solve`], [`corpus`] | Toplu çözücü arayüzü (GPU havuzu), parçalı derlem ve manifesto |
//! | [`llm`] | Belge, sohbet (SFT) ve tercih (DPO) serileştirmesi, dolgusuz paketleme |
//! | [`v1`] | v1 API'si birebir (eski kod tek satır değişiklikle çalışır) |
//!
//! ```no_run
//! use kokten2::{Tokenizer, doc::{Channels, VectorOptions}};
//! let tok = Tokenizer::new();
//! let ids = tok.encode_ids("Elma yedim.");
//! assert_eq!(ids, vec![1735, 3465, 600, 125, 62]);
//! let v = tok.encode_vectors("Elma yedim.", &VectorOptions::default()).unwrap();
//! assert_eq!(tok.decode(&v.token_id), "Elma yedim.");
//! ```

pub mod alphabet;
pub mod analyzer;
pub mod boundary;
pub mod bpe;
pub mod cache;
pub mod context;
pub mod corpus;
pub mod doc;
pub mod encoder;
pub mod error;
pub mod features;
pub mod grammar;
pub mod hash;
pub mod lexicon;
pub mod llm;
pub mod morph;
pub mod numbers;
pub mod phon;
pub mod pretok;
pub mod search;
pub mod solve;
pub mod stream;
pub mod tables;
pub mod trie;
pub mod v1;
pub mod vocab;

pub use analyzer::{Analyzer, Cand, UnitAnalysis, UnitKind};
pub use context::Context;
pub use doc::{Channels, DocVectors, VectorOptions};
pub use encoder::{Encoding, FlatIds, Tokenizer, TokenizerConfig};
pub use error::KoktenError;
pub use solve::{BatchSolver, CpuSolver, SolveReport};
pub use stream::{Stream, StreamEvent, StreamOptions};
pub use vocab::Vocab;

/// Kütüphane sürümü.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
