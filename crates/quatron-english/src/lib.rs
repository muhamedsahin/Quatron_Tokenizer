//! # english-core
//!
//! İngilizce için kayıpsız, kök/ek duyarlı, nedensel kanallı tokenizer çekirdeği (Faz 1, CPU).
//!
//! * [`scan`]: O(N), sabit durumlu, bayt beslemeli yüzey tarayıcısı (cl100k benzeri parçalar +
//!   klitik/olumsuzluk ayrımı, 256 bayt sınırı).
//! * [`morph`] / [`lexicon`]: çekim/türetim çözümlemesi ve el yapımı paradigma tabloları.
//! * [`vocab`] / [`bpe`] / [`segment`]: 16 kontrol + 256 bayt + birleştirmeler; kök|ek sınırı
//!   sert BPE kısıtıdır (`en-seg-v1`), `en-flat-v1` serbest BPE'dir.
//! * [`analyze`] / [`observe`]: birim çözümlemesi ve nedensel `core.*`/`en.*` kanalları
//!   (`available_at ≤ t`), hafif fiil öbeği penceresi.
//! * [`encoder`]: [`Tokenizer`] — `encode_ids`, toplu kodlama, `encode_vectors`, `analyze`.
//! * [`stream`]: artımlı `push_bytes` / `observe_token` / `finish_document` / `checkpoint`.
//! * [`shard`]: KOKTEN2S uyumlu atomik parça yazımı, `read_shard`, `verify_corpus`.
//! * [`train`]: derlem sayımı, kök sözlüğü çıkarımı, sınır kısıtlı BPE eğitimi.
//! * [`registry`]: kanal kayıt defteri, durum kodları 0..4.

pub mod analyze;
pub mod bpe;
pub mod cand;
pub mod edit;
pub mod encoder;
pub mod error;
pub mod ext;
pub mod hash;
pub mod lexicon;
pub mod morph;
pub mod mwe;
pub mod noisy;
pub mod observe;
pub mod par;
pub mod paradigm;
pub mod registry;
pub mod scan;
pub mod segment;
pub mod shard;
pub mod stream;
pub mod syntax;
pub mod teacher;
pub mod train;
pub mod unified;
pub mod vocab;

pub use edit::IncrementalDoc;
pub use encoder::{Tokenizer, UnitView, VectorOptions, Vectors};
pub use error::{EnError, Result};
pub use ext::{ExtOptions, NoiseMode, Stream2, VectorsExt};
pub use registry::Status;
pub use segment::{IdsSink, Offsets, TokenSink};
pub use stream::{Stream, StreamOptions};
pub use vocab::{Profile, Vocab};

/// Crate sürümü.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
