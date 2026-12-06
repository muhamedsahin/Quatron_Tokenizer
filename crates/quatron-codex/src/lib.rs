//! # codex-core
//!
//! Kod odaklı, kayıpsız, nedensel tokenizer çekirdeği (Faz 1).
//!
//! * [`lexer`]: O(N), sabit bellekli, bayt beslemeli lexer (dil paketleri, URL/Path).
//! * [`vocab`] / [`bpe`]: korumalı atomlar + öğrenilmiş birleştirmeler, 256 bayt yedeği.
//! * [`segment`]: lexer parçaları → tanımlayıcı alt bölümleme → BPE → kimlikler.
//! * [`observe`]: token sınırlarında yapısal kanallar (`available_at <= t`).
//! * [`encoder`]: [`Tokenizer`] — `encode_ids`, toplu kodlama, `encode_vectors`.
//! * [`stream`]: artımlı `push_bytes` / `observe_token` / `checkpoint`.
//! * [`shard`]: KOKTEN2S uyumlu parça/manifesto yazımı (atomik), `verify_corpus`, `ShardSampler`.
//! * [`train`]: kaynak toplama, grup özetli eğitim/test ayrımı, BPE sözlük eğitimi.
//! * [`registry`]: kanal kayıt defteri (`core.*` / `code.*`), durum kodları 0..4.

pub mod bpe;
pub mod cache;
pub mod diff;
pub mod edit;
pub mod encoder;
pub mod error;
pub mod fim;
pub mod grammar;
pub mod hash;
pub mod k2s;
pub mod lang;
pub mod lexer;
pub mod observe;
pub mod par;
pub mod registry;
pub mod repo;
pub mod segment;
pub mod shard;
pub mod stream;
pub mod train;
pub mod unified;
pub mod vocab;

pub use cache::{CacheKey, CacheStats, IdCache, Reuse};
pub use encoder::{Doc, TokConfig, Tokenizer, VectorOptions, Vectors};
pub use edit::{incremental_edit, EditStats, IncrementalDoc};
pub use error::{CodexError, Result};
pub use fim::{encode_fim, FimExample, FimMode, FimObserver, FimSession, FimSpec};
pub use lang::Lang;
pub use par::{encode_parallel, ParConfig, ParOutput, ParReport, Strategy};
pub use registry::Status;
pub use segment::{IdsSink, Offsets, TokenSink};
pub use stream::{Stream, StreamOptions};
pub use vocab::{Profile, Vocab};

/// Crate sürümü.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
