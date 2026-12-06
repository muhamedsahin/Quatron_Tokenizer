//! # quatron-core
//!
//! Üç mevcut Rust tokenizer motorunu (`KoktenV2`, `Codex_Tokenizer`, `English_Tokenizer`)
//! tek bir ortak çatı altında birleştiren, sıfır gereksiz ayırmalı, `O(N)` tek geçişli,
//! nedensel (`available_at <= t`) birleşik tokenizer çekirdeği.
//!
//! * [`control`]: Ortak `0..16` kontrol yuvaları, `16..272` tek bayt yedeği, `<think>`/`</think>` V3 sınırları.
//! * [`unified`]: `UnifiedVocab` (`65_536 / 81_920 / 97_920`, 128 hizalı), tek bayt havuzu, düz `O(1)` `Vec<u32>` LUT.
//! * [`router`]: Sabit `O(1)` bellekli nedensel çok-alanlı yönlendirici (TR / EN / 22 dil Kod / LaTeX Math / `<think>`).
//! * [`channels`]: Ortak sabit genişlikli `UnifiedRow` (`20 × uint8` değer + durum `0..4`) ve nedensel gözlemci.
//! * [`tokenizer`]: [`QuatronTokenizer`] — `encode_ids`, `encode_batch_flat` (`rayon`), `decode`, `encode_vectors`.
//! * [`stream`]: Artımlı [`Stream`] (`push_bytes`, `observe_token`, `checkpoint`, `restore`).
//! * [`shard`]: Atomik `KOKTEN2S` korpus yazıcı/doğrulayıcı (`--resume`, `--replay`) ve [`ShardSampler`].

pub mod channels;
pub mod control;
pub mod error;
pub mod hash;
pub mod router;
pub mod shard;
pub mod stream;
pub mod tokenizer;
pub mod unified;

pub use channels::{ChannelInfo, Status, UnifiedObserver, UnifiedRow, UnifiedUnit, CHANNELS, UNCH};
pub use control::{
    BOS, BYTE_BASE, CHAT_ASSISTANT, CHAT_SYSTEM, CHAT_USER, CLS, CONTROL_ROLES, EOS, EOT, EXTRA_7, FIM_MIDDLE, FIM_PAD,
    FIM_PREFIX, FIM_SUFFIX, MASK, N_BASE, N_SPECIAL, PAD, ROLE_NAMES, SEP, SPECIALS, THINK_CLOSE_SURFACE,
    THINK_OPEN_SURFACE, UNK,
};
pub use error::{QuatronError, Result};
pub use router::{DomainHint, DomainId, Route, Router};
pub use shard::{CorpusConfig, Manifest, SampleBatch, Shard, ShardSampler};
pub use stream::{Observed, Stream, StreamOptions};
pub use tokenizer::{Doc, Offsets, QuatronTokenizer, VectorOptions, Vectors};
pub use unified::{ReducedEngines, RowKind, SourceInfo, UnifiedConfig, UnifiedStats, UnifiedVocab, VocabDomain, ALIGN, TARGETS};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
