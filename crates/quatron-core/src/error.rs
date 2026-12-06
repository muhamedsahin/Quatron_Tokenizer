//! Hata türleri.

use std::fmt;

pub type Result<T> = std::result::Result<T, QuatronError>;

#[derive(Debug)]
pub enum QuatronError {
    Io(String),
    Vocab(String),
    Config(String),
    Checkpoint(String),
    Schema(String),
    Json(serde_json::Error),
}

impl fmt::Display for QuatronError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuatronError::Io(m) => write!(f, "G/Ç hatası: {m}"),
            QuatronError::Vocab(m) => write!(f, "sözlük hatası: {m}"),
            QuatronError::Config(m) => write!(f, "yapılandırma hatası: {m}"),
            QuatronError::Checkpoint(m) => write!(f, "checkpoint hatası: {m}"),
            QuatronError::Schema(m) => write!(f, "şema/parça hatası: {m}"),
            QuatronError::Json(e) => write!(f, "JSON hatası: {e}"),
        }
    }
}

impl std::error::Error for QuatronError {}

impl From<serde_json::Error> for QuatronError {
    fn from(e: serde_json::Error) -> Self {
        QuatronError::Json(e)
    }
}

impl From<codex_core::CodexError> for QuatronError {
    fn from(e: codex_core::CodexError) -> Self {
        QuatronError::Vocab(e.to_string())
    }
}

impl From<english_core::EnError> for QuatronError {
    fn from(e: english_core::EnError) -> Self {
        QuatronError::Vocab(e.to_string())
    }
}
