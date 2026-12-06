//! Ortak hata türü.

use std::fmt;

/// CodexTokenizer hata sınıfları. Her sınıf ayrı bir Python istisnasına eşlenir.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodexError {
    /// Dosya/G/Ç hatası.
    Io(String),
    /// Biçim/şema ihlali (bozuk shard, yanlış magic, checksum, ofset …).
    Schema(String),
    /// Sözlük hatası (eksik bayt kimliği, yinelenen yüzey, hash uyuşmazlığı …).
    Vocab(String),
    /// Yapılandırma/argüman hatası.
    Config(String),
    /// Checkpoint uyuşmazlığı (varyant, sözlük veya dil paketi özeti farklı).
    Checkpoint(String),
}

impl fmt::Display for CodexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodexError::Io(s) => write!(f, "G/Ç hatası: {s}"),
            CodexError::Schema(s) => write!(f, "şema hatası: {s}"),
            CodexError::Vocab(s) => write!(f, "sözlük hatası: {s}"),
            CodexError::Config(s) => write!(f, "yapılandırma hatası: {s}"),
            CodexError::Checkpoint(s) => write!(f, "checkpoint hatası: {s}"),
        }
    }
}

impl std::error::Error for CodexError {}

impl From<std::io::Error> for CodexError {
    fn from(e: std::io::Error) -> Self {
        CodexError::Io(e.to_string())
    }
}

impl From<serde_json::Error> for CodexError {
    fn from(e: serde_json::Error) -> Self {
        CodexError::Schema(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, CodexError>;
