//! Ortak hata türü.

use std::fmt;

/// EnglishTokenizer hata sınıfları. Her sınıf ayrı bir Python istisnasına eşlenir.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnError {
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

impl fmt::Display for EnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EnError::Io(s) => write!(f, "G/Ç hatası: {s}"),
            EnError::Schema(s) => write!(f, "şema hatası: {s}"),
            EnError::Vocab(s) => write!(f, "sözlük hatası: {s}"),
            EnError::Config(s) => write!(f, "yapılandırma hatası: {s}"),
            EnError::Checkpoint(s) => write!(f, "checkpoint hatası: {s}"),
        }
    }
}

impl std::error::Error for EnError {}

impl From<std::io::Error> for EnError {
    fn from(e: std::io::Error) -> Self {
        EnError::Io(e.to_string())
    }
}

impl From<serde_json::Error> for EnError {
    fn from(e: serde_json::Error) -> Self {
        EnError::Schema(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, EnError>;
