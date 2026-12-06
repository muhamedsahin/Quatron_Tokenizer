//! Hata türleri.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KoktenError {
    /// Geçersiz UTF-8 (mutlak bayt konumu).
    InvalidUtf8 { position: u64 },
    /// İstenen kanal için model paketi yüklü değil.
    ModelPackageMissing { channel: String, package: String, hint: String },
    /// Akış sözleşmesi ihlali (ör. metin ve token gözlemini karıştırmak).
    Stream(String),
    Config(String),
    Vocab(String),
    Io(String),
    /// Derlem şeması/plan uyuşmazlığı.
    Schema(String),
    /// Çözücü (GPU vb.) hatası.
    Solver(String),
}

impl fmt::Display for KoktenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KoktenError::InvalidUtf8 { position } => write!(f, "geçersiz UTF-8 (bayt {position})"),
            KoktenError::ModelPackageMissing { channel, package, hint } => {
                write!(f, "'{channel}' kanalı için model paketi yok: {package}. {hint}")
            }
            KoktenError::Stream(s) => write!(f, "akış hatası: {s}"),
            KoktenError::Config(s) => write!(f, "yapılandırma hatası: {s}"),
            KoktenError::Vocab(s) => write!(f, "sözlük hatası: {s}"),
            KoktenError::Io(s) => write!(f, "G/Ç hatası: {s}"),
            KoktenError::Schema(s) => write!(f, "şema uyuşmazlığı: {s}"),
            KoktenError::Solver(s) => write!(f, "çözücü hatası: {s}"),
        }
    }
}

impl std::error::Error for KoktenError {}

impl From<std::io::Error> for KoktenError {
    fn from(e: std::io::Error) -> Self {
        KoktenError::Io(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, KoktenError>;
