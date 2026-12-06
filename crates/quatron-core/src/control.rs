//! Ortak kontrol düzeni (`0..16`), bayt yedeği (`16..272`) ve V3 düşünme sınırları
//! (`<think>` / `</think>`).
//!
//! Üç alt motor (`KoktenV2`, `Codex_Tokenizer`, `English_Tokenizer`) birebir aynı `0..16`
//! kontrol yuvalarını ve `16..272` tek-bayt aralığını paylaşır.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const PAD: u32 = 0;
pub const UNK: u32 = 1;
pub const BOS: u32 = 2;
pub const EOS: u32 = 3;
pub const MASK: u32 = 4;
pub const SEP: u32 = 5;
pub const CLS: u32 = 6;
pub const EOT: u32 = 7;

/// Chat rolleri (KoktenV2 / Codex / English ortak).
pub const CHAT_USER: u32 = 8;
pub const CHAT_ASSISTANT: u32 = 9;
pub const CHAT_SYSTEM: u32 = 10;

/// FIM rolleri (`codex-fim-v1`).
pub const FIM_PREFIX: u32 = 11;
pub const FIM_MIDDLE: u32 = 12;
pub const FIM_SUFFIX: u32 = 13;
pub const FIM_PAD: u32 = 14;
pub const EXTRA_7: u32 = 15;

pub const N_SPECIAL: u32 = 16;
pub const BYTE_BASE: u32 = 16;
pub const N_BASE: u32 = BYTE_BASE + 256;

/// `0..16` fiziksel kontrol yuva adları (üç motorla birebir aynı).
pub const SPECIALS: [&str; 16] = [
    "<pad>",
    "<unk>",
    "<s>",
    "</s>",
    "<mask>",
    "<sep>",
    "<cls>",
    "<|endoftext|>",
    "<extra_0>",
    "<extra_1>",
    "<extra_2>",
    "<extra_3>",
    "<extra_4>",
    "<extra_5>",
    "<extra_6>",
    "<extra_7>",
];

/// Görüntüleme/rol adları (`0..16` insan-okunur adları).
pub const ROLE_NAMES: [&str; 16] = [
    "<pad>",
    "<unk>",
    "<s>",
    "</s>",
    "<mask>",
    "<sep>",
    "<cls>",
    "<|endoftext|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<fim_prefix>",
    "<fim_middle>",
    "<fim_suffix>",
    "<fim_pad>",
    "<extra_7>",
];

/// Kontrol rolü kaydı: `(kimlik, yuva adı, rol adı, görev)`.
pub const CONTROL_ROLES: [(u32, &str, &str, &str); 7] = [
    (CHAT_USER, "<extra_0>", "<|user|>", "chat"),
    (CHAT_ASSISTANT, "<extra_1>", "<|assistant|>", "chat"),
    (CHAT_SYSTEM, "<extra_2>", "<|system|>", "chat"),
    (FIM_PREFIX, "<extra_3>", "<fim_prefix>", "fim"),
    (FIM_MIDDLE, "<extra_4>", "<fim_middle>", "fim"),
    (FIM_SUFFIX, "<extra_5>", "<fim_suffix>", "fim"),
    (FIM_PAD, "<extra_6>", "<fim_pad>", "fim"),
];

/// Quatron V3 düşünme (reasoning) sınır yüzeyleri.
///
/// `0..16` kontrol sözleşmesini bozmadan, her `UnifiedVocab` derlemesinde içerik bloğunun
/// başında garantili tekil yüzey satırları olarak açılırlar. Böylece:
/// * `decode([think_open_id]) == b"<think>"` ve `decode([think_close_id]) == b"</think>"`
///   (%100 bayt kayıpsızdır),
/// * `0..16` aralığı KoktenV2/Codex/English ile bit düzeyinde uyumlu kalır,
/// * yönlendirici (`Router`) düz metinde bu sınırları tek token olarak yayar ve `core.control`
///   kanalında `THINK_OPEN` / `THINK_CLOSE` işaretler.
pub const THINK_OPEN_SURFACE: &str = "<think>";
pub const THINK_CLOSE_SURFACE: &str = "</think>";

/// V3 düşünme sınır kayıt bilgisi.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkContract {
    pub open_id: Option<u32>,
    pub close_id: Option<u32>,
}

/// Kontrol yuva adı veya rol adından `0..16` kimliğini çözer.
pub fn special_id(name: &str) -> Option<u32> {
    if let Some(i) = SPECIALS.iter().position(|&s| s == name) {
        return Some(i as u32);
    }
    CONTROL_ROLES.iter().find(|r| r.2 == name).map(|r| r.0)
}

/// `0..16` kimliğinin rol/yuva adını döndürür.
pub fn control_name(id: u32) -> Option<&'static str> {
    ROLE_NAMES.get(id as usize).copied()
}

/// Ortak kontrol rolü tablosunun üç alt motorla tutarlılığını doğrular.
pub fn validate_controls() -> std::result::Result<(), String> {
    if codex_core::vocab::SPECIALS != SPECIALS {
        return Err("Codex SPECIALS ortak düzenle uyuşmuyor".into());
    }
    if english_core::vocab::SPECIALS != SPECIALS {
        return Err("English SPECIALS ortak düzenle uyuşmuyor".into());
    }
    if kokten2::vocab::SPECIALS != SPECIALS {
        return Err("KoktenV2 SPECIALS ortak düzenle uyuşmuyor".into());
    }
    codex_core::vocab::validate_control_roles()?;
    let mut seen = BTreeSet::new();
    for &(id, slot, role, task) in &CONTROL_ROLES {
        if !(4..N_SPECIAL).contains(&id) || id == EOT || !seen.insert(id) {
            return Err(format!("kontrol rolü {id} ({role}) geçersiz"));
        }
        if SPECIALS[id as usize] != slot || role.is_empty() || !matches!(task, "chat" | "fim") {
            return Err(format!("kontrol rolü {id} yuva/görev uyuşmazlığı"));
        }
    }
    Ok(())
}
