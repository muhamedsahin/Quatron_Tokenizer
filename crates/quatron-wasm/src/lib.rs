//! QuatronTokenizer WebAssembly (`wasm32-unknown-unknown`) tarayıcı bağlayıcısı.
//!
//! GitHub Pages gibi statik ortamlarda sıfır sunucuyla doğrudan tarayıcı içinde
//! `QuatronTokenizer` çalıştırır ve `web/server.py` `/api/tokenize` ile birebir aynı
//! JSON şemasını döndürür.

use quatron_core::{
    BOS, CHANNELS, DomainHint, EOS, N_SPECIAL, QuatronTokenizer, Status, VectorOptions, UNCH,
};
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use wasm_bindgen::prelude::*;

static TOKENIZERS: OnceLock<Mutex<HashMap<u32, QuatronTokenizer>>> = OnceLock::new();

fn with_tokenizer<F, R>(target: u32, f: F) -> Result<R, JsValue>
where
    F: FnOnce(&QuatronTokenizer) -> R,
{
    let tgt = match target {
        65_536 | 81_920 | 97_920 => target,
        _ => 81_920,
    };
    let cache = TOKENIZERS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().map_err(|e| JsValue::from_str(&format!("lock error: {e}")))?;
    if !map.contains_key(&tgt) {
        let tok = QuatronTokenizer::from_builtin_target(tgt)
            .map_err(|e| JsValue::from_str(&format!("vocab init error: {e}")))?;
        map.insert(tgt, tok);
    }
    Ok(f(map.get(&tgt).expect("inserted")))
}

#[derive(Serialize)]
struct ChannelMeta {
    id: u8,
    name: &'static str,
    doc: &'static str,
}

#[derive(Serialize)]
struct TokenOut {
    index: usize,
    id: u32,
    text: String,
    hex: String,
    start: u64,
    end: u64,
    domain_id: u8,
    is_special: bool,
    is_think: bool,
    values: Vec<u8>,
    statuses: Vec<u8>,
}

#[derive(Serialize)]
struct TokenizeResponse {
    vocab_size: usize,
    vocab_hash: String,
    n_bytes: usize,
    n_tokens: usize,
    bytes_per_token: f64,
    lossless: bool,
    channels: Vec<ChannelMeta>,
    status_names: [&'static str; 5],
    tokens: Vec<TokenOut>,
}

fn hex_bytes(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len().saturating_mul(3));
    for (i, &x) in b.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        use std::fmt::Write;
        let _ = write!(s, "{x:02x}");
    }
    s
}

#[wasm_bindgen]
pub fn tokenize_json(
    text: &str,
    target: u32,
    domain: &str,
    bos: bool,
    eos: bool,
) -> Result<String, JsValue> {
    let hint = if domain.is_empty() || domain == "auto" {
        DomainHint::Auto
    } else {
        DomainHint::parse(domain)
            .ok_or_else(|| JsValue::from_str(&format!("unknown domain '{domain}'")))?
    };

    with_tokenizer(target, |tok| {
        let raw = text.as_bytes();
        let vec = tok.encode_vectors(raw, hint, VectorOptions { bos, eos });
        let vocab = tok.vocab();

        let inner_ids: Vec<u32> = vec
            .ids
            .iter()
            .copied()
            .filter(|&id| id != BOS && id != EOS)
            .collect();
        let lossless = tok.decode(&inner_ids).map(|d| d == raw).unwrap_or(false);

        let think_open = vocab.think_open_id();
        let think_close = vocab.think_close_id();

        let mut tokens = Vec::with_capacity(vec.ids.len());
        for (i, &tid) in vec.ids.iter().enumerate() {
            let surf = vocab.surface(tid);
            let display = if tid == BOS {
                "<s>".to_string()
            } else if tid == EOS {
                "</s>".to_string()
            } else {
                String::from_utf8_lossy(surf).into_owned()
            };
            let val_slice = &vec.value[i * UNCH..(i + 1) * UNCH];
            let st_slice = &vec.status[i * UNCH..(i + 1) * UNCH];
            tokens.push(TokenOut {
                index: i,
                id: tid,
                text: display,
                hex: hex_bytes(surf),
                start: vec.start[i],
                end: vec.end[i],
                domain_id: vec.routes[i].domain_id() as u8,
                is_special: tid < N_SPECIAL,
                is_think: Some(tid) == think_open || Some(tid) == think_close,
                values: val_slice.to_vec(),
                statuses: st_slice.to_vec(),
            });
        }

        let n_bytes = raw.len();
        let n_tokens = vec.ids.len();
        let ratio = ((n_bytes as f64 / (n_tokens.max(1) as f64)) * 1000.0).round() / 1000.0;

        let resp = TokenizeResponse {
            vocab_size: tok.vocab_size(),
            vocab_hash: vocab.hash.chars().take(12).collect(),
            n_bytes,
            n_tokens,
            bytes_per_token: ratio,
            lossless,
            channels: CHANNELS
                .iter()
                .map(|c| ChannelMeta {
                    id: c.id,
                    name: c.name,
                    doc: c.doc,
                })
                .collect(),
            status_names: Status::NAMES,
            tokens,
        };
        serde_json::to_string(&resp)
    })?
    .map_err(|e| JsValue::from_str(&format!("json error: {e}")))
}
