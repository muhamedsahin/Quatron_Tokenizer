//! Komut satırı argüman ayrıştırıcısı (sıfır dış bağımlılık).

use std::collections::BTreeMap;

pub struct Parsed {
    pub cmd: String,
    pub flags: BTreeMap<String, Vec<String>>,
    pub pos: Vec<String>,
}

impl Parsed {
    pub fn has(&self, k: &str) -> bool {
        self.flags.contains_key(k)
    }

    pub fn opt(&self, k: &str) -> Option<&str> {
        self.flags.get(k).and_then(|v| v.last()).map(|s| s.as_str())
    }

    pub fn req(&self, k: &str) -> Result<&str, String> {
        self.opt(k).ok_or_else(|| format!("eksik zorunlu seçenek: --{k}"))
    }

    pub fn usize(&self, k: &str, default: usize) -> Result<usize, String> {
        match self.opt(k) {
            Some(v) => v.parse::<usize>().map_err(|_| format!("--{k}: geçersiz sayı '{v}'")),
            None => Ok(default),
        }
    }

    pub fn u32_opt(&self, k: &str) -> Result<Option<u32>, String> {
        match self.opt(k) {
            Some(v) => v.parse::<u32>().map(Some).map_err(|_| format!("--{k}: geçersiz sayı '{v}'")),
            None => Ok(None),
        }
    }
}

const VALUE_FLAGS: &[&str] = &[
    "domain",
    "vocab",
    "target",
    "chunk",
    "checkpoint-at",
    "out",
    "code",
    "tr",
    "en",
    "weights",
    "input",
    "docs-per-shard",
    "text-field",
    "repeat",
    "name",
];

pub fn parse(args: &[String]) -> Result<Parsed, String> {
    if args.is_empty() {
        return Err("alt komut gerekli (yardım için --help)".into());
    }
    let cmd = args[0].clone();
    let mut flags: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut pos = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--" {
            pos.extend(args[i + 1..].iter().cloned());
            break;
        }
        if let Some(rest) = a.strip_prefix("--") {
            if let Some((k, v)) = rest.split_once('=') {
                flags.entry(k.to_string()).or_default().push(v.to_string());
            } else if VALUE_FLAGS.contains(&rest) {
                i += 1;
                if i >= args.len() {
                    return Err(format!("--{rest} değer bekliyor"));
                }
                flags.entry(rest.to_string()).or_default().push(args[i].clone());
            } else {
                flags.entry(rest.to_string()).or_default().push("1".to_string());
            }
        } else {
            pos.push(a.clone());
        }
        i += 1;
    }
    Ok(Parsed { cmd, flags, pos })
}
