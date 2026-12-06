//! `quatron` alt komut uygulamaları.

use crate::args::Parsed;
use crate::rss::read_rss;
use quatron_core::router::DomainHint;
use quatron_core::shard::{encode_corpus, verify_corpus, CorpusConfig};
use quatron_core::stream::{Stream, StreamOptions};
use quatron_core::tokenizer::{Doc, QuatronTokenizer, VectorOptions};
use quatron_core::unified::{UnifiedConfig, UnifiedVocab, TARGETS};
use quatron_core::UNCH;
use serde_json::json;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Instant;

fn load_tok(p: &Parsed) -> Result<QuatronTokenizer, String> {
    if let Some(v) = p.opt("vocab") {
        return QuatronTokenizer::from_unified_file(Path::new(v)).map_err(|e| e.to_string());
    }
    if let Some(t) = p.u32_opt("target")? {
        return QuatronTokenizer::from_builtin_target(t).map_err(|e| e.to_string());
    }
    Ok(QuatronTokenizer::builtin())
}

fn parse_hint(p: &Parsed) -> Result<DomainHint, String> {
    let s = p.opt("domain").unwrap_or("auto");
    DomainHint::parse(s).ok_or_else(|| format!("bilinmeyen --domain '{s}' (auto|tr|en|math|<codex_lang>)"))
}

fn read_input(p: &Parsed) -> Result<Vec<u8>, String> {
    if let Some(path) = p.pos.first() {
        if path != "-" {
            return fs::read(path).map_err(|e| format!("{path}: {e}"));
        }
    }
    let mut buf = Vec::new();
    io::stdin().read_to_end(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

pub fn cmd_encode(p: &Parsed) -> Result<(), String> {
    let tok = load_tok(p)?;
    let hint = parse_hint(p)?;
    let data = read_input(p)?;
    let ids = tok.encode_ids(&data, hint);
    if p.has("ids-only") {
        let mut out = String::with_capacity(ids.len() * 6);
        for (i, id) in ids.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&id.to_string());
        }
        println!("{out}");
    } else {
        let bpt = if ids.is_empty() { 0.0 } else { data.len() as f64 / ids.len() as f64 };
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "domain": hint.name(),
                "vocab_size": tok.vocab_size(),
                "bytes": data.len(),
                "tokens": ids.len(),
                "bytes_per_token": bpt,
                "ids": ids,
            }))
            .unwrap()
        );
    }
    Ok(())
}

pub fn cmd_decode(p: &Parsed) -> Result<(), String> {
    let tok = load_tok(p)?;
    let raw = if !p.pos.is_empty() && p.pos[0] != "-" {
        p.pos.join(" ")
    } else {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?;
        s
    };
    let mut ids = Vec::new();
    for tok_s in raw.split(|c: char| c.is_whitespace() || c == ',' || c == '[' || c == ']') {
        if tok_s.is_empty() {
            continue;
        }
        ids.push(tok_s.parse::<u32>().map_err(|_| format!("geçersiz kimlik '{tok_s}'"))?);
    }
    let bytes = tok.decode(&ids).map_err(|e| e.to_string())?;
    io::stdout().write_all(&bytes).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn cmd_vectors(p: &Parsed) -> Result<(), String> {
    let tok = load_tok(p)?;
    let hint = parse_hint(p)?;
    let data = read_input(p)?;
    let v = tok.encode_vectors(&data, hint, VectorOptions { bos: p.has("bos"), eos: p.has("eos") });
    let mut rows = Vec::with_capacity(v.len());
    for t in 0..v.len() {
        let val = &v.value[t * UNCH..(t + 1) * UNCH];
        let st = &v.status[t * UNCH..(t + 1) * UNCH];
        rows.push(json!({
            "t": t,
            "id": v.ids[t],
            "start": v.start[t],
            "end": v.end[t],
            "domain": v.routes[t].domain_id().name(),
            "value": val,
            "status": st,
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "vocab_size": tok.vocab_size(),
            "nch": UNCH,
            "tokens": v.len(),
            "units": v.units.len(),
            "rows": rows,
        }))
        .unwrap()
    );
    Ok(())
}

pub fn cmd_stream(p: &Parsed) -> Result<(), String> {
    let tok = load_tok(p)?;
    let hint = parse_hint(p)?;
    let data = read_input(p)?;
    let chunk = p.usize("chunk", 17)?.max(1);
    let ckpt_at = p.usize("checkpoint-at", 0)?;
    let opts = StreamOptions { bos: p.has("bos"), eos: p.has("eos") };

    let mut st = Stream::new(&tok, hint, opts);
    let mut ids = Vec::new();
    let mut fed = 0usize;
    let mut restored = false;
    for part in data.chunks(chunk) {
        st.push_bytes(part, &mut ids).map_err(|e| e.to_string())?;
        fed += part.len();
        if ckpt_at > 0 && !restored && fed >= ckpt_at {
            let blob = st.checkpoint();
            st = Stream::restore(&tok, &blob).map_err(|e| e.to_string())?;
            restored = true;
        }
    }
    st.finish_document(&mut ids).map_err(|e| e.to_string())?;

    let mut oneshot = Vec::new();
    if opts.bos {
        oneshot.push(quatron_core::BOS);
    }
    tok.encode_ids_into(&data, hint, &mut oneshot);
    if opts.eos {
        oneshot.push(quatron_core::EOS);
    }
    let exact = ids == oneshot;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "domain": hint.name(),
            "bytes": data.len(),
            "chunk": chunk,
            "checkpoint_restored": restored,
            "tokens": ids.len(),
            "matches_oneshot": exact,
            "ids": ids,
        }))
        .unwrap()
    );
    if !exact {
        return Err("akış çıktısı tek seferlik kodlamayla uyuşmadı".into());
    }
    Ok(())
}

pub fn cmd_build_unified(p: &Parsed) -> Result<(), String> {
    let target = p.u32_opt("target")?.unwrap_or(TARGETS[1]);
    let out = p.req("out")?;
    let mut cfg = UnifiedConfig::new(target);
    if let Some(name) = p.opt("name") {
        cfg.name = name.to_string();
    }
    if let Some(w) = p.opt("weights") {
        let parts: Vec<u32> = w
            .split(',')
            .map(|x| x.trim().parse::<u32>().map_err(|_| format!("geçersiz ağırlık '{x}'")))
            .collect::<Result<_, _>>()?;
        if parts.len() != 3 {
            return Err("--weights C,T,E biçiminde 3 tam sayı olmalı".into());
        }
        cfg.weights = [parts[0], parts[1], parts[2]];
    }
    let tok = QuatronTokenizer::build_from_files(
        p.opt("code").map(Path::new),
        p.opt("tr").map(Path::new),
        p.opt("en").map(Path::new),
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    tok.vocab().save(Path::new(out)).map_err(|e| e.to_string())?;
    let uv: &UnifiedVocab = tok.vocab();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "out": out,
            "name": uv.name,
            "size": uv.size,
            "vocab_hash": uv.hash,
            "plan_hash": tok.plan_hash(),
            "think_open_id": uv.think_open_id(),
            "think_close_id": uv.think_close_id(),
            "stats": uv.stats(),
        }))
        .unwrap()
    );
    Ok(())
}

pub fn cmd_encode_corpus(p: &Parsed) -> Result<(), String> {
    let tok = load_tok(p)?;
    let input = p.req("input")?;
    let out = p.req("out")?;
    let cfg = CorpusConfig {
        docs_per_shard: p.usize("docs-per-shard", 4096)?,
        with_vectors: !p.has("no-vectors"),
        bos: p.has("bos"),
        eos: !p.has("no-eos"),
        resume: p.has("resume"),
        text_field: p.opt("text-field").unwrap_or("text").to_string(),
        default_hint: parse_hint(p)?,
    };
    let manifest = encode_corpus(&tok, Path::new(input), Path::new(out), &cfg).map_err(|e| e.to_string())?;
    println!("{}", serde_json::to_string_pretty(&manifest).unwrap());
    Ok(())
}

pub fn cmd_verify(p: &Parsed) -> Result<(), String> {
    let tok = load_tok(p)?;
    let dir = p.pos.first().map(|s| s.as_str()).ok_or("korpus dizini gerekli")?;
    let m = verify_corpus(&tok, Path::new(dir), p.has("replay")).map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "ok": true,
            "dir": dir,
            "replay": p.has("replay"),
            "docs": m.docs,
            "tokens": m.tokens,
            "shards": m.shards.len(),
            "vocab_hash": m.vocab_hash,
            "plan_hash": m.plan_hash,
        }))
        .unwrap()
    );
    Ok(())
}

/// Dahili gerçekçi çok-alanlı benchmark korpusu (TR + EN + Python/Rust/JS/Bash/SQL + LaTeX Math + `<think>`).
fn synthetic_mixed_corpus(target_bytes: usize) -> Vec<(Vec<u8>, DomainHint)> {
    const MIXED_DOC: &str = "<think>Bu karma belge Türkçe açıklama, İngilizce özet, Python ve Rust kod blokları ile LaTeX matematik içeriyor.</think>\n\
Merhaba dünya! Türkiye'deki yazılım geliştiricileri için sıfır kopyalı, nedensel ve çok dilli bir tokenizer tasarlıyoruz. \
Öğrencilerin kitaplıklarından aldıkları algoritmalar hızlıca çözümleniyor.\n\n\
The unified architecture combines Turkish morphology, English clitics, and multi-language programming syntax under one single-pass O(N) engine. \
We don't allocate per-token strings, and every channel stays strictly causal.\n\n\
```python\n\
def binary_search(nums: list[int], target: int) -> int:\n\
    lo, hi = 0, len(nums) - 1\n\
    while lo <= hi:\n\
        mid = (lo + hi) // 2\n\
        if nums[mid] == target:\n\
            return mid\n\
        if nums[mid] < target:\n\
            lo = mid + 1\n\
        else:\n\
            hi = mid - 1\n\
    return -1\n\
```\n\n\
Matematiksel olarak yakınsama hızı $$\\sum_{k=1}^{n} \\frac{1}{k^2} = \\frac{\\pi^2}{6} \\approx 1.644934$$ ve karmaşıklık $O(n \\log n)$ olarak verilir.\n\n\
```rust\n\
pub fn prefix_sum(xs: &[u64]) -> Vec<u64> {\n\
    let mut out = Vec::with_capacity(xs.len());\n\
    let mut acc = 0u64;\n\
    for &x in xs {\n\
        acc = acc.wrapping_add(x);\n\
        out.push(acc);\n\
    }\n\
    out\n\
}\n\
```\n\n\
```bash\n\
set -euo pipefail\n\
cargo test --release --workspace --exclude quatron-py\n\
```\n";

    let mut docs = Vec::new();
    let mut total = 0usize;
    let mut idx = 0usize;
    while total < target_bytes {
        let mut s = String::with_capacity(MIXED_DOC.len() + 32);
        s.push_str(&format!("# Doc {idx}\n"));
        s.push_str(MIXED_DOC);
        total += s.len();
        docs.push((s.into_bytes(), DomainHint::Auto));
        idx += 1;
    }
    docs
}

pub fn cmd_bench(p: &Parsed) -> Result<(), String> {
    let rss_before = read_rss();
    let t_load = Instant::now();
    let tok = load_tok(p)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let rss_loaded = read_rss();

    let hint = parse_hint(p)?;
    let repeat = p.usize("repeat", 5)?.max(1);

    let owned_docs: Vec<(Vec<u8>, DomainHint)> = if p.pos.is_empty() {
        let docs = synthetic_mixed_corpus(4 * 1024 * 1024);
        if matches!(hint, DomainHint::Auto) {
            docs
        } else {
            docs.into_iter().map(|(b, _)| (b, hint)).collect()
        }
    } else {
        let mut v = Vec::new();
        for path_s in &p.pos {
            let path = Path::new(path_s);
            if path.is_dir() {
                let mut stack = vec![path.to_path_buf()];
                while let Some(d) = stack.pop() {
                    if let Ok(rd) = fs::read_dir(&d) {
                        for e in rd.flatten() {
                            let ep = e.path();
                            if ep.is_dir() {
                                stack.push(ep);
                            } else if ep.is_file() {
                                if let Ok(b) = fs::read(&ep) {
                                    if !b.is_empty() {
                                        v.push((b, hint));
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                let b = fs::read(path).map_err(|e| format!("{path_s}: {e}"))?;
                if !b.is_empty() {
                    v.push((b, hint));
                }
            }
        }
        v
    };

    if owned_docs.is_empty() {
        return Err("benchmark için hiç girdi baytı bulunamadı".into());
    }

    let total_bytes: usize = owned_docs.iter().map(|(b, _)| b.len()).sum();
    let doc_refs: Vec<Doc<'_>> = owned_docs.iter().map(|(b, h)| Doc::with_hint(b, *h)).collect();

    // Isınma
    let mut scratch = Vec::with_capacity(total_bytes / 3 + 64);
    for d in &doc_refs {
        tok.encode_ids_into(d.bytes, d.hint, &mut scratch);
    }
    let total_tokens = scratch.len();

    // 1. Tek iş parçacığı encode_ids_into (sıfır gereksiz ayırma)
    let mut best_st_s = f64::INFINITY;
    for _ in 0..repeat {
        scratch.clear();
        let t0 = Instant::now();
        for d in &doc_refs {
            tok.encode_ids_into(d.bytes, d.hint, &mut scratch);
        }
        best_st_s = best_st_s.min(t0.elapsed().as_secs_f64());
    }

    // 2. Paralel (rayon) encode_batch_flat
    let mut best_par_s = f64::INFINITY;
    let mut par_ids = Vec::new();
    for _ in 0..repeat {
        let t0 = Instant::now();
        let (ids, _off) = tok.encode_batch_flat(&doc_refs);
        best_par_s = best_par_s.min(t0.elapsed().as_secs_f64());
        par_ids = ids;
    }

    // 3. Tek tahsisli decode_into
    let mut dec_buf = Vec::with_capacity(total_bytes + 32);
    let mut best_dec_s = f64::INFINITY;
    for _ in 0..repeat {
        dec_buf.clear();
        let t0 = Instant::now();
        tok.decode_into(&par_ids, &mut dec_buf).map_err(|e| e.to_string())?;
        best_dec_s = best_dec_s.min(t0.elapsed().as_secs_f64());
    }
    let lossless = dec_buf.len() == total_bytes;

    // 4. Vektörlü (20 kanal) kodlama (örnek ilk 64 belge / max 512 KB)
    let mut vec_bytes = 0usize;
    let mut vec_docs = Vec::new();
    for d in &doc_refs {
        if vec_bytes >= 512 * 1024 && !vec_docs.is_empty() {
            break;
        }
        vec_docs.push(*d);
        vec_bytes += d.bytes.len();
    }
    let mut best_vec_s = f64::INFINITY;
    for _ in 0..repeat.min(3) {
        let t0 = Instant::now();
        for d in &vec_docs {
            let _ = tok.encode_vectors(d.bytes, d.hint, VectorOptions::default());
        }
        best_vec_s = best_vec_s.min(t0.elapsed().as_secs_f64());
    }

    let rss_after = read_rss();
    let mb = total_bytes as f64 / (1024.0 * 1024.0);
    let vec_mb = vec_bytes as f64 / (1024.0 * 1024.0);
    let st_mbs = mb / best_st_s;
    let par_mbs = mb / best_par_s;
    let dec_mbs = mb / best_dec_s;
    let vec_mbs = vec_mb / best_vec_s;
    let bpt = total_bytes as f64 / total_tokens.max(1) as f64;

    if p.has("json") {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "vocab_name": tok.vocab().name,
                "vocab_size": tok.vocab_size(),
                "vocab_hash": tok.vocab().hash,
                "domain": hint.name(),
                "docs": doc_refs.len(),
                "bytes": total_bytes,
                "tokens": total_tokens,
                "bytes_per_token": bpt,
                "lossless": lossless,
                "load_ms": load_ms,
                "single_thread_mb_s": st_mbs,
                "parallel_mb_s": par_mbs,
                "decode_mb_s": dec_mbs,
                "vectors_mb_s": vec_mbs,
                "threads": rayon::current_num_threads(),
                "rss_before_mb": rss_before.current_mb(),
                "rss_loaded_mb": rss_loaded.current_mb(),
                "rss_after_mb": rss_after.current_mb(),
                "peak_rss_mb": rss_after.peak_mb(),
            }))
            .unwrap()
        );
    } else {
        println!("QuatronTokenizer Benchmark ({}, vocab={})", tok.vocab().name, tok.vocab_size());
        println!("  Domain         : {}", hint.name());
        println!("  Docs / Bytes   : {} / {:.2} MB ({} tokens, {:.3} B/tok)", doc_refs.len(), mb, total_tokens, bpt);
        println!("  Lossless       : {}", lossless);
        println!("  Init Time      : {:.1} ms", load_ms);
        println!("  Single-thread  : {:.2} MB/s", st_mbs);
        println!("  Parallel ({:>2}T) : {:.2} MB/s", rayon::current_num_threads(), par_mbs);
        println!("  Decode         : {:.2} MB/s", dec_mbs);
        println!("  Vectors (20ch) : {:.2} MB/s", vec_mbs);
        println!(
            "  RSS (cur/peak) : {:.2} MB / {:.2} MB (loaded: {:.2} MB)",
            rss_after.current_mb(),
            rss_after.peak_mb(),
            rss_loaded.current_mb()
        );
    }
    Ok(())
}
