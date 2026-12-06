#!/usr/bin/env python3
"""Reproducible head-to-head tokenizer comparison benchmark.

Compares QuatronTokenizer (81,920 vocab) against OpenAI tiktoken encodings
(o200k_base, cl100k_base, r50k_base) on compression (token count, bytes/token)
and encoding throughput across Turkish, English, Code, LaTeX Math, and Mixed corpora.

Usage:
    pip install quatron-tokenizer tiktoken
    python bench/compare_tokenizers.py
"""

from __future__ import annotations

import statistics
import time
import quatron_tokenizer as qt
import tiktoken


TURKISH_SAMPLE = (
    "Türkiye'deki doğal dil işleme araştırmalarında eklemeli dil yapısının "
    "kök ve ek sınırlarını koruyarak modellenmesi kritik öneme sahiptir. "
    "Geliştiricilerimiz ve araştırmacılarımız, karmaşık çekim eklerini "
    "ezberlemek yerine nedensel morfolojik kanalları kullanarak modellerinin "
    "muhakeme kapasitesini artırabilmektedir. 2026 yılında yapılan deneylerde "
    "385 milyon parametreli modellerin bile yüksek doğrulukla çalıştığı "
    "gözlemlenmiştir.\n"
)

ENGLISH_SAMPLE = (
    "Modern large language models spend a significant portion of their "
    "embedding capacity memorizing surface-level subword variants rather than "
    "learning compositional reasoning. By routing each document through "
    "specialized morphological, syntactic, and symbolic tokenizers while "
    "exposing strictly causal conditioning channels, downstream transformers "
    "achieve cleaner representations without future-token leakage.\n"
)

CODE_SAMPLE = """\
def compute_attention_scores(query, key, scale: float = 0.125):
    \"\"\"Compute scaled dot-product attention logits.\"\"\"
    scores = (query @ key.transpose(-2, -1)) * scale
    return scores.masked_fill(scores == 0, -1e9)

pub fn encode_batch_parallel(texts: &[&str], target: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(texts.len() * 64);
    for (idx, item) in texts.iter().enumerate() {
        if !item.is_empty() && idx < target {
            out.push(idx as u32);
        }
    }
    out
}
"""

MATH_SAMPLE = (
    "<think>Let us evaluate the Gaussian integral and verify the convergence "
    "radius step by step.</think>\n"
    "$$\\int_{-\\infty}^{\\infty} e^{-\\alpha x^2} \\, dx = \\sqrt{\\frac{\\pi}{\\alpha}}, "
    "\\quad \\alpha > 0$$\n"
    "For $n = 1, 2, \\dots, 1024$, the partial sum satisfies "
    "$S_n = \\sum_{k=1}^{n} \\frac{1}{k^2} < \\frac{\\pi^2}{6} \\approx 1.644934$.\n"
)


def build_corpora() -> dict[str, list[str]]:
    # Scale each domain to ~120-180 KB across 256 documents for stable timing
    return {
        "Turkish": [TURKISH_SAMPLE * 2 for _ in range(256)],
        "English": [ENGLISH_SAMPLE * 2 for _ in range(256)],
        "Code (Py/Rust)": [CODE_SAMPLE * 2 for _ in range(256)],
        "Math (LaTeX)": [MATH_SAMPLE * 2 for _ in range(256)],
        "Mixed (All)": [
            (TURKISH_SAMPLE + ENGLISH_SAMPLE + CODE_SAMPLE + MATH_SAMPLE)
            for _ in range(128)
        ],
    }


def bench_quatron(tok: qt.QuatronTokenizer, docs: list[str], repeats: int = 5) -> dict:
    joined = "\n".join(docs)
    n_bytes = len(joined.encode("utf-8"))

    # Warmup & lossless check
    sample_ids = tok.encode(docs[0])
    assert tok.decode(sample_ids).decode("utf-8") == docs[0]

    # Single-stream encode
    t_single = []
    total_tokens = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        ids = tok.encode(joined)
        t1 = time.perf_counter()
        t_single.append(t1 - t0)
        total_tokens = len(ids)

    # Batch encode (Rayon parallel)
    t_batch = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = tok.encode_batch(docs)
        t1 = time.perf_counter()
        t_batch.append(t1 - t0)

    med_single = statistics.median(t_single)
    med_batch = statistics.median(t_batch)
    batch_bytes = sum(len(d.encode("utf-8")) for d in docs)

    return {
        "tokens": total_tokens,
        "bytes_per_token": n_bytes / total_tokens,
        "single_mbs": (n_bytes / 1e6) / med_single,
        "batch_mbs": (batch_bytes / 1e6) / med_batch,
    }


def bench_tiktoken(enc: tiktoken.Encoding, docs: list[str], repeats: int = 5) -> dict:
    joined = "\n".join(docs)
    n_bytes = len(joined.encode("utf-8"))

    # Warmup & lossless check
    sample_ids = enc.encode_ordinary(docs[0])
    assert enc.decode(sample_ids) == docs[0]

    t_single = []
    total_tokens = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        ids = enc.encode_ordinary(joined)
        t1 = time.perf_counter()
        t_single.append(t1 - t0)
        total_tokens = len(ids)

    t_batch = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = enc.encode_ordinary_batch(docs, num_threads=8)
        t1 = time.perf_counter()
        t_batch.append(t1 - t0)

    med_single = statistics.median(t_single)
    med_batch = statistics.median(t_batch)
    batch_bytes = sum(len(d.encode("utf-8")) for d in docs)

    return {
        "tokens": total_tokens,
        "bytes_per_token": n_bytes / total_tokens,
        "single_mbs": (n_bytes / 1e6) / med_single,
        "batch_mbs": (batch_bytes / 1e6) / med_batch,
    }


def main() -> None:
    corpora = build_corpora()
    q_tok = qt.QuatronTokenizer(target=81920)
    tik_o200k = tiktoken.get_encoding("o200k_base")
    tik_cl100k = tiktoken.get_encoding("cl100k_base")
    tik_r50k = tiktoken.get_encoding("r50k_base")

    print(
        "| Domain | Quatron (81.9K) | tiktoken `o200k` (200K) | "
        "tiktoken `cl100k` (100K) | tiktoken `r50k` (50K) |"
    )
    print("|---|---:|---:|---:|---:|")

    for name, docs in corpora.items():
        q = bench_quatron(q_tok, docs)
        o200 = bench_tiktoken(tik_o200k, docs)
        cl100 = bench_tiktoken(tik_cl100k, docs)
        r50 = bench_tiktoken(tik_r50k, docs)

        print(
            f"| **{name}** | "
            f"**{q['tokens']:,}** ({q['bytes_per_token']:.2f} B/tok, {q['batch_mbs']:.1f} MB/s) | "
            f"{o200['tokens']:,} ({o200['bytes_per_token']:.2f} B/tok, {o200['batch_mbs']:.1f} MB/s) | "
            f"{cl100['tokens']:,} ({cl100['bytes_per_token']:.2f} B/tok, {cl100['batch_mbs']:.1f} MB/s) | "
            f"{r50['tokens']:,} ({r50['bytes_per_token']:.2f} B/tok, {r50['batch_mbs']:.1f} MB/s) |"
        )


if __name__ == "__main__":
    main()
