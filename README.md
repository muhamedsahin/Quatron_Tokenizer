# QuatronTokenizer

[![PyPI](https://img.shields.io/pypi/v/quatron-tokenizer.svg)](https://pypi.org/project/quatron-tokenizer/)
[![crates.io](https://img.shields.io/crates/v/quatron-core.svg)](https://crates.io/crates/quatron-core)
[![CLI](https://img.shields.io/crates/v/quatron-cli.svg?label=quatron-cli)](https://crates.io/crates/quatron-cli)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-QuatronTokenizer-yellow.svg)](https://huggingface.co/muhamedsahin/QuatronTokenizer)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.11-blue.svg)](https://pypi.org/project/quatron-tokenizer/)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](https://crates.io/crates/quatron-core)

**QuatronTokenizer** unifies three domain-specialized, 100% byte-lossless engines — **KoktenV2** *(Turkish morphology, 19 UD channels)*, **CodexTokenizer** *(22-language source code, shell, and LaTeX-Math with single-digit arithmetic separation, 14 channels)*, and **EnglishTokenizer** *(`en-seg-v1` root/affix BPE, 11 channels)* — into **one zero-copy, strictly causal Rust + Python tokenizer**.

- **Ready for Production & Research:** Available on **[PyPI (`quatron-tokenizer`)](https://pypi.org/project/quatron-tokenizer/)**, **[crates.io (`quatron-core`, `quatron-cli`)](https://crates.io/crates/quatron-core)**, and **[Hugging Face (`muhamedsahin/QuatronTokenizer`)](https://huggingface.co/muhamedsahin/QuatronTokenizer)**, verified natively on **Linux** and **Windows**.
- **128-Aligned Unified Vocabularies:** `65,536`, `81,920` *(default)*, and `97,920` tokens with shared `[0, 16)` controls, `[16, 272)` byte fallback, and single-token `<think>` / `</think>` boundaries.
- **20 Unified Causal Channels (`available_at <= t`):** Fixed-width `20 × uint8` value + status conditioning rows for FiLM-equipped Transformers with zero future leakage.
- **Zero-Copy Python (`PyO3` + `abi3`):** Direct `numpy.asarray(...)` views via the Python Buffer Protocol and GIL-released `rayon` batch encoding.
- **Atomic `KOKTEN2S` Shards:** 64-byte aligned binary training format with SHA-256 checksums, `--resume`, `--replay` verification, and `ShardSampler`.

---

## Installation

### Python (`pip`)

```bash
pip install quatron-tokenizer
```

### Rust (`Cargo`)

```bash
# Add core library to your Rust project:
cargo add quatron-core

# Install the `quatron` CLI binary:
cargo install quatron-cli
```

### Build from Source

```bash
git clone https://github.com/muhamedsahin/Quatron_Tokenizer.git
cd Quatron_Tokenizer

# Run all Rust release tests & build CLI
cargo test --release --workspace --exclude quatron-py
cargo build --release -p quatron-cli

# Build & install Python wheel (requires Python >= 3.11, maturin, numpy)
pip install maturin numpy pytest
maturin build --release -o dist
pip install dist/quatron_tokenizer-*.whl
pytest -v crates/quatron-py/tests
```

---

## Quick Start

### Python

```python
import numpy as np
import quatron_tokenizer as qt

# Choose target vocab size: 65536, 81920 (default), or 97920
tok = qt.QuatronTokenizer(target=65536)

text = "<think>Adım adım</think>\nMerhaba Türkiye!\n```python\ndef add(a, b): return a + b\n```\n$$123$$"
ids = tok.encode(text)
assert tok.decode(ids).decode("utf-8") == text  # 100% lossless!

# Zero-copy read-only NumPy view (no extra copy)
arr = np.asarray(tok.encode_np(text))

# 20-channel causal vectors for FiLM conditioning
vec = qt.numpy(tok.encode_vectors(text, bos=True, eos=True))
print(vec["value"].shape, vec["status"].shape)  # (T, 20), (T, 20)

# GIL-free multi-threaded Rayon batch encoding
flat_ids, offsets = qt.numpy(tok.encode_batch(["Merhaba!", "Hello!", "fn main() {}"]))

# Incremental causal streaming + binary checkpoint/restore
st = qt.Stream(tok, domain="auto")
out = st.push_bytes(b"Merhaba ")
ckpt = st.checkpoint()
st2 = qt.Stream.restore(tok, ckpt)
out += st2.push_bytes(b"d\xc3\xbcnya!") + st2.finish_document()
```

### Rust

```rust
use quatron_core::{DomainHint, QuatronTokenizer, VectorOptions};

fn main() -> quatron_core::Result<()> {
    let tok = QuatronTokenizer::from_builtin_target(65_536)?;
    let vec = tok.encode_vectors(
        b"Merhaba! def add(a, b): return a + b",
        DomainHint::Auto,
        VectorOptions { bos: true, eos: true },
    );
    assert_eq!(
        tok.decode(&vec.ids[1..vec.ids.len() - 1])?,
        b"Merhaba! def add(a, b): return a + b"
    );
    Ok(())
}
```

### CLI (`quatron`)

```bash
# Save unified vocabulary JSON
quatron build-unified --target 65536 --out vocab-65536.json

# Encode, decode, and inspect 20-channel vectors
quatron encode --vocab vocab-65536.json --ids-only sample.txt
quatron decode --vocab vocab-65536.json 272 1040 321
quatron vectors --vocab vocab-65536.json --bos --eos sample.txt

# Encode JSONL corpus into verified 64-byte aligned KOKTEN2S shards
quatron encode-corpus --vocab vocab-65536.json --input docs.jsonl --out shards/ --domain auto --bos --resume
quatron verify shards/ --vocab vocab-65536.json --replay

# Run real hardware throughput & RSS benchmark
quatron bench --target 81920 --domain auto --repeat 5
```

---

## Unified Engines & Documentation

| Engine / Crate | Role | Crates.io |
|---|---|---|
| `quatron-core` | Unified vocabulary (`65K/81K/97K`), `O(1)` LUT, causal `Router`, 20-channel adapter, `Stream`, `KOKTEN2S` | [`quatron-core`](https://crates.io/crates/quatron-core) |
| `quatron-cli` | `quatron` CLI binary | [`quatron-cli`](https://crates.io/crates/quatron-cli) |
| `quatron-kokten` | Turkish morphological engine (`KoktenV2`, 19 UD channels) | [`quatron-kokten`](https://crates.io/crates/quatron-kokten) |
| `quatron-codex` | 22-language code, shell & LaTeX-Math engine | [`quatron-codex`](https://crates.io/crates/quatron-codex) |
| `quatron-english` | English root/affix BPE (`en-seg-v1`) | [`quatron-english`](https://crates.io/crates/quatron-english) |
| `quatron-py` | Python `PyO3` + `abi3` bindings | [`quatron-tokenizer`](https://pypi.org/project/quatron-tokenizer/) |

Detailed technical guides live in [`docs/`](docs/):

1. [Architecture, Unified Vocabulary & Routing](docs/01_ARCHITECTURE_AND_VOCAB.md) — 3-engine unification (`65K/81K/97K`), `[0, 16)` controls, `[16, 272)` byte fallback, `<think>` boundaries, and `Router` rules.
2. [20 Causal Channels & FiLM Conditioning](docs/02_CAUSAL_CHANNELS_AND_FILM.md) — Exact breakdown of `core.*` (`0..5`), `dom.c0..c13` (`6..19`) across Turkish/English/Code/Math, status codes (`0..4`), and strict causality (`available_at <= t`).
3. [CLI & `KOKTEN2S` Shards](docs/03_CLI_AND_KOKTEN2S.md) — Complete CLI flags, binary column layout (`53 bytes/token`), `--resume`, `--replay`, and large-corpus memmap vs `ShardSampler`.
4. [Python & Rust API Reference](docs/04_PYTHON_AND_RUST_API.md) — Full signatures, types, zero-copy `Buffer` semantics, and `Stream.observe_token`.

---

## Examples

Run the included examples directly from the repository root:

- **Python Quickstart:** [`examples/python_quickstart.py`](examples/python_quickstart.py) (`python examples/python_quickstart.py`)
- **PyTorch 20-Channel FiLM Example:** [`examples/python_pytorch_film.py`](examples/python_pytorch_film.py) (`python examples/python_pytorch_film.py`)
- **Rust Quickstart:** [`crates/quatron-core/examples/quickstart.rs`](crates/quatron-core/examples/quickstart.rs) (`cargo run --release -p quatron-core --example quickstart`)

---

## Performance Summary (`quatron-unified-81920`)

Full hardware benchmarks (`Windows`, 16 threads, LTO=fat) are available in [bench/quatron-report.md](bench/quatron-report.md):

- **Parallel 16T Encoding:** `151.1 MB/s` (Mixed TR+EN+Code+Math), `419.7 MB/s` (Turkish), `301.6 MB/s` (English), `174.1 MB/s` (Rust), `164.9 MB/s` (LaTeX Math).
- **Decode:** `1,268 MB/s` (mixed) — `1,591 MB/s` (Rust source code), **100% lossless**.
- **Memory Footprint:** `61.7 MB` loaded RSS / `99.5 MB` peak RSS (all three engines shared via `Arc`).

### Head-to-Head Comparison (`Quatron 81.9K` vs `tiktoken`)

Reproducible Python batch benchmark ([`bench/compare_tokenizers.py`](bench/compare_tokenizers.py), `Windows`, `encode_batch` vs `encode_ordinary_batch(..., num_threads=8)`, median of 5 runs, 100% lossless round-trip verified):

| Domain | `Quatron` (81.9K) | `tiktoken o200k` (200K) | `tiktoken cl100k` (100K) | `tiktoken r50k` (50K) |
|---|---:|---:|---:|---:|
| **Turkish** | **73,471** (3.29 B/tok, **101.2 MB/s**) | 56,320 (4.30 B/tok, 19.4 MB/s) | 81,408 (2.97 B/tok, 18.1 MB/s) | 109,823 (2.20 B/tok, 17.8 MB/s) |
| **English** | **38,143** (5.48 B/tok, **112.1 MB/s**) | 29,696 (7.04 B/tok, 19.1 MB/s) | 30,208 (6.92 B/tok, 17.0 MB/s) | 33,023 (6.33 B/tok, 18.2 MB/s) |
| **Code (Py/Rust)** | **126,207** (2.06 B/tok, **109.6 MB/s**) | 72,192 (3.61 B/tok, 20.2 MB/s) | 71,680 (3.63 B/tok, 17.0 MB/s) | 112,895 (2.31 B/tok, 16.9 MB/s) |
| **Math (LaTeX)** | **81,663** (2.04 B/tok, **81.7 MB/s**) | 64,000 (2.60 B/tok, 14.0 MB/s) | 65,024 (2.56 B/tok, 13.3 MB/s) | 67,327 (2.48 B/tok, 13.8 MB/s) |
| **Mixed (All)** | **81,279** (2.70 B/tok, **87.3 MB/s**) | 55,552 (3.95 B/tok, 26.9 MB/s) | 62,080 (3.53 B/tok, 22.2 MB/s) | 80,639 (2.72 B/tok, 23.0 MB/s) |

> **Design note:** `QuatronTokenizer` is **3.2×–6.4× faster** than `tiktoken` across all domains and uses **9.8% fewer Turkish tokens than `cl100k_base`** (and **33.1% fewer than `r50k_base`**) with an `81.9K` vocabulary. On Code, Math, and English, Quatron intentionally decomposes roots/affixes and single-digit numbers instead of merging them into opaque multi-digit/multi-token BPE blobs, trading raw token density for compositional generalization and 20-channel causal FiLM conditioning.

---

## Citation & License

Licensed under the [Apache License 2.0](LICENSE). If you use **QuatronTokenizer** in research or model training, please cite via [CITATION.cff](CITATION.cff).
