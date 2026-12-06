# QuatronTokenizer

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.11-blue.svg)](pyproject.toml)
[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](Cargo.toml)

**QuatronTokenizer** combines three domain-specialized lossless engines — **KoktenV2** *(Turkish morphology, 19 UD channels)*, **CodexTokenizer** *(22-language source code, shell, and LaTeX-Math with single-digit arithmetic separation, 14 channels)*, and **EnglishTokenizer** *(`en-seg-v1` root/affix BPE, 11 channels)* — into **one unified, zero-copy, strictly causal Rust + Python tokenizer**.

- **Cross-Platform:** Verified natively on **Linux** and **Windows** (with macOS CI support).
- **128-Aligned Unified Vocabularies:** `65,536`, `81,920` *(default)*, and `97,920` tokens.
- **20 Unified Causal Channels (`available_at <= t`):** Fixed-width `20 × uint8` value + status conditioning rows for FiLM-equipped Transformers with zero future leakage.
- **Zero-Copy Python (`PyO3` + `abi3`):** Direct `numpy.asarray(...)` views via the Python Buffer Protocol and GIL-released `rayon` batch encoding.
- **Atomic `KOKTEN2S` Shards:** 64-byte aligned binary training format with SHA-256 checksums, `--resume`, `--replay` verification, and `ShardSampler`.

---

## Table of Contents

- [Installation](#installation)
- [Quick Start (Python, Rust & CLI)](#quick-start)
- [Documentation (`docs/`)](#documentation)
- [Runnable Examples (`examples/`)](#examples)
- [Performance Summary](#performance-summary-quatron-unified-81920)
- [Citation & License](#citation--license)

---

## Installation

### Python (`pip`)

```bash
# Direct install from GitHub (requires Rust toolchain & Python >= 3.11):
pip install "git+https://github.com/muhamedsahin/Quatron_Tokenizer.git"

# Once published to PyPI:
pip install quatron-tokenizer
```

### Rust (`Cargo`)

```bash
# Build & install from GitHub:
cargo install --git https://github.com/muhamedsahin/Quatron_Tokenizer quatron-cli

# Or add as a git dependency in Cargo.toml:
# quatron-core = { git = "https://github.com/muhamedsahin/Quatron_Tokenizer" }

# Once published to crates.io:
cargo add quatron-core
cargo install quatron-cli
```

### Build Locally from Source

```bash
git clone https://github.com/muhamedsahin/Quatron_Tokenizer.git
cd Quatron_Tokenizer

# 1. Run all Rust release tests (all crates) & build CLI binary
cargo test --release --workspace --exclude quatron-py
cargo build --release -p quatron-cli

# 2. Build & install Python wheel (requires Python >= 3.11, maturin, numpy)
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

## Documentation

Detailed guides explaining every internal mechanism, channel value, control slot, and training contract live in [`docs/`](docs/):

1. [Architecture, Unified Vocabulary & Routing](docs/01_ARCHITECTURE_AND_VOCAB.md) — How the 3 engines unify into `65K/81K/97K`, shared `[0, 16)` controls, `[16, 272)` byte fallback, `<think>` boundaries, and `Router` rules.
2. [20 Causal Channels & FiLM Conditioning](docs/02_CAUSAL_CHANNELS_AND_FILM.md) — Exact breakdown of `core.*` (`0..5`), `dom.c0..c13` (`6..19`) across Turkish/English/Code/Math, status codes (`0..4`), and strict causality (`available_at <= t`).
3. [CLI & `KOKTEN2S` Shards](docs/03_CLI_AND_KOKTEN2S.md) — Complete CLI flags, binary column layout (`53 bytes/token`), `--resume`, `--replay`, and large-corpus memmap vs `ShardSampler` advice.
4. [Python & Rust API Reference](docs/04_PYTHON_AND_RUST_API.md) — Full method signatures, types, zero-copy `Buffer` semantics, and `Stream.observe_token` usage.

---

## Examples

Run the included examples directly from the repository root:

- **Python Quickstart:** [`examples/python_quickstart.py`](examples/python_quickstart.py) (`python examples/python_quickstart.py`) — covers roundtrip, zero-copy `Buffer`, `encode_batch`, 20-channel vectors, chat role formatting, `Stream` checkpointing, and `KOKTEN2S` `ShardSampler`.
- **PyTorch 20-Channel FiLM Example:** [`examples/python_pytorch_film.py`](examples/python_pytorch_film.py) (`python examples/python_pytorch_film.py`) — shows how to feed `value`/`status` tensors into a causal FiLM conditioner.
- **Rust Quickstart:** [`crates/quatron-core/examples/quickstart.rs`](crates/quatron-core/examples/quickstart.rs) (`cargo run --release -p quatron-core --example quickstart`).

---

## Performance Summary (`quatron-unified-81920`)

Full hardware benchmarks (`Windows`, 16 threads, LTO=fat) are available in [bench/quatron-report.md](bench/quatron-report.md):

- **Parallel 16T Encoding:** `151.1 MB/s` (Mixed TR+EN+Code+Math), `419.7 MB/s` (Turkish), `301.6 MB/s` (English), `174.1 MB/s` (Rust), `164.9 MB/s` (LaTeX Math).
- **Decode:** `1,268 MB/s` (mixed) — `1,591 MB/s` (Rust source code), **100% lossless**.
- **Memory Footprint:** `61.7 MB` loaded RSS / `99.5 MB` peak RSS (all three engines shared via `Arc`).

---

## Workspace Structure

- `crates/quatron-kokten`: Bundled Turkish morphological engine (`quatron-kokten`).
- `crates/quatron-codex`: Bundled 22-language code & LaTeX-Math engine (`quatron-codex`).
- `crates/quatron-english`: Bundled English engine (`quatron-english`).
- `crates/quatron-core`: Unified vocabulary, `O(1)` LUT, causal router, 20-channel adapter, `Stream`, `KOKTEN2S`.
- `crates/quatron-cli`: `quatron` CLI binary.
- `crates/quatron-py`: `PyO3` + `maturin` (`abi3`) Python bindings (`quatron-tokenizer`).
- `docs/`, `examples/`, `scripts/`, `bench/`, `.github/workflows/`.

---

## Citation & License

Licensed under the [Apache License 2.0](LICENSE). If you use **QuatronTokenizer** in research or model training, please cite via [CITATION.cff](CITATION.cff).
