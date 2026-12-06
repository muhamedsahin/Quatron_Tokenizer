# CLI & `KOKTEN2S` Binary Shard Format

## 1. `quatron` CLI Reference

Install or build the CLI:
```bash
# From crates.io (once published):
cargo install quatron-cli

# Or from source:
cargo build --release -p quatron-cli
```

### Subcommands

| Command | Description | Example |
|---|---|---|
| `build-unified` | Builds and saves a `128`-aligned unified vocabulary JSON (`65536`, `81920`, `97920`). | `quatron build-unified --target 65536 --out vocab-65536.json` |
| `encode` | Encodes a file or stdin into token IDs (default or `--domain tr\|en\|python\|rust\|math\|auto`). | `quatron encode --vocab vocab-65536.json --ids-only doc.txt` |
| `decode` | Losslessly decodes space-separated token IDs back into raw UTF-8/bytes. | `quatron decode --vocab vocab-65536.json 272 1040` |
| `vectors` | Emits JSON with token IDs, byte offsets, routes, closed units, and 20-channel `value/status` rows. | `quatron vectors --bos --eos doc.txt` |
| `stream` | Exercises incremental byte chunking (`--chunk`) and optional binary checkpoint/restore (`--checkpoint-at`). | `quatron stream --chunk 17 --checkpoint-at 64 doc.txt` |
| `encode-corpus` | Encodes a JSONL corpus (`{"text":"...","domain":"auto"}`) or folder in parallel into verified `KOKTEN2S` shards + `manifest.json`. | `quatron encode-corpus --vocab vocab-65536.json --input corpus.jsonl --out shards/ --domain auto --docs-per-shard 512 --bos --resume` |
| `verify` | Verifies every shard's magic header, 64-byte alignment, column SHA-256 checksums, `doc_offsets`, and (`--replay`) byte/channel replay parity. | `quatron verify shards/ --vocab vocab-65536.json --replay` |
| `bench` | Measures startup time, 1T/parallel encode MB/s, decode MB/s, 20-ch vector MB/s, bytes/token, and RSS memory. | `quatron bench --target 81920 --domain auto --repeat 5 --json` |

---

## 2. `KOKTEN2S` Binary Shard Layout (v1)

Every `.k2s` file uses `KoktenV2`/`Codex`-compatible atomic 64-byte aligned little-endian columns:

```text
[8 bytes]  Magic: "KOKTEN2S"
[4 bytes]  Version: u32 = 1
[4 bytes]  Header length: u32 = H
[H bytes]  UTF-8 JSON header (vocab_hash, plan_hash, docs, tokens, nch=20, columns metadata + SHA-256)
[Padding]  Aligned to next 64-byte boundary
[Columns]  64-byte aligned typed binary arrays
```

### Columns Written by `encode-corpus`

| Column Name | Dtype | Shape | Bytes / Token | Description |
|---|---|---|---:|---|
| `core.doc_offsets` | `u64` | `(docs + 1,)` | — | Cumulative token offsets for every document (`[0, ..., tokens]`) |
| `core.doc_bytes` | `u64` | `(docs,)` | — | Raw UTF-8 byte count per document (for exact BPB computation) |
| `core.token_id` | `u32` | `(tokens,)` | 4 | Unified token IDs |
| `core.token_start` | `u32` | `(tokens,)` | 4 | Byte start offset within document |
| `core.token_end` | `u32` | `(tokens,)` | 4 | Byte end offset within document |
| `core.token_route` | `u8` | `(tokens,)` | 1 | Causal route ID (present when vectors enabled) |
| `core.chan_value` | `u8` | `(tokens * 20,)` | 20 | 20-channel FiLM values |
| `core.chan_status` | `u8` | `(tokens * 20,)` | 20 | 20-channel statuses (`0..4`) |

With vectors enabled, token columns total **53 bytes/token** (`4+4+4+1+20+20`). With `--no-vectors` (IDs + offsets only), token columns total **12 bytes/token**.

---

## 3. Large-Corpus Tips (`ShardSampler` vs Memmap)

- **`ShardSampler`** (`quatron_tokenizer.ShardSampler(dir)`) loads the directory's `.k2s` shards into RAM for fast random window sampling during development and small/medium training runs (`<= few GB`).
- **Large corpora (`10B–50B+` tokens):** Open individual `.k2s` columns directly with `np.memmap` using `offset` and `len` from the JSON header and track document boundaries with `core.doc_offsets` so RAM stays near zero regardless of dataset size.
- Use `--resume` in `encode-corpus`: completed shards whose `plan_hash`, `input_hash`, and SHA-256 match are skipped cleanly without re-encoding.
