# Python & Rust API Reference

## 1. Python Module (`quatron_tokenizer`)

```python
import quatron_tokenizer as qt
```

### Constants
- `qt.TARGETS`: `[65536, 81920, 97920]`
- `qt.UNCH`: `20` (number of unified channels)
- `qt.CHANNELS`: List of 20 channel names (`["core.domain", "core.control", ...]`)
- `qt.REGISTRY_JSON`: JSON string containing full channel metadata (`id`, `name`, `doc`)
- `qt.STATUS`: `["known", "ambiguous", "unknown", "inapplicable", "pending"]`
- Controls: `qt.PAD` (`0`), `qt.UNK` (`1`), `qt.BOS` (`2`), `qt.EOS` (`3`), `qt.MASK` (`4`), `qt.SEP` (`5`), `qt.CLS` (`6`), `qt.EOT` (`7`), `qt.CHAT_USER` (`8`), `qt.CHAT_ASSISTANT` (`9`), `qt.CHAT_SYSTEM` (`10`), `qt.FIM_PREFIX` (`11`), `qt.FIM_MIDDLE` (`12`), `qt.FIM_SUFFIX` (`13`), `qt.FIM_PAD` (`14`), `qt.EXTRA_7` (`15`).

### `UnifiedVocab`
- `qt.UnifiedVocab.build_builtin(target: int = 81920) -> UnifiedVocab`
- `qt.UnifiedVocab.load(path: str) -> UnifiedVocab`
- `uv.save(path: str)`
- `uv.size -> int`, `uv.name -> str`, `uv.hash -> str`, `uv.stats -> dict`
- `uv.think_open_id -> int | None`, `uv.think_close_id -> int | None`
- `uv.reserved_mask() -> Buffer` (zero-copy read-only `bool` array of shape `(size,)`)
- `uv.decode(ids: list[int]) -> bytes`
- `uv.id_to_token(id: int) -> str | None`, `uv.token_bytes(id: int) -> bytes`

### `QuatronTokenizer`
- `qt.QuatronTokenizer(vocab_path: str | None = None, target: int | None = None)`
  - Load from file: `qt.QuatronTokenizer("vocab-65536.json")` *(expects a string file path, not a `UnifiedVocab` object)*
  - Or built-in target: `qt.QuatronTokenizer(target=65536)` or `qt.QuatronTokenizer.from_target(65536)`
- `tok.encode(data: str | bytes, domain: str | None = None) -> list[int]`
- `tok.encode_np(data: str | bytes, domain: str | None = None) -> Buffer` (`uint32` zero-copy buffer)
- `tok.encode_batch(docs: list[str | bytes], domain: str | None = None, domains: list[str] | None = None) -> tuple[Buffer, Buffer]`
  - Releases the Python GIL (`py.detach`) and parallelizes with Rust `rayon`. Returns `(flat_ids: uint32[N], offsets: uint64[B+1])`.
- `tok.encode_vectors(data: str | bytes, domain: str | None = None, bos: bool = False, eos: bool = False) -> dict[str, Buffer]`
  - Keys: `ids`, `start`, `end`, `domain_id`, `value` `(T, 20)`, `status` `(T, 20)`, `unit_start`, `unit_end`, `unit_domain`, `unit_kind`, `unit_available_at`.
  - Wrap with `qt.numpy(vec)` to convert all `Buffer` entries to zero-copy NumPy views at once.
- `tok.decode(ids: list[int]) -> bytes`
- Properties: `tok.vocab`, `tok.vocab_size`, `tok.vocab_hash`, `tok.plan_hash`, `tok.think_open_id`, `tok.think_close_id`.

### `Stream` (Causal Incremental Streaming & Checkpointing)
- `st = qt.Stream(tok, domain: str | None = None, bos: bool = False, eos: bool = False)`
- `st.push_bytes(data: str | bytes) -> list[int]`
- `st.finish_document() -> list[int]`
- `st.reset_document(domain: str | None = None)`
- `st.observe_token(id: int, route: str | None = None) -> dict` *(defaults `route` to `"en"` when omitted; pass explicit route `"tr"`, `"en"`, `"math"`, or language name such as `"python"`/`"rust"`)*
- `ckpt = st.checkpoint() -> bytes`
- `st2 = qt.Stream.restore(tok, ckpt)` (validates SHA-256 + `plan_hash`)

### Corpus Functions & `ShardSampler`
- `qt.encode_corpus(tokenizer, input_path, out_dir, docs_per_shard=4096, vectors=True, bos=False, eos=True, resume=False, domain=None) -> str` *(JSON string of `Manifest`)*
- `qt.verify_corpus(tokenizer, out_dir, replay=False) -> str` *(JSON string of verified `Manifest`)*
- `sampler = qt.ShardSampler(shard_dir)` → `batch = qt.numpy(sampler.sample(batch=4, seq_len=2049, seed=42, step=0))`

---

## 2. Rust Crate (`quatron-core`)

Add to `Cargo.toml` (`cargo add quatron-core` once published, or git/path dependency):
- `QuatronTokenizer::from_builtin_target(65_536)` / `QuatronTokenizer::from_unified_file(path)`
- `encode_ids(bytes, DomainHint) -> Vec<u32>` / `encode_ids_into(bytes, DomainHint, &mut Vec<u32>)` *(zero allocation in hot loops)*
- `encode_batch_flat(&[Doc<'_>]) -> (Vec<u32>, Vec<u64>)`
- `encode_vectors(bytes, DomainHint, VectorOptions) -> Vectors`
- `decode(&[u32]) -> Result<Vec<u8>>` / `decode_into(&[u32], &mut Vec<u8>)`
- `Stream::new(&tok, hint, StreamOptions { bos, eos })`
- `ShardSampler::open(dir)`
