"""QuatronTokenizer Python Quickstart Example.

Demonstrates:
  1. Single-pass encoding & 100% lossless decoding across TR + EN + Code + Math + <think>.
  2. Zero-copy read-only NumPy Buffer views (`encode_np` & `qt.numpy`).
  3. GIL-free parallel batch encoding (`encode_batch`).
  4. 20-channel causal vectors (`encode_vectors`) and status meanings.
  5. Chat role assembly (`[BOS, CHAT_SYSTEM, ..., CHAT_USER, ..., CHAT_ASSISTANT, ..., EOS]`).
  6. Incremental streaming + bit-identical `checkpoint` / `restore`.
  7. KOKTEN2S shard creation, `--replay` verification, and `ShardSampler`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import quatron_tokenizer as qt


def main() -> None:
    # 1. Initialize unified tokenizer (65,536, 81,920 [default], or 97,920)
    tok = qt.QuatronTokenizer(target=65536)
    print(f"Loaded: {tok} | think_open={tok.think_open_id}, think_close={tok.think_close_id}")

    # 2. Mixed TR + EN + Code + LaTeX Math + <think> roundtrip
    sample = (
        "<think>Soruyu adım adım analiz edelim.</think>\n"
        "Merhaba dünya! Türkiye'deki geliştiriciler gözlükçülerimizden kitap aldı.\n"
        "Zero-copy routing keeps memory overhead low.\n"
        "```python\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "```\n"
        "Formül: $$\\frac{1}{2} + 12345$$"
    )
    ids = tok.encode(sample)
    decoded = tok.decode(ids).decode("utf-8")
    assert decoded == sample, "Roundtrip mismatch!"
    print(f"Encoded {len(sample.encode('utf-8'))} UTF-8 bytes into {len(ids)} tokens (lossless!)")

    # 3. Zero-copy NumPy view
    buf = tok.encode_np("Gözlükçülerimizden aldığımız kitapları okuduk.")
    arr = np.asarray(buf)
    print(f"Zero-copy dtype={arr.dtype}, shape={arr.shape}, writeable={arr.flags.writeable}")

    # 4. GIL-free Rayon parallel batch encoding
    docs = [
        "Merhaba Türkçe cümle.",
        "Hello English sentence.",
        "fn main() { println!(\"hello\"); }",
        "$$x^2 + y^2 = 25$$",
    ]
    b_ids, b_off = qt.numpy(tok.encode_batch(docs))
    for i, doc in enumerate(docs):
        sl = b_ids[b_off[i] : b_off[i + 1]].tolist()
        assert tok.decode(sl).decode("utf-8") == doc
    print(f"Parallel batch encoded {len(docs)} docs -> {len(b_ids)} flat tokens")

    # 5. 20-channel causal vectors (for FiLM conditioning)
    vec = qt.numpy(tok.encode_vectors(sample, bos=True, eos=True))
    print(
        f"Vectors: value={vec['value'].shape}, status={vec['status'].shape}, "
        f"domains_present={sorted(set(vec['domain_id'][1:-1].tolist()))}"
    )

    # 6. Structural chat formatting (avoiding literal role spoofing)
    chat_ids = (
        [qt.BOS, qt.CHAT_SYSTEM]
        + tok.encode("Yalnızca kısa Türkçe yanıt ver.")
        + [qt.CHAT_USER]
        + tok.encode("2 + 3 kaç eder?")
        + [qt.CHAT_ASSISTANT]
        + tok.encode("<think>2 + 3 = 5.</think>\n5 eder.")
        + [qt.EOS]
    )
    assert tok.think_open_id in chat_ids and tok.think_close_id in chat_ids
    print(f"Chat sequence ready: {len(chat_ids)} tokens")

    # 7. Incremental UTF-8 streaming + checkpoint/restore
    raw = sample.encode("utf-8")
    half = len(raw) // 2
    st = qt.Stream(tok, domain="auto")
    stream_ids = st.push_bytes(raw[:half])
    ckpt = st.checkpoint()
    st2 = qt.Stream.restore(tok, ckpt)
    stream_ids.extend(st2.push_bytes(raw[half:]))
    stream_ids.extend(st2.finish_document())
    assert stream_ids == ids
    print("Streaming + checkpoint/restore matched one-shot encode bit-for-bit!")

    # 8. KOKTEN2S shard creation, replay verification, and ShardSampler
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        jsonl_path = td_path / "corpus.jsonl"
        out_dir = td_path / "shards"
        vocab_path = td_path / "vocab.json"
        tok.vocab.save(str(vocab_path))

        lines = [json.dumps({"text": d + " " + sample, "domain": "auto"}, ensure_ascii=False) for d in docs]
        jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        manifest = json.loads(
            qt.encode_corpus(
                tok,
                str(jsonl_path),
                str(out_dir),
                docs_per_shard=2,
                vectors=True,
                bos=True,
                eos=True,
            )
        )
        ver = json.loads(qt.verify_corpus(tok, str(out_dir), replay=True))
        sampler = qt.ShardSampler(str(out_dir))
        batch = qt.numpy(sampler.sample(batch=2, seq_len=16, seed=42, step=0))
        print(
            f"KOKTEN2S shards={len(manifest['shards'])}, verified_tokens={ver['tokens']}, "
            f"sampled_ids={batch['ids'].shape}, sampled_channels={batch['value'].shape}"
        )


if __name__ == "__main__":
    main()
