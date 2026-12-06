"""QuatronTokenizer Python (`quatron_tokenizer`) kapsamlı doğrulama testleri."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

import quatron_tokenizer as qt

MIXED_TEXT = (
    "<think>Bu karma belge Türkçe, İngilizce, kod ve matematik içeriyor.</think>\n"
    "Merhaba dünya! Türkiye'deki geliştiriciler gözlükçülerimizden kitap aldı.\n"
    "We don't allocate per-token strings in the hot loop.\n"
    "```python\n"
    "def fib(n: int) -> int:\n"
    "    return n if n < 2 else fib(n - 1) + fib(n - 2)\n"
    "```\n"
    "```rust\n"
    "pub fn add(a: u32, b: u32) -> u32 { a + b }\n"
    "```\n"
    "Formül: $$\\frac{1}{2} + 12345$$ ve satır içi $x^2 + 6789$.\n"
)


def test_controls_and_constants() -> None:
    assert (qt.PAD, qt.UNK, qt.BOS, qt.EOS) == (0, 1, 2, 3)
    assert (qt.MASK, qt.SEP, qt.CLS, qt.EOT) == (4, 5, 6, 7)
    assert (qt.CHAT_USER, qt.CHAT_ASSISTANT, qt.CHAT_SYSTEM) == (8, 9, 10)
    assert (qt.FIM_PREFIX, qt.FIM_MIDDLE, qt.FIM_SUFFIX, qt.FIM_PAD, qt.EXTRA_7) == (11, 12, 13, 14, 15)
    assert qt.UNCH == 20
    assert len(qt.CHANNELS) == 20
    assert qt.TARGETS == [65536, 81920, 97920]
    reg = json.loads(qt.REGISTRY_JSON)
    assert reg["nch"] == 20


def test_unified_vocab_three_targets_and_save_load(tmp_path: Path) -> None:
    for target in qt.TARGETS:
        uv = qt.UnifiedVocab.build_builtin(target)
        assert uv.size == target
        assert len(uv) == target
        assert len(uv.hash) == 64
        mask_buf = uv.reserved_mask()
        mask = np.asarray(mask_buf)
        assert mask.dtype == np.bool_
        assert mask.shape == (target,)
        assert not mask.flags.writeable
        assert uv.stats["shared_rows"] > 100
        assert uv.think_open_id is not None
        assert uv.think_close_id is not None
        assert uv.decode([uv.think_open_id]) == b"<think>"
        assert uv.decode([uv.think_close_id]) == b"</think>"

    out = tmp_path / "u65536.json"
    uv65 = qt.UnifiedVocab.build_builtin(65536)
    uv65.save(str(out))
    uv_loaded = qt.UnifiedVocab.load(str(out))
    assert uv_loaded.hash == uv65.hash
    assert uv_loaded.size == 65536


def test_mixed_roundtrip_and_zero_copy_buffer() -> None:
    tok = qt.QuatronTokenizer()
    assert tok.vocab_size == 81920
    ids = tok.encode(MIXED_TEXT)
    assert tok.decode(ids) == MIXED_TEXT.encode("utf-8")
    assert tok.think_open_id in ids
    assert tok.think_close_id in ids

    buf = tok.encode_np(MIXED_TEXT)
    arr = np.asarray(buf)
    arr2 = qt.numpy(buf)
    assert arr.dtype == np.uint32
    assert not arr.flags.writeable
    assert np.shares_memory(arr, arr2)
    assert arr.tolist() == ids
    with pytest.raises((ValueError, TypeError)):
        arr[0] = 0


def test_encode_batch_gil_free_multithreaded() -> None:
    tok = qt.QuatronTokenizer()
    docs = [
        MIXED_TEXT,
        "Gözlükçülerimizden kitapları aldık.",
        "We won't waste memory on the hot path.",
        "def f(x): return x * 2",
        "$$\\sum_{k=1}^n k = 12345$$",
    ] * 8

    ids_buf, off_buf = tok.encode_batch(docs)
    ids_np, off_np = qt.numpy((ids_buf, off_buf))
    assert ids_np.dtype == np.uint32
    assert off_np.dtype == np.uint64
    assert len(off_np) == len(docs) + 1
    for i, doc in enumerate(docs):
        sl = ids_np[off_np[i] : off_np[i + 1]].tolist()
        assert sl == tok.encode(doc)

    # Çoklu Python iş parçacığında GIL serbest koşu
    errors: list[Exception] = []

    def worker() -> None:
        try:
            b_ids, b_off = tok.encode_batch(docs[:10])
            a_ids = np.asarray(b_ids)
            a_off = np.asarray(b_off)
            assert int(a_off[-1]) == len(a_ids)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_encode_vectors_and_causality() -> None:
    tok = qt.QuatronTokenizer()
    v = qt.numpy(tok.encode_vectors(MIXED_TEXT, bos=True, eos=True))
    t = len(v["ids"])
    assert v["ids"][0] == qt.BOS
    assert v["ids"][-1] == qt.EOS
    assert v["value"].shape == (t, qt.UNCH)
    assert v["status"].shape == (t, qt.UNCH)
    assert v["domain_id"].shape == (t,)
    assert int(v["status"].max()) <= 4
    # Tüm 4 alan (TR=0, EN=1, CODE=2, MATH=3) mevcut
    assert set(v["domain_id"][1:-1].tolist()) >= {0, 1, 2, 3}
    # available_at <= T nedensellik kuralı
    assert np.all(v["unit_available_at"] <= t)

    # Sıfır gelecek sızıntısı: `foo` vs `foo(`
    va = qt.numpy(tok.encode_vectors("let x = foo + 1;", domain="rust"))
    vb = qt.numpy(tok.encode_vectors("let x = foo(1, 2);", domain="rust"))
    common = 0
    while common < min(len(va["ids"]), len(vb["ids"])) and va["ids"][common] == vb["ids"][common]:
        common += 1
    assert common >= 3
    assert np.array_equal(va["value"][:common], vb["value"][:common])
    assert np.array_equal(va["status"][:common], vb["status"][:common])


def test_stream_chunks_and_checkpoint_restore() -> None:
    tok = qt.QuatronTokenizer()
    raw = MIXED_TEXT.encode("utf-8")
    oneshot = tok.encode(raw)

    st = qt.Stream(tok, domain="auto")
    out: list[int] = []
    half = len(raw) // 2
    for i in range(0, half, 5):
        out.extend(st.push_bytes(raw[i : min(i + 5, half)]))
    ckpt = st.checkpoint()

    # Bozuk checkpoint reddedilir
    bad = bytearray(ckpt)
    bad[len(bad) // 2] ^= 0xFF
    with pytest.raises(ValueError):
        qt.Stream.restore(tok, bytes(bad))

    st2 = qt.Stream.restore(tok, ckpt)
    for i in range(half, len(raw), 7):
        out.extend(st2.push_bytes(raw[i : min(i + 7, len(raw))]))
    out.extend(st2.finish_document())
    assert out == oneshot

    # observe_token kontrolü
    obs_stream = qt.Stream(tok, domain="en")
    en_ids = tok.encode("We don't fail.", domain="en")
    for tid in en_ids:
        obs = obs_stream.observe_token(tid, route="en")
        assert len(obs["value"]) == qt.UNCH
        assert len(obs["status"]) == qt.UNCH


def test_corpus_shards_verify_and_sampler(tmp_path: Path) -> None:
    tok = qt.QuatronTokenizer()
    jsonl = tmp_path / "docs.jsonl"
    out_dir = tmp_path / "shards"
    rows = [
        {"text": MIXED_TEXT, "domain": "auto"},
        {"text": "Türkiye'deki geliştiriciler için hızlı tokenizer.", "domain": "tr"},
        {"text": "Zero-copy buffers and causal channels.", "domain": "en"},
        {"text": "fn main() { println!(\"hi\"); }", "domain": "rust"},
    ]
    jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    manifest = json.loads(qt.encode_corpus(tok, str(jsonl), str(out_dir), docs_per_shard=2, vectors=True))
    assert manifest["docs"] == 4
    assert len(manifest["shards"]) == 2

    verified = json.loads(qt.verify_corpus(tok, str(out_dir), replay=True))
    assert verified["tokens"] == manifest["tokens"]

    sampler = qt.ShardSampler(str(out_dir))
    assert sampler.total_tokens == manifest["tokens"]
    b1 = qt.numpy(sampler.sample(batch=3, seq_len=16, seed=7, step=0))
    b2 = qt.numpy(sampler.sample(batch=3, seq_len=16, seed=7, step=0))
    assert b1["ids"].shape == (3, 16)
    assert b1["value"].shape == (3, 16, qt.UNCH)
    assert b1["status"].shape == (3, 16, qt.UNCH)
    assert np.array_equal(b1["ids"], b2["ids"])
    assert np.array_equal(b1["value"], b2["value"])
