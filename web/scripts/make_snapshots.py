"""Sitedeki örnekler için gerçek tokenizer çıktısını src/data/*.json dosyalarına yazar.

Kullanım (depo kökünden, quatron_tokenizer kurulu bir Python ile):
    python web/scripts/make_snapshots.py

- src/data/hero.json      : anasayfa animasyonundaki gerçek token bölünmeleri
- src/data/snapshots.json : Playground örneklerinin tam çıktısı (API ve WASM yoksa yedek)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB_DIR))

from server import inspect_text  # noqa: E402

DATA = WEB_DIR / "src" / "data"

HERO = {
    "tr": "Gözlükçülerimizden aldığımız kitapları okuyorduk.",
    "en": "Unbelievably, tokenizers rethink how models read.",
    "code": "```rust\nfn add(a: u32) -> u32 { a + 1 }\n```",
    "math": "$$x^2 + 123 = 456$$",
    "word": "Gözlükçülerimizden",
}

# Playground örnekleri: src/pages/Playground.tsx içindeki SAMPLES ile aynı sırada olmalı.
SAMPLES = [
    "<think>Adım adım düşünelim.</think>\nMerhaba dünya! Tokenizers should understand every language.\n```python\ndef add(a, b):\n    return a + b\n```\n$$x^2 + 123 = 456$$",
    "Gözlükçülerimizden aldığımız kitapları okuyorduk. İstanbul'dakilerden misiniz?",
    "Unbelievably, the researchers were rethinking how language models read words.",
    "```rust\nfn main() {\n    let total: u32 = (1..=10).sum();\n    println!(\"{total}\");\n}\n```",
    "$$\\int_0^1 x^2 \\, dx = \\frac{1}{3}$$",
]


def slim(res: dict) -> list:
    return [[t["text"], t["id"], -1 if (t["is_special"] or t["is_think"]) else t["domain_id"]] for t in res["tokens"]]


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    hero = {k: slim(inspect_text(v)) for k, v in HERO.items()}
    for k, v in HERO.items():
        assert "".join(t[0] for t in hero[k]) == v, k
    (DATA / "hero.json").write_text(json.dumps(hero, ensure_ascii=False), encoding="utf-8")

    snaps = []
    for s in SAMPLES:
        res = inspect_text(s)
        assert res["lossless"], s
        snaps.append({"text": s, "result": res})
    (DATA / "snapshots.json").write_text(json.dumps(snaps, ensure_ascii=False), encoding="utf-8")
    print("hero.json + snapshots.json yazildi:", {k: len(v) for k, v in hero.items()})


if __name__ == "__main__":
    main()
