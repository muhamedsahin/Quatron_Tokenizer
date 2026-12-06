"""QuatronTokenizer Yerel Web Arayüzü Sunucusu (Sıfır ek web bağımlılığı).

Kullanım:
    python web/server.py --port 8765
Tarayıcıdan aç:
    http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict

import quatron_tokenizer as qt

WEB_DIR = Path(__file__).resolve().parent
INDEX_HTML = WEB_DIR / "index.html"
CHANNELS_META = json.loads(qt.REGISTRY_JSON)["channels"]

_TOKENIZERS: Dict[int, qt.QuatronTokenizer] = {}


def get_tokenizer(target: int) -> qt.QuatronTokenizer:
    if target not in qt.TARGETS:
        target = 81920
    if target not in _TOKENIZERS:
        _TOKENIZERS[target] = qt.QuatronTokenizer(target=target)
    return _TOKENIZERS[target]


def inspect_text(text: str, target: int = 81920, domain: str = "auto", bos: bool = False, eos: bool = False) -> dict:
    tok = get_tokenizer(target)
    dom_arg = None if domain == "auto" else domain
    vec = qt.numpy(tok.encode_vectors(text, domain=dom_arg, bos=bos, eos=eos))

    ids = vec["ids"].tolist()
    starts = vec["start"].tolist()
    ends = vec["end"].tolist()
    doms = vec["domain_id"].tolist()
    vals = vec["value"].tolist()
    stats = vec["status"].tolist()

    # Decode kontrolü (%100 bayt kayıpsızlık doğrulaması)
    inner_ids = [tid for tid in ids if tid not in (qt.BOS, qt.EOS)]
    lossless = tok.decode(inner_ids) == text.encode("utf-8")

    uv = tok.vocab
    tokens = []
    for i, tid in enumerate(ids):
        raw_bytes = uv.token_bytes(tid)
        try:
            display = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            display = repr(raw_bytes)
        if tid == qt.BOS:
            display = "<s>"
        elif tid == qt.EOS:
            display = "</s>"

        tokens.append(
            {
                "index": i,
                "id": tid,
                "text": display,
                "hex": raw_bytes.hex(" "),
                "start": int(starts[i]),
                "end": int(ends[i]),
                "domain_id": int(doms[i]),
                "is_special": tid < 16,
                "is_think": tid in (tok.think_open_id, tok.think_close_id),
                "values": vals[i],
                "statuses": stats[i],
            }
        )

    n_bytes = len(text.encode("utf-8"))
    n_toks = len(ids)
    return {
        "vocab_size": tok.vocab_size,
        "vocab_hash": tok.vocab_hash[:12],
        "n_bytes": n_bytes,
        "n_tokens": n_toks,
        "bytes_per_token": round(n_bytes / max(1, n_toks), 3),
        "lossless": lossless,
        "channels": CHANNELS_META,
        "status_names": list(qt.STATUS),
        "tokens": tokens,
    }


class PlaygroundHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = INDEX_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/health":
            self._send_json(200, {"ok": True, "targets": list(qt.TARGETS)})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/api/tokenize":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            res = inspect_text(
                text=str(req.get("text", "")),
                target=int(req.get("target", 81920)),
                domain=str(req.get("domain", "auto")),
                bos=bool(req.get("bos", False)),
                eos=bool(req.get("eos", False)),
            )
            self._send_json(200, res)
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

    def log_message(self, fmt: str, *args) -> None:
        # Konsolu temiz tut
        return


def main() -> None:
    ap = argparse.ArgumentParser(description="QuatronTokenizer Web Playground")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    # Varsayılan sözlüğü önceden ısıt
    get_tokenizer(81920)
    srv = ThreadingHTTPServer((args.host, args.port), PlaygroundHandler)
    print(f"QuatronTokenizer Playground hazir: http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatildi.")


if __name__ == "__main__":
    main()
