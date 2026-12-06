"""QuatronTokenizer web sitesi + canlı tokenizer API sunucusu (ek web bağımlılığı yok).

Kullanım:
    cd web && npm install && npm run build     # siteyi web/dist altına derle
    python web/server.py --port 8765           # siteyi ve /api/tokenize uç noktasını sun
Tarayıcıdan aç:
    http://127.0.0.1:8765

Geliştirme sırasında `npm run dev` (Vite, :5173) /api isteklerini bu sunucuya yönlendirir.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict
from urllib.parse import unquote, urlsplit

import quatron_tokenizer as qt

WEB_DIR = Path(__file__).resolve().parent
DIST_DIR = WEB_DIR / "dist"
CHANNELS_META = json.loads(qt.REGISTRY_JSON)["channels"]
MAX_TEXT_BYTES = 256 * 1024

_TOKENIZERS: Dict[int, qt.QuatronTokenizer] = {}

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("image/svg+xml", ".svg")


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

    # %100 bayt kayıpsızlık doğrulaması
    inner_ids = [tid for tid in ids if tid not in (qt.BOS, qt.EOS)]
    lossless = tok.decode(inner_ids) == text.encode("utf-8")

    uv = tok.vocab
    tokens = []
    for i, tid in enumerate(ids):
        raw_bytes = uv.token_bytes(tid)
        display = raw_bytes.decode("utf-8", errors="replace")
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


class SiteHandler(BaseHTTPRequestHandler):
    server_version = "QuatronSite/0.1"

    def _send_bytes(self, status: int, body: bytes, ctype: str, cache: str = "no-cache") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _serve_static(self, url_path: str) -> None:
        if not DIST_DIR.is_dir():
            msg = (
                "<h1>QuatronTokenizer</h1><p>The site is not built yet. Run "
                "<code>cd web &amp;&amp; npm install &amp;&amp; npm run build</code>, "
                "or use <code>npm run dev</code> for development.</p>"
            ).encode("utf-8")
            self._send_bytes(503, msg, "text/html; charset=utf-8")
            return
        rel = unquote(url_path).lstrip("/") or "index.html"
        target = (DIST_DIR / rel).resolve()
        try:
            target.relative_to(DIST_DIR.resolve())
        except ValueError:
            self._send_json(403, {"error": "Forbidden"})
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            if Path(rel).suffix:  # eksik varlık (eski bir JS parçası gibi): gerçek 404 dön
                self._send_json(404, {"error": "Not found"})
                return
            # Site HashRouter kullanır; bilinmeyen sayfa yolları ana sayfaya düşer.
            target = DIST_DIR / "index.html"
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/json", "image/svg+xml"):
            ctype += "; charset=utf-8"
        cache = "public, max-age=31536000, immutable" if "/assets/" in target.as_posix() else "no-cache"
        self._send_bytes(200, target.read_bytes(), ctype, cache)

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/locale":
            country = self.headers.get("CF-IPCountry") or self.headers.get("X-Vercel-IP-Country") or ""
            country = country.upper()
            ok = len(country) == 2 and country not in ("XX", "T1")
            self._send_json(200, {"country": country if ok else ""})
        elif path == "/api/health":
            self._send_json(200, {"ok": True, "targets": list(qt.TARGETS)})
        elif path.startswith("/api/"):
            self._send_json(404, {"error": "Not found"})
        else:
            self._serve_static(path)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/tokenize":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_TEXT_BYTES * 2:
                self._send_json(413, {"error": "Text too large"})
                return
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            text = str(req.get("text", ""))
            if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
                self._send_json(413, {"error": "Text too large"})
                return
            res = inspect_text(
                text=text,
                target=int(req.get("target", 81920)),
                domain=str(req.get("domain", "auto")),
                bos=bool(req.get("bos", False)),
                eos=bool(req.get("eos", False)),
            )
            self._send_json(200, res)
        except Exception as exc:  # noqa: BLE001 - hatayı istemciye JSON olarak ilet
            self._send_json(400, {"error": str(exc)})

    def log_message(self, fmt: str, *args) -> None:  # konsolu temiz tut
        return


def main() -> None:
    ap = argparse.ArgumentParser(description="QuatronTokenizer web site + API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    get_tokenizer(81920)  # varsayılan sözlüğü önceden ısıt
    srv = ThreadingHTTPServer((args.host, args.port), SiteHandler)
    print(f"QuatronTokenizer site hazir: http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatildi.")


if __name__ == "__main__":
    main()
