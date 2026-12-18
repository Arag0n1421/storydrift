"""Threaded HTTP server on 127.0.0.1:8820 serving StoryDrift UI and live SubQ forensic audit APIs."""

from __future__ import annotations

import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from .edgar import EdgarError
from .engine import (
    SAVANT_MODEL,
    SNAP_MODEL,
    SubQEngineError,
    VALID_REASONING_EFFORTS,
    audit_ticker,
    has_api_key,
    interrogate_cached,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8820

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
STATIC_DIR = PACKAGE_DIR / "static"
ASSETS_DIR = REPO_ROOT / "assets"
DATA_DIR = REPO_ROOT / "data"

_FALLBACK_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>StoryDrift — Multi-Year SEC Forensic Drift Auditor</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0b0e14; color: #e6edf3; margin: 0; padding: 3rem; }
    code { background: #161b22; padding: 0.2rem 0.45rem; border-radius: 4px; color: #79c0ff; }
  </style>
</head>
<body>
  <h1>StoryDrift Backend Active</h1>
  <p>API endpoints ready on <code>127.0.0.1:8820</code>: <code>GET /api/audits</code>, <code>POST /api/audit_live</code>, <code>POST /api/interrogate</code>.</p>
</body>
</html>
"""


_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="6" fill="#0d1117"/>'
    '<path d="M6 22 L13 14 L18 18 L26 9" fill="none" stroke="#58a6ff" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="26" cy="9" r="2.8" fill="#f85149"/>'
    "</svg>"
)


def _sanitize_message(msg: str) -> str:
    """Strip any home-directory path or bearer token from error strings."""
    home_str = str(Path.home())
    cleaned = msg.replace(home_str, "~")
    cleaned = re.sub(r"Bearer\s+[A-Za-z0-9._\-]+", "Bearer [REDACTED]", cleaned)
    return cleaned


def load_audits_payload(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Load and merge `data/audits/*.json` + `data/verified_showcase.json`."""
    audits_dir = data_dir / "audits"
    showcase_path = data_dir / "verified_showcase.json"

    by_ticker: dict[str, dict[str, Any]] = {}
    showcase_order: list[str] = []
    raw_showcase: Any = None
    showcase_mtime = 0.0

    if showcase_path.is_file():
        try:
            showcase_mtime = showcase_path.stat().st_mtime
            raw_showcase = json.loads(showcase_path.read_text(encoding="utf-8"))
            items: list[Any] = []
            if isinstance(raw_showcase, list):
                items = raw_showcase
            elif isinstance(raw_showcase, dict):
                if isinstance(raw_showcase.get("tickers"), list):
                    for t_item in raw_showcase["tickers"]:
                        if isinstance(t_item, str):
                            t_clean = t_item.strip().upper()
                            if t_clean and t_clean not in showcase_order:
                                showcase_order.append(t_clean)
                if isinstance(raw_showcase.get("audits"), list):
                    items = raw_showcase["audits"]
                elif isinstance(raw_showcase.get("showcase"), list):
                    items = raw_showcase["showcase"]
                elif not showcase_order:
                    for k, v in raw_showcase.items():
                        if isinstance(v, dict) and ("verified_drifts" in v or "ticker" in v):
                            t = str(v.get("ticker") or k).upper()
                            by_ticker[t] = v
                            showcase_order.append(t)

            for entry in items:
                if isinstance(entry, str):
                    t = entry.strip().upper()
                    if t and t not in showcase_order:
                        showcase_order.append(t)
                elif isinstance(entry, dict):
                    t = str(entry.get("ticker", "")).strip().upper()
                    if t:
                        if t not in showcase_order:
                            showcase_order.append(t)
                        if "verified_drifts" in entry:
                            by_ticker[t] = entry
        except (OSError, json.JSONDecodeError):
            raw_showcase = None

    if audits_dir.is_dir():
        for json_file in sorted(audits_dir.glob("*.json")):
            try:
                doc_mtime = json_file.stat().st_mtime
                doc = json.loads(json_file.read_text(encoding="utf-8"))
                if not isinstance(doc, dict):
                    continue
                t = str(doc.get("ticker") or json_file.stem).strip().upper()
                if not t:
                    continue
                if t in by_ticker:
                    showcase_entry = by_ticker[t]
                    if showcase_mtime and doc_mtime <= showcase_mtime:
                        merged = {**doc, **showcase_entry}
                        wiv = showcase_entry.get("warm_interrogation_verification")
                        wi = doc.get("warm_interrogation")
                        if isinstance(wi, dict) and isinstance(wiv, dict):
                            merged["warm_interrogation"] = {
                                **wi,
                                "verified_citations": wiv.get(
                                    "verified_citations", wi.get("verified_citations", [])
                                ),
                                "verified_citations_count": wiv.get(
                                    "verified_citations_count",
                                    len(wiv.get("verified_citations", [])),
                                ),
                            }
                    else:
                        merged = {**showcase_entry, **doc}
                    by_ticker[t] = merged
                else:
                    by_ticker[t] = doc
            except (OSError, json.JSONDecodeError):
                continue

    ordered_tickers: list[str] = [t for t in showcase_order if t in by_ticker]
    for t in sorted(by_ticker.keys()):
        if t not in ordered_tickers:
            ordered_tickers.append(t)

    audits_list = [by_ticker[t] for t in ordered_tickers]
    return {
        "ok": True,
        "count": len(audits_list),
        "audits": audits_list,
        "by_ticker": by_ticker,
        "showcase_tickers": showcase_order or ordered_tickers,
        "verified_showcase": raw_showcase if raw_showcase is not None else [],
    }


class StoryDriftThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        *,
        data_dir: Path = DATA_DIR,
        static_dir: Path = STATIC_DIR,
        assets_dir: Path = ASSETS_DIR,
    ) -> None:
        self.data_dir = data_dir
        self.static_dir = static_dir
        self.assets_dir = assets_dir
        super().__init__(server_address, RequestHandlerClass)


class StoryDriftRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Quiet concise request logging without sensitive headers or local paths
        return

    @property
    def _srv(self) -> StoryDriftThreadingHTTPServer:
        return self.server  # type: ignore[return-value]

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        length = int(raw_len)
        if length <= 0 or length > 2_000_000:
            raise ValueError("Invalid request body length.")
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object.")
        return parsed

    def _serve_safe_file(self, base_dir: Path, rel_path: str) -> bool:
        try:
            candidate = (base_dir / rel_path).resolve()
            candidate.relative_to(base_dir.resolve())
        except (ValueError, OSError):
            return False
        if not candidate.is_file():
            return False
        ctype, _ = mimetypes.guess_type(str(candidate))
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith(("text/", "application/javascript", "application/json")):
            ctype = f"{ctype}; charset=utf-8"
        self._send_bytes(HTTPStatus.OK, candidate.read_bytes(), ctype)
        return True

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "service": "storydrift",
                    "models": {"savant": SAVANT_MODEL, "snap": SNAP_MODEL},
                    "api_key_configured": has_api_key(),
                },
            )
            return

        if path in ("/api/showcase", "/api/showcase/", "/data/verified_showcase.json"):
            payload = load_audits_payload(self._srv.data_dir)
            showcase = payload.get("verified_showcase")
            if isinstance(showcase, dict) and showcase:
                self._send_json(HTTPStatus.OK, {"ok": True, **showcase})
            else:
                self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/favicon.ico":
            self._send_bytes(
                HTTPStatus.OK,
                _FAVICON_SVG.encode("utf-8"),
                "image/svg+xml; charset=utf-8",
            )
            return

        if path == "/api/audits" or path == "/api/audits/":
            payload = load_audits_payload(self._srv.data_dir)
            self._send_json(HTTPStatus.OK, payload)
            return

        if path.startswith("/api/audits/"):
            ticker = path[len("/api/audits/") :].strip("/").upper()
            payload = load_audits_payload(self._srv.data_dir)
            doc = payload["by_ticker"].get(ticker)
            if doc is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "error": f"No cached audit found for ticker {ticker!r}."},
                )
            else:
                self._send_json(HTTPStatus.OK, {"ok": True, "audit": doc, **doc})
            return

        # Serve storydrift/static/index.html on root
        if path in ("/", "/index.html"):
            if self._serve_safe_file(self._srv.static_dir, "index.html"):
                return
            self._send_bytes(
                HTTPStatus.OK,
                _FALLBACK_INDEX_HTML.encode("utf-8"),
                "text/html; charset=utf-8",
            )
            return

        if path.startswith("/static/"):
            rel = path[len("/static/") :]
            if self._serve_safe_file(self._srv.static_dir, rel):
                return

        if path.startswith("/assets/"):
            rel = path[len("/assets/") :]
            if self._serve_safe_file(self._srv.assets_dir, rel):
                return

        # Allow direct relative references from index.html (e.g. /app.js, /styles.css)
        rel_root = path.lstrip("/")
        if rel_root and not rel_root.startswith("api/"):
            if self._serve_safe_file(self._srv.static_dir, rel_root):
                return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path).rstrip("/")

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": f"Invalid JSON payload: {_sanitize_message(str(exc))}"},
            )
            return

        if path == "/api/audit_live":
            self._handle_audit_live(body)
            return

        if path == "/api/interrogate":
            self._handle_interrogate(body)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown endpoint: {path}"})

    def _handle_audit_live(self, body: dict[str, Any]) -> None:
        ticker = str(body.get("ticker", "")).strip().upper()
        if not ticker or not re.match(r"^[A-Z0-9.\-]{1,12}$", ticker):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Provide a valid US SEC ticker (e.g. 'AAPL', 'SMCI', 'BRK.B')."},
            )
            return

        effort = str(body.get("reasoning_effort", "high")).strip().lower()
        if effort not in VALID_REASONING_EFFORTS:
            effort = "high"

        max_10k = max(2, min(5, int(body.get("max_10k", 5))))
        include_warm = bool(body.get("include_warm_pass", True))
        force_refresh = bool(body.get("force_refresh", False))

        try:
            result = audit_ticker(
                ticker,
                max_10k=max_10k,
                reasoning_effort=effort,
                include_warm_pass=include_warm,
                save_output=True,
                audits_dir=self._srv.data_dir / "audits",
                force_refresh_edgar=force_refresh,
            )
            self._send_json(HTTPStatus.OK, {"ok": True, "audit": result, **result})
        except EdgarError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": _sanitize_message(str(exc))},
            )
        except SubQEngineError as exc:
            self._send_json(
                HTTPStatus.BAD_GATEWAY,
                {"ok": False, "error": _sanitize_message(str(exc))},
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": _sanitize_message(f"{type(exc).__name__}: {exc}")},
            )

    def _handle_interrogate(self, body: dict[str, Any]) -> None:
        ticker = str(body.get("ticker", "")).strip().upper()
        question = str(body.get("question", "")).strip()
        if not ticker or not re.match(r"^[A-Z0-9.\-]{1,12}$", ticker):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Provide a valid US SEC ticker."},
            )
            return
        if not question:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Provide a non-empty forensic question."},
            )
            return

        effort = str(body.get("reasoning_effort", "low")).strip().lower()
        if effort not in VALID_REASONING_EFFORTS:
            effort = "low"

        want_stream = bool(body.get("stream", False)) or (
            "text/event-stream" in (self.headers.get("Accept") or "")
        )

        if want_stream:
            self._stream_interrogate_sse(ticker=ticker, question=question, reasoning_effort=effort)
            return

        try:
            result = interrogate_cached(
                ticker=ticker,
                question=question,
                reasoning_effort=effort,
            )
            self._send_json(HTTPStatus.OK, {"ok": True, **result})
        except EdgarError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": _sanitize_message(str(exc))},
            )
        except SubQEngineError as exc:
            self._send_json(
                HTTPStatus.BAD_GATEWAY,
                {"ok": False, "error": _sanitize_message(str(exc))},
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": _sanitize_message(f"{type(exc).__name__}: {exc}")},
            )

    def _stream_interrogate_sse(self, *, ticker: str, question: str, reasoning_effort: str) -> None:
        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def _emit(obj: dict[str, Any]) -> None:
            line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        try:
            result = interrogate_cached(
                ticker=ticker,
                question=question,
                reasoning_effort=reasoning_effort,
                on_delta=lambda kind, piece: _emit({"type": kind, "delta": piece}),
            )
            _emit({"type": "done", "ok": True, **result})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception as exc:
            _emit({"type": "error", "ok": False, "error": _sanitize_message(str(exc))})


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    data_dir: Path = DATA_DIR,
    static_dir: Path = STATIC_DIR,
    assets_dir: Path = ASSETS_DIR,
) -> StoryDriftThreadingHTTPServer:
    """Instantiate a StoryDriftThreadingHTTPServer bound to (host, port)."""
    return StoryDriftThreadingHTTPServer(
        (host, port),
        StoryDriftRequestHandler,
        data_dir=data_dir,
        static_dir=static_dir,
        assets_dir=assets_dir,
    )


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """Run the threaded StoryDrift HTTP server on 127.0.0.1:8820 until interrupted."""
    srv = create_server(host=host, port=port)
    actual_host, actual_port = srv.server_address[:2]
    print(f"StoryDrift server listening on http://{actual_host}:{actual_port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
