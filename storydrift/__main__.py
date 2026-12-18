"""CLI entrypoint for StoryDrift (`storydrift` and `python -m storydrift`)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .edgar import EdgarError, fetch_and_pack_ticker
from .engine import VALID_REASONING_EFFORTS, SubQEngineError, audit_ticker, interrogate_cached
from .server import DEFAULT_HOST, DEFAULT_PORT, _sanitize_message, run_server

__version__ = "0.2.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="storydrift",
        description="StoryDrift — 5-Year SEC Filing Narrative & Footnote Redline Auditor (SubQ Savant 1.4 + Snap 1.3)",
    )
    parser.add_argument("--version", action="version", version=f"storydrift {__version__}")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host when running server (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port when running server (default: {DEFAULT_PORT})")

    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Run threaded StoryDrift HTTP terminal on 127.0.0.1:8820")
    p_serve.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 8820)")

    p_verify = sub.add_parser("verify", help="Verify Top-4 multi-year SEC SHA-256 receipts locally (no API key needed)")
    p_verify.add_argument("--fetch-live", action="store_true", help="Also query live data.sec.gov submissions")

    p_fetch = sub.add_parser("fetch", help="Download, clean, and pack SEC EDGAR filings for a US ticker")
    p_fetch.add_argument("ticker", nargs="?", default=None, help="US SEC ticker symbol (e.g. SMCI, AAPL)")
    p_fetch.add_argument("--ticker", dest="ticker_flag", default=None, help="US SEC ticker symbol (e.g. --ticker AAPL)")
    p_fetch.add_argument("--max-10k", type=int, default=5, help="Number of recent annual 10-Ks (default: 5)")
    p_fetch.add_argument("--refresh", action="store_true", help="Force re-download from SEC EDGAR")

    p_audit = sub.add_parser("audit", help="Run full multi-year forensic drift audit via Savant 1.4 + Snap 1.3")
    p_audit.add_argument("ticker", nargs="?", default=None, help="US SEC ticker symbol (e.g. AAPL)")
    p_audit.add_argument("--ticker", dest="ticker_flag", default=None, help="US SEC ticker symbol (e.g. --ticker AAPL)")
    p_audit.add_argument("--max-10k", type=int, default=5, help="Number of recent annual 10-Ks (default: 5)")
    p_audit.add_argument(
        "--effort",
        choices=VALID_REASONING_EFFORTS,
        default="high",
        help="Savant 1.4 reasoning_effort (default: high)",
    )
    p_audit.add_argument("--no-warm", action="store_true", help="Skip warm prefix-cache pass")

    p_ask = sub.add_parser("ask", help="Interrogate prefix-cached multi-year SEC filings for a ticker")
    p_ask.add_argument("ticker", nargs="?", default=None, help="US SEC ticker symbol")
    p_ask.add_argument("--ticker", dest="ticker_flag", default=None, help="US SEC ticker symbol")
    p_ask.add_argument("question", help="Forensic question to ask across all packed filings")
    p_ask.add_argument(
        "--effort",
        choices=VALID_REASONING_EFFORTS,
        default="low",
        help="Savant 1.4 reasoning_effort (default: low)",
    )

    return parser


def _print_friendly_error(exc: Exception) -> int:
    msg = _sanitize_message(str(exc))
    if "SUBQ_API_KEY" in msg or "API key" in msg:
        sys.stderr.write(
            "[storydrift] Error: SUBQ_API_KEY is not configured.\n"
            "  1. Get a Subquadratic API key at https://subq.ai\n"
            "  2. Export it: export SUBQ_API_KEY=\"your_subq_api_key\" (or place it in .env)\n"
            "  Tip: You can browse all 50 verified SEC drifts offline via `storydrift serve` or `storydrift verify`.\n"
        )
        return 2
    sys.stderr.write(f"[storydrift] Error: {msg}\n")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cmd = args.command or "serve"
    try:
        if cmd == "serve":
            run_server(host=getattr(args, "host", DEFAULT_HOST), port=getattr(args, "port", DEFAULT_PORT))
            return 0

        if cmd == "verify":
            script = Path(__file__).resolve().parent.parent / "scripts" / "verify_top3_sec_live.py"
            if not script.is_file():
                sys.stderr.write("[storydrift] Error: scripts/verify_top3_sec_live.py not found in checkout.\n")
                return 1
            extra = ["--fetch-live"] if args.fetch_live else []
            return subprocess.call([sys.executable, str(script), *extra])

        if cmd == "fetch":
            tk = args.ticker or args.ticker_flag
            if not tk:
                parser.error("fetch requires a US ticker symbol (e.g. `storydrift fetch AAPL` or `--ticker AAPL`)")
            bundle = fetch_and_pack_ticker(tk, max_10k=args.max_10k, force_refresh=args.refresh)
            summary = {
                "ticker": bundle["ticker"],
                "company": bundle["company"],
                "cik": bundle["cik"],
                "prompt_cache_key": bundle["prompt_cache_key"],
                "total_chars": bundle["total_chars"],
                "approx_tokens": bundle["approx_tokens"],
                "filings_packed": bundle["filings_packed"],
            }
            print(json.dumps(summary, indent=2))
            return 0

        if cmd == "audit":
            tk = args.ticker or args.ticker_flag
            if not tk:
                parser.error("audit requires a US ticker symbol (e.g. `storydrift audit AAPL` or `--ticker AAPL`)")
            result = audit_ticker(
                tk,
                max_10k=args.max_10k,
                reasoning_effort=args.effort,
                include_warm_pass=not args.no_warm,
                save_output=True,
            )
            print(json.dumps(result, indent=2))
            return 0

        if cmd == "ask":
            tk = args.ticker or args.ticker_flag
            if not tk:
                parser.error("ask requires a US ticker symbol (e.g. `storydrift ask SMCI \"question\"`)")
            result = interrogate_cached(tk, args.question, reasoning_effort=args.effort)
            print(json.dumps(result, indent=2))
            return 0
    except (EdgarError, SubQEngineError, ValueError, RuntimeError, OSError) as exc:
        return _print_friendly_error(exc)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
