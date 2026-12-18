"""CLI entrypoint for StoryDrift (`python -m storydrift`)."""

from __future__ import annotations

import argparse
import json
import sys

from .edgar import fetch_and_pack_ticker
from .engine import VALID_REASONING_EFFORTS, audit_ticker, interrogate_cached
from .server import DEFAULT_HOST, DEFAULT_PORT, run_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="storydrift",
        description="StoryDrift: Multi-Year SEC Filing Narrative Drift Auditor (SubQ Savant 1.4 + Snap 1.3)",
    )
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Run threaded StoryDrift HTTP server on 127.0.0.1:8820")
    p_serve.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 8820)")

    p_fetch = sub.add_parser("fetch", help="Download, clean, and pack SEC EDGAR filings for a US ticker")
    p_fetch.add_argument("ticker", help="US SEC ticker symbol (e.g. SMCI, AAPL)")
    p_fetch.add_argument("--max-10k", type=int, default=5, help="Number of recent annual 10-Ks (default: 5)")
    p_fetch.add_argument("--refresh", action="store_true", help="Force re-download from SEC EDGAR")

    p_audit = sub.add_parser("audit", help="Run full multi-year forensic drift audit via Savant 1.4 + Snap 1.3")
    p_audit.add_argument("ticker", help="US SEC ticker symbol")
    p_audit.add_argument("--max-10k", type=int, default=5, help="Number of recent annual 10-Ks (default: 5)")
    p_audit.add_argument(
        "--effort",
        choices=VALID_REASONING_EFFORTS,
        default="high",
        help="Savant 1.4 reasoning_effort (default: high)",
    )
    p_audit.add_argument("--no-warm", action="store_true", help="Skip warm prefix-cache pass")

    p_ask = sub.add_parser("ask", help="Interrogate prefix-cached multi-year SEC filings for a ticker")
    p_ask.add_argument("ticker", help="US SEC ticker symbol")
    p_ask.add_argument("question", help="Forensic question to ask across all packed filings")
    p_ask.add_argument(
        "--effort",
        choices=VALID_REASONING_EFFORTS,
        default="low",
        help="Savant 1.4 reasoning_effort (default: low)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cmd = args.command or "serve"
    if cmd == "serve":
        host = getattr(args, "host", DEFAULT_HOST)
        port = getattr(args, "port", DEFAULT_PORT)
        run_server(host=host, port=port)
        return 0

    if cmd == "fetch":
        bundle = fetch_and_pack_ticker(
            args.ticker,
            max_10k=args.max_10k,
            force_refresh=args.refresh,
        )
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
        result = audit_ticker(
            args.ticker,
            max_10k=args.max_10k,
            reasoning_effort=args.effort,
            include_warm_pass=not args.no_warm,
            save_output=True,
        )
        print(json.dumps(result, indent=2))
        return 0

    if cmd == "ask":
        result = interrogate_cached(
            args.ticker,
            args.question,
            reasoning_effort=args.effort,
        )
        print(json.dumps(result, indent=2))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
