#!/usr/bin/env python3
"""Convenience root entrypoint for StoryDrift HTTP server (`python server.py`)."""

from __future__ import annotations

import argparse

from storydrift.server import DEFAULT_HOST, DEFAULT_PORT, run_server


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run StoryDrift Multi-Year SEC Forensic Drift Auditor HTTP server."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
