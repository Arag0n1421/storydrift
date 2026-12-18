"""StoryDrift: Multi-Year SEC Filing Narrative Drift Auditor powered by SubQ Savant 1.4 & Snap 1.3."""

from __future__ import annotations

__version__ = "0.1.0"

from .edgar import (
    DEFAULT_CACHE_ROOT,
    EDGAR_USER_AGENT,
    MAX_CORPUS_CHARS,
    QuoteVerification,
    fetch_and_pack_ticker,
    resolve_ticker,
    strip_html_ixbrl,
    verify_quote,
)
from .engine import (
    SAVANT_MODEL,
    SNAP_MODEL,
    SUBQ_BASE_URL,
    audit_ticker,
    interrogate_cached,
    stream_savant,
    triage_snap,
)

__all__ = [
    "__version__",
    "DEFAULT_CACHE_ROOT",
    "EDGAR_USER_AGENT",
    "MAX_CORPUS_CHARS",
    "SAVANT_MODEL",
    "SNAP_MODEL",
    "SUBQ_BASE_URL",
    "QuoteVerification",
    "audit_ticker",
    "fetch_and_pack_ticker",
    "interrogate_cached",
    "resolve_ticker",
    "stream_savant",
    "strip_html_ixbrl",
    "triage_snap",
    "verify_quote",
]
