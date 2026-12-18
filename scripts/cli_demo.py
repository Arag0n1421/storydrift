#!/usr/bin/env python3
"""StoryDrift CLI Demo: Offline forensic pipeline showcase + cached/live SubQ Savant 1.4 & Snap 1.3 runner."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from storydrift.edgar import (  # noqa: E402
    CHARS_PER_TOKEN,
    FilingCandidate,
    pack_filings_corpus,
    strip_html_ixbrl,
    verify_quote,
)
from storydrift.engine import (  # noqa: E402
    SAVANT_MODEL,
    SNAP_MODEL,
    VALID_REASONING_EFFORTS,
    _normalize_and_verify_drifts,
    audit_ticker,
    build_pinned_prefix_messages,
    compute_telemetry,
    interrogate_cached,
)
from storydrift.server import DATA_DIR, _sanitize_message, load_audits_payload  # noqa: E402


_SAMPLE_FY22_IXBRL = """<DOCUMENT>
<TYPE>10-K
<TEXT>
<html>
<head><title>FY2022 Form 10-K</title><style>.hidden { display:none; }</style></head>
<body>
<ix:header><ix:hidden><ix:nonNumeric name="dei:EntityCentralIndexKey">0001375365</ix:nonNumeric></ix:hidden></ix:header>
<h2>Item 1A. Risk Factors</h2>
<p>We rely heavily on two related-party component suppliers controlled by immediate family members of our Chief Executive Officer for chassis subassemblies and custom power backplanes.</p>
<h2>Note 14. Commitments and Related-Party Transactions</h2>
<table>
  <tr><th>Counterparty</th><th>FY2022 Purchases</th><th>Terms</th></tr>
  <tr><td>Ablecom Technology Inc.</td><td><ix:nonFraction name="us-gaap:RelatedPartyTransactionPurchasesFromRelatedParty">$198.4 million</ix:nonFraction></td><td>Net 60 days</td></tr>
</table>
</body>
</html>
</TEXT>
</DOCUMENT>"""

_SAMPLE_FY24_IXBRL = """<DOCUMENT>
<TYPE>10-K
<TEXT>
<html>
<head><title>FY2024 Form 10-K</title></head>
<body>
<h2>Item 9A. Controls and Procedures</h2>
<p>Management identified material weaknesses in internal control over financial reporting relating to segregation of duties and completeness of related-party transaction disclosures as of June 30, 2024.</p>
<h2>Note 14. Commitments and Contingencies</h2>
<p>Purchase commitments with third-party contract manufacturers totaled $412.0 million as of fiscal year-end.</p>
</body>
</html>
</TEXT>
</DOCUMENT>"""


def run_offline_self_check() -> dict[str, Any]:
    """Run a zero-network deterministic forensic pipeline verification showcase."""
    clean_22 = strip_html_ixbrl(_SAMPLE_FY22_IXBRL)
    clean_24 = strip_html_ixbrl(_SAMPLE_FY24_IXBRL)

    cand_22 = FilingCandidate(
        form="10-K",
        filing_date="2022-08-29",
        accession="0001375365-22-000041",
        primary_document="fy2022_10k.htm",
        items=[],
    )
    cand_24 = FilingCandidate(
        form="10-K",
        filing_date="2024-08-29",
        accession="0001375365-24-000058",
        primary_document="fy2024_10k.htm",
        items=[],
    )

    entries = [
        (cand_22, clean_22, Path("fy22.htm"), Path("fy22.clean.txt")),
        (cand_24, clean_24, Path("fy24.htm"), Path("fy24.clean.txt")),
    ]
    bundle_a = pack_filings_corpus(
        ticker="DEMO",
        company="Demo Systems Corp.",
        cik="0001375365",
        filing_entries=entries,
    )
    bundle_b = pack_filings_corpus(
        ticker="DEMO",
        company="Demo Systems Corp.",
        cik="0001375365",
        filing_entries=entries,
    )

    prefix_a = build_pinned_prefix_messages(bundle_a)
    prefix_b = build_pinned_prefix_messages(bundle_b)
    prefix_sha256 = hashlib.sha256(
        json.dumps(prefix_a, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    prefix_identical = (
        bundle_a["prompt_cache_key"] == bundle_b["prompt_cache_key"]
        and json.dumps(prefix_a, ensure_ascii=False) == json.dumps(prefix_b, ensure_ascii=False)
    )

    raw_drifts = [
        {
            "headline": "Silent deletion of CEO family related-party supplier dependency alongside Item 9A control weakness",
            "drift_type": "silent_deletion",
            "severity": "critical",
            "earlier_anchor": {
                "filing": "10-K (2022-08-29)",
                "section": "Item 1A. Risk Factors",
                "verbatim_quote": (
                    "We rely heavily on two related-party component suppliers controlled by immediate "
                    "family members of our Chief Executive Officer for chassis subassemblies"
                ),
            },
            "later_anchor": {
                "filing": "10-K (2024-08-29)",
                "section": "Note 14. Commitments and Contingencies",
                "verbatim_quote": "CONFIRMED_OMITTED",
            },
            "forensic_impact": (
                "Related-party supplier dependency vanished from Note 14 in the same period Item 9A "
                "flagged a material weakness over related-party disclosure completeness."
            ),
        },
        {
            "headline": "Escalation to realized Item 9A material weakness over related-party disclosures",
            "drift_type": "risk_escalation",
            "severity": "critical",
            "earlier_anchor": {
                "filing": "10-K (2022-08-29)",
                "section": "Note 14. Commitments and Related-Party Transactions",
                "verbatim_quote": "Ablecom Technology Inc. | $198.4 million | Net 60 days",
            },
            "later_anchor": {
                "filing": "10-K (2024-08-29)",
                "section": "Item 9A. Controls and Procedures",
                "verbatim_quote": (
                    "Management identified material weaknesses in internal control over financial reporting "
                    "relating to segregation of duties and completeness of related-party transaction disclosures"
                ),
            },
            "forensic_impact": "Bridges multi-year footnote tables to realized Item 9A internal control failure.",
        },
    ]

    verified_drifts = _normalize_and_verify_drifts(raw_drifts, bundle_a)
    quote_check = verify_quote(
        clean_22,
        "Ablecom Technology Inc. $198.4 million Net 60 days",
        base_char_offset=bundle_a["filing_index"][cand_22.accession]["body_char_offset"],
    )

    cold_sim = compute_telemetry(
        prompt_tokens=2_800_000,
        cached_tokens=0,
        completion_tokens=2_400,
        reasoning_tokens=1_100,
        ttft_ms=54_200,
        total_ms=68_500,
    )
    warm_sim = compute_telemetry(
        prompt_tokens=2_800_450,
        cached_tokens=2_800_000,
        completion_tokens=900,
        reasoning_tokens=320,
        ttft_ms=19_400,
        total_ms=24_100,
    )

    return {
        "mode": "offline_self_check",
        "models": {"savant": SAVANT_MODEL, "snap": SNAP_MODEL},
        "chars_per_token": CHARS_PER_TOKEN,
        "prompt_cache_key": bundle_a["prompt_cache_key"],
        "prefix_byte_identical": prefix_identical,
        "prefix_sha256": prefix_sha256,
        "table_quote_verified": bool(quote_check),
        "verified_drifts": verified_drifts,
        "simulated_2_8m_token_economics": {
            "cold_pass": cold_sim,
            "warm_pass": warm_sim,
        },
    }


def _summarize_audit_doc(doc: dict[str, Any]) -> dict[str, Any]:
    drifts = doc.get("verified_drifts") or []
    verified_anchors = sum(
        int(bool((d.get("earlier_anchor") or {}).get("verified_in_raw")))
        + int(bool((d.get("later_anchor") or {}).get("verified_in_raw")))
        for d in drifts
    )
    total_anchors = 2 * len(drifts)
    max_bridge = max((int(d.get("token_distance_bridged") or 0) for d in drifts), default=0)
    return {
        "ticker": doc.get("ticker", ""),
        "company": doc.get("company", ""),
        "cik": doc.get("cik", ""),
        "filings_packed_count": len(doc.get("filings_packed") or []),
        "drift_count": len(drifts),
        "verified_anchors": f"{verified_anchors}/{total_anchors}",
        "max_token_distance_bridged": max_bridge,
        "telemetry_cold": doc.get("telemetry_cold") or {},
        "telemetry_warm": doc.get("telemetry_warm") or {},
        "snap_probabilities": doc.get("snap_probabilities") or {},
        "headlines": [d.get("headline", "") for d in drifts],
    }


def _print_human_report(
    payload: dict[str, Any],
    *,
    out: Any = None,
) -> None:
    stream = out if out is not None else sys.stdout
    print("=" * 78, file=stream)
    print(f"StoryDrift Forensic Auditor Demo ({SAVANT_MODEL} + {SNAP_MODEL})", file=stream)
    print("=" * 78, file=stream)

    if "offline_check" in payload:
        chk = payload["offline_check"]
        print("\n[1] Offline Deterministic Pipeline & Invariance Check", file=stream)
        print(f"  prompt_cache_key      : {chk['prompt_cache_key']}", file=stream)
        print(f"  3-msg prefix identical: {chk['prefix_byte_identical']} (sha256={chk['prefix_sha256'][:16]}...)", file=stream)
        print(f"  iXBRL table verify    : {chk['table_quote_verified']}", file=stream)
        for d in chk["verified_drifts"]:
            e_ok = d["earlier_anchor"]["verified_in_raw"]
            l_ok = d["later_anchor"]["verified_in_raw"]
            print(
                f"  {d['id']} [{d['drift_type']}] bridge={d['token_distance_bridged']} tok "
                f"(earlier={e_ok}, later={l_ok}): {d['headline']}",
                file=stream,
            )
        econ = chk["simulated_2_8m_token_economics"]
        cold = econ["cold_pass"]
        warm = econ["warm_pass"]
        print(
            f"  2.8M-tok economics    : cold=${cold['subq_cost_usd']:.4f} | "
            f"warm=${warm['subq_cost_usd']:.4f} ({warm['cache_hit_pct']}% hit) | "
            f"dense_baseline=${cold['dense_frontier_cost_usd']:.2f}",
            file=stream,
        )

    cached = payload.get("cached_audits") or []
    if cached:
        print(f"\n[2] Cached SEC Forensic Audits ({len(cached)} ticker(s))", file=stream)
        for item in cached:
            warm = item.get("telemetry_warm") or {}
            hit_str = f", warm_hit={warm.get('cache_hit_pct')}%" if warm.get("cache_hit_pct") is not None else ""
            print(
                f"  - {item['ticker']} ({item['company']}): "
                f"{item['filings_packed_count']} filings, {item['drift_count']} drifts "
                f"(anchors={item['verified_anchors']}, max_bridge={item['max_token_distance_bridged']:,} tok{hit_str})",
                file=stream,
            )
            for hl in item.get("headlines", [])[:3]:
                print(f"      * {hl}", file=stream)

    if "live_audit" in payload:
        la = payload["live_audit"]
        print(f"\n[3] Live Audit Completed: {la['ticker']} ({la['company']})", file=stream)
        print(f"  drifts={la['drift_count']} | anchors={la['verified_anchors']} | max_bridge={la['max_token_distance_bridged']:,} tok", file=stream)

    if "live_interrogation" in payload:
        iq = payload["live_interrogation"]
        tel = iq.get("telemetry") or {}
        print(f"\n[4] Warm Prefix-Cached Interrogation ({iq['ticker']})", file=stream)
        print(f"  Q: {iq['question']}", file=stream)
        print(
            f"  Cache Hit: {tel.get('cache_hit_pct', 0)}% | TTFT: {tel.get('ttft_ms', 0)} ms | "
            f"Cost: ${tel.get('subq_cost_usd', 0):.6f} | Verified Citations: {len(iq.get('verified_citations') or [])}",
            file=stream,
        )
        print(f"  A: {iq['answer']}", file=stream)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli_demo.py",
        description="StoryDrift forensic narrative drift demo (offline verification, cached audits, or live SubQ audit).",
    )
    parser.add_argument("--ticker", help="Optional US SEC ticker to inspect or run live (e.g. SMCI, BA, INTC)")
    parser.add_argument("--live", action="store_true", help="Run live SEC EDGAR + SubQ Savant 1.4 / Snap 1.3 audit")
    parser.add_argument("--question", help="Follow-up question for warm prefix-cached interrogation (requires --ticker)")
    parser.add_argument(
        "--effort",
        choices=VALID_REASONING_EFFORTS,
        default="high",
        help="Savant 1.4 reasoning_effort for live audit (default: high)",
    )
    parser.add_argument("--max-10k", type=int, default=5, help="Max annual 10-Ks to pack in live mode (default: 5)")
    parser.add_argument("--offline", action="store_true", help="Force zero-network offline pipeline self-check")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Path to StoryDrift data directory")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    return parser


def main(argv: list[str] | None = None, *, stdout: io.TextIOBase | None = None) -> int:
    out = stdout if stdout is not None else sys.stdout
    parser = build_parser()
    args = parser.parse_args(argv)

    result_payload: dict[str, Any] = {"ok": True}

    try:
        result_payload["offline_check"] = run_offline_self_check()

        audits_bundle = load_audits_payload(args.data_dir)
        docs = audits_bundle.get("audits") or []
        if args.ticker and not args.live:
            t_up = args.ticker.strip().upper()
            doc = (audits_bundle.get("by_ticker") or {}).get(t_up)
            docs = [doc] if doc is not None else []
        result_payload["cached_audits"] = [_summarize_audit_doc(d) for d in docs]

        if args.live and not args.offline:
            if not args.ticker:
                raise ValueError("--live requires --ticker <TICKER>.")
            audit_doc = audit_ticker(
                args.ticker,
                max_10k=args.max_10k,
                reasoning_effort=args.effort,
                include_warm_pass=True,
                save_output=True,
                audits_dir=args.data_dir / "audits",
            )
            result_payload["live_audit"] = _summarize_audit_doc(audit_doc)

            if args.question:
                ans = interrogate_cached(
                    args.ticker,
                    args.question,
                    reasoning_effort="low",
                    max_10k=args.max_10k,
                )
                result_payload["live_interrogation"] = {
                    "ticker": ans["ticker"],
                    "question": ans["question"],
                    "answer": ans["answer"],
                    "verified_citations": ans["verified_citations"],
                    "telemetry": ans["telemetry"],
                    "prompt_cache_key": ans["prompt_cache_key"],
                }

        if args.json:
            print(json.dumps(result_payload, indent=2), file=out)
        else:
            _print_human_report(result_payload, out=out)
        return 0

    except Exception as exc:
        err_msg = _sanitize_message(f"{type(exc).__name__}: {exc}")
        if args.json:
            print(json.dumps({"ok": False, "error": err_msg}, indent=2), file=out)
        else:
            print(f"ERROR: {err_msg}", file=out)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
