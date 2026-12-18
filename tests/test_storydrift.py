"""Comprehensive unit tests for StoryDrift (EDGAR stripping, quote & token math, cache invariance, HTTP server)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from storydrift.edgar import (  # noqa: E402
    CHARS_PER_TOKEN,
    FilingCandidate,
    QuoteVerification,
    compute_prompt_cache_key,
    pack_filings_corpus,
    select_target_filings,
    strip_html_ixbrl,
    verify_quote,
)
from storydrift.engine import (  # noqa: E402
    PINNED_ASSISTANT_ACK,
    PINNED_SYSTEM_PROMPT,
    SAVANT_MAX_TOKENS,
    SAVANT_MODEL,
    SNAP_MODEL,
    _build_cold_audit_prompt,
    _extract_json_payload,
    _normalize_and_verify_drifts,
    _verify_anchor,
    build_pinned_prefix_messages,
    compute_telemetry,
    interrogate_cached,
    stream_savant,
    triage_snap,
)
from storydrift.server import (  # noqa: E402
    _sanitize_message,
    create_server,
    load_audits_payload,
)


class TestEdgarHtmlStripping(unittest.TestCase):
    """Tests for SEC EDGAR HTML, iXBRL, SGML extraction, and filing selection."""

    def test_empty_and_plain_text_fast_path(self) -> None:
        self.assertEqual(strip_html_ixbrl(""), "")

        raw_plain = (
            "ITEM 1A.\xa0\xa0RISK\u200b FACTORS\n\n\n\n"
            "Supply\xadchain concentration &amp; wafer capacity\u3000constraints   remain elevated.\n"
        )
        cleaned = strip_html_ixbrl(raw_plain)
        self.assertEqual(
            cleaned,
            "ITEM 1A. RISK FACTORS\n\nSupplychain concentration & wafer capacity constraints remain elevated.",
        )

    def test_strips_ixbrl_metadata_scripts_styles_and_preserves_inline_facts_and_tables(self) -> None:
        raw_ixbrl = """<!DOCTYPE html>
<html xmlns:ix="http://www.xbrl.org/2013/inlineXBRL" xmlns:xbrli="http://www.xbrl.org/2003/instance">
<head>
  <title>Form 10-K</title>
  <style type="text/css">.hide { display: none; } body { font-family: serif; }</style>
  <script>console.log("ignore_script_token");</script>
</head>
<body>
  <!-- Confidential HTML comment that must be stripped -->
  <ix:header>
    <ix:hidden>
      <ix:nonNumeric name="dei:EntityCentralIndexKey">0001375365</ix:nonNumeric>
      <ix:nonFraction name="us-gaap:HiddenMetric">999999999</ix:nonFraction>
    </ix:hidden>
    <ix:resources>
      <xbrli:context id="c_fy24"><xbrli:entity>HIDDEN_CONTEXT_ENTITY</xbrli:entity></xbrli:context>
      <xbrli:unit id="usd">iso4217:USD</xbrli:unit>
    </ix:resources>
  </ix:header>
  <div>
    <h2>Item 7. Management&#8217;s Discussion and Analysis</h2>
    <p>Total server rack revenue increased to <ix:nonFraction name="us-gaap:Revenues" contextRef="c_fy24">$14,942.8</ix:nonFraction> million in fiscal <ix:nonNumeric name="dei:DocumentFiscalYearFocus">2024</ix:nonNumeric>.</p>
    <table>
      <tr><th>Segment</th><th>FY2023</th><th>FY2024</th></tr>
      <tr><td></td><td></td><td></td></tr>
      <tr><td>Enterprise &amp; Cloud</td><td>$7,120.5</td><td>$14,942.8</td></tr>
    </table>
  </div>
  <svg><text>SVG_NOISE_TOKEN</text></svg>
</body>
</html>"""

        cleaned = strip_html_ixbrl(raw_ixbrl)

        # Hidden XBRL headers, scripts, styles, comments, and SVGs must never leak
        for forbidden in (
            "ignore_script_token",
            "Confidential HTML comment",
            "0001375365",
            "999999999",
            "HIDDEN_CONTEXT_ENTITY",
            "iso4217:USD",
            "SVG_NOISE_TOKEN",
            "<ix:",
            "<table",
        ):
            self.assertNotIn(forbidden, cleaned)

        # Visible narrative, unescaped entities, inline iXBRL facts, and table cells must survive cleanly
        self.assertIn("Item 7. Management\u2019s Discussion and Analysis", cleaned)
        self.assertIn("Total server rack revenue increased to $14,942.8 million in fiscal 2024.", cleaned)
        self.assertIn("Segment | FY2023 | FY2024", cleaned)
        self.assertIn("Enterprise & Cloud | $7,120.5 | $14,942.8", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_extracts_primary_10k_from_multi_document_sgml_submission(self) -> None:
        sgml_bundle = """<SEC-DOCUMENT>0001193125-24-012345.txt : 20240228
<DOCUMENT>
<TYPE>GRAPHIC
<SEQUENCE>1
<FILENAME>logo.jpg
<TEXT>
BINARY_GRAPHIC_PAYLOAD_DO_NOT_PICK
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-101.INS
<SEQUENCE>2
<FILENAME>xbrl_instance.xml
<TEXT>
<xbrl>RAW_XBRL_INSTANCE_NOISE</xbrl>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>10-K
<SEQUENCE>3
<FILENAME>primary_10k.htm
<TEXT>
<html><body><h1>Item 9A. Controls and Procedures</h1><p>We identified a material weakness in revenue cutoff controls.</p></body></html>
</TEXT>
</DOCUMENT>
</SEC-DOCUMENT>"""

        cleaned = strip_html_ixbrl(sgml_bundle)
        self.assertNotIn("BINARY_GRAPHIC_PAYLOAD_DO_NOT_PICK", cleaned)
        self.assertNotIn("RAW_XBRL_INSTANCE_NOISE", cleaned)
        self.assertIn("Item 9A. Controls and Procedures", cleaned)
        self.assertIn("We identified a material weakness in revenue cutoff controls.", cleaned)

    def test_select_target_filings_deduplicates_filters_item4_8ks_and_sorts_chronologically(self) -> None:
        candidates = [
            FilingCandidate("10-K", "2024-08-29", "0001-24-000010", "a24.htm", []),
            FilingCandidate("10-K", "2024-08-29", "0001-24-000010", "a24.htm", []),  # duplicate accession
            FilingCandidate("10-K", "2023-08-28", "0001-23-000009", "a23.htm", []),
            FilingCandidate("10-K", "2022-08-29", "0001-22-000008", "a22.htm", []),
            FilingCandidate("10-K/A", "2021-10-15", "0001-21-000007", "a21a.htm", []),
            FilingCandidate("8-K", "2024-10-30", "0001-24-000099", "ey_resign.htm", ["4.01", "9.01"]),
            FilingCandidate("8-K", "2024-05-12", "0001-24-000050", "earnings.htm", ["2.02", "9.01"]),  # non-Item 4
            FilingCandidate("8-K", "2018-04-01", "0001-18-000002", "old_402.htm", ["4.02"]),  # before cutoff
        ]
        selected = select_target_filings(candidates, max_10k=4, max_item4_8k=6)
        accessions = [c.accession for c in selected]
        self.assertEqual(
            accessions,
            [
                "0001-21-000007",
                "0001-22-000008",
                "0001-23-000009",
                "0001-24-000010",
                "0001-24-000099",
            ],
        )


class TestQuoteVerificationAndTokenDistance(unittest.TestCase):
    """Tests for verbatim quote verification, normalization, CONFIRMED_OMITTED, and token-distance math."""

    def test_empty_quote_and_empty_filing_edge_cases(self) -> None:
        empty_q = verify_quote("Some filing text", "   ")
        self.assertIsInstance(empty_q, QuoteVerification)
        self.assertFalse(bool(empty_q))
        self.assertFalse(empty_q["verified"])
        self.assertEqual(empty_q["status"], "empty_quote")
        self.assertIsNone(empty_q["tok_offset"])

        empty_f = verify_quote("", "Valid quote string")
        self.assertFalse(bool(empty_f))
        self.assertEqual(empty_f["status"], "empty_filing")
        self.assertIsNone(empty_f["tok_offset"])

    def test_verbatim_quote_whitespace_unicode_table_pipes_and_exact_tok_offset(self) -> None:
        prefix_pad = "A" * 400  # 400 chars == 100 tokens
        filing_text = (
            prefix_pad
            + "\nNote 12 \u2014 Related-Party Transactions\n"
            + "During fiscal   2023,\nPurchases from Ablecom\xa0Technology   Inc. | $198.4 million | Net 60 days "
            + "represented\u2019s 14.2% of total cost of revenues.\n"
        )

        # Quote using straight ASCII quotes/dashes, single spaces, outer wrapping quotes, and omitting '|'
        query = (
            '"Note 12 - Related-Party Transactions During fiscal 2023, '
            'Purchases from Ablecom Technology Inc. $198.4 million Net 60 days represented\'s 14.2%"'
        )
        base_char_offset = 20_000  # 5,000 tokens
        res = verify_quote(filing_text, query, base_char_offset=base_char_offset)

        self.assertTrue(bool(res))
        self.assertTrue(res["verified"])
        self.assertTrue(res["verified_in_raw"])
        self.assertEqual(res["status"], "verified")

        expected_char_start = base_char_offset + 401  # 400 'A's + '\n'
        self.assertEqual(res["char_offset"], expected_char_start)
        self.assertEqual(res["tok_offset"], expected_char_start // CHARS_PER_TOKEN)

    def test_ellipsis_multi_segment_quote_and_paraphrase_rejection(self) -> None:
        surface = (
            "Item 1A. Risk Factors. Our gross margin depends heavily on liquid-cooled AI rack yields "
            + ("filler words in middle paragraph " * 30)
            + "and any prolonged delay in B200 GPU allocation could materially reduce quarterly operating cash flow."
        )

        ok_ellipsis = verify_quote(
            surface,
            "Our gross margin depends heavily on liquid-cooled AI rack yields ... "
            "prolonged delay in B200 GPU allocation could materially reduce quarterly operating cash flow.",
            base_char_offset=800,
        )
        self.assertTrue(ok_ellipsis["verified"])
        self.assertEqual(ok_ellipsis["tok_offset"], (800 + surface.index("Our gross margin")) // 4)

        # Out-of-order clauses must fail
        reversed_ellipsis = verify_quote(
            surface,
            "prolonged delay in B200 GPU allocation ... Our gross margin depends heavily on liquid-cooled",
        )
        self.assertFalse(reversed_ellipsis["verified"])
        self.assertEqual(reversed_ellipsis["status"], "not_found")

        # Span > 8,000 chars across ellipsis must fail to prevent accidental false-positive stitching
        huge_surface = (
            "alpha beta gamma delta epsilon "
            + ("x" * 9000)
            + " zeta eta theta iota kappa"
        )
        too_far = verify_quote(huge_surface, "alpha beta gamma delta ... zeta eta theta iota")
        self.assertFalse(too_far["verified"])

        # Paraphrased quote (even by one word) must fail
        paraphrased = verify_quote(
            surface,
            "Our net margin depends heavily on liquid-cooled AI rack yields",
        )
        self.assertFalse(paraphrased["verified"])
        self.assertEqual(paraphrased["status"], "not_found")
        self.assertIsNone(paraphrased["tok_offset"])

    def test_verify_quote_raw_html_fallback_and_confirmed_omitted(self) -> None:
        raw_html = (
            "<html><body><p>We received a voluntary document request from the "
            "<ix:nonNumeric name='dei:Gov'>Department of Justice</ix:nonNumeric> in August 2024.</p></body></html>"
        )
        vq_html = verify_quote(
            raw_html,
            "We received a voluntary document request from the Department of Justice in August 2024.",
            base_char_offset=1200,
        )
        self.assertTrue(vq_html["verified"])
        self.assertIsNotNone(vq_html["tok_offset"])

        vq_omit = verify_quote(raw_html, "CONFIRMED_OMITTED", base_char_offset=40_000)
        self.assertTrue(vq_omit["verified"])
        self.assertEqual(vq_omit["status"], "confirmed_omitted")
        self.assertEqual(vq_omit["tok_offset"], 10_000)

    def test_cross_year_token_distance_math_and_silent_deletion_verification(self) -> None:
        fy21_quote = (
            "Two related-party enclosure suppliers controlled by immediate family members of our Chief "
            "Executive Officer accounted for 18.6% of total component purchases."
        )
        fy21_text = (
            "ITEM 1A. RISK FACTORS\n"
            + ("Background operational narrative padding. " * 250)
            + "\nNote 14. Related Parties\n"
            + fy21_quote
            + "\n"
            + ("Subsequent footnote disclosures and tables. " * 12_000)
        )
        fy24_quote = (
            "Management concluded that our disclosure controls and procedures were not effective as of "
            "June 30, 2024 due to material weaknesses in related-party identification."
        )
        fy24_text = (
            "ITEM 1A. RISK FACTORS\n"
            + ("Updated multi-year risk factor prose without supplier clause. " * 14_000)
            + "\nItem 9A. Controls and Procedures\n"
            + fy24_quote
            + "\nNote 14. Commitments and Contingencies\n"
            + "Standard third-party purchase obligations totaled $510.2 million.\n"
        )

        c21 = FilingCandidate("10-K", "2021-08-27", "0001375365-21-000011", "fy21.htm", [])
        c24 = FilingCandidate("10-K", "2024-08-29", "0001375365-24-000058", "fy24.htm", [])

        bundle = pack_filings_corpus(
            ticker="SMCI",
            company="Super Micro Computer, Inc.",
            cik="0001375365",
            filing_entries=[
                (c21, fy21_text, Path("fy21.htm"), Path("fy21.txt")),
                (c24, fy24_text, Path("fy24.htm"), Path("fy24.txt")),
            ],
        )

        # Verify [FILING ...] markers and tok_offset monotonic progression
        self.assertEqual(len(bundle["filings_packed"]), 2)
        f0, f1 = bundle["filings_packed"]
        self.assertIn(f"[FILING 10-K | date=2021-08-27 | tok_offset={f0['tok_offset']}]", bundle["corpus_text"])
        self.assertIn(f"[FILING 10-K | date=2024-08-29 | tok_offset={f1['tok_offset']}]", bundle["corpus_text"])
        self.assertGreater(f1["tok_offset"], f0["tok_offset"] + 100_000)

        raw_drifts = [
            {
                "headline": "Escalation from related-party dependency to Item 9A material weakness",
                "drift_type": "risk_escalation",
                "severity": "critical",
                "earlier_anchor": {
                    "filing": "10-K (2021-08-27)",
                    "section": "Note 14. Related Parties",
                    "verbatim_quote": fy21_quote,
                },
                "later_anchor": {
                    "filing": "10-K (2024-08-29)",
                    "section": "Item 9A. Controls and Procedures",
                    "verbatim_quote": fy24_quote,
                },
                "forensic_impact": "Bridges 2021 related-party supplier concentration to 2024 Item 9A control failure.",
            },
            {
                "headline": "Silent deletion of 18.6% CEO-family supplier concentration in Note 14",
                "drift_type": "silent_deletion",
                "severity": "high",
                "earlier_anchor": {
                    "filing": "10-K (2021-08-27)",
                    "section": "Note 14. Related Parties",
                    "verbatim_quote": fy21_quote,
                },
                "later_anchor": {
                    "filing": "10-K (2024-08-29)",
                    "section": "Note 14. Commitments and Contingencies",
                    "verbatim_quote": "CONFIRMED_OMITTED",
                },
                "forensic_impact": "Removed concentration percentage from Note 14.",
            },
        ]

        verified = _normalize_and_verify_drifts(raw_drifts, bundle)
        self.assertEqual(len(verified), 2)

        d1 = verified[0]
        self.assertTrue(d1["earlier_anchor"]["verified_in_raw"])
        self.assertTrue(d1["later_anchor"]["verified_in_raw"])

        # Exact char_offset // 4 alignment inside the full packed corpus
        expected_earlier_tok = bundle["corpus_text"].index(fy21_quote) // CHARS_PER_TOKEN
        expected_later_tok = bundle["corpus_text"].index(fy24_quote) // CHARS_PER_TOKEN
        self.assertEqual(d1["earlier_anchor"]["tok_offset"], expected_earlier_tok)
        self.assertEqual(d1["later_anchor"]["tok_offset"], expected_later_tok)
        self.assertEqual(
            d1["token_distance_bridged"],
            abs(expected_later_tok - expected_earlier_tok),
        )
        self.assertGreater(d1["token_distance_bridged"], 250_000)

        # Silent deletion drift: verified_in_raw is True because fy21_quote is absent in fy24_text
        d2 = verified[1]
        self.assertTrue(d2["earlier_anchor"]["verified_in_raw"])
        self.assertTrue(d2["later_anchor"]["verified_in_raw"])
        expected_note14_24_tok = (
            bundle["corpus_text"].index("Note 14. Commitments and Contingencies") // CHARS_PER_TOKEN
        )
        self.assertEqual(d2["later_anchor"]["tok_offset"], expected_note14_24_tok)
        self.assertEqual(
            d2["token_distance_bridged"],
            abs(expected_note14_24_tok - expected_earlier_tok),
        )

        # False silent deletion guard: if the "deleted" quote STILL exists in the later filing, verified_in_raw=False
        false_omission = _verify_anchor(
            {
                "filing": "10-K (2024-08-29)",
                "section": "Item 9A. Controls and Procedures",
                "verbatim_quote": "CONFIRMED_OMITTED",
            },
            bundle,
            earlier_quote_for_omission=fy24_quote,
        )
        self.assertFalse(false_omission["verified_in_raw"])

    def test_pack_filings_corpus_budget_preserves_newest_filings_and_telemetry_math(self) -> None:
        with self.assertRaises(ValueError):
            pack_filings_corpus(ticker="X", company="X", cik="1", filing_entries=[], max_chars=1024)

        old_cand = FilingCandidate("10-K", "2020-02-20", "0001-20-000001", "f20.htm", [])
        new_cand = FilingCandidate("10-K", "2024-02-20", "0001-24-000005", "f24.htm", [])
        old_txt = "OLD_MARKER_START " + ("x" * 90_000) + " OLD_MARKER_TAIL"
        new_txt = "NEW_FILING_MUST_STAY_INTACT " + ("y" * 30_000) + " NEW_FILING_END"

        packed = pack_filings_corpus(
            ticker="TEST",
            company="Test Co",
            cik="0000012345",
            filing_entries=[
                (old_cand, old_txt, Path("20.htm"), Path("20.txt")),
                (new_cand, new_txt, Path("24.htm"), Path("24.txt")),
            ],
            max_chars=85_000,
        )
        self.assertLessEqual(packed["total_chars"], 85_000)
        self.assertIn("NEW_FILING_MUST_STAY_INTACT", packed["corpus_text"])
        self.assertIn("NEW_FILING_END", packed["corpus_text"])
        self.assertNotIn("OLD_MARKER_TAIL", packed["corpus_text"])

        # Verify cost & cache hit telemetry math ($0.10/M uncached, $0.01/M cached, $0.50/M output, $2.00/M dense)
        tel = compute_telemetry(
            prompt_tokens=3_000_000,
            cached_tokens=2_997_000,
            completion_tokens=2_000,
            reasoning_tokens=800,
            ttft_ms=19_800,
            total_ms=25_400,
        )
        self.assertEqual(tel["uncached_tokens"], 3_000)
        self.assertEqual(tel["cache_hit_pct"], 99.9)
        # 3,000 * $0.10/M ($0.0003) + 2,997,000 * $0.01/M ($0.02997) + 2,000 * $0.50/M ($0.001) = $0.03127
        self.assertAlmostEqual(tel["subq_cost_usd"], 0.03127, places=6)
        self.assertAlmostEqual(tel["dense_frontier_cost_usd"], 6.0, places=6)


class TestPromptCacheKeyAndSavantInvariants(unittest.TestCase):
    """Tests for byte-stable prompt_cache_key, 3-message pinned prefix invariance, and SubQ API rules."""

    def test_prompt_cache_key_determinism_normalization_and_mutation_sensitivity(self) -> None:
        corpus = "SEC EDGAR MULTI-YEAR FORENSIC CORPUS\n[FILING 10-K | date=2024-08-29 | tok_offset=31]\nBody"
        expected_digest = hashlib.sha256(corpus.encode("utf-8")).hexdigest()[:20]

        k1 = compute_prompt_cache_key("BRK.B", "0001067983", corpus)
        k2 = compute_prompt_cache_key("brk-b", "1067983", corpus)
        self.assertEqual(k1, f"storydrift-v1-brkb-1067983-{expected_digest}")
        self.assertEqual(k1, k2)

        # Single-byte change in corpus must produce a distinct cache key
        k_mutated = compute_prompt_cache_key("BRK.B", "0001067983", corpus + ".")
        self.assertNotEqual(k1, k_mutated)

    def test_byte_identical_pinned_prefix_across_cold_warm_and_interrogation_queries(self) -> None:
        c22 = FilingCandidate("10-K", "2022-08-29", "0001-22-000001", "a.htm", [])
        c23 = FilingCandidate("10-K", "2023-08-29", "0001-23-000002", "b.htm", [])
        c24 = FilingCandidate("8-K", "2024-10-30", "0001-24-000003", "c.htm", ["4.01"])

        entries = [
            (c22, "FY22 Note 14 disclosure text.", Path("a.htm"), Path("a.txt")),
            (c23, "FY23 Note 14 disclosure text.", Path("b.htm"), Path("b.txt")),
            (c24, "Item 4.01 Change in Registrant's Certifying Accountant.", Path("c.htm"), Path("c.txt")),
        ]
        bundle_1 = pack_filings_corpus(ticker="SMCI", company="Super Micro Computer, Inc.", cik="0001375365", filing_entries=entries)
        bundle_2 = pack_filings_corpus(ticker="SMCI", company="Super Micro Computer, Inc.", cik="0001375365", filing_entries=entries)

        self.assertEqual(bundle_1["corpus_text"].encode("utf-8"), bundle_2["corpus_text"].encode("utf-8"))
        self.assertEqual(bundle_1["prompt_cache_key"], bundle_2["prompt_cache_key"])

        prefix_cold = build_pinned_prefix_messages(bundle_1)
        prefix_warm = build_pinned_prefix_messages(bundle_2)

        self.assertEqual(len(prefix_cold), 3)
        self.assertEqual([m["role"] for m in prefix_cold], ["system", "user", "assistant"])
        self.assertEqual(prefix_cold[0]["content"], PINNED_SYSTEM_PROMPT)
        self.assertEqual(prefix_cold[1]["content"], bundle_1["corpus_text"])
        self.assertEqual(prefix_cold[2]["content"], PINNED_ASSISTANT_ACK)

        cold_msgs = prefix_cold + [{"role": "user", "content": _build_cold_audit_prompt(bundle_1)}]
        warm_msgs = prefix_warm + [{"role": "user", "content": "What triggered the Item 4.01 auditor resignation?"}]

        # First 3 messages must be 100% byte-identical; only the 4th user message varies
        cold_prefix_bytes = json.dumps(cold_msgs[:3], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        warm_prefix_bytes = json.dumps(warm_msgs[:3], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertEqual(cold_prefix_bytes, warm_prefix_bytes)
        self.assertEqual(len(cold_msgs), 4)
        self.assertEqual(len(warm_msgs), 4)
        self.assertNotEqual(cold_msgs[3]["content"], warm_msgs[3]["content"])

    def test_stream_savant_enforces_api_invariants_and_parses_sse(self) -> None:
        captured: dict[str, Any] = {}

        class _FakeStreamResponse:
            status_code = 200

            def __enter__(self) -> "_FakeStreamResponse":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def iter_lines(self) -> list[str]:
                return [
                    'data: {"choices":[{"delta":{"reasoning_content":"Checking Note 14..."}}]}',
                    'data: {"choices":[{"delta":{"content":"{\\"verified_drifts\\": []}"}}]}',
                    (
                        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
                        '"usage":{"prompt_tokens":2400000,"completion_tokens":512,'
                        '"prompt_tokens_details":{"cached_tokens":2398000},'
                        '"completion_tokens_details":{"reasoning_tokens":310}}}'
                    ),
                    "data: [DONE]",
                ]

        class _FakeClient:
            def __init__(self, *, timeout: Any = None, **kwargs: Any) -> None:
                captured["timeout"] = timeout

            def __enter__(self) -> "_FakeClient":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def stream(self, method: str, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _FakeStreamResponse:
                captured["method"] = method
                captured["url"] = url
                captured["headers"] = dict(headers)
                captured["json"] = dict(json)
                return _FakeStreamResponse()

        with mock.patch.dict(os.environ, {"SUBQ_API_KEY": "test-ephemeral-key"}, clear=False):
            with self.assertRaises(ValueError):
                stream_savant([{"role": "user", "content": "hi"}], reasoning_effort="none")

            deltas: list[tuple[str, str]] = []
            cache_key = "storydrift-v1-smci-1375365-0123456789abcdef0123"
            with mock.patch("storydrift.engine.httpx.Client", _FakeClient):
                out = stream_savant(
                    [{"role": "user", "content": "Audit corpus"}],
                    prompt_cache_key=cache_key,
                    reasoning_effort="high",
                    on_delta=lambda kind, piece: deltas.append((kind, piece)),
                    max_retries=0,
                )

        body = captured["json"]
        hdrs = captured["headers"]
        self.assertEqual(captured["method"], "POST")
        self.assertTrue(captured["url"].endswith("/chat/completions"))
        self.assertNotIn("temperature", body)
        self.assertEqual(body["model"], SAVANT_MODEL)
        self.assertEqual(body["max_tokens"], SAVANT_MAX_TOKENS)
        self.assertEqual(body["max_tokens"], 16384)
        self.assertEqual(body["reasoning_effort"], "high")
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(body["prompt_cache_key"], cache_key)
        self.assertEqual(hdrs["x-session-id"], cache_key)

        assert out is not None
        self.assertEqual(out["content"], '{"verified_drifts": []}')
        self.assertEqual(out["reasoning"], "Checking Note 14...")
        self.assertEqual(out["finish_reason"], "stop")
        self.assertEqual(out["telemetry"]["prompt_tokens"], 2_400_000)
        self.assertEqual(out["telemetry"]["cached_tokens"], 2_398_000)
        self.assertEqual(out["telemetry"]["reasoning_tokens"], 310)
        self.assertGreater(out["telemetry"]["cache_hit_pct"], 99.9)
        self.assertEqual(
            deltas,
            [("reasoning", "Checking Note 14..."), ("content", '{"verified_drifts": []}')],
        )

    def test_interrogate_cached_reuses_exact_prefix_and_extracts_verified_citations(self) -> None:
        fake_corpus = (
            "SEC EDGAR MULTI-YEAR FORENSIC CORPUS\n"
            "[FILING 10-K | date=2024-08-29 | tok_offset=12]\n"
            "Accession: 0001-24-000001\n"
            "Management identified material weaknesses in internal control over financial reporting as of June 30, 2024.\n"
        )
        fake_bundle = {
            "ticker": "SMCI",
            "company": "Super Micro Computer, Inc.",
            "cik": "0001375365",
            "prompt_cache_key": compute_prompt_cache_key("SMCI", "0001375365", fake_corpus),
            "corpus_text": fake_corpus,
            "total_chars": len(fake_corpus),
            "approx_tokens": len(fake_corpus) // 4,
            "filings_packed": [{"form": "10-K", "filing_date": "2024-08-29", "accession": "0001-24-000001", "tok_offset": 12, "chars": 120}],
            "filing_index": {},
        }
        seen_calls: list[tuple[list[dict[str, str]], str | None]] = []

        def _fake_stream(messages: list[dict[str, str]], *, prompt_cache_key: str | None = None, **kwargs: Any) -> dict[str, Any]:
            seen_calls.append((messages, prompt_cache_key))
            return {
                "content": (
                    'In Item 9A (2024-08-29), the filing states: '
                    '"Management identified material weaknesses in internal control over financial reporting as of June 30, 2024." '
                    'Ignore unverified paraphrase "This quote is synthetic and absent from the filing text completely."'
                ),
                "reasoning": "Cross-checked Item 9A.",
                "finish_reason": "stop",
                "model": SAVANT_MODEL,
                "telemetry": compute_telemetry(
                    prompt_tokens=2_000_000,
                    cached_tokens=1_999_500,
                    completion_tokens=180,
                    reasoning_tokens=60,
                    ttft_ms=18_500,
                    total_ms=21_000,
                ),
            }

        with mock.patch("storydrift.engine.fetch_and_pack_ticker", return_value=fake_bundle):
            with mock.patch("storydrift.engine.stream_savant", side_effect=_fake_stream):
                ans1 = interrogate_cached("SMCI", "What did Item 9A conclude?")
                ans2 = interrogate_cached("SMCI", "Were any control weaknesses remediated?")

        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0][1], fake_bundle["prompt_cache_key"])
        self.assertEqual(seen_calls[1][1], fake_bundle["prompt_cache_key"])
        self.assertEqual(seen_calls[0][0][:3], seen_calls[1][0][:3])
        self.assertNotEqual(seen_calls[0][0][3]["content"], seen_calls[1][0][3]["content"])

        self.assertEqual(len(ans1["verified_citations"]), 1)
        self.assertTrue(ans1["verified_citations"][0]["verified_in_raw"])
        self.assertIn("Management identified material weaknesses", ans1["verified_citations"][0]["quote"])

    def test_triage_snap_systemone_payload_and_probability_clamping(self) -> None:
        captured_snap: dict[str, Any] = {}

        class _FakeSnapResp:
            status_code = 200
            text = ""

            @staticmethod
            def json() -> dict[str, Any]:
                return {
                    "answers": {
                        "q_risk": {"noul": 0.91344},
                        "q_high_clamp": {"noul": 1.25},
                        "q_low_clamp": {"noul": -0.1},
                    }
                }

        class _FakeSnapClient:
            def __init__(self, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> "_FakeSnapClient":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _FakeSnapResp:
                captured_snap["url"] = url
                captured_snap["json"] = json
                return _FakeSnapResp()

        with mock.patch.dict(os.environ, {"SUBQ_API_KEY": "test-ephemeral-key"}, clear=False):
            with mock.patch("storydrift.engine.httpx.Client", _FakeSnapClient):
                probs = triage_snap(
                    {"ticker": "SMCI"},
                    {
                        "q_risk": "Is there auditor turnover?",
                        "q_high_clamp": {"type": "noul", "instructions": "High clamp test?"},
                        "q_low_clamp": "Low clamp test?",
                    },
                    max_retries=0,
                )

        self.assertTrue(captured_snap["url"].endswith("/systemone"))
        self.assertEqual(captured_snap["json"]["model"], SNAP_MODEL)
        self.assertEqual(
            captured_snap["json"]["questions"]["q_risk"],
            {"type": "noul", "instructions": "Is there auditor turnover?"},
        )
        self.assertEqual(probs, {"q_risk": 0.9134, "q_high_clamp": 1.0, "q_low_clamp": 0.0})

    def test_stream_savant_retries_transient_503_with_linear_backoff_and_json_extractor(self) -> None:
        attempts = {"count": 0}
        sleeps: list[float] = []

        class _FlakyStreamResp:
            def __init__(self, status_code: int) -> None:
                self.status_code = status_code

            def __enter__(self) -> "_FlakyStreamResp":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            @staticmethod
            def read() -> bytes:
                return b"upstream overloaded"

            @staticmethod
            def iter_lines() -> list[str]:
                return [
                    'data: {"choices":[{"delta":{"content":"```json\\n{\\"verified_drifts\\": [{\\"id\\": \\"DRIFT-1\\"}]}\\n```"},"finish_reason":"stop"}]}',
                    "data: [DONE]",
                ]

        class _FlakyClient:
            def __init__(self, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> "_FlakyClient":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def stream(self, *args: Any, **kwargs: Any) -> _FlakyStreamResp:
                attempts["count"] += 1
                if attempts["count"] == 1:
                    return _FlakyStreamResp(503)
                return _FlakyStreamResp(200)

        with mock.patch.dict(os.environ, {"SUBQ_API_KEY": "test-ephemeral-key"}, clear=False):
            with mock.patch("storydrift.engine.httpx.Client", _FlakyClient):
                with mock.patch("storydrift.engine.time.sleep", side_effect=lambda s: sleeps.append(s)):
                    resp = stream_savant([{"role": "user", "content": "retry check"}], max_retries=2)

        self.assertEqual(attempts["count"], 2)
        self.assertEqual(sleeps, [15])
        parsed = _extract_json_payload(resp["content"])
        self.assertEqual(parsed["verified_drifts"][0]["id"], "DRIFT-1")
        self.assertEqual(
            _extract_json_payload('[{"id": "DRIFT-1"}, {"id": "DRIFT-2"}]'),
            {"verified_drifts": [{"id": "DRIFT-1"}, {"id": "DRIFT-2"}]},
        )


class TestHttpServerEndpoints(unittest.TestCase):
    """Live socket tests for StoryDrift ThreadingHTTPServer (/api/audits, /api/health, POST APIs, safety)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / "data"
        self.audits_dir = self.data_dir / "audits"
        self.static_dir = self.root / "static"
        self.assets_dir = self.root / "assets"
        self.audits_dir.mkdir(parents=True, exist_ok=True)
        self.static_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)

        (self.static_dir / "index.html").write_text("<html><body>StoryDrift UI Test</body></html>", encoding="utf-8")

        self.server = create_server(
            "127.0.0.1",
            0,
            data_dir=self.data_dir,
            static_dir=self.static_dir,
            assets_dir=self.assets_dir,
        )
        host, port = self.server.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self._tmp.cleanup()

    def test_get_audits_empty_then_populated_with_showcase_ordering_and_single_ticker_lookup(self) -> None:
        with httpx.Client(base_url=self.base_url, timeout=5.0) as client:
            # 1. Health endpoint
            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            h_json = r_health.json()
            self.assertTrue(h_json["ok"])
            self.assertEqual(h_json["service"], "storydrift")
            self.assertEqual(h_json["models"], {"savant": SAVANT_MODEL, "snap": SNAP_MODEL})

            # 2. Empty /api/audits
            r_empty = client.get("/api/audits")
            self.assertEqual(r_empty.status_code, 200)
            self.assertEqual(r_empty.headers.get("Access-Control-Allow-Origin"), "*")
            self.assertEqual(r_empty.headers.get("Cache-Control"), "no-store")
            self.assertEqual(r_empty.json()["count"], 0)
            self.assertEqual(r_empty.json()["audits"], [])

            # 3. Populate two schema-compliant audits + verified_showcase.json ordering BA before SMCI
            smci_doc = {
                "ticker": "SMCI",
                "company": "Super Micro Computer, Inc.",
                "cik": "0001375365",
                "filings_packed": [{"form": "10-K", "filing_date": "2024-08-29", "accession": "0001-24-000058", "tok_offset": 0, "chars": 500000}],
                "telemetry_cold": {"prompt_tokens": 2800000, "cached_tokens": 0, "ttft_ms": 51000, "total_ms": 64000, "subq_cost_usd": 0.281},
                "telemetry_warm": {"prompt_tokens": 2800200, "cached_tokens": 2800000, "cache_hit_pct": 99.99, "ttft_ms": 19200, "total_ms": 23000, "subq_cost_usd": 0.0284},
                "snap_probabilities": {"internal_control_or_auditor_distress": 0.97},
                "verified_drifts": [
                    {
                        "id": "DRIFT-1",
                        "headline": "Auditor resignation following Item 9A internal control weaknesses",
                        "drift_type": "accounting_policy_shift",
                        "severity": "critical",
                        "token_distance_bridged": 2150000,
                        "earlier_anchor": {"filing": "FY2022 10-K", "section": "Note 14", "tok_offset": 410000, "verbatim_quote": "Quote A", "verified_in_raw": True},
                        "later_anchor": {"filing": "FY2024 10-K", "section": "Item 9A", "tok_offset": 2560000, "verbatim_quote": "Quote B", "verified_in_raw": True},
                        "forensic_impact": "Cross-year control deterioration.",
                    }
                ],
            }
            ba_doc = {
                "ticker": "BA",
                "company": "The Boeing Company",
                "cik": "0000012927",
                "filings_packed": [{"form": "10-K", "filing_date": "2024-01-31", "accession": "0001-24-000012", "tok_offset": 0, "chars": 480000}],
                "telemetry_cold": {},
                "telemetry_warm": {},
                "snap_probabilities": {"material_forensic_drift_overall": 0.94},
                "verified_drifts": [],
            }
            (self.audits_dir / "SMCI.json").write_text(json.dumps(smci_doc), encoding="utf-8")
            (self.audits_dir / "BA.json").write_text(json.dumps(ba_doc), encoding="utf-8")
            (self.data_dir / "verified_showcase.json").write_text(
                json.dumps({"tickers": ["BA", "SMCI"]}),
                encoding="utf-8",
            )

            r_list = client.get("/api/audits")
            self.assertEqual(r_list.status_code, 200)
            payload = r_list.json()
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["count"], 2)
            self.assertEqual([a["ticker"] for a in payload["audits"]], ["BA", "SMCI"])
            self.assertIn("SMCI", payload["by_ticker"])
            self.assertEqual(
                payload["by_ticker"]["SMCI"]["verified_drifts"][0]["token_distance_bridged"],
                2150000,
            )

            # Trailing slash /api/audits/ also returns the full collection
            r_list_slash = client.get("/api/audits/")
            self.assertEqual(r_list_slash.status_code, 200)
            self.assertEqual(r_list_slash.json()["count"], 2)

            # Case-insensitive single-ticker endpoint /api/audits/smci
            r_smci = client.get("/api/audits/smci")
            self.assertEqual(r_smci.status_code, 200)
            smci_resp = r_smci.json()
            self.assertTrue(smci_resp["ok"])
            self.assertEqual(smci_resp["ticker"], "SMCI")
            self.assertEqual(smci_resp["audit"]["cik"], "0001375365")

            # Missing ticker returns 404
            r_missing = client.get("/api/audits/ZZZZ")
            self.assertEqual(r_missing.status_code, 404)
            self.assertFalse(r_missing.json()["ok"])

            # OPTIONS preflight returns 204
            r_opt = client.options("/api/audits")
            self.assertEqual(r_opt.status_code, 204)
            self.assertIn("POST", r_opt.headers.get("Access-Control-Allow-Methods", ""))

    def test_post_endpoints_validation_mocked_execution_sse_and_static_security(self) -> None:
        with httpx.Client(base_url=self.base_url, timeout=5.0) as client:
            # Static index & path traversal defense
            r_idx = client.get("/")
            self.assertEqual(r_idx.status_code, 200)
            self.assertIn("StoryDrift UI Test", r_idx.text)

            r_trav = client.get("/static/../../etc/passwd")
            self.assertEqual(r_trav.status_code, 404)

            # Validation errors on POST /api/audit_live and /api/interrogate
            r_bad_json = client.post(
                "/api/audit_live",
                content=b"{not-json",
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(r_bad_json.status_code, 400)

            r_bad_ticker = client.post("/api/audit_live", json={"ticker": "INVALID$$$"})
            self.assertEqual(r_bad_ticker.status_code, 400)

            r_empty_q = client.post("/api/interrogate", json={"ticker": "SMCI", "question": "   "})
            self.assertEqual(r_empty_q.status_code, 400)

            # Mocked POST /api/audit_live
            fake_audit = {
                "ticker": "INTC",
                "company": "Intel Corporation",
                "cik": "0000050863",
                "filings_packed": [],
                "telemetry_cold": {},
                "telemetry_warm": {},
                "snap_probabilities": {},
                "verified_drifts": [],
            }
            with mock.patch("storydrift.server.audit_ticker", return_value=fake_audit):
                r_live = client.post("/api/audit_live", json={"ticker": "intc", "reasoning_effort": "low"})
            self.assertEqual(r_live.status_code, 200)
            self.assertTrue(r_live.json()["ok"])
            self.assertEqual(r_live.json()["ticker"], "INTC")

            # Mocked POST /api/interrogate (JSON + SSE stream mode)
            def _fake_interrogate(*, ticker: str, question: str, reasoning_effort: str, on_delta: Any = None) -> dict[str, Any]:
                if on_delta is not None:
                    on_delta("reasoning", "Scanning foundry footnotes...")
                    on_delta("content", "Foundry depreciation life shifted.")
                return {
                    "ticker": ticker,
                    "company": "Intel Corporation",
                    "cik": "0000050863",
                    "question": question,
                    "answer": "Foundry depreciation life shifted.",
                    "reasoning": "Scanning foundry footnotes...",
                    "verified_citations": [],
                    "telemetry": {"cache_hit_pct": 99.95, "ttft_ms": 18200},
                    "prompt_cache_key": "storydrift-v1-intc-50863-abcdef0123456789abcd",
                }

            with mock.patch("storydrift.server.interrogate_cached", side_effect=_fake_interrogate):
                r_ask = client.post("/api/interrogate", json={"ticker": "INTC", "question": "Useful life changes?"})
                self.assertEqual(r_ask.status_code, 200)
                self.assertEqual(r_ask.json()["answer"], "Foundry depreciation life shifted.")

                r_sse = client.post(
                    "/api/interrogate",
                    json={"ticker": "INTC", "question": "Useful life changes?", "stream": True},
                )
                self.assertEqual(r_sse.status_code, 200)
                self.assertIn("text/event-stream", r_sse.headers.get("Content-Type", ""))
                self.assertIn('"type": "done"', r_sse.text)
                self.assertIn("data: [DONE]", r_sse.text)

    def test_sanitize_message_redacts_home_path_and_bearer_secrets(self) -> None:
        raw_err = f"Failed reading {Path.home()}/.hermes/.env with header Authorization: Bearer sk-secret-token-12345"
        sanitized = _sanitize_message(raw_err)
        self.assertNotIn(str(Path.home()), sanitized)
        self.assertNotIn("sk-secret-token-12345", sanitized)
        self.assertIn("~/.hermes/.env", sanitized)
        self.assertIn("Bearer [REDACTED]", sanitized)


class TestCliDemoScript(unittest.TestCase):
    """Verify scripts/cli_demo.py runs deterministically offline in both JSON and human modes."""

    def test_cli_demo_offline_json_and_text_modes(self) -> None:
        from scripts import cli_demo

        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            (data_dir / "audits").mkdir(parents=True, exist_ok=True)
            (data_dir / "audits" / "SMCI.json").write_text(
                json.dumps(
                    {
                        "ticker": "SMCI",
                        "company": "Super Micro Computer, Inc.",
                        "cik": "0001375365",
                        "filings_packed": [{"form": "10-K", "filing_date": "2024-08-29", "accession": "1", "tok_offset": 0, "chars": 100}],
                        "telemetry_warm": {"cache_hit_pct": 99.94},
                        "verified_drifts": [
                            {
                                "id": "DRIFT-1",
                                "headline": "Sample verified drift",
                                "token_distance_bridged": 1950000,
                                "earlier_anchor": {"verified_in_raw": True},
                                "later_anchor": {"verified_in_raw": True},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            buf_json = io.StringIO()
            rc_json = cli_demo.main(["--offline", "--data-dir", str(data_dir), "--json"], stdout=buf_json)
            self.assertEqual(rc_json, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertTrue(parsed["ok"])
            self.assertTrue(parsed["offline_check"]["prefix_byte_identical"])
            self.assertTrue(parsed["offline_check"]["table_quote_verified"])
            self.assertEqual(len(parsed["cached_audits"]), 1)
            self.assertEqual(parsed["cached_audits"][0]["ticker"], "SMCI")

            buf_txt = io.StringIO()
            rc_txt = cli_demo.main(["--offline", "--data-dir", str(data_dir)], stdout=buf_txt)
            self.assertEqual(rc_txt, 0)
            self.assertIn("StoryDrift Forensic Auditor Demo", buf_txt.getvalue())
            self.assertIn("SMCI (Super Micro Computer, Inc.)", buf_txt.getvalue())


if __name__ == "__main__":
    unittest.main()
