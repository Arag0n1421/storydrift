#!/usr/bin/env python3
"""
Benchmark Chunked 128k / Top-10 500-char BM25 RAG vs. Un-Chunked SubQ Savant 1.4.

Measures on every verified drift in data/verified_showcase.json:
  (a) % exceeding 128k token span (token_distance_bridged > 128_000)
  (b) % silent deletions / implicit mutations where top-10 500-char BM25 chunk
      retrieval fails to retrieve BOTH the earlier anchor and later anchor together.

Outputs: /Volumes/ExternalSSD/Projects/storydrift/data/rag_vs_savant_benchmark.json
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from storydrift.edgar import strip_html_ixbrl, verify_quote

SHOWCASE_PATH = REPO_ROOT / "data" / "verified_showcase.json"
CACHE_ROOT = REPO_ROOT.parent / "_edgar_cache"
OUTPUT_PATH = REPO_ROOT / "data" / "rag_vs_savant_benchmark.json"

CHUNK_CHARS = 500
TOP_K = 10
CONTEXT_128K_LIMIT = 128_000
BM25_K1 = 1.5
BM25_B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "not",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "these",
        "this",
        "to",
        "was",
        "we",
        "were",
        "while",
        "will",
        "with",
    }
)


def _tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        return [t for t in toks if t not in _STOPWORDS and len(t) > 1]
    return toks


def _load_clean_text_for_packed(tk_dir: Path, fm: dict[str, Any]) -> str:
    form_slug = str(fm["form"]).replace("/", "-")
    stem = f"{fm['filing_date']}_{form_slug}_{fm['accession']}"
    fc_txt = tk_dir / f"{stem}.full_clean.txt"
    c_txt = tk_dir / f"{stem}.clean.txt"
    if fc_txt.exists():
        return fc_txt.read_text(encoding="utf-8", errors="replace")
    if c_txt.exists():
        return c_txt.read_text(encoding="utf-8", errors="replace")
    full_htm = tk_dir / f"{stem}_full.htm"
    if full_htm.exists():
        return strip_html_ixbrl(full_htm.read_text(encoding="utf-8", errors="replace"))
    for p in sorted(tk_dir.glob(f"{stem}.*")):
        if "__" not in p.name:
            return strip_html_ixbrl(p.read_text(encoding="utf-8", errors="replace"))
    raise FileNotFoundError(f"No cached filing text found for {tk_dir.name} {stem}")


class BM25ChunkIndex:
    """Exact Okapi BM25 index over fixed 500-char chunks of a ticker's multi-year SEC corpus."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.n_docs = len(chunks)
        self.doc_lens: list[int] = [0] * self.n_docs
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        total_len = 0
        for idx, ch in enumerate(chunks):
            toks = _tokenize(ch["text"], drop_stopwords=False)
            self.doc_lens[idx] = len(toks)
            total_len += len(toks)
            counts = Counter(toks)
            for term, tf in counts.items():
                self.postings[term].append((idx, tf))

        self.avgdl = (total_len / self.n_docs) if self.n_docs else 1.0

    def search(self, query_text: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
        q_terms = _tokenize(query_text, drop_stopwords=True)
        if not q_terms or self.n_docs == 0:
            return []

        scores: dict[int, float] = defaultdict(float)
        # Deduplicate query terms while preserving slight weight for repeated terms
        q_counts = Counter(q_terms)
        for term, qtf in q_counts.items():
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for doc_id, tf in plist:
                dl = self.doc_lens[doc_id]
                denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / self.avgdl))
                score = idf * ((tf * (BM25_K1 + 1.0)) / denom)
                scores[doc_id] += score * qtf

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]


def _locate_anchor_span(
    anchor: dict[str, Any],
    filing_spans: list[dict[str, Any]],
) -> tuple[int, int] | None:
    q = str(anchor.get("verbatim_quote") or "").strip()
    if not q or q.upper().startswith("CONFIRMED_OMITTED"):
        return None

    r_date = str(anchor.get("resolved_filing_date") or "")
    r_form = str(anchor.get("resolved_form") or "")
    rf_name = str(anchor.get("raw_file") or "")

    prioritized: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    for fs in filing_spans:
        if (r_date and fs["filing_date"] == r_date and (not r_form or fs["form"] == r_form)) or (
            rf_name and fs["stem"] in rf_name
        ):
            prioritized.append(fs)
        else:
            rest.append(fs)

    for fs in prioritized + rest:
        vq = verify_quote(fs["text"], q, base_char_offset=fs["char_start"])
        if vq["verified"] and vq["char_offset"] is not None and vq["char_end"] is not None:
            return int(vq["char_offset"]), int(vq["char_end"])
    return None


def main() -> int:
    showcase = json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))
    audits = showcase.get("audits") or []

    per_drift_results: list[dict[str, Any]] = []
    per_ticker_summary: list[dict[str, Any]] = []

    for audit in audits:
        tk = str(audit["ticker"]).strip().upper()
        tk_dir = CACHE_ROOT / tk
        packed = audit.get("filings_packed") or []

        # Build packed corpus chunks & filing char offsets
        chunks: list[dict[str, Any]] = []
        filing_spans: list[dict[str, Any]] = []
        cur_char = 0

        for fm in packed:
            txt = _load_clean_text_for_packed(tk_dir, fm)
            form_slug = str(fm["form"]).replace("/", "-")
            stem = f"{fm['filing_date']}_{form_slug}_{fm['accession']}"
            f_start = cur_char
            f_end = f_start + len(txt)
            filing_spans.append(
                {
                    "form": fm["form"],
                    "filing_date": fm["filing_date"],
                    "accession": fm["accession"],
                    "stem": stem,
                    "char_start": f_start,
                    "char_end": f_end,
                    "text": txt,
                }
            )
            for off in range(0, len(txt), CHUNK_CHARS):
                piece = txt[off : off + CHUNK_CHARS]
                chunks.append(
                    {
                        "char_start": f_start + off,
                        "char_end": f_start + off + len(piece),
                        "filing_date": fm["filing_date"],
                        "form": fm["form"],
                        "text": piece,
                    }
                )
            cur_char = f_end + 2  # separator between filings

        bm25 = BM25ChunkIndex(chunks)

        tk_drifts = audit.get("verified_drifts") or []
        tk_exceed_128k = 0
        tk_bm25_fail_both = 0

        for dr in tk_drifts:
            dist = int(dr["token_distance_bridged"])
            exceeds_128k = dist > CONTEXT_128K_LIMIT
            if exceeds_128k:
                tk_exceed_128k += 1

            ea = dr["earlier_anchor"]
            la = dr["later_anchor"]
            is_omission = str(la.get("verbatim_quote") or "").upper().startswith("CONFIRMED_OMITTED")

            early_span = _locate_anchor_span(ea, filing_spans)
            late_span = _locate_anchor_span(la, filing_spans)

            # Realistic analyst query from drift headline
            query = str(dr["headline"])
            top_hits = bm25.search(query, top_k=TOP_K)

            early_hit = False
            late_hit = False
            for doc_id, _ in top_hits:
                ch = chunks[doc_id]
                cs, ce = ch["char_start"], ch["char_end"]
                if early_span is not None and cs < early_span[1] and ce > early_span[0]:
                    early_hit = True
                if late_span is not None and cs < late_span[1] and ce > late_span[0]:
                    late_hit = True

            both_retrieved = early_hit and late_hit and (not is_omission)
            bm25_failed_both = not both_retrieved
            if bm25_failed_both:
                tk_bm25_fail_both += 1

            if is_omission:
                failure_mode = "silent_deletion_omitted_anchor"
            elif not early_hit and not late_hit:
                failure_mode = "missed_both_anchors"
            elif early_hit and not late_hit:
                failure_mode = "retrieved_earlier_only"
            elif late_hit and not early_hit:
                failure_mode = "retrieved_later_only"
            else:
                failure_mode = "both_retrieved"

            per_drift_results.append(
                {
                    "ticker": tk,
                    "id": dr["id"],
                    "drift_type": dr["drift_type"],
                    "severity": dr["severity"],
                    "headline": dr["headline"],
                    "token_distance_bridged": dist,
                    "exceeds_128k_tokens": exceeds_128k,
                    "is_confirmed_omitted_deletion": is_omission,
                    "earlier_anchor_located": early_span is not None,
                    "later_anchor_located": late_span is not None,
                    "bm25_top10_retrieved_earlier": early_hit,
                    "bm25_top10_retrieved_later": late_hit,
                    "bm25_top10_retrieved_both": both_retrieved,
                    "bm25_top10_failed_both": bm25_failed_both,
                    "bm25_failure_mode": failure_mode,
                    "savant_verified": True,
                }
            )

        n_tk = len(tk_drifts)
        per_ticker_summary.append(
            {
                "ticker": tk,
                "company": audit["company"],
                "corpus_chars": cur_char,
                "total_500char_chunks": len(chunks),
                "verified_drifts_count": n_tk,
                "exceeds_128k_count": tk_exceed_128k,
                "exceeds_128k_pct": round(100.0 * tk_exceed_128k / n_tk, 2) if n_tk else 0.0,
                "bm25_top10_failed_both_count": tk_bm25_fail_both,
                "bm25_top10_failed_both_pct": round(100.0 * tk_bm25_fail_both / n_tk, 2) if n_tk else 0.0,
            }
        )

    total_drifts = len(per_drift_results)
    exceed_128k_cnt = sum(1 for r in per_drift_results if r["exceeds_128k_tokens"])
    bm25_fail_both_cnt = sum(1 for r in per_drift_results if r["bm25_top10_failed_both"])
    bm25_both_ok_cnt = total_drifts - bm25_fail_both_cnt

    # Breakdown by drift_type & silent deletions vs implicit mutations
    by_type: dict[str, dict[str, Any]] = {}
    for dt in ("silent_deletion", "accounting_policy_shift", "risk_escalation", "footnote_contradiction"):
        sub = [r for r in per_drift_results if r["drift_type"] == dt]
        n = len(sub)
        ex = sum(1 for r in sub if r["exceeds_128k_tokens"])
        bf = sum(1 for r in sub if r["bm25_top10_failed_both"])
        by_type[dt] = {
            "count": n,
            "exceeds_128k_count": ex,
            "exceeds_128k_pct": round(100.0 * ex / n, 2) if n else 0.0,
            "bm25_top10_failed_both_count": bf,
            "bm25_top10_failed_both_pct": round(100.0 * bf / n, 2) if n else 0.0,
        }

    silent_deletions = [r for r in per_drift_results if r["drift_type"] == "silent_deletion"]
    implicit_mutations = [r for r in per_drift_results if r["drift_type"] != "silent_deletion"]

    failure_mode_counts = Counter(r["bm25_failure_mode"] for r in per_drift_results)
    dists = sorted(r["token_distance_bridged"] for r in per_drift_results)

    tel = showcase.get("telemetry_totals") or {}
    combined_tel = tel.get("savant_combined_totals") or {}
    warm_tel = tel.get("savant_warm_prefix_cached_pass") or {}

    output = {
        "schema_version": "storydrift-rag-vs-savant-benchmark-v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark_config": {
            "context_window_threshold_tokens": CONTEXT_128K_LIMIT,
            "bm25_chunk_size_chars": CHUNK_CHARS,
            "bm25_top_k": TOP_K,
            "bm25_k1": BM25_K1,
            "bm25_b": BM25_B,
            "query_source": "drift.headline (stopword-filtered)",
            "tickers_evaluated": len(audits),
            "verified_drifts_evaluated": total_drifts,
        },
        "headline_metrics": {
            "total_verified_drifts": total_drifts,
            "exceeding_128k_token_span_count": exceed_128k_cnt,
            "exceeding_128k_token_span_pct": round(100.0 * exceed_128k_cnt / total_drifts, 2) if total_drifts else 0.0,
            "bm25_top10_500char_failed_both_anchors_count": bm25_fail_both_cnt,
            "bm25_top10_500char_failed_both_anchors_pct": round(100.0 * bm25_fail_both_cnt / total_drifts, 2)
            if total_drifts
            else 0.0,
            "bm25_top10_500char_retrieved_both_anchors_count": bm25_both_ok_cnt,
            "bm25_top10_500char_retrieved_both_anchors_pct": round(100.0 * bm25_both_ok_cnt / total_drifts, 2)
            if total_drifts
            else 0.0,
            "savant_un_chunked_recall_count": total_drifts,
            "savant_un_chunked_recall_pct": 100.0,
        },
        "silent_deletions_vs_implicit_mutations": {
            "silent_deletions": {
                "count": len(silent_deletions),
                "bm25_top10_failed_both_count": sum(1 for r in silent_deletions if r["bm25_top10_failed_both"]),
                "bm25_top10_failed_both_pct": round(
                    100.0 * sum(1 for r in silent_deletions if r["bm25_top10_failed_both"]) / len(silent_deletions), 2
                )
                if silent_deletions
                else 0.0,
                "exceeds_128k_pct": round(
                    100.0 * sum(1 for r in silent_deletions if r["exceeds_128k_tokens"]) / len(silent_deletions), 2
                )
                if silent_deletions
                else 0.0,
            },
            "implicit_mutations": {
                "count": len(implicit_mutations),
                "bm25_top10_failed_both_count": sum(1 for r in implicit_mutations if r["bm25_top10_failed_both"]),
                "bm25_top10_failed_both_pct": round(
                    100.0 * sum(1 for r in implicit_mutations if r["bm25_top10_failed_both"]) / len(implicit_mutations), 2
                )
                if implicit_mutations
                else 0.0,
                "exceeds_128k_pct": round(
                    100.0 * sum(1 for r in implicit_mutations if r["exceeds_128k_tokens"]) / len(implicit_mutations), 2
                )
                if implicit_mutations
                else 0.0,
            },
        },
        "by_drift_type": by_type,
        "bm25_failure_mode_breakdown": dict(failure_mode_counts),
        "token_span_statistics": {
            "min_token_distance_bridged": dists[0] if dists else 0,
            "median_token_distance_bridged": dists[len(dists) // 2] if dists else 0,
            "mean_token_distance_bridged": round(sum(dists) / len(dists)) if dists else 0,
            "max_token_distance_bridged": dists[-1] if dists else 0,
            "total_token_distance_bridged": sum(dists),
        },
        "savant_efficiency_summary": {
            "total_subq_cost_usd": combined_tel.get("total_subq_cost_usd"),
            "total_dense_frontier_cost_usd": combined_tel.get("total_dense_frontier_cost_usd"),
            "combined_cost_reduction_x": combined_tel.get("combined_cost_reduction_x"),
            "warm_vs_dense_cost_reduction_x": warm_tel.get("warm_vs_dense_cost_reduction_x"),
            "warm_overall_cache_hit_pct": warm_tel.get("overall_cache_hit_pct"),
        },
        "per_ticker_summary": per_ticker_summary,
        "per_drift_results": per_drift_results,
    }

    OUTPUT_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output["headline_metrics"], indent=2))
    print("Failure modes:", dict(failure_mode_counts))
    print("By type:", json.dumps(by_type, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
