#!/usr/bin/env python3
"""Programmatically re-verify all 10 audit JSONs against raw SEC EDGAR files and rebuild data/verified_showcase.json."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from storydrift.edgar import strip_html_ixbrl, verify_quote

AUDITS_DIR = REPO_ROOT / "data" / "audits"
CACHE_ROOT = REPO_ROOT.parent / "_edgar_cache"
SHOWCASE_PATH = REPO_ROOT / "data" / "verified_showcase.json"


def _locate_filing_paths(tk_dir: Path, fm: dict[str, Any]) -> tuple[Path | None, list[Path]]:
    """Return (primary_raw_path, list_of_searchable_paths_in_priority_order) for a packed filing."""
    form_slug = fm["form"].replace("/", "-")
    stem = f"{fm['filing_date']}_{form_slug}_{fm['accession']}"

    full_htm = tk_dir / f"{stem}_full.htm"
    htm_cands = [
        p
        for p in sorted(tk_dir.glob(f"{stem}.*"))
        if not p.name.endswith((".clean.txt", ".full_clean.txt"))
        and "__" not in p.name
        and not p.name.endswith("_full.htm")
    ]
    raw_primary = full_htm if full_htm.exists() else (htm_cands[0] if htm_cands else None)

    searchable: list[Path] = []
    fc_txt = tk_dir / f"{stem}.full_clean.txt"
    c_txt = tk_dir / f"{stem}.clean.txt"
    if fc_txt.exists():
        searchable.append(fc_txt)
    if c_txt.exists():
        searchable.append(c_txt)
    if raw_primary is not None:
        searchable.append(raw_primary)
    return raw_primary, searchable


def _compute_drift_score(drift: dict[str, Any], snap_probs: dict[str, float]) -> float:
    ov = float(snap_probs.get("material_forensic_drift_overall", 0.0))
    aud = float(snap_probs.get("internal_control_or_auditor_distress", 0.0))
    fn = float(snap_probs.get("footnote_contradiction", 0.0))
    acct = float(snap_probs.get("accounting_policy_or_revenue_shift", 0.0))
    delp = float(snap_probs.get("silent_disclosure_deletion", 0.0))

    sev = 14.0 if drift.get("severity") == "critical" else 0.0
    dt = drift.get("drift_type", "risk_escalation")
    if dt == "footnote_contradiction":
        type_term = 45.0 + 7.0 * fn
    elif dt == "accounting_policy_shift":
        type_term = 45.5 + 7.0 * acct
    elif dt == "silent_deletion":
        type_term = 46.0 + 7.0 * delp
    else:
        type_term = 50.5

    dist = int(drift.get("token_distance_bridged") or 0)
    dist_term = 6.0 * min(1.0, dist / 128_000.0) + min(6.0, dist / 384_500.0)
    return round(type_term + sev + 8.0 * ov + 13.0 * aud + dist_term, 2)


def _compute_company_score(drifts: list[dict[str, Any]]) -> float:
    if not drifts:
        return 0.0
    scores = sorted((float(d["forensic_impact_score"]) for d in drifts), reverse=True)
    top3_avg = sum(scores[:3]) / min(3, len(scores))
    crit_count = sum(1 for d in drifts if d.get("severity") == "critical")
    return round(scores[0] + 0.25 * top3_avg + 1.5 * crit_count, 2)


def main() -> int:
    audit_files = sorted(AUDITS_DIR.glob("*.json"))
    if not audit_files:
        raise SystemExit(f"No audit JSONs found in {AUDITS_DIR}")

    total_raw_filings = 0
    total_raw_10k = 0
    total_drifts_inspected = 0
    total_drifts_verified = 0
    unverified_drifts_details: list[dict[str, Any]] = []
    total_anchors_inspected = 0
    verbatim_anchors_literal = 0
    omissions_verified_absent = 0

    warm_inspected = 0
    warm_verified = 0
    warm_filtered_out = 0
    warm_filtered_details: list[dict[str, Any]] = []

    company_entries: list[dict[str, Any]] = []
    all_leaderboard_rows: list[dict[str, Any]] = []

    for audit_path in audit_files:
        doc = json.loads(audit_path.read_text(encoding="utf-8"))
        tk = str(doc["ticker"]).strip().upper()
        tk_dir = CACHE_ROOT / tk
        packed = doc.get("filings_packed") or []

        # Build index of all packed filings and verify raw existence on disk
        records: list[dict[str, Any]] = []
        raw_10k_dates: list[str] = []
        for fm in packed:
            raw_p, search_paths = _locate_filing_paths(tk_dir, fm)
            if raw_p is None or not raw_p.exists():
                raise RuntimeError(f"Missing raw filing for {tk}: {fm}")
            total_raw_filings += 1
            if str(fm.get("form", "")).startswith("10-K"):
                total_raw_10k += 1
                raw_10k_dates.append(str(fm["filing_date"]))
            records.append(
                {
                    "fm": fm,
                    "form": str(fm["form"]),
                    "filing_date": str(fm["filing_date"]),
                    "accession": str(fm["accession"]),
                    "raw_path": raw_p,
                    "search_paths": search_paths,
                }
            )

        text_cache: dict[Path, str] = {}
        stripped_cache: dict[Path, str] = {}
        sha_cache: dict[Path, str] = {}

        def get_text(p: Path) -> str:
            if p not in text_cache:
                text_cache[p] = p.read_text(encoding="utf-8", errors="replace")
            return text_cache[p]

        def get_sha16(p: Path) -> str:
            if p not in sha_cache:
                sha_cache[p] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            return sha_cache[p]

        def verify_in_clean(rec: dict[str, Any], quote: str) -> bool:
            for sp in rec["search_paths"]:
                if sp == rec["raw_path"]:
                    continue
                if verify_quote(get_text(sp), quote)["verified"]:
                    return True
            return False

        def verify_in_raw_bytes(rec: dict[str, Any], quote: str) -> bool:
            rp = rec["raw_path"]
            if rp not in stripped_cache:
                raw_txt = get_text(rp)
                stripped_cache[rp] = strip_html_ixbrl(raw_txt)
            if verify_quote(stripped_cache[rp], quote)["verified"]:
                return True
            stem = f"{rec['filing_date']}_{rec['form'].replace('/', '-')}_{rec['accession']}"
            for ex_p in sorted(tk_dir.glob(f"{stem}__*.htm*")):
                if ex_p not in stripped_cache:
                    stripped_cache[ex_p] = strip_html_ixbrl(get_text(ex_p))
                if verify_quote(stripped_cache[ex_p], quote)["verified"]:
                    return True
            return False

        def find_matching_record(ordered: list[dict[str, Any]], quote: str) -> dict[str, Any] | None:
            for rec in ordered:
                if verify_in_clean(rec, quote):
                    if verify_in_raw_bytes(rec, quote):
                        return rec
            for rec in ordered:
                if verify_in_raw_bytes(rec, quote):
                    return rec
            return None

        def order_records_for_hint(
            raw_file_hint: str | None,
            filing_str: str,
            tok_hint: int | None = None,
        ) -> list[dict[str, Any]]:
            prioritized: list[dict[str, Any]] = []
            rest: list[dict[str, Any]] = []
            date_m = re.search(r"(20\d{2}-\d{2}-\d{2})", filing_str or "")
            date_hint = date_m.group(1) if date_m else ""
            for rec in records:
                fm = rec["fm"]
                t0 = int(fm.get("tok_offset") or 0)
                t1 = t0 + int(fm.get("chars") or 0) // 4 + 500
                if raw_file_hint and rec["raw_path"].name == raw_file_hint:
                    prioritized.insert(0, rec)
                elif tok_hint is not None and t0 <= tok_hint <= t1:
                    prioritized.insert(0, rec)
                elif date_hint and rec["filing_date"] == date_hint:
                    prioritized.append(rec)
                else:
                    rest.append(rec)
            return prioritized + rest

        snap_probs = doc.get("snap_probabilities") or {}
        verified_drifts: list[dict[str, Any]] = []

        for dr in doc.get("verified_drifts") or []:
            total_drifts_inspected += 1
            did = dr["id"]
            ea = dict(dr["earlier_anchor"])
            la = dict(dr["later_anchor"])

            anchors_ok = True
            verified_anchors: dict[str, dict[str, Any]] = {}

            for role, anc in (("earlier_anchor", ea), ("later_anchor", la)):
                total_anchors_inspected += 1
                q = str(anc.get("verbatim_quote") or "").strip()
                if q.upper().startswith("CONFIRMED_OMITTED"):
                    # Verify absence of earlier distinctive clause in target filing & subsequent 10-Ks
                    ordered = order_records_for_hint(anc.get("raw_file"), str(anc.get("filing", "")))
                    target_rec = ordered[0] if ordered else records[-1]
                    earlier_q = str(ea.get("verbatim_quote") or "").strip()
                    target_date = target_rec["filing_date"]
                    subsequent_10ks = [
                        r for r in records if r["form"].startswith("10-K") and r["filing_date"] >= target_date
                    ]
                    if not subsequent_10ks:
                        subsequent_10ks = [target_rec]
                    still_present = False
                    for sr in subsequent_10ks:
                        if verify_in_clean(sr, earlier_q) or verify_in_raw_bytes(sr, earlier_q):
                            still_present = True
                            break
                    if still_present:
                        anchors_ok = False
                    else:
                        omissions_verified_absent += 1
                    verified_anchors[role] = {
                        "filing": anc.get("filing", ""),
                        "section": anc.get("section", ""),
                        "tok_offset": int(anc.get("tok_offset") or target_rec["fm"]["tok_offset"]),
                        "verbatim_quote": "CONFIRMED_OMITTED",
                        "verified_in_raw": not still_present,
                        "raw_file": target_rec["raw_path"].name,
                        "raw_sha256_16": get_sha16(target_rec["raw_path"]),
                        "resolved_form": target_rec["form"],
                        "resolved_filing_date": target_rec["filing_date"],
                        "subsequent_10ks_confirmed_absent": [r["filing_date"] for r in subsequent_10ks],
                    }
                    continue

                ordered = order_records_for_hint(
                    anc.get("raw_file"),
                    str(anc.get("filing", "")),
                    anc.get("tok_offset"),
                )
                matched_rec = find_matching_record(ordered, q)

                if matched_rec is None:
                    anchors_ok = False
                    verified_anchors[role] = {**anc, "verified_in_raw": False}
                else:
                    verbatim_anchors_literal += 1
                    verified_anchors[role] = {
                        "filing": anc.get("filing", ""),
                        "section": anc.get("section", ""),
                        "tok_offset": int(anc.get("tok_offset") or matched_rec["fm"]["tok_offset"]),
                        "verbatim_quote": q,
                        "verified_in_raw": True,
                        "raw_file": matched_rec["raw_path"].name,
                        "raw_sha256_16": get_sha16(matched_rec["raw_path"]),
                        "resolved_form": matched_rec["form"],
                        "resolved_filing_date": matched_rec["filing_date"],
                    }

            if not anchors_ok:
                unverified_drifts_details.append({"ticker": tk, "id": did, "headline": dr.get("headline", "")})
                continue

            total_drifts_verified += 1
            f_early = verified_anchors["earlier_anchor"]["resolved_form"]
            f_late = verified_anchors["later_anchor"]["resolved_form"]
            pure_10k = f_early.startswith("10-K") and f_late.startswith("10-K")
            score = _compute_drift_score(dr, snap_probs)

            enriched_drift = {
                "id": did,
                "headline": dr["headline"],
                "drift_type": dr["drift_type"],
                "severity": dr["severity"],
                "forensic_impact_score": score,
                "token_distance_bridged": int(dr["token_distance_bridged"]),
                "anchor_forms": [f_early, f_late],
                "pure_10k_pair": pure_10k,
                "earlier_anchor": verified_anchors["earlier_anchor"],
                "later_anchor": verified_anchors["later_anchor"],
                "forensic_impact": dr["forensic_impact"],
            }
            verified_drifts.append(enriched_drift)
            all_leaderboard_rows.append(
                {
                    "ticker": tk,
                    "company": doc["company"],
                    "cik": doc["cik"],
                    **enriched_drift,
                }
            )

        verified_drifts.sort(key=lambda x: (-float(x["forensic_impact_score"]), -int(x["token_distance_bridged"])))

        # Verify warm interrogation citations if present
        wi = doc.get("warm_interrogation")
        wiv_obj: dict[str, Any] | None = None
        if isinstance(wi, dict):
            raw_cits = doc.get("warm_interrogation_citations") or wi.get("verified_citations") or []
            verified_cits: list[dict[str, Any]] = []
            for c in raw_cits:
                warm_inspected += 1
                q = str(c.get("quote") or c.get("verbatim_quote") or "").strip()
                if not q or "..." in q or "\u2026" in q:
                    warm_filtered_out += 1
                    warm_filtered_details.append({"ticker": tk, "quote": q, "reason": "ellipsis_or_empty"})
                    continue
                ordered = order_records_for_hint(c.get("raw_file"), "", c.get("tok_offset"))
                matched_rec = find_matching_record(ordered, q)
                if matched_rec is None:
                    warm_filtered_out += 1
                    warm_filtered_details.append({"ticker": tk, "quote": q, "reason": "not_found_in_raw"})
                    continue
                warm_verified += 1
                verified_cits.append(
                    {
                        "quote": q,
                        "tok_offset": int(c.get("tok_offset") or matched_rec["fm"]["tok_offset"]),
                        "verified_in_raw": True,
                        "raw_file": matched_rec["raw_path"].name,
                    }
                )
            wiv_obj = {
                "question": wi.get("question", ""),
                "verified_citations_count": len(verified_cits),
                "verified_citations": verified_cits,
            }

        comp_score = _compute_company_score(verified_drifts)
        crit_cnt = sum(1 for d in verified_drifts if d["severity"] == "critical")
        max_dist = max((int(d["token_distance_bridged"]) for d in verified_drifts), default=0)

        entry: dict[str, Any] = {
            "ticker": tk,
            "company": doc["company"],
            "cik": doc["cik"],
            "prompt_cache_key": doc["prompt_cache_key"],
            "company_forensic_impact_score": comp_score,
            "critical_drift_count": crit_cnt,
            "verified_drift_count": len(verified_drifts),
            "filings_packed_count": len(packed),
            "raw_10k_filings_verified": raw_10k_dates,
            "max_token_distance_bridged": max_dist,
            "filings_packed": packed,
            "telemetry_cold": doc.get("telemetry_cold") or {},
            "telemetry_warm": doc.get("telemetry_warm") or {},
            "snap_probabilities": snap_probs,
            "verified_drifts": verified_drifts,
        }
        if wiv_obj is not None:
            entry["warm_interrogation_verification"] = wiv_obj
        company_entries.append(entry)

    # Sort companies by company_forensic_impact_score descending and assign ranks
    company_entries.sort(key=lambda c: (-float(c["company_forensic_impact_score"]), -int(c["max_token_distance_bridged"])))
    for idx, comp in enumerate(company_entries, start=1):
        comp["company_rank"] = idx

    # Sort global drift leaderboard and assign ranks
    all_leaderboard_rows.sort(key=lambda r: (-float(r["forensic_impact_score"]), -int(r["token_distance_bridged"])))
    leaderboard: list[dict[str, Any]] = []
    p10k = cf10k = e8k = 0
    for idx, row in enumerate(all_leaderboard_rows, start=1):
        f1, f2 = row["anchor_forms"]
        if f1.startswith("10-K") and f2.startswith("10-K"):
            p10k += 1
        elif f1.startswith("10-K") or f2.startswith("10-K"):
            cf10k += 1
        else:
            e8k += 1
        leaderboard.append({"rank": idx, **row})

    all_dists = [int(r["token_distance_bridged"]) for r in leaderboard]

    # Telemetry totals
    n_aud = len(company_entries)
    cold_list = [c["telemetry_cold"] for c in company_entries]
    warm_list = [c["telemetry_warm"] for c in company_entries]

    c_prompt = sum(int(t["prompt_tokens"]) for t in cold_list)
    c_cached = sum(int(t.get("cached_tokens", 0)) for t in cold_list)
    c_uncached = sum(int(t["uncached_tokens"]) for t in cold_list)
    c_comp = sum(int(t["completion_tokens"]) for t in cold_list)
    c_reas = sum(int(t["reasoning_tokens"]) for t in cold_list)
    c_ttfts = [int(t["ttft_ms"]) for t in cold_list]
    c_wall = sum(int(t["total_ms"]) for t in cold_list)
    c_cost = round(sum(float(t["subq_cost_usd"]) for t in cold_list), 6)
    c_dense = round(sum(float(t["dense_frontier_cost_usd"]) for t in cold_list), 6)

    w_prompt = sum(int(t["prompt_tokens"]) for t in warm_list)
    w_cached = sum(int(t["cached_tokens"]) for t in warm_list)
    w_uncached = sum(int(t["uncached_tokens"]) for t in warm_list)
    w_comp = sum(int(t["completion_tokens"]) for t in warm_list)
    w_reas = sum(int(t["reasoning_tokens"]) for t in warm_list)
    w_hits = [float(t["cache_hit_pct"]) for t in warm_list]
    w_ttfts = [int(t["ttft_ms"]) for t in warm_list]
    w_wall = sum(int(t["total_ms"]) for t in warm_list)
    w_cost = round(sum(float(t["subq_cost_usd"]) for t in warm_list), 6)
    w_dense = round(sum(float(t["dense_frontier_cost_usd"]) for t in warm_list), 6)

    tot_prompt = c_prompt + w_prompt
    tot_comp = c_comp + w_comp
    tot_subq = round(c_cost + w_cost, 6)
    tot_dense = round(c_dense + w_dense, 6)
    tot_savings = round(tot_dense - tot_subq, 6)

    sig_count = sum(len(c["snap_probabilities"]) for c in company_entries)
    mean_ov = round(sum(float(c["snap_probabilities"]["material_forensic_drift_overall"]) for c in company_entries) / n_aud, 4)
    mean_fn = round(sum(float(c["snap_probabilities"]["footnote_contradiction"]) for c in company_entries) / n_aud, 4)

    per_ticker_telemetry = []
    for c in company_entries:
        tc = c["telemetry_cold"]
        tw = c["telemetry_warm"]
        per_ticker_telemetry.append(
            {
                "rank": c["company_rank"],
                "ticker": c["ticker"],
                "company": c["company"],
                "filings_packed_count": c["filings_packed_count"],
                "raw_10k_count": len(c["raw_10k_filings_verified"]),
                "verified_drifts_count": c["verified_drift_count"],
                "critical_drifts_count": c["critical_drift_count"],
                "max_token_distance_bridged": c["max_token_distance_bridged"],
                "cold_prompt_tokens": tc["prompt_tokens"],
                "cold_ttft_ms": tc["ttft_ms"],
                "cold_subq_cost_usd": tc["subq_cost_usd"],
                "warm_prompt_tokens": tw["prompt_tokens"],
                "warm_cached_tokens": tw["cached_tokens"],
                "warm_cache_hit_pct": tw["cache_hit_pct"],
                "warm_ttft_ms": tw["ttft_ms"],
                "warm_subq_cost_usd": tw["subq_cost_usd"],
                "dense_frontier_2pass_cost_usd": round(
                    float(tc["dense_frontier_cost_usd"]) + float(tw["dense_frontier_cost_usd"]), 6
                ),
                "snap_material_forensic_drift_overall": c["snap_probabilities"]["material_forensic_drift_overall"],
                "snap_probabilities": c["snap_probabilities"],
            }
        )

    showcase = {
        "schema_version": "storydrift-verified-showcase-v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": {"savant": "subq-savant-1.4", "snap": "subq-snap-1.3"},
        "tickers": [c["ticker"] for c in company_entries],
        "verification_summary": {
            "audits_inspected": n_aud,
            "raw_edgar_filings_verified_against": total_raw_filings,
            "raw_10k_filings_verified_against": total_raw_10k,
            "total_drifts_inspected": total_drifts_inspected,
            "total_drifts_verified": total_drifts_verified,
            "unverified_drifts_filtered_out": len(unverified_drifts_details),
            "unverified_drifts_details": unverified_drifts_details,
            "total_drift_anchors_inspected": total_anchors_inspected,
            "verbatim_quote_anchors_verified_literal": verbatim_anchors_literal,
            "silent_deletion_omissions_verified_absent": omissions_verified_absent,
            "warm_interrogation_citations_inspected": warm_inspected,
            "warm_interrogation_contiguous_citations_verified": warm_verified,
            "warm_interrogation_non_contiguous_filtered_out": warm_filtered_out,
            "warm_interrogation_filtered_details": warm_filtered_details,
            "drift_form_pair_breakdown": {
                "pure_10k_to_10k": p10k,
                "cross_form_with_10k": cf10k,
                "event_8k_to_8k": e8k,
            },
            "max_token_distance_bridged": max(all_dists) if all_dists else 0,
            "mean_token_distance_bridged": round(sum(all_dists) / len(all_dists)) if all_dists else 0,
            "total_token_distance_bridged": sum(all_dists),
        },
        "telemetry_totals": {
            "savant_cold_pass": {
                "passes": n_aud,
                "prompt_tokens": c_prompt,
                "cached_tokens": c_cached,
                "uncached_tokens": c_uncached,
                "completion_tokens": c_comp,
                "reasoning_tokens": c_reas,
                "cache_hit_pct": round((c_cached / c_prompt) * 100.0, 2) if c_prompt else 0.0,
                "avg_ttft_ms": round(sum(c_ttfts) / len(c_ttfts)),
                "min_ttft_ms": min(c_ttfts),
                "max_ttft_ms": max(c_ttfts),
                "total_wall_ms": c_wall,
                "subq_cost_usd": c_cost,
                "dense_frontier_cost_usd": c_dense,
            },
            "savant_warm_prefix_cached_pass": {
                "passes": n_aud,
                "prompt_tokens": w_prompt,
                "cached_tokens": w_cached,
                "uncached_tokens": w_uncached,
                "completion_tokens": w_comp,
                "reasoning_tokens": w_reas,
                "overall_cache_hit_pct": round((w_cached / w_prompt) * 100.0, 2) if w_prompt else 0.0,
                "min_cache_hit_pct": min(w_hits),
                "max_cache_hit_pct": max(w_hits),
                "avg_ttft_ms": round(sum(w_ttfts) / len(w_ttfts)),
                "min_ttft_ms": min(w_ttfts),
                "max_ttft_ms": max(w_ttfts),
                "total_wall_ms": w_wall,
                "subq_cost_usd": w_cost,
                "dense_frontier_cost_usd": w_dense,
                "warm_vs_dense_cost_reduction_x": round(w_dense / w_cost, 2) if w_cost else 0.0,
            },
            "savant_combined_totals": {
                "total_api_streams": 2 * n_aud,
                "total_prompt_tokens": tot_prompt,
                "total_cached_prompt_tokens": c_cached + w_cached,
                "total_completion_tokens": tot_comp,
                "total_reasoning_tokens": c_reas + w_reas,
                "total_tokens_processed": tot_prompt + tot_comp,
                "total_subq_cost_usd": tot_subq,
                "total_dense_frontier_cost_usd": tot_dense,
                "total_cost_savings_usd": tot_savings,
                "total_cost_savings_pct": round((tot_savings / tot_dense) * 100.0, 2) if tot_dense else 0.0,
                "combined_cost_reduction_x": round(tot_dense / tot_subq, 2) if tot_subq else 0.0,
            },
            "snap_systemone_totals": {
                "model": "subq-snap-1.3",
                "tickers_triaged": n_aud,
                "total_calibrated_probability_signals": sig_count,
                "output_tokens": 0,
                "mean_material_forensic_drift_overall": mean_ov,
                "mean_footnote_contradiction": mean_fn,
            },
            "per_ticker_telemetry": per_ticker_telemetry,
        },
        "leaderboard": leaderboard,
        "audits": company_entries,
    }

    SHOWCASE_PATH.write_text(json.dumps(showcase, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(showcase["verification_summary"], indent=2))
    print("Tickers ranked:", showcase["tickers"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
