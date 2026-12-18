"""SubQ Savant 1.4 (4.19M context SSE) + Snap 1.3 (/v1/systemone) forensic SEC drift engine."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from .edgar import (
    CHARS_PER_TOKEN,
    DEFAULT_CACHE_ROOT,
    MAX_CORPUS_CHARS,
    fetch_and_pack_ticker,
    verify_quote,
)

SUBQ_BASE_URL = os.environ.get("SUBQ_BASE_URL", "https://api.subq.ai/v1").rstrip("/")
SAVANT_MODEL = "subq-savant-1.4"
SNAP_MODEL = "subq-snap-1.3"

SAVANT_MAX_TOKENS = 16384
VALID_REASONING_EFFORTS = ("low", "high", "max")

# SubQ Savant 1.4 pricing ($ per 1M tokens) vs dense frontier baseline
PRICE_UNCACHED_PER_M = 0.10
PRICE_CACHED_PER_M = 0.01
PRICE_OUTPUT_PER_M = 0.50
PRICE_DENSE_BASELINE_PER_M = 2.00

DEFAULT_AUDITS_DIR = Path(__file__).resolve().parent.parent / "data" / "audits"

DEFAULT_SNAP_QUESTIONS: dict[str, str] = {
    "silent_disclosure_deletion": (
        "Do the multi-year filings exhibit a silent deletion or quiet removal of a previously material risk, "
        "customer/supplier dependency, legal contingency, or internal control disclosure?"
    ),
    "accounting_policy_or_revenue_shift": (
        "Is there a material shift in revenue recognition, cost capitalization, allowance/reserve methodology, "
        "or non-GAAP/segment framing across fiscal years?"
    ),
    "internal_control_or_auditor_distress": (
        "Do the filings indicate internal control weaknesses (Item 9A), auditor turnover (Item 4.01), "
        "delayed filings, or restatement/non-reliance risk (Item 4.02)?"
    ),
    "footnote_contradiction": (
        "Do the financial statement footnotes or commitment tables contradict or materially undercut "
        "management's optimistic narrative in Item 1 or Item 7 MD&A?"
    ),
    "material_forensic_drift_overall": (
        "Overall, would a forensic short-seller or institutional credit analyst flag material multi-year "
        "narrative drift requiring deeper investigation?"
    ),
}

PINNED_SYSTEM_PROMPT = (
    "You are StoryDrift, an institutional forensic SEC filing auditor operating over a full multi-year "
    "untruncated SEC EDGAR corpus (4 to 5 annual 10-K filings plus Item 4.01/4.02 8-K disclosures). "
    "You bridge millions of tokens simultaneously without chunked RAG truncation. "
    "Every claim you make MUST be anchored to exact, character-for-character verbatim quotes copied directly "
    "from the provided filing text (or 'CONFIRMED_OMITTED' only for the later anchor when proving a disclosure "
    "present in an earlier filing was silently deleted from the corresponding section of a later filing). "
    "Never paraphrase inside a verbatim_quote field."
)

PINNED_ASSISTANT_ACK = (
    "SEC EDGAR multi-year corpus indexed across all [FILING ...] markers and token offsets. "
    "Ready for forensic narrative drift extraction or cross-filing interrogation with verbatim quote anchors."
)


class SubQEngineError(RuntimeError):
    """Raised when SubQ API authentication or requests fail."""


def _parse_env_file_for_key(env_path: Path, key_name: str = "SUBQ_API_KEY") -> str | None:
    if not env_path.is_file():
        return None
    try:
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() != key_name:
                continue
            val = v.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            if val:
                return val
    except OSError:
        return None
    return None


def get_api_key() -> str:
    """Resolve SUBQ_API_KEY from environment or ~/.hermes/.env without ever logging secrets or user paths."""
    env_val = os.environ.get("SUBQ_API_KEY", "").strip()
    if env_val:
        return env_val

    candidates = [
        Path.home() / ".hermes" / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for candidate in candidates:
        found = _parse_env_file_for_key(candidate, "SUBQ_API_KEY")
        if found:
            return found

    raise SubQEngineError("SUBQ_API_KEY is not configured in environment or ~/.hermes/.env.")


def has_api_key() -> bool:
    try:
        return bool(get_api_key())
    except SubQEngineError:
        return False


def compute_telemetry(
    *,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int,
    ttft_ms: int,
    total_ms: int,
) -> dict[str, Any]:
    """Compute cost and prefix-cache telemetry per SHARED_SAVANT_SPEC.md."""
    uncached_tokens = max(0, prompt_tokens - cached_tokens)
    subq_cost = (
        uncached_tokens * PRICE_UNCACHED_PER_M
        + cached_tokens * PRICE_CACHED_PER_M
        + completion_tokens * PRICE_OUTPUT_PER_M
    ) / 1_000_000.0
    dense_cost = (prompt_tokens * PRICE_DENSE_BASELINE_PER_M) / 1_000_000.0
    cache_hit_pct = round((cached_tokens / prompt_tokens) * 100.0, 2) if prompt_tokens > 0 else 0.0
    return {
        "prompt_tokens": int(prompt_tokens),
        "cached_tokens": int(cached_tokens),
        "uncached_tokens": int(uncached_tokens),
        "completion_tokens": int(completion_tokens),
        "reasoning_tokens": int(reasoning_tokens),
        "cache_hit_pct": cache_hit_pct,
        "ttft_ms": int(ttft_ms),
        "total_ms": int(total_ms),
        "subq_cost_usd": round(subq_cost, 6),
        "dense_frontier_cost_usd": round(dense_cost, 6),
    }


def stream_savant(
    messages: list[dict[str, str]],
    *,
    prompt_cache_key: str | None = None,
    reasoning_effort: str = "high",
    max_tokens: int = SAVANT_MAX_TOKENS,
    model: str = SAVANT_MODEL,
    on_delta: Callable[[str, str], None] | None = None,
    max_retries: int = 5,
) -> dict[str, Any]:
    """
    Stream completion from `subq-savant-1.4` over SSE enforcing all Subquadratic API invariants:
      - Omit `temperature` completely
      - `max_tokens=16384`
      - `reasoning_effort` in {"low", "high", "max"}
      - `stream=True`, `stream_options={"include_usage": True}`
      - `prompt_cache_key` in JSON body AND `x-session-id` HTTP header
      - 5x backoff (`15 * (attempt + 1)` seconds) on HTTP 429 / 5xx / network timeouts
    """
    if reasoning_effort not in VALID_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid reasoning_effort={reasoning_effort!r}; expected one of {VALID_REASONING_EFFORTS}."
        )

    api_key = get_api_key()
    url = f"{SUBQ_BASE_URL}/chat/completions"

    headers: dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if prompt_cache_key:
        payload["prompt_cache_key"] = prompt_cache_key
        headers["x-session-id"] = prompt_cache_key

    # Invariant guard: Savant 1.4 rejects temperature != 1 with HTTP 400; never include temperature.
    assert "temperature" not in payload

    timeout_cfg = httpx.Timeout(connect=30.0, write=180.0, read=420.0, pool=30.0)
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        ttft_ms: int | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage_obj: dict[str, Any] = {}
        finish_reason: str | None = None

        try:
            with httpx.Client(timeout=timeout_cfg) as client:
                with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code in (429, 500, 502, 503, 504):
                        err_body = resp.read().decode("utf-8", errors="replace")[:400]
                        last_error = SubQEngineError(
                            f"Savant HTTP {resp.status_code} (attempt {attempt + 1}): {err_body}"
                        )
                        if attempt < max_retries:
                            time.sleep(15 * (attempt + 1))
                            continue
                        raise last_error

                    if resp.status_code != 200:
                        err_body = resp.read().decode("utf-8", errors="replace")[:600]
                        raise SubQEngineError(f"Savant HTTP {resp.status_code}: {err_body}")

                    for raw_line in resp.iter_lines():
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            if data_str == "[DONE]":
                                break
                            continue

                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                            usage_obj = chunk["usage"]

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice0 = choices[0] or {}
                        if choice0.get("finish_reason"):
                            finish_reason = choice0["finish_reason"]

                        delta = choice0.get("delta") or {}
                        r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        c_piece = delta.get("content") or ""

                        if (r_piece or c_piece) and ttft_ms is None:
                            ttft_ms = int((time.perf_counter() - t0) * 1000)

                        if r_piece:
                            reasoning_parts.append(r_piece)
                            if on_delta is not None:
                                on_delta("reasoning", r_piece)
                        if c_piece:
                            content_parts.append(c_piece)
                            if on_delta is not None:
                                on_delta("content", c_piece)

            total_ms = int((time.perf_counter() - t0) * 1000)
            if ttft_ms is None:
                ttft_ms = total_ms

            prompt_tokens = int(usage_obj.get("prompt_tokens") or 0)
            completion_tokens = int(usage_obj.get("completion_tokens") or 0)
            p_details = usage_obj.get("prompt_tokens_details") or {}
            c_details = usage_obj.get("completion_tokens_details") or {}
            cached_tokens = int(
                p_details.get("cached_tokens")
                if p_details.get("cached_tokens") is not None
                else (usage_obj.get("cached_tokens") or 0)
            )
            reasoning_tokens = int(
                c_details.get("reasoning_tokens")
                if c_details.get("reasoning_tokens") is not None
                else (usage_obj.get("reasoning_tokens") or 0)
            )

            if prompt_tokens == 0:
                est_chars = sum(len(m.get("content", "")) for m in messages)
                prompt_tokens = est_chars // CHARS_PER_TOKEN

            telemetry = compute_telemetry(
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                ttft_ms=ttft_ms,
                total_ms=total_ms,
            )
            return {
                "content": "".join(content_parts),
                "reasoning": "".join(reasoning_parts),
                "finish_reason": finish_reason,
                "model": model,
                "telemetry": telemetry,
            }

        except (httpx.TimeoutException, httpx.TransportError, httpx.RemoteProtocolError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(15 * (attempt + 1))
                continue
            raise SubQEngineError(
                f"Savant stream failed after {max_retries + 1} attempts: {type(exc).__name__}: {exc}"
            ) from exc

    raise SubQEngineError(f"Savant stream exhausted retries: {last_error}")


def triage_snap(
    state: dict[str, Any] | str,
    questions: dict[str, Any] | None = None,
    *,
    model: str = SNAP_MODEL,
    max_retries: int = 5,
) -> dict[str, float]:
    """
    Call `subq-snap-1.3` via `POST /v1/systemone` (0 output tokens, <1s calibrated probabilities).

    Accepts `questions` either in full SystemOne schema:
      `{"key": {"type": "noul", "instructions": "Yes/No risk question?"}}`
    or shorthand `{"key": "Yes/No risk question?"}` (defaults to `DEFAULT_SNAP_QUESTIONS`).

    Returns `dict[str, float]` mapping each question key to a calibrated probability in `[0.0, 1.0]`.
    """
    api_key = get_api_key()
    raw_questions = questions if questions else DEFAULT_SNAP_QUESTIONS

    formatted_questions: dict[str, dict[str, str]] = {}
    for key, q_spec in raw_questions.items():
        if isinstance(q_spec, str):
            formatted_questions[key] = {"type": "noul", "instructions": q_spec}
        elif isinstance(q_spec, dict):
            formatted_questions[key] = {
                "type": str(q_spec.get("type", "noul")),
                "instructions": str(q_spec["instructions"]),
            }
        else:
            raise ValueError(f"Unsupported Snap question format for key {key!r}")

    url = f"{SUBQ_BASE_URL}/systemone"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "state": state,
        "questions": formatted_questions,
    }
    timeout_cfg = httpx.Timeout(connect=20.0, write=60.0, read=60.0, pool=20.0)
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            with httpx.Client(timeout=timeout_cfg) as client:
                resp = client.post(url, headers=headers, json=payload)

            if resp.status_code in (429, 500, 502, 503, 504):
                last_error = SubQEngineError(
                    f"Snap 1.3 HTTP {resp.status_code}: {resp.text[:300]}"
                )
                if attempt < max_retries:
                    time.sleep(15 * (attempt + 1))
                    continue
                raise last_error

            if resp.status_code != 200:
                raise SubQEngineError(f"Snap 1.3 HTTP {resp.status_code}: {resp.text[:500]}")

            resp_json = resp.json()
            answers = resp_json.get("answers") or {}
            probabilities: dict[str, float] = {}
            for key in formatted_questions:
                ans_obj = answers.get(key) or {}
                prob = float(ans_obj["noul"])
                probabilities[key] = round(max(0.0, min(1.0, prob)), 4)
            return probabilities

        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(15 * (attempt + 1))
                continue
            raise SubQEngineError(
                f"Snap 1.3 request failed after {max_retries + 1} attempts: {exc}"
            ) from exc

    raise SubQEngineError(f"Snap 1.3 exhausted retries: {last_error}")


def build_pinned_prefix_messages(bundle: dict[str, Any]) -> list[dict[str, str]]:
    """
    Construct the byte-identical 3-message prefix `[system_msg, corpus_user_msg, ack_assistant_msg]`
    required for 99.9%+ prefix cache hits across cold audit, warm verification, and live interrogation.
    """
    return [
        {"role": "system", "content": PINNED_SYSTEM_PROMPT},
        {"role": "user", "content": bundle["corpus_text"]},
        {"role": "assistant", "content": PINNED_ASSISTANT_ACK},
    ]


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from model output (fenced or bare)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = cleaned[first_brace : last_brace + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Fallback if model returned a top-level JSON array
    first_bracket = cleaned.find("[")
    last_bracket = cleaned.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        arr = json.loads(cleaned[first_bracket : last_bracket + 1])
        if isinstance(arr, list):
            return {"verified_drifts": arr}

    raise SubQEngineError("Could not parse valid JSON drift object from Savant output.")


def _match_filing_entry(filing_label: str, bundle: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve a model's filing reference (e.g. 'FY2022 10-K' or '10-K 2022-08-29') to a packed filing entry."""
    if not filing_label:
        return None
    f_index: dict[str, dict[str, Any]] = bundle.get("filing_index") or {}
    if filing_label in f_index:
        return f_index[filing_label]

    seen_acc: set[str] = set()
    unique_entries: list[dict[str, Any]] = []
    for entry in f_index.values():
        acc = entry["accession"]
        if acc not in seen_acc:
            seen_acc.add(acc)
            unique_entries.append(entry)

    label_up = filing_label.upper()
    # 1. Match exact YYYY-MM-DD filing date if present
    date_m = re.search(r"(20\d{2}-\d{2}-\d{2})", label_up)
    if date_m:
        d_str = date_m.group(1)
        for entry in unique_entries:
            if entry["filing_date"] == d_str:
                return entry

    # 2. Match accession if present
    acc_m = re.search(r"(\d{10}-\d{2}-\d{6})", label_up)
    if acc_m:
        a_str = acc_m.group(1)
        for entry in unique_entries:
            if entry["accession"] == a_str:
                return entry

    # 3. Match form + 4-digit year (note: FY2022 10-K might be filed in 2022 or early 2023)
    yr_m = re.search(r"(20\d{2})", label_up)
    want_8k = "8-K" in label_up
    if yr_m:
        yr = int(yr_m.group(1))
        form_Filtered = [
            e for e in unique_entries if ("8-K" in e["form"]) == want_8k
        ] or unique_entries
        for entry in form_Filtered:
            if int(entry["filing_date"][:4]) == yr:
                return entry
        for entry in form_Filtered:
            if int(entry["filing_date"][:4]) == yr + 1:
                return entry

    return None


def _verify_anchor(
    anchor: dict[str, Any],
    bundle: dict[str, Any],
    *,
    earlier_quote_for_omission: str = "",
) -> dict[str, Any]:
    """Verify a single anchor quote against its matched filing and full packed corpus, updating tok_offset."""
    filing_ref = str(anchor.get("filing", "")).strip()
    section_ref = str(anchor.get("section", "")).strip()
    quote_str = str(anchor.get("verbatim_quote", "")).strip()
    corpus_text: str = bundle["corpus_text"]

    matched_entry = _match_filing_entry(filing_ref, bundle)

    if quote_str.upper().startswith("CONFIRMED_OMITTED"):
        # Verify silent deletion: check that the earlier distinctive clause is indeed absent from later filing
        target_entry = matched_entry
        if target_entry is None and bundle.get("filings_packed"):
            latest_acc = bundle["filings_packed"][-1]["accession"]
            target_entry = bundle["filing_index"].get(latest_acc)

        still_present = False
        tok_offset = 0
        if target_entry is not None:
            tok_offset = int(target_entry["tok_offset"])
            if section_ref:
                sec_q = verify_quote(
                    target_entry["text"],
                    section_ref,
                    base_char_offset=int(target_entry["body_char_offset"]),
                )
                if sec_q.get("tok_offset") is not None:
                    tok_offset = int(sec_q["tok_offset"])
            if earlier_quote_for_omission and not earlier_quote_for_omission.upper().startswith(
                "CONFIRMED_OMITTED"
            ):
                chk = verify_quote(target_entry["text"], earlier_quote_for_omission)
                still_present = bool(chk["verified"])

        return {
            "filing": filing_ref or (
                f"{target_entry['form']} ({target_entry['filing_date']})" if target_entry else ""
            ),
            "section": section_ref,
            "tok_offset": tok_offset,
            "verbatim_quote": "CONFIRMED_OMITTED",
            "verified_in_raw": not still_present and target_entry is not None,
        }

    # 1. Try inside matched filing first for exact filing scoping
    if matched_entry is not None:
        vq = verify_quote(
            matched_entry["text"],
            quote_str,
            base_char_offset=int(matched_entry["body_char_offset"]),
        )
        if vq["verified"]:
            return {
                "filing": filing_ref,
                "section": section_ref,
                "tok_offset": int(vq["tok_offset"]),
                "verbatim_quote": quote_str,
                "verified_in_raw": True,
            }

    # 2. Fallback across entire packed corpus (e.g. if FY year vs filing calendar year differed by 1)
    vq_full = verify_quote(corpus_text, quote_str, base_char_offset=0)
    if vq_full["verified"]:
        return {
            "filing": filing_ref,
            "section": section_ref,
            "tok_offset": int(vq_full["tok_offset"]),
            "verbatim_quote": quote_str,
            "verified_in_raw": True,
        }

    fallback_offset = int(anchor.get("tok_offset") or (matched_entry["tok_offset"] if matched_entry else 0))
    return {
        "filing": filing_ref,
        "section": section_ref,
        "tok_offset": fallback_offset,
        "verbatim_quote": quote_str,
        "verified_in_raw": False,
    }


def _build_cold_audit_prompt(bundle: dict[str, Any]) -> str:
    filings_summary = ", ".join(
        f"{f['form']} (filed {f['filing_date']}, tok_offset={f['tok_offset']})"
        for f in bundle["filings_packed"]
    )
    return (
        f"Conduct an institutional forensic multi-year narrative drift audit of {bundle['company']} "
        f"({bundle['ticker']}, CIK {bundle['cik']}) across all packed filings: {filings_summary}.\n\n"
        "Identify the 3 to 5 highest-severity forensic narrative drifts across years where comparing "
        "distant filings reveals material risk changes that chunked 128k RAG misses:\n"
        "  1. `silent_deletion`: A material risk factor, control warning, key customer/supplier dependency, "
        "covenant, or related-party disclosure present in an earlier filing that was quietly removed.\n"
        "  2. `accounting_policy_shift`: Changes in revenue recognition timing, reserve/allowance methodology, "
        "useful-life estimates, cost capitalization, or auditor/restatement events (Item 4.01 / 4.02 / 9A).\n"
        "  3. `risk_escalation`: Hypothetical boilerplate ('may adversely affect') mutating into realized harm "
        "('has occurred / we received subpoenas / material weakness identified').\n"
        "  4. `footnote_contradiction`: Footnote tables, commitments, or subsequent events contradicting "
        "MD&A headline narrative.\n\n"
        "CRITICAL VERBATIM QUOTE RULE:\n"
        "- Every `verbatim_quote` MUST be copied character-for-character (15 to 45 contiguous words) from the "
        "corpus text above so automated substring verification passes.\n"
        "- Do NOT insert `...` inside quotes; copy one contiguous sentence or clause.\n"
        "- For `silent_deletion` ONLY, if the disclosure was completely removed in the later filing, set "
        "`later_anchor.verbatim_quote` to `\"CONFIRMED_OMITTED\"` and name the exact later filing & section searched.\n\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "verified_drifts": [\n'
        "    {\n"
        '      "id": "DRIFT-1",\n'
        '      "headline": "Sharp 1-line forensic finding",\n'
        '      "drift_type": "silent_deletion | accounting_policy_shift | risk_escalation | footnote_contradiction",\n'
        '      "severity": "critical | high",\n'
        '      "earlier_anchor": {\n'
        '        "filing": "10-K (YYYY-MM-DD)",\n'
        '        "section": "Item 1A / Item 7 / Item 9A / Note X",\n'
        '        "verbatim_quote": "Exact contiguous 15-45 word quote copied verbatim from earlier filing"\n'
        "      },\n"
        '      "later_anchor": {\n'
        '        "filing": "10-K or 8-K (YYYY-MM-DD)",\n'
        '        "section": "Item 1A / Item 7 / Item 9A / Item 4.01 / Note X",\n'
        '        "verbatim_quote": "Exact contiguous 15-45 word quote copied verbatim from later filing (or CONFIRMED_OMITTED)"\n'
        "      },\n"
        '      "forensic_impact": "Plain-English explanation of what changed, material investor impact, and why chunked RAG misses it"\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def _normalize_and_verify_drifts(
    raw_drifts: list[dict[str, Any]],
    bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    allowed_types = {
        "silent_deletion",
        "accounting_policy_shift",
        "risk_escalation",
        "footnote_contradiction",
    }
    verified_list: list[dict[str, Any]] = []

    for idx, item in enumerate(raw_drifts, start=1):
        if not isinstance(item, dict):
            continue
        d_type = str(item.get("drift_type", "risk_escalation")).strip().lower()
        if d_type not in allowed_types:
            d_type = "risk_escalation"
        sev = str(item.get("severity", "high")).strip().lower()
        if sev not in ("critical", "high"):
            sev = "high"

        raw_earlier = item.get("earlier_anchor") or {}
        raw_later = item.get("later_anchor") or {}

        v_earlier = _verify_anchor(raw_earlier, bundle)
        v_later = _verify_anchor(
            raw_later,
            bundle,
            earlier_quote_for_omission=v_earlier.get("verbatim_quote", ""),
        )
        dist = abs(int(v_later["tok_offset"]) - int(v_earlier["tok_offset"]))

        verified_list.append(
            {
                "id": f"DRIFT-{idx}",
                "headline": str(item.get("headline", f"Forensic Narrative Drift #{idx}")).strip(),
                "drift_type": d_type,
                "severity": sev,
                "token_distance_bridged": dist,
                "earlier_anchor": v_earlier,
                "later_anchor": v_later,
                "forensic_impact": str(item.get("forensic_impact", "")).strip(),
            }
        )
    return verified_list


def audit_ticker(
    ticker: str,
    *,
    max_10k: int = 5,
    max_chars: int = MAX_CORPUS_CHARS,
    reasoning_effort: str = "high",
    include_warm_pass: bool = True,
    save_output: bool = True,
    audits_dir: Path = DEFAULT_AUDITS_DIR,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    force_refresh_edgar: bool = False,
) -> dict[str, Any]:
    """
    Run a full multi-year SEC EDGAR forensic drift audit on `ticker`:
      1. Fetch & clean 4-5 annual 10-Ks (+ Item 4.01/4.02 8-Ks) into `_edgar_cache/<TICKER>/`
      2. Stream cold multi-million-token pass on `subq-savant-1.4` with pinned `prompt_cache_key`
      3. Verify every verbatim quote against raw filing text (`verify_quote`) & compute exact `tok_offset`
      4. Optionally run a warm pass on the byte-identical prefix to repair any unverified quotes
         and record `99.9%+` warm prefix-cache telemetry
      5. Run `<1s`, `0`-output-token calibrated probability triage on `subq-snap-1.3` (`POST /v1/systemone`)
      6. Save schema-compliant JSON to `data/audits/<TICKER>.json`
    """
    bundle = fetch_and_pack_ticker(
        ticker,
        max_10k=max_10k,
        max_chars=max_chars,
        cache_root=cache_root,
        force_refresh=force_refresh_edgar,
    )
    prefix = build_pinned_prefix_messages(bundle)
    cache_key = bundle["prompt_cache_key"]

    cold_messages = prefix + [{"role": "user", "content": _build_cold_audit_prompt(bundle)}]
    cold_resp = stream_savant(
        cold_messages,
        prompt_cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=SAVANT_MAX_TOKENS,
    )
    parsed_cold = _extract_json_payload(cold_resp["content"])
    raw_drifts = parsed_cold.get("verified_drifts") or parsed_cold.get("drifts") or []
    drifts = _normalize_and_verify_drifts(raw_drifts, bundle)

    telemetry_warm: dict[str, Any] = {}
    if include_warm_pass:
        unverified_ids = [
            d["id"]
            for d in drifts
            if not (d["earlier_anchor"]["verified_in_raw"] and d["later_anchor"]["verified_in_raw"])
        ]
        if unverified_ids:
            repair_prompt = (
                "The following drift entries had quotes that failed exact character-for-character substring "
                f"verification against the corpus: {', '.join(unverified_ids)}.\n"
                "Re-emit the complete JSON `{\"verified_drifts\": [...]}` list, replacing any paraphrased or "
                "truncated `verbatim_quote` with an EXACT contiguous 15-40 word substring copied character-for-character "
                "from the `[FILING ...]` corpus above (or `CONFIRMED_OMITTED` for a deleted later disclosure):\n\n"
                f"{json.dumps({'verified_drifts': drifts}, indent=2)}"
            )
            warm_resp = stream_savant(
                prefix + [{"role": "user", "content": repair_prompt}],
                prompt_cache_key=cache_key,
                reasoning_effort="low",
                max_tokens=SAVANT_MAX_TOKENS,
            )
            telemetry_warm = warm_resp["telemetry"]
            try:
                repaired_json = _extract_json_payload(warm_resp["content"])
                repaired_raw = repaired_json.get("verified_drifts") or []
                if repaired_raw:
                    repaired_drifts = _normalize_and_verify_drifts(repaired_raw, bundle)
                    # Keep whichever version verified cleaner per drift
                    if sum(
                        int(d["earlier_anchor"]["verified_in_raw"]) + int(d["later_anchor"]["verified_in_raw"])
                        for d in repaired_drifts
                    ) >= sum(
                        int(d["earlier_anchor"]["verified_in_raw"]) + int(d["later_anchor"]["verified_in_raw"])
                        for d in drifts
                    ):
                        drifts = repaired_drifts
            except SubQEngineError:
                pass
        else:
            warm_check_prompt = (
                f"In 3 concise bullet points, summarize the single highest-conviction forensic red flag for "
                f"{bundle['ticker']} from these verified multi-year drifts, citing exact [FILING ...] dates."
            )
            warm_resp = stream_savant(
                prefix + [{"role": "user", "content": warm_check_prompt}],
                prompt_cache_key=cache_key,
                reasoning_effort="low",
                max_tokens=SAVANT_MAX_TOKENS,
            )
            telemetry_warm = warm_resp["telemetry"]

    snap_state = {
        "ticker": bundle["ticker"],
        "company": bundle["company"],
        "cik": bundle["cik"],
        "filings_packed": bundle["filings_packed"],
        "verified_drifts_summary": [
            {
                "id": d["id"],
                "headline": d["headline"],
                "drift_type": d["drift_type"],
                "severity": d["severity"],
                "token_distance_bridged": d["token_distance_bridged"],
                "earlier_filing": d["earlier_anchor"]["filing"],
                "earlier_quote": d["earlier_anchor"]["verbatim_quote"][:280],
                "later_filing": d["later_anchor"]["filing"],
                "later_quote": d["later_anchor"]["verbatim_quote"][:280],
                "forensic_impact": d["forensic_impact"][:360],
            }
            for d in drifts
        ],
    }
    snap_probabilities = triage_snap(snap_state)

    result: dict[str, Any] = {
        "ticker": bundle["ticker"],
        "company": bundle["company"],
        "cik": bundle["cik"],
        "prompt_cache_key": cache_key,
        "filings_packed": bundle["filings_packed"],
        "telemetry_cold": cold_resp["telemetry"],
        "telemetry_warm": telemetry_warm,
        "snap_probabilities": snap_probabilities,
        "verified_drifts": drifts,
    }

    if save_output:
        audits_dir.mkdir(parents=True, exist_ok=True)
        out_path = audits_dir / f"{bundle['ticker']}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result


def _extract_verified_citations_from_answer(answer_text: str, corpus_text: str) -> list[dict[str, Any]]:
    """Extract double-quoted excerpts (>=35 chars) from an interrogation answer and verify against corpus."""
    candidates = re.findall(r'"([^"\n]{35,450})"', answer_text)
    seen: set[str] = set()
    citations: list[dict[str, Any]] = []
    for quote in candidates:
        q_clean = quote.strip()
        if q_clean in seen:
            continue
        seen.add(q_clean)
        vq = verify_quote(corpus_text, q_clean)
        if vq["verified"]:
            citations.append(
                {
                    "quote": q_clean,
                    "tok_offset": vq["tok_offset"],
                    "verified_in_raw": True,
                }
            )
    return citations


def interrogate_cached(
    ticker: str,
    question: str,
    *,
    reasoning_effort: str = "low",
    max_10k: int = 5,
    max_chars: int = MAX_CORPUS_CHARS,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    on_delta: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """
    Ask a follow-up forensic question against the prefix-cached multi-year SEC filing corpus for `ticker`.
    Reuses the exact byte-identical 3-message prefix and `prompt_cache_key` for ~99.9%+ cache hits at $0.01/M.
    """
    q_clean = (question or "").strip()
    if not q_clean:
        raise ValueError("Question must be non-empty.")

    bundle = fetch_and_pack_ticker(
        ticker,
        max_10k=max_10k,
        max_chars=max_chars,
        cache_root=cache_root,
        force_refresh=False,
    )
    prefix = build_pinned_prefix_messages(bundle)
    cache_key = bundle["prompt_cache_key"]

    user_query = (
        f"Forensic Interrogation Question for {bundle['company']} ({bundle['ticker']}):\n"
        f"{q_clean}\n\n"
        "Instructions:\n"
        "- Answer directly and concisely using ONLY facts present in the packed SEC filings above.\n"
        "- Cite the specific `[FILING <FORM> | date=YYYY-MM-DD | tok_offset=N]` and section/note for every claim.\n"
        "- Include exact verbatim quotes in double quotes (\"...\") copied character-for-character from the filings."
    )

    resp = stream_savant(
        prefix + [{"role": "user", "content": user_query}],
        prompt_cache_key=cache_key,
        reasoning_effort=reasoning_effort,
        max_tokens=SAVANT_MAX_TOKENS,
        on_delta=on_delta,
    )
    verified_citations = _extract_verified_citations_from_answer(
        resp["content"], bundle["corpus_text"]
    )
    return {
        "ticker": bundle["ticker"],
        "company": bundle["company"],
        "cik": bundle["cik"],
        "question": q_clean,
        "answer": resp["content"],
        "reasoning": resp["reasoning"],
        "verified_citations": verified_citations,
        "telemetry": resp["telemetry"],
        "prompt_cache_key": cache_key,
    }
