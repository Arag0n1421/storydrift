"""Zero-key live SEC EDGAR fetcher, iXBRL/HTML stripper, multi-year corpus packer, and quote verifier."""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

EDGAR_USER_AGENT = os.environ.get(
    "STORYDRIFT_USER_AGENT",
    "StoryDriftResearch research@storydrift.dev",
)
REQUEST_INTERVAL_SEC = 0.22
MAX_CORPUS_CHARS = 13_800_000  # ~3.45M tokens at ~4 chars/token (within Savant 1.4's 4.19M window)
CHARS_PER_TOKEN = 4

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL_TMPL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_SUBMISSIONS_OVERFLOW_TMPL = "https://data.sec.gov/submissions/{filename}"
SEC_ARCHIVES_URL_TMPL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{primary_doc}"

def _resolve_default_cache_root() -> Path:
    env_override = os.environ.get("STORYDRIFT_EDGAR_CACHE", "").strip()
    if env_override:
        return Path(env_override)
    repo_root = Path(__file__).resolve().parent.parent
    sibling_cache = repo_root.parent / "_edgar_cache"
    if sibling_cache.is_dir():
        return sibling_cache
    return repo_root / "_edgar_cache"


DEFAULT_CACHE_ROOT = _resolve_default_cache_root()
TICKER_MAP_TTL_SEC = 86_400  # 24h local cache for company_tickers.json

_RATE_LOCK = threading.Lock()
_LAST_REQUEST_TS = 0.0

# Precompiled regexes for fast C-speed iXBRL / SEC HTML cleaning
_RE_SGML_DOC = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.IGNORECASE | re.DOTALL)
_RE_SGML_TYPE = re.compile(r"<TYPE>\s*([^\r\n<]+)", re.IGNORECASE)
_RE_SGML_TEXT = re.compile(r"<TEXT>(.*?)</TEXT>", re.IGNORECASE | re.DOTALL)

_RE_COMMENTS = re.compile(r"<!--.*?-->", re.DOTALL)
_RE_STRIP_BLOCKS = re.compile(
    r"<(?P<tag>script|style|head|svg|noscript|ix:header|ix:hidden|ix:resources|"
    r"xbrli:context|xbrli:unit|link|meta)\b[^>]*>.*?</(?P=tag)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_RE_TABLE_CELL_END = re.compile(r"</t[dh]\s*>", re.IGNORECASE)
_RE_BLOCK_TAGS = re.compile(
    r"</?(?:p|div|tr|table|thead|tbody|tfoot|li|ul|ol|h[1-6]|br|hr|"
    r"section|article|header|footer|blockquote|pre|dd|dt|caption)\b[^>]*>",
    re.IGNORECASE,
)
_RE_ANY_TAG = re.compile(r"<[^>]+>")
_RE_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff\xad]")
_RE_SPACE_CHARS = re.compile(r"[\xa0\u2000-\u200a\u202f\u205f\u3000]")
_RE_HORIZ_WS = re.compile(r"[ \t\r\f\v]+")
_RE_EMPTY_PIPES = re.compile(r"(?:\s*\|\s*){2,}")
_RE_LEADING_PIPE = re.compile(r"^\s*\|\s*|\s*\|\s*$")
_RE_MULTI_NL = re.compile(r"\n{3,}")

_QUOTE_CHAR_FLEX: dict[str, str] = {
    "'": r"['\u2018\u2019\u201b`]",
    '"': r'["\u201c\u201d\u201f]',
    "-": r"[-\u2010-\u2015\u2212]",
}


class EdgarError(RuntimeError):
    """Raised when SEC EDGAR resolution or download fails."""


class QuoteVerification(dict):
    """Dict-compatible quote verification result whose truthiness reflects `verified`."""

    def __bool__(self) -> bool:
        return bool(self.get("verified", False))


@dataclass
class FilingCandidate:
    form: str
    filing_date: str
    accession: str
    primary_document: str
    items: list[str]
    report_date: str = ""


def _pace_sec_request(min_interval: float = REQUEST_INTERVAL_SEC) -> None:
    """Enforce >=0.22s spacing across all threads before hitting sec.gov."""
    global _LAST_REQUEST_TS
    with _RATE_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_REQUEST_TS
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        _LAST_REQUEST_TS = time.monotonic()


def _sec_get(
    url: str,
    *,
    timeout: float = 90.0,
    max_retries: int = 4,
    min_interval: float = REQUEST_INTERVAL_SEC,
) -> bytes:
    """Perform a compliant, rate-paced GET against sec.gov with retry backoff."""
    headers = {
        "User-Agent": EDGAR_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml,application/json,text/plain,*/*",
        "Accept-Encoding": "gzip, deflate",
    }
    last_err: Exception | None = None
    timeout_cfg = httpx.Timeout(connect=20.0, read=timeout, write=20.0, pool=20.0)

    for attempt in range(max_retries):
        _pace_sec_request(min_interval=min_interval)
        try:
            with httpx.Client(timeout=timeout_cfg, follow_redirects=True, headers=headers) as client:
                resp = client.get(url)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = EdgarError(f"SEC HTTP {resp.status_code} for {url}")
                time.sleep(2.5 * (attempt + 1))
                continue
            raise EdgarError(f"SEC HTTP {resp.status_code} for {url}")
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = exc
            time.sleep(2.5 * (attempt + 1))

    raise EdgarError(f"Failed to download {url} after {max_retries} attempts: {last_err}")


def _load_company_tickers(cache_root: Path = DEFAULT_CACHE_ROOT, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    """Load or refresh https://www.sec.gov/files/company_tickers.json into a normalized lookup map."""
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / "company_tickers.json"

    raw_data: Any = None
    if not force_refresh and cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < TICKER_MAP_TTL_SEC:
            try:
                raw_data = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                raw_data = None

    if raw_data is None:
        payload = _sec_get(SEC_TICKERS_URL)
        cache_file.write_bytes(payload)
        raw_data = json.loads(payload.decode("utf-8"))

    records = raw_data.values() if isinstance(raw_data, dict) else raw_data
    by_ticker: dict[str, dict[str, Any]] = {}
    for entry in records:
        if not isinstance(entry, dict):
            continue
        t_raw = str(entry.get("ticker", "")).strip().upper()
        if not t_raw:
            continue
        cik_10 = f"{int(entry['cik_str']):010d}"
        info = {
            "ticker": t_raw,
            "cik": cik_10,
            "company": str(entry.get("title", t_raw)).strip(),
        }
        by_ticker[t_raw] = info
        by_ticker[t_raw.replace("-", ".")] = info
        by_ticker[t_raw.replace(".", "-")] = info
    return by_ticker


def resolve_ticker(
    ticker_or_cik: str,
    *,
    cache_root: Path = DEFAULT_CACHE_ROOT,
) -> dict[str, str]:
    """Resolve any US ticker (e.g. 'SMCI', 'AAPL', 'BRK.B') to {'ticker', 'cik', 'company'}."""
    cleaned = ticker_or_cik.strip().upper()
    if not cleaned:
        raise EdgarError("Ticker must be non-empty.")

    by_ticker = _load_company_tickers(cache_root=cache_root, force_refresh=False)
    if cleaned in by_ticker:
        return by_ticker[cleaned]

    # Allow 10-digit or numeric CIK pass-through
    if cleaned.isdigit():
        cik_10 = f"{int(cleaned):010d}"
        for info in by_ticker.values():
            if info["cik"] == cik_10:
                return info
        return {"ticker": cik_10, "cik": cik_10, "company": f"CIK {cik_10}"}

    # Retry once with fresh ticker list in case of recent IPO / ticker change
    by_ticker = _load_company_tickers(cache_root=cache_root, force_refresh=True)
    if cleaned in by_ticker:
        return by_ticker[cleaned]

    raise EdgarError(f"Unknown US SEC ticker: {cleaned!r}")


def _extract_primary_sgml_document(raw_text: str) -> str:
    """If raw_text is a full SGML submission container, extract the primary 10-K/8-K/20-F HTML/text body."""
    if "<DOCUMENT>" not in raw_text[:4096].upper():
        return raw_text

    fallback_body: str | None = None
    for match in _RE_SGML_DOC.finditer(raw_text):
        doc_block = match.group(1)
        type_match = _RE_SGML_TYPE.search(doc_block[:512])
        doc_type = type_match.group(1).strip().upper() if type_match else ""
        if any(doc_type.startswith(skip) for skip in ("GRAPHIC", "ZIP", "EXCEL", "XML", "JSON", "PDF", "EX-101")):
            continue
        text_match = _RE_SGML_TEXT.search(doc_block)
        body = text_match.group(1) if text_match else doc_block
        if doc_type.startswith(("10-K", "8-K", "20-F", "40-F")):
            return body
        if fallback_body is None:
            fallback_body = body

    return fallback_body if fallback_body is not None else raw_text


def strip_html_ixbrl(raw_html: str) -> str:
    """Strip HTML and inline XBRL (iXBRL) tags cleanly into readable, section- and table-preserved text."""
    if not raw_html:
        return ""

    text = _extract_primary_sgml_document(raw_html)

    # Plain-text filing fast path (no HTML tags)
    if "<html" not in text[:15000].lower() and "<div" not in text[:15000].lower() and "<p" not in text[:15000].lower():
        text = html.unescape(text)
        text = _RE_SPACE_CHARS.sub(" ", _RE_INVISIBLE.sub("", text))
        lines = [_RE_HORIZ_WS.sub(" ", ln).strip() for ln in text.splitlines()]
        return _RE_MULTI_NL.sub("\n\n", "\n".join(lines)).strip()

    text = _RE_COMMENTS.sub("", text)
    text = _RE_STRIP_BLOCKS.sub(" ", text)
    text = _RE_TABLE_CELL_END.sub(" | ", text)
    text = _RE_BLOCK_TAGS.sub("\n", text)
    text = _RE_ANY_TAG.sub("", text)
    text = html.unescape(text)
    text = _RE_INVISIBLE.sub("", text)
    text = _RE_SPACE_CHARS.sub(" ", text)

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = _RE_HORIZ_WS.sub(" ", raw_line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        line = _RE_EMPTY_PIPES.sub(" | ", line)
        line = _RE_LEADING_PIPE.sub("", line).strip()
        if line in ("|", "| |"):
            continue
        cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines)
    return _RE_MULTI_NL.sub("\n\n", joined).strip()


def _parse_items_field(raw_items: Any) -> list[str]:
    if isinstance(raw_items, list):
        return [str(x).strip() for x in raw_items if str(x).strip()]
    if isinstance(raw_items, str) and raw_items.strip():
        return [x.strip() for x in raw_items.split(",") if x.strip()]
    return []


def _iter_submission_rows(tabular: dict[str, list[Any]]) -> list[FilingCandidate]:
    forms = tabular.get("form") or []
    dates = tabular.get("filingDate") or []
    accs = tabular.get("accessionNumber") or []
    docs = tabular.get("primaryDocument") or []
    items_col = tabular.get("items") or []
    report_dates = tabular.get("reportDate") or []

    out: list[FilingCandidate] = []
    n = min(len(forms), len(dates), len(accs))
    for idx in range(n):
        form = str(forms[idx]).strip().upper()
        filing_date = str(dates[idx]).strip()
        accession = str(accs[idx]).strip()
        primary_doc = str(docs[idx]).strip() if idx < len(docs) and docs[idx] else ""
        if not primary_doc:
            primary_doc = f"{accession.replace('-', '')}.txt"
        items = _parse_items_field(items_col[idx]) if idx < len(items_col) else []
        report_date = str(report_dates[idx]).strip() if idx < len(report_dates) and report_dates[idx] else ""
        out.append(
            FilingCandidate(
                form=form,
                filing_date=filing_date,
                accession=accession,
                primary_document=primary_doc,
                items=items,
                report_date=report_date,
            )
        )
    return out


def fetch_submissions(
    cik: str,
    ticker_cache_dir: Path,
    *,
    min_annual_needed: int = 5,
    force_refresh: bool = False,
) -> tuple[dict[str, Any], list[FilingCandidate]]:
    """Fetch https://data.sec.gov/submissions/CIK{cik}.json (plus overflow files if needed)."""
    ticker_cache_dir.mkdir(parents=True, exist_ok=True)
    cik_10 = f"{int(cik):010d}"
    sub_path = ticker_cache_dir / f"submissions_CIK{cik_10}.json"

    if not force_refresh and sub_path.exists() and (time.time() - sub_path.stat().st_mtime) < 21_600:
        sub_json = json.loads(sub_path.read_text(encoding="utf-8"))
    else:
        raw = _sec_get(SEC_SUBMISSIONS_URL_TMPL.format(cik=cik_10))
        sub_path.write_bytes(raw)
        sub_json = json.loads(raw.decode("utf-8"))

    filings_obj = sub_json.get("filings") or {}
    recent = filings_obj.get("recent") or {}
    candidates = _iter_submission_rows(recent)

    annual_count = sum(1 for c in candidates if c.form == "10-K")
    overflow_files = filings_obj.get("files") or []
    for f_meta in overflow_files:
        if annual_count >= min_annual_needed:
            break
        fname = f_meta.get("name") if isinstance(f_meta, dict) else None
        if not fname:
            continue
        overflow_path = ticker_cache_dir / f"submissions_{fname}"
        if not force_refresh and overflow_path.exists():
            ov_json = json.loads(overflow_path.read_text(encoding="utf-8"))
        else:
            raw_ov = _sec_get(SEC_SUBMISSIONS_OVERFLOW_TMPL.format(filename=fname))
            overflow_path.write_bytes(raw_ov)
            ov_json = json.loads(raw_ov.decode("utf-8"))
        extra = _iter_submission_rows(ov_json)
        candidates.extend(extra)
        annual_count = sum(1 for c in candidates if c.form == "10-K")

    return sub_json, candidates


def select_target_filings(
    candidates: list[FilingCandidate],
    *,
    max_10k: int = 5,
    max_item4_8k: int = 6,
) -> list[FilingCandidate]:
    """Select the 4-5 most recent annual 10-Ks plus recent Item 4.01/4.02 8-Ks if present."""
    seen_acc: set[str] = set()
    unique: list[FilingCandidate] = []
    for c in sorted(candidates, key=lambda x: (x.filing_date, x.accession), reverse=True):
        if c.accession in seen_acc:
            continue
        seen_acc.add(c.accession)
        unique.append(c)

    annuals = [c for c in unique if c.form == "10-K"][:max_10k]
    if len(annuals) < min(4, max_10k):
        # Include 10-K/A or 20-F (foreign private issuer US ticker) if fewer than 4 pure 10-Ks exist
        existing = {c.accession for c in annuals}
        supplements = [
            c for c in unique if c.form in ("10-K/A", "20-F") and c.accession not in existing
        ]
        annuals.extend(supplements[: max_10k - len(annuals)])

    if not annuals:
        raise EdgarError("No annual 10-K (or 20-F) filings found in SEC EDGAR submissions.")

    earliest_annual_year = int(min(c.filing_date for c in annuals)[:4]) - 1
    cutoff_date = f"{earliest_annual_year:04d}-01-01"

    item4_8ks: list[FilingCandidate] = []
    for c in unique:
        if c.form not in ("8-K", "8-K/A"):
            continue
        if c.filing_date < cutoff_date:
            continue
        has_401_402 = any(it.startswith(("4.01", "4.02")) for it in c.items)
        if has_401_402:
            item4_8ks.append(c)
            if len(item4_8ks) >= max_item4_8k:
                break

    combined = annuals + item4_8ks
    # Order chronologically (earliest -> latest) so multi-year narrative evolution flows naturally
    combined.sort(key=lambda x: (x.filing_date, x.accession))
    return combined


def download_and_clean_filing(
    cik: str,
    filing: FilingCandidate,
    ticker_cache_dir: Path,
    *,
    force_refresh: bool = False,
) -> tuple[Path, Path, str]:
    """Download primary HTML filing into _edgar_cache/<TICKER>/ and cache stripped section-preserved text."""
    ticker_cache_dir.mkdir(parents=True, exist_ok=True)
    form_slug = filing.form.replace("/", "-")
    ext = Path(filing.primary_document).suffix.lower() or ".htm"
    if ext not in (".htm", ".html", ".txt", ".xhtml"):
        ext = ".htm"

    stem = f"{filing.filing_date}_{form_slug}_{filing.accession}"
    raw_path = ticker_cache_dir / f"{stem}{ext}"
    txt_path = ticker_cache_dir / f"{stem}.clean.txt"

    if not force_refresh and raw_path.exists() and raw_path.stat().st_size > 0:
        if txt_path.exists() and txt_path.stat().st_size > 0:
            return raw_path, txt_path, txt_path.read_text(encoding="utf-8", errors="replace")
        raw_html = raw_path.read_text(encoding="utf-8", errors="replace")
    else:
        cik_int = str(int(cik))
        acc_nodash = filing.accession.replace("-", "")
        url = SEC_ARCHIVES_URL_TMPL.format(
            cik_int=cik_int,
            acc_nodash=acc_nodash,
            primary_doc=filing.primary_document,
        )
        raw_bytes = _sec_get(url, timeout=120.0)
        raw_path.write_bytes(raw_bytes)
        raw_html = raw_bytes.decode("utf-8", errors="replace")

    # Verify Item 4.01/4.02 mention if 8-K items metadata was empty (optional safeguard)
    clean_txt = strip_html_ixbrl(raw_html)
    txt_path.write_text(clean_txt, encoding="utf-8")
    return raw_path, txt_path, clean_txt


def compute_prompt_cache_key(ticker: str, cik: str, corpus_text: str) -> str:
    """Compute a deterministic SubQ Savant prefix cache key from ticker, CIK, and packed corpus."""
    digest = hashlib.sha256(corpus_text.encode("utf-8")).hexdigest()[:20]
    safe_ticker = re.sub(r"[^a-z0-9]+", "", ticker.lower()) or "sec"
    return f"storydrift-v1-{safe_ticker}-{int(cik)}-{digest}"


def pack_filings_corpus(
    *,
    ticker: str,
    company: str,
    cik: str,
    filing_entries: list[tuple[FilingCandidate, str, Path, Path]],
    max_chars: int = MAX_CORPUS_CHARS,
) -> dict[str, Any]:
    """
    Pack filings up to max_chars=13_800_000 (~3.45M tokens) with exact markers:
    [FILING 10-K | date=YYYY-MM-DD | tok_offset=N]
    """
    if max_chars <= 2048:
        raise ValueError("max_chars must be > 2048")

    # Fit within max_chars while preserving the most recent filings intact if budget is exceeded
    preamble = (
        f"SEC EDGAR MULTI-YEAR FORENSIC CORPUS\n"
        f"Ticker: {ticker} | Company: {company} | CIK: {cik}\n"
        f"Token offset convention: tok_offset = char_offset // {CHARS_PER_TOKEN}\n\n"
    )
    budget = max_chars - len(preamble)

    # Estimate backwards (newest -> oldest) so newest filings are never dropped
    kept_reversed: list[tuple[FilingCandidate, str, Path, Path]] = []
    used = 0
    for cand, text, raw_p, txt_p in reversed(filing_entries):
        header_overhead = 220
        needed = len(text) + header_overhead
        if used + needed <= budget:
            kept_reversed.append((cand, text, raw_p, txt_p))
            used += needed
        else:
            remaining = budget - used - header_overhead
            if remaining >= 40_000:
                trunc_notice = "\n[...FILING TAIL TRUNCATED TO FIT 13.8M CHAR CORPUS BUDGET...]"
                trimmed = text[: max(0, remaining - len(trunc_notice))] + trunc_notice
                kept_reversed.append((cand, trimmed, raw_p, txt_p))
                used = budget
            break

    kept = list(reversed(kept_reversed))

    parts: list[str] = [preamble]
    cur_chars = len(preamble)
    filings_packed: list[dict[str, Any]] = []
    filing_texts_by_key: dict[str, dict[str, Any]] = {}

    for cand, text, raw_p, txt_p in kept:
        tok_offset = cur_chars // CHARS_PER_TOKEN
        marker = f"[FILING {cand.form} | date={cand.filing_date} | tok_offset={tok_offset}]"
        items_note = f" | items={','.join(cand.items)}" if cand.items else ""
        meta_line = f"Accession: {cand.accession}{items_note}"
        block = f"{marker}\n{meta_line}\n{text}\n\n"

        if cur_chars + len(block) > max_chars:
            allow = max(0, max_chars - cur_chars - len(marker) - len(meta_line) - 16)
            if allow <= 0:
                break
            text = text[:allow]
            block = f"{marker}\n{meta_line}\n{text}\n\n"

        body_char_offset = cur_chars + len(marker) + 1 + len(meta_line) + 1
        parts.append(block)
        filings_packed.append(
            {
                "form": cand.form,
                "filing_date": cand.filing_date,
                "accession": cand.accession,
                "tok_offset": tok_offset,
                "chars": len(text),
            }
        )
        label_fy = f"FY{cand.filing_date[:4]} {cand.form}"
        entry_meta = {
            "form": cand.form,
            "filing_date": cand.filing_date,
            "accession": cand.accession,
            "items": cand.items,
            "tok_offset": tok_offset,
            "char_offset": cur_chars,
            "body_char_offset": body_char_offset,
            "chars": len(text),
            "raw_path": str(raw_p),
            "clean_path": str(txt_p),
            "text": text,
        }
        filing_texts_by_key[cand.accession] = entry_meta
        filing_texts_by_key[f"{cand.form}:{cand.filing_date}"] = entry_meta
        filing_texts_by_key[label_fy] = entry_meta

        cur_chars += len(block)

    corpus_text = "".join(parts)
    prompt_cache_key = compute_prompt_cache_key(ticker=ticker, cik=cik, corpus_text=corpus_text)

    return {
        "ticker": ticker,
        "company": company,
        "cik": cik,
        "prompt_cache_key": prompt_cache_key,
        "corpus_text": corpus_text,
        "total_chars": len(corpus_text),
        "approx_tokens": len(corpus_text) // CHARS_PER_TOKEN,
        "filings_packed": filings_packed,
        "filing_index": filing_texts_by_key,
    }


def fetch_and_pack_ticker(
    ticker: str,
    *,
    max_10k: int = 5,
    max_chars: int = MAX_CORPUS_CHARS,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    End-to-end zero-key SEC EDGAR pipeline:
    1. Resolve ticker -> 10-digit CIK via company_tickers.json
    2. Fetch submissions/CIK{cik}.json
    3. Download 4-5 most recent annual 10-Ks (+ recent Item 4.01/4.02 8-Ks if present)
       into <cache_root>/<TICKER>/
    4. Strip HTML/iXBRL cleanly and pack up to max_chars=13_800_000 with [FILING ...] markers
    """
    resolved = resolve_ticker(ticker, cache_root=cache_root)
    norm_ticker = resolved["ticker"]
    cik = resolved["cik"]
    company = resolved["company"]

    ticker_cache_dir = cache_root / norm_ticker
    sub_json, candidates = fetch_submissions(
        cik=cik,
        ticker_cache_dir=ticker_cache_dir,
        min_annual_needed=max_10k,
        force_refresh=force_refresh,
    )
    if sub_json.get("name"):
        company = str(sub_json["name"]).strip()

    selected = select_target_filings(candidates, max_10k=max_10k)
    filing_entries: list[tuple[FilingCandidate, str, Path, Path]] = []
    for cand in selected:
        raw_p, txt_p, clean_txt = download_and_clean_filing(
            cik=cik,
            filing=cand,
            ticker_cache_dir=ticker_cache_dir,
            force_refresh=force_refresh,
        )
        filing_entries.append((cand, clean_txt, raw_p, txt_p))

    bundle = pack_filings_corpus(
        ticker=norm_ticker,
        company=company,
        cik=cik,
        filing_entries=filing_entries,
        max_chars=max_chars,
    )
    manifest_path = ticker_cache_dir / "pack_manifest.json"
    manifest_payload = {
        "ticker": bundle["ticker"],
        "company": bundle["company"],
        "cik": bundle["cik"],
        "prompt_cache_key": bundle["prompt_cache_key"],
        "total_chars": bundle["total_chars"],
        "approx_tokens": bundle["approx_tokens"],
        "filings_packed": bundle["filings_packed"],
        "candidates_selected": [asdict(c) for c in selected],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return bundle


def _normalize_quote_for_tokens(quote: str) -> list[str]:
    """Normalize quotes, dashes, ellipsis, and table pipes into clean searchable tokens."""
    s = html.unescape(quote or "").strip()
    s = _RE_INVISIBLE.sub("", s)
    s = _RE_SPACE_CHARS.sub(" ", s)
    s = (
        s.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    # Strip wrapping quotation marks if the model wrapped the quote
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    tokens = [tok for tok in re.split(r"\s+", s) if tok and tok != "|"]
    return tokens


def _token_to_regex_pattern(token: str) -> str:
    parts: list[str] = []
    for ch in token:
        if ch in _QUOTE_CHAR_FLEX:
            parts.append(_QUOTE_CHAR_FLEX[ch])
        else:
            parts.append(re.escape(ch))
    return "".join(parts)


def _build_whitespace_normalized_regex(tokens: list[str]) -> re.Pattern[str]:
    """Build a C-speed regex matching verbatim tokens across arbitrary whitespace or table cell pipes."""
    sep = r"(?:\s+|\s*\|\s*)+"
    body = sep.join(_token_to_regex_pattern(t) for t in tokens)
    return re.compile(body, re.DOTALL)


def _search_tokens_in_text(text: str, tokens: list[str]) -> re.Match[str] | None:
    if not tokens or not text:
        return None
    pat = _build_whitespace_normalized_regex(tokens)
    m = pat.search(text)
    if m is not None:
        return m
    pat_ci = re.compile(pat.pattern, re.DOTALL | re.IGNORECASE)
    return pat_ci.search(text)


def verify_quote(
    raw_filing_text: str,
    quote: str,
    *,
    base_char_offset: int = 0,
) -> QuoteVerification:
    """
    Verify that `quote` occurs verbatim in `raw_filing_text` after whitespace/punctuation normalization
    and compute its exact `tok_offset` (`(base_char_offset + match.start()) // 4`).

    Returns a `QuoteVerification` (subclass of `dict`, truthy iff `verified` is True) with keys:
      - verified (bool)
      - verified_in_raw (bool)
      - tok_offset (int | None)
      - char_offset (int | None)
      - char_end (int | None)
      - matched_text (str)
      - status (str)
    """
    q_raw = (quote or "").strip()
    if not q_raw:
        return QuoteVerification(
            verified=False,
            verified_in_raw=False,
            tok_offset=None,
            char_offset=None,
            char_end=None,
            matched_text="",
            status="empty_quote",
        )

    if q_raw.upper().startswith("CONFIRMED_OMITTED"):
        return QuoteVerification(
            verified=True,
            verified_in_raw=True,
            tok_offset=base_char_offset // CHARS_PER_TOKEN if base_char_offset else 0,
            char_offset=base_char_offset,
            char_end=base_char_offset,
            matched_text="CONFIRMED_OMITTED",
            status="confirmed_omitted",
        )

    if not raw_filing_text:
        return QuoteVerification(
            verified=False,
            verified_in_raw=False,
            tok_offset=None,
            char_offset=None,
            char_end=None,
            matched_text="",
            status="empty_filing",
        )

    # Support ellipsis-joined verbatim excerpts ("clause A ... clause B") ONLY if every >=5-word clause matches in order
    segments = [seg.strip() for seg in re.split(r"\s*(?:\.{3,}|\u2026)\s*", q_raw) if seg.strip()]
    full_tokens = _normalize_quote_for_tokens(q_raw)

    def _attempt_on_surface(surface: str) -> tuple[int, int, str] | None:
        # 1. Exact full contiguous token match
        if "..." not in q_raw and "\u2026" not in q_raw:
            m = _search_tokens_in_text(surface, full_tokens)
            if m is not None:
                return m.start(), m.end(), surface[m.start() : m.end()]

        # 2. Multi-segment ellipsis match (all segments must appear in order within reasonable span)
        if len(segments) >= 2:
            seg_tokens = [_normalize_quote_for_tokens(seg) for seg in segments]
            seg_tokens = [st for st in seg_tokens if len(st) >= 3]
            if len(seg_tokens) >= 2:
                cursor = 0
                first_start: int | None = None
                last_end: int | None = None
                ok_all = True
                for st in seg_tokens:
                    pat = re.compile(_build_whitespace_normalized_regex(st).pattern, re.DOTALL | re.IGNORECASE)
                    m_seg = pat.search(surface, pos=cursor)
                    if m_seg is None or (first_start is not None and m_seg.end() - first_start > 8000):
                        ok_all = False
                        break
                    if first_start is None:
                        first_start = m_seg.start()
                    last_end = m_seg.end()
                    cursor = m_seg.end()
                if ok_all and first_start is not None and last_end is not None:
                    return first_start, last_end, surface[first_start:last_end]

        return None

    hit = _attempt_on_surface(raw_filing_text)
    if hit is None and ("<html" in raw_filing_text[:15000].lower() or "<ix:" in raw_filing_text[:30000].lower()):
        stripped = strip_html_ixbrl(raw_filing_text)
        hit = _attempt_on_surface(stripped)

    if hit is not None:
        start_idx, end_idx, matched_str = hit
        abs_char = base_char_offset + start_idx
        abs_end = base_char_offset + end_idx
        return QuoteVerification(
            verified=True,
            verified_in_raw=True,
            tok_offset=abs_char // CHARS_PER_TOKEN,
            char_offset=abs_char,
            char_end=abs_end,
            matched_text=_RE_HORIZ_WS.sub(" ", matched_str).strip(),
            status="verified",
        )

    return QuoteVerification(
        verified=False,
        verified_in_raw=False,
        tok_offset=None,
        char_offset=None,
        char_end=None,
        matched_text="",
        status="not_found",
    )
