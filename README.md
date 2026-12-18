# StoryDrift — 5-Year SEC 10-K & Footnote Redline Forensics (`SubQ Savant 1.4` + `Snap 1.3`)

**StoryDrift** fetches **4–6 consecutive years of full SEC `10-K`, `10-Q`, and Item `4.01`/`4.02` `8-K` filings** directly from live SEC EDGAR (zero API keys required), strips inline iXBRL noise while preserving footnote tables, and feeds the **entire multi-year filing history (`1.5M–3.5M` un-chunked tokens)** into **one single `subq-savant-1.4` request** (`4.19M` context), paired with `subq-snap-1.3` (`POST /v1/systemone`) for sub-second forensic red-flag probabilities.

**Why chunked RAG fails on SEC diligence:** Vector retrieval cannot retrieve a **silently deleted clause**. Detecting that management quietly deleted a 14-word control or risk sentence between FY2021 Note 14 and FY2024 Item 9A—or stretched server depreciation useful lives in footnotes while pitching margin expansion `1.5M–2.3M` tokens away—requires holding every filing in working attention simultaneously.

## Empirical Forensics Across 10 Flagship Public Companies (`50` Raw-EDGAR-Verified Drifts Across `664` Filings)

Every cited quote (and silent-deletion absence) across all **10 tickers (`SMCI`, `BA`, `NVDA`, `META`, `AAPL`, `AMD`, `INTC`, `TSLA`, `PLTR`, `CVNA`)** in [`data/verified_showcase.json`](data/verified_showcase.json) is **deterministically verified (`100 / 100` anchors) against raw SEC EDGAR HTML bytes (`SHA-256` anchored, `62.54M` total tokens bridged)**:

### Empirical Benchmark: `SubQ Savant 1.4` vs. `128k` / Top-10 BM25 Chunked RAG
In [`data/rag_vs_savant_benchmark.json`](data/rag_vs_savant_benchmark.json):
- **`98.0%` (`49 / 50` drifts)** span further than a `128,000`-token window (`mean = 1,250,870` tokens, `max = 2,302,726` tokens).
- **Top-10 500-char BM25 Chunked RAG misses `80.0%` (`40 / 50` drifts)** overall—and fails on **`100.0%` (`3 / 3`) of silently deleted SEC clauses** (`20.0%` RAG recall vs. **`100.0%` Savant 1.4 recall — `5.0x` higher recall**).

- **`SMCI` (Super Micro Computer · `1.59M` tok · `99.99%` cache hit):** Traced entity-level internal control representations across 4 annual `10-K`s + `8-K`s right up to Ernst & Young's COSO Principles 1 & 2 resignation, while CEO-brother related-party Ablecom purchases compounded from `$137.9M` to `$390.5M` (`Snap 1.3 P(auditor_distress) = 99.95%`).
- **`BA` (Boeing · `2.26M` tok bridged):** Connected FY2019 `"deliveries resume mid-2020"` timing assumptions directly to FAA-mandated 737 rate caps (`Δ 2,257,415` tokens bridged) and traced the 2021 DOJ DPA compliance pledge to the 2025 `$487.2M` breach penalty (`Δ 1,847,369` tokens).
- **`NVDA` (NVIDIA · `1.56M` tok bridged):** Caught customer concentration flipping from `"No customer >= 10%"` to **`36%` in two direct customers (`22% + 14%`)** in segment footnotes while MD&A pitched diversification, alongside a **43x** jump in supply commitments (`$9.0B -> $390B`).
- **`META` (Meta Platforms · `1.55M` tok bridged):** Surfaced off-balance-sheet uncommenced data-center leases jumping **35x (`$9.96B -> $355.73B`)** alongside server useful-life extensions cutting FY2025 depreciation by `$2.92B` (`+$1.00` EPS).
- **`INTC` (Intel · `1.00M` tok bridged):** Linked equipment depreciation life extensions in footnotes with the mutation from confident node roadmaps to an explicit warning to pause/discontinue Intel 14A without an external customer.
- **`AAPL` (Apple) & `AMD` (`2.02M` tok · `99.99%` cache hit):** Traced Apple's EU DMA / App Store regulatory and Greater China supply-chain risk mutations across 5 years, and caught AMD's silent deletion of the FY2020 GLOBALFOUNDRIES microprocessor exclusivity clause alongside export-control escalations from generic tariff boilerplate to an `~$800M` MI308 licensing charge (`Δ 1,683,276` tokens).
- **`CVNA`, `TSLA`, `PLTR`:** Full 5-year verified related-party securitization footnotes (`CVNA`), FSD deferred-revenue & autonomy risk mutations (`TSLA`), and SPAC investee revenue-recognition reassessments (`PLTR`).

## How StoryDrift Uses SubQ Savant 1.4 & Snap 1.3

1. **Zero-Key SEC EDGAR Megacontext Packer (`storydrift/edgar.py`):** Downloads multi-year filings from `data.sec.gov`, strips iXBRL bloat, tags exact `[FILING <FORM> | date=YYYY-MM-DD | tok_offset=N]` anchors, and verifies verbatim quotes against raw filing bytes.
2. **System-1 Forensic Triage (`subq-snap-1.3` via `POST /v1/systemone`):** Computes zero-output-token probabilities (`silent_disclosure_deletion`, `internal_control_or_auditor_distress`, `footnote_contradiction`, `accounting_policy_or_revenue_shift`).
3. **System-2 Byte-Pinned Prefix Cache (`subq-savant-1.4`):** Cold prefill pins up to `3.5M` tokens via `prompt_cache_key` + `x-session-id`; follow-up analyst interrogations hit **99.98%–99.99% cache** (`~21–28s` warm TTFT for `~$0.02`, **159x cheaper** than `$2/M` dense models).

## Quickstart

```bash
pip install -r requirements.txt
export SUBQ_API_KEY="your_subq_api_key"

# Verify Top-4 multi-year SEC SHA-256 receipts (SMCI, Boeing, NVIDIA, AMD) + live EDGAR check in 1 command
python scripts/verify_top3_sec_live.py --fetch-live

# Launch Bloomberg-style 5-Year SEC Redline Terminal on http://127.0.0.1:8820
python -m storydrift serve --port 8820

# Run a live 5-year SEC EDGAR forensic audit on any US stock ticker
python -m storydrift audit --ticker AAPL --effort high
```

## License

MIT
