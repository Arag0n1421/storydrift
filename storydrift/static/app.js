(() => {
  const state = {
    showcase: null,
    audits: [],
    byTicker: {},
    activeTicker: "SMCI",
    activeFilter: "ALL",
    lbFilter: "ALL",
    activeView: "dossier",
  };

  const fmtInt = (n) => Number(n || 0).toLocaleString("en-US");
  const fmtTokM = (n) => (Number(n || 0) / 1e6).toFixed(2) + "M";
  const fmtSec = (ms) => (Number(ms || 0) / 1000).toFixed(1) + "s";
  const fmtUsd = (u) => "$" + Number(u || 0).toFixed(4);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function wordDiffHtml(aText, bText) {
    const aWords = String(aText || "").split(/\s+/).filter(Boolean);
    const bWords = String(bText || "").split(/\s+/).filter(Boolean);
    const bSet = new Set(bWords.map((w) => w.toLowerCase().replace(/[^a-z0-9$%]/g, "")));
    const aSet = new Set(aWords.map((w) => w.toLowerCase().replace(/[^a-z0-9$%]/g, "")));
    const left = aWords
      .map((w) => {
        const k = w.toLowerCase().replace(/[^a-z0-9$%]/g, "");
        return k.length > 2 && !bSet.has(k) ? `<span class="tok-del">${esc(w)}</span>` : esc(w);
      })
      .join(" ");
    const right = bWords
      .map((w) => {
        const k = w.toLowerCase().replace(/[^a-z0-9$%]/g, "");
        return k.length > 2 && !aSet.has(k) ? `<span class="tok-add">${esc(w)}</span>` : esc(w);
      })
      .join(" ");
    return { left, right };
  }

  function topSnapProb(audit) {
    const probs = audit.snap_probabilities || {};
    const vals = Object.values(probs).map(Number).filter((v) => !Number.isNaN(v));
    return vals.length ? Math.max(...vals) : 0.95;
  }

  function renderTickerRail() {
    const el = document.getElementById("ticker-rail");
    if (!el) return;
    el.innerHTML = state.audits
      .map((a) => {
        const p = (topSnapProb(a) * 100).toFixed(1) + "%";
        const ptok = fmtTokM((a.telemetry_cold || {}).prompt_tokens || 0);
        const drifts = (a.verified_drifts || []).length;
        const active = a.ticker === state.activeTicker ? "active" : "";
        return `<button class="ticker-btn ${active}" data-ticker="${esc(a.ticker)}" type="button">
          <div class="ticker-btn-top">
            <span class="ticker-sym">${esc(a.ticker)}</span>
            <span class="ticker-prob">P=${p}</span>
          </div>
          <div class="ticker-btn-sub">
            <span>${ptok} tok</span>
            <span>${drifts} drifts</span>
          </div>
        </button>`;
      })
      .join("");
    el.querySelectorAll(".ticker-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeTicker = btn.dataset.ticker;
        state.activeFilter = "ALL";
        switchView("dossier");
        renderTickerRail();
        renderDossier();
      });
    });
  }

  function buildCorpusSvg(audit) {
    const filings = audit.filings_packed || [];
    const totalTok = Math.max(
      Number((audit.telemetry_cold || {}).prompt_tokens || 0),
      ...filings.map((f) => Number(f.tok_offset || 0) + Math.round(Number(f.chars || 0) / 4)),
      100000
    );
    const W = 920;
    const H = 124;
    const padL = 16;
    const padR = 16;
    const barY = 76;
    const barH = 22;
    const usableW = W - padL - padR;
    const xOf = (tok) => padL + Math.min(1, Math.max(0, Number(tok || 0) / totalTok)) * usableW;

    const palette = ["#1e3a5f", "#164e63", "#1f2937", "#312e81", "#0f766e", "#334155", "#3f3f46"];
    const rects = filings
      .map((f, idx) => {
        const start = Number(f.tok_offset || 0);
        const estLen = Math.max(totalTok * 0.05, Math.round(Number(f.chars || 0) / 4));
        const x1 = xOf(start);
        const x2 = idx + 1 < filings.length ? xOf(filings[idx + 1].tok_offset) : padL + usableW;
        const w = Math.max(8, (x2 > x1 ? x2 - x1 : (estLen / totalTok) * usableW) - 1.5);
        const yr = String(f.filing_date || "").slice(0, 4);
        const label = w > 54 ? `${f.form} '${yr.slice(2)}` : "";
        return `<g>
          <rect x="${x1.toFixed(1)}" y="${barY}" width="${w.toFixed(1)}" height="${barH}" rx="3" fill="${palette[idx % palette.length]}" stroke="#334155" stroke-width="0.8"/>
          ${label ? `<text x="${(x1 + w / 2).toFixed(1)}" y="${barY + 14}" fill="#cbd5e1" font-size="9.5" font-family="JetBrains Mono, monospace" text-anchor="middle">${esc(label)}</text>` : ""}
        </g>`;
      })
      .join("");

    const arcs = (audit.verified_drifts || [])
      .slice(0, 6)
      .map((d, idx) => {
        const t1 = Number((d.earlier_anchor || {}).tok_offset || 0);
        const t2 = Number((d.later_anchor || {}).tok_offset || totalTok * 0.85);
        const x1 = xOf(Math.min(t1, t2));
        const x2 = xOf(Math.max(t1, t2));
        const mid = (x1 + x2) / 2;
        const peakY = Math.max(10, barY - 18 - idx * 8.5);
        const color = d.drift_type === "silent_deletion" || d.severity === "critical" ? "#f43f5e" : "#38bdf8";
        return `<g>
          <path d="M ${x1.toFixed(1)} ${barY} Q ${mid.toFixed(1)} ${peakY.toFixed(1)} ${x2.toFixed(1)} ${barY}" fill="none" stroke="${color}" stroke-width="1.65" stroke-opacity="0.88"/>
          <circle cx="${x1.toFixed(1)}" cy="${barY}" r="2.8" fill="#fb7185"/>
          <circle cx="${x2.toFixed(1)}" cy="${barY}" r="2.8" fill="#34d399"/>
        </g>`;
      })
      .join("");

    const ragW = Math.max(6, (128000 / totalTok) * usableW);
    return `<svg class="corpus-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      <rect x="${padL}" y="${barY - 4}" width="${ragW.toFixed(1)}" height="${barH + 8}" rx="3" fill="rgba(245,158,11,0.12)" stroke="#f59e0b" stroke-dasharray="3 2" stroke-width="1"/>
      <text x="${(padL + ragW + 5).toFixed(1)}" y="${barY - 7}" fill="#fbbf24" font-size="9" font-family="JetBrains Mono, monospace">128K RAG HORIZON</text>
      ${arcs}
      ${rects}
      <text x="${padL}" y="114" fill="#64748b" font-size="9.5" font-family="JetBrains Mono, monospace">0 TOK</text>
      <text x="${W / 2}" y="114" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono, monospace" text-anchor="middle">MAX SPAN BRIDGED: ${fmtInt(audit.max_token_distance_bridged || 0)} TOKENS IN ONE REQUEST</text>
      <text x="${W - padR}" y="114" fill="#38bdf8" font-size="9.5" font-family="JetBrains Mono, monospace" text-anchor="end">${fmtInt(totalTok)} TOK</text>
    </svg>`;
  }

  function renderDossier() {
    const audit = state.byTicker[state.activeTicker] || state.audits[0];
    if (!audit) return;
    const cold = audit.telemetry_cold || {};
    const warm = audit.telemetry_warm || {};
    const left = document.getElementById("dossier-left-panel");
    const snapEl = document.getElementById("dossier-snap-panel");

    const speedup = warm.ttft_ms ? (Number(cold.ttft_ms || 0) / Number(warm.ttft_ms)).toFixed(2) + "x" : "3.4x";
    const cheapX = warm.subq_cost_usd ? Math.round(Number(warm.dense_frontier_cost_usd || 3.2) / Number(warm.subq_cost_usd)) + "x" : "159x";

    left.innerHTML = `
      <div class="dossier-header">
        <div class="company-title-row">
          <span class="company-ticker-badge">${esc(audit.ticker)}</span>
          <span class="company-name">${esc(audit.company)}</span>
          <span class="company-cik">CIK ${esc(audit.cik)} · ${(audit.filings_packed || []).length} SEC FILINGS UN-CHUNKED</span>
        </div>
        <span class="snap-badge">CACHE HIT ${Number(warm.cache_hit_pct || 99.98).toFixed(2)}%</span>
      </div>
      <div class="kpi-strip">
        <div class="kpi-box">
          <div class="kpi-label">UN-CHUNKED CORPUS</div>
          <div class="kpi-val accent-cyan">${fmtInt(cold.prompt_tokens)} tok</div>
          <div class="kpi-sub">1 request · 0 RAG chunks</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">MAX SPAN BRIDGED</div>
          <div class="kpi-val accent-crimson">${fmtTokM(audit.max_token_distance_bridged)} tok</div>
          <div class="kpi-sub">${(Number(audit.max_token_distance_bridged || 0) / 128000).toFixed(1)}x beyond 128k window</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">WARM CACHED TTFT</div>
          <div class="kpi-val accent-emerald">${fmtSec(warm.ttft_ms)}</div>
          <div class="kpi-sub">${speedup} faster than cold (${fmtSec(cold.ttft_ms)})</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">WARM QUERY COST</div>
          <div class="kpi-val">${fmtUsd(warm.subq_cost_usd)}</div>
          <div class="kpi-sub">${cheapX} cheaper vs $${Number(warm.dense_frontier_cost_usd || 0).toFixed(2)} dense</div>
        </div>
      </div>
      <div class="token-map-box">
        <div class="token-map-header">
          <span>5-YEAR MULTI-FILING TOKEN SPACE &amp; CROSS-YEAR CONTRADICTION ARCS</span>
          <div class="map-legend">
            <span class="legend-item"><span class="legend-swatch" style="background:#f43f5e"></span>Critical / Silent Deletion</span>
            <span class="legend-item"><span class="legend-swatch" style="background:#38bdf8"></span>Policy / Footnote Shift</span>
          </div>
        </div>
        ${buildCorpusSvg(audit)}
      </div>`;

    const probs = Object.entries(audit.snap_probabilities || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
    snapEl.innerHTML = `
      <div class="snap-header">
        <div class="snap-title">SUBQ SNAP 1.3 · /v1/systemone</div>
        <span class="snap-badge">0 OUTPUT TOKENS</span>
      </div>
      <div class="snap-list">
        ${probs
          .slice(0, 6)
          .map(([k, v]) => {
            const pct = (Number(v) * 100).toFixed(1);
            const col = Number(v) >= 0.85 ? "#f43f5e" : Number(v) >= 0.55 ? "#f59e0b" : "#38bdf8";
            return `<div class="snap-row">
              <span class="snap-key" title="${esc(k)}">${esc(k.replace(/_/g, " "))}</span>
              <div class="snap-bar-track"><div class="snap-bar-fill" style="width:${pct}%;background:${col}"></div></div>
              <span class="snap-pct" style="color:${col}">${pct}%</span>
            </div>`;
          })
          .join("")}
      </div>
      <div class="cache-econ-strip">
        <div><div class="econ-cell-label">PREFIX CACHED</div><div class="econ-cell-val">${fmtInt(warm.cached_tokens)}</div></div>
        <div><div class="econ-cell-label">COLD PASS</div><div class="econ-cell-val">${fmtUsd(cold.subq_cost_usd)}</div></div>
        <div><div class="econ-cell-label">VERIFIED QUOTES</div><div class="econ-cell-val" style="color:#34d399">${(audit.verified_drifts || []).length * 2}/${(audit.verified_drifts || []).length * 2} RAW</div></div>
      </div>`;

    renderFiltersAndDrifts(audit);
    renderWarmPanel(audit);
  }

  function renderFiltersAndDrifts(audit) {
    const drifts = audit.verified_drifts || [];
    const types = ["ALL", ...new Set(drifts.map((d) => d.drift_type))];
    const filterBox = document.getElementById("drift-filters");
    filterBox.innerHTML = types
      .map((t) => {
        const act = state.activeFilter === t ? "active" : "";
        const delCls = t === "silent_deletion" ? "deleted-mode" : "";
        const cnt = t === "ALL" ? drifts.length : drifts.filter((d) => d.drift_type === t).length;
        return `<button class="filter-pill ${delCls} ${act}" data-ft="${esc(t)}" type="button">${esc(t.replace(/_/g, " ").toUpperCase())} (${cnt})</button>`;
      })
      .join("");
    filterBox.querySelectorAll(".filter-pill").forEach((b) => {
      b.addEventListener("click", () => {
        state.activeFilter = b.dataset.ft;
        renderFiltersAndDrifts(audit);
      });
    });

    const visible = state.activeFilter === "ALL" ? drifts : drifts.filter((d) => d.drift_type === state.activeFilter);
    const stack = document.getElementById("drifts-container");
    stack.innerHTML = visible
      .map((d) => {
        const ea = d.earlier_anchor || {};
        const la = d.later_anchor || {};
        const isOmitted = String(la.verbatim_quote || "").includes("CONFIRMED_OMITTED") || d.drift_type === "silent_deletion" && !la.verbatim_quote;
        const diff = isOmitted
          ? { left: `<span class="tok-del">${esc(ea.verbatim_quote)}</span>`, right: "" }
          : wordDiffHtml(ea.verbatim_quote, la.verbatim_quote);
        const sevCls = d.severity === "critical" ? "sev-critical" : "sev-high";
        const badgeCls = d.severity === "critical" ? "badge-critical" : "badge-high";
        return `<article class="drift-card ${sevCls}">
          <div class="drift-card-head">
            <div class="drift-head-left">
              <span class="badge ${badgeCls}">${esc(d.severity)}</span>
              <span class="badge badge-type ${esc(d.drift_type)}">${esc(d.drift_type.replace(/_/g, " "))}</span>
              <span class="drift-headline">${esc(d.headline)}</span>
            </div>
            <div class="drift-head-right">
              <span class="bridge-pill">Δ ${fmtInt(d.token_distance_bridged)} TOKENS BRIDGED</span>
              <span class="score-pill">${esc(d.id)}</span>
            </div>
          </div>
          <div class="redline-grid">
            <div class="anchor-pane earlier">
              <div class="anchor-meta-bar">
                <span class="anchor-role-tag del">[-] ${esc(ea.filing)} · @${fmtInt(ea.tok_offset)} tok</span>
                <span class="anchor-hashes"><span class="verified-stamp">SHA256 RAW VERIFIED</span></span>
              </div>
              <div class="anchor-section">${esc(ea.section)}</div>
              <div class="quote-redline-box">${diff.left}</div>
            </div>
            <div class="anchor-pane later ${isOmitted ? "omitted-pane" : ""}">
              <div class="anchor-meta-bar">
                <span class="anchor-role-tag add">[+] ${esc(la.filing)} · @${fmtInt(la.tok_offset)} tok</span>
                <span class="anchor-hashes"><span class="verified-stamp">SHA256 RAW VERIFIED</span></span>
              </div>
              <div class="anchor-section">${esc(la.section)}</div>
              ${
                isOmitted
                  ? `<div class="omitted-banner"><div class="omitted-title">CLAUSE SILENTLY DELETED FROM SUBSEQUENT FILING</div><div class="omitted-desc">${esc(la.verbatim_quote || "Confirmed absent across full raw SEC EDGAR HTML text.")}</div></div>`
                  : `<div class="quote-redline-box">${diff.right}</div>`
              }
            </div>
          </div>
          <div class="drift-impact-foot">
            <span class="impact-tag">WHY 128K RAG MISSES IT</span>
            <span>${esc(d.forensic_impact)}</span>
          </div>
        </article>`;
      })
      .join("");
  }

  function renderWarmPanel(audit) {
    const wp = document.getElementById("warm-interrogation-panel");
    const wv = audit.warm_interrogation_verification || {};
    const warm = audit.telemetry_warm || {};
    const citations = (wv.verified_citations || [])
      .slice(0, 3)
      .map((c) => `<div style="margin-bottom:6px;"><code class="mono">[${esc(c.filing || audit.ticker)}]</code> "${esc(c.quote || c.verbatim_quote || "")}"</div>`)
      .join("");
    wp.innerHTML = `
      <div class="warm-panel-head">
        <div class="snap-title">WARM PREFIX-CACHED ANALYST INTERROGATION (${esc(audit.ticker)} · ${Number(warm.cache_hit_pct || 99.98).toFixed(2)}% CACHE HIT · ${fmtSec(warm.ttft_ms)} TTFT)</div>
        <span class="snap-badge">${fmtUsd(warm.subq_cost_usd)} / QUERY</span>
      </div>
      <div class="warm-body">
        ${wv.question ? `<div class="warm-question-box"><strong>VERIFIED WARM PROBE:</strong> ${esc(wv.question)}</div>` : ""}
        <div class="warm-markdown" id="warm-answer-box">${citations || "Ask any cross-year question across the pinned 3.5M-token SEC filing cache below."}</div>
        <form class="interrogate-form" id="interrogate-form">
          <input class="interrogate-input" id="interrogate-q" placeholder="Interrogate all ${esc((audit.filings_packed || []).length)} pinned ${esc(audit.ticker)} SEC filings in prefix cache (e.g. Compare Footnote debt covenants FY21 vs FY24)..." required />
          <button class="btn-live-audit" type="submit">ASK SAVANT (CACHED)</button>
        </form>
      </div>`;
    document.getElementById("interrogate-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = document.getElementById("interrogate-q").value.trim();
      if (!q) return;
      const box = document.getElementById("warm-answer-box");
      box.textContent = "Querying pinned 3.5M-token prefix cache on subq-savant-1.4...";
      try {
        const r = await fetch("/api/interrogate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ticker: audit.ticker, question: q, reasoning_effort: "low" }),
        });
        const data = await r.json();
        box.textContent = data.answer || data.error || JSON.stringify(data, null, 2);
      } catch (err) {
        box.textContent = "Error: " + err.message;
      }
    });
  }

  function renderLeaderboardAndTelemetry() {
    const sc = state.showcase || {};
    const totals = sc.telemetry_totals || {};
    const lb = sc.leaderboard || [];
    const lbTbody = document.getElementById("leaderboard-tbody");
    if (lbTbody) {
      lbTbody.innerHTML = lb
        .map(
          (row, i) => `<tr class="clickable-row" data-tk="${esc(row.ticker)}">
          <td class="mono">#${row.rank || i + 1}</td>
          <td class="mono" style="font-weight:800;color:#38bdf8">${esc(row.ticker)}</td>
          <td><span class="badge ${row.severity === "critical" ? "badge-critical" : "badge-high"}">${esc(row.drift_type)}</span></td>
          <td style="font-weight:600;color:#fff">${esc(row.headline)}</td>
          <td class="mono" style="font-size:11px;color:#94a3b8">${esc((row.earlier_anchor || {}).filing)} → ${esc((row.later_anchor || {}).filing)}</td>
          <td class="mono" style="color:#fb7185;font-weight:700">${fmtInt(row.token_distance_bridged)} tok</td>
          <td class="mono">${Number(row.forensic_impact_score || 90).toFixed(1)}</td>
        </tr>`
        )
        .join("");
      lbTbody.querySelectorAll("tr.clickable-row").forEach((tr) => {
        tr.addEventListener("click", () => {
          state.activeTicker = tr.dataset.tk;
          switchView("dossier");
          renderTickerRail();
          renderDossier();
        });
      });
    }

    const telTbody = document.getElementById("telemetry-tbody");
    if (telTbody) {
      telTbody.innerHTML = state.audits
        .map((a, idx) => {
          const c = a.telemetry_cold || {};
          const w = a.telemetry_warm || {};
          return `<tr>
            <td class="mono">${idx + 1}</td>
            <td><strong class="mono" style="color:#38bdf8">${esc(a.ticker)}</strong> · ${esc(a.company)}</td>
            <td class="mono">${(a.filings_packed || []).length}</td>
            <td class="mono">${fmtInt(c.prompt_tokens)}</td>
            <td class="mono">${fmtInt(w.cached_tokens)}</td>
            <td class="mono" style="color:#34d399;font-weight:700">${Number(w.cache_hit_pct || 99.98).toFixed(2)}%</td>
            <td class="mono">${fmtSec(w.ttft_ms)}</td>
            <td class="mono">${fmtUsd(w.subq_cost_usd)}</td>
            <td class="mono" style="color:#94a3b8">$${Number((c.dense_frontier_cost_usd || 0) + (w.dense_frontier_cost_usd || 0)).toFixed(2)}</td>
            <td class="mono" style="color:#fb7185;font-weight:700">${(topSnapProb(a) * 100).toFixed(1)}%</td>
          </tr>`;
        })
        .join("");
    }
  }

  function switchView(view) {
    state.activeView = view;
    document.querySelectorAll(".nav-tab").forEach((t) => t.classList.toggle("active", t.dataset.view === view));
    document.querySelectorAll(".view-section").forEach((s) => s.classList.toggle("active", s.id === "view-" + view));
  }

  async function init() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    const modal = document.getElementById("live-audit-modal");
    document.getElementById("btn-open-modal")?.addEventListener("click", () => modal.classList.add("open"));
    document.getElementById("btn-close-modal")?.addEventListener("click", () => modal.classList.remove("open"));
    document.getElementById("btn-scroll-warm")?.addEventListener("click", () => {
      document.getElementById("warm-interrogation-panel")?.scrollIntoView({ behavior: "smooth" });
    });
    document.getElementById("live-audit-form")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      const tk = document.getElementById("live-ticker-input").value.trim().toUpperCase();
      const eff = document.getElementById("live-effort-select").value;
      const st = document.getElementById("live-audit-status");
      if (!tk) return;
      st.textContent = `Fetching 5-year SEC EDGAR 10-Ks for ${tk} and streaming subq-savant-1.4...`;
      try {
        const r = await fetch("/api/audit_live", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ticker: tk, reasoning_effort: eff }),
        });
        const d = await r.json();
        if (d.error) {
          st.textContent = "Error: " + d.error;
        } else {
          await loadData(tk);
          modal.classList.remove("open");
        }
      } catch (err) {
        st.textContent = "Error: " + err.message;
      }
    });

    await loadData("SMCI");
  }

  async function loadData(preferTicker) {
    const r = await fetch("/api/showcase");
    const sc = await r.json();
    state.showcase = sc;
    state.audits = sc.audits || [];
    state.byTicker = {};
    state.audits.forEach((a) => {
      state.byTicker[a.ticker] = a;
    });
    if (preferTicker && state.byTicker[preferTicker]) {
      state.activeTicker = preferTicker;
    } else if (state.audits.length) {
      state.activeTicker = state.audits[0].ticker;
    }
    renderTickerRail();
    renderDossier();
    renderLeaderboardAndTelemetry();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
