/* ===========================================================================
   CS QUANT PRO — Institutional Trading Terminal Controller
   Clean, modular, dark/light aware, crosshair interactive canvas charts.
   =========================================================================== */

const state = {
  items: [],
  models: [],
  selectedModelIds: new Set([
    "wyckoff_panel",
    "direct_ridge",
    "naive",
    "arima",
    "theta",
    "ensemble",
  ]),
  data: null,
  itemFilter: "",
  view: "overview",
  buyLoaded: false,
  paperLoaded: false,
  autopilotLoaded: false,
  autopilotMode: "live",
  autopilotData: null,
  autopilotHoverIdx: -1,
  journalEntries: [],
  trackerLoaded: false,
  radarLoaded: false,
  aiForecast: null,
  aiForecasts: null,
  selectedAiProfileIds: new Set(),
  trackerComparisons: [],
  backtestData: null,
  theme: localStorage.getItem("cq_theme") || "dark",
  itemLang: localStorage.getItem("cq_item_lang") || "zh",
  zhNameMap: {},
  zhNameKeysSorted: [],
  paperCache: null,
  paperQuotes: [],
  paperQuoteDate: "",
  forecastSeq: 0,
  forecastAbort: null,
};

function itemName(itemId) {
  const key = String(itemId ?? "");
  if (state.itemLang === "zh" && state.zhNameMap[key]) return state.zhNameMap[key];
  return key;
}

function localizeText(text) {
  let s = String(text ?? "");
  if (state.itemLang !== "zh" || !s || !state.zhNameKeysSorted.length) return s;
  for (const en of state.zhNameKeysSorted) {
    if (s.includes(en)) {
      s = s.split(en).join(state.zhNameMap[en]);
    }
  }
  return s;
}

function registerZhNames(mapObj) {
  if (!mapObj) return;
  for (const [en, zh] of Object.entries(mapObj)) {
    if (en && zh && /[\u4e00-\u9fff]/.test(String(zh))) {
      state.zhNameMap[en] = String(zh);
    }
  }
  state.zhNameKeysSorted = Object.keys(state.zhNameMap).sort((a, b) => b.length - a.length);
}

function updateLangButton() {
  const btn = byId("langToggleBtn");
  if (!btn) return;
  const isZh = state.itemLang === "zh";
  btn.textContent = isZh ? "中文" : "EN";
  btn.classList.toggle("is-active", isZh);
  btn.title = isZh ? "当前显示中文饰品名，点击切换英文原名" : "当前显示英文原名，点击切换官方中文饰品名";
}

function toggleItemLang() {
  state.itemLang = state.itemLang === "zh" ? "en" : "zh";
  localStorage.setItem("cq_item_lang", state.itemLang);
  updateLangButton();
  renderItems();
  if (state.data) renderForecast(state.data);
  if (state.autopilotData) renderAutopilot(state.autopilotData, state.autopilotMode);
  if (state.paperCache) renderPaper(state.paperCache);
  if (state.trackerComparisons.length) {
    const sel = byId("trackerCompareSelect");
    if (sel) {
      const idx = sel.value || "0";
      sel.innerHTML = "";
      state.trackerComparisons.forEach((c, i) => {
        const opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = `${c.as_of_date} · ${itemName(c.item_id)} · ${c.model_id} · 误差 ${percent(c.summary?.mape)}`;
        sel.appendChild(opt);
      });
      sel.value = idx;
    }
    const cur = state.trackerComparisons[Number(byId("trackerCompareSelect")?.value || 0)];
    if (cur && state.view === "tracker") drawTrackerChart(cur);
  }
  if (state.radarLoaded && state.view === "radar") runDirectionRadar();
  if (state.buyLoaded && state.view === "buy") renderBuyTable();
  if (state.view === "flow") byId("marketReportBtn")?.click();
}

const DEFAULT_MODEL_IDS = [
  "wyckoff_panel",
  "direct_ridge",
  "naive",
  "arima",
  "theta",
  "ensemble",
];

const MODEL_COLORS = ["#3b82f6", "#f04b52", "#19c37d", "#f59e0b", "#a78bfa", "#06b6d4", "#ec4899"];
const VIEWS = ["overview", "radar", "flow", "buy", "models", "backtest", "paper", "autopilot", "realdesk", "tracker", "agents"];

function byId(id) {
  return document.getElementById(id);
}

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function money(value) {
  const n = Number(value);
  if (value === null || value === undefined || !Number.isFinite(n)) return "--";
  return `¥${n.toLocaleString("zh-CN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function percent(value, digits = 2) {
  const n = Number(value);
  if (value === null || value === undefined || !Number.isFinite(n)) return "--";
  return `${(n * 100).toFixed(digits)}%`;
}

function signedPercent(value, digits = 2) {
  const n = Number(value);
  if (value === null || value === undefined || !Number.isFinite(n)) return "--";
  return `${n >= 0 ? "+" : ""}${(n * 100).toFixed(digits)}%`;
}

function fixed(value, digits = 2) {
  const n = Number(value);
  if (value === null || value === undefined || !Number.isFinite(n)) return "--";
  return n.toFixed(digits);
}

function compactNum(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "--";
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return n.toFixed(n >= 100 ? 0 : 1);
}

function positionPct(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "--";
  return `${(n * 100).toFixed(n >= 0.1 ? 0 : 1)}%`;
}

function getThemeColors() {
  const css = getComputedStyle(document.documentElement);
  const r = (name, fb) => (css.getPropertyValue(name) || "").trim() || fb;
  return {
    bg: r("--bg-elevated", "#0e1420"),
    grid: r("--line", "rgba(148,163,184,0.14)"),
    axis: r("--muted", "#8b9bb4"),
    ink: r("--ink", "#eef2f7"),
    brand: r("--brand", "#3b82f6"),
    up: r("--up", "#f04b52"),
    down: r("--down", "#19c37d"),
    warn: r("--warn", "#f59e0b"),
  };
}

function applyTheme(theme) {
  state.theme = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", state.theme);
  localStorage.setItem("cq_theme", state.theme);
  const btn = byId("themeToggleBtn");
  if (btn) btn.textContent = state.theme === "dark" ? "☀" : "☾";
  scheduleRedrawAll();
}

async function fetchJson(url, _retried = false) {
  let res;
  try {
    res = await fetch(url);
  } catch (err) {
    if (!_retried && /failed to fetch|networkerror/i.test(String(err?.message || err))) {
      await new Promise((r) => setTimeout(r, 900));
      return fetchJson(url, true);
    }
    throw new Error("连接中断或服务正在重启，请稍候点击刷新重试");
  }
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(payload.error || `HTTP ${res.status}`);
  return payload;
}

async function postJson(url, body, _retried = false) {
  const headers = { "Content-Type": "application/json" };
  const tok = localStorage.getItem("cq_api_token");
  if (tok) headers["X-API-Token"] = tok;
  const res = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify(body || {}),
  });
  if (res.status === 401 && !_retried) {
    const input = window.prompt("服务器已启用写接口保护，请输入 API Token：");
    if (input) {
      localStorage.setItem("cq_api_token", input.trim());
      return postJson(url, body, true);
    }
  }
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, data };
}

function setStatus(text) {
  const el = byId("statusText");
  if (el) el.textContent = text;
}

function riskLabel(val) {
  return { LOW: "低风险", MEDIUM: "中风险", HIGH: "高风险" }[val] || "--";
}

function planStatusLabel(val) {
  return { READY: "可执行", WATCH: "观察", REDUCE: "降仓", BLOCKED: "阻断" }[val] || "--";
}

function targetPriceOf(model) {
  const f = model?.forecast || [];
  return f.length ? Number(f[f.length - 1].price) : null;
}

function renderBanner(id, title, lines) {
  const el = byId(id);
  if (!el) return;
  const list = (Array.isArray(lines) ? lines : [lines]).filter(Boolean);
  if (!list.length) {
    el.style.display = "none";
    el.innerHTML = "";
    return;
  }
  el.style.display = "block";
  el.innerHTML = `<strong>${escapeHtml(title)}</strong><ul>${list.map((l) => `<li>${escapeHtml(l)}</li>`).join("")}</ul>`;
}

/* ===========================================================================
   Instrument & Model Selection
   =========================================================================== */

function renderItems() {
  const select = byId("itemSelect");
  if (!select) return;
  const prev = select.value;
  select.innerHTML = "";
  const filter = state.itemFilter.trim().toLowerCase();
  const filtered = state.items.filter((item) => {
    if (!filter) return true;
    return [item.display_name, state.zhNameMap[item.item_id], item.item_id, item.weapon, item.finish, item.wear, item.rarity]
      .filter(Boolean)
      .some((v) => String(v).toLowerCase().includes(filter));
  });
  filtered.slice(0, 800).forEach((item) => {
    const opt = document.createElement("option");
    opt.value = item.item_id;
    opt.textContent = `${itemName(item.item_id)} · ${money(item.latest_price)}`;
    opt.title = item.item_id;
    select.appendChild(opt);
  });
  if (prev && [...select.options].some((o) => o.value === prev)) {
    select.value = prev;
  }
}

function renderModelPicker() {
  const host = byId("modelPicker");
  if (!host) return;
  host.innerHTML = "";
  state.models.forEach((m) => {
    const label = document.createElement("label");
    label.className = "model-chip";
    const checked = state.selectedModelIds.has(m.model_id);
    label.innerHTML = `
      <input type="checkbox" value="${escapeHtml(m.model_id)}" ${checked ? "checked" : ""} />
      <span>
        <b>${escapeHtml(m.name)}</b>
        <small>${escapeHtml(m.category)} · ${escapeHtml(m.model_id)}</small>
      </span>
    `;
    host.appendChild(label);
  });
  const countEl = byId("selectedModelCount");
  if (countEl) countEl.textContent = String(state.selectedModelIds.size);
}

function syncModelsFromModal() {
  const checked = [...document.querySelectorAll("#modelPicker input:checked")].map((n) => n.value);
  if (checked.length) {
    state.selectedModelIds = new Set(checked);
  }
  const countEl = byId("selectedModelCount");
  if (countEl) countEl.textContent = String(state.selectedModelIds.size);
}

/* ===========================================================================
   API Actions: Forecast / Radar / Flow / Buy / Backtest / Paper / Tracker / Agents
   =========================================================================== */

async function runForecast() {
  const item = byId("itemSelect")?.value;
  if (!item) return;
  const horizon = byId("horizonSelect")?.value || "14";
  const platform = byId("platformSelect")?.value || "buff";
  const live = byId("liveToggle")?.checked ? "1" : "0";
  const models = [...state.selectedModelIds].join(",") || DEFAULT_MODEL_IDS.join(",");
  if (state.forecastAbort) {
    try { state.forecastAbort.abort(); } catch {}
  }
  const seq = ++state.forecastSeq;
  const controller = new AbortController();
  state.forecastAbort = controller;
  setStatus("分析中...");
  const btn = byId("runForecastBtn");
  if (btn) btn.disabled = true;
  const t0 = performance.now();
  try {
    const params = new URLSearchParams({ item, horizon, platform, live, models });
    const url = `/api/forecast?${params.toString()}`;
    let resp;
    try {
      resp = await fetch(url, { signal: controller.signal });
    } catch (firstErr) {
      if (firstErr?.name === "AbortError" || seq !== state.forecastSeq) throw firstErr;
      // 瞬时网络抖动或服务刚重启时自动重试一次
      await new Promise((r) => setTimeout(r, 800));
      if (seq !== state.forecastSeq) return;
      resp = await fetch(url, { signal: controller.signal });
    }
    const payload = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(payload?.error || `HTTP ${resp.status}`);
    if (seq !== state.forecastSeq) return;
    renderForecast(payload);
    const ms = Math.round(payload?.elapsed_ms ?? (performance.now() - t0));
    setStatus(payload?.cache_hit ? `已缓存 · ${ms}ms` : `已更新 · ${(ms / 1000).toFixed(1)}s`);
  } catch (err) {
    if (err?.name === "AbortError" || seq !== state.forecastSeq) return;
    setStatus("失败");
    const chartTitle = byId("chartTitle");
    if (chartTitle && String(chartTitle.textContent || "").includes("正在加载分析")) {
      chartTitle.textContent = `${itemName(item)} · 加载失败`;
    }
    const rawMsg = err?.message || String(err);
    const friendly = /failed to fetch|networkerror/i.test(rawMsg)
      ? "连接超时或服务正在重启，请稍候点击「运行分析」重试"
      : rawMsg;
    renderBanner("warningBox", "加载失败", friendly);
  } finally {
    if (seq === state.forecastSeq && btn) btn.disabled = false;
  }
}

const _radarPagerState = {
  items: [],
  page: 1,
  pageSize: 20,
};

function renderRadarPage() {
  const tbody = byId("radarRows");
  const pager = byId("radarPager");
  if (!tbody) return;
  const all = _radarPagerState.items || [];
  const total = all.length;
  if (!total) {
    tbody.innerHTML = '<tr><td colspan="7" class="table-empty">当前筛选条件下暂无高置信标的</td></tr>';
    if (pager) pager.hidden = true;
    return;
  }
  const pageSize = Math.max(1, Number(_radarPagerState.pageSize) || 20);
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  if (_radarPagerState.page > totalPages) _radarPagerState.page = totalPages;
  if (_radarPagerState.page < 1) _radarPagerState.page = 1;
  const page = _radarPagerState.page;
  const start = (page - 1) * pageSize;
  const slice = all.slice(start, start + pageSize);

  tbody.innerHTML = "";
  slice.forEach((r) => {
    const p = Number(r.p_up ?? 0.5);
    const isUp = p >= 0.5;
    const wPct = Math.min(50, Math.abs(p - 0.5) * 100);
    const barStyle = isUp
      ? `left:50%;width:${wPct}%;background:var(--up)`
      : `left:${50 - wPct}%;width:${wPct}%;background:var(--down)`;
    const dirLabel = r.direction === "UP" ? "看涨 UP" : r.direction === "DOWN" ? "看跌 DOWN" : "观望";
    const dirCls = r.direction === "UP" ? "pill-up" : r.direction === "DOWN" ? "pill-live" : "pill-warn";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><span class="clickable-item" data-jump-item="${escapeHtml(r.item_id)}" title="${escapeHtml(r.item_id)}">${escapeHtml(itemName(r.item_id))}</span></td>
      <td class="is-num">${money(r.last_price)}</td>
      <td><span class="pill ${dirCls}">${dirLabel}</span></td>
      <td>${escapeHtml(r.confidence_tier || "--")}</td>
      <td class="is-num ${isUp ? "is-up" : "is-down"}">${percent(p, 1)}</td>
      <td><div class="prob-gauge"><i style="${barStyle}"></i></div></td>
      <td>${typeof renderAiTrendCell === "function" ? renderAiTrendCell(r.item_id) : "--"}</td>
      <td>${escapeHtml((r.drivers || []).slice(0, 1).join(""))}</td>
    `;
    tbody.appendChild(tr);
  });
  tbody.querySelectorAll("[data-jump-item]").forEach((el) => {
    el.addEventListener("click", () => jumpToItem(el.dataset.jumpItem));
  });

  if (!pager) return;
  pager.hidden = false;
  const end = Math.min(total, start + slice.length);
  const nums = [];
  const win = 2;
  for (let i = 1; i <= totalPages; i++) {
    if (i === 1 || i === totalPages || (i >= page - win && i <= page + win)) {
      nums.push(i);
    } else if (nums[nums.length - 1] !== "...") {
      nums.push("...");
    }
  }
  const pageBtns = nums
    .map((n) =>
      n === "..."
        ? `<span class="pager-ellipsis">…</span>`
        : `<button type="button" class="pager-btn${n === page ? " is-active" : ""}" data-radar-page="${n}">${n}</button>`
    )
    .join("");
  pager.innerHTML = `
    <span class="pager-info">第 ${page} / ${totalPages} 页 · 共 ${total} 条（显示 ${start + 1}–${end}）</span>
    <div class="pager-controls">
      <select id="radarPageSizeSelect" class="ctrl-select pager-size" aria-label="每页条数">
        <option value="20"${pageSize === 20 ? " selected" : ""}>20 条/页</option>
        <option value="50"${pageSize === 50 ? " selected" : ""}>50 条/页</option>
        <option value="100"${pageSize === 100 ? " selected" : ""}>100 条/页</option>
      </select>
      <button type="button" class="pager-btn" data-radar-page="1"${page <= 1 ? " disabled" : ""}>首页</button>
      <button type="button" class="pager-btn" data-radar-page="${page - 1}"${page <= 1 ? " disabled" : ""}>上一页</button>
      ${pageBtns}
      <button type="button" class="pager-btn" data-radar-page="${page + 1}"${page >= totalPages ? " disabled" : ""}>下一页</button>
      <button type="button" class="pager-btn" data-radar-page="${totalPages}"${page >= totalPages ? " disabled" : ""}>末页</button>
    </div>
  `;
  pager.querySelectorAll("[data-radar-page]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = Number(btn.dataset.radarPage);
      if (!Number.isFinite(next) || next < 1 || next > totalPages || next === page) return;
      _radarPagerState.page = next;
      renderRadarPage();
      const wrap = tbody.closest(".table-wrap");
      if (wrap) wrap.scrollTop = 0;
    });
  });
  byId("radarPageSizeSelect")?.addEventListener("change", (e) => {
    _radarPagerState.pageSize = Number(e.target.value) || 20;
    _radarPagerState.page = 1;
    renderRadarPage();
  });
}

async function runDirectionRadar() {
  const btn = byId("radarScanBtn");
  const horizon = byId("radarHorizon")?.value || "3";
  const threshold = byId("radarThreshold")?.value || "0.08";
  btn.disabled = true;
  const focus = byId("radarFocus")?.value || "all";
  byId("radarMeta").textContent = "正在扫描聚焦真实标的池的概率堆叠信号...";
  try {
    const d = await fetchJson(`/api/direction/scan?horizon=${horizon}&threshold=${threshold}&focus=${encodeURIComponent(focus)}`);
    const items = d.items || [];
    const upN = items.filter((r) => r.direction === "UP").length;
    const dnN = items.filter((r) => r.direction === "DOWN").length;
    byId("rdTotal").textContent = d.total_items;
    byId("rdActionable").textContent = d.actionable_count;
    byId("rdUpCount").textContent = upN;
    byId("rdDownCount").textContent = dnN;
    byId("rdAbstain").textContent = d.abstain_count;
    byId("radarMeta").textContent = `H=${d.horizon}天 · τ=${d.threshold} · 已过滤 ${d.abstain_count} 个低把握标的`;

    _radarPagerState.items = items;
    _radarPagerState.page = 1;
    renderRadarPage();
    state.radarLoaded = true;
  } catch (err) {
    byId("radarMeta").textContent = `扫描失败：${err.message || err}`;
  } finally {
    btn.disabled = false;
  }
}

function switchOverviewSubtab(tab) {
  const sec = document.querySelector('[data-view="overview"]');
  if (!sec) return;
  const next = ["market", "item", "compare"].includes(tab) ? tab : "market";
  sec.dataset.subtab = next;
  sec.querySelectorAll("[data-ov-switch]").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.ovSwitch === next);
  });
  if (next === "item" && state.data) {
    requestAnimationFrame(() => scheduleRedrawAll());
  }
}

function switchAutopilotSubtab(tab) {
  const root = byId("autopilotRootCard");
  if (!root) return;
  const next = ["summary", "holdings", "settings", "audit"].includes(tab) ? tab : "summary";
  root.dataset.subtab = next;
  document.querySelectorAll("[data-ap-switch]").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.apSwitch === next);
  });
  if (next === "summary" && state.autopilotData) {
    requestAnimationFrame(() => scheduleRedrawAll());
  }
}

function jumpToItem(itemId) {
  if (!itemId) return;
  state.itemFilter = "";
  const searchEl = byId("itemSearch");
  if (searchEl) searchEl.value = "";
  const sel = byId("itemSelect");
  if (sel) {
    if (!Array.from(sel.options).some((o) => o.value === itemId)) {
      renderItems();
    }
    if (!Array.from(sel.options).some((o) => o.value === itemId)) {
      const opt = document.createElement("option");
      opt.value = itemId;
      opt.textContent = itemName(itemId);
      opt.title = itemId;
      sel.appendChild(opt);
    }
    sel.value = itemId;
  }
  const titleEl = byId("chartTitle");
  if (titleEl) titleEl.textContent = `${itemName(itemId)} · 正在加载分析...`;
  activateView("overview");
  switchOverviewSubtab("item");
  requestAnimationFrame(() => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
  runForecast();
  loadPlatformCompare(itemId, 0, false);
}

async function runMarketReport() {
  const btn = byId("marketReportBtn");
  btn.disabled = true;
  byId("marketReportStatus").textContent = "扫描中...";
  try {
    const p = await fetchJson("/api/vnpy/market-report?limit=12");
    const r = p.report || {};
    byId("marketReportStatus").textContent = `${r.item_count || 0} 个标的 · 资金${r.capital_bias || "--"}`;
    const host = byId("topAccumulationList");
    host.innerHTML = "";
    (r.top_accumulation || []).slice(0, 8).forEach((row, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "row-btn";
      b.innerHTML = `<span><b>#${i + 1} ${escapeHtml(itemName(row.item_id))}</b><br/><small style="color:var(--muted)">${escapeHtml(row.phase)} · 放量 ${fixed(row.volume_expansion_7d_60d, 2)}×</small></span><span class="mono">${fixed(row.accumulation_score, 0)}分</span>`;
      b.addEventListener("click", () => jumpToItem(row.item_id));
      host.appendChild(b);
    });
  } catch (err) {
    byId("marketReportStatus").textContent = `失败：${err.message || err}`;
  } finally {
    btn.disabled = false;
  }
}

const BUY_CAT_LABELS = { gun: "枪皮", glove: "手套", knife: "刀皮", case: "武器箱", other: "其他" };

function renderBuyCatTabs(allRows) {
  const host = byId("buyCatTabs");
  if (!host) return;
  const counts = { all: allRows.length, gun: 0, glove: 0, knife: 0, case: 0, other: 0 };
  allRows.forEach((c) => {
    const k = c.category || "other";
    counts[k] = (counts[k] || 0) + 1;
  });
  const activeCat = state.buyQuickCat || "all";
  const defs = [
    ["all", "全部"],
    ["gun", "枪皮"],
    ["glove", "手套"],
    ["knife", "刀皮"],
    ["case", "武器箱"],
  ];
  host.innerHTML = defs.map(([k, lbl]) => (
    `<button type="button" class="buy-cat-tab ${activeCat === k ? "is-active" : ""}" data-buy-cat="${k}">${lbl} <b>${counts[k] || 0}</b></button>`
  )).join("");
  host.querySelectorAll("[data-buy-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.buyQuickCat = btn.dataset.buyCat || "all";
      renderBuyTable();
    });
  });
}

function buyRowByMode(c, mode) {
  if (mode === "fee_withdraw") {
    return {
      score: Number(c.buy_score_fee_withdraw ?? c.buy_score ?? 0),
      net: Number(c.net_return_fee_withdraw ?? c.net_return ?? 0),
      verdict: c.verdict_fee_withdraw || c.verdict || "--",
      prob: Number(c.prob_clear_cost_fee_withdraw ?? c.prob_clear_cost ?? 0),
    };
  }
  if (mode === "conservative") {
    return {
      score: Number(c.buy_score_conservative ?? c.buy_score ?? 0),
      net: Number(c.net_return_conservative ?? c.net_return ?? 0),
      verdict: c.verdict_conservative || c.verdict || "--",
      prob: Number(c.prob_clear_cost_conservative ?? c.prob_clear_cost ?? 0),
    };
  }
  return {
    score: Number(c.buy_score_fee_only ?? c.buy_score ?? 0),
    net: Number(c.net_return_fee_only ?? c.net_return ?? 0),
    verdict: c.verdict_fee_only || c.verdict || "--",
    prob: Number(c.prob_clear_cost_fee_only ?? c.prob_clear_cost ?? 0),
  };
}

function renderBuyTable() {
  const body = byId("buyList");
  if (!body) return;
  const raw = state.buyCandidates || [];
  const sortBy = byId("buySort")?.value || "buy_score";
  const costMode = byId("buyCostMode")?.value || "fee_only";
  const q = (byId("buyFilterInput")?.value || "").trim().toLowerCase();
  const onlyAct = Boolean(byId("buyOnlyActionable")?.checked);

  // 动态刷新顶部 KPI、分类快捷标签与说明（0ms 切换成本口径/品类，无需重跑模型）
  renderBuyCatTabs(raw);
  const quickCat = state.buyQuickCat || "all";
  const modeMeta = state.buyCostModes?.[costMode] || {};
  const mappedAll = raw.map((c) => ({ c, m: buyRowByMode(c, costMode) }));
  const profCnt = mappedAll.filter((x) => x.m.net > 0).length;
  const qualCnt = mappedAll.filter((x) => x.m.verdict === "建议买入").length;
  const watchCnt = mappedAll.filter((x) => x.m.verdict === "可小额关注").length;
  const bestNet = mappedAll.length ? Math.max(...mappedAll.map((x) => x.m.net)) : 0;
  const probs = mappedAll.map((x) => x.m.prob).sort((a, b) => a - b);
  const medProb = probs.length ? probs[Math.floor(probs.length / 2)] : 0;
  if (raw.length) {
    byId("buyItemCount").textContent = `${raw.length} 品`;
    byId("buyCostRate").textContent = percent(modeMeta.cost_rate ?? state.buyBaseCostRate ?? 0);
    byId("buyProfitableCount").textContent = profCnt;
    byId("buyQualifiedCount").textContent = qualCnt;
    byId("buyBestNet").textContent = signedPercent(bestNet);
    byId("riskMedianProb").textContent = percent(medProb, 1);
    const modeName = modeMeta.label || (costMode === "fee_only" ? "仅卖出手续费" : costMode === "conservative" ? "含价差+滑点" : "仅手续费+提现");
    byId("buySummary").textContent = `全量真实 ${raw.length} 品 · ${modeName} · 建议买入 ${qualCnt} 品 · 可小额关注 ${watchCnt} 品 · 扣费净收益为正 ${profCnt} 品`;
  }

  let rows = mappedAll.filter(({ c, m }) => {
    if (quickCat !== "all" && (c.category || "other") !== quickCat) return false;
    if (onlyAct && m.verdict !== "建议买入" && m.verdict !== "可小额关注") return false;
    if (q) {
      const zh = String(state.zhNameMap[c.item_id] || c.display_name || "").toLowerCase();
      const en = String(c.item_id || "").toLowerCase();
      if (!zh.includes(q) && !en.includes(q)) return false;
    }
    return true;
  });

  if (sortBy === "net_return") rows.sort((a, b) => b.m.net - a.m.net);
  else if (sortBy === "p_up") rows.sort((a, b) => Number(b.c.p_up) - Number(a.c.p_up));
  else if (sortBy === "accumulation_score") rows.sort((a, b) => Number(b.c.accumulation_score) - Number(a.c.accumulation_score));
  else if (sortBy === "price_asc") rows.sort((a, b) => Number(a.c.latest_price) - Number(b.c.latest_price));
  else if (sortBy === "price_desc") rows.sort((a, b) => Number(b.c.latest_price) - Number(a.c.latest_price));
  else rows.sort((a, b) => b.m.score - a.m.score);

  window._lastBuyFilteredRows = rows.map((x) => x.c);
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="13" class="table-empty">当前筛选条件下暂无饰品（可取消「仅看建议/关注」或清空关键词）</td></tr>`;
    return;
  }

  body.innerHTML = rows.map(({ c, m }, idx) => {
    const score = m.score;
    const barCol = score >= 66 ? "var(--up)" : score >= 56 ? "var(--warn)" : "var(--brand)";
    const vCls = m.verdict === "建议买入" ? "pill-up" : m.verdict === "可小额关注" ? "pill-warn" : m.verdict === "回避" ? "pill-live" : "";
    const pUp = Number(c.p_up || 0.5);
    const tip = `场内滚存(仅卖出费): ${signedPercent(c.net_return_fee_only ?? m.net)} | 一次性出金(+提现): ${signedPercent(c.net_return_fee_withdraw ?? m.net)} | 保守吃单(+价差滑点): ${signedPercent(c.net_return_conservative ?? m.net)}`;
    const platRoute = (c.buy_platform_label && c.best_sell_platform_label)
      ? `<span class="plat-badge plat-badge-out" style="margin-left:5px;font-size:9.5px" title="${escapeHtml(`最优买：${c.buy_platform_label} ${money(c.best_buy_price)} → 最优卖：${c.best_sell_platform_label}` + (c.vs_buff_save_out != null ? ` · 对比BUFF净省 ${Number(c.vs_buff_save_out) >= 0 ? "+" : ""}${money(c.vs_buff_save_out)}` : ""))}">${escapeHtml(c.buy_platform_label)}→${escapeHtml(c.best_sell_platform_label)}</span>`
      : "";
    return `<tr>
      <td class="is-num">${idx + 1}</td>
      <td><span class="clickable-item" data-buy-item="${escapeHtml(c.item_id)}" title="${escapeHtml(c.item_id)}">${escapeHtml(itemName(c.item_id))}</span>${platRoute}</td>
      <td><span class="pill" style="font-size:10px">${BUY_CAT_LABELS[c.category] || c.category || "--"}</span></td>
      <td class="is-num">${money(c.latest_price)}</td>
      <td class="is-num"><div class="pnl-bar-wrap"><span class="pnl-bar-track"><i style="width:${Math.min(100, Math.round(score))}%;background:${barCol}"></i></span><strong style="color:${barCol}">${score.toFixed(1)}</strong></div></td>
      <td class="is-num ${pUp >= 0.55 ? "is-up" : pUp <= 0.45 ? "is-down" : ""}">${percent(pUp, 1)}</td>
      <td class="is-num">${signedPercent(c.gross_return)}</td>
      <td class="is-num ${m.net >= 0 ? "is-up" : "is-down"}" title="${escapeHtml(tip)}"><b>${signedPercent(m.net)}</b></td>
      <td class="is-num">${fixed(c.accumulation_score, 0)}</td>
      <td class="is-num">${percent(c.horizon_vol, 1)}</td>
      <td><span class="pill ${vCls}">${escapeHtml(m.verdict)}</span></td>
      <td>${typeof renderAiTrendCell === "function" ? renderAiTrendCell(c.item_id) : "--"}</td>
      <td><span class="card-sub">${escapeHtml(c.driver || c.phase || "")}</span></td>
    </tr>`;
  }).join("");

  body.querySelectorAll("[data-buy-item]").forEach((el) => {
    el.addEventListener("click", () => jumpToItem(el.dataset.buyItem));
  });
}

async function runBuyRanking(forceRefresh = false) {
  const horizon = byId("horizonSelect")?.value || "14";
  const platform = byId("platformSelect")?.value || "buff";
  const focus = byId("buyFocus")?.value || "all";
  const body = byId("buyList");
  const btn = byId("buyRefreshBtn");
  if (btn) btn.disabled = true;
  if (body) body.innerHTML = `<tr><td colspan="12" class="table-empty">正在基于最新真实 SteamDT 行情计算全量买入推荐值...</td></tr>`;
  try {
    const forceQ = forceRefresh === true ? "&force=1" : "";
    // 周期对比表独立异步加载，绝不阻塞全量买入排行表首屏渲染
    const horPromise = fetchJson(`/api/market/horizon-comparison?limit=10&platform=${encodeURIComponent(platform)}`)
      .then((horP) => {
        const comp = horP.comparison || {};
        byId("horizonVerdict").textContent = comp.verdict || "--";
        const rows = comp.horizons || [];
        const maxR = Math.max(...rows.map((x) => Number(x.profitable_ratio) || 0), 0.01);
        byId("horizonRows").innerHTML = rows
          .map(
            (x) => `
          <tr>
            <td><b>${x.horizon} 天</b></td>
            <td class="is-num">${x.profitable_count} / ${x.sample_items}</td>
            <td class="is-num">${x.qualified_count}</td>
            <td class="is-num">${percent(x.profitable_ratio, 1)}</td>
            <td class="is-num ${x.market_mean_net >= 0 ? "is-up" : "is-down"}">${signedPercent(x.market_mean_net)}</td>
            <td class="is-num ${x.market_median_net >= 0 ? "is-up" : "is-down"}">${signedPercent(x.market_median_net)}</td>
            <td class="is-num ${x.best_net_return >= 0 ? "is-up" : "is-down"}">${signedPercent(x.best_net_return)}</td>
            <td><div class="horizon-bar"><i style="width:${Math.max(3, (x.profitable_ratio / maxR) * 100)}%" data-active="${x.qualified_count > 0}"></i></div></td>
          </tr>`,
          )
          .join("");
      })
      .catch(() => {});

    const buyP = await fetchJson(`/api/market/buy-ranking?source=real&limit=800&focus=${encodeURIComponent(focus)}&horizon=${horizon}&platform=${encodeURIComponent(platform)}&include_withdraw=1${forceQ}`);
    const rk = buyP.ranking || {};
    state.buyCandidates = rk.candidates || [];
    state.buyCostModes = rk.cost_modes || {};
    state.buyBaseCostRate = rk.cost_rate ?? 0;
    const nm = {};
    state.buyCandidates.forEach((c) => {
      if (c.item_id && c.display_name) nm[c.item_id] = c.display_name;
    });
    registerZhNames(nm);

    renderBuyTable();
    state.buyLoaded = true;
    void horPromise;
  } catch (err) {
    byId("buySummary").textContent = `扫描失败：${err.message || err}`;
    if (body) body.innerHTML = `<tr><td colspan="12" class="table-empty">计算失败：${escapeHtml(err.message || err)}</td></tr>`;
  } finally {
    if (btn) btn.disabled = false;
  }
}

function getSavedUserCapital() {
  const raw = Number(localStorage.getItem("cq_user_capital") || "");
  return Number.isFinite(raw) && raw >= 100 ? raw : null;
}

function syncUserCapitalInputs(amount, { sourceId = null } = {}) {
  const valid = Number.isFinite(amount) && amount >= 100 ? String(amount) : "";
  ["apCapital", "btCapital", "paperResetCapital"].forEach((id) => {
    const el = byId(id);
    if (el && id !== sourceId) el.value = valid;
  });
  document.querySelectorAll("[data-cap-preset]").forEach((btn) => {
    btn.classList.toggle("is-active", Number(btn.dataset.capPreset) === Number(amount));
  });
}

function saveUserCapital(amount, sourceId = null) {
  const num = Number(amount);
  if (Number.isFinite(num) && num >= 100) {
    localStorage.setItem("cq_user_capital", String(num));
    syncUserCapitalInputs(num, { sourceId });
    return num;
  }
  return null;
}

function requireUserCapital(inputId, bannerId, label = "初始资产金额") {
  const el = byId(inputId);
  const raw = String(el?.value ?? "").trim();
  const num = Number(raw);
  if (!raw || !Number.isFinite(num) || num < 100) {
    renderBanner(
      bannerId,
      `请先输入你的${label}`,
      "资产金额需由你亲自填写（至少 ¥100，例如 5000、10000、50000），也可点击上方快捷金额按钮一键填入。"
    );
    el?.focus();
    return null;
  }
  saveUserCapital(num, inputId);
  return num;
}

async function runStrategyBacktest() {
  const item = byId("itemSelect")?.value;
  if (!item) return;
  const capital = requireUserCapital("btCapital", "btWarnings", "回测初始资产");
  if (capital === null) return;
  const btn = byId("btRunButton");
  btn.disabled = true;
  byId("btStatus").textContent = "回测计算中...";
  try {
    const params = new URLSearchParams({
      item,
      strategy: byId("btStrategy").value,
      model_id: byId("btModel").value,
      capital: String(capital),
      max_dd: (Number(byId("btMaxDD").value || 15) / 100).toFixed(2),
      platform: byId("platformSelect").value || "buff",
      horizon: byId("horizonSelect").value || "14",
    });
    const d = await fetchJson(`/api/strategy/backtest?${params.toString()}`);
    const r = d.backtest;
    state.backtestData = r;
    byId("btStatus").textContent = `${r.platform.toUpperCase()} · T+${r.trade_lock_days} · 往返成本 ${percent(r.round_trip_cost)}`;
    const trEl = byId("btTotalReturn");
    trEl.textContent = signedPercent(r.total_return);
    trEl.className = r.total_return >= 0 ? "is-up" : "is-down";
    byId("btBenchReturn").textContent = signedPercent(r.benchmark_return);
    byId("btCagr").textContent = signedPercent(r.cagr);
    byId("btSharpe").textContent = fixed(r.sharpe_ratio, 2);
    byId("btSortino").textContent = fixed(r.sortino_ratio, 2);
    byId("btMaxDDOut").textContent = percent(r.max_drawdown);
    byId("btWinRate").textContent = `${percent(r.win_rate, 1)} (${r.total_trades}笔)`;
    byId("btProfitFactor").textContent = fixed(r.profit_factor, 2);
    byId("btFees").textContent = `${money(r.total_fees_paid)} (${percent(r.fee_drag_pct, 1)})`;
    byId("btLockBlocks").textContent = `${r.blocked_by_lock_count} 次`;
    renderBanner("btWarnings", "回测提示", r.warnings || []);
    drawEquityChart(r);
    const tbody = byId("btTrades");
    tbody.innerHTML = r.trades?.length
      ? r.trades
          .slice()
          .reverse()
          .map(
            (t) => `
        <tr>
          <td>${t.entry_date}</td><td>${t.exit_date}</td><td class="is-num">${t.holding_days}天</td>
          <td class="is-num">${money(t.entry_price)}</td><td class="is-num">${money(t.exit_price)}</td>
          <td class="is-num ${t.net_pnl >= 0 ? "is-up" : "is-down"}">${money(t.net_pnl)}</td>
          <td class="is-num ${t.net_return >= 0 ? "is-up" : "is-down"}">${signedPercent(t.net_return)}</td>
          <td class="is-num">${money(t.fees)}</td><td>${escapeHtml(t.reason)}</td>
        </tr>`,
          )
          .join("")
      : `<tr><td colspan="9" class="table-empty">当前参数下无闭环成交</td></tr>`;
  } catch (err) {
    byId("btStatus").textContent = `失败：${err.message || err}`;
  } finally {
    btn.disabled = false;
  }
}

function syncPaperQuoteInput() {
  const sel = byId("paperItem");
  const out = byId("paperQuote");
  if (!sel || !out) return;
  const q = state.paperQuotes.find((x) => x.item_id === sel.value);
  out.value = q ? `¥${Number(q.price).toLocaleString("zh-CN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}${state.paperQuoteDate ? `（${state.paperQuoteDate} 真实收盘）` : ""}` : "--";
}

function renderPaper(acc, quotes, quoteDate) {
  state.paperCache = acc;
  if (!acc) return;
  if (Array.isArray(quotes)) state.paperQuotes = quotes;
  if (typeof quoteDate === "string") state.paperQuoteDate = quoteDate;
  const itemSel = byId("paperItem");
  if (itemSel) {
    const prev = itemSel.value;
    itemSel.innerHTML = state.paperQuotes
      .map((q) => `<option value="${escapeHtml(q.item_id)}">${escapeHtml(itemName(q.item_id))} · ¥${Number(q.price).toLocaleString("zh-CN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</option>`)
      .join("");
    if (prev && [...itemSel.options].some((o) => o.value === prev)) itemSel.value = prev;
  }
  syncPaperQuoteInput();
  byId("paperEquity").textContent = money(acc.total_equity);
  byId("paperCash").textContent = money(acc.cash);
  byId("paperLocked").textContent = money(acc.locked_value);
  byId("paperTotalReturn").textContent = acc.excess_return != null
    ? `${signedPercent(acc.total_return)} (${signedPercent(acc.excess_return)})`
    : signedPercent(acc.total_return);
  byId("paperRealized").textContent = money(acc.realized_pnl);
  byId("paperUnrealized").textContent = money(acc.unrealized_pnl);
  byId("paperDrawdown").textContent = percent(acc.drawdown);
  byId("paperFees").textContent = money(acc.total_fees_paid);
  if (byId("paperSharpe")) {
    byId("paperSharpe").textContent = `${fixed(acc.sharpe ?? 0, 2)} / ${acc.sharpe_psr != null ? percent(acc.sharpe_psr, 0) : "--"}`;
  }
  if (byId("paperWinRate")) {
    byId("paperWinRate").textContent = `${acc.win_rate != null ? percent(acc.win_rate, 1) : "--"} (${acc.closed_trades ?? 0} 笔)`;
  }
  if (byId("paperBenchReturn")) {
    byId("paperBenchReturn").textContent = acc.benchmark_return != null ? signedPercent(acc.benchmark_return) : "--";
  }
  if (byId("paperT7Blocks")) {
    byId("paperT7Blocks").textContent = `${acc.t7_lock_blocks ?? 0} 次`;
  }
  const auto = acc.auto || {};
  if (byId("paperAutoToggle")) byId("paperAutoToggle").checked = Boolean(auto.enabled);
  if (byId("paperAutoMeta")) {
    const lastLog = (auto.log || [])[0];
    byId("paperAutoMeta").textContent = `${auto.enabled ? "已开启" : "已暂停"} · 待成交 ${auto.pending_count ?? 0} 笔 · 已导入 ${auto.imported_count ?? 0} 笔${auto.last_bar ? ` · 最近行情 ${auto.last_bar}` : ""}${lastLog?.note ? ` · ${lastLog.note}` : ""}`;
  }
  if (byId("paperAutoPending")) {
    const apRows = auto.pending || [];
    byId("paperAutoPending").innerHTML = apRows.length
      ? apRows.map((o) => {
          const isBuy = String(o.action || "").toUpperCase() === "BUY";
          const detail = isBuy
            ? `预算 ${money(o.budget)}${o.max_qty != null ? ` · 上限 ${o.max_qty} 件` : ""}`
            : "全部已解锁持仓";
          return `<tr>
            <td><span class="pill ${isBuy ? "pill-live" : "pill-warn"}">${isBuy ? "待买" : "待卖"}</span></td>
            <td>${escapeHtml(itemName(o.item_id || ""))}</td>
            <td class="mono">${escapeHtml(o.signal_date || "--")}</td>
            <td class="is-num">${o.ref_price != null ? money(o.ref_price) : "--"}</td>
            <td>${escapeHtml(detail)}</td>
            <td>${escapeHtml(o.reason || "--")}</td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="6" class="table-empty">暂无自动跟随待成交挂单</td></tr>`;
  }
  byId("paperKillStatus").textContent = acc.kill_switch_triggered
    ? `已熔断：${acc.kill_switch_reason || "触及回撤阈值"}`
    : `正常运行 · ${String(acc.platform || "buff").toUpperCase()} · T+${acc.trade_lock_days ?? 7}`;
  byId("paperPositions").innerHTML = acc.positions?.length
    ? acc.positions
        .map(
          (p) => `
      <tr>
        <td>${escapeHtml(itemName(p.item_id))}</td><td>${p.entry_date}</td><td>${p.unlock_date}</td>
        <td><span class="pill ${p.is_locked ? "pill-warn" : "pill-live"}">${p.is_locked ? `锁定剩${p.days_to_unlock}天` : "可卖出"}</span></td>
        <td class="is-num">${p.qty}</td><td class="is-num">${money(p.entry_raw_price)}</td>
        <td class="is-num">${money(p.mark_price)}</td>
        <td class="is-num ${p.unrealized_pnl >= 0 ? "is-up" : "is-down"}">${money(p.unrealized_pnl)}</td>
      </tr>`,
        )
        .join("")
    : `<tr><td colspan="8" class="table-empty">当前空仓</td></tr>`;
  byId("paperOrders").innerHTML = acc.orders?.length
    ? acc.orders
        .map(
          (o) => `
      <tr>
        <td>${o.date}</td><td>${escapeHtml(itemName(o.item_id))}</td><td>${o.side}</td>
        <td><span class="pill ${o.status === "FILLED" ? "pill-live" : "pill-warn"}">${o.status === "FILLED" ? "已成交" : "风控拦截"}</span></td>
        <td class="is-num">${o.qty}</td><td class="is-num">${o.exec_price ? money(o.exec_price) : "--"}</td>
        <td class="is-num">${money(o.fees)}</td><td>${escapeHtml(o.reason)}</td>
      </tr>`,
        )
        .join("")
    : `<tr><td colspan="8" class="table-empty">暂无委托记录</td></tr>`;
  state.paperLoaded = true;
}

async function loadPaperStatus() {
  const d = await fetchJson("/api/paper/status");
  renderPaper(d.account, d.account?.quotes || [], d.account?.quote_date || "");
}

async function submitPaperOrder() {
  const item_id = byId("paperItem")?.value;
  if (!item_id) {
    renderBanner("paperMessage", "无法下单", "当前没有可用的真实行情标的。");
    return;
  }
  const qty = Number(byId("paperQty").value || 1);
  if (!Number.isFinite(qty) || qty <= 0) {
    renderBanner("paperMessage", "无法下单", "数量必须为正数。");
    return;
  }
  // 不提交价格与日期：成交价与成交日完全由服务器按真实行情与当前系统日期决定
  const body = {
    item_id,
    side: byId("paperSide").value,
    qty,
    note: byId("paperNote").value || "",
    platform: byId("platformSelect").value || "buff",
  };
  const { ok, data } = await postJson("/api/paper/order", body);
  if (data.account) renderPaper(data.account);
  const pxInfo = data.market_price ? `按真实行情价 ${money(data.market_price)}（${data.quote_date || "--"} 收盘）成交；` : "";
  renderBanner("paperMessage", ok ? "委托成交" : "风控拦截", `${ok ? pxInfo : ""}${data.order?.reason || data.error || ""}`);
}

async function loadTracker() {
  const bucket = byId("trackerBucket")?.value ?? "real";
  const modelId = byId("trackerModelSelect")?.value || "";
  const qSum = bucket ? `?bucket=${encodeURIComponent(bucket)}` : "";
  const qCmp = new URLSearchParams({ limit: "30" });
  if (bucket) qCmp.set("bucket", bucket);
  if (modelId) qCmp.set("model_id", modelId);
  try {
    const [sumP, cmpP, retP] = await Promise.all([
      fetchJson(`/api/tracker/summary${qSum}`),
      fetchJson(`/api/tracker/compare?${qCmp.toString()}`),
      fetchJson("/api/tracker/retention").catch(() => null),
    ]);
    const inv = retP?.training_inventory || null;
    if (inv && byId("tkTrainInvBody")) {
      if (byId("tkTrainInvTotal")) {
        byId("tkTrainInvTotal").textContent = `${inv.source_count || 0} 大数据源 · 合计 ${(Number(inv.total_size_kb || 0) / 1024).toFixed(2)} MB`;
      }
      byId("tkTrainInvBody").innerHTML = (inv.sources || []).map((s) => {
        const span = (s.date_min || s.date_max) ? `${s.date_min || "--"} ~ ${s.date_max || "--"}` : "--";
        const sizeTxt = Number(s.size_kb || 0) >= 1024 ? `${(Number(s.size_kb) / 1024).toFixed(2)} MB` : `${Number(s.size_kb || 0).toFixed(1)} KB`;
        return `<tr>
          <td><strong>${escapeHtml(s.label)}</strong></td>
          <td><code style="font-size:11px">${escapeHtml(s.file)}</code></td>
          <td class="is-num">${Number(s.rows || 0).toLocaleString()}</td>
          <td class="is-num">${sizeTxt}</td>
          <td>${escapeHtml(span)}</td>
          <td>${escapeHtml(s.retention || "--")}</td>
          <td><span class="pill ${Number(s.rows || 0) > 0 ? "pill-brand" : ""}" style="font-size:10px">${Number(s.rows || 0) > 0 ? "持续留存" : "待积累"}</span></td>
        </tr>`;
      }).join("");
    }
    const tk = sumP.tracking || {};
    const ret = tk.retention || {};
    const bKey = bucket || "real";
    const cal = sumP.model_state?.buckets?.[bKey] || {};
    const rw = ret.real_window || [];
    byId("tkWindow").textContent = rw[0] && rw[1] ? `${rw[0].slice(5)}~${rw[1].slice(5)}` : `${ret.retention_days ?? 14}天`;
    byId("tkRealBars").textContent = `${ret.real_bars_kept ?? 0} 条 (${ret.real_items_kept ?? 0}品)`;
    byId("tkTotalLogged").textContent = tk.total_logged ?? 0;
    byId("tkMatured").textContent = `${tk.matured_forecasts ?? 0} (${tk.total_matched_points ?? 0}点)`;
    byId("tkMape").textContent = tk.matured_forecasts ? `${percent(1 - tk.overall_mape)} (${percent(tk.overall_mape)})` : "--";
    byId("tkRwMape").textContent = tk.matured_forecasts ? `${percent(1 - tk.overall_rw_mape)}` : "--";
    const ed = byId("tkEdge");
    ed.textContent = tk.matured_forecasts ? signedPercent(tk.overall_edge_vs_rw) : "--";
    ed.className = tk.overall_edge_vs_rw >= 0 ? "is-up" : "is-down";
    byId("tkCoverage").textContent = tk.matured_forecasts ? percent(tk.overall_coverage_rate) : "--";
    byId("tkVersion").textContent = cal.version ? `v${cal.version}` : "未优化";
    const dw = cal.direction_weights || { lr: 0.45, hgb: 0.30, et: 0.25 };
    if (byId("tkDirWeights")) {
      byId("tkDirWeights").textContent = `LR ${percent(dw.lr, 0)} / HGB ${percent(dw.hgb, 0)} / ET ${percent(dw.et, 0)}`;
    }
    const tf = cal.trade_feedback || {};
    if (byId("tkTradeFeedback")) {
      byId("tkTradeFeedback").textContent = tf.sample_count != null
        ? `${tf.sample_count}/${tf.min_samples || 20} 笔${tf.status === "accepted" ? " ✓" : " (积累中)"}`
        : "0 / 20 笔 (积累中)";
      if (tf.real_desk_samples != null || tf.autopilot_samples != null) {
        byId("tkTradeFeedback").title = `AI托管实盘(1.0×): ${tf.autopilot_samples ?? 0} 笔 · 真实账户实盘(1.5×): ${tf.real_desk_samples ?? 0} 笔`;
      }
    }
    if (byId("tkGateStatus")) {
      const sched = sumP.auto_opt_schedule || {};
      const gs = cal.gate_status;
      const prefix = gs === "accepted"
        ? "已采纳✓"
        : gs === "kept_previous"
          ? "已拦截退化"
          : "每2周自动";
      byId("tkGateStatus").textContent = sched.remaining_label
        ? `${prefix} · ${sched.remaining_label}`
        : prefix;
    }
    byId("trackerOptVersion").textContent = cal.version
      ? `分桶 ${bKey} · v${cal.version} · 加权精度 ${percent(1 - cal.weighted_mape)} · 方向命中率 ${cal.weighted_direction_hit != null ? percent(cal.weighted_direction_hit, 1) : "--"} · 每14天自动运行`
      : `分桶 ${bKey} · 待运行优化（每14天自动运行）`;

    const wMap = cal.model_weights || {};
    const sMap = cal.shrink_overrides || {};
    const kMap = cal.k_overrides || {};
    byId("trackerLeaderboard").innerHTML = tk.leaderboard?.length
      ? tk.leaderboard
          .map(
            (r) => `
        <tr>
          <td><b>${escapeHtml(r.model_id)}</b></td>
          <td class="is-num">${r.matured_forecasts}</td>
          <td class="is-num">${percent(r.mape)}</td>
          <td class="is-num">${percent(r.rw_mape)}</td>
          <td class="is-num ${r.edge_vs_rw >= 0 ? "is-up" : "is-down"}">${signedPercent(r.edge_vs_rw)}</td>
          <td class="is-num">${fixed(r.edge_t_stat, 2)}</td>
          <td class="is-num">${signedPercent(r.bias)}</td>
          <td class="is-num">${percent(r.coverage_rate, 1)}</td>
          <td class="is-num">${wMap[r.model_id] !== undefined ? percent(wMap[r.model_id], 1) : "--"}</td>
          <td class="is-num">${sMap[r.model_id] !== undefined ? fixed(sMap[r.model_id], 2) : "--"}</td>
          <td class="is-num">${kMap[r.model_id] !== undefined ? fixed(kMap[r.model_id], 2) : "--"}</td>
        </tr>`,
          )
          .join("")
      : `<tr><td colspan="11" class="table-empty">暂无核验记录</td></tr>`;

    byId("trackerStepCurve").innerHTML = tk.step_curve?.length
      ? tk.step_curve
          .map(
            (s) => `
        <tr>
          <td>T+${s.step}</td><td class="is-num">${s.samples}</td>
          <td class="is-num">${percent(s.mape)}</td><td class="is-num">${percent(s.rw_mape)}</td>
          <td class="is-num ${s.edge_vs_rw >= 0 ? "is-up" : "is-down"}">${signedPercent(s.edge_vs_rw)}</td>
          <td class="is-num">${signedPercent(s.bias)}</td><td class="is-num">${percent(s.coverage_rate, 1)}</td>
        </tr>`,
          )
          .join("")
      : `<tr><td colspan="7" class="table-empty">暂无分步长数据</td></tr>`;

    state.trackerComparisons = cmpP.comparisons || [];
    const sel = byId("trackerCompareSelect");
    sel.innerHTML = "";
    state.trackerComparisons.forEach((c, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `${c.as_of_date} · ${itemName(c.item_id)} · ${c.model_id} · 误差 ${percent(c.summary?.mape)}`;
      sel.appendChild(opt);
    });
    if (state.trackerComparisons.length) drawTrackerChart(state.trackerComparisons[0]);
    state.trackerLoaded = true;
  } catch (err) {
    renderBanner("trackerMessage", "加载失败", err.message || String(err));
  }
}

async function runGptForecast() {
  const item = byId("itemSelect")?.value;
  if (!item) return;
  const btn = byId("gptForecastButton");
  btn.disabled = true;
  byId("gptStatus").textContent = "调用 AI 复核中...";
  try {
    const params = new URLSearchParams({
      item,
      horizon: byId("horizonSelect").value || "14",
      models: [...state.selectedModelIds].join(","),
      live: byId("liveToggle").checked ? "1" : "0",
    });
    const d = await fetchJson(`/api/gpt-forecast?${params.toString()}`);
    const rv = d.gpt_forecast || d.gpt_review || d;
    byId("gptAction").textContent = rv.action || "--";
    byId("gptAction").className = `signal-pill ${rv.action || "HOLD"}`;
    byId("gptSummary").textContent = rv.summary || "复核完成";
    byId("gptThesis").textContent = rv.thesis || "";
    const bullets = [
      ...(rv.key_drivers || []).map((t) => `驱动：${t}`),
      ...(rv.risk_flags || []).map((t) => `风险：${t}`),
      ...(rv.invalidation_conditions || []).map((t) => `失效条件：${t}`),
    ];
    byId("gptDrivers").innerHTML = bullets.map((t) => `<li>${escapeHtml(t)}</li>`).join("");
    const who = [rv.label || rv.provider_name, rv.model].filter(Boolean).join(" / ");
    byId("gptStatus").textContent = who ? `已完成 · ${who}` : "已完成";
  } catch (err) {
    byId("gptStatus").textContent = "未配置或调用失败";
    byId("gptSummary").textContent = "AI 复核暂不可用";
    byId("gptThesis").textContent = String(err.message || err);
    if (String(err.message || "").includes("配置 AI 模型")) {
      openLlmConfigModal();
    }
  } finally {
    btn.disabled = false;
  }
}

/* ---- AI Provider Configuration (2-Step Modal) ---- */
let _llmConfigState = { presets: [], profiles: [], active_id: null, active: null };
let _llmEditingProvider = null;
let _llmEditingProfileId = null;

function setLlmFormNotice(text, tone = "") {
  const el = byId("llmFormNotice");
  if (!el) return;
  if (!text) {
    el.style.display = "none";
    el.textContent = "";
    return;
  }
  el.style.display = "block";
  el.className = `llm-form-notice${tone ? ` is-${tone}` : ""}`;
  el.textContent = text;
}

function renderAiMultiPicker() {
  const btn = byId("aiMultiBtn");
  const listEl = byId("aiMultiList");
  const list = _llmConfigState.profiles || [];
  if (!state.selectedAiProfileIds) state.selectedAiProfileIds = new Set();
  const validIds = new Set(list.map((p) => String(p.id)));
  [...state.selectedAiProfileIds].forEach((id) => {
    if (!validIds.has(id)) state.selectedAiProfileIds.delete(id);
  });
  if (!state.selectedAiProfileIds.size && list.length) {
    const act = list.find((p) => p.is_active) || list[0];
    if (act) state.selectedAiProfileIds.add(String(act.id));
  }
  if (btn) {
    btn.textContent = list.length ? `AI 模型 (${state.selectedAiProfileIds.size}/${list.length}) ▾` : "AI 模型 (0) ▾";
  }
  if (!listEl) return;
  if (!list.length) {
    listEl.innerHTML = `<div class="ai-multi-empty">尚未配置 AI 服务商<br/>点击下方按钮添加一个或多个模型</div>`;
    return;
  }
  listEl.innerHTML = list.map((p, idx) => {
    const id = String(p.id);
    const checked = state.selectedAiProfileIds.has(id);
    const color = typeof AI_CURVE_COLORS !== "undefined" ? AI_CURVE_COLORS[idx % AI_CURVE_COLORS.length] : "#f472b6";
    const text = p.model ? `${p.label} · ${p.model}` : p.label;
    return `<label class="ai-multi-item"><input type="checkbox" data-ai-multi-chk="${escapeHtml(id)}"${checked ? " checked" : ""} /><span class="ai-multi-dot" style="background:${color}"></span><span style="min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(text)}</span></label>`;
  }).join("");
  listEl.querySelectorAll("[data-ai-multi-chk]").forEach((chk) => {
    chk.addEventListener("change", () => {
      const id = String(chk.dataset.aiMultiChk);
      if (chk.checked) state.selectedAiProfileIds.add(id);
      else state.selectedAiProfileIds.delete(id);
      if (btn) btn.textContent = `AI 模型 (${state.selectedAiProfileIds.size}/${list.length}) ▾`;
    });
  });
}

function renderLlmActiveBar() {
  const label = byId("llmActiveLabel");
  const pills = byId("llmProfilePills");
  const act = _llmConfigState.active;
  const list = _llmConfigState.profiles || [];
  renderAiMultiPicker();
  if (label) {
    if (act) {
      label.innerHTML = `当前启用：<b>${escapeHtml(act.label)}</b> · <span class="mono">${escapeHtml(act.model || "未选模型")}</span> <small style="color:var(--muted)">(${escapeHtml(act.api_key_masked)})</small>`;
    } else if (_llmConfigState.env_openai_configured) {
      label.textContent = "当前使用环境变量 OPENAI_API_KEY";
    } else {
      label.textContent = "未配置 AI 服务商，点击右上角「配置 AI 模型」接入";
    }
  }
  document.querySelectorAll("[data-sync-llm-profile]").forEach((sel) => {
    const opts = [];
    if (!list.length) {
      opts.push(
        _llmConfigState.env_openai_configured
          ? '<option value="__env__">环境变量 OPENAI_API_KEY</option>'
          : '<option value="">未配置 AI 模型</option>'
      );
    } else {
      list.forEach((p) => {
        const text = p.model ? `${p.label} · ${p.model}` : p.label;
        opts.push(`<option value="${escapeHtml(p.id)}"${p.is_active ? " selected" : ""}>${escapeHtml(text)}</option>`);
      });
    }
    opts.push('<option value="__config__">＋ 配置 / 管理模型...</option>');
    sel.innerHTML = opts.join("");
    if (sel.dataset.llmBound !== "1") {
      sel.dataset.llmBound = "1";
      sel.addEventListener("change", async (e) => {
        const val = e.target.value;
        if (val === "__config__") {
          renderLlmActiveBar();
          openLlmConfigModal();
          return;
        }
        if (!val || val === "__env__") return;
        const { ok, data } = await postJson("/api/llm/profiles/activate", { profile_id: val });
        if (ok) {
          _llmConfigState = data;
          renderLlmActiveBar();
          renderLlmModalGrid();
          setStatus(`已切换 AI 模型：${data.active?.label || ""} ${data.active?.model || ""}`.trim());
        } else {
          renderLlmActiveBar();
        }
      });
    }
  });
  if (!pills) return;
  pills.innerHTML = list.map((p) => (
    `<button type="button" class="pill ${p.is_active ? "pill-live" : ""}" data-llm-switch="${escapeHtml(p.id)}" title="${escapeHtml(p.base_url)} · ${escapeHtml(p.model)}">${escapeHtml(p.label)}${p.model ? ` · ${escapeHtml(p.model)}` : ""}</button>`
  )).join("");
  pills.querySelectorAll("[data-llm-switch]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pid = btn.dataset.llmSwitch;
      const { ok, data } = await postJson("/api/llm/profiles/activate", { profile_id: pid });
      if (ok) {
        _llmConfigState = data;
        renderLlmActiveBar();
        renderLlmModalGrid();
      }
    });
  });
}

function renderLlmModalGrid() {
  const grid = byId("llmProviderGrid");
  if (grid) {
    const activeProv = _llmConfigState.active?.provider || "";
    grid.innerHTML = (_llmConfigState.presets || []).map((p) => `
      <button type="button" class="llm-provider-card ${p.id === activeProv ? "is-selected" : ""}" data-llm-preset="${escapeHtml(p.id)}">
        <span class="llm-provider-badge" style="background:${escapeHtml(p.color || "#3b82f6")}">${escapeHtml(p.badge || "AI")}</span>
        <span class="llm-provider-meta">
          <b>${escapeHtml(p.name)}</b>
          <small>${escapeHtml(p.desc || "")}</small>
        </span>
      </button>
    `).join("");
    grid.querySelectorAll("[data-llm-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = (_llmConfigState.presets || []).find((x) => x.id === btn.dataset.llmPreset);
        if (preset) openLlmForm(preset, null);
      });
    });
  }

  const wrap = byId("llmSavedListWrap");
  const listEl = byId("llmSavedList");
  const saved = _llmConfigState.profiles || [];
  if (wrap && listEl) {
    if (!saved.length) {
      wrap.style.display = "none";
      listEl.innerHTML = "";
    } else {
      wrap.style.display = "block";
      listEl.innerHTML = saved.map((p) => `
        <div class="llm-saved-row ${p.is_active ? "is-active" : ""}">
          <div style="min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">
            <b>${escapeHtml(p.label)}</b>
            <span class="card-sub"> · ${escapeHtml(p.model || "未设模型")} · ${escapeHtml(p.api_key_masked)}</span>
          </div>
          <div style="display:flex;gap:6px;flex:0 0 auto">
            ${p.is_active ? `<span class="pill pill-live">启用中</span>` : `<button type="button" class="btn btn-ghost" style="height:24px;padding:0 8px;font-size:11px" data-llm-act="${escapeHtml(p.id)}">启用</button>`}
            <button type="button" class="btn btn-ghost" style="height:24px;padding:0 8px;font-size:11px" data-llm-edit="${escapeHtml(p.id)}">编辑</button>
            <button type="button" class="btn btn-ghost" style="height:24px;padding:0 8px;font-size:11px" data-llm-del="${escapeHtml(p.id)}">删除</button>
          </div>
        </div>
      `).join("");
      listEl.querySelectorAll("[data-llm-act]").forEach((b) => b.addEventListener("click", async () => {
        const { ok, data } = await postJson("/api/llm/profiles/activate", { profile_id: b.dataset.llmAct });
        if (ok) { _llmConfigState = data; renderLlmActiveBar(); renderLlmModalGrid(); }
      }));
      listEl.querySelectorAll("[data-llm-edit]").forEach((b) => b.addEventListener("click", () => {
        const prof = saved.find((x) => x.id === b.dataset.llmEdit);
        const preset = (_llmConfigState.presets || []).find((x) => x.id === prof?.provider) || { id: "custom", name: "其他 / 自定义", base_url: "", default_model: "", suggested_models: [] };
        if (prof) openLlmForm(preset, prof);
      }));
      listEl.querySelectorAll("[data-llm-del]").forEach((b) => b.addEventListener("click", async () => {
        const { ok, data } = await postJson("/api/llm/profiles/delete", { profile_id: b.dataset.llmDel });
        if (ok) { _llmConfigState = data; renderLlmActiveBar(); renderLlmModalGrid(); }
      }));
    }
  }
}

function populateLlmModelOptions(models, preferred = "") {
  const dl = byId("llmModelDatalist");
  const sel = byId("llmModelSelect");
  const inp = byId("llmModelInput");
  if (dl) dl.innerHTML = (models || []).map((m) => `<option value="${escapeHtml(m)}"></option>`).join("");
  if (sel) {
    if (models && models.length) {
      sel.style.display = "";
      sel.innerHTML = `<option value="">从已获取的 ${models.length} 个模型中选择...</option>` + models.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");
      if (preferred && models.includes(preferred)) sel.value = preferred;
    } else {
      sel.style.display = "none";
      sel.innerHTML = "";
    }
  }
  if (inp && preferred) inp.value = preferred;
}

function openLlmForm(preset, existingProfile) {
  _llmEditingProvider = preset.id;
  _llmEditingProfileId = existingProfile ? existingProfile.id : null;
  byId("llmStepSelect").style.display = "none";
  byId("llmStepForm").style.display = "block";
  byId("llmFormTitle").textContent = existingProfile ? `编辑 ${existingProfile.label}` : `接入 ${preset.name}`;
  byId("llmBaseUrlInput").value = existingProfile?.base_url || preset.base_url || "";
  byId("llmApiKeyInput").value = "";
  byId("llmApiKeyInput").placeholder = existingProfile?.has_key ? `已保存 ${existingProfile.api_key_masked}（留空保持不变）` : "粘贴 API Key";
  byId("llmLabelInput").value = existingProfile?.label || "";
  byId("llmModelInput").value = existingProfile?.model || preset.default_model || "";
  populateLlmModelOptions(preset.suggested_models || [], existingProfile?.model || preset.default_model || "");
  setLlmFormNotice("");
}

function showLlmStepSelect() {
  byId("llmStepSelect").style.display = "block";
  byId("llmStepForm").style.display = "none";
  setLlmFormNotice("");
}

async function loadLlmConfig() {
  try {
    _llmConfigState = await fetchJson("/api/llm/config");
    renderLlmActiveBar();
    renderLlmModalGrid();
  } catch (_) {}
}

async function openLlmConfigModal() {
  await loadLlmConfig();
  showLlmStepSelect();
  byId("llmConfigModal")?.classList.add("is-open");
}

async function fetchLlmModelsUI() {
  const btn = byId("llmFetchModelsBtn");
  btn.disabled = true;
  btn.textContent = "获取中...";
  setLlmFormNotice("正在请求 /models 获取可用模型列表...");
  try {
    const { ok, data } = await postJson("/api/llm/models", {
      provider: _llmEditingProvider || "custom",
      profile_id: _llmEditingProfileId,
      base_url: byId("llmBaseUrlInput").value.trim(),
      api_key: byId("llmApiKeyInput").value.trim(),
    });
    if (ok && data.models?.length) {
      populateLlmModelOptions(data.models, byId("llmModelInput").value.trim() || data.models[0]);
      setLlmFormNotice(`已自动获取 ${data.models.length} 个模型，请从下拉中选择或直接修改。`, "ok");
    } else if (ok) {
      setLlmFormNotice("连接成功，但接口未返回模型列表，请手动填写模型 ID（豆包可填接入点ID）。", "err");
    } else {
      setLlmFormNotice(data.error || "获取模型失败，请检查接口地址与 API Key。", "err");
    }
  } catch (err) {
    setLlmFormNotice(`获取模型失败：${err.message || err}`, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "自动获取模型";
  }
}

async function testLlmUI() {
  const btn = byId("llmTestBtn");
  btn.disabled = true;
  btn.textContent = "测试中...";
  setLlmFormNotice("正在发送轻量测试请求...");
  try {
    const { ok, data } = await postJson("/api/llm/test", {
      provider: _llmEditingProvider || "custom",
      profile_id: _llmEditingProfileId,
      base_url: byId("llmBaseUrlInput").value.trim(),
      api_key: byId("llmApiKeyInput").value.trim(),
      model: byId("llmModelInput").value.trim(),
    });
    if (ok) {
      setLlmFormNotice(`连接成功！模型 ${data.model} 回复：${data.reply}`, "ok");
    } else {
      setLlmFormNotice(data.error || "连接测试失败", "err");
    }
  } catch (err) {
    setLlmFormNotice(`连接测试失败：${err.message || err}`, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "测试连接";
  }
}

async function saveLlmUI() {
  const btn = byId("llmSaveBtn");
  btn.disabled = true;
  try {
    const { ok, data } = await postJson("/api/llm/profiles", {
      provider: _llmEditingProvider || "custom",
      profile_id: _llmEditingProfileId,
      base_url: byId("llmBaseUrlInput").value.trim(),
      api_key: byId("llmApiKeyInput").value.trim(),
      label: byId("llmLabelInput").value.trim(),
      model: byId("llmModelInput").value.trim(),
      activate: true,
    });
    if (ok) {
      _llmConfigState = data;
      renderLlmActiveBar();
      renderLlmModalGrid();
      setLlmFormNotice("保存并启用成功！现在可直接点击「运行 AI 复核」。", "ok");
      setTimeout(() => byId("llmConfigModal")?.classList.remove("is-open"), 600);
    } else {
      setLlmFormNotice(data.error || "保存失败", "err");
    }
  } catch (err) {
    setLlmFormNotice(`保存失败：${err.message || err}`, "err");
  } finally {
    btn.disabled = false;
  }
}

async function runVnpyReplay() {
  const item = byId("itemSelect")?.value;
  if (!item) return;
  const btn = byId("vnpyReplayButton");
  btn.disabled = true;
  byId("vnpyStatus").textContent = "回放中...";
  try {
    const params = new URLSearchParams({
      item,
      horizon: byId("horizonSelect").value || "14",
      models: [...state.selectedModelIds].join(","),
      live: byId("liveToggle").checked ? "1" : "0",
      limit: "90",
    });
    const d = await fetchJson(`/api/vnpy/replay?${params.toString()}`);
    const v = d.vnpy || {};
    byId("vnpyContractCount").textContent = v.contract_count ?? 1;
    byId("vnpyBarCount").textContent = v.bar_count ?? "--";
    byId("vnpyTickCount").textContent = v.tick_count ?? "--";
    byId("vnpyPlanCount").textContent = v.plan_count ?? "--";
    byId("vnpySummary").textContent = `已推送合约 ${v.vt_symbol || item} 的 Bar / Tick / Forecast / Plan 事件。`;
    byId("vnpyEvents").innerHTML = (v.recent_events || [])
      .slice(-15)
      .reverse()
      .map((ev) => `<div class="vnpy-event-item"><span>${escapeHtml(ev.type)}</span><span>${escapeHtml(ev.summary || "")}</span></div>`)
      .join("");
    byId("vnpyStatus").textContent = "完成";
  } catch (err) {
    byId("vnpyStatus").textContent = `失败：${err.message || err}`;
  } finally {
    btn.disabled = false;
  }
}

/* ===========================================================================
   Navigation & Event Wiring
   =========================================================================== */

const _MORE_VIEWS = new Set(["flow", "models", "backtest", "tracker", "agents"]);

function activateView(name, { syncHash = true } = {}) {
  if (!VIEWS.includes(name)) name = "overview";
  state.view = name;
  document.querySelectorAll(".nav-tab[data-view-target]").forEach((t) => {
    t.classList.toggle("is-active", t.dataset.viewTarget === name);
  });
  const moreBtn = byId("navMoreBtn");
  const moreMenu = byId("navMoreMenu");
  if (moreBtn) moreBtn.classList.toggle("is-active", _MORE_VIEWS.has(name));
  if (moreMenu) moreMenu.hidden = true;
  if (moreBtn) moreBtn.setAttribute("aria-expanded", "false");
  document.querySelectorAll(".shell-main > [data-view]").forEach((sec) => {
    sec.classList.toggle("is-visible", sec.dataset.view === name);
  });
  if (syncHash && location.hash.replace(/^#/, "") !== name) {
    history.replaceState(null, "", `#${name}`);
  }
  if (name === "buy" && !state.buyLoaded) runBuyRanking();
  if (name === "paper" && !state.paperLoaded) loadPaperStatus();
  if (name === "realdesk") loadRealDesk();
  if (name === "autopilot" && !state.autopilotLoaded) {
    state.autopilotLoaded = true;
    loadAutopilotJournal();
    const savedCap = getSavedUserCapital();
    if (savedCap !== null) syncUserCapitalInputs(savedCap);
    loadAutopilotLive();
  }
  if (name === "tracker" && !state.trackerLoaded) loadTracker();
  if (name === "radar" && !state.radarLoaded) runDirectionRadar();
  scheduleRedrawAll();
}

function wireEvents() {
  document.querySelectorAll(".nav-tab[data-view-target]").forEach((t) => {
    t.addEventListener("click", () => activateView(t.dataset.viewTarget));
  });
  window.addEventListener("hashchange", () => activateView(location.hash.replace(/^#/, "") || "overview", { syncHash: false }));
  window.addEventListener("resize", scheduleRedrawAll);

  byId("langToggleBtn")?.addEventListener("click", toggleItemLang);
  byId("themeToggleBtn")?.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
  byId("runForecastBtn")?.addEventListener("click", runForecast);
  byId("itemSelect")?.addEventListener("change", runForecast);
  const syncHorizonControls = (val, sourceEl) => {
    const master = byId("horizonSelect");
    if (master && master !== sourceEl) master.value = val;
    document.querySelectorAll("[data-sync-horizon]").forEach((el) => {
      if (el !== sourceEl) el.value = val;
    });
    state.buyLoaded = false;
    if (state.view === "buy") runBuyRanking();
    else runForecast();
  };
  const syncPlatformControls = (val, sourceEl) => {
    const master = byId("platformSelect");
    if (master && master !== sourceEl) master.value = val;
    document.querySelectorAll("[data-sync-platform]").forEach((el) => {
      if (el !== sourceEl) el.value = val;
    });
    state.buyLoaded = false;
    if (state.view === "buy") runBuyRanking();
    else if (state.view === "overview") runForecast();
  };
  byId("horizonSelect")?.addEventListener("change", (e) => syncHorizonControls(e.target.value, e.target));
  byId("platformSelect")?.addEventListener("change", (e) => syncPlatformControls(e.target.value, e.target));
  document.querySelectorAll("[data-sync-horizon]").forEach((el) => {
    el.addEventListener("change", (e) => syncHorizonControls(e.target.value, e.target));
  });
  document.querySelectorAll("[data-sync-platform]").forEach((el) => {
    el.addEventListener("change", (e) => syncPlatformControls(e.target.value, e.target));
  });
  byId("liveToggle")?.addEventListener("change", runForecast);
  byId("itemSearch")?.addEventListener("input", (e) => {
    state.itemFilter = e.target.value;
    renderItems();
    const q = e.target.value.trim();
    clearTimeout(state.catalogDebounce);
    if (q.length >= 2) {
      state.catalogDebounce = setTimeout(() => searchFullCatalogUI(q, { auto: true }), 350);
    } else if (!q) {
      hideCatalogPopover();
    }
  });
  byId("itemSearch")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      searchFullCatalogUI(e.target.value.trim());
    } else if (e.key === "Escape") {
      hideCatalogPopover();
    }
  });
  byId("catalogSearchBtn")?.addEventListener("click", () => {
    searchFullCatalogUI(byId("itemSearch")?.value.trim() || "");
  });
  byId("catalogPopoverClose")?.addEventListener("click", hideCatalogPopover);
  byId("sysVersionActionBtn")?.addEventListener("click", handleVersionActionClick);
  document.addEventListener("click", (e) => {
    const pop = byId("catalogPopover");
    const wrap = e.target?.closest?.(".catalog-search-wrap");
    if (pop && !pop.hidden && !wrap) hideCatalogPopover();
  });

  // Model Modal
  const modal = byId("modelModal");
  byId("openModelsBtn")?.addEventListener("click", () => modal.classList.add("is-open"));
  byId("closeModelsBtn")?.addEventListener("click", () => modal.classList.remove("is-open"));
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.remove("is-open");
  });
  byId("resetDefaultModelsBtn")?.addEventListener("click", () => {
    state.selectedModelIds = new Set(DEFAULT_MODEL_IDS);
    renderModelPicker();
  });
  byId("applyModelsBtn")?.addEventListener("click", () => {
    syncModelsFromModal();
    modal.classList.remove("is-open");
    runForecast();
  });

  // View actions
  byId("radarScanBtn")?.addEventListener("click", runDirectionRadar);
  byId("radarFocus")?.addEventListener("change", runDirectionRadar);
  byId("marketReportBtn")?.addEventListener("click", runMarketReport);
  byId("buyRefreshBtn")?.addEventListener("click", () => runBuyRanking(true));
  byId("buyFocus")?.addEventListener("change", () => runBuyRanking(false));
  byId("buyCostMode")?.addEventListener("change", renderBuyTable);
  byId("buySort")?.addEventListener("change", renderBuyTable);
  byId("buyFilterInput")?.addEventListener("input", renderBuyTable);
  byId("buyOnlyActionable")?.addEventListener("change", renderBuyTable);
  byId("btRunButton")?.addEventListener("click", runStrategyBacktest);
  byId("paperOrderButton")?.addEventListener("click", submitPaperOrder);
  byId("paperItem")?.addEventListener("change", syncPaperQuoteInput);
  byId("paperMtmButton")?.addEventListener("click", async () => {
    const { data } = await postJson("/api/paper/mark-to-market", {});
    if (data.account) renderPaper(data.account);
    renderBanner("paperMessage", "估值更新", "已按服务器端真实行情最新价重估账户权益。");
  });
  byId("paperResetButton")?.addEventListener("click", async () => {
    const capital = requireUserCapital("paperResetCapital", "paperMessage", "重置账户初始资产");
    if (capital === null) return;
    const { data } = await postJson("/api/paper/reset", { initial_capital: capital, platform: byId("platformSelect").value || "buff" });
    if (data.account) renderPaper(data.account);
    renderBanner("paperMessage", "账户重置", `模拟账户已按你的输入重置为 ${money(capital)}，全部空仓并以今日起算。`);
  });
  byId("paperAutoToggle")?.addEventListener("change", async (e) => {
    const enabled = Boolean(e.target?.checked);
    const { ok, data } = await postJson("/api/paper/auto/config", { enabled });
    if (data?.account) renderPaper(data.account);
    renderBanner("paperMessage", enabled ? "已开启自动跟随" : "已暂停自动跟随", ok ? `模拟实盘将在每轮新行情到达后${enabled ? "自动跟随 AI 信号（T+1 收盘成交）" : "暂停导入新 AI 信号"}。` : (data?.error || "设置失败"));
  });
  byId("paperAutoStepBtn")?.addEventListener("click", async () => {
    const btn = byId("paperAutoStepBtn");
    if (btn) btn.disabled = true;
    try {
      const { ok, data } = await postJson("/api/paper/auto/step", {});
      if (data?.account) renderPaper(data.account);
      const st = data?.step || {};
      renderBanner("paperMessage", ok ? "自动策略已执行一轮" : "执行失败", st.note || st.reason || data?.error || "无待成交或新信号");
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // User capital sync & quick-fill chips
  const savedCapInit = getSavedUserCapital();
  if (savedCapInit !== null) syncUserCapitalInputs(savedCapInit);
  ["apCapital", "btCapital", "paperResetCapital"].forEach((id) => {
    byId(id)?.addEventListener("input", (e) => {
      const n = Number(e.target.value);
      if (Number.isFinite(n) && n >= 100) saveUserCapital(n, id);
    });
  });
  document.querySelectorAll("[data-cap-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const amt = Number(btn.dataset.capPreset);
      saveUserCapital(amt);
      byId("apVerdictBanner").style.display = "none";
    });
  });

  // AI Autopilot events
  byId("apModeSimBtn")?.addEventListener("click", () => switchAutopilotMode("sim"));
  byId("apModeLiveBtn")?.addEventListener("click", () => switchAutopilotMode("live"));
  byId("apPlatform")?.addEventListener("change", syncAutopilotPlatformFees);
  byId("apPnlBasis")?.addEventListener("change", () => {
    if (state.autopilotData) renderAutopilot(state.autopilotData, state.autopilotMode);
  });
  byId("apQuickBasisToggle")?.addEventListener("click", () => {
    const sel = byId("apPnlBasis");
    if (!sel) return;
    sel.value = sel.value === "cash_out" ? "in_platform" : "cash_out";
    if (state.autopilotData) renderAutopilot(state.autopilotData, state.autopilotMode);
  });
  byId("apJumpWalletBtn")?.addEventListener("click", () => {
    const bar = byId("apWalletBar");
    if (bar) {
      bar.scrollIntoView({ behavior: "smooth", block: "center" });
      bar.classList.remove("is-highlight");
      void bar.offsetWidth;
      bar.classList.add("is-highlight");
    }
    setTimeout(() => byId("apWalletAmount")?.focus(), 250);
  });
  byId("apRunSimBtn")?.addEventListener("click", runAutopilotSimulation);
  byId("apStepLiveBtn")?.addEventListener("click", () => {
    const noPending = !(state.autopilotData?.pending_buys?.length);
    stepAutopilotLive(noPending);
  });
  byId("apWalletAllCashBtn")?.addEventListener("click", () => {
    const cash = Number(state.autopilotData?.summary?.cash ?? state.autopilotData?.wallet?.available_cash ?? 0);
    if (byId("apWalletAmount")) byId("apWalletAmount").value = cash > 0 ? cash.toFixed(2) : "";
  });
  byId("apWalletDepositBtn")?.addEventListener("click", async () => {
    const amt = Number(byId("apWalletAmount")?.value || 0);
    if (!(amt > 0)) return setStatus("请输入大于 0 的充值金额");
    const { ok, data } = await postJson("/api/autopilot/wallet/deposit", { amount: amt });
    if (ok && data.autopilot) {
      state.autopilotData = data.autopilot;
      renderAutopilot(data.autopilot, "live");
      if (byId("apWalletAmount")) byId("apWalletAmount").value = "";
      setStatus(`已充值 ${money(amt)} 到平台账户（0% 手续费）`);
    } else {
      setStatus(`充值失败：${data.error || "未知错误"}`);
    }
  });
  byId("apWalletWithdrawBtn")?.addEventListener("click", async () => {
    const amt = Number(byId("apWalletAmount")?.value || 0);
    if (!(amt > 0)) return setStatus("请输入大于 0 的提现金额");
    const { ok, data } = await postJson("/api/autopilot/wallet/withdraw", { amount: amt });
    if (ok && data.autopilot) {
      state.autopilotData = data.autopilot;
      renderAutopilot(data.autopilot, "live");
      if (byId("apWalletAmount")) byId("apWalletAmount").value = "";
      const last = data.autopilot?.wallet?.ledger?.[0];
      setStatus(last ? `已提现 ${money(last.amount)} → 到账钱包 ${money(last.net_amount)}（实扣提现费 ${money(last.fee)}）` : "提现成功");
    } else {
      setStatus(`提现失败：${data.error || "未知错误"}`);
    }
  });
  byId("apMaxReturnPresetBtn")?.addEventListener("click", async () => {
    if (byId("apPlatform")) byId("apPlatform").value = "auto_best";
    syncAutopilotPlatformFees();
    if (byId("apFocus")) byId("apFocus").value = "all";
    if (byId("apPnlBasis")) byId("apPnlBasis").value = "in_platform";
    if (byId("apMaxPos")) byId("apMaxPos").value = "25";
    if (byId("apMaxWeight")) byId("apMaxWeight").value = "25";
    if (byId("apSizing")) byId("apSizing").value = "max_return";
    if (byId("apDiversifyTiers")) byId("apDiversifyTiers").checked = true;
    if (byId("apCostStressCheck")) byId("apCostStressCheck").checked = false;
    if (byId("apThreshold")) byId("apThreshold").value = "0.06";
    if (state.autopilotMode === "live") {
      const cap = Number(state.autopilotData?.config?.initial_capital || byId("apCapital")?.value || 10000);
      const { ok, data } = await postJson("/api/autopilot/config", readAutopilotConfig(cap));
      if (ok && data?.autopilot) {
        state.autopilotData = data.autopilot;
        renderAutopilot(data.autopilot, "live");
      }
    }
    renderBanner("apVerdictBanner", "已启用并保存「能买尽买 · 多档分散」预设", [
      "不限平台（auto_best 2.0% 最低卖出费）、全 701 品池、最多 25 仓位、单品上限 25%、0% 现金缓冲、置信阈值 0.06。",
      "已关闭 ~4.9% 保守压力门槛（仍严格要求扣真实卖出费 2.0% 后预期净收益 > 0，且保留 T+1 收盘成交与 T+7 锁定）。",
      "提示：放宽压力门槛会提高成交率与资金利用率，但抗滑点缓冲变薄，实盘前请充分观察。",
    ]);
  });
  byId("apSaveConfigBtn")?.addEventListener("click", async () => {
    const cap = Number(state.autopilotData?.config?.initial_capital || byId("apCapital")?.value || 10000);
    const { ok, data } = await postJson("/api/autopilot/config", readAutopilotConfig(cap));
    if (ok && data?.autopilot) {
      state.autopilotData = data.autopilot;
      renderAutopilot(data.autopilot, "live");
      setStatus("已原地保存当前持续托管账户配置（保留现金与持仓）");
      renderBanner("apVerdictBanner", "配置已保存到当前持续托管账户", [
        "现金、持仓与历史记录完整保留，未重置账户。",
        "点击「执行今日 AI 调仓」将立即按新参数生成下一交易日待成交挂单。",
      ]);
    } else {
      renderBanner("apVerdictBanner", "保存配置失败", data?.error || "未知错误");
    }
  });
  byId("apMarkLiveBtn")?.addEventListener("click", markAutopilotLive);
  byId("apResetLiveBtn")?.addEventListener("click", resetAutopilotLive);
  byId("apJournalRefreshBtn")?.addEventListener("click", loadAutopilotJournal);
  byId("calMonitorRefreshBtn")?.addEventListener("click", () => loadCalibrationMonitor(true));
  byId("apJournalAction")?.addEventListener("change", loadAutopilotJournal);
  byId("apJournalMode")?.addEventListener("change", loadAutopilotJournal);
  byId("closeJdBtn")?.addEventListener("click", () => byId("journalDetailModal")?.classList.remove("is-open"));
  byId("journalDetailModal")?.addEventListener("click", (e) => {
    if (e.target === byId("journalDetailModal")) byId("journalDetailModal").classList.remove("is-open");
  });
  initAutopilotChartHover();

  byId("trackerRefreshButton")?.addEventListener("click", loadTracker);
  byId("trackerBucket")?.addEventListener("change", loadTracker);
  byId("trackerModelSelect")?.addEventListener("change", loadTracker);
  byId("trackerCompareSelect")?.addEventListener("change", (e) => {
    const idx = Number(e.target.value || 0);
    if (state.trackerComparisons[idx]) drawTrackerChart(state.trackerComparisons[idx]);
  });
  byId("trackerPruneButton")?.addEventListener("click", async () => {
    const retention_days = Number(byId("trackerRetentionDays")?.value || 14);
    const { ok, data } = await postJson("/api/tracker/prune", { retention_days });
    if (ok && data.retention) {
      renderBanner("trackerMessage", `已同步 ${retention_days} 天保留库`, `窗口 ${data.retention.window_start} ~ ${data.retention.window_end}：真实 ${data.retention.real_market?.kept_bars} 条，预测 ${data.retention.forecast_ledger?.kept} 条`);
      loadTracker();
    }
  });
  byId("trackerBackfillButton")?.addEventListener("click", async () => {
    const retention_days = Number(byId("trackerRetentionDays")?.value || 14);
    const source_bucket = byId("trackerBucket")?.value || "real";
    byId("trackerBackfillButton").disabled = true;
    try {
      const { ok, data } = await postJson("/api/tracker/backfill", { source_bucket, horizon: 7, retention_days });
      if (ok) {
        renderBanner("trackerMessage", "近 2 周回填完成", `窗口 ${data.backfill?.window_start} ~ ${data.backfill?.window_end}：真实 ${data.backfill?.real_bars_kept} 条，预测 ${data.backfill?.forecast_curves_kept} 条`);
        loadTracker();
      }
    } finally {
      byId("trackerBackfillButton").disabled = false;
    }
  });
  byId("trackerOptimizeButton")?.addEventListener("click", async () => {
    const retention_days = Number(byId("trackerRetentionDays")?.value || 14);
    const source_bucket = byId("trackerBucket")?.value || "real";
    byId("trackerOptimizeButton").disabled = true;
    try {
      const { ok, data } = await postJson("/api/tracker/optimize", { source_bucket, retention_days });
      if (ok && data.state) {
        renderBanner("trackerMessage", `闭环优化完成 (v${data.version})`, data.state.recommendations || []);
        loadTracker();
      }
    } finally {
      byId("trackerOptimizeButton").disabled = false;
    }
  });
  byId("gptForecastButton")?.addEventListener("click", runGptForecast);
  byId("aiPredictBtn")?.addEventListener("click", runOverviewAiPredict);
  byId("aiRepClearBtn")?.addEventListener("click", () => {
    state.aiForecast = null;
    state.aiForecasts = null;
    renderAiPredictCard(null);
    if (state.data) drawPriceChart(state.data);
  });
  byId("showHistory30mToggle")?.addEventListener("change", () => {
    if (state.data) drawPriceChart(state.data);
  });
  byId("llmConfigOpenBtn")?.addEventListener("click", openLlmConfigModal);
  byId("closeLlmModalBtn")?.addEventListener("click", () => byId("llmConfigModal")?.classList.remove("is-open"));
  byId("llmConfigModal")?.addEventListener("click", (e) => {
    if (e.target === byId("llmConfigModal")) byId("llmConfigModal").classList.remove("is-open");
  });
  byId("llmBackToGridBtn")?.addEventListener("click", showLlmStepSelect);
  byId("llmFetchModelsBtn")?.addEventListener("click", fetchLlmModelsUI);
  byId("llmTestBtn")?.addEventListener("click", testLlmUI);
  byId("llmSaveBtn")?.addEventListener("click", saveLlmUI);
  byId("llmModelSelect")?.addEventListener("change", (e) => {
    if (e.target.value) byId("llmModelInput").value = e.target.value;
  });
  byId("vnpyReplayButton")?.addEventListener("click", runVnpyReplay);
  loadLlmConfig();
  if (typeof wireAiCommitteeEvents === "function") wireAiCommitteeEvents();
}

let _lastPoolCount = 0;
let _lastSyncAt = null;
let _syncPollTimer = null;

async function refreshRealPoolBadge() {
  try {
    const d = await fetchJson("/api/data/sync-status");
    const sync = d?.sync || {};
    const pill = byId("itemPoolPill");
    const cnt = Number(sync.pool_count || 0);
    const nextMin = Math.max(0, Math.round(Number(sync.next_sync_in_sec || 0) / 60));
    if (pill) {
      if (sync.running) {
        const rpsTxt = Number(sync.sync_rps || 0) > 0 ? ` · ${Number(sync.sync_rps).toFixed(1)}品/s` : "";
        const label = sync.phase === "hourly"
          ? `自动补全小时线 · ${cnt}品`
          : sync.phase === "optimizing"
            ? `自动闭环验证优化 · ${cnt}品`
            : `自动同步 ${sync.done || 0}/${sync.total || 0} · ${cnt}品${rpsTxt}`;
        pill.textContent = label;
        pill.className = "pill pill-warn";
        pill.title = `正在后台并发从 SteamDT 拉取真实日线/小时线并自动重估账户：${sync.current_item || ""}`;
      } else {
        pill.textContent = `真实池 ${cnt} 品 ✓`;
        pill.className = "pill pill-live";
        pill.title = `每 30 分钟自动刷新真实价格并重估账户（下次刷新约 ${nextMin} 分钟后 · 今日已更新 ${sync.synced_today ?? 0}/${cnt} 品）`;
      }
    }
    const syncStamp = sync.last_sync_at || null;
    const syncRefreshed = Boolean(_lastSyncAt && syncStamp && syncStamp !== _lastSyncAt);
    const poolGrew = _lastPoolCount > 0 && cnt > _lastPoolCount;
    // 每 30 分钟行情刷新完成或新标的入池后，自动重拉当前页面持仓/报价/排行
    if (poolGrew || syncRefreshed) {
      if (state.view === "paper" || state.paperLoaded) loadPaperStatus();
      if (state.view === "autopilot" && state.autopilotMode === "live") loadAutopilotLive();
      if (state.view === "overview" && state.data) loadHistory30mForCurrent();
      if (state.view === "overview") loadMarketOverview(true);
      state.radarLoaded = false;
      state.buyLoaded = false;
      fetchJson("/api/items").then((p) => {
        if (p?.items?.length) {
          state.items = p.items;
          const nm = {};
          state.items.forEach((it) => { if (it.item_id && it.display_name) nm[it.item_id] = it.display_name; });
          registerZhNames(nm);
          renderItems();
        }
      }).catch(() => {});
      fetchJson("/api/items/names").then((p) => registerZhNames(p?.names || {})).catch(() => {});
    }
    _lastPoolCount = cnt;
    if (syncStamp) _lastSyncAt = syncStamp;
    clearTimeout(_syncPollTimer);
    _syncPollTimer = setTimeout(refreshRealPoolBadge, sync.running ? 5000 : 30000);
  } catch (_) {}
}

function hideCatalogPopover() {
  const pop = byId("catalogPopover");
  if (pop) pop.hidden = true;
}

async function searchFullCatalogUI(query, { auto = false } = {}) {
  const pop = byId("catalogPopover");
  const meta = byId("catalogPopoverMeta");
  const box = byId("catalogResults");
  if (!pop || !box) return;
  pop.hidden = false;
  if (!auto) meta.textContent = "正在检索全库 45,907 个 CS2 饰品...";
  try {
    const d = await fetchJson(`/api/items/search?q=${encodeURIComponent(query)}&limit=40`);
    const rows = d.results || [];
    meta.textContent = query
      ? `匹配 ${d.match_count ?? rows.length} 个（全库 ${Number(d.total_catalog || 45907).toLocaleString()} · 本地真实池 ${d.synced_count ?? "--"} 品）`
      : `已同步真实池 ${d.synced_count ?? rows.length} 品（输入中/英文关键词搜全库 ${Number(d.total_catalog || 45907).toLocaleString()}）`;
    if (byId("itemPoolPill") && d.synced_count != null) {
      byId("itemPoolPill").textContent = `真实池 ${d.synced_count} 品`;
    }
    const newNames = {};
    rows.forEach((r) => {
      if (r.item_id && r.display_name) newNames[r.item_id] = r.display_name;
    });
    registerZhNames(newNames);

    box.innerHTML = rows.length
      ? rows.map((r) => {
          const primary = state.itemLang === "zh" ? (r.display_name || r.item_id) : r.item_id;
          const secondary = state.itemLang === "zh" ? r.item_id : (r.display_name || "");
          const priceTxt = r.last_price != null ? `<span class="mono" style="font-size:11.5px;color:var(--ink-2)">${money(r.last_price)}</span>` : "";
          const badge = r.is_synced
            ? `<span class="pill pill-live" style="font-size:10px">已同步 ${r.rows || ""}日</span>`
            : `<button type="button" class="btn btn-primary" style="height:24px;padding:0 9px;font-size:10.5px" data-pull-item="${escapeHtml(r.item_id)}">拉取真实走势</button>`;
          return `<div class="catalog-row" data-cat-item="${escapeHtml(r.item_id)}" data-cat-synced="${r.is_synced ? "1" : "0"}">
            <div class="catalog-row-main">
              <b>${escapeHtml(primary)}</b>
              <small>${escapeHtml(secondary)}</small>
            </div>
            <div class="catalog-row-actions">${priceTxt}${badge}</div>
          </div>`;
        }).join("")
      : `<div class="empty-box" style="margin:10px">未找到匹配饰品，请尝试更短的关键词（如 龙狙 / AK / 蝴蝶刀 / Case）</div>`;

    box.querySelectorAll("[data-pull-item]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        pullCatalogItemUI(btn.dataset.pullItem, btn);
      });
    });
    box.querySelectorAll(".catalog-row").forEach((row) => {
      row.addEventListener("click", () => {
        const iid = row.dataset.catItem;
        if (row.dataset.catSynced === "1") {
          selectOrAddItem(iid);
          hideCatalogPopover();
          activateView("overview");
          runForecast();
        } else {
          const btn = row.querySelector("[data-pull-item]");
          pullCatalogItemUI(iid, btn);
        }
      });
    });
  } catch (err) {
    box.innerHTML = `<div class="empty-box" style="margin:10px">检索失败：${escapeHtml(err.message || err)}</div>`;
  }
}

function selectOrAddItem(itemId, displayName, lastPrice) {
  if (!state.items.some((it) => it.item_id === itemId)) {
    state.items.unshift({
      item_id: itemId,
      display_name: displayName || itemId,
      latest_price: lastPrice ?? 0,
    });
    if (displayName) registerZhNames({ [itemId]: displayName });
  }
  state.itemFilter = "";
  if (byId("itemSearch")) byId("itemSearch").value = "";
  renderItems();
  const sel = byId("itemSelect");
  if (sel) sel.value = itemId;
}

async function pullCatalogItemUI(itemId, btnEl) {
  if (!itemId) return;
  if (btnEl) {
    btnEl.disabled = true;
    btnEl.textContent = "拉取中...";
  }
  setStatus(`正在从 SteamDT 拉取 ${itemName(itemId)}...`);
  try {
    const { ok, data } = await postJson("/api/items/pull", { item_id: itemId });
    if (ok && data.ok) {
      selectOrAddItem(data.item_id, data.display_name, data.last_price);
      if (byId("itemPoolPill") && data.dataset_item_count != null) {
        byId("itemPoolPill").textContent = `真实池 ${data.dataset_item_count} 品`;
      }
      hideCatalogPopover();
      setStatus(`已拉取 ${data.daily_rows} 日线 + ${data.hourly_bars} 小时线`);
      activateView("overview");
      await runForecast();
      if (state.paperLoaded) loadPaperStatus();
      state.radarLoaded = false;
    } else {
      if (btnEl) {
        btnEl.disabled = false;
        btnEl.textContent = "重试拉取";
      }
      setStatus(`拉取失败：${data.error || "未知错误"}`);
    }
  } catch (err) {
    if (btnEl) {
      btnEl.disabled = false;
      btnEl.textContent = "重试拉取";
    }
    setStatus(`拉取失败：${err.message || err}`);
  }
}

function showSysNotice(text, tone = "") {
  const el = byId("sysUpdateNotice");
  if (!el) return;
  if (!text) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  el.className = `sys-update-notice${tone ? ` is-${tone}` : ""}`;
  el.innerHTML = `<span>${escapeHtml(text)}</span><button type="button" class="btn btn-ghost" style="height:22px;padding:0 8px;font-size:10.5px" id="sysNoticeCloseBtn">关闭</button>`;
  byId("sysNoticeCloseBtn")?.addEventListener("click", () => { el.hidden = true; });
}

let _sysUpdateLatestTag = "";

function setVersionActionState(mode, label = "") {
  const btn = byId("sysVersionActionBtn");
  if (!btn) return;
  btn.dataset.mode = mode;
  btn.classList.remove("is-ready", "is-latest");
  if (mode === "checking") {
    btn.disabled = true;
    btn.textContent = label || "检查中...";
  } else if (mode === "update") {
    btn.disabled = false;
    btn.classList.add("is-ready");
    btn.textContent = label || (_sysUpdateLatestTag ? `立即更新 (${_sysUpdateLatestTag})` : "立即更新");
  } else if (mode === "updating") {
    btn.disabled = true;
    btn.classList.add("is-ready");
    btn.textContent = label || "更新中...";
  } else if (mode === "latest") {
    btn.disabled = false;
    btn.classList.add("is-latest");
    btn.textContent = label || "已是最新 ✓";
  } else {
    btn.disabled = false;
    btn.textContent = label || "检查版本与更新";
  }
}

function handleVersionActionClick() {
  const btn = byId("sysVersionActionBtn");
  if (!btn || btn.disabled) return;
  if (btn.dataset.mode === "update") {
    applySystemUpdate();
  } else {
    checkSystemUpdate();
  }
}

async function loadSystemVersion() {
  try {
    const info = await fetchJson("/api/system/version");
    const pill = byId("sysVersionPill");
    const repoLink = byId("sysRepoLink");
    if (pill && info?.current_version) {
      pill.textContent = `v${info.current_version}`;
    }
    if (repoLink) {
      if (info?.repo_url) repoLink.href = info.repo_url;
      repoLink.title = `GitHub 仓库 · 当前版本 v${info?.current_version || "--"} · 提交 ${info?.local_commit || "--"} · 分支 ${info?.branch || "main"}${info?.dirty ? "（有未提交改动）" : ""}`;
    }
  } catch (_) {}
}

async function checkSystemUpdate() {
  setVersionActionState("checking");
  try {
    const d = await fetchJson("/api/system/check-update");
    const pill = byId("sysVersionPill");
    if (pill && d.current_version) pill.textContent = `v${d.current_version}`;
    if (d.has_update) {
      _sysUpdateLatestTag = d.latest_tag || "";
      setVersionActionState("update", d.latest_tag ? `立即更新 ${d.latest_tag}` : "立即更新");
      showSysNotice(d.message || "发现新版本，再次点击「立即更新」即可拉取并重启", "update");
    } else {
      _sysUpdateLatestTag = "";
      setVersionActionState(d.status === "unreachable" ? "check" : "latest");
      showSysNotice(d.message || `当前已是最新版本 v${d.current_version}`, d.status === "unreachable" ? "warn" : "ok");
    }
  } catch (err) {
    _sysUpdateLatestTag = "";
    setVersionActionState("check");
    showSysNotice(`检查更新失败：${err.message || err}`, "warn");
  }
}

async function waitForServerBackOnline(prevVer) {
  for (let i = 0; i < 20; i++) {
    await new Promise((r) => setTimeout(r, 1500));
    try {
      const h = await fetchJson("/api/health");
      if (h?.ok) {
        showSysNotice(`更新成功，服务已恢复运行（v${h.version || prevVer}），正在刷新页面...`, "ok");
        setTimeout(() => location.reload(), 600);
        return;
      }
    } catch (_) {}
  }
  showSysNotice("更新已拉取完成，请手动刷新页面确认服务状态。", "warn");
}

async function applySystemUpdate() {
  const btn = byId("sysVersionActionBtn");
  if (!btn || btn.disabled) return;
  setVersionActionState("updating");
  showSysNotice("正在从 GitHub 拉取更新并准备平滑重启...", "update");
  try {
    const { ok, data } = await postJson("/api/system/update", { restart: true });
    if (ok && data?.updated) {
      showSysNotice(data.message || "更新成功，正在重启服务...", "ok");
      await waitForServerBackOnline(data.current_version);
    } else if (ok) {
      _sysUpdateLatestTag = "";
      setVersionActionState("latest");
      showSysNotice(data.message || "当前已是最新版本", "ok");
    } else {
      setVersionActionState("update");
      showSysNotice(data.message || "更新失败", "warn");
    }
  } catch (err) {
    setVersionActionState("update");
    showSysNotice(`更新失败：${err.message || err}`, "warn");
  }
}

let _mktOverviewData = null;
let _mktMoverTab = "gainers";
let _mktBoardMode = "real";

function renderMarketOverview() {
  const ov = _mktOverviewData;
  if (!ov) return;
  const idx = ov.index || null;
  const valEl = byId("mktIdxValue");
  const diffEl = byId("mktIdxDiff");
  const timeEl = byId("mktIdxTime");
  const spark = byId("mktIdxSpark");
  if (idx && idx.value != null) {
    const up = Number(idx.diff) >= 0;
    const cls = up ? "is-up" : "is-down";
    const sign = up ? "+" : "";
    if (valEl) { valEl.textContent = Number(idx.value).toFixed(2); valEl.className = `mkt-idx-val ${cls}`; }
    if (diffEl) { diffEl.textContent = `${sign}${Number(idx.diff).toFixed(2)} (${sign}${Number(idx.diff_pct).toFixed(2)}%)`; diffEl.className = `mkt-idx-diff ${cls}`; }
    if (timeEl && idx.updated_at) timeEl.textContent = `24h · ${String(idx.updated_at).slice(11, 16)} UTC`;
    if (spark && Array.isArray(idx.points) && idx.points.length >= 2) {
      const ys = idx.points.map((p) => Number(p[1]));
      const mn = Math.min(...ys), mx = Math.max(...ys), span = Math.max(mx - mn, 0.01);
      const pts = ys.map((y, i) => {
        const x = (i / (ys.length - 1)) * 176 + 2;
        const py = 49 - ((y - mn) / span) * 42;
        return `${x.toFixed(1)},${py.toFixed(1)}`;
      });
      const stroke = up ? "#f04b52" : "#19c37d";
      const fill = up ? "rgba(240,75,82,0.18)" : "rgba(25,195,125,0.18)";
      spark.innerHTML = `<polygon points="2,52 ${pts.join(" ")} 178,52" fill="${fill}"/><polyline points="${pts.join(" ")}" fill="none" stroke="${stroke}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    }
  } else if (valEl) {
    valEl.textContent = "--";
  }

  if (byId("mktPoolMeta")) byId("mktPoolMeta").textContent = `${ov.pool_size || 0} 品 · ${ov.latest_date || "--"}`;
  const secHost = byId("mktSectorList");
  if (secHost) {
    secHost.innerHTML = (ov.sectors || []).map((s) => {
      const up = Number(s.avg_ret_1d) >= 0;
      return `<div class="mkt-sector-chip" title="7日均值 ${signedPercent(s.avg_ret_7d)} · 当日上涨占比 ${percent(s.up_ratio_1d, 0)}">
        <span>${escapeHtml(s.label)} <small>${s.count}品</small></span>
        <b class="${up ? "is-up" : "is-down"}">${signedPercent(s.avg_ret_1d)}</b>
        <small>7日 ${signedPercent(s.avg_ret_7d)}</small>
      </div>`;
    }).join("");
  }

  const mHost = byId("mktMoversList");
  if (mHost) {
    const boardsObj = ov.boards || null;
    const isPred = _mktBoardMode === "forecast_7d";
    const bucket = boardsObj ? (isPred ? boardsObj.forecast_7d : boardsObj.real) : null;
    const fallbackRows = _mktMoverTab === "losers" ? ov.top_losers : ov.top_gainers;
    const rows = (bucket && bucket[_mktMoverTab]) ? bucket[_mktMoverTab] : (fallbackRows || []);

    const track = ov.boards_tracking || null;
    const trackEl = byId("mktBoardsTrackMeta");
    if (trackEl) {
      const hitObj = track?.hit_at_10?.[_mktMoverTab];
      const hitTxt = hitObj && hitObj.hit_at_10 != null ? ` · Hit@10 ${percent(hitObj.hit_at_10, 0)}` : "";
      if (isPred && boardsObj?.target_date_7d) {
        trackEl.textContent = `目标日 ${boardsObj.target_date_7d} · 已归档 ${track?.archived_days ?? 0} 天${hitTxt}`;
      } else {
        trackEl.textContent = `已归档 ${track?.archived_days ?? 0} 天 · 到期配对 ${track?.matured_pairs ?? 0} 组${hitTxt}`;
      }
    }
    const noteEl = byId("mktBoardsNote");
    if (noteEl && boardsObj?.honest_note) {
      noteEl.textContent = isPred
        ? `未来 7 天预测由本地因果岭回归（${boardsObj.model || "ridge"}，仅用到期样本）生成；每日自动归档至 data/market_boards_history.jsonl（保留 ${track?.retention_days ?? 90} 天），满 7 天后自动核算 Hit@10 供模型训练。`
        : `${boardsObj.honest_note} 每日自动归档至 data/market_boards_history.jsonl（保留 ${track?.retention_days ?? 90} 天）。`;
    }

    const fmtMetric = (m) => {
      if (isPred) {
        if (_mktMoverTab === "gainers" || _mktMoverTab === "losers") {
          const v = Number(m.pred_ret_7d || 0);
          return `<span class="mkt-mover-px">${money(m.price)}→${money(m.pred_price_7d)}</span><span class="mkt-mover-prob">P=${Math.round(Number(m.p_up || 0.5) * 100)}%</span><span class="mkt-mover-ret ${v >= 0 ? "is-up" : "is-down"}">${signedPercent(v)}</span>`;
        }
        if (_mktMoverTab === "turnover") {
          return `<span class="mkt-mover-px">${money(m.pred_price_7d)}</span><span class="mkt-mover-ret is-up">活度 ${money(m.pred_turnover_7d)}</span>`;
        }
        if (_mktMoverTab === "heat") {
          return `<span class="mkt-mover-px">${fixed(m.heat, 1)}→</span><span class="mkt-mover-ret is-up">${fixed(m.pred_heat_7d, 1)}</span>`;
        }
        const d = Number(m.pred_heat_delta_7d || 0);
        return `<span class="mkt-mover-px">${fixed(m.heat, 1)}→${fixed(m.pred_heat_7d, 1)}</span><span class="mkt-mover-ret ${d >= 0 ? "is-up" : "is-down"}">${d >= 0 ? "+" : ""}${fixed(d, 1)}</span>`;
      }
      if (_mktMoverTab === "gainers" || _mktMoverTab === "losers") {
        const up = Number(m.ret_1d || 0) >= 0;
        return `<span class="mkt-mover-px">${money(m.price)}</span><span class="mkt-mover-ret ${up ? "is-up" : "is-down"}">${signedPercent(m.ret_1d)}</span>`;
      }
      if (_mktMoverTab === "turnover") {
        return `<span class="mkt-mover-px">${fixed(m.active_hours, 0)}h/日</span><span class="mkt-mover-ret is-up">活度 ${money(m.turnover_proxy)}</span>`;
      }
      if (_mktMoverTab === "heat") {
        return `<span class="mkt-mover-px">${money(m.price)}</span><span class="mkt-mover-ret is-up">热度 ${fixed(m.heat, 1)}</span>`;
      }
      const d = Number(m.heat_delta || 0);
      return `<span class="mkt-mover-px">热度 ${fixed(m.heat, 1)}</span><span class="mkt-mover-ret ${d >= 0 ? "is-up" : "is-down"}">${d >= 0 ? "+" : ""}${fixed(d, 1)}</span>`;
    };

    mHost.innerHTML = rows.slice(0, 10).map((m, idx) => {
      const rk = Number(m.rank || idx + 1);
      return `<div class="mkt-mover-row" data-ov-item="${escapeHtml(m.item_id)}" title="${escapeHtml(m.item_id)} · ${money(m.price)}">
        <span class="mkt-mover-left"><span class="mkt-mover-rank ${rk <= 3 ? "is-top3" : ""}">#${rk}</span><span class="mkt-mover-name">${escapeHtml(itemName(m.item_id))}</span></span>
        <span class="mkt-mover-right">${fmtMetric(m)}</span>
      </div>`;
    }).join("") || `<div class="card-sub">暂无榜单数据</div>`;
    mHost.querySelectorAll("[data-ov-item]").forEach((el) => {
      el.addEventListener("click", () => jumpToItem(el.dataset.ovItem));
    });
  }
}

async function loadMarketOverview(refresh = false) {
  try {
    const res = await fetchJson(`/api/market/overview${refresh ? "?refresh=1" : ""}`);
    if (res?.overview) {
      _mktOverviewData = res.overview;
      const nm = {};
      const collect = (arr) => (arr || []).forEach((m) => {
        if (m.item_id && m.display_name) nm[m.item_id] = m.display_name;
      });
      collect(res.overview.top_gainers);
      collect(res.overview.top_losers);
      if (res.overview.boards) {
        Object.values(res.overview.boards.real || {}).forEach(collect);
        Object.values(res.overview.boards.forecast_7d || {}).forEach(collect);
      }
      registerZhNames(nm);
      renderMarketOverview();
    }
  } catch (_) {}
}

async function loadPlatformCompare(itemId, expectedReturn = 0, refresh = false) {
  const body = byId("platCmpBody");
  if (!body || !itemId) return;
  const subEl = byId("platCmpSub");
  if (subEl) subEl.textContent = `${itemName(itemId)} · 正在获取跨平台报价...`;
  try {
    const q = new URLSearchParams({ item: itemId, exp_ret: String(expectedReturn || 0), refresh: refresh ? "1" : "0" });
    const res = await fetchJson(`/api/market/platform-compare?${q.toString()}`);
    const currentSel = byId("itemSelect")?.value || "";
    if (currentSel && currentSel !== itemId) return;
    const cmp = res?.compare;
    if (!cmp || !cmp.available) {
      if (byId("platCmpBestBuy")) byId("platCmpBestBuy").textContent = "--";
      if (byId("platCmpBestBuySub")) byId("platCmpBestBuySub").textContent = cmp?.message || "暂无多平台报价";
      if (byId("platCmpBestSellIn")) byId("platCmpBestSellIn").textContent = "--";
      if (byId("platCmpBestSellOut")) byId("platCmpBestSellOut").textContent = "--";
      if (byId("platCmpSaveBuff")) byId("platCmpSaveBuff").textContent = "--";
      body.innerHTML = `<tr><td colspan="8" class="table-empty">${escapeHtml(cmp?.message || "暂无有效多平台实时在售报价（请稍后重试或检查 SteamDT 密钥）")}</td></tr>`;
      return;
    }
    const bb = cmp.best_buy, bi = cmp.best_sell_in_platform, bo = cmp.best_sell_cash_out;
    if (byId("platCmpBestBuy")) byId("platCmpBestBuy").textContent = `${bb.label} ${money(bb.sell_price)}`;
    if (byId("platCmpBestBuySub")) byId("platCmpBestBuySub").textContent = `在售 ${bb.sell_count} 件 · 买入 0% 手续费`;
    if (byId("platCmpBestSellIn")) byId("platCmpBestSellIn").textContent = `${bi.label} ${money(bi.in_platform_net_sell)}`;
    if (byId("platCmpBestSellInSub")) byId("platCmpBestSellInSub").textContent = `挂单 ${money(bi.sell_price)} · 扣卖出费 ${percent(bi.sell_fee_rate, 1)}`;
    if (byId("platCmpBestSellOut")) byId("platCmpBestSellOut").textContent = `${bo.label} ${money(bo.cash_out_net_sell)}`;
    if (byId("platCmpBestSellOutSub")) byId("platCmpBestSellOutSub").textContent = `卖出+提现 ${percent(bo.withdraw_fee_rate, 1)} 后实到`;
    const svOut = Number(cmp.vs_buff_save_cash_out || 0);
    const svIn = Number(cmp.vs_buff_save_in_platform || 0);
    const svEl = byId("platCmpSaveBuff");
    if (svEl) {
      svEl.textContent = `${svOut >= 0 ? "+" : ""}${money(svOut)}`;
      svEl.className = svOut > 0 ? "is-up" : svOut < 0 ? "is-down" : "";
    }
    if (byId("platCmpSaveSub")) byId("platCmpSaveSub").textContent = `场内口径省 ${svIn >= 0 ? "+" : ""}${money(svIn)} · T+7 提示`;
    if (byId("platCmpSub")) byId("platCmpSub").textContent = `${itemName(itemId)} · ${cmp.note || ""}`;

    body.innerHTML = (cmp.platforms || []).map((p) => {
      const tags = [
        p.is_best_buy ? `<span class="plat-badge plat-badge-buy">最优买</span>` : "",
        p.is_best_sell_in ? `<span class="plat-badge plat-badge-sell">卖出最优</span>` : "",
        p.is_best_sell_out ? `<span class="plat-badge plat-badge-out">提现最优</span>` : "",
        !p.cashable ? `<span class="card-sub">不可提现</span>` : "",
      ].filter(Boolean).join("");
      return `<tr>
        <td><strong>${escapeHtml(p.label)}</strong></td>
        <td class="is-num">${money(p.sell_price)}</td>
        <td class="is-num">${p.sell_count}</td>
        <td class="is-num">${percent(p.sell_fee_rate, 2)}</td>
        <td class="is-num">${money(p.in_platform_net_sell)}</td>
        <td class="is-num">${p.cashable ? percent(p.withdraw_fee_rate, 2) : "--"}</td>
        <td class="is-num"><strong>${p.cashable ? money(p.cash_out_net_sell) : "--"}</strong></td>
        <td>${tags || `<span class="card-sub">${escapeHtml(p.note || "")}</span>`}</td>
      </tr>`;
    }).join("");
  } catch (_) {}
}

let _arbLatest = null;

async function loadArbitrageBoard() {
  const body = byId("arbBody");
  if (!body) return;
  try {
    const q = new URLSearchParams({ limit: "12" });
    const res = await fetchJson(`/api/market/arbitrage?${q.toString()}`);
    const a = res?.arbitrage;
    if (!a) return;
    _arbLatest = a;
    if (byId("arbRouteCount")) byId("arbRouteCount").textContent = `${a.route_count} 条`;
    if (byId("arbRouteCountSub")) {
      byId("arbRouteCountSub").textContent = `${a.items_with_positive}/${a.items_with_quotes} 个有报价标的出现正利润路线`;
    }
    if (byId("arbMaxProfit")) byId("arbMaxProfit").textContent = money(a.max_profit);
    if (byId("arbMaxProfitSub")) byId("arbMaxProfitSub").textContent = `最高利润率 ${percent(a.max_roi, 2)}`;
    if (byId("arbMedianRoi")) byId("arbMedianRoi").textContent = percent(a.median_roi, 2);
    if (byId("arbMedianRoiSub")) byId("arbMedianRoiSub").textContent = `中位利润额 ${money(a.median_profit)}`;
    const lc = a.liquidity_counts || {};
    if (byId("arbLiqDist")) byId("arbLiqDist").textContent = `高 ${lc["高"] || 0} · 中 ${lc["中"] || 0} · 低 ${lc["低"] || 0}`;
    if (byId("arbLiqDistSub")) {
      byId("arbLiqDistSub").textContent = `买入费默认 0 · 已扣卖出费 · T+7 锁定 ${(a.filters && a.filters.lock_days) || 7} 天`;
    }
    if (byId("arbFoot")) byId("arbFoot").textContent = a.note || "";
    const routes = a.routes || [];
    if (!routes.length) {
      body.innerHTML = `<tr><td colspan="11" class="table-empty">当前缓存报价下没有扣费后仍为正利润的路线（可先刷新比价或稍后等后台同步）</td></tr>`;
      return;
    }
    body.innerHTML = routes.map((r) => {
      const risk = r.t7_risk || {};
      const hasRisk = risk.available !== false && risk.samples;
      const riskText = hasRisk
        ? `${risk.verdict} · 破位 ${risk.breach_days}/${risk.samples} 天 · 最差 ${percent(risk.max_drop, 1)}`
        : "--";
      const riskCls = risk.verdict === "安全" ? "is-up" : risk.verdict === "高危" ? "is-down" : "";
      const liq = r.liquidity || {};
      const age = r.quote_age_minutes == null ? "--" : `${Math.round(r.quote_age_minutes)} 分钟前`;
      // 保本跌幅：卖出价在 T+7 保护期内可下跌而不亏损的幅度；越小越脆弱
      return `<tr>
        <td><span class="clickable-item" data-arb-item="${escapeHtml(r.item_id)}" title="${escapeHtml(r.item_id)}">${escapeHtml(itemName(r.item_id))}</span></td>
        <td>${escapeHtml(r.buy_label || r.buy_platform)}</td>
        <td class="is-num">${money(r.buy_price)}</td>
        <td>${escapeHtml(r.sell_label || r.sell_platform)}</td>
        <td class="is-num">${money(r.sell_price)}</td>
        <td class="is-num is-up">+${money(r.profit)}</td>
        <td class="is-num is-up">+${percent(r.roi, 2)}</td>
        <td class="is-num" title="保本卖价 ${money(r.breakeven_sell_price)}">${percent(r.breakeven_drop, 2)}</td>
        <td class="${riskCls}" title="${escapeHtml(hasRisk ? `历史破位比例 ${percent(risk.breach_ratio, 1)} · 中位 7 日跌幅 ${percent(risk.median_drop, 1)} · 90 分位 ${percent(risk.p90_drop, 1)}` : "")}">${escapeHtml(riskText)}</td>
        <td title="${escapeHtml((liq.reasons || []).join("；"))}">${escapeHtml(r.liquidity_grade || "")} <span class="card-sub">${liq.score != null ? liq.score : ""}</span></td>
        <td class="is-num">${escapeHtml(age)}</td>
      </tr>`;
    }).join("");
    body.querySelectorAll("[data-arb-item]").forEach((el) => {
      el.addEventListener("click", () => jumpToItem(el.dataset.arbItem));
    });
  } catch (_) {}
}

function setSteamdtNotice(msg, ok = true) {
  const el = byId("steamdtKeyNotice");
  if (!el) return;
  if (!msg) {
    el.style.display = "none";
    return;
  }
  el.style.display = "block";
  el.className = `llm-form-notice ${ok ? "is-ok" : "is-err"}`;
  el.textContent = msg;
}

function renderSteamdtKeyStatus(st) {
  const bk = st?.backup || null;
  const pill = byId("steamdtKeyOpenBtn");
  if (pill) {
    pill.classList.remove("is-encrypted", "is-legacy", "is-missing");
    if (!st || (!st.configured && !bk?.configured)) {
      pill.textContent = "SteamDT 密钥 · 未配置";
      pill.classList.add("is-missing");
    } else if (st.encrypted) {
      const bkTag = bk?.configured ? "+备" : "";
      pill.textContent = st.source === "env" ? `SteamDT 密钥 · ENV${bkTag}` : `SteamDT 密钥 · 已加密${bkTag}`;
      pill.classList.add("is-encrypted");
    } else {
      const bkTag = bk?.configured ? "+备" : "";
      pill.textContent = `SteamDT 密钥 · 待加密${bkTag}`;
      pill.classList.add("is-legacy");
    }
  }
  if (byId("steamdtKeyStateText")) byId("steamdtKeyStateText").textContent = st?.source_label || "未配置";
  if (byId("steamdtKeyCipherText")) byId("steamdtKeyCipherText").textContent = st?.cipher || "--";
  if (byId("steamdtKeyMaskedText")) byId("steamdtKeyMaskedText").textContent = st?.masked || "（未保存）";
  if (byId("steamdtKeyFpText")) byId("steamdtKeyFpText").textContent = st?.fingerprint || "--";
  if (byId("steamdtBackupStateText")) byId("steamdtBackupStateText").textContent = bk?.source_label || "未配置备用密钥";
  if (byId("steamdtBackupMaskedText")) byId("steamdtBackupMaskedText").textContent = bk?.masked || "（未保存）";
  if (byId("steamdtBackupFpText")) byId("steamdtBackupFpText").textContent = bk?.fingerprint || "--";
  if (byId("steamdtLegacyWarn")) {
    byId("steamdtLegacyWarn").style.display = st?.source === "legacy_file" ? "block" : "none";
  }
  if (byId("steamdtKeyClearBtn")) {
    byId("steamdtKeyClearBtn").disabled = !st?.configured || st?.source === "env";
  }
  if (byId("steamdtBackupClearBtn")) {
    byId("steamdtBackupClearBtn").disabled = !bk?.configured || bk?.source === "env";
  }
}

async function loadSteamdtKeyStatus() {
  try {
    const data = await fetchJson("/api/steamdt/config");
    if (data?.steamdt) renderSteamdtKeyStatus(data.steamdt);
  } catch (_) {}
}

function initSteamdtKeyModal() {
  const modal = byId("steamdtKeyModal");
  if (!modal) return;
  byId("steamdtKeyOpenBtn")?.addEventListener("click", async () => {
    setSteamdtNotice("");
    if (byId("steamdtKeyInput")) byId("steamdtKeyInput").value = "";
    modal.classList.add("is-open");
    await loadSteamdtKeyStatus();
  });
  byId("closeSteamdtKeyModalBtn")?.addEventListener("click", () => {
    if (byId("steamdtKeyInput")) byId("steamdtKeyInput").value = "";
    modal.classList.remove("is-open");
  });
  modal.addEventListener("click", (e) => {
    if (e.target === modal) {
      if (byId("steamdtKeyInput")) byId("steamdtKeyInput").value = "";
      modal.classList.remove("is-open");
    }
  });
  byId("steamdtKeySaveBtn")?.addEventListener("click", async () => {
    const input = byId("steamdtKeyInput");
    const slot = byId("steamdtKeySlotSelect")?.value || "primary";
    const rawKey = (input?.value || "").trim();
    if (!rawKey) return setSteamdtNotice("请先粘贴 SteamDT OpenAPI 密钥", false);
    const { ok, data } = await postJson("/api/steamdt/config", { api_key: rawKey, slot });
    if (input) input.value = ""; // 立即清空输入框，不留在 DOM 内存中
    if (ok && data?.steamdt) {
      renderSteamdtKeyStatus(data.steamdt);
      const label = slot === "backup" ? "备用密钥" : "主密钥";
      const fp = slot === "backup" ? (data.steamdt.backup?.fingerprint || "--") : data.steamdt.fingerprint;
      setSteamdtNotice(`${label}已使用 AES-256-GCM 加密保存（不可还原查看），指纹 ${fp}。`, true);
      setStatus(`SteamDT ${label}已加密保存`);
    } else {
      setSteamdtNotice(`保存失败：${data?.error || "未知错误"}`, false);
    }
  });
  byId("steamdtKeyMigrateBtn")?.addEventListener("click", async () => {
    const { ok, data } = await postJson("/api/steamdt/config/migrate", {});
    if (ok && data?.steamdt) {
      renderSteamdtKeyStatus(data.steamdt);
      setSteamdtNotice(`已迁移至 ${data.steamdt.cipher} 加密保险箱并覆写销毁旧版明文文件。`, true);
      setStatus("SteamDT 旧明文已加密迁移");
    } else {
      setSteamdtNotice(`迁移失败：${data?.error || "未知错误"}`, false);
    }
  });
  byId("steamdtKeyTestBtn")?.addEventListener("click", async () => {
    setSteamdtNotice("正在通过加密密钥向 SteamDT 官方接口发起连通性测试...", true);
    const { ok, data } = await postJson("/api/steamdt/test", {});
    if (ok) {
      const msg = data.message
        || (data.platform_count != null
          ? `连接成功！密钥有效（返回 ${data.platform_count} 个平台实时报价${data.min_price != null ? `，最低 ¥${data.min_price}` : ""}）。`
          : `连接成功！CS2 大盘实时指数 ${data.index ?? "--"}（${data.diff_percent ?? "--"}%）。`);
      setSteamdtNotice(msg, true);
    } else {
      setSteamdtNotice(`连接失败：${data?.error || "请检查密钥是否有效"}`, false);
    }
  });
  byId("steamdtKeyClearBtn")?.addEventListener("click", async () => {
    if (!confirm("确认清除本地保存的主密钥？若已配置备用密钥，主密钥缺失时仍会自动回退备用。")) return;
    const { ok, data } = await postJson("/api/steamdt/config/delete", { slot: "primary" });
    if (ok && data?.steamdt) {
      renderSteamdtKeyStatus(data.steamdt);
      setSteamdtNotice("已覆写并清除本地主密钥文件。", true);
      setStatus("SteamDT 主密钥已清除");
    } else {
      setSteamdtNotice(`清除失败：${data?.error || "未知错误"}`, false);
    }
  });
  byId("steamdtBackupClearBtn")?.addEventListener("click", async () => {
    if (!confirm("确认清除本地保存的备用密钥？")) return;
    const { ok, data } = await postJson("/api/steamdt/config/delete", { slot: "backup" });
    if (ok && data?.steamdt) {
      renderSteamdtKeyStatus(data.steamdt);
      setSteamdtNotice("已覆写并清除本地备用密钥文件。", true);
      setStatus("SteamDT 备用密钥已清除");
    } else {
      setSteamdtNotice(`清除失败：${data?.error || "未知错误"}`, false);
    }
  });
}

async function init() {
  applyTheme(state.theme);
  updateLangButton();
  wireEvents();
  byId("platCmpRefreshBtn")?.addEventListener("click", () => {
    loadPlatformCompare(byId("itemSelect")?.value || "", 0, true);
  });
  byId("arbRefreshBtn")?.addEventListener("click", () => {
    loadArbitrageBoard();
  });
  byId("itemSelect")?.addEventListener("change", () => {
    loadPlatformCompare(byId("itemSelect")?.value || "", 0, false);
  });
  initSteamdtKeyModal();
  initRealDeskEvents();
  // 简洁导航「更多 ▾」与「系统 ▾」下拉开关
  const _bindPop = (btnId, menuId) => {
    const btn = byId(btnId);
    const menu = byId(menuId);
    if (!btn || !menu) return;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = menu.hidden;
      byId("navMoreMenu") && (byId("navMoreMenu").hidden = true);
      byId("sysPopover") && (byId("sysPopover").hidden = true);
      byId("aiMultiMenu") && (byId("aiMultiMenu").hidden = true);
      byId("navMoreBtn")?.setAttribute("aria-expanded", "false");
      byId("sysMenuBtn")?.setAttribute("aria-expanded", "false");
      byId("aiMultiBtn")?.setAttribute("aria-expanded", "false");
      menu.hidden = !willOpen;
      btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    });
  };
  _bindPop("navMoreBtn", "navMoreMenu");
  _bindPop("sysMenuBtn", "sysPopover");
  _bindPop("aiMultiBtn", "aiMultiMenu");
  byId("sysAiConfigBtn")?.addEventListener("click", () => {
    byId("sysPopover") && (byId("sysPopover").hidden = true);
    byId("sysMenuBtn")?.setAttribute("aria-expanded", "false");
    openLlmConfigModal();
  });
  byId("aiMultiManageBtn")?.addEventListener("click", () => {
    byId("aiMultiMenu") && (byId("aiMultiMenu").hidden = true);
    byId("aiMultiBtn")?.setAttribute("aria-expanded", "false");
    openLlmConfigModal();
  });
  byId("aiMultiSelectAllBtn")?.addEventListener("click", () => {
    const list = _llmConfigState.profiles || [];
    if (!list.length) return;
    const allSelected = state.selectedAiProfileIds.size === list.length;
    state.selectedAiProfileIds = new Set(allSelected ? [String((list.find((p) => p.is_active) || list[0]).id)] : list.map((p) => String(p.id)));
    renderAiMultiPicker();
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#aiMultiWrap")) {
      const m = byId("aiMultiMenu");
      if (m && !m.hidden) {
        m.hidden = true;
        byId("aiMultiBtn")?.setAttribute("aria-expanded", "false");
      }
    }
    if (!e.target.closest("#navMoreWrap")) {
      const m = byId("navMoreMenu");
      if (m && !m.hidden) {
        m.hidden = true;
        byId("navMoreBtn")?.setAttribute("aria-expanded", "false");
      }
    }
    if (!e.target.closest("#sysMenuWrap")) {
      const s = byId("sysPopover");
      if (s && !s.hidden) {
        s.hidden = true;
        byId("sysMenuBtn")?.setAttribute("aria-expanded", "false");
      }
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      byId("navMoreMenu") && (byId("navMoreMenu").hidden = true);
      byId("sysPopover") && (byId("sysPopover").hidden = true);
    }
  });
  document.querySelectorAll("[data-mover-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      _mktMoverTab = btn.dataset.moverTab || "gainers";
      document.querySelectorAll("[data-mover-tab]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderMarketOverview();
    });
  });
  document.querySelectorAll("[data-board-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      _mktBoardMode = btn.dataset.boardMode || "real";
      document.querySelectorAll("[data-board-mode]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderMarketOverview();
    });
  });
  document.querySelectorAll("[data-ov-switch]").forEach((btn) => {
    btn.addEventListener("click", () => switchOverviewSubtab(btn.dataset.ovSwitch));
  });
  document.querySelectorAll("[data-ap-switch]").forEach((btn) => {
    btn.addEventListener("click", () => switchAutopilotSubtab(btn.dataset.apSwitch));
  });
  byId("runForecastBtn")?.addEventListener("click", () => {
    activateView("overview");
    switchOverviewSubtab("item");
  });
  byId("apJumpWalletBtn")?.addEventListener("click", () => {
    switchAutopilotSubtab("settings");
  });
  initPriceChartInteractions();
  activateView(location.hash.replace(/^#/, "") || "overview", { syncHash: false });
  setStatus("连接中...");
  try {
    const [itemsPayload, modelsPayload, namesPayload] = await Promise.all([
      fetchJson("/api/items"),
      fetchJson("/api/models"),
      fetchJson("/api/items/names").catch(() => ({ names: {} })),
    ]);
    state.items = itemsPayload.items || [];
    state.models = modelsPayload.models || [];
    const fromItems = {};
    state.items.forEach((it) => {
      if (it.item_id && it.display_name) fromItems[it.item_id] = it.display_name;
    });
    registerZhNames(fromItems);
    registerZhNames(namesPayload.names || {});
    if (state.autopilotData) renderAutopilot(state.autopilotData, state.autopilotMode);
    renderItems();
    renderModelPicker();
    refreshRealPoolBadge();
    loadSystemVersion();
    loadSteamdtKeyStatus();
    loadMarketOverview(false);
    await runForecast();
    loadPlatformCompare(byId("itemSelect")?.value || "", 0, false);
    loadArbitrageBoard();
  } catch (err) {
    setStatus("连接失败");
    renderBanner("warningBox", "初始化失败", err.message || String(err));
  }
}

init();
