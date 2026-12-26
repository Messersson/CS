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
   Interactive Price Forecast Chart (Zoom / Pan / Shift-Y / Crosshair)
   =========================================================================== */

const chartState = {
  x0: 0,
  x1: 0,
  y0: null,
  y1: null,
  hoverIdx: null,
  drag: null,
  key: "",
};

const PAD = { top: 26, right: 20, bottom: 30, left: 66 };

function buildPriceSeries(payload) {
  const hist = (payload?.history || []).slice(-120);
  const models = payload?.models || [];
  const hDates = hist.map((r) => String(r.date).slice(0, 10));
  const hPrices = hist.map((r) => Number(r.price));
  const best = models[0];
  const fDates = (best?.forecast || []).map((p) => String(p.date).slice(0, 10));
  return {
    histLen: hPrices.length,
    totalLen: hPrices.length + fDates.length,
    dates: [...hDates, ...fDates],
    history: hPrices,
    models: models.slice(0, 5),
    best,
  };
}

function resetChartView(payload) {
  const s = buildPriceSeries(payload);
  chartState.x0 = Math.max(0, s.histLen - 75);
  chartState.x1 = Math.max(1, s.totalLen - 1);
  chartState.y0 = null;
  chartState.y1 = null;
  chartState.hoverIdx = null;
  const resetBtn = byId("chartReset");
  if (resetBtn) resetBtn.hidden = true;
}

function calcAutoY(s, x0, x1) {
  const lo = Math.max(0, Math.floor(x0));
  const hi = Math.min(s.totalLen - 1, Math.ceil(x1));
  const vals = [];
  for (let i = lo; i <= hi; i++) {
    if (i < s.histLen) vals.push(s.history[i]);
  }
  s.models.forEach((m, mi) => {
    (m.forecast || []).forEach((pt, idx) => {
      const gi = s.histLen + idx;
      if (gi >= lo && gi <= hi) {
        vals.push(Number(pt.price));
        if (mi === 0) {
          vals.push(Number(pt.lower), Number(pt.upper));
        }
      }
    });
  });
  const aiPts = state.aiForecast && state.aiForecast.item_id === state.data?.item_id && Number(state.aiForecast.horizon) === Number(state.data?.horizon)
    ? (state.aiForecast.forecast_curve || [])
    : [];
  aiPts.forEach((pt, idx) => {
    const gi = s.histLen + idx;
    if (gi >= lo && gi <= hi) vals.push(Number(pt.price));
  });
  if (!vals.length) return { min: 0, max: 100 };
  let mn = Math.min(...vals);
  let mx = Math.max(...vals);
  const pad = Math.max((mx - mn) * 0.08, mn * 0.01, 0.5);
  return { min: mn - pad, max: mx + pad };
}

function drawPriceChart(payload) {
  const canvas = byId("priceChart");
  if (!canvas || !payload?.history?.length) return;
  const s = buildPriceSeries(payload);
  const dataKey = `${payload.item_id}|${payload.horizon}|${s.totalLen}`;
  if (chartState.key !== dataKey) {
    chartState.key = dataKey;
    resetChartView(payload);
  }

  const theme = getThemeColors();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 960;
  const cssH = 420;
  if (cssW < 50) return;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const plotW = cssW - PAD.left - PAD.right;
  const plotH = cssH - PAD.top - PAD.bottom;
  const spanX = Math.max(chartState.x1 - chartState.x0, 1);
  const yRange =
    chartState.y0 !== null && chartState.y1 !== null
      ? { min: chartState.y0, max: chartState.y1 }
      : calcAutoY(s, chartState.x0, chartState.x1);
  const spanY = Math.max(yRange.max - yRange.min, 1e-6);

  const xAt = (i) => PAD.left + ((i - chartState.x0) / spanX) * plotW;
  const yAt = (v) => PAD.top + ((yRange.max - v) / spanY) * plotH;

  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, cssW, cssH);

  // Grid + Y axis
  ctx.strokeStyle = theme.grid;
  ctx.lineWidth = 1;
  ctx.fillStyle = theme.axis;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  for (let k = 0; k <= 5; k++) {
    const v = yRange.min + (spanY * k) / 5;
    const y = yAt(v);
    ctx.beginPath();
    ctx.moveTo(PAD.left, y);
    ctx.lineTo(PAD.left + plotW, y);
    ctx.stroke();
    ctx.fillText(`¥${compactNum(v)}`, PAD.left - 8, y + 4);
  }

  // Clip plot area
  ctx.save();
  ctx.beginPath();
  ctx.rect(PAD.left, PAD.top, plotW, plotH);
  ctx.clip();

  // Anchor divider line ("Today")
  const todayX = xAt(s.histLen - 1);
  if (todayX >= PAD.left && todayX <= PAD.left + plotW) {
    ctx.strokeStyle = "rgba(148,163,184,0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(todayX, PAD.top);
    ctx.lineTo(todayX, PAD.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(59,130,246,0.06)";
    ctx.fillRect(todayX, PAD.top, PAD.left + plotW - todayX, plotH);
  }

  // 90% conformal band of best model
  if (s.best?.forecast?.length) {
    const anchor = s.history[s.histLen - 1];
    ctx.fillStyle = "rgba(59, 130, 246, 0.16)";
    ctx.beginPath();
    ctx.moveTo(xAt(s.histLen - 1), yAt(anchor));
    s.best.forecast.forEach((pt, idx) => ctx.lineTo(xAt(s.histLen + idx), yAt(Number(pt.upper))));
    for (let idx = s.best.forecast.length - 1; idx >= 0; idx--) {
      ctx.lineTo(xAt(s.histLen + idx), yAt(Number(s.best.forecast[idx].lower)));
    }
    ctx.lineTo(xAt(s.histLen - 1), yAt(anchor));
    ctx.closePath();
    ctx.fill();
  }

  // History line with subtle area fill
  ctx.strokeStyle = theme.ink;
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = 0; i < s.histLen; i++) {
    const x = xAt(i);
    const y = yAt(s.history[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Previous 30m archived forecast ghost curves (oldest faint -> newest clearer)
  const hist30mOn = Boolean(byId("showHistory30mToggle")?.checked ?? true);
  const hist30mCurves = hist30mOn && Array.isArray(state.history30mCurves) ? state.history30mCurves : [];
  if (hist30mCurves.length) {
    const dateIdxMap = new Map(s.dates.map((ds, i) => [ds, i]));
    hist30mCurves.forEach((hc, ci) => {
      const pts = hc.points || [];
      if (!pts.length) return;
      const alpha = 0.22 + 0.45 * ((ci + 1) / hist30mCurves.length);
      ctx.strokeStyle = `rgba(250, 204, 21, ${alpha.toFixed(2)})`;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      let started = false;
      const anchorIdx = dateIdxMap.get(String(hc.as_of_date || "").slice(0, 10));
      if (anchorIdx !== undefined && Number(hc.last_price) > 0) {
        ctx.moveTo(xAt(anchorIdx), yAt(Number(hc.last_price)));
        started = true;
      }
      pts.forEach((pt) => {
        const gi = dateIdxMap.get(String(pt.date || "").slice(0, 10));
        if (gi !== undefined && Number(pt.price) > 0) {
          if (!started) {
            ctx.moveTo(xAt(gi), yAt(Number(pt.price)));
            started = true;
          } else {
            ctx.lineTo(xAt(gi), yAt(Number(pt.price)));
          }
        }
      });
      if (started) ctx.stroke();
      ctx.setLineDash([]);
    });
  }

  // Forecast curves (up to 5 models)
  const anchorP = s.history[s.histLen - 1];
  s.models.forEach((m, mi) => {
    const pts = m.forecast || [];
    if (!pts.length) return;
    ctx.strokeStyle = MODEL_COLORS[mi % MODEL_COLORS.length];
    ctx.lineWidth = mi === 0 ? 2.4 : 1.3;
    ctx.globalAlpha = mi === 0 ? 1.0 : 0.72;
    if (mi > 0) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(xAt(s.histLen - 1), yAt(anchorP));
    pts.forEach((pt, idx) => ctx.lineTo(xAt(s.histLen + idx), yAt(Number(pt.price))));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1.0;
  });

  // AI LLM Forecast overlay curve (pink dashed with step dots)
  const aiCurve = state.aiForecast && state.aiForecast.item_id === payload.item_id && Number(state.aiForecast.horizon) === Number(payload.horizon)
    ? (state.aiForecast.forecast_curve || [])
    : [];
  if (aiCurve.length) {
    ctx.strokeStyle = "#f472b6";
    ctx.lineWidth = 2.6;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(xAt(s.histLen - 1), yAt(anchorP));
    aiCurve.forEach((pt, idx) => ctx.lineTo(xAt(s.histLen + idx), yAt(Number(pt.price))));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#f472b6";
    aiCurve.forEach((pt, idx) => {
      const x = xAt(s.histLen + idx);
      const y = yAt(Number(pt.price));
      ctx.beginPath();
      ctx.arc(x, y, 2.8, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  // Crosshair
  if (chartState.hoverIdx !== null && chartState.hoverIdx >= 0 && chartState.hoverIdx < s.totalLen) {
    const hi = chartState.hoverIdx;
    const hx = xAt(hi);
    ctx.strokeStyle = "rgba(148,163,184,0.55)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, PAD.top);
    ctx.lineTo(hx, PAD.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    const val = hi < s.histLen ? s.history[hi] : Number(s.best?.forecast?.[hi - s.histLen]?.price);
    if (Number.isFinite(val)) {
      const hy = yAt(val);
      ctx.fillStyle = hi < s.histLen ? theme.ink : theme.brand;
      ctx.beginPath();
      ctx.arc(hx, hy, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();

  // X axis ticks
  ctx.fillStyle = theme.axis;
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.textAlign = "center";
  const tickCount = 6;
  for (let k = 0; k <= tickCount; k++) {
    const gi = Math.round(chartState.x0 + (spanX * k) / tickCount);
    if (gi >= 0 && gi < s.dates.length) {
      ctx.fillText(s.dates[gi].slice(5), xAt(gi), cssH - 9);
    }
  }

  // Legend + hover readout at top
  ctx.textAlign = "left";
  let lx = PAD.left + 8;
  ctx.fillStyle = theme.ink;
  ctx.fillText("— 真实价格", lx, 16);
  lx += 82;
  s.models.forEach((m, mi) => {
    ctx.fillStyle = MODEL_COLORS[mi % MODEL_COLORS.length];
    const tag = `${mi === 0 ? "★" : ""}${m.model_id}`;
    ctx.fillText(tag, lx, 16);
    lx += tag.length * 7 + 16;
  });
  if (aiCurve.length) {
    ctx.fillStyle = "#f472b6";
    ctx.fillText("◆ AI预测", lx, 16);
    lx += 68;
  }
  if (hist30mCurves.length) {
    ctx.fillStyle = "#facc15";
    ctx.fillText(`⋯ 历史30m(${hist30mCurves.length})`, lx, 16);
  }

  if (chartState.hoverIdx !== null && chartState.hoverIdx < s.totalLen) {
    const hi = chartState.hoverIdx;
    const dStr = s.dates[hi] || "";
    const aiPt = hi >= s.histLen ? aiCurve[hi - s.histLen] : null;
    const txt =
      hi < s.histLen
        ? `${dStr} 实盘 ${money(s.history[hi])}`
        : `${dStr} 预测 ${money(s.best?.forecast?.[hi - s.histLen]?.price)} [${money(s.best?.forecast?.[hi - s.histLen]?.lower)}~${money(s.best?.forecast?.[hi - s.histLen]?.upper)}]${aiPt ? ` · AI ${money(aiPt.price)}` : ""}`;
    ctx.textAlign = "right";
    ctx.fillStyle = theme.ink;
    ctx.fillText(txt, PAD.left + plotW, 16);
  }
}

function initPriceChartInteractions() {
  const canvas = byId("priceChart");
  if (!canvas) return;

  canvas.addEventListener("pointermove", (e) => {
    if (!state.data) return;
    const rect = canvas.getBoundingClientRect();
    const plotW = rect.width - PAD.left - PAD.right;
    const plotH = rect.height - PAD.top - PAD.bottom;
    const s = buildPriceSeries(state.data);
    if (chartState.drag) {
      const dx = ((e.clientX - chartState.drag.sx) / plotW) * (chartState.drag.x1 - chartState.drag.x0);
      const span = chartState.drag.x1 - chartState.drag.x0;
      let nx0 = chartState.drag.x0 - dx;
      nx0 = Math.max(0, Math.min(nx0, s.totalLen - 1 - span));
      chartState.x0 = nx0;
      chartState.x1 = nx0 + span;
      if (chartState.drag.y0 !== null && chartState.drag.y1 !== null) {
        const ySpan = chartState.drag.y1 - chartState.drag.y0;
        const dy = ((e.clientY - chartState.drag.sy) / plotH) * ySpan;
        chartState.y0 = chartState.drag.y0 + dy;
        chartState.y1 = chartState.drag.y1 + dy;
      }
      const btn = byId("chartReset");
      if (btn) btn.hidden = false;
      drawPriceChart(state.data);
      return;
    }
    const ratio = (e.clientX - rect.left - PAD.left) / plotW;
    if (ratio >= 0 && ratio <= 1) {
      chartState.hoverIdx = Math.round(chartState.x0 + ratio * (chartState.x1 - chartState.x0));
    } else {
      chartState.hoverIdx = null;
    }
    drawPriceChart(state.data);
  });

  canvas.addEventListener("pointerleave", () => {
    chartState.hoverIdx = null;
    if (state.data) drawPriceChart(state.data);
  });

  canvas.addEventListener("pointerdown", (e) => {
    if (!state.data || e.button !== 0) return;
    chartState.drag = {
      sx: e.clientX,
      sy: e.clientY,
      x0: chartState.x0,
      x1: chartState.x1,
      y0: chartState.y0,
      y1: chartState.y1,
    };
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add("is-dragging");
  });

  const stopDrag = (e) => {
    if (!chartState.drag) return;
    chartState.drag = null;
    canvas.classList.remove("is-dragging");
    if (canvas.hasPointerCapture?.(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
  };
  canvas.addEventListener("pointerup", stopDrag);
  canvas.addEventListener("pointercancel", stopDrag);

  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!state.data) return;
      const rect = canvas.getBoundingClientRect();
      const s = buildPriceSeries(state.data);
      const plotW = rect.width - PAD.left - PAD.right;
      const plotH = rect.height - PAD.top - PAD.bottom;
      const factor = Math.min(Math.max(Math.exp(e.deltaY * 0.0018), 0.8), 1.25);

      if (e.shiftKey) {
        e.preventDefault();
        const yr = chartState.y0 !== null ? { min: chartState.y0, max: chartState.y1 } : calcAutoY(s, chartState.x0, chartState.x1);
        const ry = Math.min(1, Math.max(0, (e.clientY - rect.top - PAD.top) / plotH));
        const anchor = yr.max - ry * (yr.max - yr.min);
        const nextSpan = Math.max((yr.max - yr.min) * factor, (yr.max - yr.min) * 0.1);
        chartState.y1 = anchor + ry * nextSpan;
        chartState.y0 = chartState.y1 - nextSpan;
      } else {
        const span = chartState.x1 - chartState.x0;
        const nextSpan = Math.min(Math.max(span * factor, 10), s.totalLen - 1);
        if (Math.abs(nextSpan - span) < 0.05) return;
        e.preventDefault();
        const rx = Math.min(1, Math.max(0, (e.clientX - rect.left - PAD.left) / plotW));
        const anchor = chartState.x0 + rx * span;
        let nx0 = anchor - rx * nextSpan;
        nx0 = Math.max(0, Math.min(nx0, s.totalLen - 1 - nextSpan));
        chartState.x0 = nx0;
        chartState.x1 = nx0 + nextSpan;
      }
      const btn = byId("chartReset");
      if (btn) btn.hidden = false;
      drawPriceChart(state.data);
    },
    { passive: false },
  );

  const doReset = () => {
    if (!state.data) return;
    resetChartView(state.data);
    drawPriceChart(state.data);
  };
  canvas.addEventListener("dblclick", doReset);
  byId("chartReset")?.addEventListener("click", doReset);
}

/* ===========================================================================
   Generic Line Chart Helper (Equity & Tracker)
   =========================================================================== */

function drawVolumeChart(payload) {
  const canvas = byId("volumeChart");
  if (!canvas || !payload?.history?.length) return;
  const rows = payload.history.slice(-30);
  const theme = getThemeColors();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 600;
  const cssH = 210;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, cssW, cssH);

  const maxV = Math.max(...rows.map((r) => Number(r.volume) || 0), 1);
  const bw = (cssW - 32) / Math.max(rows.length, 1);
  rows.forEach((r, i) => {
    const v = Number(r.volume) || 0;
    const h = (v / maxV) * (cssH - 36);
    ctx.fillStyle = Number(r.return_1d) >= 0 ? theme.up : theme.down;
    ctx.fillRect(16 + i * bw + 1, cssH - 20 - h, Math.max(2, bw - 2), h);
  });
  ctx.fillStyle = theme.axis;
  ctx.font = "10px 'JetBrains Mono', monospace";
  ctx.fillText(rows[0]?.date?.slice(5) || "", 16, cssH - 6);
  ctx.textAlign = "right";
  ctx.fillText(rows[rows.length - 1]?.date?.slice(5) || "", cssW - 16, cssH - 6);
}

function drawEquityChart(result) {
  const canvas = byId("equityChart");
  if (!canvas || !result?.equity_curve?.length) return;
  const theme = getThemeColors();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 960;
  const cssH = 290;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const curve = result.equity_curve;
  const pad = { top: 24, right: 24, bottom: 28, left: 66 };
  const plotW = cssW - pad.left - pad.right;
  const plotH = cssH - pad.top - pad.bottom;
  const vals = curve.flatMap((p) => [Number(p.equity), Number(p.benchmark_equity)]);
  let minV = Math.min(...vals);
  let maxV = Math.max(...vals);
  const mg = Math.max((maxV - minV) * 0.08, 100);
  minV -= mg; maxV += mg;
  const xAt = (i) => pad.left + (i / Math.max(curve.length - 1, 1)) * plotW;
  const yAt = (v) => pad.top + ((maxV - v) / Math.max(maxV - minV, 1)) * plotH;

  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, cssW, cssH);
  ctx.strokeStyle = theme.grid;
  ctx.fillStyle = theme.axis;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  for (let s = 0; s <= 4; s++) {
    const v = minV + ((maxV - minV) * s) / 4;
    const y = yAt(v);
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + plotW, y); ctx.stroke();
    ctx.fillText(`¥${compactNum(v)}`, pad.left - 8, y + 4);
  }
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = theme.axis;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  curve.forEach((p, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(p.benchmark_equity)) : ctx.lineTo(xAt(i), yAt(p.benchmark_equity))));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = theme.brand;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  curve.forEach((p, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(p.equity)) : ctx.lineTo(xAt(i), yAt(p.equity))));
  ctx.stroke();
  ctx.textAlign = "left";
  ctx.fillStyle = theme.brand; ctx.fillText("— 策略净值", pad.left + 8, 16);
  ctx.fillStyle = theme.axis; ctx.fillText("-- 买入持有基准(扣成本)", pad.left + 90, 16);
  const eqMid = Math.floor(curve.length / 2);
  const eqLast = curve.length - 1;
  if (curve[0]) { ctx.textAlign = "left"; ctx.fillText(curve[0].date, pad.left, cssH - 8); }
  if (curve[eqMid] && eqMid !== 0 && eqMid !== eqLast) { ctx.textAlign = "center"; ctx.fillText(curve[eqMid].date, xAt(eqMid), cssH - 8); }
  if (curve[eqLast] && eqLast !== 0) { ctx.textAlign = "right"; ctx.fillText(curve[eqLast].date, pad.left + plotW, cssH - 8); }
}

function drawTrackerChart(comp) {
  const canvas = byId("trackerChart");
  if (!canvas || !comp?.curve?.length) return;
  const theme = getThemeColors();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 960;
  const cssH = 290;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const pts = [
    { date: comp.as_of_date, predicted: comp.anchor_price, actual: comp.anchor_price, lower: comp.anchor_price, upper: comp.anchor_price },
    ...comp.curve,
  ];
  const pad = { top: 24, right: 24, bottom: 28, left: 66 };
  const plotW = cssW - pad.left - pad.right;
  const plotH = cssH - pad.top - pad.bottom;
  const vals = pts.flatMap((p) => [Number(p.predicted), Number(p.actual), Number(p.lower), Number(p.upper)]);
  let minV = Math.min(...vals), maxV = Math.max(...vals);
  const mg = Math.max((maxV - minV) * 0.08, 1);
  minV -= mg; maxV += mg;
  const xAt = (i) => pad.left + (i / Math.max(pts.length - 1, 1)) * plotW;
  const yAt = (v) => pad.top + ((maxV - v) / Math.max(maxV - minV, 1e-6)) * plotH;

  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, cssW, cssH);
  ctx.strokeStyle = theme.grid;
  ctx.fillStyle = theme.axis;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  for (let s = 0; s <= 4; s++) {
    const v = minV + ((maxV - minV) * s) / 4;
    const y = yAt(v);
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + plotW, y); ctx.stroke();
    ctx.fillText(`¥${compactNum(v)}`, pad.left - 8, y + 4);
  }
  ctx.fillStyle = "rgba(59,130,246,0.16)";
  ctx.beginPath();
  pts.forEach((p, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(p.upper)) : ctx.lineTo(xAt(i), yAt(p.upper))));
  for (let i = pts.length - 1; i >= 0; i--) ctx.lineTo(xAt(i), yAt(pts[i].lower));
  ctx.closePath(); ctx.fill();

  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = theme.brand; ctx.lineWidth = 2.0;
  ctx.beginPath();
  pts.forEach((p, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(p.predicted)) : ctx.lineTo(xAt(i), yAt(p.predicted))));
  ctx.stroke(); ctx.setLineDash([]);

  ctx.strokeStyle = theme.up; ctx.lineWidth = 2.3;
  ctx.beginPath();
  pts.forEach((p, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(p.actual)) : ctx.lineTo(xAt(i), yAt(p.actual))));
  ctx.stroke();

  ctx.textAlign = "left";
  ctx.fillStyle = theme.up; ctx.fillText("— 真实价格", pad.left + 8, 16);
  ctx.fillStyle = theme.brand; ctx.fillText("-- 预测曲线(含90%带)", pad.left + 84, 16);
  ctx.fillStyle = theme.axis;
  ctx.fillText(`${itemName(comp.item_id)} · ${comp.model_id} · 误差 ${percent(comp.summary?.mape)}`, pad.left + 225, 16);
  const trMid = Math.floor(pts.length / 2);
  const trLast = pts.length - 1;
  if (pts[0]) { ctx.textAlign = "left"; ctx.fillText(pts[0].date, pad.left, cssH - 8); }
  if (pts[trMid] && trMid !== 0 && trMid !== trLast) { ctx.textAlign = "center"; ctx.fillText(pts[trMid].date, xAt(trMid), cssH - 8); }
  if (pts[trLast] && trLast !== 0) { ctx.textAlign = "right"; ctx.fillText(pts[trLast].date, pad.left + plotW, cssH - 8); }
}

function scheduleRedrawAll() {
  requestAnimationFrame(() => {
    if (state.data && state.view === "overview") drawPriceChart(state.data);
    if (state.data && state.view === "models") drawVolumeChart(state.data);
    if (state.backtestData && state.view === "backtest") drawEquityChart(state.backtestData);
    if (state.autopilotData && state.view === "autopilot") {
      drawAutopilotEquityChart(state.autopilotData);
      drawAutopilotDdChart(state.autopilotData);
    }
    if (state.trackerComparisons.length && state.view === "tracker") {
      const idx = Number(byId("trackerCompareSelect")?.value || 0);
      drawTrackerChart(state.trackerComparisons[idx] || state.trackerComparisons[0]);
    }
  });
}

/* ===========================================================================
   Render Forecast Payload Across Overview / Flow / Models
   =========================================================================== */

function renderAiPredictCard(af) {
  const card = byId("aiPredictCard");
  if (!card) return;
  if (!af || af.item_id !== state.data?.item_id || Number(af.horizon) !== Number(state.data?.horizon)) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  const actMap = { BUY: "建议买入", HOLD: "观望等待", SELL: "谨慎回避/减仓" };
  const who = [af.label || af.provider_name, af.model].filter(Boolean).join(" / ");
  byId("aiRepTitle").textContent = `✦ ${itemName(af.item_id)} · AI ${af.horizon}日走势研判`;
  byId("aiRepSub").textContent = `${who || "AI 大模型"} · ${af.summary || ""}`;
  byId("aiRepAttitude").textContent = `主力：${af.smart_money_attitude || "中性观望"}`;
  const actEl = byId("aiRepAction");
  if (actEl) {
    actEl.textContent = actMap[af.action] || af.action || "--";
    actEl.className = af.action === "BUY" ? "is-up" : af.action === "SELL" ? "is-down" : "";
  }
  byId("aiRepTarget").textContent = `${money(af.target_price)} (${signedPercent(af.expected_return)})`;
  const netEl = byId("aiRepNet");
  if (netEl) {
    netEl.textContent = `${signedPercent(af.net_return_sell_fee_only)}（${String(af.platform || "BUFF").toUpperCase()}）`;
    netEl.className = Number(af.net_return_sell_fee_only) >= 0 ? "is-up" : "is-down";
  }
  byId("aiRepEntry").textContent = af.entry_low && af.entry_high ? `${money(af.entry_low)} ~ ${money(af.entry_high)}` : "--";
  byId("aiRepTpSl").textContent = `${af.take_profit ? money(af.take_profit) : "--"} / ${af.stop_loss ? money(af.stop_loss) : "--"}`;
  byId("aiRepPos").textContent = `${af.position_fraction != null ? percent(af.position_fraction, 0) : "--"} · ${af.confidence != null ? percent(af.confidence, 0) : "--"}`;
  byId("aiRepTrend").textContent = af.trend_analysis || af.thesis || "--";
  byId("aiRepMoney").textContent = af.smart_money_analysis || "--";
  byId("aiRepAdvice").textContent = af.buy_advice || af.summary || "--";
  const bullets = [
    ...(af.key_drivers || []).map((t) => `驱动：${t}`),
    ...(af.risk_flags || []).map((t) => `风险：${t}`),
    ...(af.invalidation_conditions || []).map((t) => `失效条件：${t}`),
  ];
  byId("aiRepBullets").innerHTML = bullets.map((t) => `<li>${escapeHtml(t)}</li>`).join("");
}

async function runOverviewAiPredict() {
  const item = byId("itemSelect")?.value;
  if (!item || !state.data) return;
  const btn = byId("aiPredictBtn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "✦ AI 推演中...";
  }
  setStatus("正在调用 AI 生成预测曲线与主力分析...");
  try {
    const horizon = byId("horizonSelect")?.value || "14";
    const platform = byId("platformSelect")?.value || "buff";
    const params = new URLSearchParams({
      item,
      horizon,
      platform,
      models: [...state.selectedModelIds].join(","),
      live: byId("liveToggle")?.checked ? "1" : "0",
    });
    const d = await fetchJson(`/api/gpt-forecast?${params.toString()}`);
    const rv = d.gpt_forecast || {};
    state.aiForecast = {
      ...rv,
      item_id: item,
      horizon: Number(horizon),
    };
    drawPriceChart(state.data);
    renderAiPredictCard(state.aiForecast);
    setStatus(`AI 预测已完成 · ${rv.model || ""}`);
  } catch (err) {
    const msg = String(err.message || err);
    setStatus("AI 预测暂不可用");
    if (msg.includes("尚未配置 AI") || msg.includes("配置 AI 模型")) {
      openLlmConfigModal();
    } else {
      renderBanner("warningBox", "AI 预测调用失败", msg);
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "✦ AI 预测";
    }
  }
}

async function loadHistory30mForCurrent() {
  const item = state.data?.item_id;
  const horizon = state.data?.horizon;
  if (!item) return;
  try {
    const res = await fetchJson(`/api/tracker/history-30m?item=${encodeURIComponent(item)}&limit=8&horizon=${encodeURIComponent(horizon || "")}`);
    state.history30mCurves = res.curves || [];
    const cntEl = byId("history30mCount");
    if (cntEl) cntEl.textContent = state.history30mCurves.length ? ` (${state.history30mCurves.length})` : "";
    if (state.data && state.view === "overview") drawPriceChart(state.data);
  } catch (_) {}
}

function renderForecast(payload) {
  state.data = payload;
  if (state.aiForecast && (state.aiForecast.item_id !== payload.item_id || Number(state.aiForecast.horizon) !== Number(payload.horizon))) {
    state.aiForecast = null;
  }
  renderAiPredictCard(state.aiForecast);
  loadHistory30mForCurrent();
  const best = payload.models?.[0];
  if (!best) return;
  const plan = best.trade_plan || payload.trade_plan || {};
  const layout = payload.main_force_layout || {};
  const lMetrics = layout.metrics || {};
  const risk = payload.risk_report || {};
  const cm = payload.cost_model || {};
  const ds = payload.direction_signal || {};
  const prov = payload.data_provenance || {};

  // Ticker strip badges
  const dsPill = byId("dataSourcePill");
  if (dsPill) {
    const isSynth = prov.is_synthetic;
    dsPill.textContent = isSynth
      ? "合成样例数据（勿用于实盘）"
      : `${payload.data_source} · ${payload.as_of_price_date}`;
    dsPill.className = `pill ${isSynth ? "pill-warn" : "pill-live"}`;
  }
  byId("costPill").textContent = (Number(cm.side_slippage || 0) === 0 && Number(cm.withdraw_fee_rate || 0) === 0)
    ? `买0%/卖${percent(cm.fee_rate ?? cm.round_trip_rate, 2)} · T+${cm.trade_lock_days ?? 7}`
    : `往返 ${percent(cm.round_trip_rate)} · T+${cm.trade_lock_days ?? 7}`;
  byId("optVersionPill").textContent = payload.optimization_version
    ? `闭环校准 v${payload.optimization_version}`
    : "闭环校准待启用";

  // KPI 1: Direction Stack
  const dirProb = byId("kpiDirProb");
  const dirTile = byId("kpiDirTile");
  const dirMap = { UP: "看涨 UP", DOWN: "看跌 DOWN", ABSTAIN: "低把握观望" };
  if (ds.available) {
    dirProb.textContent = `${percent(ds.p_up, 1)}`;
    byId("kpiDirTier").textContent = `${dirMap[ds.direction] || ds.direction} · ${ds.confidence_tier}`;
    byId("kpiDirCall").textContent = (ds.drivers || []).join(" · ");
    dirTile.className = `kpi-tile ${ds.direction === "UP" ? "tone-up" : ds.direction === "DOWN" ? "tone-down" : "tone-warn"}`;
  } else {
    dirProb.textContent = "--";
    byId("kpiDirTier").textContent = "未启用";
    byId("kpiDirCall").textContent = "切换到真实 SteamDT 数据后启用方向堆叠";
    dirTile.className = "kpi-tile";
  }

  // KPI 2: Expected Return
  const gross = Number(plan.expected_return ?? best.signal?.expected_return ?? 0);
  const net = Number(plan.net_expected_return ?? best.signal?.net_expected_return ?? 0);
  byId("kpiBestModel").textContent = best.model_id;
  const erEl = byId("kpiExpectedReturn");
  erEl.textContent = signedPercent(gross);
  erEl.className = `kpi-value ${gross > 0 ? "is-up" : gross < 0 ? "is-down" : ""}`;
  byId("kpiNetReturnFoot").textContent = `扣成本净收益 ${signedPercent(net)} · 保本线 ${percent(cm.breakeven_0d ?? cm.round_trip_rate)}`;

  // KPI 3: Price -> Target
  const tgt = plan.target_price ?? targetPriceOf(best);
  byId("kpiPriceNow").textContent = money(payload.last_price);
  byId("kpiPriceTarget").textContent = money(tgt);
  byId("kpiTpSl").textContent = `止盈 ${money(plan.take_profit)} · 止损 ${money(plan.stop_loss)}`;

  // KPI 4: Risk & Position
  const regMap = { LOW: "低波", NORMAL: "正常", ELEVATED: "偏高", CRISIS: "极端" };
  byId("kpiRegime").textContent = regMap[risk.regime?.regime] || "--";
  byId("kpiRiskPosition").textContent = `仓位 ${positionPct(risk.regime_adjusted_position ?? plan.position_fraction)}`;
  byId("kpiVarFoot").textContent = risk.tail_risk
    ? `95% VaR ${percent(risk.tail_risk.var_95, 1)} / CVaR ${percent(risk.tail_risk.cvar_95, 1)} · 凯利 ${positionPct(risk.fractional_kelly_position)}`
    : "--";

  // Warnings
  renderBanner("warningBox", "风控与统计提示", payload.warnings || []);

  // Thesis Panel
  byId("chartTitle").textContent = `${itemName(payload.item_id)} · ${payload.horizon}日预测`;
  byId("chartSubtitle").textContent = `最佳模型：${best.name} · 区间倍数 k=${fixed(best.interval_k, 2)} (${best.interval_method || "--"})`;
  const sig = plan.action || best.signal?.action || "HOLD";
  const sigEl = byId("tradeSignal");
  sigEl.textContent = sig;
  sigEl.className = `signal-pill ${sig}`;
  byId("planStatusPill").textContent = `${planStatusLabel(plan.status)} · ${riskLabel(plan.risk_level)}`;
  byId("layoutSummary").textContent = `${layout.phase || "--"} · 置信 ${Math.round((layout.confidence || 0) * 100)}%`;
  byId("decisionText").textContent =
    (plan.blockers || []).length
      ? `阻断原因：${plan.blockers[0]}`
      : layout.summary || "当前处于风控观察区间。";

  const baseM = Number(best.metrics?.baseline_mape) || 0;
  const modM = Number(best.metrics?.mape) || 0;
  const edge = baseM > 0 ? (baseM - modM) / baseM : 0;
  const tStat = Number(best.metrics?.edge_t_stat) || 0;
  const edgeEl = byId("statEdge");
  edgeEl.textContent = `${signedPercent(edge)} (t=${fixed(tStat, 2)})`;
  edgeEl.className = edge > 0 && tStat > 2 ? "sig-good" : "sig-weak";
  const qVal = best.metrics?.fdr_q_value;
  const fdrEl = byId("statFdr");
  fdrEl.textContent = qVal === undefined ? "--" : fixed(qVal, 3);
  fdrEl.className = qVal !== undefined && qVal <= 0.1 ? "sig-good" : "sig-weak";
  byId("statIntervalK").textContent = fixed(best.interval_k, 2);
  byId("statDirAcc").textContent = percent(best.metrics?.directional_accuracy, 1);
  byId("statMapeRmse").textContent = `${percent(modM, 2)} / ${fixed(best.metrics?.rmse, 1)}`;
  byId("statPhase").textContent = layout.phase || "--";

  // Ranking list
  const rankHost = byId("rankingList");
  rankHost.innerHTML = "";
  payload.models.slice(0, 6).forEach((m, idx) => {
    const r = m.signal?.expected_return ?? 0;
    const item = document.createElement("div");
    item.className = "rank-item";
    item.innerHTML = `
      <span class="rank-num">${idx + 1}</span>
      <span class="rank-name"><b>${escapeHtml(m.model_id)}</b><small>MAPE ${percent(m.metrics?.mape)} · t=${fixed(m.metrics?.edge_t_stat, 2)} · 方向 ${percent(m.metrics?.directional_accuracy, 1)}</small></span>
      <span class="rank-val"><strong class="${r >= 0 ? "is-up" : "is-down"}">${signedPercent(r)}</strong><small>${planStatusLabel(m.trade_plan?.status)}</small></span>
    `;
    rankHost.appendChild(item);
  });

  // Flow / Wyckoff panel
  byId("detectionModeBadge").textContent =
    lMetrics.detection_mode === "wyckoff_curve"
      ? "纯曲线威科夫模式（CLV · 影线 · 收敛 · 24h TWAP）"
      : "供需 + 量价联合模式";
  byId("layoutSourcePill").textContent = layout.source === "learned" ? "学习式模型" : "规则/威科夫";
  byId("flStrength").textContent = `${Math.round((layout.strength || 0) * 100)}`;
  byId("flClv").textContent = lMetrics.clv_7d !== undefined ? percent(lMetrics.clv_7d, 1) : "--";
  byId("flWick").textContent = lMetrics.wick_balance_7d !== undefined ? signedPercent(lMetrics.wick_balance_7d, 2) : "--";
  byId("flSqueeze").textContent = lMetrics.range_squeeze !== undefined ? `${fixed(lMetrics.range_squeeze, 2)}×` : "--";
  byId("flTwap").textContent = lMetrics.twap_support_7d !== undefined ? signedPercent(lMetrics.twap_support_7d, 2) : "--";
  byId("flDipRec").textContent = lMetrics.dip_recovery_7d !== undefined ? percent(lMetrics.dip_recovery_7d, 0) : "--";

  const probsHost = byId("phaseProbabilities");
  probsHost.innerHTML = "";
  const pNames = { absorb: "吸筹", markup: "拉升", distribute: "派发", markdown: "砸盘", quiet: "观望" };
  if (layout.probabilities) {
    Object.entries(layout.probabilities).forEach(([k, v]) => {
      const row = document.createElement("div");
      row.className = "prob-bar-row";
      row.innerHTML = `<span>${pNames[k] || k}</span><div class="prob-bar-track"><i style="width:${Math.round(Number(v) * 100)}%"></i></div><b class="mono">${percent(v, 0)}</b>`;
      probsHost.appendChild(row);
    });
  }

  const evHost = byId("layoutEvidence");
  evHost.innerHTML = "";
  [...(layout.evidence || []), ...(layout.risk_flags || [])].slice(0, 8).forEach((txt) => {
    const li = document.createElement("li");
    li.textContent = txt;
    evHost.appendChild(li);
  });

  // Pressure & Quotes
  byId("platformLow").textContent = money(lMetrics.platform_low);
  byId("platformHigh").textContent = money(lMetrics.platform_high);
  byId("platformSpread").textContent = percent(lMetrics.platform_spread);
  byId("bidSellRatio").textContent = fixed(lMetrics.bid_sell_ratio, 3);
  const quotes = payload.steamdt_snapshot?.quotes || [];
  byId("quoteCount").textContent = quotes.length ? `${quotes.length} 个平台实时盘口` : "当前无实时盘口";
  const qHost = byId("quoteList");
  qHost.innerHTML = quotes.length
    ? quotes
        .map(
          (q) => `
      <div class="quote-card">
        <b>${escapeHtml(q.platform_name || q.platform)}</b>
        <strong>${money(q.price)}</strong>
        <small>求购 ${money(q.bidding_price)} · 在售 ${q.sell_count ?? "--"}</small>
      </div>`,
        )
        .join("")
    : `<div class="empty-box" style="grid-column:1/-1">未获取到跨平台快照（离线或接口限流）</div>`;

  // Models tab
  const hist = payload.history || [];
  const lastH = hist[hist.length - 1] || {};
  byId("histChange30").textContent = signedPercent(lastH.momentum_30);
  byId("histVolatility").textContent = percent(lastH.volatility_14);
  byId("histVolumeRatio").textContent = `${fixed(lMetrics.volume_expansion_7d_60d, 2)}×`;
  byId("histLiquidity").textContent = fixed(lastH.liquidity_score, 4);

  const mcHost = byId("modelCards");
  mcHost.innerHTML = payload.models
    .map((m) => {
      const gr = Number(m.signal?.expected_return || 0);
      return `
      <div class="model-tile">
        <small>${escapeHtml(m.category)} · ${escapeHtml(m.model_id)}</small>
        <b style="font-size:12.5px">${escapeHtml(m.name)}</b>
        <strong class="${gr >= 0 ? "is-up" : "is-down"}">${signedPercent(gr)}</strong>
        <small>目标 ${money(targetPriceOf(m))} · 净 ${signedPercent(m.signal?.net_expected_return)} · MAPE ${percent(m.metrics?.mape)}</small>
      </div>`;
    })
    .join("");

  const pRows = byId("planRows");
  pRows.innerHTML = payload.models
    .map((m) => {
      const tp = m.trade_plan || {};
      const gr = Number(tp.expected_return ?? m.signal?.expected_return ?? 0);
      const nr = Number(tp.net_expected_return ?? m.signal?.net_expected_return ?? 0);
      return `
      <tr>
        <td><b>${escapeHtml(m.model_id)}</b></td>
        <td><span class="pill ${tp.action === "BUY" ? "pill-up" : tp.action === "SELL" ? "pill-live" : ""}">${escapeHtml(tp.action || "HOLD")}</span></td>
        <td>${planStatusLabel(tp.status)}</td>
        <td>${escapeHtml(m.layout?.phase || "--")}</td>
        <td class="is-num">${money(tp.target_price)}</td>
        <td class="is-num ${gr >= 0 ? "is-up" : "is-down"}">${signedPercent(gr)}</td>
        <td class="is-num ${nr >= 0 ? "is-up" : "is-down"}">${signedPercent(nr)}</td>
        <td class="is-num">${positionPct(tp.position_fraction)}</td>
        <td class="is-num">${percent(m.metrics?.mape)}</td>
        <td class="is-num">${fixed(m.metrics?.edge_t_stat, 2)}</td>
        <td class="is-num">${m.metrics?.fdr_q_value !== undefined ? fixed(m.metrics.fdr_q_value, 3) : "--"}</td>
        <td class="is-num">${percent(m.metrics?.directional_accuracy, 1)}</td>
        <td class="is-num">${money(tp.take_profit)} / ${money(tp.stop_loss)}</td>
      </tr>`;
    })
    .join("");

  scheduleRedrawAll();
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

    const tbody = byId("radarRows");
    tbody.innerHTML = "";
    items.forEach((r) => {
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
        <td>${escapeHtml((r.drivers || []).slice(0, 1).join(""))}</td>
      `;
      tbody.appendChild(tr);
    });
    tbody.querySelectorAll("[data-jump-item]").forEach((el) => {
      el.addEventListener("click", () => jumpToItem(el.dataset.jumpItem));
    });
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
  root.querySelectorAll("[data-ap-switch]").forEach((b) => {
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

  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="12" class="table-empty">当前筛选条件下暂无饰品（可取消「仅看建议/关注」或清空关键词）</td></tr>`;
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

function renderLlmActiveBar() {
  const label = byId("llmActiveLabel");
  const pills = byId("llmProfilePills");
  const act = _llmConfigState.active;
  if (label) {
    if (act) {
      label.innerHTML = `当前启用：<b>${escapeHtml(act.label)}</b> · <span class="mono">${escapeHtml(act.model || "未选模型")}</span> <small style="color:var(--muted)">(${escapeHtml(act.api_key_masked)})</small>`;
    } else if (_llmConfigState.env_openai_configured) {
      label.textContent = "当前使用环境变量 OPENAI_API_KEY";
    } else {
      label.textContent = "未配置 AI 服务商，点击右上角「配置 AI 模型」接入";
    }
  }
  if (!pills) return;
  const list = _llmConfigState.profiles || [];
  pills.innerHTML = list.map((p) => (
    `<button type="button" class="pill ${p.is_active ? "pill-live" : ""}" data-llm-switch="${escapeHtml(p.id)}" title="${escapeHtml(p.base_url)} · ${escapeHtml(p.model)}">${escapeHtml(p.label)}</button>`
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
   AI Autopilot Autonomous Multi-Item Portfolio
   =========================================================================== */

const AP_REASON_LABELS = {
  TAKE_PROFIT: { text: "止盈卖出", cls: "pill-up" },
  STOP_LOSS: { text: "止损出场", cls: "pill-live" },
  MODEL_SELL: { text: "模型看空", cls: "pill-warn" },
  MAX_HOLD: { text: "到期平仓", cls: "pill-brand" },
  KILL_SWITCH: { text: "回撤熔断", cls: "pill-warn" },
};

const AP_PLATFORM_FEE_DEFAULTS = {
  auto_best: { fee: 2.0, withdraw: 0.0 },
  buff: { fee: 2.5, withdraw: 1.0 },
  buff_withdraw: { fee: 2.5, withdraw: 1.0 },
  youpin: { fee: 2.0, withdraw: 1.0 },
  csfloat: { fee: 2.0, withdraw: 2.5 },
  c5: { fee: 2.0, withdraw: 1.0 },
  steam: { fee: 13.04, withdraw: 0.0 },
  otc_low: { fee: 1.0, withdraw: 0.0 },
};

function syncAutopilotPlatformFees() {
  const plat = byId("apPlatform")?.value || "buff";
  const d = AP_PLATFORM_FEE_DEFAULTS[plat] || AP_PLATFORM_FEE_DEFAULTS.buff;
  if (byId("apFeeRate")) byId("apFeeRate").value = String(d.fee);
  if (byId("apWithdrawRate")) byId("apWithdrawRate").value = String(d.withdraw);
}

function readAutopilotConfig(initialCapital) {
  return {
    initial_capital: initialCapital,
    engine: byId("apEngine")?.value || "blend",
    focus: byId("apFocus")?.value || "all",
    platform: byId("apPlatform")?.value || "buff",
    fee_rate: Number(byId("apFeeRate")?.value ?? 2.5) / 100,
    withdraw_fee_rate: Number(byId("apWithdrawRate")?.value ?? 1.0) / 100,
    lookback_days: Number(byId("apLookback")?.value || 90),
    horizon: Number(byId("apHorizon")?.value || 7),
    rebalance_every: Number(byId("apRebalance")?.value || 7),
    max_positions: Number(byId("apMaxPos")?.value || 5),
    max_single_weight: Number(byId("apMaxWeight")?.value || 20) / 100,
    buy_threshold: Number(byId("apThreshold")?.value || 0.12),
    take_profit: Number(byId("apTakeProfit")?.value || 15) / 100,
    stop_loss: Number(byId("apStopLoss")?.value || 10) / 100,
    sizing_mode: byId("apSizing")?.value || "inverse_vol",
    cash_reserve: (byId("apSizing")?.value || "inverse_vol") === "max_return" ? 0.0 : 0.10,
    diversify_tiers: byId("apDiversifyTiers") ? Boolean(byId("apDiversifyTiers").checked) : true,
    cost_stress_check: byId("apCostStressCheck") ? Boolean(byId("apCostStressCheck").checked) : true,
  };
}

function setAutopilotButtonsDisabled(disabled) {
  ["apRunSimBtn", "apStepLiveBtn", "apMarkLiveBtn", "apResetLiveBtn", "apSaveConfigBtn"].forEach((id) => {
    const el = byId(id);
    if (el) el.disabled = disabled;
  });
}

function switchAutopilotMode(mode) {
  state.autopilotMode = mode === "live" ? "live" : "sim";
  const isLive = state.autopilotMode === "live";
  byId("apModeSimBtn")?.classList.toggle("is-active", !isLive);
  byId("apModeLiveBtn")?.classList.toggle("is-active", isLive);
  byId("apRunSimBtn").style.display = isLive ? "none" : "";
  byId("apStepLiveBtn").style.display = isLive ? "" : "none";
  byId("apMarkLiveBtn").style.display = isLive ? "" : "none";
  byId("apResetLiveBtn").style.display = isLive ? "" : "none";
  if (isLive) {
    loadAutopilotLive();
  } else {
    byId("apSubtitle").textContent = "历史因果回测（仅研究参考，绝不计入持续托管账户与真实训练档案）· 严格 T+7 锁定";
  }
}

async function runAutopilotSimulation() {
  const capital = requireUserCapital("apCapital", "apVerdictBanner", "初始资产金额");
  if (capital === null) return;
  setAutopilotButtonsDisabled(true);
  byId("apSubtitle").textContent = `正在用你输入的 ${money(capital)} 初始资产做真实行情因果演练...`;
  const cfg = readAutopilotConfig(capital);
  try {
    const { ok, data } = await postJson("/api/autopilot/simulate", cfg);
    if (ok && data.autopilot) {
      state.autopilotData = data.autopilot;
      state.autopilotHoverIdx = -1;
      renderAutopilot(data.autopilot, "sim");
    } else {
      renderBanner("apVerdictBanner", "演练失败", data.error || "未知错误");
    }
  } catch (err) {
    renderBanner("apVerdictBanner", "演练失败", err.message || String(err));
  } finally {
    setAutopilotButtonsDisabled(false);
  }
}

async function loadAutopilotLive() {
  setAutopilotButtonsDisabled(true);
  byId("apSubtitle").textContent = "正在加载持久化 AI 托管账户并按最新真实行情重估...";
  try {
    const needNames = Object.keys(state.zhNameMap || {}).length < 20;
    const [data, namesRes] = await Promise.all([
      fetchJson("/api/autopilot/account"),
      needNames ? fetchJson("/api/items/names").catch(() => ({ names: {} })) : Promise.resolve(null),
    ]);
    if (namesRes?.names) registerZhNames(namesRes.names);
    if (data.autopilot) {
      state.autopilotData = data.autopilot;
      state.autopilotHoverIdx = -1;
      renderAutopilot(data.autopilot, "live");
    }
  } catch (err) {
    renderBanner("apVerdictBanner", "读取托管账户失败", err.message || String(err));
  } finally {
    setAutopilotButtonsDisabled(false);
  }
}

async function stepAutopilotLive(forceReplan = false) {
  setAutopilotButtonsDisabled(true);
  byId("apSubtitle").textContent = "正在使用最新真实行情打分并执行一轮 AI 自动调仓...";
  try {
    const { ok, data } = await postJson("/api/autopilot/step", { force_replan: Boolean(forceReplan) });
    if (ok && data.autopilot) {
      state.autopilotData = data.autopilot;
      state.autopilotHoverIdx = -1;
      renderAutopilot(data.autopilot, "live");
    }
  } catch (err) {
    renderBanner("apVerdictBanner", "执行调仓失败", err.message || String(err));
  } finally {
    setAutopilotButtonsDisabled(false);
  }
}

async function markAutopilotLive() {
  setAutopilotButtonsDisabled(true);
  try {
    const { ok, data } = await postJson("/api/autopilot/mark", { execute_exits: true });
    if (ok && data.autopilot) {
      state.autopilotData = data.autopilot;
      state.autopilotHoverIdx = -1;
      renderAutopilot(data.autopilot, "live");
    }
  } finally {
    setAutopilotButtonsDisabled(false);
  }
}

async function resetAutopilotLive() {
  const capital = requireUserCapital("apCapital", "apVerdictBanner", "新账户初始资产金额");
  if (capital === null) return;
  setAutopilotButtonsDisabled(true);
  byId("apSubtitle").textContent = `正在从今日起以 ${money(capital)} 纯现金重置托管账户（清空全部历史持仓/成交）...`;
  const cfg = readAutopilotConfig(capital);
  try {
    const { ok, data } = await postJson("/api/autopilot/reset", { ...cfg, seed_days: 0 });
    if (ok && data.autopilot) {
      state.autopilotData = data.autopilot;
      state.autopilotHoverIdx = -1;
      renderAutopilot(data.autopilot, "live");
    } else {
      renderBanner("apVerdictBanner", "重置失败", data.error || "未知错误");
    }
  } finally {
    setAutopilotButtonsDisabled(false);
  }
}

function jumpToOverviewItem(itemId) {
  jumpToItem(itemId);
}

function renderAutopilot(ap, mode = "sim") {
  const s = ap.summary || {};
  const fb = ap.fee_breakdown || {};
  const isLive = mode === "live";
  const basis = byId("apPnlBasis")?.value || "in_platform";
  const useCashOut = basis === "cash_out";
  const engineNames = {
    direction_stack: "方向堆叠模型 (17维)",
    wyckoff_panel: "威科夫面板模型",
    blend: "双引擎共振融合",
  };
  const engName = engineNames[ap.config?.engine] || ap.config?.engine || "--";
  byId("apSubtitle").textContent = `${isLive ? "持续托管账户（已持久化）" : "历史真实演练"} · ${engName} · 标的池 ${s.universe_size ?? 0} 品 · 窗口 ${s.window_start || "--"} ~ ${s.window_end || "--"}`;
  byId("apCostSummaryPill").textContent = `${(s.platform || "buff").toUpperCase()} 交易${percent(s.fee_rate ?? 0.025, 2)} · 提现${percent(s.withdraw_fee_rate ?? 0.01, 2)} · T+${s.trade_lock_days ?? 7}`;

  const cfgSync = ap.config || {};
  if (isLive && byId("apCostStressCheck")) byId("apCostStressCheck").checked = cfgSync.cost_stress_check !== false;
  if (isLive && byId("apPlatform") && cfgSync.platform && document.activeElement !== byId("apPlatform")) {
    byId("apPlatform").value = cfgSync.platform;
  }
  if (isLive && byId("apThreshold") && cfgSync.buy_threshold != null && document.activeElement !== byId("apThreshold")) {
    byId("apThreshold").value = Number(cfgSync.buy_threshold);
  }
  if (isLive && byId("apMaxPos") && cfgSync.max_positions != null && document.activeElement !== byId("apMaxPos")) {
    byId("apMaxPos").value = Number(cfgSync.max_positions);
  }
  if (isLive && byId("apMaxWeight") && cfgSync.max_single_weight != null && document.activeElement !== byId("apMaxWeight")) {
    byId("apMaxWeight").value = Math.round(Number(cfgSync.max_single_weight) * 100);
  }
  if (isLive && byId("apSizing") && cfgSync.sizing_mode && document.activeElement !== byId("apSizing")) {
    byId("apSizing").value = cfgSync.sizing_mode;
  }
  if (isLive && byId("apFeeRate") && cfgSync.fee_rate != null && document.activeElement !== byId("apFeeRate")) {
    byId("apFeeRate").value = (Number(cfgSync.fee_rate) * 100).toFixed(1);
  }
  const w = ap.wallet || null;
  const walletBal = isLive ? Number(s.wallet_balance ?? w?.wallet_balance ?? 0) : 0;
  const totalDep = isLive ? Number(s.total_deposited ?? w?.total_deposited ?? s.initial_capital ?? 0) : Number(s.initial_capital ?? 0);
  const inPlatEq = Number(s.final_equity ?? 0);
  const inPlatWithWalletEq = Number(s.total_with_wallet_equity ?? (inPlatEq + walletBal));
  const inPlatPnl = isLive ? Number(s.in_platform_with_wallet_pnl ?? s.net_pnl ?? 0) : Number(s.net_pnl ?? 0);
  const inPlatRet = isLive ? Number(s.in_platform_with_wallet_return ?? s.total_return ?? 0) : Number(s.total_return ?? 0);
  const cashOutWithWalletEq = Number(s.cash_out_with_wallet_equity ?? (Number(s.cash_out_equity ?? inPlatEq) + walletBal));
  const cashOutPnl = isLive ? Number(s.cash_out_with_wallet_pnl ?? s.cash_out_pnl ?? s.net_pnl ?? 0) : Number(s.cash_out_pnl ?? s.net_pnl ?? 0);
  const cashOutRet = isLive ? Number(s.cash_out_with_wallet_return ?? s.cash_out_return ?? s.total_return ?? 0) : Number(s.cash_out_return ?? s.total_return ?? 0);

  const shownEquity = useCashOut ? cashOutWithWalletEq : inPlatWithWalletEq;
  const shownPnl = useCashOut ? cashOutPnl : inPlatPnl;
  const shownRet = useCashOut ? cashOutRet : inPlatRet;
  const shownBenchRet = Number(useCashOut ? (s.benchmark_cash_out_return ?? s.benchmark_return) : s.benchmark_return);
  const shownExcess = Number(useCashOut ? (s.cash_out_excess_return ?? s.excess_return) : s.excess_return);
  const shownFees = Number(useCashOut ? (s.all_in_fees ?? s.total_fees_paid) : s.total_fees_paid);
  const shownFeeDrag = Number(useCashOut ? (s.all_in_fee_drag_pct ?? s.fee_drag_pct) : s.fee_drag_pct);
  const shownProfitable = shownPnl > 0;
  const shownBeats = shownRet > shownBenchRet;

  // Verdict Banner
  const banner = byId("apVerdictBanner");
  if (banner) {
    banner.style.display = "block";
    banner.classList.remove("is-profit", "is-good");
    const pnlSign = shownPnl >= 0 ? "+" : "";
    const basisTag = useCashOut ? "提现到手（含假设此刻全卖与提现的预估费）" : "场内账面（买入 0% 费 · 仅计已发生卖出费）";
    const headline = s.kill_switch_triggered
      ? `⚠ 已触发回撤熔断 · ${basisTag} ${money(shownEquity)}（净盈亏 ${pnlSign}${money(shownPnl)} / ${signedPercent(shownRet)}）`
      : shownProfitable
        ? `AI 账户${basisTag}净盈利 ${pnlSign}${money(shownPnl)}（${signedPercent(shownRet)}）`
        : `AI 账户${basisTag}净亏损 ${money(shownPnl)}（${signedPercent(shownRet)}）`;
    if (shownProfitable && !s.kill_switch_triggered) banner.classList.add("is-profit");
    else if (!s.kill_switch_triggered && shownBeats) banner.classList.add("is-good");
    const estExitFee = (s.liquidation_trade_fee || 0) + (s.liquidation_slippage || 0);
    const notes = [
      `场内账面资产 ${money(s.final_equity)}（现金 ${money(s.cash)} + 仓库饰品 ${money(s.market_value ?? Math.max(0, Number(s.final_equity || 0) - Number(s.cash || 0)))}）；若此刻全部卖出并提现预估到手 ${money(s.cash_out_equity ?? s.final_equity)}（${signedPercent(s.cash_out_return ?? s.total_return)}）。`,
      `同口径等权买入持有基准：${signedPercent(shownBenchRet)}，AI 超额收益：${signedPercent(shownExcess)}（${shownBeats ? "跑赢基准" : "跑输基准"}）。`,
      `已实付费用：卖出交易费 ${money(s.realized_trade_fees)}（买入 0% · 未卖出部分暂不计卖出费）；仅估算离场参考：在仓卖出费 ${money(estExitFee)} + 一次性提现费 ${money(s.withdraw_fee)}。`,
    ];
    if (fb.steam_cashout_warning) {
      notes.push("⚠ Steam 社区市场余额不可直接提现至银行卡/支付宝，实际套现需通过挂刀折价，损失通常高于 0%。");
    }
    if (isLive && s.trading_days <= 1 && !s.buy_count) {
      notes.push("提示：托管账户严格从创建当日起算（100% 现金、无任何历史持仓），点击「执行今日 AI 调仓」后才会按今日真实行情建仓；买入后 T+7 冷却期内严禁卖出。");
    }
    if (s.kill_switch_reason) notes.push(s.kill_switch_reason);
    if (isLive && Math.abs(Number(s.net_external_flows || 0)) > 0.005) {
      notes.push(`外部资金流净额 ${money(s.net_external_flows)} 已从收益率中剔除：收益/回撤/基准均为时间加权（TWR）口径，初始本金保持 ${money(s.initial_capital)} 不变。`);
    }
    banner.innerHTML = `<strong>${escapeHtml(headline)}</strong><ul>${notes.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}</ul>`;
  }

  // KPI Tiles
  const cashVal = Number(s.cash ?? 0);
  const invVal = s.market_value != null
    ? Number(s.market_value)
    : Math.max(0, Number(s.final_equity ?? 0) - cashVal);
  const grossTotal = Math.max(cashVal + invVal + walletBal, 1e-6);
  const cashPct = Math.max(0, Math.min(100, (cashVal / grossTotal) * 100));
  const invPct = Math.max(0, Math.min(100, (invVal / grossTotal) * 100));
  const walletPct = Math.max(0, Math.min(100, (walletBal / grossTotal) * 100));
  byId("apWindowLabel").textContent = `${s.trading_days ?? 0} 天 · ${useCashOut ? "提现到手" : "含钱包账面"}`;
  byId("apFinalEquity").textContent = money(shownEquity);
  if (byId("apCashBar")) byId("apCashBar").style.width = `${cashPct.toFixed(1)}%`;
  if (byId("apInvBar")) byId("apInvBar").style.width = `${invPct.toFixed(1)}%`;
  if (byId("apWalletBarSeg")) byId("apWalletBarSeg").style.width = `${walletPct.toFixed(1)}%`;
  if (byId("apCashAsset")) byId("apCashAsset").textContent = `${money(cashVal)} (${cashPct.toFixed(1)}%)`;
  if (byId("apInvAsset")) byId("apInvAsset").textContent = `${money(invVal)} (${invPct.toFixed(1)}%)`;
  if (byId("apWalletAsset")) {
    byId("apWalletAsset").textContent = isLive
      ? `${money(walletBal)} (${walletPct.toFixed(1)}%)`
      : "仅持续托管";
  }
  if (byId("apJumpWalletBtn")) {
    byId("apJumpWalletBtn").style.display = isLive ? "" : "none";
  }
  byId("apEquityFoot").textContent = useCashOut
    ? `场内 ${money(inPlatEq)} · 钱包 ${money(walletBal)} · 预估提现费 ${money(s.withdraw_fee)}`
    : isLive
      ? `累计充入 ${money(totalDep)} · 场内 ${money(inPlatEq)} · 钱包 ${money(walletBal)}${Math.abs(Number(s.net_external_flows || 0)) > 0.005 ? ` · 净外部流 ${money(s.net_external_flows)}（TWR）` : ""}`
      : `初始 ${money(s.initial_capital)}`;

  const pnlEl = byId("apNetPnl");
  pnlEl.textContent = `${shownPnl >= 0 ? "+" : ""}${money(shownPnl)}`;
  pnlEl.className = `kpi-value ${shownPnl > 0 ? "is-up" : shownPnl < 0 ? "is-down" : ""}`;
  byId("apTilePnl").className = `kpi-tile ${shownPnl > 0 ? "tone-up" : shownPnl < 0 ? "tone-down" : ""}`;
  byId("apReturnBadge").textContent = signedPercent(shownRet);
  if (byId("apQuickBasisToggle")) {
    byId("apQuickBasisToggle").textContent = useCashOut ? "提现到手 ⇄" : "场内账面 ⇄";
  }
  byId("apPnlSplit").textContent = `已实现 ${money(s.realized_pnl)} · 浮动 ${money(s.unrealized_pnl)}`;
  const awEl = byId("apAfterWithdrawLine");
  if (awEl) {
    const estExitFeeTip = Number(s.liquidation_trade_fee || 0) + Number(s.liquidation_slippage || 0);
    const paidWFee = Number(s.total_withdraw_fees_paid ?? w?.total_withdraw_fees_paid ?? 0);
    if (useCashOut) {
      const cls = inPlatPnl > 0 ? "is-up" : inPlatPnl < 0 ? "is-down" : "";
      awEl.innerHTML = `场内账面盈亏 <b class="${cls}">${inPlatPnl >= 0 ? "+" : ""}${money(inPlatPnl)} (${signedPercent(inPlatRet)})</b>`;
      awEl.title = `若不提现，当前场内（现金+饰品）+ 钱包合计 ${money(inPlatWithWalletEq)}；累计充入 ${money(totalDep)}`;
    } else {
      const cls = cashOutPnl > 0 ? "is-up" : cashOutPnl < 0 ? "is-down" : "";
      const estSellFeeOnly = Number(s.liquidation_trade_fee || 0) + Number(s.liquidation_slippage || 0);
      const wRateEff = Number(s.withdraw_fee_rate ?? w?.withdraw_fee_rate ?? 0);
      const invAfterSell = Math.max(0, invVal - estSellFeeOnly);
      const invWFee = invAfterSell * wRateEff;
      const idleCashWFee = cashVal * wRateEff;
      awEl.innerHTML = `提现后净盈亏 <b class="${cls}">${cashOutPnl >= 0 ? "+" : ""}${money(cashOutPnl)} (${signedPercent(cashOutRet)})</b>`;
      awEl.title = `假设全部卖出并全额提现至钱包预计到手 ${money(cashOutWithWalletEq)}（在仓卖出费 ${money(estSellFeeOnly)} + 饰品部分提现费 ${money(invWFee)} + 闲置现金提现费 ${money(idleCashWFee)} + 已实付提现费 ${money(paidWFee)}）`;
    }
  }

  const exEl = byId("apExcessReturn");
  exEl.textContent = signedPercent(shownExcess);
  exEl.className = `kpi-value ${shownExcess > 0 ? "is-up" : shownExcess < 0 ? "is-down" : ""}`;
  byId("apTileAlpha").className = `kpi-tile ${shownExcess > 0 ? "tone-up" : shownExcess < 0 ? "tone-down" : ""}`;
  byId("apBenchReturn").textContent = `基准 ${signedPercent(shownBenchRet)}`;
  byId("apCagrFoot").textContent = Number(s.trading_days || 0) < 30
    ? `运行 ${s.trading_days ?? 0} 天（不足 30 天不外推年化）`
    : `年化 CAGR ${signedPercent(s.cagr)}`;

  byId("apMaxDdBadge").textContent = `最大回撤 ${percent(s.max_drawdown)}`;
  const sharpeEl = byId("apSharpeSortino");
  sharpeEl.textContent = `${fixed(s.sharpe, 2)} / ${fixed(s.sortino, 2)}`;
  if (s.sharpe_psr != null) {
    const ciTxt = s.sharpe_ci_low != null && s.sharpe_ci_high != null
      ? `[${fixed(s.sharpe_ci_low, 2)}, ${fixed(s.sharpe_ci_high, 2)}]`
      : "--";
    const mtrl = s.min_track_record_days != null ? `${s.min_track_record_days} 天` : "--";
    sharpeEl.title = `PSR ${percent(s.sharpe_psr, 0)}（真实 Sharpe>0 的概率） · DSR ${s.sharpe_dsr != null ? percent(s.sharpe_dsr, 0) : "--"}（假设 ${s.dsr_trials ?? 1} 次试验） · 自助法 95% CI ${ciTxt} · 达到 95% 置信所需最少样本 ${mtrl}`;
  } else {
    sharpeEl.title = "样本不足或收益无波动，暂无法计算 PSR/DSR/自助法区间";
  }
  byId("apExposureFoot").textContent = `平均仓位 ${percent(s.avg_exposure, 1)} · 换手 ${fixed(s.turnover, 2)}x${s.sharpe_psr != null ? ` · PSR ${percent(s.sharpe_psr, 0)}` : ""}`;

  byId("apWinRate").textContent = `${s.win_rate === null || s.win_rate === undefined ? "--" : percent(s.win_rate, 1)} (${s.closed_trades ?? 0} 笔)`;
  byId("apProfitFactor").textContent = `${fixed(s.profit_factor, 2)} · ${fixed(s.avg_hold_days, 1)}天`;
  const feesEl = byId("apFeesPaid");
  if (feesEl) {
    feesEl.textContent = useCashOut
      ? `含预估 ${money(shownFees)} (${percent(shownFeeDrag)})`
      : `${money(s.total_fees_paid ?? 0)} (${percent(s.fee_drag_pct ?? 0)})`;
    feesEl.title = `已实付：${money(s.total_fees_paid ?? 0)}（买入0%，仅已卖出成交计费） | 假设此刻全卖预估：卖出费 ${money((s.liquidation_trade_fee || 0) + (s.liquidation_slippage || 0))} + 提现费 ${money(s.withdraw_fee)}`;
  }
  byId("apLockBlocks").textContent = `${s.t7_lock_blocks ?? 0} 次`;

  // Wallet summary (external wallet ⇄ platform account)
  if (byId("apWalletBar")) byId("apWalletBar").style.display = isLive && w ? "" : "none";
  if (w) {
    if (byId("apWalletBalance")) byId("apWalletBalance").textContent = money(w.wallet_balance);
    if (byId("apWalletDeposited")) byId("apWalletDeposited").textContent = money(w.total_deposited);
    if (byId("apWalletWithdrawn")) byId("apWalletWithdrawn").textContent = money(w.total_withdrawn_net);
    if (byId("apWalletFeesPaid")) byId("apWalletFeesPaid").textContent = money(w.total_withdraw_fees_paid);
    const wBtn = byId("apWalletWithdrawBtn");
    if (wBtn) {
      const wr = Number(w.withdraw_fee_rate || 0) * 100;
      wBtn.textContent = wr > 0 ? `提现到钱包 (扣${wr.toFixed(1)}%)` : "提现到钱包 (0%费)";
    }
  }

  // Fee Breakdown & Platform Comparison Table
  const steamWarn = byId("apSteamWarnPill");
  if (steamWarn) steamWarn.style.display = fb.steam_cashout_warning ? "" : "none";
  byId("apFeeBasisSub").textContent = `当前平台：${fb.platform_label || s.platform || "--"} · 单次全循环（买→卖→提现）损耗 ${percent(s.round_trip_cash_out_cost ?? s.round_trip_cost)}`;
  byId("apFeeTrade").textContent = money(s.realized_trade_fees);
  byId("apFeeSlip").textContent = money((s.realized_slippage_fees || 0) + (s.open_entry_slippage || 0));
  byId("apFeeLiq").textContent = money((s.liquidation_trade_fee || 0) + (s.liquidation_slippage || 0));
  byId("apFeeWithdraw").textContent = money(s.withdraw_fee);
  byId("apFeeAllIn").textContent = money(s.all_in_fees ?? s.total_fees_paid);
  const coEl = byId("apFeeCashOut");
  coEl.textContent = `${money(s.cash_out_equity ?? s.final_equity)} (${signedPercent(s.cash_out_return ?? s.total_return)})`;
  coEl.className = Number(s.cash_out_pnl ?? s.net_pnl) >= 0 ? "is-up" : "is-down";

  const pRows = ap.platform_comparison || [];
  byId("apPlatformCompareBody").innerHTML = pRows.length
    ? pRows.map((p) => {
        const pnl = Number(p.cash_out_pnl || 0);
        const curBadge = p.is_current ? ` <span class="pill pill-brand" style="padding:0 5px;font-size:10px">当前</span>` : "";
        return `<tr${p.is_current ? ' style="background:rgba(59,130,246,0.08)"' : ""}>
          <td><strong>${escapeHtml(p.label)}</strong>${curBadge}</td>
          <td class="is-num">${percent(p.fee_rate, 2)}</td>
          <td class="is-num">${percent(p.withdraw_fee_rate, 2)}</td>
          <td class="is-num">${percent(p.round_trip_cash_out, 2)}</td>
          <td class="is-num">${money(p.trade_fees)}</td>
          <td class="is-num">${money(p.slippage_fees)}</td>
          <td class="is-num">${money(p.withdraw_fee)}</td>
          <td class="is-num"><strong>${money(p.all_in_fees)}</strong></td>
          <td class="is-num">${money(p.cash_out_equity)}</td>
          <td class="is-num ${pnl >= 0 ? "is-up" : "is-down"}"><strong>${pnl >= 0 ? "+" : ""}${money(pnl)} (${signedPercent(p.cash_out_return)})</strong></td>
          <td><span class="card-sub">${escapeHtml(p.note || "")}</span></td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="11" class="table-empty">暂无平台费用对比数据</td></tr>`;

  // Per-Item Attribution Table
  const attr = ap.item_attribution || [];
  const maxAbsPnl = Math.max(...attr.map((r) => Math.abs(Number(r.total_pnl || 0))), 1);
  byId("apAttributionBody").innerHTML = attr.length
    ? attr.map((r) => {
        const tot = Number(r.total_pnl || 0);
        const w = Math.min(100, Math.round((Math.abs(tot) / maxAbsPnl) * 100));
        const col = tot >= 0 ? "var(--up)" : "var(--down)";
        return `<tr>
          <td><span class="clickable-item" data-ap-item="${escapeHtml(r.item_id)}" title="${escapeHtml(r.item_id)}">${escapeHtml(itemName(r.item_id))}</span></td>
          <td class="is-num">${r.trades}</td>
          <td class="is-num">${r.win_rate === null || r.win_rate === undefined ? "--" : percent(r.win_rate, 0)}</td>
          <td class="is-num ${Number(r.realized_pnl) >= 0 ? "is-up" : "is-down"}">${money(r.realized_pnl)}</td>
          <td class="is-num ${Number(r.unrealized_pnl) >= 0 ? "is-up" : "is-down"}">${money(r.unrealized_pnl)}</td>
          <td class="is-num"><div class="pnl-bar-wrap"><span class="pnl-bar-track"><i style="width:${w}%;background:${col}"></i></span><strong style="color:${col}">${tot >= 0 ? "+" : ""}${money(tot)}</strong></div></td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="6" class="table-empty">窗口内暂无饰品盈亏归因（模型可能全程观望空仓）</td></tr>`;
  byId("apAttributionBody").querySelectorAll("[data-ap-item]").forEach((el) => {
    el.addEventListener("click", () => jumpToOverviewItem(el.dataset.apItem));
  });

  // Decision Log (每小时自动重评 + 手动触发完整留档)
  const logs = ap.decision_log || [];
  const decTypeLabel = {
    BUY_PLAN: ["挂买计划", "pill-up"],
    SELL_PLAN: ["挂卖计划", "pill-live"],
    EXECUTE: ["成交执行", "pill-live"],
    HOLD: ["持仓观察", "pill-warn"],
    WATCH: ["空仓观望", "pill-warn"],
    RISK_LOCK: ["风控熔断", "pill-live"],
  };
  byId("apDecisionLog").innerHTML = logs.length
    ? logs.map((entry) => {
        const buyTags = (entry.buys || []).map((b) => `<span class="ap-tag ap-tag-buy">买 ${escapeHtml(localizeText(b))}</span>`).join("");
        const sellTags = (entry.sells || []).map((sTxt) => `<span class="ap-tag ap-tag-sell">卖 ${escapeHtml(localizeText(sTxt))}</span>`).join("");
        const sigText = (entry.top_signals || []).slice(0, 3).map((x) => localizeText(x)).join(" · ");
        const whenTxt = entry.slot_hour || entry.date || "--";
        const srcBadge = entry.trigger_source === "hourly_auto" ? `<span class="pill" style="font-size:10px;padding:1px 6px">每小时自动</span>` : "";
        const [dtLbl, dtCls] = decTypeLabel[entry.decision_type] || ["决策记录", "pill-warn"];
        return `<div class="ap-log-item">
          <div class="ap-log-head">
            <strong style="display:flex;align-items:center;gap:6px">${escapeHtml(whenTxt)} <span class="pill ${dtCls}" style="font-size:10px;padding:1px 6px">${dtLbl}</span> ${srcBadge}</strong>
            <span>权益 ${money(entry.equity)} · 仓位 ${percent(entry.exposure, 0)}</span>
          </div>
          <div class="card-sub" style="color:var(--ink-2)">${escapeHtml(entry.note || "")}</div>
          ${(buyTags || sellTags) ? `<div class="ap-log-tags">${buyTags}${sellTags}</div>` : ""}
          ${sigText ? `<div class="card-sub">Top 信号：${escapeHtml(sigText)}</div>` : ""}
        </div>`;
      }).join("")
    : `<div class="empty-box">暂无调仓决策日志（后台每 1 小时自动重评并写入记录）</div>`;

  // Open Positions
  const openPos = ap.open_positions || [];
  byId("apOpenCountLabel").textContent = `${openPos.length} 笔在仓（锁定 ${openPos.filter((p) => p.is_locked).length} 笔）`;
  byId("apPositionsBody").innerHTML = openPos.length
    ? openPos.map((p) => {
        const upnl = Number(p.unrealized_pnl || 0);
        return `<tr>
          <td><span class="clickable-item" data-ap-item="${escapeHtml(p.item_id)}" title="${escapeHtml(p.item_id)}">${escapeHtml(itemName(p.item_id))}</span></td>
          <td>${escapeHtml(p.entry_date)}</td>
          <td>${escapeHtml(p.unlock_date)}</td>
          <td>${p.is_locked ? `<span class="pill pill-warn">T+7 锁定 ${p.days_to_unlock}d</span>` : `<span class="pill pill-live">可卖出</span>`}</td>
          <td class="is-num">${p.qty}</td>
          <td class="is-num">${money(p.entry_raw_price)}</td>
          <td class="is-num">${money(p.mark_price)}</td>
          <td class="is-num">${money(p.market_value)}</td>
          <td class="is-num ${upnl >= 0 ? "is-up" : "is-down"}">${upnl >= 0 ? "+" : ""}${money(upnl)} (${signedPercent(p.unrealized_return)})</td>
          <td class="is-num">${p.entry_prob != null ? percent(p.entry_prob, 1) : "--"}</td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="10" class="table-empty">当前空仓（现金保护中）</td></tr>`;
  byId("apPositionsBody").querySelectorAll("[data-ap-item]").forEach((el) => {
    el.addEventListener("click", () => jumpToOverviewItem(el.dataset.apItem));
  });

  // Pending orders (signal generated at close, filled at next bar close)
  const pendingBuys = ap.pending_buys || [];
  const pendingSells = ap.pending_sells || [];
  if (byId("apPendingCountLabel")) {
    byId("apPendingCountLabel").textContent = `待买 ${pendingBuys.length} 笔 · 待卖 ${pendingSells.length} 笔`;
  }
  const pendingRows = [
    ...pendingBuys.map((o) => ({ ...o, _side: "BUY" })),
    ...pendingSells.map((o) => ({ ...o, _side: "SELL" })),
  ];
  byId("apPendingBody").innerHTML = pendingRows.length
    ? pendingRows.map((o) => {
        const isBuy = o._side === "BUY";
        const sidePill = isBuy
          ? `<span class="pill pill-live">待买</span>`
          : `<span class="pill pill-warn">待卖</span>`;
        const detail = isBuy
          ? `预算 ${money(o.budget)} · 计划 ${o.planned_qty ?? "--"} 件`
          : `${o.qty ?? "--"} 件 · 估算 ${o.est_net_return != null ? signedPercent(o.est_net_return) : "--"}`;
        const reasonLabel = isBuy ? (o.reason || "--") : (AP_REASON_LABELS[o.reason]?.text || o.reason || "--");
        return `<tr>
          <td>${sidePill}</td>
          <td><span class="clickable-item" data-ap-item="${escapeHtml(o.item_id)}" title="${escapeHtml(o.item_id)}">${escapeHtml(itemName(o.item_id))}</span></td>
          <td>${escapeHtml(o.signal_date || "--")}</td>
          <td class="is-num">${money(o.mark_price ?? o.ref_price)}</td>
          <td><span class="card-sub">${escapeHtml(detail)}</span></td>
          <td><span class="card-sub">${escapeHtml(localizeText(reasonLabel))}</span></td>
          <td><span class="pill">下一交易日收盘</span></td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="7" class="table-empty">暂无待成交挂单（信号收盘生成，将于下一交易日收盘价成交）</td></tr>`;
  byId("apPendingBody").querySelectorAll("[data-ap-item]").forEach((el) => {
    el.addEventListener("click", () => jumpToOverviewItem(el.dataset.apItem));
  });

  // Closed Trades
  const trades = ap.trades || [];
  byId("apTradesCountLabel").textContent = `${trades.length} 笔已平仓交易`;
  byId("apTradesBody").innerHTML = trades.length
    ? trades.map((t) => {
        const pnl = Number(t.net_pnl || 0);
        const rsn = AP_REASON_LABELS[t.exit_reason] || { text: t.exit_reason || "--", cls: "" };
        return `<tr>
          <td><span class="clickable-item" data-ap-item="${escapeHtml(t.item_id)}" title="${escapeHtml(t.item_id)}">${escapeHtml(itemName(t.item_id))}</span></td>
          <td>${escapeHtml(t.entry_date)}</td>
          <td>${escapeHtml(t.exit_date)}</td>
          <td class="is-num">${t.hold_days}d</td>
          <td class="is-num">${t.qty}</td>
          <td class="is-num">${money(t.entry_price)}</td>
          <td class="is-num">${money(t.exit_price)}</td>
          <td class="is-num">${money(t.fees)}</td>
          <td class="is-num ${pnl >= 0 ? "is-up" : "is-down"}">${pnl >= 0 ? "+" : ""}${money(pnl)}</td>
          <td class="is-num ${pnl >= 0 ? "is-up" : "is-down"}">${signedPercent(t.net_return)}</td>
          <td><span class="pill ${rsn.cls}">${escapeHtml(rsn.text)}</span></td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="11" class="table-empty">窗口内暂无已平仓成交（可能仍在 T+7 锁定或未触发出场）</td></tr>`;
  byId("apTradesBody").querySelectorAll("[data-ap-item]").forEach((el) => {
    el.addEventListener("click", () => jumpToOverviewItem(el.dataset.apItem));
  });

  // Watchlist
  const watch = ap.top_watchlist || [];
  byId("apWatchlist").innerHTML = watch.length
    ? watch.map((w) => {
        const edge = Number(w.edge || 0);
        const cls = edge > 0 ? "is-up" : edge < 0 ? "is-down" : "";
        return `<div class="quote-card" style="cursor:pointer" data-ap-item="${escapeHtml(w.item_id)}" title="${escapeHtml(w.item_id)}${w.p_up_raw != null ? ` · 原始分 ${percent(w.p_up_raw, 1)} · 校准 ${escapeHtml(w.calibration_method || "none")}${w.regime ? ` · 市场状态 ${escapeHtml(w.regime)}` : ""}` : ""}">
          <b>${escapeHtml(itemName(w.item_id))}</b>
          <strong class="${cls}">P=${percent(w.p_up, 1)}</strong>
          <small>现价 ${money(w.last_price)} · ${escapeHtml(w.driver || "")}</small>
        </div>`;
      }).join("")
    : `<div class="empty-box" style="grid-column:1/-1">暂无最新模型观察池（点击「启动演练」或「执行今日调仓」生成）</div>`;
  byId("apWatchlist").querySelectorAll("[data-ap-item]").forEach((el) => {
    el.addEventListener("click", () => jumpToOverviewItem(el.dataset.apItem));
  });

  drawAutopilotEquityChart(ap);
  drawAutopilotDdChart(ap);
  loadAutopilotJournal();
  loadCalibrationMonitor();
}

async function loadCalibrationMonitor(force = false) {
  const bodyEl = byId("calMonitorBody");
  if (!bodyEl) return;
  try {
    const res = await fetch(`/api/calibration/monitor?window_days=90&limit=8${force ? `&_=${Date.now()}` : ""}`);
    const data = await res.json();
    if (!data || !data.ok) return;
    const mon = data.monitor || {};
    const verdictEl = byId("calMonitorVerdict");
    const evalN = Number(mon.evaluated || 0);
    if (byId("calMonitorMeta")) {
      const exp = (data.experiments || [])[0];
      const expTxt = exp
        ? ` · 最近拟合 ${escapeHtml(String(exp.as_of || ""))}（${escapeHtml(String(exp.engine || ""))}，校准 ${escapeHtml(String((exp.calibration || {}).method || "none"))}${(exp.calibration || {}).stratified ? `/${escapeHtml(String((exp.calibration || {}).state_key || "trend"))}` : ""}，样本外 ${exp.calibration_samples ?? "--"}${exp.calibration_version ? `，v${exp.calibration_version} ${escapeHtml(String(exp.calibration_decision || ""))}` : ""}）`
        : "";
      const activeCal = ((data.calibrator || {}).active || [])[0];
      const verTxt = activeCal
        ? ` · 线上校准器 v${activeCal.version}（${escapeHtml(String((activeCal.summary || {}).method || "none"))}${(activeCal.summary || {}).state_key ? `/${escapeHtml(String(activeCal.summary.state_key))}` : ""}）`
        : "";
      byId("calMonitorMeta").textContent = `实盘全横截面概率台账 → 到期按真实收盘结果评估；窗口 ${mon.window_days ?? 90} 天${verTxt}${expTxt}`;
    }
    if (verdictEl) {
      const action = (mon.promotion || {}).action;
      if (!evalN) {
        verdictEl.textContent = "等待到期样本";
        verdictEl.className = "pill";
      } else if (action === "review_recalibration") {
        verdictEl.textContent = "建议复核校准器";
        verdictEl.className = "pill pill-warn";
      } else if (!mon.ready) {
        verdictEl.textContent = `样本不足（${evalN}/${mon.min_samples ?? 30}）`;
        verdictEl.className = "pill";
      } else {
        verdictEl.textContent = "生产概率领先";
        verdictEl.className = "pill pill-live";
      }
      verdictEl.title = (mon.promotion || {}).reason || "";
    }
    byId("calMonitorN").textContent = evalN ? `${evalN} 条 · ${mon.dates ?? 0} 个信号日` : "--";
    const tag = evalN ? "" : "等待样本";
    byId("calMonitorBrier").textContent = evalN
      ? `${fixed(mon.brier_champion, 4)} / ${fixed(mon.ece_champion, 4)}`
      : "--";
    byId("calMonitorRawBrier").textContent = evalN ? fixed(mon.brier_raw, 4) : "--";
    byId("calMonitorGap").textContent = evalN
      ? `${percent(mon.mean_pred, 1)} / ${percent(mon.mean_actual, 1)}`
      : "--";
    byId("calMonitorSlope").textContent = evalN
      ? (mon.calibration_slope != null ? fixed(mon.calibration_slope, 2) : "--（样本不足）")
      : "--";
    byId("calMonitorSkill").textContent = evalN && mon.brier_skill_score != null
      ? signedPercent(mon.brier_skill_score)
      : "--";
    const cmpByKey = {};
    for (const c of mon.champion_challenger || []) cmpByKey[c.challenger] = c;
    const verdictLabel = {
      champion_better: "冠军显著更优",
      challenger_better: "挑战者显著更优",
      tie: "无显著差异",
      insufficient_samples: "样本不足",
    };
    const rows = mon.models || [];
    bodyEl.innerHTML = rows.length
      ? rows.map((m) => {
          const cmp = cmpByKey[m.key];
          let note = "--";
          if (m.key === "champion") note = "生产概率";
          else if (cmp) {
            const d = cmp.delta_brier != null ? `${cmp.delta_brier >= 0 ? "+" : ""}${fixed(cmp.delta_brier, 4)}` : "--";
            note = `${verdictLabel[cmp.verdict] || cmp.verdict || "--"}（ΔBrier ${d}）`;
          }
          const gapCls = m.gap == null ? "" : Math.abs(Number(m.gap)) > 0.05 ? "is-down" : "";
          return `<tr>
            <td>${escapeHtml(m.label || m.key)}</td>
            <td class="is-num">${m.n ?? "--"}</td>
            <td class="is-num">${fixed(m.brier, 4)}</td>
            <td class="is-num">${fixed(m.ece, 4)}</td>
            <td class="is-num">${m.mean_pred != null ? percent(m.mean_pred, 1) : "--"}</td>
            <td class="is-num">${m.mean_actual != null ? percent(m.mean_actual, 1) : "--"}</td>
            <td class="is-num ${gapCls}">${m.gap != null ? signedPercent(m.gap) : "--"}</td>
            <td class="is-num">${m.slope != null ? fixed(m.slope, 2) : "--"}</td>
            <td><span class="card-sub">${escapeHtml(note)}</span></td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="9" class="table-empty">${tag || "暂无到期样本（实盘调仓后需等待预测周期结束）"}</td></tr>`;
    const notes = mon.notes || [];
    byId("calMonitorNotes").textContent = notes.length
      ? notes.join(" · ")
      : "Brier 越低越好；ECE 衡量概率与实际频率的分箱偏差；校准斜率≈1 表示校准良好，<1 过度自信，>1 信心不足。";
  } catch (err) {
    // 静默失败：监控面板不影响主流程
  }
}

async function loadAutopilotJournal() {
  const bodyEl = byId("apJournalBody");
  if (!bodyEl) return;
  const action = byId("apJournalAction")?.value || "";
  const mode = byId("apJournalMode")?.value || "";
  const qs = new URLSearchParams();
  if (action) qs.set("action", action);
  if (mode) qs.set("mode", mode);
  qs.set("limit", "120");
  const csvLink = byId("apJournalExportCsv");
  const jsonlLink = byId("apJournalExportJsonl");
  const expQs = new URLSearchParams();
  if (action) expQs.set("action", action);
  if (mode) expQs.set("mode", mode);
  if (csvLink) csvLink.href = `/api/autopilot/journal/export?format=csv${expQs.toString() ? `&${expQs}` : ""}`;
  if (jsonlLink) jsonlLink.href = `/api/autopilot/journal/export?format=jsonl${expQs.toString() ? `&${expQs}` : ""}`;

  try {
    const data = await fetchJson(`/api/autopilot/journal?${qs.toString()}`);
    const st = data.stats || {};
    const rows = data.entries || [];
    state.journalEntries = rows;
    byId("apJTotal").textContent = `${st.total_records ?? 0} 条`;
    byId("apJBuys").textContent = `${st.buy_records ?? 0} 笔`;
    byId("apJReady").textContent = `${st.training_ready_samples ?? 0} 组`;
    byId("apJItems").textContent = `${st.distinct_items ?? 0} 品`;
    byId("apJRange").textContent = st.date_start ? `${st.date_start.slice(5)}~${st.date_end.slice(5)}` : "--";
    byId("apJSize").textContent = `${fixed(st.file_size_kb ?? 0, 1)} KB`;

    bodyEl.innerHTML = rows.length
      ? rows.map((r, idx) => {
          const isBuy = r.action === "BUY";
          const actBadge = isBuy
            ? `<span class="pill pill-up">BUY</span>`
            : `<span class="pill pill-live">SELL</span>`;
          const modeLabel = r.account_mode === "real_desk_live"
            ? "真实账户实盘"
            : r.account_mode === "live_autopilot"
              ? "AI托管实盘"
              : r.account_mode === "real_desk_manual"
                ? "真实账户(旧)"
                : "真实演练";
          const analysis = r.buy_analysis || r.entry_analysis || {};
          const reasonTxt = isBuy
            ? (r.buy_reason || analysis.driver || "--")
            : `${r.exit_reason || "--"} · 原买入：${r.buy_reason || "--"}`;
          const pnlVal = r.net_pnl;
          const pnlCell = isBuy
            ? `<span class="card-sub">解锁 ${escapeHtml(r.unlock_date || "--")}</span>`
            : `<span class="${Number(pnlVal) >= 0 ? "is-up" : "is-down"}">${Number(pnlVal) >= 0 ? "+" : ""}${money(pnlVal)} (${signedPercent(r.net_return)})</span>`;
          return `<tr>
            <td>${actBadge}</td>
            <td><span class="card-sub">${modeLabel}</span></td>
            <td class="mono">${escapeHtml(r.signal_date || "")} → ${escapeHtml(r.exec_date || "")}</td>
            <td><span class="clickable-item" data-ap-item="${escapeHtml(r.item_id)}" title="${escapeHtml(r.item_id)}">${escapeHtml(itemName(r.item_id))}</span></td>
            <td class="is-num">${money(r.raw_market_price ?? r.price)}</td>
            <td class="is-num">${r.qty}</td>
            <td class="is-num">${r.p_up != null ? percent(r.p_up, 1) : "--"}</td>
            <td style="max-width:260px;white-space:normal">${escapeHtml(reasonTxt)}</td>
            <td class="is-num">${pnlCell}</td>
            <td><button type="button" class="btn btn-ghost" style="height:24px;padding:0 8px;font-size:11px" data-jd-idx="${idx}">查看快照</button></td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="10" class="table-empty">暂无符合筛选条件的真实交易归档</td></tr>`;

    bodyEl.querySelectorAll("[data-ap-item]").forEach((el) => {
      el.addEventListener("click", () => jumpToOverviewItem(el.dataset.apItem));
    });
    bodyEl.querySelectorAll("[data-jd-idx]").forEach((btn) => {
      btn.addEventListener("click", () => openJournalDetailModal(state.journalEntries[Number(btn.dataset.jdIdx)]));
    });
  } catch (err) {
    bodyEl.innerHTML = `<tr><td colspan="10" class="table-empty">读取训练档案失败：${escapeHtml(err.message || err)}</td></tr>`;
  }
}

function openJournalDetailModal(rec) {
  if (!rec) return;
  const modal = byId("journalDetailModal");
  const analysis = rec.buy_analysis || rec.entry_analysis || {};
  const feats = rec.features || rec.entry_features || [];
  const fNames = rec.feature_names || [];
  const snap = rec.market_snapshot || {};
  byId("jdTitle").textContent = `${rec.action} · ${itemName(rec.item_id)}`;
  byId("jdSubtitle").textContent = `${rec.account_mode === "live_autopilot" ? "持续托管实盘" : "历史真实演练"} · 信号日 ${rec.signal_date} · 成交日 ${rec.exec_date} · 价格 ${money(rec.raw_market_price)} · 引擎 ${rec.engine}`;

  const featHtml = feats.length
    ? `<div class="grid-auto-stats">${feats.map((v, i) => `<div class="stat-box"><span>${escapeHtml(fNames[i] || `f${i}`)}</span><b>${Number(v).toFixed(4)}</b></div>`).join("")}</div>`
    : `<div class="empty-box">该记录无特征向量</div>`;

  const outcomeHtml = rec.action === "SELL"
    ? `<div class="stat-box"><span>真实成交结果（训练标签）</span><b class="${Number(rec.net_pnl) >= 0 ? "is-up" : "is-down"}">${Number(rec.net_pnl) >= 0 ? "+" : ""}${money(rec.net_pnl)} (${signedPercent(rec.net_return)}) · 持有 ${rec.hold_days}天 · ${escapeHtml(rec.exit_reason)} · label_win=${rec.label_win}</b></div>`
    : "";

  byId("jdContent").innerHTML = `
    <div class="alert-banner" style="border-color:rgba(59,130,246,0.35);background:rgba(59,130,246,0.08)">
      <strong>买入分析与原因</strong>
      <div style="margin-top:4px">${escapeHtml(rec.buy_reason || "--")}</div>
    </div>
    ${outcomeHtml}
    <div class="grid-auto-stats">
      <div class="stat-box"><span>综合 P(UP)</span><b>${analysis.p_up != null ? percent(analysis.p_up, 2) : "--"}</b></div>
      <div class="stat-box"><span>LR / HGB / ET</span><b>${analysis.p_lr != null ? `${percent(analysis.p_lr, 1)} / ${percent(analysis.p_hgb, 1)} / ${percent(analysis.p_et, 1)}` : "--"}</b></div>
      <div class="stat-box"><span>决策边际 / 阈值</span><b>${analysis.edge != null ? `${fixed(analysis.edge, 4)} / ${fixed(analysis.confidence_threshold, 2)}` : "--"}</b></div>
      <div class="stat-box"><span>30日波动率</span><b>${analysis.vol_30d != null ? percent(analysis.vol_30d, 2) : "--"}</b></div>
      <div class="stat-box"><span>分配预算 / 权重</span><b>${analysis.target_budget != null ? `${money(analysis.target_budget)} (${percent(analysis.portfolio_weight_pct, 1)})` : "--"}</b></div>
      <div class="stat-box"><span>真实盘口 OHLC</span><b>${snap.open != null ? `${snap.open} / ${snap.high} / ${snap.low} / ${snap.close}` : "--"}</b></div>
    </div>
    <h4 class="sub-head">决策时刻 17 维黄金特征向量（严格无前视）</h4>
    ${featHtml}
  `;
  modal?.classList.add("is-open");
}

function drawAutopilotEquityChart(ap) {
  const canvas = byId("apEquityChart");
  const curve = ap?.equity_curve || [];
  if (!canvas || !curve.length) return;
  const theme = getThemeColors();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 720;
  const cssH = 310;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const initial = Number(ap.summary?.initial_capital || curve[0].equity);
  const useCashOut = (byId("apPnlBasis")?.value || "cash_out") === "cash_out";
  const eqVal = (p) => Number(useCashOut ? (p.cash_out_equity ?? p.equity) : p.equity);
  const benchVal = (p) => Number(useCashOut ? (p.benchmark_cash_out_equity ?? p.benchmark_equity) : p.benchmark_equity);
  const pad = { top: 26, right: 24, bottom: 28, left: 68 };
  const plotW = cssW - pad.left - pad.right;
  const plotH = cssH - pad.top - pad.bottom;
  const vals = curve.flatMap((p) => [eqVal(p), benchVal(p), initial]);
  let minV = Math.min(...vals);
  let maxV = Math.max(...vals);
  const mg = Math.max((maxV - minV) * 0.12, initial * 0.01, 100);
  minV -= mg; maxV += mg;

  const xAt = (i) => pad.left + (i / Math.max(curve.length - 1, 1)) * plotW;
  const yAt = (v) => pad.top + ((maxV - v) / Math.max(maxV - minV, 1)) * plotH;

  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, cssW, cssH);
  ctx.strokeStyle = theme.grid;
  ctx.fillStyle = theme.axis;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  for (let s = 0; s <= 4; s++) {
    const v = minV + ((maxV - minV) * s) / 4;
    const y = yAt(v);
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + plotW, y); ctx.stroke();
    ctx.fillText(`¥${compactNum(v)}`, pad.left - 8, y + 4);
  }

  // Initial capital baseline
  ctx.setLineDash([3, 4]);
  ctx.strokeStyle = "rgba(148,163,184,0.45)";
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.moveTo(pad.left, yAt(initial));
  ctx.lineTo(pad.left + plotW, yAt(initial));
  ctx.stroke();

  // Benchmark line
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = theme.axis;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  curve.forEach((p, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(benchVal(p))) : ctx.lineTo(xAt(i), yAt(benchVal(p)))));
  ctx.stroke();
  ctx.setLineDash([]);

  // AI Equity gradient area
  const finalProfit = eqVal(curve[curve.length - 1]) >= initial;
  const lineColor = finalProfit ? theme.up : theme.down;
  const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
  grad.addColorStop(0, finalProfit ? "rgba(240,75,82,0.22)" : "rgba(25,195,125,0.20)");
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  curve.forEach((p, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(eqVal(p))) : ctx.lineTo(xAt(i), yAt(eqVal(p)))));
  ctx.lineTo(xAt(curve.length - 1), pad.top + plotH);
  ctx.lineTo(xAt(0), pad.top + plotH);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = lineColor;
  ctx.lineWidth = 2.3;
  ctx.beginPath();
  curve.forEach((p, i) => (i === 0 ? ctx.moveTo(xAt(i), yAt(eqVal(p))) : ctx.lineTo(xAt(i), yAt(eqVal(p)))));
  ctx.stroke();

  // Legend
  ctx.textAlign = "left";
  ctx.fillStyle = lineColor; ctx.fillText(useCashOut ? "— AI 提现到手净值" : "— AI 场内账面净值", pad.left + 8, 16);
  ctx.fillStyle = theme.axis; ctx.fillText("-- 同口径等权基准", pad.left + 132, 16);
  ctx.fillStyle = "rgba(148,163,184,0.75)"; ctx.fillText("·· 初始本金", pad.left + 250, 16);

  // X-axis dates (edge-safe alignment)
  ctx.fillStyle = theme.axis;
  const mid = Math.floor(curve.length / 2);
  const last = curve.length - 1;
  if (curve[0]) { ctx.textAlign = "left"; ctx.fillText(curve[0].date, pad.left, cssH - 8); }
  if (curve[mid] && mid !== 0 && mid !== last) { ctx.textAlign = "center"; ctx.fillText(curve[mid].date, xAt(mid), cssH - 8); }
  if (curve[last] && last !== 0) { ctx.textAlign = "right"; ctx.fillText(curve[last].date, pad.left + plotW, cssH - 8); }

  // Crosshair hover
  const hi = state.autopilotHoverIdx;
  if (hi >= 0 && hi < curve.length) {
    const pt = curve[hi];
    const hx = xAt(hi);
    ctx.strokeStyle = "rgba(59,130,246,0.65)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hx, pad.top); ctx.lineTo(hx, pad.top + plotH); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = lineColor;
    ctx.beginPath(); ctx.arc(hx, yAt(eqVal(pt)), 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = theme.axis;
    ctx.beginPath(); ctx.arc(hx, yAt(benchVal(pt)), 3.5, 0, Math.PI * 2); ctx.fill();
    const ret = (eqVal(pt) - initial) / initial;
    byId("apChartHoverInfo").textContent = `${pt.date} · 场内 ${money(pt.equity)} / 提现到手 ${money(pt.cash_out_equity ?? pt.equity)} (${signedPercent(ret)}) · 现金 ${money(pt.cash)} · ${pt.open_count}品`;
  }
}

function drawAutopilotDdChart(ap) {
  const canvas = byId("apDdChart");
  const curve = ap?.equity_curve || [];
  if (!canvas || !curve.length) return;
  const theme = getThemeColors();
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cssW = canvas.clientWidth || 380;
  const cssH = 310;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const pad = { top: 26, right: 20, bottom: 28, left: 46 };
  const plotW = cssW - pad.left - pad.right;
  const plotH = cssH - pad.top - pad.bottom;
  const xAt = (i) => pad.left + (i / Math.max(curve.length - 1, 1)) * plotW;
  const yPct = (v) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;

  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, cssW, cssH);
  ctx.strokeStyle = theme.grid;
  ctx.fillStyle = theme.axis;
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
    const y = yPct(v);
    ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + plotW, y); ctx.stroke();
    ctx.fillText(`${Math.round(v * 100)}%`, pad.left - 6, y + 3);
  });

  // Exposure area (blue)
  ctx.fillStyle = "rgba(59,130,246,0.22)";
  ctx.beginPath();
  ctx.moveTo(xAt(0), yPct(0));
  curve.forEach((p, i) => ctx.lineTo(xAt(i), yPct(Number(p.exposure || 0))));
  ctx.lineTo(xAt(curve.length - 1), yPct(0));
  ctx.closePath();
  ctx.fill();

  // Drawdown line scaled (0..max(0.25, maxDD)) mapped onto top->bottom for visibility
  const maxDd = Math.max(0.25, ...curve.map((p) => Number(p.drawdown || 0)));
  ctx.strokeStyle = theme.up;
  ctx.lineWidth = 2;
  ctx.beginPath();
  curve.forEach((p, i) => {
    const y = pad.top + (Number(p.drawdown || 0) / maxDd) * plotH;
    if (i === 0) ctx.moveTo(xAt(i), y);
    else ctx.lineTo(xAt(i), y);
  });
  ctx.stroke();

  ctx.textAlign = "left";
  ctx.fillStyle = theme.brand; ctx.fillText("■ 仓位占比(0-100%)", pad.left + 6, 16);
  ctx.fillStyle = theme.up; ctx.fillText(`— 回撤(满格${Math.round(maxDd * 100)}%)`, pad.left + 122, 16);

  ctx.fillStyle = theme.axis;
  if (curve[0]) { ctx.textAlign = "left"; ctx.fillText(curve[0].date.slice(5), pad.left, cssH - 8); }
  if (curve.length > 1) { ctx.textAlign = "right"; ctx.fillText(curve[curve.length - 1].date.slice(5), pad.left + plotW, cssH - 8); }
}

function initAutopilotChartHover() {
  const canvas = byId("apEquityChart");
  if (!canvas) return;
  canvas.addEventListener("mousemove", (e) => {
    const ap = state.autopilotData;
    const curve = ap?.equity_curve || [];
    if (!curve.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const padLeft = 68, padRight = 24;
    const ratio = (x - padLeft) / Math.max(rect.width - padLeft - padRight, 1);
    const idx = Math.max(0, Math.min(curve.length - 1, Math.round(ratio * (curve.length - 1))));
    if (idx !== state.autopilotHoverIdx) {
      state.autopilotHoverIdx = idx;
      drawAutopilotEquityChart(ap);
    }
  });
  canvas.addEventListener("mouseleave", () => {
    state.autopilotHoverIdx = -1;
    if (state.autopilotData) {
      byId("apChartHoverInfo").textContent = "移动鼠标查看每日资产、现金与持仓数";
      drawAutopilotEquityChart(state.autopilotData);
    }
  });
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
  document.querySelectorAll(".nav-tab").forEach((t) => {
    t.addEventListener("click", () => activateView(t.dataset.viewTarget));
  });
  window.addEventListener("hashchange", () => activateView(location.hash.replace(/^#/, "") || "overview", { syncHash: false }));
  window.addEventListener("resize", scheduleRedrawAll);

  byId("langToggleBtn")?.addEventListener("click", toggleItemLang);
  byId("themeToggleBtn")?.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
  byId("runForecastBtn")?.addEventListener("click", runForecast);
  byId("itemSelect")?.addEventListener("change", runForecast);
  byId("horizonSelect")?.addEventListener("change", () => {
    state.buyLoaded = false;
    runForecast();
    if (state.view === "buy") runBuyRanking();
  });
  byId("platformSelect")?.addEventListener("change", () => {
    state.buyLoaded = false;
    runForecast();
    if (state.view === "buy") runBuyRanking();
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
  byId("sysCheckUpdateBtn")?.addEventListener("click", checkSystemUpdate);
  byId("sysApplyUpdateBtn")?.addEventListener("click", applySystemUpdate);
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

async function loadSystemVersion() {
  try {
    const info = await fetchJson("/api/system/version");
    const pill = byId("sysVersionPill");
    if (pill && info?.current_version) {
      pill.textContent = `当前版本 v${info.current_version}`;
      pill.title = `本地提交 ${info.local_commit || "--"} · 分支 ${info.branch || "main"}${info.dirty ? "（有未提交改动）" : ""}`;
    }
    const repoLink = byId("sysRepoLink");
    if (repoLink && info?.repo_url) repoLink.href = info.repo_url;
  } catch (_) {}
}

async function checkSystemUpdate() {
  const chkBtn = byId("sysCheckUpdateBtn");
  const updBtn = byId("sysApplyUpdateBtn");
  if (chkBtn) {
    chkBtn.disabled = true;
    chkBtn.textContent = "检查中...";
  }
  try {
    const d = await fetchJson("/api/system/check-update");
    const pill = byId("sysVersionPill");
    if (pill && d.current_version) pill.textContent = `当前版本 v${d.current_version}`;
    if (d.has_update) {
      if (updBtn) {
        updBtn.disabled = false;
        updBtn.classList.add("is-ready");
        updBtn.textContent = d.latest_tag ? `立即更新 (${d.latest_tag})` : "立即更新";
      }
      showSysNotice(d.message || "发现新版本，可点击「立即更新」", "update");
    } else {
      if (updBtn) {
        updBtn.disabled = true;
        updBtn.classList.remove("is-ready");
        updBtn.textContent = "立即更新";
      }
      showSysNotice(d.message || `当前已是最新版本 v${d.current_version}`, d.status === "unreachable" ? "warn" : "ok");
    }
  } catch (err) {
    showSysNotice(`检查更新失败：${err.message || err}`, "warn");
  } finally {
    if (chkBtn) {
      chkBtn.disabled = false;
      chkBtn.textContent = "检查更新";
    }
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
  const updBtn = byId("sysApplyUpdateBtn");
  if (!updBtn || updBtn.disabled) return;
  updBtn.disabled = true;
  updBtn.textContent = "更新中...";
  showSysNotice("正在从 GitHub 拉取更新并准备平滑重启...", "update");
  try {
    const { ok, data } = await postJson("/api/system/update", { restart: true });
    if (ok && data?.updated) {
      showSysNotice(data.message || "更新成功，正在重启服务...", "ok");
      await waitForServerBackOnline(data.current_version);
    } else if (ok) {
      updBtn.classList.remove("is-ready");
      updBtn.textContent = "立即更新";
      showSysNotice(data.message || "当前已是最新版本", "ok");
    } else {
      updBtn.disabled = false;
      updBtn.textContent = "立即更新";
      showSysNotice(data.message || "更新失败", "warn");
    }
  } catch (err) {
    updBtn.disabled = false;
    updBtn.textContent = "立即更新";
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

let _rdLatestDesk = null;
let _rdModalCtx = null;

const RD_PLAT_FEES = {
  BUFF: { label: "网易 BUFF", sellFee: 0.025, withdrawFee: 0.01 },
  YOUPIN: { label: "悠悠有品", sellFee: 0.020, withdrawFee: 0.01 },
  C5: { label: "C5GAME", sellFee: 0.020, withdrawFee: 0.01 },
};

function drawRealDeskEquityChart(desk) {
  const canvas = byId("rdEquityChart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, rect.width || 540);
  const h = Math.max(155, rect.height || 195);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pts = desk?.equity_curve || [];
  const theme = getThemeColors();
  const muted = theme.axis || "#8b95a7";
  const lineCol = theme.grid || "rgba(148,163,184,0.18)";
  if (!pts.length) {
    ctx.fillStyle = muted;
    ctx.font = "12px sans-serif";
    ctx.fillText("录入余额或确认成交后自动绘制真实总资产净值曲线", 18, h / 2);
    return;
  }

  const eqVals = pts.map((p) => Number(p.total_with_wallet ?? p.in_platform_equity ?? 0));
  const depVals = pts.map((p) => Number(p.total_deposited ?? 0));
  const allVals = [...eqVals, ...depVals];
  let lo = Math.min(...allVals);
  let hi = Math.max(...allVals);
  if (hi - lo < 10) {
    lo = Math.max(0, lo - 20);
    hi = hi + 20;
  } else {
    const pad = (hi - lo) * 0.12;
    lo = Math.max(0, lo - pad);
    hi += pad;
  }

  const padL = 56, padR = 16, padT = 16, padB = 26;
  const pw = Math.max(40, w - padL - padR);
  const ph = Math.max(40, h - padT - padB);
  const xAt = (i) => (pts.length <= 1 ? padL + pw / 2 : padL + (i / (pts.length - 1)) * pw);
  const yAt = (v) => padT + ph - ((v - lo) / Math.max(hi - lo, 1e-6)) * ph;

  ctx.strokeStyle = lineCol;
  ctx.lineWidth = 1;
  ctx.font = "10.5px monospace";
  ctx.fillStyle = muted;
  for (let g = 0; g <= 3; g++) {
    const gy = padT + (g / 3) * ph;
    const gv = hi - (g / 3) * (hi - lo);
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(w - padR, gy);
    ctx.stroke();
    ctx.fillText(`¥${gv.toFixed(0)}`, 4, gy + 3.5);
  }

  // Deposited capital baseline (dashed)
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.7)";
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  depVals.forEach((v, i) => {
    const x = xAt(i), y = yAt(v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  if (pts.length === 1) {
    ctx.moveTo(padL, yAt(depVals[0]));
    ctx.lineTo(w - padR, yAt(depVals[0]));
  }
  ctx.stroke();
  ctx.restore();

  // Total equity line + fill
  ctx.strokeStyle = "#3b82f6";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  eqVals.forEach((v, i) => {
    const x = xAt(i), y = yAt(v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  if (pts.length === 1) {
    ctx.moveTo(padL, yAt(eqVals[0]));
    ctx.lineTo(w - padR, yAt(eqVals[0]));
  }
  ctx.stroke();

  eqVals.forEach((v, i) => {
    if (pts.length <= 12 || i === 0 || i === pts.length - 1) {
      ctx.fillStyle = "#3b82f6";
      ctx.beginPath();
      ctx.arc(xAt(i), yAt(v), 3, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  ctx.fillStyle = muted;
  ctx.font = "10.5px monospace";
  ctx.fillText(String(pts[0].date || "").slice(5), padL, h - 7);
  if (pts.length > 1) {
    const lastLbl = String(pts[pts.length - 1].date || "").slice(5);
    ctx.fillText(lastLbl, w - padR - 36, h - 7);
  }
}

function openRdConfirmModal(ctx) {
  _rdModalCtx = ctx;
  const modal = byId("rdConfirmModal");
  if (!modal) return;
  const isBuy = ctx.action === "BUY";
  if (byId("rdModalTitle")) {
    byId("rdModalTitle").textContent = isBuy ? "确认真实买入成交（0% 买入费 · 启动 T+7）" : "确认真实卖出平仓（跨平台结算 · 回流 17 维样本）";
  }
  if (byId("rdModalSub")) {
    byId("rdModalSub").textContent = ctx.mode === "ticket"
      ? `回写 AI 指令单 #${ctx.ticketId} · 支持按官方 App 实际成交平台/单价微调`
      : `手工卖出已过 T+7 真实持仓 #${ctx.lotId} · 可任选三平台中净到手最高处成交`;
  }
  const box = byId("rdModalItemBox");
  if (box) {
    box.innerHTML = `
      <div class="steamdt-status-row"><span>饰品名称</span><b>${escapeHtml(itemName(ctx.itemId))}</b></div>
      <div class="steamdt-status-row"><span>英文原名</span><b class="mono" style="font-size:11px">${escapeHtml(ctx.itemId)}</b></div>
      ${!isBuy && ctx.buyPrice ? `<div class="steamdt-status-row"><span>原买入成本</span><b class="mono">${money(ctx.buyPrice)} × ${ctx.maxQty || ctx.qty}（原 ${escapeHtml(ctx.originPlat || ctx.platform)} 买）</b></div>` : ""}
    `;
  }
  if (byId("rdModalPlatform")) byId("rdModalPlatform").value = ctx.platform || "BUFF";
  if (byId("rdModalPrice")) byId("rdModalPrice").value = Number(ctx.price || 0).toFixed(2);
  if (byId("rdModalQty")) {
    byId("rdModalQty").value = String(ctx.qty || 1);
    byId("rdModalQty").max = !isBuy && ctx.maxQty ? String(ctx.maxQty) : "999";
  }
  if (byId("rdModalNote")) byId("rdModalNote").value = ctx.note || "";
  if (byId("rdModalNotice")) byId("rdModalNotice").style.display = "none";
  updateRdModalPreview();
  modal.classList.add("is-open");
}

function updateRdModalPreview() {
  const prev = byId("rdModalPreview");
  if (!prev || !_rdModalCtx) return;
  const plat = byId("rdModalPlatform")?.value || "BUFF";
  const px = Math.max(0, Number(byId("rdModalPrice")?.value || 0));
  const qty = Math.max(1, Math.floor(Number(byId("rdModalQty")?.value || 1)));
  const pmeta = RD_PLAT_FEES[plat] || RD_PLAT_FEES.BUFF;
  const curBal = Number(_rdLatestDesk?.balances?.[plat] || 0);
  const gross = px * qty;

  if (_rdModalCtx.action === "BUY") {
    const afterBal = curBal - gross;
    const unlockD = new Date(Date.now() + 7 * 86400 * 1000).toISOString().slice(0, 10);
    const shortWarn = afterBal < -1e-6
      ? `<div class="rd-preview-row is-down"><span>⚠ ${escapeHtml(pmeta.label)} 当前余额不足</span><b>差额 ${money(Math.abs(afterBal))}（请先充值或校准余额）</b></div>`
      : "";
    prev.innerHTML = `
      <div class="rd-preview-row"><span>买入总成本（买入 0% 手续费）</span><b class="mono">${money(gross)}</b></div>
      <div class="rd-preview-row"><span>${escapeHtml(pmeta.label)} 成交后可用余额</span><b class="mono ${afterBal < 0 ? "is-down" : ""}">${money(curBal)} → ${money(Math.max(0, afterBal))}</b></div>
      <div class="rd-preview-row"><span>CS2 T+7 冷却解锁日</span><b class="mono">${unlockD}（满 7 天可跨三平台择优卖出）</b></div>
      ${shortWarn}
    `;
  } else {
    const fee = Math.round(gross * pmeta.sellFee * 100) / 100;
    const netProc = Math.round((gross - fee) * 100) / 100;
    const buyUnit = Number(_rdModalCtx.buyPrice || 0);
    const costPart = Math.round(buyUnit * qty * 100) / 100;
    const netPnl = Math.round((netProc - costPart) * 100) / 100;
    const netRet = costPart > 0 ? netPnl / costPart : 0;
    const afterBal = curBal + netProc;
    prev.innerHTML = `
      <div class="rd-preview-row"><span>卖出毛成交额</span><b class="mono">${money(gross)}</b></div>
      <div class="rd-preview-row"><span>${escapeHtml(pmeta.label)} 卖出手续费 (${(pmeta.sellFee * 100).toFixed(1)}%)</span><b class="mono">-${money(fee)}</b></div>
      <div class="rd-preview-row"><span>卖后场内净到账（${escapeHtml(pmeta.label)} 余额）</span><b class="mono">${money(netProc)}（余额 → ${money(afterBal)}）</b></div>
      ${costPart > 0 ? `<div class="rd-preview-row"><span>本笔实盘扣费净盈亏</span><b class="mono ${netPnl >= 0 ? "is-up" : "is-down"}">${netPnl >= 0 ? "+" : ""}${money(netPnl)} (${signedPercent(netRet)})</b></div>` : ""}
    `;
  }
}

function renderRealDesk(desk) {
  if (!desk) return;
  _rdLatestDesk = desk;
  const s = desk.summary || {};
  const bal = desk.balances || {};
  const w = desk.wallet || {};
  const strat = desk.strategy || {};

  const cashVal = Number(s.total_cash || 0);
  const invVal = Number(s.inventory_value || 0);
  const walletVal = Number(s.wallet_balance ?? w.wallet_balance ?? 0);
  const totalWithWallet = Number(s.total_with_wallet_equity ?? (cashVal + invVal + walletVal));
  const totalDep = Number(s.total_deposited ?? w.total_deposited ?? 0);
  const grossBase = Math.max(cashVal + invVal + walletVal, 1e-6);
  const cashPct = Math.max(0, Math.min(100, (cashVal / grossBase) * 100));
  const invPct = Math.max(0, Math.min(100, (invVal / grossBase) * 100));
  const walletPct = Math.max(0, Math.min(100, (walletVal / grossBase) * 100));

  if (byId("rdTotalEquity")) byId("rdTotalEquity").textContent = money(totalWithWallet);
  if (byId("rdCashBar")) byId("rdCashBar").style.width = `${cashPct.toFixed(1)}%`;
  if (byId("rdInvBar")) byId("rdInvBar").style.width = `${invPct.toFixed(1)}%`;
  if (byId("rdWalletBarSeg")) byId("rdWalletBarSeg").style.width = `${walletPct.toFixed(1)}%`;
  if (byId("rdCashAsset")) byId("rdCashAsset").textContent = `${money(cashVal)} (${cashPct.toFixed(1)}%)`;
  if (byId("rdInvAsset")) byId("rdInvAsset").textContent = `${money(invVal)} (${invPct.toFixed(1)}%)`;
  if (byId("rdWalletAsset")) byId("rdWalletAsset").textContent = `${money(walletVal)} (${walletPct.toFixed(1)}%)`;
  if (byId("rdEquityFoot")) {
    byId("rdEquityFoot").textContent = `累计投入 ${money(totalDep)} · BUFF ${money(bal.BUFF)} / 悠悠 ${money(bal.YOUPIN)} / C5 ${money(bal.C5)}`;
  }

  // Net PnL & Cash-out PnL
  const inPnl = Number(s.in_platform_net_pnl || 0);
  const inRet = Number(s.in_platform_return || 0);
  const coPnl = Number(s.cash_out_net_pnl || 0);
  const coRet = Number(s.cash_out_return || 0);
  const pnlEl = byId("rdNetPnl");
  if (pnlEl) {
    pnlEl.textContent = `${inPnl >= 0 ? "+" : ""}${money(inPnl)}`;
    pnlEl.className = `kpi-value ${inPnl > 0 ? "is-up" : inPnl < 0 ? "is-down" : ""}`;
  }
  if (byId("rdTilePnl")) {
    byId("rdTilePnl").className = `kpi-tile ${inPnl > 0 ? "tone-up" : inPnl < 0 ? "tone-down" : ""}`;
  }
  if (byId("rdNetRetBadge")) byId("rdNetRetBadge").textContent = signedPercent(inRet);
  if (byId("rdRealizedFoot")) {
    byId("rdRealizedFoot").textContent = `已实现 ${money(s.realized_pnl)} · 持仓浮盈 ${money(s.unrealized_pnl)}`;
  }
  if (byId("rdAfterWithdrawLine")) {
    const coCls = coPnl > 0 ? "is-up" : coPnl < 0 ? "is-down" : "";
    byId("rdAfterWithdrawLine").innerHTML = `提现后净盈亏 <b class="${coCls}">${coPnl >= 0 ? "+" : ""}${money(coPnl)} (${signedPercent(coRet)})</b>`;
    byId("rdAfterWithdrawLine").title = `假设全部按最优平台卖出并全额提现至钱包预计到手 ${money(s.cash_out_with_wallet_equity)}（预估在仓卖出费 ${money(s.est_exit_sell_fee)} + 提现费 ${money(Number(s.est_inv_withdraw_fee || 0) + Number(s.est_cash_withdraw_fee || 0))}）`;
  }

  // Unlocked vs locked & fees
  if (byId("rdHoldCount")) byId("rdHoldCount").textContent = `${s.holding_count || 0} 笔持仓`;
  if (byId("rdUnlockedVal")) byId("rdUnlockedVal").textContent = money(s.unlocked_value || 0);
  if (byId("rdLockSplitFoot")) {
    byId("rdLockSplitFoot").textContent = `已解锁可卖 ${money(s.unlocked_value)} · T+7 锁定 ${money(s.locked_value)}`;
  }
  if (byId("rdFeeFoot")) {
    byId("rdFeeFoot").textContent = `已实付卖出费 ${money(s.total_fees_paid)} · 已付提现费 ${money(s.total_withdraw_fees_paid)}`;
  }

  // Pending tickets & win rate
  if (byId("rdPendingCount")) byId("rdPendingCount").textContent = `${s.pending_ticket_count || 0} 条`;
  if (byId("rdWinRateBadge")) {
    byId("rdWinRateBadge").textContent = s.win_rate == null
      ? `平仓 ${s.closed_sell_count || 0} 笔`
      : `胜率 ${percent(s.win_rate, 1)} (${s.closed_sell_count}笔)`;
  }
  if (byId("rdPendingFoot")) {
    byId("rdPendingFoot").textContent = `待买 ${s.pending_buy_count || 0} / 待卖 ${s.pending_sell_count || 0} · 累计成交 ${s.fill_count || 0} 笔`;
  }
  if (byId("rdCashOutFoot")) {
    byId("rdCashOutFoot").textContent = `全卖并提现含钱包预估到手 ${money(s.cash_out_with_wallet_equity ?? s.cash_out_equity)}`;
  }

  // Wallet bar
  if (byId("rdWalletBalance")) byId("rdWalletBalance").textContent = money(w.wallet_balance);
  if (byId("rdWalletDeposited")) byId("rdWalletDeposited").textContent = money(w.total_deposited);
  if (byId("rdWalletWithdrawn")) byId("rdWalletWithdrawn").textContent = money(w.total_withdrawn_net);
  if (byId("rdWalletFeesPaid")) byId("rdWalletFeesPaid").textContent = money(w.total_withdraw_fees_paid);

  const wlb = byId("rdWalletLedgerBody");
  if (wlb) {
    const wRows = w.ledger || [];
    wlb.innerHTML = wRows.length
      ? wRows.map((r) => {
          const isDep = r.type === "DEPOSIT";
          return `<tr>
            <td>${escapeHtml(r.date || "")}</td>
            <td><span class="pill ${isDep ? "pill-brand" : "pill-up"}" style="font-size:10px">${isDep ? "充值进场" : "提现出金"}</span></td>
            <td>${escapeHtml(r.platform_label || r.platform || "")}</td>
            <td class="is-num">${money(r.amount)}</td>
            <td class="is-num">${money(r.fee)}</td>
            <td class="is-num"><b>${money(r.net_amount)}</b></td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="6" class="table-empty">暂无钱包充提划转记录</td></tr>`;
  }

  // Balances & strategy inputs
  ["BUFF", "YOUPIN", "C5"].forEach((k) => {
    const el = byId(`rdBal${k}`);
    if (el && document.activeElement !== el) el.value = Number(bal[k] || 0).toFixed(2);
  });
  if (byId("rdStratTp") && document.activeElement !== byId("rdStratTp")) {
    byId("rdStratTp").value = Math.round(Number(strat.take_profit_pct ?? 0.12) * 100);
  }
  if (byId("rdStratSl") && document.activeElement !== byId("rdStratSl")) {
    byId("rdStratSl").value = Math.round(Number(strat.stop_loss_pct ?? 0.08) * 100);
  }
  if (byId("rdStratMaxW") && document.activeElement !== byId("rdStratMaxW")) {
    byId("rdStratMaxW").value = Math.round(Number(strat.max_single_weight ?? 0.30) * 100);
  }
  if (byId("rdStratMaxBuy") && document.activeElement !== byId("rdStratMaxBuy")) {
    byId("rdStratMaxBuy").value = Number(strat.max_buy_tickets ?? 6);
  }
  if (byId("rdStratDiversify")) byId("rdStratDiversify").checked = strat.diversify_tiers !== false;
  if (byId("rdStratCrossHint")) byId("rdStratCrossHint").checked = strat.allow_cross_deposit_hint !== false;

  // C5 API & Webhook masked status
  const c5 = desk.c5_api || {};
  const syncSuffix = desk.last_c5_sync_at ? ` · 最近同步 ${String(desk.last_c5_sync_at).slice(11, 19)}` : "";
  if (byId("rdC5StatusText")) {
    byId("rdC5StatusText").textContent = c5.configured
      ? `已加密 · ${c5.masked_key} (${c5.fingerprint})${syncSuffix}`
      : "未配置";
  }
  if (byId("rdC5ClearBtn")) byId("rdC5ClearBtn").disabled = !c5.configured;
  if (byId("rdC5TestBtn")) byId("rdC5TestBtn").disabled = !c5.configured;
  if (byId("rdC5SyncBtn")) byId("rdC5SyncBtn").disabled = !c5.configured;
  if (byId("rdC5SyncTopBtn")) byId("rdC5SyncTopBtn").disabled = !c5.configured;

  const wh = desk.webhook || {};
  if (byId("rdWhStatusText")) byId("rdWhStatusText").textContent = wh.configured ? `已加密 · ${wh.channel} (${wh.masked_url})` : "未配置";
  if (byId("rdWhClearBtn")) byId("rdWhClearBtn").disabled = !wh.configured;
  if (byId("rdWhTestBtn")) byId("rdWhTestBtn").disabled = !wh.configured;

  // Populate item datalist (with both Chinese and English searchable values)
  const dl = byId("rdItemDatalist");
  if (dl && !dl.children.length && state.items?.length) {
    dl.innerHTML = state.items.slice(0, 800).map((it) => {
      const zh = it.display_name || itemName(it.item_id);
      return `<option value="${escapeHtml(zh)}">${escapeHtml(it.item_id)}</option>`;
    }).join("");
  }

  // Pending tickets table
  const tb = byId("rdTicketsBody");
  if (tb) {
    const pts = desk.pending_tickets || [];
    tb.innerHTML = pts.length
      ? pts.map((t) => {
          const isBuy = t.action === "BUY";
          const tierBadge = t.price_tier_label ? `<span class="rd-tier-tag">${escapeHtml(t.price_tier_label)}</span>` : "";
          const crossHint = t.cross_hint ? `<span class="rd-route-hint">${escapeHtml(t.cross_hint)}</span>` : "";
          return `<tr>
            <td><span class="pill ${isBuy ? "pill-brand" : "pill-up"}">${isBuy ? "买入" : "卖出"}</span></td>
            <td><strong>${escapeHtml(t.platform_label || t.platform)}</strong></td>
            <td>
              <span class="clickable-item" data-rd-item="${escapeHtml(t.item_id)}" title="${escapeHtml(t.item_id)}">${escapeHtml(itemName(t.item_id))}</span>${tierBadge}
              <button type="button" class="ap-inline-link" data-rd-copy="${escapeHtml(t.item_id)}" title="复制英文原名">复制</button>
            </td>
            <td class="is-num">${money(t.suggested_price)}</td>
            <td class="is-num">${t.qty}</td>
            <td class="is-num ${Number(t.est_net_return) >= 0 ? "is-up" : "is-down"}"><b>${signedPercent(t.est_net_return)}</b></td>
            <td style="max-width:310px;white-space:normal"><span class="card-sub">${escapeHtml(t.reason || "")}</span>${crossHint}</td>
            <td style="white-space:nowrap">
              ${t.search_url ? `<a class="btn btn-ghost" style="height:24px;padding:0 7px;font-size:11px;text-decoration:none;display:inline-flex;align-items:center" href="${escapeHtml(t.search_url)}" target="_blank" rel="noopener">打开平台</a>` : ""}
              <button type="button" class="btn btn-primary" style="height:24px;padding:0 8px;font-size:11px" data-rd-confirm="${escapeHtml(t.ticket_id)}">我已成交</button>
              <button type="button" class="btn btn-ghost" style="height:24px;padding:0 7px;font-size:11px" data-rd-cancel="${escapeHtml(t.ticket_id)}">忽略</button>
            </td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="8" class="table-empty">暂无待执行指令单；填写或同步余额后点击右上角「生成今日交易指令单」</td></tr>`;
    tb.querySelectorAll("[data-rd-item]").forEach((el) => {
      el.addEventListener("click", () => jumpToItem(el.dataset.rdItem));
    });
    tb.querySelectorAll("[data-rd-copy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        navigator.clipboard?.writeText(btn.dataset.rdCopy || "");
        setStatus(`已复制：${btn.dataset.rdCopy}`);
      });
    });
    tb.querySelectorAll("[data-rd-confirm]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = (desk.pending_tickets || []).find((x) => x.ticket_id === btn.dataset.rdConfirm);
        if (!t) return;
        const origLot = t.lot_id ? (desk.holdings || []).find((h) => h.lot_id === t.lot_id) : null;
        openRdConfirmModal({
          mode: "ticket",
          ticketId: t.ticket_id,
          action: t.action,
          itemId: t.item_id,
          platform: t.platform,
          originPlat: t.origin_platform || origLot?.platform || t.platform,
          price: t.suggested_price,
          qty: t.qty,
          maxQty: origLot ? origLot.qty : 999,
          buyPrice: origLot ? origLot.buy_price : 0,
          note: "",
        });
      });
    });
    tb.querySelectorAll("[data-rd-cancel]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const { ok, data } = await postJson("/api/real-desk/tickets/cancel", { ticket_id: btn.dataset.rdCancel });
        if (ok && data?.desk) renderRealDesk(data.desk);
      });
    });
  }

  // Holdings table
  const hb = byId("rdHoldingsBody");
  if (hb) {
    const hs = desk.holdings || [];
    hb.innerHTML = hs.length
      ? hs.map((h) => {
          const netSellPnl = Number(h.est_net_sell_pnl ?? h.unrealized_pnl ?? 0);
          const netSellRet = Number(h.est_net_sell_return ?? h.unrealized_return ?? 0);
          const rawU = Number(h.unrealized_pnl || 0);
          const status = h.unlocked
            ? `<span class="pill pill-up">可跨平台卖</span>`
            : `<span class="pill pill-warn">T+7 锁 ${h.days_to_unlock}天</span>`;
          const tierTag = h.price_tier_label ? `<span class="rd-tier-tag">${escapeHtml(h.price_tier_label)}</span>` : "";
          const bestSp = h.best_sell_platform || h.platform;
          const bestSpLbl = h.best_sell_platform_label || h.platform_label || bestSp;
          const crossBadge = bestSp !== h.platform ? ` <span class="plat-badge plat-badge-sell">优选</span>` : "";
          return `<tr>
            <td><strong>${escapeHtml(h.platform_label || h.platform)}</strong></td>
            <td><span class="clickable-item" data-rd-item="${escapeHtml(h.item_id)}" title="${escapeHtml(h.item_id)}">${escapeHtml(itemName(h.item_id))}</span>${tierTag}</td>
            <td>${escapeHtml(h.buy_date)}</td>
            <td>${escapeHtml(h.unlock_date)}</td>
            <td>${status}</td>
            <td class="is-num">${h.qty} × ${money(h.buy_price)}</td>
            <td class="is-num">${money(h.cost_basis)}</td>
            <td><strong>${escapeHtml(bestSpLbl)}</strong>${crossBadge} · <span class="mono">${money(h.mark_price)}</span></td>
            <td class="is-num ${netSellPnl >= 0 ? "is-up" : "is-down"}" title="未扣卖出费毛浮盈：${rawU >= 0 ? "+" : ""}${money(rawU)}">
              <b>${netSellPnl >= 0 ? "+" : ""}${money(netSellPnl)} (${signedPercent(netSellRet)})</b>
            </td>
            <td style="white-space:nowrap">
              ${h.search_url ? `<a class="btn btn-ghost" style="height:23px;padding:0 6px;font-size:10.5px;text-decoration:none;display:inline-flex;align-items:center" href="${escapeHtml(h.search_url)}" target="_blank" rel="noopener">去挂售</a>` : ""}
              ${h.unlocked ? `<button type="button" class="btn btn-primary" style="height:23px;padding:0 7px;font-size:10.5px" data-rd-sell="${escapeHtml(h.lot_id)}">卖出</button>` : ""}
              <button type="button" class="btn btn-ghost" style="height:23px;padding:0 7px;font-size:10.5px" data-rd-del="${escapeHtml(h.lot_id)}">删除</button>
            </td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="10" class="table-empty">暂无真实持仓记录</td></tr>`;
    hb.querySelectorAll("[data-rd-item]").forEach((el) => {
      el.addEventListener("click", () => jumpToItem(el.dataset.rdItem));
    });
    hb.querySelectorAll("[data-rd-sell]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const h = (desk.holdings || []).find((x) => x.lot_id === btn.dataset.rdSell);
        if (!h) return;
        openRdConfirmModal({
          mode: "holding_sell",
          lotId: h.lot_id,
          action: "SELL",
          itemId: h.item_id,
          platform: h.best_sell_platform || h.platform,
          originPlat: h.platform,
          price: h.mark_price,
          qty: h.qty,
          maxQty: h.qty,
          buyPrice: h.buy_price,
          note: h.best_sell_platform && h.best_sell_platform !== h.platform
            ? `原 ${h.platform} 买 → 跨平台转 ${h.best_sell_platform} 卖`
            : "",
        });
      });
    });
    hb.querySelectorAll("[data-rd-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!confirm("仅删除此条误录持仓（同步退回当时计入的存量本金基数，不修改平台现金与已实现盈亏）？")) return;
        const { ok, data } = await postJson("/api/real-desk/holdings/delete", { lot_id: btn.dataset.rdDel });
        if (ok && data?.desk) renderRealDesk(data.desk);
      });
    });
  }

  // Real confirmed fills table
  const fb = byId("rdFillsBody");
  if (fb) {
    const fills = desk.fills || [];
    fb.innerHTML = fills.length
      ? fills.map((f) => {
          const isBuy = f.action === "BUY";
          const pnl = Number(f.pnl || 0);
          return `<tr>
            <td>${escapeHtml(f.date || "")}</td>
            <td><span class="pill ${isBuy ? "pill-brand" : "pill-up"}" style="font-size:10px">${isBuy ? "买入" : "卖出"}</span></td>
            <td>${escapeHtml(f.platform || "")}</td>
            <td title="${escapeHtml(f.note || "")}">${escapeHtml(itemName(f.item_id || ""))}</td>
            <td class="is-num">${f.qty ?? 1}</td>
            <td class="is-num">${money(f.price)}</td>
            <td class="is-num">${money(f.fee)}</td>
            <td class="is-num ${pnl >= 0 ? "is-up" : "is-down"}">${isBuy ? "--" : `${pnl >= 0 ? "+" : ""}${money(pnl)}`}</td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="8" class="table-empty">暂无已确认的真实成交记录</td></tr>`;
  }

  drawRealDeskEquityChart(desk);
}

async function loadRealDesk() {
  try {
    const res = await fetchJson("/api/real-desk/status");
    if (res?.desk) renderRealDesk(res.desk);
  } catch (err) {
    renderBanner("rdMessage", "读取真实账户失败", err.message || String(err));
  }
}

function readRdStrategyPayload() {
  return {
    take_profit_pct: Number(byId("rdStratTp")?.value || 12),
    stop_loss_pct: Number(byId("rdStratSl")?.value || 8),
    max_single_weight: Number(byId("rdStratMaxW")?.value || 30),
    max_buy_tickets: Number(byId("rdStratMaxBuy")?.value || 6),
    diversify_tiers: Boolean(byId("rdStratDiversify")?.checked),
    allow_cross_deposit_hint: Boolean(byId("rdStratCrossHint")?.checked),
  };
}

function initRealDeskEvents() {
  byId("rdRefreshBtn")?.addEventListener("click", loadRealDesk);
  byId("rdJumpWalletBtn")?.addEventListener("click", () => {
    byId("rdWalletBar")?.scrollIntoView({ behavior: "smooth", block: "center" });
    byId("rdWalletAmount")?.focus();
  });

  // Wallet deposit / withdraw
  byId("rdWalletFillCashBtn")?.addEventListener("click", () => {
    const plat = byId("rdWalletPlat")?.value || "BUFF";
    const cur = Number(_rdLatestDesk?.balances?.[plat] || 0);
    if (byId("rdWalletAmount")) byId("rdWalletAmount").value = cur.toFixed(2);
  });
  const doRdWalletTransfer = async (direction) => {
    const plat = byId("rdWalletPlat")?.value || "BUFF";
    const amt = Number(byId("rdWalletAmount")?.value || 0);
    if (!(amt > 0)) {
      renderBanner("rdMessage", "请输入有效划转金额", "充入或提现金额必须大于 0。");
      return;
    }
    const { ok, data } = await postJson("/api/real-desk/wallet/transfer", { direction, platform: plat, amount: amt });
    if (ok && data?.desk) {
      renderRealDesk(data.desk);
      if (byId("rdWalletAmount")) byId("rdWalletAmount").value = "";
      renderBanner(
        "rdMessage",
        direction === "deposit" ? "充值已记入真实平台余额（0% 手续费）" : "提现已划入外部钱包（实扣 1.0% 提现费）",
        direction === "deposit"
          ? `已向 ${plat} 充入 ${money(amt)}，总资产与本金基数已同步更新。`
          : `已从 ${plat} 提现 ${money(amt)} 至外部钱包，提现后总资产严格守恒。`,
      );
    } else {
      renderBanner("rdMessage", "资金划转失败", data?.error || "请检查平台可用余额");
    }
  };
  byId("rdWalletDepositBtn")?.addEventListener("click", () => doRdWalletTransfer("deposit"));
  byId("rdWalletWithdrawBtn")?.addEventListener("click", () => doRdWalletTransfer("withdraw"));

  // Balances calibration
  byId("rdSaveBalancesBtn")?.addEventListener("click", async () => {
    const balances = {
      BUFF: Number(byId("rdBalBUFF")?.value || 0),
      YOUPIN: Number(byId("rdBalYOUPIN")?.value || 0),
      C5: Number(byId("rdBalC5")?.value || 0),
    };
    const { ok, data } = await postJson("/api/real-desk/balances", { balances, sync_capital: true });
    if (ok && data?.desk) {
      renderRealDesk(data.desk);
      setStatus("三平台真实余额已校准");
    }
  });

  // Strategy save & ticket generate / clear
  byId("rdSaveStratBtn")?.addEventListener("click", async () => {
    const { ok, data } = await postJson("/api/real-desk/strategy", readRdStrategyPayload());
    if (ok && data?.desk) {
      renderRealDesk(data.desk);
      setStatus("真实账户风控与分档策略参数已保存");
    }
  });
  byId("rdClearTicketsBtn")?.addEventListener("click", async () => {
    const { ok, data } = await postJson("/api/real-desk/tickets/clear", {});
    if (ok && data?.desk) {
      renderRealDesk(data.desk);
      setStatus("已清空待办指令单");
    }
  });
  byId("rdGenerateBtn")?.addEventListener("click", async () => {
    const btn = byId("rdGenerateBtn");
    if (btn) btn.disabled = true;
    try {
      const strat = readRdStrategyPayload();
      const { ok, data } = await postJson("/api/real-desk/tickets/generate", {
        max_buy_tickets: strat.max_buy_tickets,
        strategy: strat,
      });
      if (ok && data?.desk) {
        renderRealDesk(data.desk);
        const cnt = data.desk.summary?.pending_ticket_count || 0;
        setStatus(`已按各平台可用余额与 5 档分散策略更新指令单（待执行 ${cnt} 条）`);
        if (cnt === 0 && Number(data.desk.summary?.total_cash || 0) <= 0 && Number(data.desk.summary?.unlocked_value || 0) <= 0) {
          renderBanner("rdMessage", "当前无可用平台余额或已解锁持仓", "请先在上方输入/充值各平台真实可用余额，或录入已过 T+7 的持仓后再生成指令单。");
        }
      } else {
        renderBanner("rdMessage", "生成指令单失败", data?.error || "未知错误");
      }
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // Holdings manual add & CSV batch import
  byId("rdToggleCsvBtn")?.addEventListener("click", () => {
    const box = byId("rdCsvImportBox");
    if (box) box.style.display = box.style.display === "none" ? "block" : "none";
  });
  byId("rdCancelCsvBtn")?.addEventListener("click", () => {
    const box = byId("rdCsvImportBox");
    if (box) box.style.display = "none";
  });
  byId("rdImportCsvBtn")?.addEventListener("click", async () => {
    const txt = byId("rdCsvTextarea")?.value || "";
    const { ok, data } = await postJson("/api/real-desk/holdings/import", { csv_text: txt });
    if (ok && data?.desk) {
      renderRealDesk(data.desk);
      if (byId("rdCsvTextarea")) byId("rdCsvTextarea").value = "";
      if (byId("rdCsvImportBox")) byId("rdCsvImportBox").style.display = "none";
      renderBanner("rdMessage", "批量导入持仓成功", `已导入 ${data.imported_count || 0} 条真实持仓并启动 T+7 解锁追踪。`);
    } else {
      renderBanner("rdMessage", "批量导入失败", data?.error || "请检查 CSV 列格式");
    }
  });
  byId("rdAddHoldingBtn")?.addEventListener("click", async () => {
    const { ok, data } = await postJson("/api/real-desk/holdings/add", {
      platform: byId("rdAddPlat")?.value || "BUFF",
      item_id: byId("rdAddItem")?.value || "",
      qty: Number(byId("rdAddQty")?.value || 1),
      buy_price: Number(byId("rdAddPrice")?.value || 0),
      buy_date: byId("rdAddDate")?.value || "",
      deduct_cash: Boolean(byId("rdAddDeductCash")?.checked),
    });
    if (ok && data?.desk) {
      renderRealDesk(data.desk);
      if (byId("rdAddItem")) byId("rdAddItem").value = "";
      if (byId("rdAddPrice")) byId("rdAddPrice").value = "";
      setStatus("真实持仓已录入（已自动对齐中文名并捕获 17 维特征）");
    } else {
      renderBanner("rdMessage", "录入持仓失败", data?.error || "请检查输入");
    }
  });

  // Broker CSV read-only reconcile & idempotent import
  byId("rdBrokerTplBtn")?.addEventListener("click", async () => {
    try {
      const d = await fetchJson("/api/real-desk/reconcile/template");
      if (byId("rdBrokerCsv") && d?.template) {
        byId("rdBrokerCsv").value = d.template;
        setStatus("已填入平台成交 CSV 标准表头模板");
      }
    } catch (err) {
      renderBanner("rdBrokerResult", "获取模板失败", err.message || String(err));
    }
  });
  byId("rdReconcileBtn")?.addEventListener("click", async () => {
    const csv = byId("rdBrokerCsv")?.value || "";
    if (!csv.trim()) return renderBanner("rdBrokerResult", "请先粘贴平台成交 CSV", "可点击「填入表头模板」查看列名格式。");
    const { ok, data } = await postJson("/api/real-desk/reconcile", { csv });
    if (!ok || !data?.reconcile) {
      renderBanner("rdBrokerResult", "对账失败", data?.error || "请检查 CSV 格式");
      return;
    }
    const r = data.reconcile;
    const s = r.summary || {};
    const banner = byId("rdBrokerResult");
    if (banner) {
      banner.style.display = "block";
      banner.classList.remove("is-profit", "is-good");
      if (r.ok) banner.classList.add("is-good");
      const lines = [
        `匹配 ${s.matched ?? 0} 笔 · 差异 ${s.mismatches ?? 0} 笔 · CSV 重复 ${s.duplicates ?? 0} 行 · 仅平台有 ${s.unmatched_broker ?? 0} 笔 · 仅账户有 ${s.missing_in_broker ?? 0} 笔 · 持仓溯源异常 ${s.holding_issues ?? 0} 笔`,
      ];
      if (r.mismatches?.length) lines.push(`超差明细：${r.mismatches.slice(0, 3).map((m) => `第${m.row}行 价差¥${m.price_diff ?? 0}/费差¥${m.fee_diff ?? 0}`).join("；")}`);
      if (r.parse_errors?.length) lines.push(`解析错误：${r.parse_errors.length} 行`);
      banner.innerHTML = `<strong>${r.ok ? "对账通过（只读，未修改账户）" : "发现对账差异（只读，未修改账户）"}</strong><ul>${lines.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}</ul>`;
    }
  });
  const runBrokerImport = async (applyFlag) => {
    const csv = byId("rdBrokerCsv")?.value || "";
    if (!csv.trim()) return renderBanner("rdBrokerResult", "请先粘贴平台成交 CSV", "可点击「填入表头模板」查看列名格式。");
    const update_balances = Boolean(byId("rdBrokerUpdateBal")?.checked);
    if (applyFlag && !confirm("确认把校验通过的新成交幂等回写真实账户账本？")) return;
    const { ok, data } = await postJson("/api/real-desk/broker-import", { csv, apply: applyFlag, update_balances });
    const bi = data?.broker_import;
    if (data?.desk) renderRealDesk(data.desk);
    const banner = byId("rdBrokerResult");
    if (!banner) return;
    if (!bi) {
      renderBanner("rdBrokerResult", applyFlag ? "回写失败" : "预览失败", data?.error || "请检查 CSV 格式");
      return;
    }
    const s = bi.summary || {};
    banner.style.display = "block";
    banner.classList.remove("is-profit", "is-good");
    if (bi.ok && bi.applied) banner.classList.add("is-profit");
    else if (bi.ok) banner.classList.add("is-good");
    const notes = [
      `新增 ${s.new_fills ?? 0} 笔（买 ${s.new_buys ?? 0} / 卖 ${s.new_sells ?? 0}）· 关联已有手工记录 ${s.matched_existing ?? 0} 笔 · 跳过已导入 ${s.already_imported ?? 0} 笔 · CSV 重复 ${bi.duplicates?.length ?? 0} 行 · 解析错误 ${bi.parse_errors?.length ?? 0} 行`,
      `预计影响：现金 ${money(s.cash_delta ?? 0)} · 已实现盈亏 ${money(s.realized_pnl_delta ?? 0)} · 手续费 ${money(s.fees_delta ?? 0)} · 持仓批次 ${s.holdings_before ?? 0} → ${s.holdings_after ?? 0}`,
    ];
    if (bi.issues?.length) notes.push(`阻断问题：${bi.issues.slice(0, 3).map((x) => `第${x.row}行 ${x.detail}`).join("；")}`);
    if (bi.warnings?.length) notes.push(`提示告警：${bi.warnings.slice(0, 3).map((x) => `第${x.row}行 ${x.detail}`).join("；")}`);
    const title = bi.applied
      ? "已完成幂等回写并同步训练日志"
      : bi.ok
        ? "导入预览通过（未修改账户，可点击「确认幂等回写」）"
        : "存在阻断问题，账户未做任何修改";
    banner.innerHTML = `<strong>${escapeHtml(title)}</strong><ul>${notes.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}</ul>`;
  };
  byId("rdBrokerPreviewBtn")?.addEventListener("click", () => runBrokerImport(false));
  byId("rdBrokerApplyBtn")?.addEventListener("click", () => runBrokerImport(true));

  // C5 Official OpenAPI save / test / sync / clear
  byId("rdC5SaveBtn")?.addEventListener("click", async () => {
    const kEl = byId("rdC5AppKey"), sEl = byId("rdC5AppSecret");
    const { ok, data } = await postJson("/api/real-desk/c5/config", { app_key: kEl?.value || "", app_secret: sEl?.value || "" });
    if (kEl) kEl.value = "";
    if (sEl) sEl.value = "";
    if (ok && data?.desk) {
      renderRealDesk(data.desk);
      setStatus("C5 官方 OpenAPI 密钥已 AES-256-GCM 加密保存");
    } else {
      renderBanner("rdMessage", "保存 C5 密钥失败", data?.error || "未知错误");
    }
  });
  byId("rdC5TestBtn")?.addEventListener("click", async () => {
    const { ok, data } = await postJson("/api/real-desk/c5/test", {});
    renderBanner(
      "rdMessage",
      ok ? "C5GAME 官方 OpenAPI 连通成功" : "C5GAME 官方接口测试未通过",
      ok ? `官方接口只读返回当前 C5 账户可用余额：${money(data.balance)}。` : (data?.error || "请核对 C5 app-key 及开放平台 IP 白名单"),
    );
  });
  const doSyncC5 = async () => {
    const { ok, data } = await postJson("/api/real-desk/c5/sync", {});
    if (data?.desk) renderRealDesk(data.desk);
    renderBanner(
      "rdMessage",
      ok ? "已从 C5GAME 官方接口同步真实余额" : "同步 C5 余额失败",
      ok ? `C5GAME 最新真实可用余额 ${money(data.balance)} 已写入账本。` : (data?.error || "请先配置有效的 C5 官方 app-key"),
    );
  };
  byId("rdC5SyncBtn")?.addEventListener("click", doSyncC5);
  byId("rdC5SyncTopBtn")?.addEventListener("click", doSyncC5);
  byId("rdC5ClearBtn")?.addEventListener("click", async () => {
    if (!confirm("确认清除本地加密的 C5GAME OpenAPI 密钥？")) return;
    const { ok, data } = await postJson("/api/real-desk/c5/delete", {});
    if (ok && data?.desk) renderRealDesk(data.desk);
  });

  // Webhook save / test / clear
  byId("rdWhSaveBtn")?.addEventListener("click", async () => {
    const uEl = byId("rdWhUrl");
    const { ok, data } = await postJson("/api/real-desk/webhook/config", { url: uEl?.value || "", channel: byId("rdWhChannel")?.value || "feishu" });
    if (uEl) uEl.value = "";
    if (ok && data?.desk) {
      renderRealDesk(data.desk);
      setStatus("通知 Webhook 已加密保存");
    } else {
      renderBanner("rdMessage", "保存 Webhook 失败", data?.error || "未知错误");
    }
  });
  byId("rdWhTestBtn")?.addEventListener("click", async () => {
    const { ok, data } = await postJson("/api/real-desk/webhook/test", {});
    renderBanner("rdMessage", ok ? "Webhook 测试发送成功" : "Webhook 测试失败", ok ? "请查看手机/机器人消息。" : (data?.error || "请检查地址"));
  });
  byId("rdWhClearBtn")?.addEventListener("click", async () => {
    const { ok, data } = await postJson("/api/real-desk/webhook/delete", {});
    if (ok && data?.desk) renderRealDesk(data.desk);
  });

  // Execution confirmation modal events
  const modal = byId("rdConfirmModal");
  const closeRdModal = () => {
    modal?.classList.remove("is-open");
    _rdModalCtx = null;
  };
  byId("rdModalCloseBtn")?.addEventListener("click", closeRdModal);
  byId("rdModalCancelBtn")?.addEventListener("click", closeRdModal);
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) closeRdModal();
  });
  ["rdModalPlatform", "rdModalPrice", "rdModalQty"].forEach((id) => {
    byId(id)?.addEventListener("input", updateRdModalPreview);
    byId(id)?.addEventListener("change", updateRdModalPreview);
  });
  byId("rdModalSubmitBtn")?.addEventListener("click", async () => {
    if (!_rdModalCtx) return;
    const plat = byId("rdModalPlatform")?.value || "BUFF";
    const px = Number(byId("rdModalPrice")?.value || 0);
    const qty = Math.max(1, Math.floor(Number(byId("rdModalQty")?.value || 1)));
    const note = byId("rdModalNote")?.value || "";
    const notice = byId("rdModalNotice");
    if (!(px > 0)) {
      if (notice) {
        notice.style.display = "block";
        notice.textContent = "实际成交单价必须大于 0";
      }
      return;
    }
    const url = _rdModalCtx.mode === "ticket" ? "/api/real-desk/tickets/confirm" : "/api/real-desk/holdings/sell";
    const payload = _rdModalCtx.mode === "ticket"
      ? { ticket_id: _rdModalCtx.ticketId, actual_price: px, actual_qty: qty, actual_platform: plat, note }
      : { lot_id: _rdModalCtx.lotId, actual_price: px, actual_qty: qty, actual_platform: plat, note };
    const btn = byId("rdModalSubmitBtn");
    if (btn) btn.disabled = true;
    try {
      const { ok, data } = await postJson(url, payload);
      if (ok && data?.desk) {
        closeRdModal();
        renderRealDesk(data.desk);
        renderBanner(
          "rdMessage",
          "真实成交已回写账本并归档 17 维训练库",
          `已按 ${plat} × ${qty} 件 @ ${money(px)} 更新平台余额、持仓与净盈亏。`,
        );
      } else if (notice) {
        notice.style.display = "block";
        notice.textContent = data?.error || "回写失败，请检查余额或 T+7 状态";
      }
    } finally {
      if (btn) btn.disabled = false;
    }
  });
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
      byId("navMoreBtn")?.setAttribute("aria-expanded", "false");
      byId("sysMenuBtn")?.setAttribute("aria-expanded", "false");
      menu.hidden = !willOpen;
      btn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    });
  };
  _bindPop("navMoreBtn", "navMoreMenu");
  _bindPop("sysMenuBtn", "sysPopover");
  document.addEventListener("click", (e) => {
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
