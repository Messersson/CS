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

const AI_CURVE_COLORS = ["#f472b6", "#38bdf8", "#fbbf24", "#a78bfa", "#34d399", "#fb7185"];

function _activeAiCurvesFor(itemId, horizon) {
  const out = [];
  const multi = state.aiForecasts && state.aiForecasts.item_id === itemId && Number(state.aiForecasts.horizon) === Number(horizon)
    ? (state.aiForecasts.list || [])
    : [];
  if (multi.length) {
    multi.forEach((entry, idx) => {
      const pts = entry.forecast_curve || [];
      if (pts.length) {
        out.push({
          label: entry.label || entry.provider_name || `AI-${idx + 1}`,
          color: AI_CURVE_COLORS[idx % AI_CURVE_COLORS.length],
          pts,
          isConsensus: false,
        });
      }
    });
    const cons = state.aiForecasts.consensus;
    if (cons && (cons.forecast_curve || []).length && multi.length >= 2) {
      out.push({
        label: "均值共识",
        color: "#f8fafc",
        pts: cons.forecast_curve,
        isConsensus: true,
      });
    }
    return out;
  }
  const single = state.aiForecast && state.aiForecast.item_id === itemId && Number(state.aiForecast.horizon) === Number(horizon)
    ? (state.aiForecast.forecast_curve || [])
    : [];
  if (single.length) {
    out.push({
      label: state.aiForecast.label || state.aiForecast.provider_name || "AI",
      color: AI_CURVE_COLORS[0],
      pts: single,
      isConsensus: false,
    });
  }
  return out;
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
  _activeAiCurvesFor(state.data?.item_id, state.data?.horizon).forEach((c) => {
    c.pts.forEach((pt, idx) => {
      const gi = s.histLen + idx;
      if (gi >= lo && gi <= hi) vals.push(Number(pt.price));
    });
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

  // AI LLM Forecast overlay curves (supports multi-model colored dashed curves + consensus)
  const aiCurves = _activeAiCurvesFor(payload.item_id, payload.horizon);
  aiCurves.forEach((c) => {
    ctx.strokeStyle = c.color;
    ctx.lineWidth = c.isConsensus ? 2.8 : 2.2;
    ctx.setLineDash(c.isConsensus ? [9, 4] : [5, 4]);
    ctx.beginPath();
    ctx.moveTo(xAt(s.histLen - 1), yAt(anchorP));
    c.pts.forEach((pt, idx) => ctx.lineTo(xAt(s.histLen + idx), yAt(Number(pt.price))));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = c.color;
    c.pts.forEach((pt, idx) => {
      const x = xAt(s.histLen + idx);
      const y = yAt(Number(pt.price));
      ctx.beginPath();
      ctx.arc(x, y, c.isConsensus ? 3.0 : 2.4, 0, Math.PI * 2);
      ctx.fill();
    });
    const lastIdx = c.pts.length - 1;
    if (lastIdx >= 0) {
      const lx = Math.min(PAD.left + plotW - 4, xAt(s.histLen + lastIdx) + 4);
      const ly = yAt(Number(c.pts[lastIdx].price)) + 3;
      ctx.font = "600 10.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(c.label, lx, ly - 6);
    }
  });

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
  aiCurves.forEach((c) => {
    ctx.fillStyle = c.color;
    const tag = `◆ ${c.label}`;
    ctx.fillText(tag, lx, 16);
    lx += tag.length * 9 + 14;
  });
  if (hist30mCurves.length) {
    ctx.fillStyle = "#facc15";
    ctx.fillText(`⋯ 历史30m(${hist30mCurves.length})`, lx, 16);
  }

  if (chartState.hoverIdx !== null && chartState.hoverIdx < s.totalLen) {
    const hi = chartState.hoverIdx;
    const dStr = s.dates[hi] || "";
    const primaryAiCurve = aiCurves.find((c) => c.isConsensus)?.pts || aiCurves[0]?.pts || [];
    const aiPt = hi >= s.histLen ? primaryAiCurve[hi - s.histLen] : null;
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

