/* ===========================================================================
   Render Forecast Payload Across Overview / Flow / Models
   =========================================================================== */

function renderAiPredictCard(af) {
  const card = byId("aiPredictCard");
  if (!card) return;
  const multi = state.aiForecasts && state.aiForecasts.item_id === state.data?.item_id && Number(state.aiForecasts.horizon) === Number(state.data?.horizon)
    ? state.aiForecasts
    : null;
  if (!af && !multi) {
    card.style.display = "none";
    return;
  }
  const activeEntry = multi ? (multi.activeEntry || multi.consensus || multi.list?.[0]) : af;
  if (!activeEntry || (activeEntry.item_id && activeEntry.item_id !== state.data?.item_id)) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  const tabsEl = byId("aiRepTabs");
  if (tabsEl) {
    if (multi && (multi.list || []).length >= 2) {
      tabsEl.hidden = false;
      const tabItems = [];
      if (multi.consensus) {
        tabItems.push({
          key: "__consensus__",
          label: `均值共识 (${multi.list.length})`,
          color: "#f8fafc",
          entry: multi.consensus,
        });
      }
      multi.list.forEach((entry, idx) => {
        tabItems.push({
          key: String(entry.profile_id || idx),
          label: `${entry.label || entry.provider_name || `AI-${idx + 1}`}${entry.model ? ` · ${entry.model}` : ""}`,
          color: AI_CURVE_COLORS[idx % AI_CURVE_COLORS.length],
          entry,
        });
      });
      const curKey = multi.activeKey || "__consensus__";
      tabsEl.innerHTML = tabItems
        .map((t) => `<button type="button" class="ai-rep-tab${t.key === curKey ? " is-active" : ""}" data-ai-rep-tab="${escapeHtml(t.key)}"><span class="ai-multi-dot" style="background:${t.color}"></span>${escapeHtml(t.label)}</button>`)
        .join("");
      tabsEl.querySelectorAll("[data-ai-rep-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const picked = tabItems.find((t) => t.key === btn.dataset.aiRepTab);
          if (!picked) return;
          multi.activeKey = picked.key;
          multi.activeEntry = picked.entry;
          renderAiPredictCard(picked.entry);
        });
      });
    } else {
      tabsEl.hidden = true;
      tabsEl.innerHTML = "";
    }
  }
  const failEl = byId("aiRepFailed");
  if (failEl) {
    const failed = multi?.failed || [];
    if (failed.length) {
      failEl.hidden = false;
      failEl.textContent = `部分模型调用失败：${failed.map((f) => `${f.label || f.model}（${f.error}）`).join("；")}`;
    } else {
      failEl.hidden = true;
      failEl.textContent = "";
    }
  }
  const show = activeEntry;
  const actMap = { BUY: "建议买入", HOLD: "观望等待", SELL: "谨慎回避/减仓" };
  const who = [show.label || show.provider_name, show.model].filter(Boolean).join(" / ");
  byId("aiRepTitle").textContent = `✦ ${itemName(state.data?.item_id)} · AI ${state.data?.horizon}日走势研判`;
  byId("aiRepSub").textContent = `${who || "AI 大模型"} · ${show.summary || ""}`;
  byId("aiRepAttitude").textContent = `主力：${show.smart_money_attitude || "中性观望"}`;
  const actEl = byId("aiRepAction");
  if (actEl) {
    actEl.textContent = actMap[show.action] || show.action || "--";
    actEl.className = show.action === "BUY" ? "is-up" : show.action === "SELL" ? "is-down" : "";
  }
  byId("aiRepTarget").textContent = `${money(show.target_price)} (${signedPercent(show.expected_return)})`;
  const netEl = byId("aiRepNet");
  if (netEl) {
    netEl.textContent = `${signedPercent(show.net_return_sell_fee_only)}（${String(show.platform || "BUFF").toUpperCase()}）`;
    netEl.className = Number(show.net_return_sell_fee_only) >= 0 ? "is-up" : "is-down";
  }
  byId("aiRepEntry").textContent = show.entry_low && show.entry_high ? `${money(show.entry_low)} ~ ${money(show.entry_high)}` : "--";
  byId("aiRepTpSl").textContent = `${show.take_profit ? money(show.take_profit) : "--"} / ${show.stop_loss ? money(show.stop_loss) : "--"}`;
  byId("aiRepPos").textContent = `${show.position_fraction != null ? percent(show.position_fraction, 0) : "--"} · ${show.confidence != null ? percent(show.confidence, 0) : "--"}`;
  byId("aiRepTrend").textContent = show.trend_analysis || show.thesis || "--";
  byId("aiRepMoney").textContent = show.smart_money_analysis || "--";
  byId("aiRepAdvice").textContent = show.buy_advice || show.summary || "--";
  const bullets = [
    ...(show.key_drivers || []).map((t) => `驱动：${t}`),
    ...(show.risk_flags || []).map((t) => `风险：${t}`),
    ...(show.invalidation_conditions || []).map((t) => `失效条件：${t}`),
  ];
  byId("aiRepBullets").innerHTML = bullets.map((t) => `<li>${escapeHtml(t)}</li>`).join("");
}

async function runOverviewAiPredict() {
  const item = byId("itemSelect")?.value;
  if (!item || !state.data) return;
  const btn = byId("aiPredictBtn");
  const selectedIds = [...(state.selectedAiProfileIds || new Set())];
  if (btn) {
    btn.disabled = true;
    btn.textContent = selectedIds.length >= 2 ? `✦ ${selectedIds.length} 模型推演中...` : "✦ AI 推演中...";
  }
  setStatus(selectedIds.length >= 2 ? `正在并发调用 ${selectedIds.length} 个 AI 大模型生成对比曲线...` : "正在调用 AI 生成预测曲线与主力分析...");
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
    if (selectedIds.length) {
      params.set("profile_ids", selectedIds.join(","));
    }
    const d = await fetchJson(`/api/gpt-forecast?${params.toString()}`);
    const list = (d.gpt_forecasts || (d.gpt_forecast ? [d.gpt_forecast] : [])).map((x) => ({
      ...x,
      item_id: item,
      horizon: Number(horizon),
    }));
    const consensus = d.consensus ? { ...d.consensus, item_id: item, horizon: Number(horizon) } : null;
    const primary = consensus || list[0];
    state.aiForecast = primary || null;
    state.aiForecasts = list.length
      ? {
          item_id: item,
          horizon: Number(horizon),
          list,
          consensus,
          failed: d.failed_models || [],
          activeKey: consensus ? "__consensus__" : String(list[0].profile_id || 0),
          activeEntry: primary,
        }
      : null;
    drawPriceChart(state.data);
    renderAiPredictCard(primary);
    setStatus(list.length >= 2 ? `多模型 AI 预测完成 · 成功 ${list.length} 个` : `AI 预测已完成 · ${primary?.model || ""}`);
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

