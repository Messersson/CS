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
        const aiComm = entry.ai_committee;
        const aiChips = aiComm && aiComm.opinions
          ? Object.entries(aiComm.opinions).slice(0, 3).map(([iid, op]) => {
              const vt = op.votes || {};
              const veto = (aiComm.vetoed_items || []).includes(iid) ? " ⚠" : "";
              return `<span class="pill ${op.action === "BUY" ? "pill-up" : op.action === "SELL" ? "pill-live" : "pill-warn"}" style="font-size:10px;padding:1px 6px" title="${escapeHtml(op.summary || "")}">🤖 ${escapeHtml(itemName(iid))} ${escapeHtml(op.action || "HOLD")} (${vt.BUY || 0}买/${vt.SELL || 0}卖)${veto}</span>`;
            }).join(" ")
          : "";
        return `<div class="ap-log-item">
          <div class="ap-log-head">
            <strong style="display:flex;align-items:center;gap:6px">${escapeHtml(whenTxt)} <span class="pill ${dtCls}" style="font-size:10px;padding:1px 6px">${dtLbl}</span> ${srcBadge}</strong>
            <span>权益 ${money(entry.equity)} · 仓位 ${percent(entry.exposure, 0)}</span>
          </div>
          <div class="card-sub" style="color:var(--ink-2)">${escapeHtml(entry.note || "")}</div>
          ${(buyTags || sellTags) ? `<div class="ap-log-tags">${buyTags}${sellTags}</div>` : ""}
          ${aiChips ? `<div class="ap-log-tags" style="margin-top:4px">${aiChips}</div>` : ""}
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

