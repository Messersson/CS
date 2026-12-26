/* ===========================================================================
   Real Desk (真实账户托管账本 UI & 事件)
   =========================================================================== */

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

