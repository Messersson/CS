/* ===========================================================================
   AI Committee (多 AI 联合意见 · 批量预测 Top N · 迷你曲线 · 月度 AI 训练进化)
   =========================================================================== */

const _aiBatchPredictions = {}; // item_id -> compact committee opinion

function renderAiMiniSpark(curve, isUp) {
  const pts = (curve || []).map((p) => Number(p?.price)).filter((n) => Number.isFinite(n));
  if (pts.length < 2) return "";
  const w = 58;
  const h = 18;
  const minV = Math.min(...pts);
  const maxV = Math.max(...pts);
  const span = Math.max(maxV - minV, 1e-6);
  const d = pts
    .map((v, i) => {
      const x = ((i / (pts.length - 1)) * (w - 2) + 1).toFixed(1);
      const y = (h - 2 - ((v - minV) / span) * (h - 4)).toFixed(1);
      return `${i === 0 ? "M" : "L"}${x},${y}`;
    })
    .join(" ");
  const color = isUp ? "var(--up)" : "var(--down)";
  return `<svg class="ai-mini-spark" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" aria-hidden="true"><path d="${d}" fill="none" stroke="${color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

function renderAiTrendCell(itemId) {
  const op = _aiBatchPredictions[itemId];
  if (!op) return `<span class="ai-trend-empty">--</span>`;
  const act = String(op.action || "HOLD").toUpperCase();
  const ret = Number(op.expected_return ?? 0);
  const isUp = ret >= 0;
  const actText = act === "BUY" ? "看涨" : act === "SELL" ? "看空" : "观望";
  const cls = act === "BUY" ? "is-up" : act === "SELL" ? "is-down" : "";
  const votes = op.votes || {};
  const total = Number(op.model_count || 1);
  const vTag = total >= 2 ? `(${votes.BUY || 0}买/${votes.SELL || 0}卖)` : "";
  const title = `${op.summary || ""} | 目标 ¥${Number(op.target_price || 0).toFixed(2)} | 主力：${op.smart_money_attitude || "--"}`;
  return `<div class="ai-trend-cell" title="${escapeHtml(title)}">${renderAiMiniSpark(op.forecast_curve, isUp)}<span class="${cls}">${actText} ${signedPercent(ret, 1)}</span>${vTag ? `<small>${vTag}</small>` : ""}</div>`;
}

async function runBatchAiPredict(itemIds, { source = "batch", btnId = null, statusId = null, onDone = null } = {}) {
  const ids = [...new Set((itemIds || []).filter(Boolean))].slice(0, 10);
  if (!ids.length) return;
  const btn = btnId ? byId(btnId) : null;
  const statusEl = statusId ? byId(statusId) : null;
  const prevText = btn?.textContent || "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = `✦ AI 推演 ${ids.length} 品中...`;
  }
  if (statusEl) statusEl.textContent = `正在并发调用多 AI 模型预测前 ${ids.length} 个标的...`;
  try {
    const horizon = Number(byId("horizonSelect")?.value || 14);
    const platform = byId("platformSelect")?.value || "buff";
    const profile_ids = [...(state.selectedAiProfileIds || new Set())];
    const { ok, data } = await postJson("/api/ai-committee/predict-batch", {
      item_ids: ids,
      horizon,
      platform,
      profile_ids,
      source,
      max_items: 10,
      use_cache: true,
    });
    if (!ok || data?.error) {
      const msg = data?.error || "批量 AI 预测失败";
      if (statusEl) statusEl.textContent = msg;
      if (String(msg).includes("尚未配置 AI")) openLlmConfigModal();
      return;
    }
    const items = data.items || {};
    Object.entries(items).forEach(([iid, op]) => {
      _aiBatchPredictions[iid] = op;
    });
    if (statusEl) {
      statusEl.textContent = `已完成 ${data.count || 0} 品 AI 预测（缓存命中 ${data.cached_count || 0}）${(data.failed || []).length ? ` · 失败 ${data.failed.length}` : ""}`;
    }
    if (typeof onDone === "function") onDone();
  } catch (err) {
    if (statusEl) statusEl.textContent = `AI 预测失败：${err.message || err}`;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = prevText || "✦ AI 预测 Top 10";
    }
  }
}

async function loadAiCommitteeSettings() {
  try {
    const d = await fetchJson("/api/ai-committee/settings");
    const s = d?.settings || {};
    const apT = byId("apAiToggle");
    const apM = byId("apAiMode");
    const rdT = byId("rdAiToggle");
    const rdM = byId("rdAiMode");
    const mtAuto = byId("mtAutoApplyToggle");
    if (apT) apT.checked = Boolean(s.autopilot_enabled);
    if (apM && s.autopilot_mode) apM.value = s.autopilot_mode;
    if (rdT) rdT.checked = Boolean(s.realdesk_enabled);
    if (rdM && s.realdesk_mode) rdM.value = s.realdesk_mode;
    if (mtAuto) mtAuto.checked = Boolean(s.monthly_auto_apply);
    if (Array.isArray(s.profile_ids) && s.profile_ids.length && state.selectedAiProfileIds && !state.selectedAiProfileIds.size) {
      s.profile_ids.forEach((id) => state.selectedAiProfileIds.add(String(id)));
    }
  } catch (_) {}
}

async function saveAiCommitteePatch(patch, statusHint = "") {
  try {
    const { ok, data } = await postJson("/api/ai-committee/settings", {
      ...patch,
      profile_ids: [...(state.selectedAiProfileIds || new Set())],
    });
    if (ok && statusHint) setStatus(statusHint);
    return ok ? data.settings : null;
  } catch (_) {
    return null;
  }
}

async function loadMonthlyTrainerStatus() {
  const metaEl = byId("mtStatusMeta");
  const bodyEl = byId("mtHistoryBody");
  const rbBtn = byId("mtRollbackBtn");
  const wEl = byId("mtActiveWeights");
  if (!metaEl && !bodyEl) return;
  try {
    const d = await fetchJson("/api/trainer/monthly/status");
    const w = d.active_direction_weights || {};
    if (wEl) {
      wEl.textContent = `LR ${(Number(w.lr || 0) * 100).toFixed(1)}% · HGB ${(Number(w.hgb || 0) * 100).toFixed(1)}% · ET ${(Number(w.et || 0) * 100).toFixed(1)}%`;
    }
    if (metaEl) {
      const nextTxt = d.last_run_date
        ? `上次训练 ${d.last_run_date} · 距下次自动执行 ${d.days_until_next} 天`
        : "尚未执行过月度 AI 训练（配置好模型后每 30 天自动执行一次，也可手动点击立即诊断）";
      metaEl.textContent = `${nextTxt} · 闸门自动上线：${d.monthly_auto_apply ? "开启" : "关闭（先生成报告待确认）"}`;
    }
    if (rbBtn) rbBtn.disabled = !d.can_rollback;
    const rows = d.history || [];
    if (!bodyEl) return;
    if (!rows.length) {
      bodyEl.innerHTML = '<tr><td colspan="7" class="table-empty">暂无月度 AI 训练记录，点击右上角「立即跑一次月度诊断」生成首份报告</td></tr>';
      return;
    }
    bodyEl.innerHTML = rows
      .map((r) => {
        const cw = r.consensus_direction_weights || {};
        const btB = r.baseline_backtest;
        const btC = r.candidate_backtest;
        const btTxt = btB && btC
          ? `${signedPercent(btB.total_return)} → ${signedPercent(btC.total_return)}`
          : "--";
        const gatePill = r.passed_gate
          ? '<span class="pill pill-up">通过闸门</span>'
          : '<span class="pill pill-warn">未通过/待查</span>';
        const isApplied = r.applied || r.run_id === d.last_applied_run_id;
        const actBtn = isApplied
          ? '<span class="pill pill-live">已生效</span>'
          : `<button type="button" class="btn btn-ghost" style="height:24px;padding:0 8px;font-size:11px" data-mt-apply="${escapeHtml(r.run_id)}">应用权重</button>`;
        const firstDiag = (r.proposals || [])[0]?.diagnosis || r.gate_reason || "--";
        return `
          <tr>
            <td>${escapeHtml(r.date || "--")}</td>
            <td>${escapeHtml(r.trigger_source === "monthly_auto" ? "自动(30天)" : "手动")}</td>
            <td class="mono">${(Number(cw.lr || 0) * 100).toFixed(0)}/${(Number(cw.hgb || 0) * 100).toFixed(0)}/${(Number(cw.et || 0) * 100).toFixed(0)}</td>
            <td class="is-num">${escapeHtml(btTxt)}</td>
            <td>${gatePill}</td>
            <td title="${escapeHtml(firstDiag)}" style="max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(firstDiag)}</td>
            <td>${actBtn}</td>
          </tr>`;
      })
      .join("");
    bodyEl.querySelectorAll("[data-mt-apply]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        const { ok, data } = await postJson("/api/trainer/monthly/apply", { run_id: btn.dataset.mtApply });
        if (ok) {
          setStatus("已应用该月度 AI 提案的方向权重（支持一键回滚）");
          loadMonthlyTrainerStatus();
        } else {
          setStatus(data?.error || "应用失败");
          btn.disabled = false;
        }
      });
    });
  } catch (err) {
    if (metaEl) metaEl.textContent = `加载月度训练状态失败：${err.message || err}`;
  }
}

function wireAiCommitteeEvents() {
  byId("buyAiTopBtn")?.addEventListener("click", () => {
    const rows = (window._lastBuyFilteredRows || state.buyRows || []).slice(0, 10);
    runBatchAiPredict(rows.map((r) => r.item_id), {
      source: "buy_ranking",
      btnId: "buyAiTopBtn",
      statusId: "buySummary",
      onDone: () => renderBuyTable(),
    });
  });
  byId("radarAiTopBtn")?.addEventListener("click", () => {
    const rows = (_radarPagerState?.items || []).slice(0, 10);
    runBatchAiPredict(rows.map((r) => r.item_id), {
      source: "radar",
      btnId: "radarAiTopBtn",
      statusId: "radarMeta",
      onDone: () => renderRadarPage(),
    });
  });
  byId("apAiToggle")?.addEventListener("change", (e) => {
    saveAiCommitteePatch({ autopilot_enabled: e.target.checked }, e.target.checked ? "已开启 AI 托管多 AI 联合意见" : "已关闭 AI 托管多 AI 联合意见");
  });
  byId("apAiMode")?.addEventListener("change", (e) => {
    saveAiCommitteePatch({ autopilot_mode: e.target.value }, "已更新 AI 托管协同模式");
  });
  byId("rdAiToggle")?.addEventListener("change", (e) => {
    saveAiCommitteePatch({ realdesk_enabled: e.target.checked }, e.target.checked ? "已开启实盘账本多 AI 建议" : "已关闭实盘账本多 AI 建议");
  });
  byId("rdAiMode")?.addEventListener("change", (e) => {
    saveAiCommitteePatch({ realdesk_mode: e.target.value }, "已更新实盘多 AI 协同模式");
  });
  byId("mtAutoApplyToggle")?.addEventListener("change", (e) => {
    saveAiCommitteePatch({ monthly_auto_apply: e.target.checked }, e.target.checked ? "已开启月度通过闸门自动应用" : "已改为先生成报告待确认");
    loadMonthlyTrainerStatus();
  });
  byId("mtRunNowBtn")?.addEventListener("click", async () => {
    const btn = byId("mtRunNowBtn");
    const metaEl = byId("mtStatusMeta");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "月度诊断与回测中...";
    }
    if (metaEl) metaEl.textContent = "正在汇总近 30 天数据、调用多 AI 生成提案并跑样本外回测体检...";
    try {
      const { ok, data } = await postJson("/api/trainer/monthly/run", {
        profile_ids: [...(state.selectedAiProfileIds || new Set())],
      });
      if (ok) {
        setStatus(data?.run?.gate_reason || "月度 AI 诊断完成");
        await loadMonthlyTrainerStatus();
      } else {
        const msg = data?.error || "月度诊断失败";
        if (metaEl) metaEl.textContent = msg;
        if (String(msg).includes("尚未配置 AI")) openLlmConfigModal();
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "立即跑一次月度诊断";
      }
    }
  });
  byId("mtRollbackBtn")?.addEventListener("click", async () => {
    const { ok, data } = await postJson("/api/trainer/monthly/rollback", {});
    if (ok) {
      setStatus("已回滚到上一次月度 AI 调参前的方向权重");
      loadMonthlyTrainerStatus();
    } else {
      setStatus(data?.error || "回滚失败");
    }
  });
  loadAiCommitteeSettings();
  loadMonthlyTrainerStatus();
}
