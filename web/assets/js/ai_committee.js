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
  return `<div class="ai-trend-cell" style="cursor:pointer" data-jump-ai="${escapeHtml(itemId)}" title="${escapeHtml(title)}">${renderAiMiniSpark(op.forecast_curve, isUp)}<span class="${cls}">${actText} ${signedPercent(ret, 1)}</span>${vTag ? `<small>${vTag}</small>` : ""}</div>`;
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
  wirePanelMlUI();
}

async function loadPanelMlStatus() {
  const badge = byId("pmBackendsBadge");
  const meta = byId("pmStatusMeta");
  const body = byId("pmLeaderboardBody");
  if (!badge && !body) return;
  try {
    const d = await fetchJson("/api/panel-ml/status");
    const bk = d.backends || {};
    if (badge) {
      badge.textContent = ["lightgbm", "xgboost", "catboost", "sklearn"]
        .map((k) => `${k}: ${bk[k] ? `✓${bk[k]}` : "未装"}`)
        .join(" · ");
    }
    const rep = d.benchmark;
    if (!rep || !body) return;
    if (meta) {
      meta.textContent = `最新评估 ${rep.total_panel_rows?.toLocaleString() || "--"} 行 × ${rep.n_features || 45} 因子 · ${rep.n_items || "--"} 品 · H=${rep.horizon}d (purge=${rep.purge_gap_days}d) · 耗时 ${rep.elapsed_sec}s`;
    }
    const rows = rep.leaderboard || [];
    const nameMap = {
      panel_ensemble: "★ Panel GBDT 异构融合",
      panel_quant_plus: "★ 机构融合 (Panel+AFML+Rank+DE)",
      panel_ensemble: "Panel GBDT 融合 (LGB+XGB+CAT)",
      lgb_afml_weighted: "LightGBM + AFML 唯一性权重",
      lgb_lambdarank: "LightGBM LambdaRank (Qlib排序)",
      qlib_double_ensemble: "Qlib DoubleEnsemble (降噪筛选)",
      lightgbm: "LightGBM (真实)",
      xgboost: "XGBoost (真实)",
      catboost: "CatBoost (真实)",
      sklearn_hgb: "sklearn HGB (旧参考)",
      baseline_mom7: "7日动量 (朴素基线)",
      baseline_rev30: "30日均值回归 (朴素基线)",
    };
    body.innerHTML = rows
      .map((r) => {
        const icCls = r.rank_ic > 0.02 ? "is-up" : r.rank_ic < -0.02 ? "is-down" : "";
        const netCls = r.top20_net_ret_buff > 0 ? "is-up" : r.top20_net_ret_buff < 0 ? "is-down" : "";
        return `
          <tr>
            <td><b>${escapeHtml(nameMap[r.model] || r.model)}</b></td>
            <td class="is-num ${icCls}">${Number(r.rank_ic).toFixed(4)}</td>
            <td class="is-num">${Number(r.icir).toFixed(3)}</td>
            <td class="is-num">${r.auc != null ? Number(r.auc).toFixed(4) : "--"}</td>
            <td class="is-num">${r.brier != null ? Number(r.brier).toFixed(4) : "--"}</td>
            <td class="is-num">${signedPercent(r.top20_gross_ret)}</td>
            <td class="is-num ${netCls}"><b>${signedPercent(r.top20_net_ret_buff)}</b></td>
            <td class="is-num ${r.excess_vs_mkt >= 0 ? "is-up" : "is-down"}">${signedPercent(r.excess_vs_mkt)}</td>
            <td class="is-num">${r.tb_win_rate != null ? percent(r.tb_win_rate, 1) : "--"}</td>
          </tr>`;
      })
      .join("");
    const sw = d.horizon_sweep;
    const swBody = byId("pmSweepBody");
    const swMeta = byId("pmSweepMeta");
    if (sw && swBody && Array.isArray(sw.horizons) && sw.horizons.length) {
      if (swMeta) swMeta.textContent = `最新跨周期扫描 · 耗时 ${sw.elapsed_sec}s · ${sw.n_folds} 折 Expanding Purged Walk-Forward`;
      swBody.innerHTML = sw.horizons
        .map((r) => {
          const bCls = r.top5_net_buff > 0 ? "is-up" : "is-down";
          const yCls = r.top5_net_youpin > 0 ? "is-up" : "is-down";
          const y20Cls = r.top20_net_youpin > 0 ? "is-up" : "is-down";
          return `
            <tr>
              <td><b>${r.horizon} 天</b></td>
              <td class="is-num is-up">${Number(r.rank_ic).toFixed(4)}</td>
              <td class="is-num">${Number(r.icir).toFixed(3)}</td>
              <td class="is-num">${Number(r.auc).toFixed(4)}</td>
              <td class="is-num">${signedPercent(r.market_avg_ret)}</td>
              <td class="is-num">${signedPercent(r.top5_gross)}</td>
              <td class="is-num ${bCls}"><b>${signedPercent(r.top5_net_buff)}</b></td>
              <td class="is-num ${yCls}"><b>${signedPercent(r.top5_net_youpin)}</b></td>
              <td class="is-num">${percent(r.top5_tb_win, 1)}</td>
              <td class="is-num ${y20Cls}">${signedPercent(r.top20_net_youpin)}</td>
            </tr>`;
        })
        .join("");
    }
    renderFeeHurdleReport(d.fee_hurdle);
  } catch (err) {
    if (meta) meta.textContent = `加载 Panel ML 状态失败：${err.message || err}`;
  }
}

function renderFeeHurdleReport(fh) {
  const body = byId("fhCompareBody");
  const meta = byId("fhStatusMeta");
  const liveEl = byId("fhLiveMeta");
  if (!fh || !body) return;
  if (meta) {
    const mat = fh.live_feedback_maturity || {};
    meta.textContent = `数据至 ${fh.latest_market_date || "--"} · ${fh.n_features || 48} 因子（价差覆盖 ${fh.spread_coverage_live_items || "--"}）· 耗时 ${fh.elapsed_sec}s · 线上7d台账 ${mat.direction_predictions_matured || 0}/${mat.direction_predictions_total || 0} 到期（首批 ${mat.direction_earliest_due_date || "--"}）`;
  }
  const labels = {
    baseline_forced_top20_buff: "旧基线 · 强买Top-20 (BUFF 2.5%)",
    baseline_forced_top10_buff: "旧基线 · 强买Top-10 (BUFF 2.5%)",
    hurdle_gate_only_buff: "强化 · 仅成本门槛 (BUFF 2.5%)",
    hurdle_plus_buffer_buff: "强化 · 门槛+换仓缓冲 (BUFF 2.5%)",
    hurdle_buffer_di_buff: "强化 · 门槛+缓冲+DI门控 (BUFF 2.5%)",
    hurdle_plus_buffer_youpin: "★ 强化 · 门槛+缓冲 (悠悠 2.0%)",
    hurdle_buffer_di_youpin: "★ 强化 · 门槛+缓冲+DI门控 (悠悠 2.0%)",
    hurdle_strict_top5_youpin: "强化 · 严选Top-5+缓冲 (悠悠 2.0%)",
    rank_hurdle_buffer_buff: "四合一 · Rank+门槛+缓冲 (BUFF 2.5%)",
    rank_hurdle_buffer_di_buff: "★ 四合一 · Rank+门槛+缓冲+DI (BUFF 2.5%)",
    rank_hurdle_buffer_youpin: "★ 四合一 · Rank+门槛+缓冲 (悠悠 2.0%)",
    rank_hurdle_buffer_di_youpin: "★★ 四合一 · Rank+门槛+缓冲+DI (悠悠 2.0%)",
    five_in_one_betsize_di_youpin: "★★★ 五合一 · +AFML概率仓位 (悠悠 2.0%)",
    five_in_one_betsize_di_buff: "★★ 五合一 · +AFML概率仓位 (BUFF 2.5%)",
    rank_relax_di_youpin: "★★ 放宽门槛 · Rank+DI+缓冲 (悠悠 2.0%)",
  };
  const cmp = fh.account_replay_comparison || {};
  body.innerHTML = Object.entries(cmp)
    .map(([k, v]) => {
      const rCls = v.net_return > 0 ? "is-up" : v.net_return < 0 ? "is-down" : "";
      const gCls = v.gross_pnl > 0 ? "is-up" : v.gross_pnl < 0 ? "is-down" : "";
      return `
        <tr>
          <td><b>${escapeHtml(labels[k] || k)}</b></td>
          <td class="is-num ${rCls}"><b>${signedPercent(v.net_return)}</b></td>
          <td class="is-num is-down">${signedPercent(v.max_drawdown)}</td>
          <td class="is-num ${gCls}">${v.gross_pnl >= 0 ? "+" : ""}¥${Number(v.gross_pnl || 0).toFixed(0)}</td>
          <td class="is-num">¥${Number(v.fees || 0).toFixed(0)}</td>
          <td class="is-num">${v.buys ?? 0}</td>
          <td class="is-num">${v.held_rebalances ?? 0}</td>
          <td class="is-num">${percent(v.avg_exposure, 1)}</td>
          <td class="is-num">${v.win_rate != null ? percent(v.win_rate, 1) : "--"}</td>
        </tr>`;
    })
    .join("");
  if (liveEl) {
    const passN = Number(fh.live_hurdle_pass_count || 0);
    const oodN = fh.live_di_ood_count != null ? ` · DI异常隔离 ${fh.live_di_ood_count} 品` : "";
    const diThr = fh.di_gate_summary?.threshold_di != null ? ` (DI≤${fh.di_gate_summary.threshold_di})` : "";
    const tops = (fh.live_candidates_top15 || []).slice(0, 5)
      .map((r) => {
        const diTag = r.di_is_ood ? " [OOD]" : (r.di_score != null ? ` · DI=${r.di_score}` : "");
        return `${itemName(r.item_id)} (${signedPercent(r.pred_net_youpin, 1)} / P=${percent(r.p_clear_fee, 0)}${diTag})`;
      })
      .join(" · ");
    liveEl.textContent = `最新 ${fh.latest_market_date} 过成本门槛候选：${passN} 品${oodN}${diThr}${tops ? ` | Top 5：${tops}` : ""}`;
  }
}

function wirePanelMlUI() {
  byId("pmRunBenchBtn")?.addEventListener("click", async () => {
    const btn = byId("pmRunBenchBtn");
    const meta = byId("pmStatusMeta");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "全市场 Walk-Forward 训练评估中...";
    }
    if (meta) meta.textContent = "正在构建 ~20万行横截面面板并执行 LightGBM/XGBoost/CatBoost 严格样本外 PK...";
    try {
      const hz = Number(byId("horizonSelect")?.value || 7);
      const { ok, data } = await postJson("/api/panel-ml/benchmark", { horizon: hz === 3 ? 3 : 7, n_folds: 3 });
      if (ok) {
        setStatus("Panel GBDT 样本外基准 PK 完成");
        await loadPanelMlStatus();
      } else if (meta) {
        meta.textContent = data?.error || "基准评估失败";
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "运行样本外 PK 基准";
      }
    }
  });
  byId("panelQuantBtn")?.addEventListener("click", async () => {
    const item = byId("itemSelect")?.value;
    if (!item) return;
    const hz = byId("horizonSelect")?.value || "14";
    const btn = byId("panelQuantBtn");
    const strip = byId("panelQuantStrip");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "计算分位数中...";
    }
    try {
      const d = await fetchJson(`/api/panel-ml/predict?item=${encodeURIComponent(item)}&horizon=${encodeURIComponent(hz)}`);
      const p = d?.prediction;
      if (!p || !strip) {
        setStatus("Panel 分位数预测暂不可用");
        return;
      }
      strip.style.display = "flex";
      byId("pqModelsPill").textContent = `Panel GBDT (${(p.models_used || []).length})`;
      byId("pqP10").innerHTML = `悲观 P10 <b class="is-down">${money(p.p10_price)} (${signedPercent(p.p10_ret, 1)})</b>`;
      byId("pqP50").innerHTML = `中性 P50 <b>${money(p.p50_price)} (${signedPercent(p.p50_ret, 1)})</b>`;
      byId("pqP90").innerHTML = `乐观 P90 <b class="is-up">${money(p.p90_price)} (${signedPercent(p.p90_ret, 1)})</b>`;
      byId("pqProb").innerHTML = `P(UP) <b class="${p.p_up >= 0.5 ? "is-up" : "is-down"}">${percent(p.p_up, 1)}</b>`;
      const brk = Object.entries(p.per_model_prob || {})
        .map(([k, v]) => `${k} ${percent(v, 0)}`)
        .join(" · ");
      byId("pqBreakdown").textContent = brk;
      setStatus(`Panel GBDT 分位数情景已完成（${p.as_of_date}）`);
    } catch (err) {
      setStatus(`分位数计算失败：${err.message || err}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "P10/50/90";
      }
    }
  });
  byId("fhRunBtn")?.addEventListener("click", async () => {
    const btn = byId("fhRunBtn");
    const meta = byId("fhStatusMeta");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "训练回放中...";
    }
    if (meta) meta.textContent = "正在执行 Fee-Hurdle + Turnover Buffer 3 折 Purged Walk-Forward 强化训练...";
    try {
      const { ok, data } = await postJson("/api/panel-ml/fee-hurdle/run", { hurdle_net: 0.01, n_folds: 3 });
      if (ok && data?.fee_hurdle) {
        renderFeeHurdleReport(data.fee_hurdle);
        setStatus("Fee-Hurdle 强化训练已完成");
      } else if (meta) {
        meta.textContent = data?.error || "强化训练失败";
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "重跑强化训练";
      }
    }
  });
  document.addEventListener("click", (e) => {
    const cell = e.target.closest("[data-jump-ai]");
    if (cell && cell.dataset.jumpAi && typeof jumpToItem === "function") {
      jumpToItem(cell.dataset.jumpAi);
    }
  });
  loadPanelMlStatus();
}
