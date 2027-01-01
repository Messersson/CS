/* CS Quant Pro - Hybrid 50/50, 3-Layer Sentiment & TargetPortfolio UI Panels
 * Directly consumes:
 *   - GET /api/sentiment/latest
 *   - GET /api/hybrid/latest?top_n=25&min_price=20[&max_price=2500]
 *   - GET /api/target-portfolio/latest
 * Zero mutation, read-only advisory cards, native click-to-analyze item links.
 */
(function () {
  "use strict";

  const _state = {
    hybridMode: "ge20", // "ge20" | "mid"
    tpMode: "ge20",     // "ge20" | "mid"
    namesMap: {},
    loadedNames: false,
  };

  function esc(v) {
    return String(v == null ? "" : v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmt(v, d = 2) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(d) : "--";
  }

  function displayName(itemId) {
    if (typeof window.itemName === "function") {
      try {
        const res = window.itemName(itemId);
        if (res && res !== itemId) return res;
      } catch (_e) {}
    }
    return _state.namesMap[itemId] || itemId;
  }

  function jumpItem(itemId) {
    if (typeof window.jumpToItem === "function") {
      window.jumpToItem(itemId);
      return;
    }
    const tab = document.querySelector('[data-view-target="overview"]');
    if (tab) tab.click();
  }

  async function ensureNames() {
    if (_state.loadedNames) return;
    _state.loadedNames = true;
    try {
      const r = await fetch("/api/items/names");
      if (r.ok) {
        const d = await r.json();
        _state.namesMap = (d && d.names) || {};
      }
    } catch (_e) {}
  }

  async function getJson(url) {
    const r = await fetch(url, { cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }

  function injectStyles() {
    if (document.getElementById("csq-hybrid-styles")) return;
    const style = document.createElement("style");
    style.id = "csq-hybrid-styles";
    style.textContent = `
      .hyb-card { margin-top: 12px; }
      .hyb-hdr { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; margin-bottom:10px; }
      .hyb-title { font-size:13.5px; font-weight:600; color:#f1f5f9; display:flex; align-items:center; gap:8px; }
      .hyb-sub { font-size:11.5px; color:#94a3b8; }
      .hyb-badge { display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; }
      .hyb-b-bull { background:rgba(16,185,129,.16); color:#34d399; border:1px solid rgba(16,185,129,.35); }
      .hyb-b-bear { background:rgba(244,63,94,.14); color:#fb7185; border:1px solid rgba(244,63,94,.35); }
      .hyb-b-warn { background:rgba(245,158,11,.15); color:#fbbf24; border:1px solid rgba(245,158,11,.35); }
      .hyb-b-info { background:rgba(56,189,248,.14); color:#38bdf8; border:1px solid rgba(56,189,248,.35); }
      .hyb-kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:8px; margin-bottom:10px; }
      .hyb-kpi { background:rgba(15,23,42,.55); border:1px solid rgba(148,163,184,.16); border-radius:8px; padding:8px 10px; }
      .hyb-kpi-l { font-size:11px; color:#94a3b8; margin-bottom:3px; }
      .hyb-kpi-v { font-size:16px; font-weight:700; color:#f8fafc; font-variant-numeric:tabular-nums; }
      .hyb-kpi-h { font-size:10.5px; color:#64748b; margin-top:2px; }
      .hyb-bar { height:6px; background:rgba(148,163,184,.18); border-radius:999px; overflow:hidden; margin-top:4px; }
      .hyb-bar > i { display:block; height:100%; border-radius:999px; background:linear-gradient(90deg,#10b981,#f59e0b,#ef4444); }
      .hyb-grid7 { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:6px; }
      .hyb-ind { background:rgba(15,23,42,.38); border:1px solid rgba(148,163,184,.12); border-radius:7px; padding:6px 8px; }
      .hyb-seg { display:inline-flex; background:rgba(15,23,42,.65); border:1px solid rgba(148,163,184,.2); border-radius:7px; padding:2px; gap:2px; }
      .hyb-seg button { background:transparent; border:0; color:#94a3b8; font-size:11.5px; padding:3px 9px; border-radius:5px; cursor:pointer; }
      .hyb-seg button.is-on { background:#f97316; color:#fff; font-weight:600; }
      .hyb-link { color:#fb923c; cursor:pointer; text-decoration:none; }
      .hyb-link:hover { text-decoration:underline; }
      .hyb-tbl-wrap { overflow-x:auto; max-height:420px; }
    `;
    document.head.appendChild(style);
  }

  function regimeBadge(regime) {
    const r = String(regime || "").toUpperCase();
    if (r.includes("EXTREME_FEAR")) return '<span class="hyb-badge hyb-b-bull">极度恐慌</span>';
    if (r.includes("FEAR")) return '<span class="hyb-badge hyb-b-bull">偏恐慌</span>';
    if (r.includes("EXTREME_GREED")) return '<span class="hyb-badge hyb-b-bear">极度贪婪</span>';
    if (r.includes("GREED")) return '<span class="hyb-badge hyb-b-warn">贪婪</span>';
    return '<span class="hyb-badge hyb-b-info">中性</span>';
  }

  function agreementBadge(ag) {
    if (ag === "both_bull") return '<span class="hyb-badge hyb-b-bull">双家族看涨</span>';
    if (ag === "both_bear") return '<span class="hyb-badge hyb-b-bear">双家族看跌</span>';
    if (ag === "split") return '<span class="hyb-badge hyb-b-warn">分歧</span>';
    return '<span class="hyb-badge hyb-b-info">仅树模型</span>';
  }

  function tierBadge(t) {
    if (t === "S") return '<span class="hyb-badge hyb-b-bull">S</span>';
    if (t === "A") return '<span class="hyb-badge hyb-b-info">A</span>';
    if (t === "B") return '<span class="hyb-badge hyb-b-warn">B</span>';
    return '<span class="hyb-badge" style="color:#94a3b8;border:1px solid rgba(148,163,184,.25)">C</span>';
  }

  function ensureCard(sectionSelector, cardId) {
    let el = document.getElementById(cardId);
    if (el) return el;
    const sec = document.querySelector(sectionSelector);
    if (!sec) return null;
    el = document.createElement("article");
    el.id = cardId;
    el.className = "card hyb-card";
    el.innerHTML = '<div class="hyb-sub">正在加载最新模型数据…</div>';
    sec.appendChild(el);
    return el;
  }

  async function renderSentimentCard() {
    const card = ensureCard('section[data-view="overview"]', "hybSentimentCard");
    if (!card) return;
    try {
      const data = await getJson("/api/sentiment/latest");
      if (!data.available) {
        card.innerHTML = '<div class="hyb-sub">暂无情绪快照。</div>';
        return;
      }
      const l1 = (data.three_layer && data.three_layer.layer1_breadth_fear_greed) || {};
      const l2 = (data.three_layer && data.three_layer.layer2_orderbook_pit) || {};
      const cnn7 = (data.cnn7_upstream && data.cnn7_upstream.latest_cnn7) || {};
      const inds = (data.cnn7_upstream && data.cnn7_upstream.indicators_report) || [];
      const fg = Number(l1.fear_greed_score || 0);
      const secMap = l1.sector_adv_ratio_7d_pct || {};
      const secHtml = Object.keys(secMap)
        .map((k) => `<span class="hyb-badge hyb-b-info" style="margin-right:6px">${esc(k)} ${esc(secMap[k])}%</span>`)
        .join("");
      const indsHtml = inds
        .map(
          (x) => `
          <div class="hyb-ind">
            <div style="display:flex;justify-content:space-between;font-size:11px;color:#cbd5e1">
              <span>${esc(x.indicator)}</span>
              <b>${fmt(x.score, 1)}</b>
            </div>
            <div class="hyb-bar"><i style="width:${Math.max(0, Math.min(100, Number(x.score || 0)))}%"></i></div>
            <div class="hyb-kpi-h">${esc(x.summary)} (${Number(x.delta) >= 0 ? "+" : ""}${fmt(x.delta, 1)})</div>
          </div>`
        )
        .join("");
      const reg = data.regime_report || {};
      const rAll = reg.ALL || {};
      const rBull = reg.BULL || {};
      const rBear = reg.BEAR || {};
      const p14 = reg.paired_14d_honest_live || {};
      const p14Models = Array.isArray(p14.models) ? p14.models : [];
      const naiveRow = p14Models.find((m) => m.model_id === "naive");
      const p14Note = p14.available
        ? `<div style="margin-top:8px;padding:7px 10px;border-radius:7px;background:rgba(15,23,42,.55);border:1px solid rgba(148,163,184,.16);font-size:11px;color:#94a3b8;line-height:1.5">
            实盘 14d 诚实口径（${esc(p14.window || "--")} · ${esc(p14.unique_real_moves || 0)} 组到期走势）：
            同期大盘上涨基准 <b style="color:#e2e8f0">${fmt(Number(p14.market_base_up_rate || 0) * 100, 1)}%</b>（均值 +${fmt(Number(p14.market_mean_return || 0) * 100, 2)}%）；
            ${naiveRow ? `<code>naive</code> 中性预测 <b>${esc(naiveRow.n_neutral_skipped || 0)}</b> 条已剔除（不再误算看跌）；` : ""}
            注：<code>BULL</code> 历史样本仅 ${esc(rBull.days || 0)} 天，动量权重需持续前向观察。
          </div>`
        : "";
      const regHtml = rAll.days
        ? `<div class="hyb-kpis" style="margin-top:8px;margin-bottom:0">
            <div class="hyb-kpi"><div class="hyb-kpi-l">全样本超额胜率（${esc(rAll.days)}天）</div><div class="hyb-kpi-v">${fmt(Number(rAll.top20_excess_hit_vs_mkt||0)*100,1)}%</div><div class="hyb-kpi-h">ICIR ${fmt(rAll.icir,3)} · 7d超额 +${fmt(Number(rAll.top20_excess_7d||0)*100,2)}%</div></div>
            <div class="hyb-kpi"><div class="hyb-kpi-l">牛市 BULL（${esc(rBull.days||0)}天）</div><div class="hyb-kpi-v">${fmt(Number(rBull.top20_abs_hit||0)*100,1)}%</div><div class="hyb-kpi-h">超额胜率 ${fmt(Number(rBull.top20_excess_hit_vs_mkt||0)*100,1)}% · +${fmt(Number(rBull.top20_excess_7d||0)*100,2)}%</div></div>
            <div class="hyb-kpi"><div class="hyb-kpi-l">熊市 BEAR（${esc(rBear.days||0)}天）</div><div class="hyb-kpi-v">${fmt(Number(rBear.top20_excess_hit_vs_mkt||0)*100,1)}%</div><div class="hyb-kpi-h">IC ${fmt(rBear.rank_ic,4)} · 7d超额 +${fmt(Number(rBear.top20_excess_7d||0)*100,2)}%</div></div>
          </div>${p14Note}`
        : "";
      card.innerHTML = `
        <div class="hyb-hdr">
          <div class="hyb-title">
            CS2 三层市场情绪 &amp; 恐慌贪婪指数
            ${regimeBadge(l1.regime)}
          </div>
          <div class="hyb-sub">截至 ${esc(l1.date || "--")} · 来源：Qlib/DidierRLopes/FinGPT 架构</div>
        </div>
        <div class="hyb-kpis">
          <div class="hyb-kpi">
            <div class="hyb-kpi-l">综合恐慌贪婪（0–100）</div>
            <div class="hyb-kpi-v">${fmt(fg, 2)}</div>
            <div class="hyb-bar"><i style="width:${Math.max(0, Math.min(100, fg))}%"></i></div>
            <div class="hyb-kpi-h">5日斜率 ${Number(l1.fg_delta_5d) >= 0 ? "+" : ""}${fmt(l1.fg_delta_5d, 2)}</div>
          </div>
          <div class="hyb-kpi">
            <div class="hyb-kpi-l">CNN 7 维度指数</div>
            <div class="hyb-kpi-v">${fmt(cnn7.fear_greed_7, 2)}</div>
            <div class="hyb-kpi-h">${esc(cnn7.sentiment || "--")} · VIX ${fmt(cnn7.vix_pct, 2)}%</div>
          </div>
          <div class="hyb-kpi">
            <div class="hyb-kpi-l">全盘 7d 上涨家数比</div>
            <div class="hyb-kpi-v">${fmt(Number(l1.mkt_adv_ratio_7d || 0) * 100, 1)}%</div>
            <div class="hyb-kpi-h">当日 ${fmt(Number(l1.mkt_adv_ratio_1d || 0) * 100, 1)}% · 站上MA30 ${fmt(Number(l1.mkt_above_ma30 || 0) * 100, 1)}%</div>
          </div>
          <div class="hyb-kpi">
            <div class="hyb-kpi-l">盘口求购压力（quotes_pit）</div>
            <div class="hyb-kpi-v">${l2.orderbook_sentiment_score != null ? fmt(l2.orderbook_sentiment_score, 1) + "/100" : "--"}</div>
            <div class="hyb-kpi-h">价差 ${l2.avg_spread_pct != null ? fmt(Number(l2.avg_spread_pct) * 100, 2) + "%" : "--"} · ${esc(l2.distinct_days || 0)}天样本</div>
          </div>
        </div>
        <div style="margin-bottom:8px;font-size:11.5px;color:#94a3b8">板块 7d 上涨宽度：${secHtml || "--"}</div>
        <div class="hyb-grid7">${indsHtml}</div>
        ${regHtml}
      `;
    } catch (err) {
      card.innerHTML = `<div class="hyb-sub">情绪快照加载失败：${esc(err.message)}</div>`;
    }
  }

  async function renderHybridCard() {
    await ensureNames();
    const card = ensureCard('section[data-view="buy"]', "hybRankingCard");
    if (!card) return;
    const qs = _state.hybridMode === "mid" ? "top_n=25&min_price=50&max_price=2500" : "top_n=25&min_price=20";
    try {
      const data = await getJson("/api/hybrid/latest?" + qs);
      if (!data.available) {
        card.innerHTML = '<div class="hyb-sub">暂无 hybrid_50_50 快照。</div>';
        return;
      }
      const rows = (data.rankings || [])
        .map(
          (r, idx) => `
          <tr>
            <td>${idx + 1}</td>
            <td><span class="hyb-link" data-hyb-jump="${esc(r.item_id)}" title="${esc(r.item_id)}">${esc(displayName(r.item_id))}</span></td>
            <td>${esc(r.category)}</td>
            <td style="font-variant-numeric:tabular-nums">¥${fmt(r.last_price, 2)}</td>
            <td>${tierBadge(r.tier)}</td>
            <td style="font-weight:700;color:${Number(r.hybrid_score_z) >= 0 ? "#34d399" : "#fb7185"}">${Number(r.hybrid_score_z) >= 0 ? "+" : ""}${fmt(r.hybrid_score_z, 3)}</td>
            <td style="font-variant-numeric:tabular-nums">${fmt(r.tree60_z, 2)}</td>
            <td style="font-variant-numeric:tabular-nums">${r.neural_z != null ? fmt(r.neural_z, 2) : "--"}</td>
            <td style="font-variant-numeric:tabular-nums">${r.momentum_z != null ? fmt(r.momentum_z, 2) : "--"}</td>
            <td>${agreementBadge(r.family_agreement)}</td>
          </tr>`
        )
        .join("");
      const sc = data.sentiment_context || {};
      const tc = data.tier_counts || {};
      const regTag = sc.market_regime ? ` · 状态 ${sc.market_regime} (动量权重 ${fmt(Number(sc.alpha_momentum||0)*100,0)}%)` : "";
      card.innerHTML = `
        <div class="hyb-hdr">
          <div>
            <div class="hyb-title">
              Regime Dual 冠军选品榜（Tree-60f + Qlib TCN/ALSTM + 状态动量）
              <span class="hyb-badge hyb-b-bull">IC=0.2408 · ICIR=1.374</span>
            </div>
            <div class="hyb-sub">
              截至 ${esc(data.as_of_date)} · 共评 ${esc(data.items_scored)} 品 (S:${esc(tc.S||0)} A:${esc(tc.A||0)} B:${esc(tc.B||0)} C:${esc(tc.C||0)})
              · 恐慌贪婪 ${fmt(sc.fear_greed_score, 1)} (${esc(sc.regime || "--")})${esc(regTag)}
              · ${data.neural_available ? `GPU神经在线${data.neural_as_of_date ? ` (${esc(data.neural_as_of_date)})` : ""}` : "树模型兜底"}
            </div>
          </div>
          <div class="hyb-seg">
            <button type="button" data-hyb-mode="ge20" class="${_state.hybridMode === "ge20" ? "is-on" : ""}">≥¥20 可成交</button>
            <button type="button" data-hyb-mode="mid" class="${_state.hybridMode === "mid" ? "is-on" : ""}">¥50–¥2,500 甜点价</button>
          </div>
        </div>
        <div class="hyb-tbl-wrap">
          <table class="data-table">
            <thead>
              <tr><th>#</th><th>饰品（点击分析）</th><th>品类</th><th>最新价</th><th>分层</th><th>综合 Z</th><th>Tree60 Z</th><th>Neural Z</th><th>动量 Z</th><th>家族共识</th></tr>
            </thead>
            <tbody>${rows || '<tr><td colspan="10">暂无数据</td></tr>'}</tbody>
          </table>
        </div>
      `;
      card.querySelectorAll("[data-hyb-mode]").forEach((btn) => {
        btn.addEventListener("click", () => {
          _state.hybridMode = btn.dataset.hybMode;
          renderHybridCard();
        });
      });
      card.querySelectorAll("[data-hyb-jump]").forEach((el) => {
        el.addEventListener("click", () => jumpItem(el.dataset.hybJump));
      });
    } catch (err) {
      card.innerHTML = `<div class="hyb-sub">Hybrid 榜单加载失败：${esc(err.message)}</div>`;
    }
  }

  async function renderTargetPortfolioCard(sectionSelector, cardId) {
    await ensureNames();
    const card = ensureCard(sectionSelector, cardId);
    if (!card) return;
    try {
      const data = await getJson("/api/target-portfolio/latest");
      if (!data.available) {
        card.innerHTML = '<div class="hyb-sub">暂无 TargetPortfolio 建议快照。</div>';
        return;
      }
      const tp = _state.tpMode === "mid" ? data.latest_mid50_2500 : data.latest_ge20;
      if (!tp) {
        card.innerHTML = '<div class="hyb-sub">当前档位暂无目标持仓快照。</div>';
        return;
      }
      const rules = tp.rules || {};
      const sum = tp.summary || {};
      const rows = (tp.target_buys || [])
        .map(
          (b) => `
          <tr>
            <td><span class="hyb-link" data-tp-jump="${esc(b.item_id)}" title="${esc(b.item_id)}">${esc(displayName(b.item_id))}</span></td>
            <td>${esc(b.category)}</td>
            <td style="font-weight:700">${esc(b.target_qty)} 件</td>
            <td>¥${fmt(b.ref_price, 2)}</td>
            <td>¥${fmt(b.target_notional, 2)}</td>
            <td>${fmt(Number(b.target_weight || 0) * 100, 2)}%</td>
            <td>¥${fmt(b.est_round_trip_cost, 2)}</td>
            <td>${agreementBadge(b.family_agreement)}</td>
          </tr>`
        )
        .join("");
      card.innerHTML = `
        <div class="hyb-hdr">
          <div>
            <div class="hyb-title">
              TargetPortfolio 整件目标持仓建议
              <span class="hyb-badge hyb-b-warn">只读建议 · 不自动动资金</span>
            </div>
            <div class="hyb-sub">
              ${esc(tp.snapshot_id)} · Qlib TopkDropout(k=${esc(rules.topk)}, drop=${esc(rules.n_drop)}, T+${esc(rules.hold_thresh_days)}, 品类≤${esc(rules.category_cap)}, 单品≤${fmt(Number(rules.max_weight_per_item||0)*100,0)}%)
              · 情绪系数 ${fmt(rules.risk_degree, 2)} · 拦截扎堆 ${esc(sum.category_capped_skips || 0)} 次
            </div>
          </div>
          <div class="hyb-seg">
            <button type="button" data-tp-mode="ge20" class="${_state.tpMode === "ge20" ? "is-on" : ""}">≥¥20</button>
            <button type="button" data-tp-mode="mid" class="${_state.tpMode === "mid" ? "is-on" : ""}">¥50–¥2,500</button>
          </div>
        </div>
        <div class="hyb-kpis">
          <div class="hyb-kpi"><div class="hyb-kpi-l">建议买入笔数</div><div class="hyb-kpi-v">${esc(sum.buy_count || 0)} 笔</div></div>
          <div class="hyb-kpi"><div class="hyb-kpi-l">计划占用资金</div><div class="hyb-kpi-v">¥${fmt(sum.planned_notional, 0)}</div></div>
          <div class="hyb-kpi"><div class="hyb-kpi-l">目标总仓位</div><div class="hyb-kpi-v">${fmt(Number(sum.planned_exposure || 0) * 100, 1)}%</div></div>
          <div class="hyb-kpi"><div class="hyb-kpi-l">保留现金</div><div class="hyb-kpi-v">¥${fmt(sum.cash_reserve, 0)}</div></div>
        </div>
        <div class="hyb-tbl-wrap">
          <table class="data-table">
            <thead>
              <tr><th>饰品（点击分析）</th><th>品类</th><th>整件数量</th><th>参考价</th><th>目标金额</th><th>占比</th><th>预估往返费</th><th>共振</th></tr>
            </thead>
            <tbody>${rows || '<tr><td colspan="8">暂无买入建议</td></tr>'}</tbody>
          </table>
        </div>
      `;
      card.querySelectorAll("[data-tp-mode]").forEach((btn) => {
        btn.addEventListener("click", () => {
          _state.tpMode = btn.dataset.tpMode;
          renderTargetPortfolioCard('section[data-view="autopilot"]', "hybTpAutopilotCard");
          renderTargetPortfolioCard('section[data-view="realdesk"]', "hybTpRealdeskCard");
        });
      });
      card.querySelectorAll("[data-tp-jump]").forEach((el) => {
        el.addEventListener("click", () => jumpItem(el.dataset.tpJump));
      });
    } catch (err) {
      card.innerHTML = `<div class="hyb-sub">目标持仓建议加载失败：${esc(err.message)}</div>`;
    }
  }

  function refreshAll() {
    renderSentimentCard();
    renderHybridCard();
    renderTargetPortfolioCard('section[data-view="autopilot"]', "hybTpAutopilotCard");
    renderTargetPortfolioCard('section[data-view="realdesk"]', "hybTpRealdeskCard");
  }

  function boot() {
    injectStyles();
    refreshAll();
    document.querySelectorAll("[data-view-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = btn.dataset.viewTarget;
        if (t === "overview") renderSentimentCard();
        else if (t === "buy") renderHybridCard();
        else if (t === "autopilot") renderTargetPortfolioCard('section[data-view="autopilot"]', "hybTpAutopilotCard");
        else if (t === "realdesk") renderTargetPortfolioCard('section[data-view="realdesk"]', "hybTpRealdeskCard");
      });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
