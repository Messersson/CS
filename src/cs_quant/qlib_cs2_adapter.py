"""基于 Microsoft Qlib `TopkDropoutStrategy` 源码改造的 CS2 低换手组合执行引擎。

直接对照 `vendor/qlib/qlib/contrib/strategy/signal_strategy.py`（MIT License）的核心决策逻辑：
  - `topk`：目标持仓数（如 10 / 20）
  - `n_drop`：每次调仓最多替换的末端持仓数（如 2 / 3，而非暴力清仓重买 10 个！）
  - `hold_thresh`：最小持有天数（CS2 严格 `>= 7`，对应 Steam 交易保护冷却期）
  - `risk_degree`：动态仓位上限（可直接挂接 `market_sentiment` 的恐慌贪婪状态缩放）
  - **核心防愚蠢换仓机制（原汁原味保留自 Qlib `comb` 逻辑）**：
    将当前持仓 `last` 与当日最高分候选 `today` 合并排序成 `comb`，
    只有**既落入 `comb` 尾部 `n_drop`、又已过 `hold_thresh=7` 天锁定期**的持仓才会被卖出，
    从根本上杜绝「卖高分买低分」与每周 100% 换手烧光本金的致命问题！

另附 CS2 实盘约束扩展：
  - `min_price` / `max_price` 流动性过滤（默认 `¥20.0`）
  - `category_cap` 品类上限（如同一品类 ≤ 2，借鉴 A 股设计书组合规则研究）
  - 精确三元归因（毛利 / 手续费 / 滑点 / 费用占本金比 / 换手率 / 品类拦截数）
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import numpy as np

from .costs import sell_fee_only_model
from .data import MarketRecord
from .panel_ml import item_category


def run_qlib_topk_dropout_cs2(
    scores_by_date: dict[str, dict[str, float]],
    grouped: dict[str, list[MarketRecord]],
    *,
    platform: str = "youpin",
    initial_capital: float = 100_000.0,
    topk: int = 10,
    n_drop: int = 2,
    hold_thresh: int = 7,
    rebalance_freq: int = 1,
    risk_degree: float = 0.95,
    risk_degree_fn: Callable[[str], float] | None = None,
    min_price: float = 20.0,
    max_price: float | None = None,
    category_cap: int | None = None,
    max_weight_per_item: float | None = None,
    integer_qty: bool = False,
    slippage_bps: float = 20.0,
    min_score_edge_to_swap: float = 0.0,
) -> dict[str, Any]:
    """按 Microsoft Qlib `TopkDropoutStrategy` 语义在 CS2 真实日线上执行低换手回放。

    严格因果：
      - 第 `t` 天开盘决策只使用 `t-1` 收盘后的截面预测分；
      - 买入/卖出成交均使用第 `t` 天开盘价（叠加单边滑点与真实平台卖出手续费）；
      - 未满 `hold_thresh`（默认 7 天）的持仓绝对禁止卖出。
    """
    if topk <= 0:
        raise ValueError("topk must be positive")
    n_drop = max(0, min(int(n_drop), int(topk)))
    hold_thresh = max(1, int(hold_thresh))
    rebalance_freq = max(1, int(rebalance_freq))

    fee_rate = float(sell_fee_only_model(platform).fee_rate)
    slip = slippage_bps / 10_000.0

    # 预构建 {date: {item_id: open/close}}（统一 str 日期键）
    price_open: dict[str, dict[str, float]] = {}
    price_close: dict[str, dict[str, float]] = {}
    for iid, recs in grouped.items():
        for r in recs:
            ds = r.date.isoformat() if hasattr(r.date, "isoformat") else str(r.date)
            op = r.open if (r.open is not None and r.open > 0) else r.price
            price_open.setdefault(ds, {})[iid] = float(op)
            price_close.setdefault(ds, {})[iid] = float(r.price)

    sig_dates = sorted(scores_by_date.keys())
    all_dates = sorted(price_close.keys())
    if not sig_dates or not all_dates:
        return {"net_return": 0.0, "buys": 0, "sells": 0}
    idx_map = {d: i for i, d in enumerate(all_dates)}
    start_i = idx_map.get(sig_dates[0], 0)
    sim_dates = all_dates[start_i:]

    cash = float(initial_capital)
    holdings: dict[str, dict[str, Any]] = {}  # item_id -> {qty, cost, ref_buy_px, buy_slip, last_px, buy_step}
    equity_curve: list[float] = []
    buys = 0
    sells = 0
    wins = 0
    gross_pnl = 0.0
    total_fees = 0.0
    total_slip = 0.0
    swaps_blocked_edge = 0
    cat_skipped = 0
    exposure_sum = 0.0
    total_traded_notional = 0.0

    for step_i, d in enumerate(sim_dates):
        op_today = price_open.get(d, {})
        cl_today = price_close.get(d, {})

        # 严格用前一日收盘信号在今日开盘调仓
        if step_i > 0 and (step_i % rebalance_freq == 0):
            prev_d = sim_dates[step_i - 1]
            pred_map = scores_by_date.get(prev_d)
            if pred_map:
                cur_risk = float(risk_degree_fn(prev_d)) if risk_degree_fn is not None else float(risk_degree)
                cur_risk = max(0.0, min(1.0, cur_risk))

                # 1) Qlib `last`: 当前持仓按预测分降序排列（缺失分数放最低 -inf）
                cur_ids = list(holdings.keys())
                last = sorted(cur_ids, key=lambda s: float(pred_map.get(s, -1e9)), reverse=True)

                # 2) Qlib `today`: 最多 `n_drop + topk - len(last)` 个可成交且符合品类上限的新候选
                want_candi = max(0, n_drop + topk - len(last))
                last_set = set(last)
                cat_counts: dict[str, int] = defaultdict(int)
                for s in last:
                    cat_counts[item_category(s)] += 1

                sorted_new = sorted(
                    (s for s in pred_map.keys() if s not in last_set),
                    key=lambda s: float(pred_map[s]),
                    reverse=True,
                )
                today: list[str] = []
                for s in sorted_new:
                    if len(today) >= want_candi:
                        break
                    px = op_today.get(s)
                    if px is None or px < min_price:
                        continue
                    if max_price is not None and px > max_price:
                        continue
                    if category_cap is not None and cat_counts[item_category(s)] >= category_cap:
                        cat_skipped += 1
                        continue
                    today.append(s)

                # 3) Qlib `comb`: 合并 last ∪ today 排序，杜绝“卖高买低”
                comb = sorted(last + today, key=lambda s: float(pred_map.get(s, -1e9)), reverse=True)
                bottom_drop = set(comb[-n_drop:]) if (n_drop > 0 and len(comb) > 0) else set()
                sell_candidates = [s for s in last if s in bottom_drop]

                # 4) 执行卖出：严格检查 T+7 锁定 (`step_i - buy_step >= hold_thresh`) 与可选最小分差门槛
                best_new_score = float(pred_map.get(today[0], -1e9)) if today else -1e9
                actually_sold: list[str] = []
                for code in sell_candidates:
                    pos = holdings[code]
                    if (step_i - pos["buy_step"]) < hold_thresh:
                        continue
                    if min_score_edge_to_swap > 0.0 and today:
                        cur_score = float(pred_map.get(code, -1e9))
                        if (best_new_score - cur_score) < min_score_edge_to_swap:
                            swaps_blocked_edge += 1
                            continue
                    px = op_today.get(code, pos["last_px"])
                    fill_px = px * (1.0 - slip)
                    gross_val = pos["qty"] * fill_px
                    fee = gross_val * fee_rate
                    proceeds = gross_val - fee
                    cash += proceeds
                    total_traded_notional += gross_val
                    gross_pnl += pos["qty"] * (px - pos["ref_buy_px"])
                    total_fees += fee
                    total_slip += pos["qty"] * (pos["buy_slip"] + px * slip)
                    if proceeds > pos["cost"]:
                        wins += 1
                    sells += 1
                    actually_sold.append(code)
                    del holdings[code]
                    cat_counts[item_category(code)] -= 1

                # 5) 执行买入：照 Qlib 规则 `buy = today[:len(sell) + topk - len(last)]`
                buy_slots = max(0, len(actually_sold) + topk - len(last))
                buy_list: list[tuple[str, float]] = []
                for s in today:
                    if len(buy_list) >= buy_slots:
                        break
                    if category_cap is not None and cat_counts[item_category(s)] >= category_cap:
                        cat_skipped += 1
                        continue
                    px = op_today.get(s)
                    if px is None or px < min_price:
                        continue
                    if max_price is not None and px > max_price:
                        continue
                    buy_list.append((s, px))
                    cat_counts[item_category(s)] += 1

                if buy_list and cash > 1.0:
                    pos_val_now = sum(
                        p["qty"] * op_today.get(k, p["last_px"]) for k, p in holdings.items()
                    )
                    eq_now = cash + pos_val_now
                    target_pos_budget = max(0.0, eq_now * cur_risk - pos_val_now)
                    usable_cash = min(cash, target_pos_budget)
                    per_slot = usable_cash / len(buy_list)
                    if max_weight_per_item is not None and max_weight_per_item > 0.0:
                        per_slot = min(per_slot, eq_now * float(max_weight_per_item))
                    if per_slot >= min_price:
                        for s, px in buy_list:
                            fill_px = px * (1.0 + slip)
                            qty = float(int(per_slot // fill_px)) if integer_qty else (per_slot / fill_px)
                            if qty <= 0.0:
                                continue
                            cost = qty * fill_px
                            if cost <= cash + 1e-6:
                                cash = max(0.0, cash - cost)
                                total_traded_notional += cost
                                holdings[s] = {
                                    "qty": qty,
                                    "cost": cost,
                                    "ref_buy_px": px,
                                    "buy_slip": px * slip,
                                    "last_px": px,
                                    "buy_step": step_i,
                                }
                                buys += 1

        # 6) 收盘盯市
        pos_val = 0.0
        for s, pos in holdings.items():
            cpx = cl_today.get(s, pos["last_px"])
            pos["last_px"] = cpx
            pos_val += pos["qty"] * cpx
        eq = cash + pos_val
        equity_curve.append(eq)
        exposure_sum += (pos_val / eq) if eq > 0 else 0.0

    # 期末按扣费净值结算（保证所有策略公平可比）
    for s, pos in list(holdings.items()):
        px = pos["last_px"]
        fill_px = px * (1.0 - slip)
        gross_val = pos["qty"] * fill_px
        fee = gross_val * fee_rate
        proceeds = gross_val - fee
        cash += proceeds
        gross_pnl += pos["qty"] * (px - pos["ref_buy_px"])
        total_fees += fee
        total_slip += pos["qty"] * (pos["buy_slip"] + px * slip)
        if proceeds > pos["cost"]:
            wins += 1
        sells += 1
    if equity_curve:
        equity_curve[-1] = cash

    arr = np.asarray(equity_curve, dtype=np.float64)
    peaks = np.maximum.accumulate(arr)
    max_dd = float(np.min((arr - peaks) / np.maximum(1e-9, peaks))) if len(arr) else 0.0
    net_ret = (cash - initial_capital) / initial_capital
    return {
        "strategy": f"QlibTopkDropout(k={topk},drop={n_drop},hold={hold_thresh},freq={rebalance_freq},cap={category_cap})",
        "net_return": round(net_ret, 4),
        "final_equity": round(cash, 2),
        "max_drawdown": round(max_dd, 4),
        "gross_pnl": round(gross_pnl, 2),
        "fees": round(total_fees, 2),
        "slippage": round(total_slip, 2),
        "fee_drag_pct_of_capital": round((total_fees + total_slip) / initial_capital, 4),
        "turnover_x": round(total_traded_notional / initial_capital, 2),
        "buys": buys,
        "sells": sells,
        "win_rate": round(wins / sells, 4) if sells else 0.0,
        "avg_exposure": round(exposure_sum / max(1, len(sim_dates)), 4),
        "swaps_blocked_edge": swaps_blocked_edge,
        "category_capped_skips": cat_skipped,
    }
