"""AI 托管自动交易引擎（Autonomous Multi-Item Simulated Portfolio）。

使用已训练的量化模型在真实 CS2 饰品市场（SteamDT 30 品 × 365 天日线 OHLC）上，
自主完成选品、置信度门控、资金分配、T+7 锁定管理、止盈止损及真实行情盈亏核算。

严格纪律（与实盘一致，绝无前视偏差或作弊）：
  - **严格因果性（Zero Lookahead）**：决策日 ``t`` 仅可见 ``<= t`` 的历史行情与
    目标日 ``<= t`` 的训练标签（strict purge），在 ``t+1`` 真实价格成交；
  - **精确往返成本**：复用 ``CostModel`` 精确乘法费率（手续费 + 提现费 + 价差 + 滑点）；
  - **强制 T+7 交易冷却期**：每个买入批次独立记录 ``unlock_date``，未到期严禁卖出；
  - **真实资金与整件下单**：遵守最小现金缓冲、单标的最大仓位、最大并发持仓数与整件取整；
  - **双模式支持**：
      1. ``run_autopilot_simulation``：近 N 天真实历史走势因果自动演练；
      2. 持久化托管账户（``data/ai_autopilot_account.json``）：支持从近 N 天初始化、
         每日执行 AI 自动调仓、按最新真实行情盯市结算并长期跟踪盈利。
"""

from __future__ import annotations

import json
import math
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .config import DATA_DIR
from .costs import DEFAULT_TRADE_LOCK_DAYS, CostModel, get_cost_preset
from .curve_microstructure import get_real_panel_context
from .data import MarketRecord
from .direction_model import _build_segment_daily, _item_segment, _precompute_item_features
from .portfolio_risk import drawdown_throttle, returns_map_for_items
from .real_data import load_real_kline_dataset
from .trade_journal import append_journal_entries


DEFAULT_AUTOPILOT_FILE = DATA_DIR / "ai_autopilot_account.json"

from .autopilot.config import (
    AutopilotConfig,
    DEFAULT_WITHDRAW_RATES,
    PLATFORM_DISPLAY_NAMES,
    PLATFORM_NOTES,
    PRICE_TIER_LABELS,
    PRICE_TIER_ORDER,
    _price_tier_bucket,
    _resolve_cost_models,
    _stress_cost_model,
    item_category,
    item_matches_focus,
)
from .autopilot.accounting import (
    _attach_fee_and_cashout,
    _bar_snapshot,
    _compute_attribution,
    _compute_metrics,
    _enrich_open_lots,
    _execute_sell_lot,
    _make_buy_journal_entry,
    _make_sell_journal_entry,
)
from .autopilot.planning import (
    _cash_out_value,
    _compute_platform_comparison,
    _exec_bar_price,
    _held_category_values,
    _now_iso,
    _parse_date,
    _plan_diversified_buys,
)
from .autopilot.scoring import (
    _fit_engines_as_of,
    _prepare_panel_data,
    _score_universe,
)


def _run_simulation_core(
    grouped: dict[str, list[MarketRecord]],
    cfg: AutopilotConfig,
    *,
    data_source: str = "steamdt_real_kline_365d",
    record_journal: bool = False,
    n_trials: int = 1,
) -> dict[str, Any]:
    cfg = cfg.normalized()
    cm, full_cm, withdraw_rate = _resolve_cost_models(cfg)
    stress_cm = _stress_cost_model(cfg, cm) if cfg.cost_stress_check else None
    panel = _prepare_panel_data(grouped)
    all_dates: list[date] = panel["dates"]
    items: list[str] = panel["items"]
    if len(all_dates) < 90 or not items:
        raise ValueError("可用真实历史数据不足（至少需要 90 天及有效标的）")

    sim_days = min(cfg.lookback_days, len(all_dates) - 65)
    if sim_days < 7:
        sim_days = max(7, len(all_dates) // 3)
    start_idx = len(all_dates) - sim_days
    sim_dates = all_dates[start_idx:]

    # 基准：等权买入持有（扣除开仓成本，期末估值按收盘价，保证公平对比）
    start_closes = panel["close_by_date_item"].get(sim_dates[0], {})
    bench_items = [iid for iid in items if start_closes.get(iid, 0.0) > 0]
    bench_shares: dict[str, float] = {}
    if bench_items:
        alloc_each = cfg.initial_capital / len(bench_items)
        for iid in bench_items:
            ep = start_closes[iid] * cm.buy_cost_multiplier
            bench_shares[iid] = alloc_each / ep

    cash = cfg.initial_capital
    peak_equity = cfg.initial_capital
    realized_pnl = 0.0
    total_fees = 0.0
    total_traded = 0.0
    buy_count = 0
    sell_count = 0
    t7_lock_blocks = 0
    kill_switch_triggered = False
    kill_switch_reason: str | None = None

    open_lots: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    decision_log: list[dict[str, Any]] = []
    journal_entries: list[dict[str, Any]] = []

    pending_buys: list[dict[str, Any]] = []
    pending_sells: list[tuple[str, str]] = []  # (lot_id, reason)

    bundle: dict[str, Any] | None = None
    last_fit_idx = -999
    last_scores: dict[str, dict[str, float | str]] = {}

    for day_i, d in enumerate(sim_dates):
        rec_map = panel["rec_by_date_item"].get(d, {})
        close_map = panel["close_by_date_item"].get(d, {})

        # 1) 在下一根 bar 的真实收盘价执行昨日挂出的调仓指令（execution 滞后一根 bar，避免同 bar 成交）
        executed_sells_today: list[str] = []
        executed_buys_today: list[str] = []

        if pending_sells:
            sell_ids = {lid: rsn for lid, rsn in pending_sells}
            pending_sells = []
            remaining: list[dict[str, Any]] = []
            for lot in open_lots:
                lid = lot["lot_id"]
                if lid not in sell_ids:
                    remaining.append(lot)
                    continue
                if d < _parse_date(lot["unlock_date"]):
                    t7_lock_blocks += 1
                    remaining.append(lot)
                    continue
                rec = rec_map.get(lot["item_id"])
                if rec is None:
                    remaining.append(lot)
                    continue
                raw_px = _exec_bar_price(rec)
                net_proc, s_fee, trade = _execute_sell_lot(lot, d, raw_px, cm, sell_ids[lid])
                cash += net_proc
                total_fees += s_fee
                total_traded += net_proc
                realized_pnl += float(trade["net_pnl"])
                sell_count += 1
                closed_trades.append(trade)
                executed_sells_today.append(f"{lot['item_id']}({sell_ids[lid]} {trade['net_return']*100:+.1f}%)")
                if record_journal:
                    journal_entries.append(
                        _make_sell_journal_entry(
                            account_mode="sim_replay",
                            cfg=cfg,
                            trading_cm=cm,
                            lot=lot,
                            trade=trade,
                            exec_date=d.isoformat(),
                            exec_price_basis="next_bar_close",
                            rec=rec,
                        )
                    )
            open_lots = remaining

        if pending_buys and not kill_switch_triggered:
            for order in pending_buys:
                iid = order["item_id"]
                rec = rec_map.get(iid)
                if rec is None:
                    continue
                raw_px = _exec_bar_price(rec)
                exec_px = raw_px * cm.buy_cost_multiplier
                if exec_px <= 0:
                    continue
                budget = min(float(order["budget"]), cash)
                qty = math.floor(budget / exec_px)
                if qty < 1 or qty * exec_px < cfg.min_order_notional:
                    continue
                cost_basis = qty * exec_px
                b_fee = qty * (exec_px - raw_px)
                cash -= cost_basis
                total_fees += b_fee
                total_traded += cost_basis
                buy_count += 1
                unlock = d + timedelta(days=cm.trade_lock_days)
                new_lot = {
                    "lot_id": uuid.uuid4().hex[:8],
                    "item_id": iid,
                    "signal_date": order.get("signal_date", d.isoformat()),
                    "entry_date": d.isoformat(),
                    "unlock_date": unlock.isoformat(),
                    "qty": qty,
                    "entry_raw_price": round(raw_px, 2),
                    "entry_exec_price": round(exec_px, 2),
                    "cost_basis": round(cost_basis, 2),
                    "entry_fees": round(b_fee, 2),
                    "last_price": round(float(rec.price), 2),
                    "entry_prob": order.get("p_up"),
                    "entry_reason": order.get("reason", ""),
                    "entry_analysis": order.get("analysis") or {},
                    "entry_features": order.get("features") or [],
                }
                open_lots.append(new_lot)
                executed_buys_today.append(f"{iid}×{qty}@{raw_px:.0f}")
                if record_journal:
                    journal_entries.append(
                        _make_buy_journal_entry(
                            account_mode="sim_replay",
                            cfg=cfg,
                            trading_cm=cm,
                            full_cm=full_cm,
                            lot=new_lot,
                            signal_date=str(order.get("signal_date", d.isoformat())),
                            exec_date=d.isoformat(),
                            exec_price_basis="next_bar_close",
                            rec=rec,
                            analysis=order.get("analysis") or {},
                            features=order.get("features") or [],
                        )
                    )
            pending_buys = []
        else:
            pending_buys = []

        # 2) 按当日真实收盘价盯市结算
        mv = 0.0
        for lot in open_lots:
            px = float(close_map.get(lot["item_id"], lot["last_price"]))
            lot["last_price"] = px
            mv += float(lot["qty"]) * px
        equity = cash + mv
        peak_equity = max(peak_equity, equity)
        dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
        exposure = mv / equity if equity > 0 else 0.0

        # 基准净值
        bench_eq = 0.0
        for iid, sh in bench_shares.items():
            px = float(close_map.get(iid, start_closes.get(iid, 0.0)))
            bench_eq += sh * px
        if bench_eq <= 0:
            bench_eq = cfg.initial_capital

        equity_curve.append(
            {
                "date": d.isoformat(),
                "equity": round(equity, 2),
                "cash": round(cash, 2),
                "market_value": round(mv, 2),
                "benchmark_equity": round(bench_eq, 2),
                "drawdown": round(dd, 4),
                "exposure": round(exposure, 4),
                "open_count": len(open_lots),
            }
        )

        # 3) 最大回撤熔断检查（Kill Switch）
        if not kill_switch_triggered and dd >= cfg.max_drawdown_limit:
            kill_switch_triggered = True
            kill_switch_reason = f"回撤 {dd*100:.2f}% 触及熔断线 {cfg.max_drawdown_limit*100:.0f}%，停止开新仓并计划清仓已解锁持仓"
            for lot in open_lots:
                if d >= _parse_date(lot["unlock_date"]):
                    pending_sells.append((lot["lot_id"], "KILL_SWITCH"))
                else:
                    t7_lock_blocks += 1

        # 跳过最后一天挂单（无次日真实成交价）
        if day_i >= len(sim_dates) - 1:
            if executed_buys_today or executed_sells_today:
                decision_log.append(
                    {
                        "date": d.isoformat(),
                        "equity": round(equity, 2),
                        "cash": round(cash, 2),
                        "exposure": round(exposure, 4),
                        "buys": executed_buys_today,
                        "sells": executed_sells_today,
                        "top_signals": [],
                        "note": "窗口收官日盯市结算",
                    }
                )
            continue

        # 4) 每日风控出场检测（止盈 / 止损 / 最长持有）
        queued_sell_ids = {lid for lid, _ in pending_sells}
        for lot in open_lots:
            lid = lot["lot_id"]
            if lid in queued_sell_ids:
                continue
            px = float(close_map.get(lot["item_id"], lot["last_price"]))
            ret = (px * cm.sell_keep_ratio * float(lot["qty"]) - float(lot["cost_basis"])) / max(
                float(lot["cost_basis"]), 1e-6
            )
            hold = (d - _parse_date(lot["entry_date"])).days
            reason = None
            if ret <= -cfg.stop_loss:
                reason = "STOP_LOSS"
            elif ret >= cfg.take_profit:
                reason = "TAKE_PROFIT"
            elif hold >= cfg.max_hold_days:
                reason = "MAX_HOLD"
            if reason:
                if d >= _parse_date(lot["unlock_date"]):
                    pending_sells.append((lid, reason))
                    queued_sell_ids.add(lid)
                else:
                    t7_lock_blocks += 1

        # 5) 定期重训并由模型决定次日自动买入/反转卖出
        is_rebalance_day = (day_i % cfg.rebalance_every == 0)
        top_signals_note: list[str] = []
        note = ""
        if is_rebalance_day and not kill_switch_triggered:
            if bundle is None or (day_i - last_fit_idx) >= cfg.refit_every:
                bundle = _fit_engines_as_of(panel, d, cfg.horizon, cfg.engine)
                last_fit_idx = day_i
            scores = _score_universe(bundle, panel, d)
            last_scores = scores

            # 模型强看空时清仓已解锁持仓
            for lot in open_lots:
                lid = lot["lot_id"]
                if lid in queued_sell_ids:
                    continue
                sc = scores.get(lot["item_id"])
                if sc and float(sc["edge"]) <= -cfg.buy_threshold:
                    if d >= _parse_date(lot["unlock_date"]):
                        pending_sells.append((lid, "MODEL_SELL"))
                        queued_sell_ids.add(lid)
                    else:
                        t7_lock_blocks += 1

            # 筛选高置信买入候选（不在当前持仓中）：先过置信阈值，再过成本硬门槛
            held_items = {lot["item_id"] for lot in open_lots if lot["lot_id"] not in queued_sell_ids}
            slots_free = max(0, cfg.max_positions - len(held_items))
            investable_cash = max(0.0, cash - equity * cfg.cash_reserve)
            threshold_candidates = [
                (iid, sc)
                for iid, sc in scores.items()
                if iid not in held_items
                and float(sc["edge"]) >= cfg.buy_threshold
                and item_matches_focus(iid, float(close_map.get(iid, 0.0)), cfg.focus)
            ]
            candidates = [
                (iid, sc)
                for iid, sc in threshold_candidates
                if cm.net_return(float(sc["exp_ret"]), cfg.horizon) > 0
                and (stress_cm is None or stress_cm.net_return(float(sc["exp_ret"]), cfg.horizon) > 0)
            ]
            for iid, sc in sorted(
                candidates,
                key=lambda kv: (
                    max(0.0, cm.net_return(float(kv[1]["exp_ret"]), cfg.horizon)) * max(0.05, float(kv[1]["edge"]))
                    if cfg.sizing_mode == "max_return"
                    else float(kv[1]["edge"]) / max(float(kv[1]["vol"]), 0.01)
                ),
                reverse=True,
            )[:4]:
                top_signals_note.append(f"{iid} (P={float(sc['p_up'])*100:.0f}%, {sc['driver']})")

            held_tier_counts: dict[str, int] = {}
            for lot in open_lots:
                if lot["lot_id"] not in queued_sell_ids:
                    t = _price_tier_bucket(float(lot.get("last_price", lot["entry_raw_price"])))
                    held_tier_counts[t] = held_tier_counts.get(t, 0) + 1

            held_category_values = _held_category_values(open_lots, close_map, skip_lot_ids=queued_sell_ids)
            held_corr_items = [
                str(lot["item_id"]) for lot in open_lots if lot["lot_id"] not in queued_sell_ids
            ]
            corr_ids = [iid for iid, _ in candidates] + held_corr_items
            corr_returns = (
                returns_map_for_items(grouped, corr_ids, as_of=d)
                if cfg.max_pair_correlation < 1.0 and corr_ids
                else {}
            )
            risk_scale = drawdown_throttle(dd, cfg.max_drawdown_limit, start_ratio=cfg.dd_throttle_start)
            planned_buys = _plan_diversified_buys(
                candidates,
                close_map,
                held_tier_counts,
                cfg,
                cm,
                equity,
                investable_cash,
                slots_free,
                stress_cm=stress_cm,
                risk_scale=risk_scale,
                held_category_values=held_category_values,
                corr_returns=corr_returns,
                held_corr_items=held_corr_items,
            )
            if planned_buys:
                tiers_hit = sorted({t for _, _, _, t, _ in planned_buys})
                for iid, sc, target, p_tier, p_qty in planned_buys:
                    pending_buys.append(
                        {
                            "item_id": iid,
                            "signal_date": d.isoformat(),
                            "budget": target,
                            "p_up": sc["p_up"],
                            "reason": f"{'[最大收益] ' if cfg.sizing_mode == 'max_return' else ''}[{PRICE_TIER_LABELS.get(p_tier, p_tier)}] P(UP)={float(sc['p_up'])*100:.1f}% · {sc['driver']}",
                            "analysis": {
                                "p_up": sc["p_up"],
                                "p_lr": sc.get("p_lr"),
                                "p_hgb": sc.get("p_hgb"),
                                "p_et": sc.get("p_et"),
                                "edge": sc["edge"],
                                "exp_ret": sc["exp_ret"],
                                "vol_30d": sc["vol"],
                                "driver": sc["driver"],
                                "confidence_threshold": cfg.buy_threshold,
                                "sizing_mode": cfg.sizing_mode,
                                "price_tier": p_tier,
                                "price_tier_label": PRICE_TIER_LABELS.get(p_tier, p_tier),
                                "diversify_tiers": cfg.diversify_tiers,
                                "planned_qty": p_qty,
                                "platform": cm.platform,
                                "target_budget": round(target, 2),
                                "portfolio_weight_pct": round(target / max(equity, 1e-6), 4),
                                "cash_before": round(cash, 2),
                                "equity_before": round(equity, 2),
                                "open_positions_before": len(open_lots),
                                "fee_rate": cm.fee_rate,
                                "withdraw_fee_rate": withdraw_rate,
                                "risk_scale": round(risk_scale, 3),
                                "dd_throttle_start": cfg.dd_throttle_start,
                                "max_category_weight": cfg.max_category_weight,
                            },
                            "features": sc.get("features") or [],
                        }
                    )
                note = f"模型筛出 {len(candidates)} 个高置信信号，计划分配 {len(pending_buys)} 笔买入（覆盖 {len(tiers_hit)} 个价位档）"
            elif not candidates:
                if threshold_candidates:
                    note = (
                        f"{len(threshold_candidates)} 个标的达到置信阈值（≥{cfg.buy_threshold*100:.0f}%），"
                        "但扣成本（含保守价差+滑点口径）后预期净收益不为正，保持观望"
                    )
                else:
                    note = f"无标的达到置信阈值（≥{cfg.buy_threshold*100:.0f}%），保持观望保护资金"
            elif slots_free == 0:
                note = f"已达最大持仓上限（{cfg.max_positions}），暂不新开仓"
            else:
                note = "预留现金缓冲后可用资金不足，保持观望"

            decision_log.append(
                {
                    "date": d.isoformat(),
                    "equity": round(equity, 2),
                    "cash": round(cash, 2),
                    "exposure": round(exposure, 4),
                    "buys": executed_buys_today,
                    "sells": executed_sells_today,
                    "top_signals": top_signals_note,
                    "note": note,
                }
            )
        elif executed_buys_today or executed_sells_today:
            decision_log.append(
                {
                    "date": d.isoformat(),
                    "equity": round(equity, 2),
                    "cash": round(cash, 2),
                    "exposure": round(exposure, 4),
                    "buys": executed_buys_today,
                    "sells": executed_sells_today,
                    "top_signals": [],
                    "note": kill_switch_reason if kill_switch_triggered else "风控止盈止损执行",
                }
            )

    last_date = sim_dates[-1]
    last_closes = panel["close_by_date_item"].get(last_date, {})
    open_out = _enrich_open_lots(open_lots, last_closes, last_date)
    summary = _compute_metrics(
        cfg=cfg,
        cm=cm,
        equity_curve=equity_curve,
        closed_trades=closed_trades,
        open_positions=open_out,
        buy_count=buy_count,
        sell_count=sell_count,
        total_fees=total_fees,
        realized_pnl=realized_pnl,
        t7_lock_blocks=t7_lock_blocks,
        total_traded_notional=total_traded,
        kill_switch_triggered=kill_switch_triggered,
        kill_switch_reason=kill_switch_reason,
        universe_size=len(items),
        data_source=data_source,
        n_trials=n_trials,
    )
    summary, fee_breakdown, platform_comparison = _attach_fee_and_cashout(
        summary, cfg, cm, full_cm, withdraw_rate, equity_curve, closed_trades, open_out
    )
    attribution = _compute_attribution(closed_trades, open_out)

    # 最新待观察信号榜（供前端直观展示当前模型最看好的标的）
    top_watchlist = []
    if last_scores:
        ranked = sorted(last_scores.items(), key=lambda kv: float(kv[1]["edge"]), reverse=True)[:10]
        for iid, sc in ranked:
            top_watchlist.append(
                {
                    "item_id": iid,
                    "last_price": round(float(last_closes.get(iid, 0.0)), 2),
                    **sc,
                }
            )

    journal_sync = {"appended": 0, "skipped_duplicates": 0}
    if record_journal and data_source == "steamdt_real_kline_365d" and journal_entries:
        journal_sync = append_journal_entries(journal_entries)

    return {
        "config": asdict(cfg),
        "summary": summary,
        "fee_breakdown": fee_breakdown,
        "platform_comparison": platform_comparison,
        "equity_curve": equity_curve,
        "item_attribution": attribution,
        "open_positions": open_out,
        "trades": list(reversed(closed_trades[-200:])),
        "decision_log": list(reversed(decision_log[-60:])),
        "top_watchlist": top_watchlist,
        "journal_sync": journal_sync,
        "_raw_state": {
            "cash": round(cash, 2),
            "peak_equity": round(peak_equity, 2),
            "realized_pnl": round(realized_pnl, 2),
            "total_fees_paid": round(total_fees, 2),
            "total_traded_notional": round(total_traded, 2),
            "buy_count": buy_count,
            "sell_count": sell_count,
            "t7_lock_blocks": t7_lock_blocks,
            "kill_switch_triggered": kill_switch_triggered,
            "kill_switch_reason": kill_switch_reason,
            "bench_shares": bench_shares,
            "start_closes": {k: float(v) for k, v in start_closes.items()},
            "open_lots": open_lots,
            "closed_trades": closed_trades,
            "equity_curve": equity_curve,
            "decision_log": decision_log,
            "last_date": last_date.isoformat(),
        },
    }


def run_autopilot_simulation(
    cfg: AutopilotConfig | dict[str, Any] | None = None,
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    record_journal: bool = False,
    n_trials: int = 1,
) -> dict[str, Any]:
    """在真实 SteamDT 数据上执行因果 AI 历史回测演练（仅研究参考，默认不写入实盘交易档案）。

    ``n_trials``：为得到当前策略配置大致尝试过的参数/模型组合数，用于 Deflated Sharpe
    的多重检验惩罚；只做单次回测时保持默认 1（此时 DSR 退化为 PSR）。
    """
    c = cfg if isinstance(cfg, AutopilotConfig) else AutopilotConfig(**(cfg or {}))
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
        source = "steamdt_real_kline_365d"
    else:
        source = "custom_dataset"
    result = _run_simulation_core(
        grouped,
        c,
        data_source=source,
        record_journal=bool(record_journal and source == "steamdt_real_kline_365d"),
        n_trials=n_trials,
    )
    result.pop("_raw_state", None)
    return result


# ===========================================================================
# Persistent Autonomous Account (持续托管账户)
# ===========================================================================

HOURLY_DECISION_ARCHIVE_FILE = DATA_DIR / "ai_hourly_decisions.jsonl"
DECISION_LOG_KEEP_COUNT = 168  # 保留最近 7 天 × 24 小时滚动记录；全量归档至 ai_hourly_decisions.jsonl


def _current_hour_slot(now_dt: datetime | None = None) -> str:
    dt = now_dt or datetime.now()
    return dt.strftime("%Y-%m-%d %H:00")


def _append_hourly_decision_archive(entry: dict[str, Any], path: Path = HOURLY_DECISION_ARCHIVE_FILE) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:
        pass


def _new_empty_account(cfg: AutopilotConfig, today: date | None = None) -> dict[str, Any]:
    cfg = cfg.normalized()
    d = today or date.today()
    return {
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "mode": "live_autopilot",
        "started_at_date": d.isoformat(),
        "last_step_date": None,
        "last_hourly_decision_slot": None,
        "last_hourly_decision_at": None,
        "config": asdict(cfg),
        "cash": round(cfg.initial_capital, 2),
        "peak_equity": round(cfg.initial_capital, 2),
        "realized_pnl": 0.0,
        "total_fees_paid": 0.0,
        "total_traded_notional": 0.0,
        "buy_count": 0,
        "sell_count": 0,
        "t7_lock_blocks": 0,
        "kill_switch_triggered": False,
        "kill_switch_reason": None,
        "bench_shares": {},
        "start_closes": {},
        "open_lots": [],
        "pending_buys": [],
        "pending_sells": [],
        "daily_flows": {},
        "closed_trades": [],
        "equity_curve": [
            {
                "date": d.isoformat(),
                "equity": round(cfg.initial_capital, 2),
                "cash": round(cfg.initial_capital, 2),
                "market_value": 0.0,
                "benchmark_equity": round(cfg.initial_capital, 2),
                "drawdown": 0.0,
                "twr_drawdown": 0.0,
                "twr_index": 1.0,
                "flow": 0.0,
                "exposure": 0.0,
                "open_count": 0,
            }
        ],
        "decision_log": [],
        "last_date": d.isoformat(),
    }


def save_autopilot_account(account: dict[str, Any], path: Path = DEFAULT_AUTOPILOT_FILE) -> None:
    account["updated_at"] = _now_iso()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(account, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _live_lock_days(account: dict[str, Any]) -> int:
    """实盘托管账户强制执行的交易冷却天数（绝不低于市场 T+7 规则）。"""
    try:
        cfg = AutopilotConfig(**(account.get("config") or {})).normalized()
        preset = get_cost_preset(cfg.platform).trade_lock_days
    except Exception:
        preset = DEFAULT_TRADE_LOCK_DAYS
    return max(DEFAULT_TRADE_LOCK_DAYS, int(preset))


def _live_account_is_honest(account: dict[str, Any]) -> bool:
    """审计实盘托管账户是否满足「从当前日起算、无回溯建仓、无 T+7 内卖出」。

    任何回溯日期建仓/平仓、缺失起始日、或持有不足 T+7 的成交，都视为受污染的
    上帝视角账户，加载时将自动清零重建，绝不对外展示虚增的盈利。
    """
    started_raw = account.get("started_at_date")
    if not started_raw:
        return False
    try:
        started = _parse_date(started_raw)
    except ValueError:
        return False
    lock = _live_lock_days(account)
    for lot in account.get("open_lots", []) or []:
        try:
            entry = _parse_date(lot.get("entry_date"))
            unlock = _parse_date(lot.get("unlock_date"))
        except (ValueError, KeyError):
            return False
        if entry < started or unlock < entry + timedelta(days=lock):
            return False
    for tr in account.get("closed_trades", []) or []:
        try:
            entry = _parse_date(tr.get("entry_date"))
            exit_d = _parse_date(tr.get("exit_date"))
        except (ValueError, KeyError):
            return False
        if entry < started or exit_d < started:
            return False
        if exit_d < entry + timedelta(days=lock):
            return False
        if tr.get("hold_days") is not None and int(tr["hold_days"]) < lock:
            return False
    curve = account.get("equity_curve") or []
    if not curve:
        return False
    for pt in curve:
        try:
            if _parse_date(pt.get("date")) < started:
                return False
        except ValueError:
            return False
    return True


def load_autopilot_account(path: Path = DEFAULT_AUTOPILOT_FILE) -> dict[str, Any]:
    if not path.exists():
        acc = _new_empty_account(AutopilotConfig())
        save_autopilot_account(acc, path)
        return acc
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "cash" in data and "config" in data:
            if not _live_account_is_honest(data):
                # 旧版/被污染的托管账户：清零后严格从当前日重新起算
                cfg = AutopilotConfig(**(data.get("config") or {}))
                acc = _new_empty_account(cfg, date.today())
                save_autopilot_account(acc, path)
                return acc
            data.setdefault("pending_buys", [])
            data.setdefault("pending_sells", [])
            data.setdefault("daily_flows", {})
            return data
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    acc = _new_empty_account(AutopilotConfig())
    save_autopilot_account(acc, path)
    return acc


def update_autopilot_config(
    overrides: dict[str, Any],
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """原地更新已有持续托管账户的策略配置（保留现金、持仓、成交历史与 T+7 锁定，绝不篡改 initial_capital）。"""
    acc = load_autopilot_account(path)
    cur = dict(acc.get("config") or {})
    allowed_keys = {
        "platform", "cost_mode", "fee_rate", "withdraw_fee_rate", "engine", "focus",
        "horizon", "lookback_days", "rebalance_every", "refit_every", "max_positions",
        "max_single_weight", "cash_reserve", "buy_threshold", "stop_loss", "take_profit",
        "max_hold_days", "max_drawdown_limit", "sizing_mode", "diversify_tiers",
        "cost_stress_check", "max_category_weight", "max_pair_correlation",
        "dd_throttle_start", "capacity_check", "max_liquidity_participation",
    }
    for k, v in (overrides or {}).items():
        if k in allowed_keys and v is not None:
            cur[k] = v
    cur["initial_capital"] = float((acc.get("config") or {}).get("initial_capital", 100_000.0))
    acc["config"] = asdict(AutopilotConfig(**cur).normalized())
    save_autopilot_account(acc, path)
    return build_autopilot_snapshot(acc, grouped=grouped)


def reset_autopilot_account(
    cfg: AutopilotConfig | dict[str, Any] | None = None,
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
    seed_days: int = 0,
) -> dict[str, Any]:
    """重置持久化托管账户：严格从今日 (date.today()) 以 100% 现金起算。

    禁止任何形式的 ``seed_days`` 回溯初始化——历史回测只在「历史真实演练」中展示，
    永远不得伪装成托管账户已经发生的持仓或盈利。
    """
    if int(seed_days or 0) > 0:
        raise ValueError("托管账户禁止回溯历史日期初始化，必须严格从当前日以纯现金起算")
    c = (cfg if isinstance(cfg, AutopilotConfig) else AutopilotConfig(**(cfg or {}))).normalized()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    today = date.today()
    _, start_closes = _latest_real_closes(grouped)
    acc = _new_empty_account(c, today)
    cm = get_cost_preset(c.platform)
    if start_closes:
        alloc_each = c.initial_capital / len(start_closes)
        acc["bench_shares"] = {
            iid: alloc_each / (px * cm.buy_cost_multiplier) for iid, px in start_closes.items() if px > 0
        }
        acc["start_closes"] = start_closes
    save_autopilot_account(acc, path)
    return build_autopilot_snapshot(acc, grouped=grouped)


def _latest_real_closes(grouped: dict[str, list[MarketRecord]]) -> tuple[date, dict[str, float]]:
    """返回 (真实行情最新交易日, 仅含该交易日有报价的标的收盘价)。

    最新交易日停更/缺报价的标的不会混入，避免拿陈旧价格冒充当前真实市价成交。
    """
    dated: list[tuple[date, str, float]] = []
    for iid, recs in grouped.items():
        if not recs:
            continue
        last = recs[-1]
        if last.price is not None and float(last.price) > 0:
            dated.append((last.date, iid, float(last.price)))
    if not dated:
        return date.today(), {}
    as_of = max(d for d, _, _ in dated)
    closes = {iid: px for d, iid, px in dated if d == as_of}
    return as_of, closes


def build_autopilot_snapshot(
    account: dict[str, Any],
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
) -> dict[str, Any]:
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    as_of, close_map = _latest_real_closes(grouped)
    cfg = AutopilotConfig(**account.get("config", {})).normalized()
    cm, full_cm, withdraw_rate = _resolve_cost_models(cfg)
    display_day = max(as_of, date.today())
    open_out = _enrich_open_lots(account.get("open_lots", []), close_map, display_day)
    eq_curve = list(account.get("equity_curve", []))
    closed = list(account.get("closed_trades", []))

    summary = _compute_metrics(
        cfg=cfg,
        cm=cm,
        equity_curve=eq_curve,
        closed_trades=closed,
        open_positions=open_out,
        buy_count=int(account.get("buy_count", 0)),
        sell_count=int(account.get("sell_count", 0)),
        total_fees=float(account.get("total_fees_paid", 0.0)),
        realized_pnl=float(account.get("realized_pnl", 0.0)),
        t7_lock_blocks=int(account.get("t7_lock_blocks", 0)),
        total_traded_notional=float(account.get("total_traded_notional", 0.0)),
        kill_switch_triggered=bool(account.get("kill_switch_triggered", False)),
        kill_switch_reason=account.get("kill_switch_reason"),
        universe_size=len(grouped),
        data_source="steamdt_real_kline_365d",
    )
    wallet = _wallet_summary(account, cfg, withdraw_rate)
    summary, fee_breakdown, platform_comparison = _attach_fee_and_cashout(
        summary, cfg, cm, full_cm, withdraw_rate, eq_curve, closed, open_out, wallet=wallet
    )
    return {
        "mode": "live_autopilot",
        "config": asdict(cfg),
        "summary": summary,
        "wallet": wallet,
        "fee_breakdown": fee_breakdown,
        "platform_comparison": platform_comparison,
        "equity_curve": eq_curve[-260:],
        "item_attribution": _compute_attribution(closed, open_out),
        "open_positions": open_out,
        "pending_buys": list(account.get("pending_buys") or []),
        "pending_sells": [
            {
                **order,
                "mark_price": round(
                    float(close_map.get(order.get("item_id"), order.get("ref_price", 0.0)) or 0.0), 2
                ),
            }
            for order in (account.get("pending_sells") or [])
        ],
        "trades": list(reversed(closed[-200:])),
        "decision_log": list(reversed(account.get("decision_log", [])[-DECISION_LOG_KEEP_COUNT:])),
        "last_hourly_decision_slot": account.get("last_hourly_decision_slot"),
        "last_hourly_decision_at": account.get("last_hourly_decision_at"),
        "auto_step": {
            "enabled": bool((account.get("auto_step") or {}).get("enabled", True) is not False),
            "last_bar": (account.get("auto_step") or {}).get("last_bar"),
            "last_run_at": (account.get("auto_step") or {}).get("last_run_at"),
            "last_run_date": (account.get("auto_step") or {}).get("last_run_date"),
        },
        "updated_at": account.get("updated_at"),
    }


def _daily_flows(account: dict[str, Any]) -> dict[str, float]:
    flows = account.get("daily_flows")
    if not isinstance(flows, dict):
        flows = {}
        account["daily_flows"] = flows
    return flows


def _adjust_bench_for_flow(
    account: dict[str, Any],
    amount: float,
    close_map: dict[str, float],
    cm: CostModel,
) -> None:
    """让等权基准同步跟随外部资金流：入金按当前价增持，出金等比例减持。"""
    shares = account.get("bench_shares") or {}
    if not shares or abs(amount) < 1e-9:
        return
    start_closes = account.get("start_closes") or {}
    if amount > 0:
        names = [iid for iid in shares if float(close_map.get(iid, 0.0) or 0.0) > 0]
        if not names:
            names = list(shares)
        if not names:
            return
        alloc = amount / len(names)
        for iid in names:
            px = float(close_map.get(iid, start_closes.get(iid, 0.0)) or 0.0)
            if px <= 0:
                continue
            shares[iid] = float(shares.get(iid, 0.0)) + alloc / (px * cm.buy_cost_multiplier)
    else:
        bench_val = sum(
            float(sh) * float(close_map.get(iid, start_closes.get(iid, 0.0)) or 0.0)
            for iid, sh in shares.items()
        )
        if bench_val <= 0:
            return
        factor = max(0.0, 1.0 + float(amount) / bench_val)
        for iid in list(shares):
            shares[iid] = float(shares[iid]) * factor


def _update_equity_point(
    account: dict[str, Any],
    as_of: date,
    close_map: dict[str, float],
) -> tuple[float, float, float]:
    mv = 0.0
    for lot in account.get("open_lots", []):
        px = float(close_map.get(lot["item_id"], lot.get("last_price", lot["entry_raw_price"])))
        lot["last_price"] = px
        mv += float(lot["qty"]) * px
    cash = float(account["cash"])
    equity = cash + mv
    peak = max(float(account.get("peak_equity", equity)), equity)
    account["peak_equity"] = round(peak, 2)
    equity_dd = (peak - equity) / peak if peak > 0 else 0.0
    exposure = mv / equity if equity > 0 else 0.0

    bench_shares = account.get("bench_shares") or {}
    start_closes = account.get("start_closes") or {}
    bench_eq = sum(
        float(sh) * float(close_map.get(iid, start_closes.get(iid, 0.0)))
        for iid, sh in bench_shares.items()
    )
    flows = _daily_flows(account)
    has_flows = any(abs(float(v)) > 1e-9 for v in flows.values())
    initial_cap = float(account["config"]["initial_capital"])
    if bench_eq <= 0:
        bench_eq = max(0.0, initial_cap + sum(float(v) for v in flows.values()))

    date_iso = as_of.isoformat()
    flow_today = float(flows.get(date_iso, 0.0) or 0.0)
    curve = account.setdefault("equity_curve", [])
    prev_pt = None
    for p in reversed(curve):
        if p.get("date") != date_iso:
            prev_pt = p
            break
    prev_eq = float(prev_pt["equity"]) if prev_pt else initial_cap
    prev_twr = float(prev_pt.get("twr_index", 1.0)) if prev_pt else 1.0
    twr_index = prev_twr
    if prev_eq > 0:
        r = (equity - flow_today) / prev_eq - 1.0
        if not (prev_pt is None and abs(flow_today) < 1e-9 and abs(equity - prev_eq) < 1e-6):
            twr_index = prev_twr * (1.0 + r)
    prior_twr = [float(q.get("twr_index", 1.0)) for q in curve if q.get("date") != date_iso]
    peak_twr = max(prior_twr + [twr_index]) if prior_twr else 1.0
    twr_dd = (peak_twr - twr_index) / peak_twr if peak_twr > 0 else 0.0
    dd = twr_dd if has_flows else equity_dd

    pt = {
        "date": date_iso,
        "equity": round(equity, 2),
        "cash": round(cash, 2),
        "market_value": round(mv, 2),
        "benchmark_equity": round(bench_eq, 2),
        "drawdown": round(dd, 4),
        "twr_index": round(twr_index, 6),
        "twr_drawdown": round(twr_dd, 4),
        "flow": round(flow_today, 2),
        "exposure": round(exposure, 4),
        "open_count": len(account.get("open_lots", [])),
    }
    if curve and curve[-1]["date"] == pt["date"]:
        curve[-1] = pt
    else:
        curve.append(pt)
    account["last_date"] = as_of.isoformat()
    return equity, dd, exposure


def mark_autopilot_live(
    *,
    execute_exits: bool = True,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """按最新真实市场价格盯市重估托管账户（触发风控信号时只挂卖单，次日成交）。

    严格规则：
      - 成交日一律取真实系统日期 ``today``，绝不使用数据里的历史日期回填；
      - 估值/成交价只取最新交易日的真实市场收盘价（``close_map``）；
      - 卖出信号在 t 日收盘生成，必须等出现更新的一根真实日线（``as_of > signal_date``）
        才按该日收盘价成交；信号日当天绝不成交，避免与买入侧不对称的同 bar 偏差；
      - T+7 冷却期未满的批次即使触发止盈止损也绝不挂卖/卖出。
    """
    account = load_autopilot_account(path)
    is_real_data = grouped is None
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    today = date.today()
    as_of, close_map = _latest_real_closes(grouped)
    cfg = AutopilotConfig(**account["config"]).normalized()
    cm, _, withdraw_rate = _resolve_cost_models(cfg)
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(cm.trade_lock_days))

    sells_today: list[str] = []
    queued_sells: list[str] = []
    journal_entries: list[dict[str, Any]] = []

    equity, dd, exposure = _update_equity_point(account, today, close_map)
    if not account.get("kill_switch_triggered") and dd >= cfg.max_drawdown_limit:
        account["kill_switch_triggered"] = True
        account["kill_switch_reason"] = f"回撤 {dd*100:.2f}% 触及熔断线 {cfg.max_drawdown_limit*100:.0f}%"

    # 1) 执行此前交易日挂出的卖单（等出现更新的一根真实日线才成交）
    if execute_exits:
        sells_today.extend(
            _execute_pending_sells_live(
                account,
                cfg=cfg,
                cm=cm,
                close_map=close_map,
                as_of=as_of,
                today=today,
                lock_days=lock_days,
                is_real_data=is_real_data,
                grouped=grouped,
                journal_entries=journal_entries,
            )
        )

    # 2) 盯市触发新的风控出场信号：只挂单，不按信号当日收盘价立即成交
    if execute_exits:
        pending_lot_ids = {str(o.get("lot_id")) for o in (account.get("pending_sells") or [])}
        for lot in account.get("open_lots", []):
            lid = str(lot.get("lot_id") or "")
            if lid in pending_lot_ids:
                continue
            px = float(close_map.get(lot["item_id"], lot.get("last_price", lot["entry_raw_price"])))
            ret = (px * cm.sell_keep_ratio * float(lot["qty"]) - float(lot["cost_basis"])) / max(
                float(lot["cost_basis"]), 1e-6
            )
            hold = (today - _parse_date(lot["entry_date"])).days
            reason = None
            if account.get("kill_switch_triggered"):
                reason = "KILL_SWITCH"
            elif ret <= -cfg.stop_loss:
                reason = "STOP_LOSS"
            elif ret >= cfg.take_profit:
                reason = "TAKE_PROFIT"
            elif hold >= cfg.max_hold_days:
                reason = "MAX_HOLD"
            if not reason:
                continue
            if today >= _parse_date(lot["unlock_date"]) and hold >= lock_days:
                if _queue_sell_order(account, lot, reason=reason, as_of=as_of, ref_price=px, est_net_return=ret):
                    queued_sells.append(f"{lot['item_id']}({reason} 待下一交易日成交)")
            else:
                account["t7_lock_blocks"] = int(account.get("t7_lock_blocks", 0)) + 1

    if account.get("kill_switch_triggered"):
        account["pending_buys"] = []

    if sells_today:
        equity, dd, exposure = _update_equity_point(account, today, close_map)

    if sells_today or queued_sells:
        if sells_today and queued_sells:
            note = "盯市风控：执行此前挂出的卖单，并挂出新的卖单等待下一交易日收盘成交"
        elif sells_today:
            note = "盯市风控：执行此前挂出的卖单（信号日→次日收盘成交）"
        else:
            note = "盯市风控：已挂出卖单，等待下一交易日收盘成交"
        account.setdefault("decision_log", []).append(
            {
                "date": today.isoformat(),
                "quote_date": as_of.isoformat(),
                "equity": round(equity, 2),
                "cash": round(float(account["cash"]), 2),
                "exposure": round(exposure, 4),
                "buys": [],
                "sells": sells_today,
                "queued_sells": queued_sells,
                "pending_sell_count": len(account.get("pending_sells") or []),
                "top_signals": [],
                "note": note,
            }
        )

    if is_real_data and journal_entries:
        append_journal_entries(journal_entries)

    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account, grouped=grouped)


def _queue_sell_order(
    account: dict[str, Any],
    lot: dict[str, Any],
    *,
    reason: str,
    as_of: date,
    ref_price: float,
    est_net_return: float | None = None,
) -> bool:
    """为单个持仓批次挂出待成交卖单；同一批次不重复挂单。"""
    pending = account.setdefault("pending_sells", [])
    lid = str(lot.get("lot_id") or "")
    if any(str(o.get("lot_id")) == lid for o in pending):
        return False
    pending.append(
        {
            "order_id": uuid.uuid4().hex[:8],
            "action": "SELL",
            "lot_id": lid,
            "item_id": lot["item_id"],
            "signal_date": as_of.isoformat(),
            "created_at": _now_iso(),
            "reason": reason,
            "ref_price": round(float(ref_price), 2),
            "qty": int(lot.get("qty", 0)),
            "entry_date": lot.get("entry_date"),
            "unlock_date": lot.get("unlock_date"),
            "est_net_return": round(float(est_net_return), 4) if est_net_return is not None else None,
        }
    )
    return True


def _execute_pending_sells_live(
    account: dict[str, Any],
    *,
    cfg: AutopilotConfig,
    cm: CostModel,
    close_map: dict[str, float],
    as_of: date,
    today: date,
    lock_days: int,
    is_real_data: bool,
    grouped: dict[str, list[MarketRecord]],
    journal_entries: list[dict[str, Any]],
) -> list[str]:
    """执行此前交易日挂出的卖单：仅当 ``as_of > signal_date`` 时按新 bar 收盘价成交。"""
    pending = list(account.get("pending_sells") or [])
    if not pending:
        return []
    as_of_iso = as_of.isoformat()
    lots_by_id = {str(l.get("lot_id")): l for l in account.get("open_lots", [])}
    executed: list[str] = []
    keep: list[dict[str, Any]] = []
    removed_ids: set[str] = set()
    for order in pending:
        sig_date = str(order.get("signal_date") or "")
        if not sig_date or sig_date >= as_of_iso:
            keep.append(order)
            continue
        lid = str(order.get("lot_id") or "")
        lot = lots_by_id.get(lid)
        if lot is None:
            continue  # 批次已不存在（手工处理或重置），挂单作废
        iid = str(lot["item_id"])
        px = float(close_map.get(iid, 0.0) or 0.0)
        if px <= 0:
            keep.append(order)
            continue
        if today < _parse_date(lot["unlock_date"]) or (today - _parse_date(lot["entry_date"])).days < lock_days:
            keep.append(order)
            continue
        reason = str(order.get("reason") or "SELL")
        net_proc, s_fee, trade = _execute_sell_lot(lot, today, px, cm, reason)
        trade["signal_date"] = sig_date
        trade["exec_price_basis"] = "next_bar_close"
        account["cash"] = round(float(account["cash"]) + net_proc, 2)
        account["total_fees_paid"] = round(float(account["total_fees_paid"]) + s_fee, 2)
        account["total_traded_notional"] = round(float(account["total_traded_notional"]) + net_proc, 2)
        account["realized_pnl"] = round(float(account["realized_pnl"]) + float(trade["net_pnl"]), 2)
        account["sell_count"] = int(account.get("sell_count", 0)) + 1
        account.setdefault("closed_trades", []).append(trade)
        removed_ids.add(lid)
        executed.append(
            f"{iid}({reason} {trade['net_return']*100:+.1f}% [信号{sig_date}→成交{as_of_iso}])"
        )
        if is_real_data:
            rec_last = grouped.get(iid, [None])[-1]
            journal_entries.append(
                _make_sell_journal_entry(
                    account_mode="live_autopilot",
                    cfg=cfg,
                    trading_cm=cm,
                    lot=lot,
                    trade=trade,
                    exec_date=today.isoformat(),
                    exec_price_basis="next_bar_close",
                    rec=rec_last,
                )
            )
    if removed_ids:
        account["open_lots"] = [
            l for l in account.get("open_lots", []) if str(l.get("lot_id")) not in removed_ids
        ]
    account["pending_sells"] = keep
    return executed


def _execute_pending_buys_live(
    account: dict[str, Any],
    *,
    cfg: AutopilotConfig,
    cm: CostModel,
    full_cm: CostModel,
    close_map: dict[str, float],
    as_of: date,
    today: date,
    lock_days: int,
    is_real_data: bool,
    grouped: dict[str, list[MarketRecord]],
    journal_entries: list[dict[str, Any]],
) -> list[str]:
    """执行此前交易日挂出的买单：只在出现更新一根真实 bar 后按该 bar 收盘价成交。

    修复旧版 ``step_autopilot_live`` 用「生成信号当天收盘价」立即成交的同 bar 偏差：
    信号日 t 的挂单必须等到 ``as_of > signal_date``（下一根真实日线）才可成交，
    成交日仍记为真实系统日 ``today``，并在成交流水中保留 signal_date。
    """
    pending = list(account.get("pending_buys") or [])
    if not pending:
        return []
    executed: list[str] = []
    keep: list[dict[str, Any]] = []
    as_of_iso = as_of.isoformat()
    for order in pending:
        sig_date = str(order.get("signal_date") or "")
        if not sig_date or sig_date >= as_of_iso:
            keep.append(order)
            continue
        iid = str(order.get("item_id") or "")
        raw_px = float(close_map.get(iid, 0.0))
        if raw_px <= 0:
            keep.append(order)
            continue
        exec_px = raw_px * cm.buy_cost_multiplier
        budget = min(float(order.get("budget", 0.0)), float(account.get("cash", 0.0)))
        qty = math.floor(budget / exec_px) if exec_px > 0 else 0
        if qty < 1 or qty * exec_px < cfg.min_order_notional:
            # 价格变化导致不足 1 件或低于最小下单额：挂单作废，不追高
            continue
        cost_basis = qty * exec_px
        b_fee = qty * (exec_px - raw_px)
        account["cash"] = round(float(account["cash"]) - cost_basis, 2)
        account["total_fees_paid"] = round(float(account.get("total_fees_paid", 0.0)) + b_fee, 2)
        account["total_traded_notional"] = round(float(account.get("total_traded_notional", 0.0)) + cost_basis, 2)
        account["buy_count"] = int(account.get("buy_count", 0)) + 1
        unlock = today + timedelta(days=lock_days)
        new_lot = {
            "lot_id": uuid.uuid4().hex[:8],
            "item_id": iid,
            "signal_date": sig_date,
            "quote_date": as_of_iso,
            "entry_date": today.isoformat(),
            "unlock_date": unlock.isoformat(),
            "exec_price_basis": "next_bar_close",
            "price_source": "steamdt_real_kline_next_close",
            "buy_platform": order.get("buy_platform") or str(cfg.platform).upper(),
            "best_sell_platform": order.get("best_sell_platform"),
            "qty": qty,
            "entry_raw_price": round(raw_px, 2),
            "entry_exec_price": round(exec_px, 2),
            "cost_basis": round(cost_basis, 2),
            "entry_fees": round(b_fee, 2),
            "last_price": round(raw_px, 2),
            "entry_prob": order.get("p_up"),
            "price_tier": order.get("price_tier"),
            "price_tier_label": order.get("price_tier_label"),
            "entry_reason": order.get("reason", ""),
            "entry_analysis": order.get("analysis") or {},
            "entry_features": order.get("features") or [],
        }
        account.setdefault("open_lots", []).append(new_lot)
        executed.append(f"{iid}×{qty}@{raw_px:.0f} [信号{sig_date}→成交{as_of_iso}]")
        if is_real_data:
            rec_last = grouped.get(iid, [None])[-1]
            journal_entries.append(
                _make_buy_journal_entry(
                    account_mode="live_autopilot",
                    cfg=cfg,
                    trading_cm=cm,
                    full_cm=full_cm,
                    lot=new_lot,
                    signal_date=sig_date,
                    exec_date=today.isoformat(),
                    exec_price_basis="next_bar_close",
                    rec=rec_last,
                    analysis=order.get("analysis") or {},
                    features=order.get("features") or [],
                )
            )
    account["pending_buys"] = keep
    return executed


def _step_shadow(book, today, signal_as_of, scores, grouped, cm, lock_days, focus):
    """Independent paper sampler: one unit, one lot, dated observed bars only."""
    day = today.isoformat()
    book.setdefault('cash', 1000.0)
    lot = book.get('lot')
    if lot:
        rs = grouped.get(lot['item_id'], [])
        if day < lot['unlock_date'] or not rs or rs[-1].date != today or not rs[-1].price > 0:
            return
        proceeds = float(rs[-1].price) * cm.sell_keep_ratio
        book['cash'] += proceeds
        book.setdefault('closed', []).append(dict(lot, exit_date=day, proceeds=proceeds, net_pnl=proceeds-lot['cost']))
        book['lot'] = None
    if book.get('last_entry') == day or signal_as_of >= today:
        return
    for iid, sc in sorted(scores.items(), key=lambda row: (-float(row[1]['edge']), row[0])):
        rs = grouped.get(iid, [])
        if not rs or rs[-1].date != today:
            continue
        px = float(rs[-1].price)
        cost = px * cm.buy_cost_multiplier
        if 0 < cost <= min(100., book['cash']) and item_matches_focus(iid, px, focus):
            book['lot'] = dict(item_id=iid, signal_date=signal_as_of.isoformat(), entry_date=day,
                               unlock_date=(today+timedelta(days=lock_days)).isoformat(), cost=cost,
                               p_up=sc.get('p_up'), exp_ret=sc.get('exp_ret'), basis='observed_bar_proxy')
            book['cash'] -= cost
            book['last_entry'] = day
            break


def step_autopilot_live(
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
    monitor_path: Path | None = None,
    experiment_path: Path | None = None,
    calibration_state_path: Path | None = None,
    force_replan: bool = False,
    trigger_source: str = "manual",
    execution_mode: str | None = None,
) -> dict[str, Any]:
    """用最新真实行情重训/打分并执行一轮 AI 自动买卖调仓。

    双模式严格隔离：
      - **实时托管默认 ``execution_mode="live_instant"``**（当 ``grouped is None`` 或显式指定）：
        信号仅使用**已走完的昨日及更早日线（``r.date < as_of``）**，彻底不含今日未收盘价格；
        决策产生后**立刻按当下最新真实市价（``close_map``）成交**，``signal_date < entry_date``，
        且自成交日起严格锁定 **T+7**（7 天内严禁卖出）。
      - **历史回测 / ``execution_mode="next_bar_close"``**：
        保留原有次日收盘价（``next_bar_close``）撮合规则，防止历史回测同 bar 偏差。

    v1.23.0：每次 step 会把全横截面打分写入实时方向预测台账（``direction_predictions.jsonl``），
    并记录一次模型拟合实验（``model_experiments.jsonl``），供在线校准监控与冠军-挑战者对比。
    v1.24.0：真实行情下校准器候选会与 ``calibration_state.json`` 里持久化的线上冠军在同一
    OOF holdout 上比较，仅当显著更优才晋级（见 ``calibration_registry``）。
    """
    account = load_autopilot_account(path)
    is_real_data = grouped is None
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    effective_mode = execution_mode or ("live_instant" if is_real_data else "next_bar_close")
    is_instant = effective_mode == "live_instant"

    today = date.today()
    data_as_of, close_map = _latest_real_closes(grouped)
    as_of = min(data_as_of, today)
    cfg = AutopilotConfig(**account["config"]).normalized()
    cm, full_cm, withdraw_rate = _resolve_cost_models(cfg)
    stress_cm = _stress_cost_model(cfg, cm) if cfg.cost_stress_check else None
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(cm.trade_lock_days))

    # 实时即时成交模式下：信号严格基于已完成的前一日及更早日线（r.date < as_of），绝不偷看今日未收盘价
    signal_grouped = grouped
    signal_as_of = as_of
    if is_instant:
        prior_grouped = {
            iid: [r for r in recs if r.date < as_of]
            for iid, recs in grouped.items()
        }
        prior_grouped = {iid: recs for iid, recs in prior_grouped.items() if len(recs) >= 30}
        if len(prior_grouped) >= max(5, min(20, len(grouped) // 2)):
            signal_grouped = prior_grouped
            signal_as_of = max(recs[-1].date for recs in prior_grouped.values())

    panel = _prepare_panel_data(signal_grouped)
    cstate = calibration_state_path
    if cstate is None and is_real_data:
        from .calibration_registry import DEFAULT_CALIBRATION_STATE

        cstate = DEFAULT_CALIBRATION_STATE
    bundle = _fit_engines_as_of(panel, signal_as_of, cfg.horizon, cfg.engine, calibration_state_path=cstate)
    scores = _score_universe(bundle, panel, signal_as_of)

    # 在线校准监控：记录全横截面概率与市场状态（仅真实行情或显式指定台账路径）
    if scores and (is_real_data or monitor_path is not None):
        try:
            from . import model_monitor as _mm
            from .probability_calibration import calibration_summary

            mpath = monitor_path or _mm.DEFAULT_DIRECTION_LEDGER
            _mm.record_direction_predictions(
                [
                    {
                        "item_id": iid,
                        "p_up": sc.get("p_up"),
                        "p_up_raw": sc.get("p_up_raw"),
                        "p_lr": sc.get("p_lr"),
                        "p_hgb": sc.get("p_hgb"),
                        "p_et": sc.get("p_et"),
                        "edge": sc.get("edge"),
                        "exp_ret": sc.get("exp_ret"),
                        "calibration_method": sc.get("calibration_method"),
                        "regime": sc.get("regime"),
                        "breadth_regime": sc.get("breadth_regime"),
                        "anchor_price": float(close_map.get(iid, 0.0)),
                        "model_version": (bundle or {}).get('calibration_version') or None,
                    }
                    for iid, sc in scores.items()
                ],
                as_of_date=as_of.isoformat(),
                horizon=cfg.horizon,
                engine=cfg.engine,
                path=mpath,
            )
            if bundle is not None:
                epath = experiment_path or _mm.DEFAULT_EXPERIMENT_LOG
                cal_meta = calibration_summary(bundle.get("calibrator"))
                _mm.record_experiment(
                    "fit",
                    {
                        "as_of": as_of.isoformat(),
                        "engine": cfg.engine,
                        "horizon": cfg.horizon,
                        "regime": str((bundle.get("market_regimes") or {}).get(as_of, "unknown")),
                        "breadth_regime": str((bundle.get("market_breadth") or {}).get(as_of, "unknown")),
                        "train_samples": bundle.get("train_samples"),
                        "total_samples": bundle.get("total_samples"),
                        "calibration_samples": bundle.get("calibration_samples"),
                        "calibration_source": bundle.get("calibration_source"),
                        "oof_folds": bundle.get("oof_folds"),
                        "calibration": cal_meta,
                        "calibration_version": bundle.get("calibration_version"),
                        "calibration_decision": bundle.get("calibration_decision"),
                        "calibration_holdout": bundle.get("calibration_holdout"),
                        "scored_items": len(scores),
                        "top_edge": max((float(s.get("edge") or 0.0) for s in scores.values()), default=None),
                        "top_p_up": max((float(s.get("p_up") or 0.0) for s in scores.values()), default=None),
                    },
                    path=epath,
                    dedupe_key=f"{as_of.isoformat()}|{cfg.engine}|{cfg.horizon}",
                )
        except Exception:
            pass

    buys_today: list[str] = []
    sells_today: list[str] = []
    queued_sells: list[str] = []
    journal_entries: list[dict[str, Any]] = []

    # 0) 先按最新收盘盯市更新净值/回撤（熔断判定先于出场信号）
    equity, dd, exposure = _update_equity_point(account, today, close_map)
    if not account.get("kill_switch_triggered") and dd >= cfg.max_drawdown_limit:
        account["kill_switch_triggered"] = True
        account["kill_switch_reason"] = f"回撤 {dd*100:.2f}% 触及熔断线 {cfg.max_drawdown_limit*100:.0f}%"

    # 1) 执行此前交易日挂出的卖单（等出现更新的一根真实日线才按新 bar 收盘价成交）
    sells_today.extend(
        _execute_pending_sells_live(
            account,
            cfg=cfg,
            cm=cm,
            close_map=close_map,
            as_of=as_of,
            today=today,
            lock_days=lock_days,
            is_real_data=is_real_data,
            grouped=grouped,
            journal_entries=journal_entries,
        )
    )

    # 1a) 当前出场信号（SL/TP/MAX_HOLD/MODEL_SELL/KILL_SWITCH）：
    #     - live_instant：仅对已满 T+7 的批次按当下最新真实市价即时成交；
    #     - next_bar_close：挂卖单等待下一根日线成交。
    pending_lot_ids = {str(o.get("lot_id")) for o in (account.get("pending_sells") or [])}
    removed_instant_lot_ids: set[str] = set()
    for lot in list(account.get("open_lots", [])):
        lot_id = str(lot.get("lot_id") or "")
        if lot_id in pending_lot_ids:
            continue
        px = float(close_map.get(lot["item_id"], lot.get("last_price", lot["entry_raw_price"])))
        ret = (px * cm.sell_keep_ratio * float(lot["qty"]) - float(lot["cost_basis"])) / max(
            float(lot["cost_basis"]), 1e-6
        )
        hold = (today - _parse_date(lot["entry_date"])).days
        sc = scores.get(lot["item_id"])
        reason = None
        if account.get("kill_switch_triggered"):
            reason = "KILL_SWITCH"
        elif ret <= -cfg.stop_loss:
            reason = "STOP_LOSS"
        elif ret >= cfg.take_profit:
            reason = "TAKE_PROFIT"
        elif hold >= cfg.max_hold_days:
            reason = "MAX_HOLD"
        elif sc and float(sc["edge"]) <= -cfg.buy_threshold:
            reason = "MODEL_SELL"

        if not reason:
            continue
        if today >= _parse_date(lot["unlock_date"]) and hold >= lock_days:
            if is_instant:
                net_proc, s_fee, trade = _execute_sell_lot(lot, today, px, cm, reason)
                trade["signal_date"] = signal_as_of.isoformat()
                trade["exec_price_basis"] = "live_quote_from_prior_close_signal"
                account["cash"] = round(float(account["cash"]) + net_proc, 2)
                account["total_fees_paid"] = round(float(account["total_fees_paid"]) + s_fee, 2)
                account["total_traded_notional"] = round(float(account["total_traded_notional"]) + net_proc, 2)
                account["realized_pnl"] = round(float(account["realized_pnl"]) + float(trade["net_pnl"]), 2)
                account["sell_count"] = int(account.get("sell_count", 0)) + 1
                account.setdefault("closed_trades", []).append(trade)
                removed_instant_lot_ids.add(lot_id)
                sells_today.append(
                    f"{lot['item_id']}({reason} {trade['net_return']*100:+.1f}% [即时¥{px:.2f}])"
                )
                if is_real_data:
                    rec_last = grouped.get(lot["item_id"], [None])[-1]
                    journal_entries.append(
                        _make_sell_journal_entry(
                            account_mode="live_autopilot",
                            cfg=cfg,
                            trading_cm=cm,
                            lot=lot,
                            trade=trade,
                            exec_date=today.isoformat(),
                            exec_price_basis="live_quote_from_prior_close_signal",
                            rec=rec_last,
                        )
                    )
            else:
                if _queue_sell_order(account, lot, reason=reason, as_of=as_of, ref_price=px, est_net_return=ret):
                    queued_sells.append(f"{lot['item_id']}({reason} 待下一交易日成交)")
        else:
            account["t7_lock_blocks"] = int(account.get("t7_lock_blocks", 0)) + 1
    if removed_instant_lot_ids:
        account["open_lots"] = [
            l for l in account.get("open_lots", []) if str(l.get("lot_id")) not in removed_instant_lot_ids
        ]

    # 1b) 执行此前挂出的买单（live_instant 下清空历史遗留挂单并释放预算，统一走当下实时即时成交）
    if account.get("kill_switch_triggered"):
        account["pending_buys"] = []
    elif is_instant:
        # 旧版 next_bar_close 遗留的待买单：如果已到期先按实时价成交，未到期则释放交由下方实时信号重新即时建仓
        legacy_pending = list(account.get("pending_buys") or [])
        if legacy_pending:
            buys_today.extend(
                _execute_pending_buys_live(
                    account,
                    cfg=cfg,
                    cm=cm,
                    full_cm=full_cm,
                    close_map=close_map,
                    as_of=as_of,
                    today=today,
                    lock_days=lock_days,
                    is_real_data=is_real_data,
                    grouped=grouped,
                    journal_entries=journal_entries,
                )
            )
            # live_instant 下若仍有旧版 next_bar_close 遗留的未到期待买单，直接释放预算交由今日昨日日线信号即时成交
            if account.get("pending_buys"):
                account["pending_buys"] = []
                force_replan = True
    else:
        buys_today.extend(
            _execute_pending_buys_live(
                account,
                cfg=cfg,
                cm=cm,
                full_cm=full_cm,
                close_map=close_map,
                as_of=as_of,
                today=today,
                lock_days=lock_days,
                is_real_data=is_real_data,
                grouped=grouped,
                journal_entries=journal_entries,
            )
        )

    # 2) 生成下一交易日待成交买单（不再用当日收盘价立即成交）
    top_signals_note: list[str] = []
    note = ""
    import hashlib
    quote_key = hashlib.sha256(repr((as_of.isoformat(), sorted(close_map.items()))).encode()).hexdigest()
    last_gate = account.get('last_buy_gate') or {}
    retry_empty = (last_gate.get('date') == today.isoformat() and last_gate.get('empty')
                   and quote_key != last_gate.get('quote_key') and not buys_today
                   and not account.get('pending_buys'))
    already_stepped = (
        str(account.get("last_step_date") or "") == today.isoformat()
        and not force_replan and not retry_empty
    )
    if account.get("kill_switch_triggered"):
        note = str(account.get("kill_switch_reason") or "已触发熔断，暂停新开仓")
    elif already_stepped:
        note = "今日已完成 AI 调仓，同一交易日内不重复开新仓"
    else:
        pending_sell_lot_ids = {str(o.get("lot_id")) for o in (account.get("pending_sells") or [])}
        held_items = {
            lot["item_id"]
            for lot in account["open_lots"]
            if str(lot.get("lot_id")) not in pending_sell_lot_ids
        }
        pending_ids = {o.get('item_id') for o in (account.get('pending_buys') or [])}
        held_items.update(pending_ids)
        slots_free = max(0, cfg.max_positions - len(held_items))
        cash = float(account["cash"])
        pending_budget = sum(float(o.get("budget", 0.0)) for o in (account.get("pending_buys") or []))
        investable_cash = max(0.0, cash - equity * cfg.cash_reserve - pending_budget)
        threshold_candidates = [
            (iid, sc)
            for iid, sc in scores.items()
            if iid not in held_items
            and float(sc["edge"]) >= cfg.buy_threshold
            and close_map.get(iid, 0.0) > 0
            and item_matches_focus(iid, float(close_map.get(iid, 0.0)), cfg.focus)
        ]
        candidates = [
            (iid, sc)
            for iid, sc in threshold_candidates
            if cm.net_return(float(sc["exp_ret"]), cfg.horizon) > 0
            and (stress_cm is None or stress_cm.net_return(float(sc["exp_ret"]), cfg.horizon) > 0)
        ]
        for iid, sc in sorted(
            candidates,
            key=lambda kv: (
                max(0.0, cm.net_return(float(kv[1]["exp_ret"]), cfg.horizon)) * max(0.05, float(kv[1]["edge"]))
                if cfg.sizing_mode == "max_return"
                else float(kv[1]["edge"]) / max(float(kv[1]["vol"]), 0.01)
            ),
            reverse=True,
        )[:4]:
            top_signals_note.append(f"{iid} (P={float(sc['p_up'])*100:.0f}%, {sc['driver']})")

        held_tier_counts: dict[str, int] = {}
        for lot in account["open_lots"]:
            if str(lot.get("lot_id")) in pending_sell_lot_ids:
                continue
            t = _price_tier_bucket(float(lot.get("last_price", lot["entry_raw_price"])))
            held_tier_counts[t] = held_tier_counts.get(t, 0) + 1

        # 多平台实时智能比价（仅在 auto_best 且真实行情模式下调用官方 batch 接口，限流自动回退本地缓存）
        plat_cmp_map: dict[str, dict[str, Any]] = {}
        buy_close_map = dict(close_map)
        if is_real_data and cfg.platform == "auto_best" and candidates:
            try:
                from .platform_compare import analyze_platform_quotes, fetch_batch_platform_quotes

                top_cands = sorted(
                    candidates,
                    key=lambda kv: max(0.0, float(kv[1]["exp_ret"])) * max(0.05, float(kv[1]["edge"])),
                    reverse=True,
                )[:40]
                raw_batch = fetch_batch_platform_quotes([iid for iid, _ in top_cands])
                for iid, sc in top_cands:
                    cmp = analyze_platform_quotes(
                        iid,
                        raw_batch.get(iid, []),
                        expected_return=float(sc.get("exp_ret") or 0.0),
                    )
                    if cmp.get("available") and cmp.get("best_buy"):
                        plat_cmp_map[iid] = cmp
                        buy_close_map[iid] = float(cmp["best_buy"]["sell_price"])
            except Exception:
                plat_cmp_map = {}
                buy_close_map = dict(close_map)

        # 挂单深度容量：无论是否 auto_best 都用最新平台报价限仓，避免「买得进、T+7 卖不掉」
        capacity_map: dict[str, dict[str, Any]] = {}
        capacity_blocked: list[str] = []
        if cfg.capacity_check and candidates:
            try:
                from .capacity import capacity_blocks_item, capacity_map_for_items
                from .platform_compare import get_cached_platform_quotes

                cached_quotes = get_cached_platform_quotes()
                quotes_by_item: dict[str, list[dict[str, Any]]] = {
                    iid: list(cached_quotes.get(iid) or [])
                    for iid, _ in candidates
                    if cached_quotes.get(iid)
                }
                for iid, cmp in plat_cmp_map.items():
                    plats = cmp.get("platforms") or []
                    if plats:
                        quotes_by_item[iid] = [
                            {
                                "platform": p.get("platform"),
                                "sell_price": p.get("sell_price"),
                                "sell_count": p.get("sell_count"),
                                "bidding_price": p.get("bidding_price"),
                                "bidding_count": p.get("bidding_count"),
                            }
                            for p in plats
                        ]
                capacity_map = capacity_map_for_items(
                    quotes_by_item,
                    grouped=grouped,
                    price_hint_map=buy_close_map,
                    participation_rate=cfg.max_liquidity_participation,
                )
                for iid, _ in candidates:
                    cap = capacity_map.get(iid)
                    if not cap:
                        continue
                    blocked, _why = capacity_blocks_item(
                        cap,
                        exec_price=float(buy_close_map.get(iid, 0.0)) * cm.buy_cost_multiplier,
                        min_order_notional=cfg.min_order_notional,
                    )
                    if blocked:
                        capacity_blocked.append(iid)
            except Exception:
                capacity_map = {}
                capacity_blocked = []

        held_category_values = _held_category_values(
            account["open_lots"], buy_close_map, skip_lot_ids=pending_sell_lot_ids
        )
        held_corr_items = [
            str(lot["item_id"])
            for lot in account["open_lots"]
            if str(lot.get("lot_id")) not in pending_sell_lot_ids
        ]
        corr_ids = [iid for iid, _ in candidates] + held_corr_items
        corr_returns = (
            returns_map_for_items(grouped, corr_ids, as_of=as_of)
            if cfg.max_pair_correlation < 1.0 and corr_ids
            else {}
        )
        risk_scale = drawdown_throttle(dd, cfg.max_drawdown_limit, start_ratio=cfg.dd_throttle_start)
        plan_targets = _plan_diversified_buys(
            candidates,
            buy_close_map,
            held_tier_counts,
            cfg,
            cm,
            equity,
            investable_cash,
            slots_free,
            stress_cm=stress_cm,
            risk_scale=risk_scale,
            held_category_values=held_category_values,
            corr_returns=corr_returns,
            held_corr_items=held_corr_items,
            capacity_map=capacity_map,
        )
        pre_ai_committee: dict[str, Any] | None = None
        if plan_targets and is_real_data:
            try:
                from .ai_committee import evaluate_committee_for_decision, get_committee_settings

                c_cfg = get_committee_settings()
                if c_cfg.get("autopilot_enabled") and c_cfg.get("autopilot_mode") in ("vote_gate", "supplement"):
                    p_ids = [t[0] for t in plan_targets]
                    extra_pool = [iid for iid, _ in candidates[:12] if iid not in p_ids]
                    pre_ai_committee = evaluate_committee_for_decision(
                        p_ids,
                        mode=str(c_cfg.get("autopilot_mode")),
                        horizon=int(cfg.horizon),
                        platform=str(cfg.platform),
                        profile_ids=list(c_cfg.get("profile_ids") or []),
                        source="autopilot_sim",
                        extra_candidates=extra_pool,
                        as_of_date=as_of.isoformat(),
                    )
                    if pre_ai_committee and pre_ai_committee.get("enabled"):
                        veto_set = set(pre_ai_committee.get("vetoed_items") or [])
                        if veto_set:
                            plan_targets = [t for t in plan_targets if t[0] not in veto_set]
                        if c_cfg.get("autopilot_mode") == "supplement":
                            chosen_set = {t[0] for t in plan_targets}
                            cand_map = {iid: sc for iid, sc in candidates}
                            for nom in (pre_ai_committee.get("nominated_items") or [])[:2]:
                                niid = str(nom.get("item_id") or "")
                                if niid and niid not in chosen_set and niid in cand_map and niid not in veto_set:
                                    px_n = float(buy_close_map.get(niid, 0.0))
                                    if px_n > 0 and investable_cash >= px_n:
                                        budget = min(investable_cash * 0.15, max(px_n, cfg.min_order_notional))
                                        n_qty = max(1, math.floor(budget / px_n))
                                        if n_qty * px_n <= investable_cash:
                                            plan_targets.append((niid, cand_map[niid], n_qty * px_n, _price_tier_bucket(px_n), n_qty))
                                            chosen_set.add(niid)
            except Exception:
                pre_ai_committee = None

        if plan_targets:
            tiers_hit: set[str] = set()
            total_units = 0
            new_orders: list[dict[str, Any]] = []
            cash_before = float(account["cash"])
            for iid, sc, planned_target, p_tier, planned_qty in plan_targets:
                cmp = plat_cmp_map.get(iid)
                buy_plat_label = (cmp["best_buy"]["label"] if cmp else cfg.platform.upper())
                buy_plat_code = (cmp["best_buy"]["platform"] if cmp else cfg.platform.upper())
                sell_in_plat = (cmp["best_sell_in_platform"] if cmp else None)
                sell_out_plat = (cmp["best_sell_cash_out"] if cmp else None)
                raw_px = float(buy_close_map[iid])
                tiers_hit.add(p_tier)
                total_units += int(planned_qty)
                analysis = {
                    "p_up": sc["p_up"],
                    "p_up_raw": sc.get("p_up_raw"),
                    "calibration_method": sc.get("calibration_method"),
                    "p_lr": sc.get("p_lr"),
                    "p_hgb": sc.get("p_hgb"),
                    "p_et": sc.get("p_et"),
                    "edge": sc["edge"],
                    "exp_ret": sc["exp_ret"],
                    "vol_30d": sc["vol"],
                    "driver": sc["driver"],
                    "confidence_threshold": cfg.buy_threshold,
                    "sizing_mode": cfg.sizing_mode,
                    "price_tier": p_tier,
                    "price_tier_label": PRICE_TIER_LABELS.get(p_tier, p_tier),
                    "diversify_tiers": cfg.diversify_tiers,
                    "buy_platform": buy_plat_code,
                    "buy_platform_label": buy_plat_label,
                    "best_sell_platform": sell_in_plat["platform"] if sell_in_plat else None,
                    "best_sell_cash_out_platform": sell_out_plat["platform"] if sell_out_plat else None,
                    "est_sell_fee_rate": sell_in_plat["sell_fee_rate"] if sell_in_plat else cm.fee_rate,
                    "est_withdraw_fee_rate": sell_out_plat["withdraw_fee_rate"] if sell_out_plat else withdraw_rate,
                    "vs_buff_save_cash_out": cmp["vs_buff_save_cash_out"] if cmp else None,
                    "target_budget": round(float(planned_target), 2),
                    "portfolio_weight_pct": round(float(planned_target) / max(equity, 1e-6), 4),
                    "cash_before": round(cash_before, 2),
                    "equity_before": round(equity, 2),
                    "open_positions_before": len(account["open_lots"]),
                    "pending_orders_before": len(account.get("pending_buys") or []),
                    "fee_rate": cm.fee_rate,
                    "withdraw_fee_rate": withdraw_rate,
                    "execution_timing": "live_quote_from_prior_close_signal" if is_instant else "next_bar_close",
                    "prediction_id": f"{as_of.isoformat()}|{iid}|{cfg.horizon}|{cfg.engine}|live_autopilot",
                    "signal_as_of": signal_as_of.isoformat(),
                    "risk_scale": round(risk_scale, 3),
                    "dd_throttle_start": cfg.dd_throttle_start,
                    "max_liquidity_participation": cfg.max_liquidity_participation,
                    "capacity": {
                        k: (capacity_map.get(iid) or {}).get(k)
                        for k in (
                            "max_qty",
                            "entry_depth",
                            "exit_depth",
                            "bid_depth",
                            "liquidity_grade",
                            "quote_age_minutes",
                            "stale",
                        )
                    },
                }
                if is_instant:
                    # 实时即时成交：基于已走完昨日日线（signal_as_of < as_of）选品，立刻按当下真实市价成交，严格锁 T+7
                    exec_px = raw_px * cm.buy_cost_multiplier
                    avail_cash = float(account.get("cash", 0.0))
                    qty_fill = math.floor(min(float(planned_target), avail_cash) / exec_px) if exec_px > 0 else 0
                    if qty_fill < 1 or qty_fill * exec_px < cfg.min_order_notional:
                        continue
                    cost_basis = qty_fill * exec_px
                    b_fee = qty_fill * (exec_px - raw_px)
                    unlock = today + timedelta(days=lock_days)
                    reason_str = (
                        f"[{PRICE_TIER_LABELS.get(p_tier, p_tier)} · {buy_plat_label}买] "
                        f"P(UP)={float(sc['p_up'])*100:.1f}% · {sc['driver']}（信号{signal_as_of.isoformat()}→即时成交¥{raw_px:.2f}）"
                    )
                    new_lot = {
                        "lot_id": uuid.uuid4().hex[:8],
                        "item_id": iid,
                        "signal_date": signal_as_of.isoformat(),
                        "quote_date": as_of.isoformat(),
                        "entry_date": today.isoformat(),
                        "unlock_date": unlock.isoformat(),
                        "exec_price_basis": "live_quote_from_prior_close_signal",
                        "price_source": "steamdt_real_live_instant",
                        "buy_platform": buy_plat_code,
                        "best_sell_platform": sell_out_plat["platform"] if sell_out_plat else None,
                        "qty": qty_fill,
                        "entry_raw_price": round(raw_px, 2),
                        "entry_exec_price": round(exec_px, 2),
                        "cost_basis": round(cost_basis, 2),
                        "entry_fees": round(b_fee, 2),
                        "last_price": round(raw_px, 2),
                        "entry_prob": sc["p_up"],
                        "price_tier": p_tier,
                        "price_tier_label": PRICE_TIER_LABELS.get(p_tier, p_tier),
                        "entry_reason": reason_str,
                        "entry_analysis": analysis,
                        "entry_features": sc.get("features") or [],
                    }
                    account["cash"] = round(avail_cash - cost_basis, 2)
                    account["total_fees_paid"] = round(float(account.get("total_fees_paid", 0.0)) + b_fee, 2)
                    account["total_traded_notional"] = round(float(account.get("total_traded_notional", 0.0)) + cost_basis, 2)
                    account["buy_count"] = int(account.get("buy_count", 0)) + 1
                    account.setdefault("open_lots", []).append(new_lot)
                    buys_today.append(
                        f"{iid}×{qty_fill}@¥{raw_px:.2f}[{buy_plat_label}·T+7锁至{unlock.isoformat()}]"
                    )
                    if is_real_data:
                        rec_last = grouped.get(iid, [None])[-1]
                        journal_entries.append(
                            _make_buy_journal_entry(
                                account_mode="live_autopilot",
                                cfg=cfg,
                                trading_cm=cm,
                                full_cm=full_cm,
                                lot=new_lot,
                                signal_date=signal_as_of.isoformat(),
                                exec_date=today.isoformat(),
                                exec_price_basis="live_quote_from_prior_close_signal",
                                rec=rec_last,
                                analysis=analysis,
                                features=list(sc.get("features") or []),
                            )
                        )
                else:
                    new_orders.append(
                        {
                            "order_id": uuid.uuid4().hex[:8],
                            "action": "BUY",
                            "item_id": iid,
                            "signal_date": as_of.isoformat(),
                            "created_at": _now_iso(),
                            "budget": round(float(planned_target), 2),
                            "planned_qty": int(planned_qty),
                            "ref_price": round(raw_px, 2),
                            "p_up": sc["p_up"],
                            "max_qty": (capacity_map.get(iid) or {}).get("max_qty"),
                            "capacity": analysis["capacity"],
                            "price_tier": p_tier,
                            "price_tier_label": PRICE_TIER_LABELS.get(p_tier, p_tier),
                            "buy_platform": buy_plat_code,
                            "buy_platform_label": buy_plat_label,
                            "best_sell_platform": sell_out_plat["platform"] if sell_out_plat else None,
                            "reason": (
                                f"[{PRICE_TIER_LABELS.get(p_tier, p_tier)} · {buy_plat_label}买] "
                                f"P(UP)={float(sc['p_up'])*100:.1f}% · {sc['driver']}（待下一交易日收盘成交）"
                            ),
                            "analysis": analysis,
                            "features": sc.get("features") or [],
                        }
                    )
            if is_instant:
                account["last_step_date"] = today.isoformat()
                note = (
                    f"已基于已走完过去日线（≤{signal_as_of.isoformat()}）决策，按当下真实市价即时买入 {len(buys_today)} 笔"
                    f"（覆盖 {len(tiers_hit)} 个价位档，全部严格锁定 T+7）"
                    + (f"；卖出 {len(sells_today)} 笔" if sells_today else "")
                    + (f"；挂单深度容量拦截 {len(capacity_blocked)} 个" if capacity_blocked else "")
                )
            else:
                account.setdefault("pending_buys", []).extend(new_orders)
                account["last_step_date"] = today.isoformat()
                note = (
                    f"已挂出 {len(new_orders)} 笔待成交买单（计划 {total_units} 件，覆盖 {len(tiers_hit)} 个价位档），"
                    f"将在下一交易日行情更新后按收盘价成交；今日已成交买入 {len(buys_today)} 笔、卖出 {len(sells_today)} 笔（候选 {len(candidates)}"
                    + (f"，挂单深度容量拦截 {len(capacity_blocked)} 个" if capacity_blocked else "")
                    + "）"
                )
        elif not candidates:
            if threshold_candidates:
                note = (
                    f"{len(threshold_candidates)} 个标的达到置信阈值（≥{cfg.buy_threshold*100:.0f}%），"
                    "但扣成本（含保守价差+滑点口径）后预期净收益不为正，保持观望"
                )
            else:
                note = f"当前无标的达到置信与扣成本门槛（≥{cfg.buy_threshold*100:.0f}% 且净收益为正），继续空仓/持有观望"
        elif slots_free == 0:
            note = f"已达最大持仓上限（{cfg.max_positions}），未新开仓"
        elif capacity_blocked and len(capacity_blocked) >= len(candidates):
            note = (
                f"{len(capacity_blocked)} 个候选标的均因挂单深度不足被容量约束拦截"
                f"（参与率上限 {cfg.max_liquidity_participation:.0%}，避免 T+7 解锁后卖不掉）"
            )
        else:
            note = "可用资金（扣缓冲与已挂单占用后）不足以开新仓"
            if capacity_blocked:
                note += f"；另有 {len(capacity_blocked)} 个候选受挂单深度容量约束拦截"
        empty = not buys_today and not account.get('pending_buys')
        account['last_buy_gate'] = dict(date=today.isoformat(), empty=empty, quote_key=quote_key,
            scored=len(scores), threshold=len(threshold_candidates), net_positive=len(candidates),
            capacity_blocked=len(capacity_blocked), planned=len(plan_targets), filled=len(buys_today),
            pending=len(account.get('pending_buys') or []), reason=note)
        note += f"；评分 {len(scores)} → 信号达标 {len(threshold_candidates)} → 扣费达标 {len(candidates)} → 计划 {len(plan_targets)}"
        if not note.startswith("已挂出") and not note.startswith("已基于已走完"):
            account["last_step_date"] = today.isoformat()
        if is_real_data and is_instant:
            shadow = account.setdefault('research_shadow', {})
            _step_shadow(shadow, today, signal_as_of, scores if empty else {}, grouped, cm, lock_days, cfg.focus)
            if shadow.get('lot'):
                note += '；独立研究模拟仓：' + shadow['lot']['item_id']
        if queued_sells and not note.startswith("已挂出"):
            note = f"{note}；已挂出 {len(queued_sells)} 笔待成交卖单（下一交易日收盘成交）"

    if is_real_data and journal_entries:
        append_journal_entries(journal_entries)

    equity, dd, exposure = _update_equity_point(account, today, close_map)
    now_iso = _now_iso()
    hour_slot = _current_hour_slot()
    open_lots_now = account.get("open_lots") or []
    locked_now = sum(
        1
        for lot in open_lots_now
        if today < _parse_date(str(lot.get("unlock_date") or today.isoformat()))
        or (today - _parse_date(str(lot.get("entry_date") or today.isoformat()))).days < lock_days
    )

    # 无论是否开新仓，每小时决策记录均补齐 Top 3 实时高置信候选以便复盘与模型训练
    if not top_signals_note and scores:
        top_ranked = sorted(
            (
                (iid, sc)
                for iid, sc in scores.items()
                if close_map.get(iid, 0.0) > 0
                and item_matches_focus(iid, float(close_map.get(iid, 0.0)), cfg.focus)
            ),
            key=lambda kv: float(kv[1].get("edge", 0.0)),
            reverse=True,
        )[:3]
        for iid, sc in top_ranked:
            net_e = cm.net_return(float(sc.get("exp_ret", 0.0)), cfg.horizon)
            top_signals_note.append(
                f"{iid} P(UP)={float(sc['p_up'])*100:.1f}% 净预期{net_e*100:+.1f}%"
            )

    if account.get("kill_switch_triggered"):
        decision_type = "RISK_LOCK"
    elif buys_today or sells_today:
        decision_type = "EXECUTE"
    elif note.startswith("已挂出"):
        decision_type = "BUY_PLAN"
    elif queued_sells:
        decision_type = "SELL_PLAN"
    elif open_lots_now:
        decision_type = "HOLD"
    else:
        decision_type = "WATCH"

    if already_stepped and not buys_today and not sells_today and not queued_sells and not account.get("kill_switch_triggered"):
        pb_cnt = len(account.get("pending_buys") or [])
        ps_cnt = len(account.get("pending_sells") or [])
        note = (
            f"每小时重评：当前持仓 {len(open_lots_now)} 笔（T+7 锁定 {locked_now} 笔）"
            + (f"、待买 {pb_cnt} 笔" if pb_cnt else "")
            + (f"、待卖 {ps_cnt} 笔" if ps_cnt else "")
            + f" · 现金 ¥{float(account['cash']):,.2f} · 今日已完成日度开仓配额，继续盯市风控与等待 T+7 解锁"
        )

    # 可选：挂载多 AI 大模型联合投研意见（若 vote_gate/supplement 已预计算则直接复用，绝不重复调用）
    ai_committee_res: dict[str, Any] | None = locals().get("pre_ai_committee")
    if ai_committee_res is None and is_real_data:
        try:
            from .ai_committee import evaluate_committee_for_decision, get_committee_settings

            c_cfg = get_committee_settings()
            if c_cfg.get("autopilot_enabled"):
                target_items = [str(b.get("item_id")) for b in buys_today if b.get("item_id")]
                target_items += [str(s.get("item_id")) for s in (sells_today + queued_sells) if s.get("item_id")]
                if not target_items:
                    target_items = [str(s.get("item_id")) for s in top_signals_note[:3] if s.get("item_id")]
                extra_pool = [
                    iid
                    for iid, _ in sorted(scores.items(), key=lambda kv: float(kv[1].get("edge") or 0.0), reverse=True)[:10]
                    if iid not in target_items
                ]
                ai_committee_res = evaluate_committee_for_decision(
                    target_items,
                    mode=str(c_cfg.get("autopilot_mode") or "advisory"),
                    horizon=int(cfg.horizon),
                    platform=str(cfg.platform),
                    profile_ids=list(c_cfg.get("profile_ids") or []),
                    source="autopilot_sim",
                    extra_candidates=extra_pool,
                    as_of_date=as_of.isoformat(),
                )
        except Exception:
            ai_committee_res = None
    if ai_committee_res and ai_committee_res.get("enabled"):
        veto_n = len(ai_committee_res.get("vetoed_items") or [])
        nom_n = len(ai_committee_res.get("nominated_items") or [])
        op_n = len(ai_committee_res.get("opinions") or {})
        note += f" · 🤖 多 AI 联合研判 {op_n} 品"
        if veto_n:
            note += f"（已拦截看空 {veto_n} 品）"
        if nom_n:
            note += f"（AI 提名 {nom_n} 品）"

    decision_entry: dict[str, Any] = {
        "date": today.isoformat(),
        "slot_hour": hour_slot,
        "decided_at": now_iso,
        "quote_date": as_of.isoformat(),
        "trigger_source": trigger_source,
        "decision_type": decision_type,
        "equity": round(equity, 2),
        "cash": round(float(account["cash"]), 2),
        "exposure": round(exposure, 4),
        "open_count": len(open_lots_now),
        "locked_count": locked_now,
        "buys": buys_today,
        "sells": sells_today,
        "queued_sells": queued_sells,
        "pending_buy_count": len(account.get("pending_buys") or []),
        "pending_sell_count": len(account.get("pending_sells") or []),
        "top_signals": top_signals_note[:4],
        "ai_committee": (
            {
                "mode": ai_committee_res.get("mode"),
                "opinions": {
                    k: {
                        "action": v.get("action"),
                        "target_price": v.get("target_price"),
                        "net_return_sell_fee_only": v.get("net_return_sell_fee_only"),
                        "smart_money_attitude": v.get("smart_money_attitude"),
                        "votes": v.get("votes"),
                        "model_count": v.get("model_count"),
                        "summary": v.get("summary"),
                    }
                    for k, v in (ai_committee_res.get("opinions") or {}).items()
                },
                "vetoed_items": ai_committee_res.get("vetoed_items") or [],
                "nominated_items": ai_committee_res.get("nominated_items") or [],
            }
            if (ai_committee_res and ai_committee_res.get("enabled"))
            else None
        ),
        "note": note,
    }
    account["last_hourly_decision_slot"] = hour_slot
    account["last_hourly_decision_at"] = now_iso
    log_list = account.setdefault("decision_log", [])
    log_list.append(decision_entry)
    if len(log_list) > DECISION_LOG_KEEP_COUNT:
        account["decision_log"] = log_list[-DECISION_LOG_KEEP_COUNT:]
    if is_real_data:
        _append_hourly_decision_archive(decision_entry)

    save_autopilot_account(account, path)
    snap = build_autopilot_snapshot(account, grouped=grouped)
    snap["top_watchlist"] = [
        {"item_id": iid, "last_price": round(float(close_map.get(iid, 0.0)), 2), **sc}
        for iid, sc in sorted(scores.items(), key=lambda kv: float(kv[1]["edge"]), reverse=True)[:10]
    ]
    try:
        from .probability_calibration import calibration_summary

        snap["calibration"] = calibration_summary((bundle or {}).get("calibrator"))
        snap["market_regime"] = str(((bundle or {}).get("market_regimes") or {}).get(as_of, "unknown"))
        snap["market_breadth"] = str(((bundle or {}).get("market_breadth") or {}).get(as_of, "unknown"))
        snap["calibration_version"] = (bundle or {}).get("calibration_version")
        snap["calibration_decision"] = (bundle or {}).get("calibration_decision")
        snap["calibration_holdout"] = (bundle or {}).get("calibration_holdout")
    except Exception:
        pass
    return snap


def set_autopilot_auto_step(
    enabled: bool,
    *,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """开关 AI 托管「新真实交易日自动调仓」（后台 30 分钟循环调用）。"""
    account = load_autopilot_account(path)
    auto = dict(account.get("auto_step") or {})
    auto["enabled"] = bool(enabled)
    auto["updated_at"] = _now_iso()
    account["auto_step"] = auto
    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account)


def maybe_auto_step_autopilot_live(
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
    monitor_path: Path | None = None,
    experiment_path: Path | None = None,
    calibration_state_path: Path | None = None,
) -> dict[str, Any]:
    """新真实交易日自动执行一轮 AI 调仓（同一根 bar 至多一次）。

    规则：
      - ``auto_step.enabled = false`` 时跳过（调用方仍会做盯市）；
      - ``auto_step.last_bar >= 行情最新交易日`` 时跳过：后台每 30 分钟轮询、
        周末/停牌不产生新 bar 时既不会重复挂单，也不会用旧数据再次调仓；
      - 否则调用 ``step_autopilot_live``（内含盯市、执行上一交易日挂单、生成本日新挂单），
        成功后记录 ``last_bar / last_run_at``；异常向上抛出，不推进 ``last_bar`` 以便下轮重试。
    """
    account = load_autopilot_account(path)
    auto = dict(account.get("auto_step") or {})
    if auto.get("enabled") is False:
        return {"ran": False, "reason": "auto_step_disabled"}
    g = grouped
    if g is None:
        g, _ = load_real_kline_dataset()
    as_of, close_map = _latest_real_closes(g)
    if not close_map:
        return {"ran": False, "reason": "no_market_data"}
    bar_iso = as_of.isoformat()
    last_bar = str(auto.get("last_bar") or "")
    if last_bar and last_bar >= bar_iso:
        return {"ran": False, "reason": "no_new_bar", "bar": bar_iso, "last_bar": last_bar}
    snap = step_autopilot_live(
        grouped=grouped,
        path=path,
        monitor_path=monitor_path,
        experiment_path=experiment_path,
        calibration_state_path=calibration_state_path,
    )
    fresh = load_autopilot_account(path)
    fresh["auto_step"] = {
        **auto,
        "enabled": auto.get("enabled", True) is not False,
        "last_bar": bar_iso,
        "last_run_at": _now_iso(),
        "last_run_date": date.today().isoformat(),
    }
    save_autopilot_account(fresh, path)
    note = ""
    if snap.get("decision_log"):
        note = str(snap["decision_log"][0].get("note") or "")
    return {"ran": True, "bar": bar_iso, "note": note, "snapshot": snap}


# 外部钱包 ⇄ 平台账户资金划转（充入 0% 费，提现按当前平台提现费率实扣一次）
def _ensure_wallet_fields(account: dict[str, Any]) -> None:
    init_cap = float((account.get("config") or {}).get("initial_capital") or 0.0)
    account.setdefault("wallet_balance", 0.0)
    account.setdefault("total_deposited", round(init_cap, 2))
    account.setdefault("total_withdrawn_gross", 0.0)
    account.setdefault("total_withdrawn_net", 0.0)
    account.setdefault("total_withdraw_fees_paid", 0.0)
    account.setdefault("wallet_ledger", [])


def _wallet_summary(account: dict[str, Any], cfg: AutopilotConfig, withdraw_rate: float) -> dict[str, Any]:
    _ensure_wallet_fields(account)
    cash = float(account.get("cash") or 0.0)
    w_bal = float(account.get("wallet_balance") or 0.0)
    tot_dep = float(account.get("total_deposited") or 0.0)
    tot_w_gross = float(account.get("total_withdrawn_gross") or 0.0)
    tot_w_net = float(account.get("total_withdrawn_net") or 0.0)
    tot_w_fee = float(account.get("total_withdraw_fees_paid") or 0.0)
    return {
        "wallet_balance": round(w_bal, 2),
        "available_cash": round(cash, 2),
        "withdraw_fee_rate": round(withdraw_rate, 4),
        "total_deposited": round(tot_dep, 2),
        "total_withdrawn_gross": round(tot_w_gross, 2),
        "total_withdrawn_net": round(tot_w_net, 2),
        "total_withdraw_fees_paid": round(tot_w_fee, 2),
        "net_contributed": round(tot_dep - tot_w_gross, 2),
        "combined_assets_hint": round(w_bal + cash, 2),
        "ledger": list(reversed((account.get("wallet_ledger") or [])[-30:])),
    }


def deposit_to_autopilot(
    amount: float,
    *,
    note: str = "",
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """从外部钱包充值进入托管账户（0% 手续费，增加平台可用现金）。"""
    amt = round(float(amount), 2)
    if amt <= 0:
        raise ValueError("充值金额必须大于 0")
    account = load_autopilot_account(path)
    _ensure_wallet_fields(account)
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    as_of, close_map = _latest_real_closes(grouped)
    today = date.today()
    account["cash"] = round(float(account["cash"]) + amt, 2)
    account["total_deposited"] = round(float(account["total_deposited"]) + amt, 2)
    # 入金是外部资金流，不再改动初始本金 initial_capital（否则收益率/基准/回撤口径全会失真）
    flows = _daily_flows(account)
    flows[today.isoformat()] = round(float(flows.get(today.isoformat(), 0.0) or 0.0) + amt, 2)
    cfg = AutopilotConfig(**account.get("config", {})).normalized()
    _adjust_bench_for_flow(account, amt, close_map, get_cost_preset(cfg.platform))
    account.setdefault("wallet_ledger", []).append(
        {
            "id": uuid.uuid4().hex[:8],
            "timestamp": _now_iso(),
            "date": today.isoformat(),
            "type": "DEPOSIT",
            "amount": amt,
            "fee": 0.0,
            "net_amount": amt,
            "account_cash_after": account["cash"],
            "wallet_balance_after": round(float(account["wallet_balance"]), 2),
            "note": note.strip() or "从钱包充入平台账户（0% 手续费，仅计为外部资金流，不改初始本金）",
        }
    )
    _update_equity_point(account, max(as_of, date.today()), close_map)
    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account, grouped=grouped)


def withdraw_from_autopilot(
    amount: float,
    *,
    note: str = "",
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """从托管账户可用现金提现至外部钱包（按当前平台提现费率实扣一次手续费）。"""
    amt = round(float(amount), 2)
    if amt <= 0:
        raise ValueError("提现金额必须大于 0")
    account = load_autopilot_account(path)
    _ensure_wallet_fields(account)
    cash = float(account["cash"])
    if amt > cash + 1e-6:
        raise ValueError(
            f"可用现金不足（申请 ¥{amt:.2f}，当前可用现金 ¥{cash:.2f}；仓库饰品需先卖出成交后才可提现）"
        )
    amt = min(amt, cash)
    cfg = AutopilotConfig(**account.get("config", {})).normalized()
    _, _, withdraw_rate = _resolve_cost_models(cfg)
    w_fee = round(amt * withdraw_rate, 2)
    net_to_wallet = round(amt - w_fee, 2)

    account["cash"] = round(max(0.0, cash - amt), 2)
    account["wallet_balance"] = round(float(account["wallet_balance"]) + net_to_wallet, 2)
    account["total_withdrawn_gross"] = round(float(account["total_withdrawn_gross"]) + amt, 2)
    account["total_withdrawn_net"] = round(float(account["total_withdrawn_net"]) + net_to_wallet, 2)
    account["total_withdraw_fees_paid"] = round(float(account["total_withdraw_fees_paid"]) + w_fee, 2)
    account.setdefault("wallet_ledger", []).append(
        {
            "id": uuid.uuid4().hex[:8],
            "timestamp": _now_iso(),
            "date": date.today().isoformat(),
            "type": "WITHDRAW",
            "amount": round(amt, 2),
            "fee": w_fee,
            "fee_rate": round(withdraw_rate, 4),
            "net_amount": net_to_wallet,
            "account_cash_after": account["cash"],
            "wallet_balance_after": account["wallet_balance"],
            "note": note.strip() or f"提现至外部钱包（实扣 {withdraw_rate * 100:.2f}% 提现费 ¥{w_fee:.2f}）",
        }
    )
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    as_of, close_map = _latest_real_closes(grouped)
    today = date.today()
    net_flow = round(-net_to_wallet, 2)  # 提现到账金额是流出；手续费作为账户成本留在 TWR 里
    flows = _daily_flows(account)
    flows[today.isoformat()] = round(float(flows.get(today.isoformat(), 0.0) or 0.0) + net_flow, 2)
    _adjust_bench_for_flow(account, -amt, close_map, get_cost_preset(cfg.platform))
    _update_equity_point(account, max(as_of, today), close_map)
    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account, grouped=grouped)


# 并发安全：托管账户为「读-改-写」JSON，统一进程内重入锁，避免手动调仓/盯市/重置并发覆盖
from .security import locked_state as _locked_state  # noqa: E402

step_autopilot_live = _locked_state(step_autopilot_live)
mark_autopilot_live = _locked_state(mark_autopilot_live)
reset_autopilot_account = _locked_state(reset_autopilot_account)
deposit_to_autopilot = _locked_state(deposit_to_autopilot)
withdraw_from_autopilot = _locked_state(withdraw_from_autopilot)
