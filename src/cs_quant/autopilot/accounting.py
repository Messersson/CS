"""AI 托管账本结算、归因统计、风险指标与交易日志记录。"""

from __future__ import annotations

import math
import uuid
from collections import defaultdict
from datetime import date
from statistics import mean, stdev
from typing import Any

from ..costs import DEFAULT_TRADE_LOCK_DAYS, CostModel
from ..data import MarketRecord
from ..direction_model import _item_segment
from .config import (
    AutopilotConfig,
    DEFAULT_WITHDRAW_RATES,
    PLATFORM_DISPLAY_NAMES,
    PLATFORM_NOTES,
    _resolve_cost_models,
)
from .planning import _cash_out_value, _compute_platform_comparison, _parse_date


def _bar_snapshot(rec: MarketRecord | None) -> dict[str, Any]:
    if rec is None:
        return {}
    op = float(rec.open) if (rec.open is not None and rec.open > 0) else float(rec.price)
    hi = float(rec.high) if (rec.high is not None and rec.high > 0) else max(op, float(rec.price))
    lo = float(rec.low) if (rec.low is not None and rec.low > 0) else min(op, float(rec.price))
    cl = float(rec.price)
    return {
        "open": round(op, 2),
        "high": round(hi, 2),
        "low": round(lo, 2),
        "close": round(cl, 2),
        "intraday_range_pct": round((hi - lo) / max(cl, 1e-6), 4),
        "active_hours": rec.active_hours,
        "twap": round(float(rec.twap), 2) if rec.twap is not None else None,
        "source": rec.source,
    }


def _make_buy_journal_entry(
    *,
    account_mode: str,
    cfg: AutopilotConfig,
    trading_cm: CostModel,
    full_cm: CostModel,
    lot: dict[str, Any],
    signal_date: str,
    exec_date: str,
    exec_price_basis: str,
    rec: MarketRecord | None,
    analysis: dict[str, Any],
    features: list[float],
) -> dict[str, Any]:
    return {
        "account_mode": account_mode,
        "engine": cfg.engine,
        "platform": trading_cm.platform,
        "trade_lock_days": trading_cm.trade_lock_days,
        "action": "BUY",
        "lot_id": lot["lot_id"],
        "item_id": lot["item_id"],
        "item_segment": _item_segment(str(lot["item_id"])),
        "signal_date": signal_date,
        "exec_date": exec_date,
        "exec_price_basis": exec_price_basis,
        "raw_market_price": lot["entry_raw_price"],
        "exec_price": lot["entry_exec_price"],
        "qty": lot["qty"],
        "notional": lot["cost_basis"],
        "trade_fee": 0.0,
        "slippage_fee": lot["entry_fees"],
        "unlock_date": lot["unlock_date"],
        "p_up": lot.get("entry_prob"),
        "buy_reason": lot.get("entry_reason", ""),
        "buy_analysis": analysis,
        "features": features,
        "market_snapshot": _bar_snapshot(rec),
        "breakeven_move": round(full_cm.breakeven_move(cfg.horizon), 4),
    }


def _make_sell_journal_entry(
    *,
    account_mode: str,
    cfg: AutopilotConfig,
    trading_cm: CostModel,
    lot: dict[str, Any],
    trade: dict[str, Any],
    exec_date: str,
    exec_price_basis: str,
    rec: MarketRecord | None,
) -> dict[str, Any]:
    entry_px = float(trade["entry_price"])
    exit_px = float(trade["exit_price"])
    gross_ret = (exit_px / entry_px - 1.0) if entry_px > 0 else 0.0
    return {
        "account_mode": account_mode,
        "engine": cfg.engine,
        "platform": trading_cm.platform,
        "trade_lock_days": trading_cm.trade_lock_days,
        "action": "SELL",
        "lot_id": lot["lot_id"],
        "item_id": trade["item_id"],
        "item_segment": _item_segment(str(trade["item_id"])),
        "signal_date": str(lot.get("signal_date") or lot.get("entry_date")),
        "exec_date": exec_date,
        "exec_price_basis": exec_price_basis,
        "raw_market_price": trade["exit_price"],
        "exec_price": round(float(trade["proceeds"]) / max(float(trade["qty"]), 1e-6), 2),
        "qty": trade["qty"],
        "notional": trade["proceeds"],
        "trade_fee": trade.get("trade_fee", 0.0),
        "slippage_fee": trade.get("slippage_fee", 0.0),
        "entry_date": trade["entry_date"],
        "entry_raw_price": trade["entry_price"],
        "hold_days": trade["hold_days"],
        "exit_reason": trade["exit_reason"],
        "gross_return": round(gross_ret, 4),
        "net_pnl": trade["net_pnl"],
        "net_return": trade["net_return"],
        "label_win": 1 if float(trade["net_pnl"]) > 0 else 0,
        "p_up": lot.get("entry_prob"),
        "buy_reason": lot.get("entry_reason", ""),
        "entry_analysis": lot.get("entry_analysis") or {},
        "entry_features": lot.get("entry_features") or [],
        "market_snapshot": _bar_snapshot(rec),
    }


def _compute_attribution(
    closed_trades: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}

    def _slot(iid: str) -> dict[str, Any]:
        if iid not in stats:
            stats[iid] = {
                "item_id": iid,
                "trades": 0,
                "wins": 0,
                "realized_pnl": 0.0,
                "unrealized_pnl": 0.0,
                "fees": 0.0,
                "notional": 0.0,
            }
        return stats[iid]

    for tr in closed_trades:
        s = _slot(str(tr["item_id"]))
        s["trades"] += 1
        pnl = float(tr["net_pnl"])
        if pnl > 0:
            s["wins"] += 1
        s["realized_pnl"] += pnl
        s["fees"] += float(tr["fees"])
        s["notional"] += float(tr["entry_cost"])

    for pos in open_positions:
        s = _slot(str(pos["item_id"]))
        s["unrealized_pnl"] += float(pos["unrealized_pnl"])
        s["fees"] += float(pos.get("entry_fees", 0.0))
        s["notional"] += float(pos["cost_basis"])

    rows = []
    for s in stats.values():
        tot = s["realized_pnl"] + s["unrealized_pnl"]
        rows.append(
            {
                "item_id": s["item_id"],
                "trades": s["trades"],
                "wins": s["wins"],
                "win_rate": round(s["wins"] / s["trades"], 4) if s["trades"] > 0 else None,
                "realized_pnl": round(s["realized_pnl"], 2),
                "unrealized_pnl": round(s["unrealized_pnl"], 2),
                "total_pnl": round(tot, 2),
                "fees": round(s["fees"], 2),
                "return_pct": round(tot / s["notional"], 4) if s["notional"] > 0 else 0.0,
            }
        )
    rows.sort(key=lambda r: float(r["total_pnl"]), reverse=True)
    return rows


def _compute_metrics(
    *,
    cfg: AutopilotConfig,
    cm: CostModel,
    equity_curve: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
    buy_count: int,
    sell_count: int,
    total_fees: float,
    realized_pnl: float,
    t7_lock_blocks: int,
    total_traded_notional: float,
    kill_switch_triggered: bool,
    kill_switch_reason: str | None,
    universe_size: int,
    data_source: str,
    n_trials: int = 1,
) -> dict[str, Any]:
    initial = cfg.initial_capital
    if not equity_curve:
        return {"initial_capital": initial, "final_equity": initial, "net_pnl": 0.0, "total_return": 0.0}

    final_eq = float(equity_curve[-1]["equity"])
    bench_final = float(equity_curve[-1]["benchmark_equity"])
    external_flows = sum(float(p.get("flow", 0.0) or 0.0) for p in equity_curve)
    net_pnl = final_eq - initial - external_flows
    unrealized_pnl = sum(float(p["unrealized_pnl"]) for p in open_positions)
    avg_exposure = mean(float(p.get("exposure", 0.0)) for p in equity_curve)

    # 时间加权收益率（TWR）：剔除入金/出金对收益的分母影响；无资金流时与旧口径完全一致。
    twr_index = 1.0
    bench_index = 1.0
    twr_series: list[float] = []
    daily_rets: list[float] = []
    prev_eq = initial
    prev_bench = initial
    for i, p in enumerate(equity_curve):
        eq = float(p["equity"])
        bench_eq = float(p.get("benchmark_equity", initial))
        flow = float(p.get("flow", 0.0) or 0.0)
        if i == 0 and abs(flow) < 1e-9 and abs(eq - prev_eq) < 1e-6:
            twr_series.append(1.0)
            prev_bench = bench_eq
            continue
        if prev_eq > 0:
            r = (eq - flow) / prev_eq - 1.0
            daily_rets.append(r)
            twr_index *= 1.0 + r
        if prev_bench > 0:
            bench_index *= 1.0 + ((bench_eq - flow) / prev_bench - 1.0)
        twr_series.append(twr_index)
        prev_eq = eq
        prev_bench = bench_eq

    if abs(external_flows) > 1e-9:
        total_ret = twr_index - 1.0
        bench_ret = bench_index - 1.0
        peak_twr = 0.0
        max_dd = 0.0
        for idx in twr_series:
            peak_twr = max(peak_twr, idx)
            if peak_twr > 0:
                max_dd = max(max_dd, (peak_twr - idx) / peak_twr)
    else:
        total_ret = net_pnl / initial if initial > 0 else 0.0
        bench_ret = (bench_final - initial) / initial if initial > 0 else 0.0
        max_dd = max(float(p.get("drawdown", 0.0)) for p in equity_curve)

    days = max(1, len(equity_curve) - 1)
    growth_base = 1.0 + total_ret
    cagr = growth_base ** (365.0 / days) - 1.0 if initial > 0 and growth_base > 0 else -1.0

    # 统计稳健性：PSR / DSR / 移动块自助法 95% 置信区间 / 最小 Track Record 长度
    from ..backtest_stats import sharpe_significance_summary

    sig_stats = sharpe_significance_summary(daily_rets, n_trials=max(1, int(n_trials)))

    sharpe = 0.0
    sortino = 0.0
    if len(daily_rets) >= 2:
        mu = mean(daily_rets)
        sd = stdev(daily_rets)
        rf_daily = 0.02 / 365.0
        if sd > 1e-9:
            sharpe = ((mu - rf_daily) / sd) * math.sqrt(365.0)
        downside = [min(0.0, r - rf_daily) for r in daily_rets]
        dd_dev = math.sqrt(sum(d * d for d in downside) / len(downside))
        if dd_dev > 1e-9:
            sortino = ((mu - rf_daily) / dd_dev) * math.sqrt(365.0)

    wins = [t for t in closed_trades if float(t["net_pnl"]) > 0]
    losses = [t for t in closed_trades if float(t["net_pnl"]) <= 0]
    gross_win = sum(float(t["net_pnl"]) for t in wins)
    gross_loss = abs(sum(float(t["net_pnl"]) for t in losses))
    win_rate = len(wins) / len(closed_trades) if closed_trades else None
    profit_factor = (gross_win / gross_loss) if gross_loss > 1e-6 else (99.0 if gross_win > 0 else 0.0)
    avg_hold = mean(float(t["hold_days"]) for t in closed_trades) if closed_trades else 0.0
    avg_eq = mean(float(p["equity"]) for p in equity_curve) or initial
    turnover = total_traded_notional / avg_eq if avg_eq > 0 else 0.0

    return {
        "initial_capital": round(initial, 2),
        "final_equity": round(final_eq, 2),
        "cash": round(float(equity_curve[-1]["cash"]), 2),
        "market_value": round(float(equity_curve[-1]["market_value"]), 2),
        "net_pnl": round(net_pnl, 2),
        "net_external_flows": round(external_flows, 2),
        "capital_contributed": round(initial + external_flows, 2),
        "total_return": round(total_ret, 4),
        "twr_index": round(twr_series[-1] if twr_series else 1.0, 6),
        "benchmark_equity": round(bench_final, 2),
        "benchmark_return": round(bench_ret, 4),
        "excess_return": round(total_ret - bench_ret, 4),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 3),
        "sharpe_psr": sig_stats.get("sharpe_psr"),
        "sharpe_dsr": sig_stats.get("sharpe_dsr"),
        "dsr_trials": sig_stats.get("dsr_trials"),
        "sharpe_ci_low": sig_stats.get("sharpe_ci_low"),
        "sharpe_ci_high": sig_stats.get("sharpe_ci_high"),
        "min_track_record_days": sig_stats.get("min_track_record_days"),
        "return_skew": sig_stats.get("return_skew"),
        "return_kurtosis": sig_stats.get("return_kurtosis"),
        "sortino": round(sortino, 3),
        "max_drawdown": round(max_dd, 4),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(unrealized_pnl, 2),
        "total_fees_paid": round(total_fees, 2),
        "fee_drag_pct": round(total_fees / initial, 4) if initial > 0 else 0.0,
        "closed_trades": len(closed_trades),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate": round(win_rate, 4) if win_rate is not None else None,
        "profit_factor": round(min(profit_factor, 99.0), 3),
        "avg_hold_days": round(avg_hold, 1),
        "avg_exposure": round(avg_exposure, 4),
        "turnover": round(turnover, 2),
        "buy_count": buy_count,
        "sell_count": sell_count,
        "open_positions_count": len(open_positions),
        "t7_lock_blocks": t7_lock_blocks,
        "kill_switch_triggered": kill_switch_triggered,
        "kill_switch_reason": kill_switch_reason,
        "window_start": equity_curve[0]["date"],
        "window_end": equity_curve[-1]["date"],
        "trading_days": len(equity_curve),
        "universe_size": universe_size,
        "data_source": data_source,
        "platform": cm.platform,
        "round_trip_cost": round(cm.round_trip_rate, 4),
        "trade_lock_days": cm.trade_lock_days,
        "profitable": net_pnl > 0,
        "beats_benchmark": total_ret > bench_ret,
    }


def _attach_fee_and_cashout(
    summary: dict[str, Any],
    cfg: AutopilotConfig,
    trading_cm: CostModel,
    full_cm: CostModel,
    withdraw_rate: float,
    equity_curve: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
    wallet: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """在账户汇总上精确拆分平台交易费、滑点费、持仓变现费及提现手续费，并计算真实落袋净值。"""
    initial = float(summary.get("initial_capital", cfg.initial_capital))
    cash = float(summary.get("cash", initial))
    mv = float(summary.get("market_value", 0.0))
    external_flows = sum(float(pt.get("flow", 0.0) or 0.0) for pt in equity_curve)
    capital_base = initial + external_flows  # 含外部净入金的投入本金；无资金流时等于 initial

    # 逐日补充真实提现到手净值曲线（若全部卖出并提现到卡）
    for pt in equity_curve:
        c_out, _, _, _ = _cash_out_value(float(pt["cash"]), float(pt["market_value"]), trading_cm, withdraw_rate)
        b_out, _, _, _ = _cash_out_value(0.0, float(pt["benchmark_equity"]), trading_cm, withdraw_rate)
        pt["cash_out_equity"] = round(c_out, 2)
        pt["benchmark_cash_out_equity"] = round(b_out, 2)

    cash_out_eq, liq_slip, liq_trade_fee, withdraw_fee = _cash_out_value(cash, mv, trading_cm, withdraw_rate)
    bench_final_mv = float(equity_curve[-1]["benchmark_equity"]) if equity_curve else initial
    bench_out_eq, _, _, bench_w_fee = _cash_out_value(0.0, bench_final_mv, trading_cm, withdraw_rate)

    # 已成交交易手续费精确拆解（交易手续费 vs 价差滑点）
    realized_trade_fees = 0.0
    realized_slippage_fees = 0.0
    for tr in closed_trades:
        if "trade_fee" in tr and "slippage_fee" in tr:
            realized_trade_fees += float(tr["trade_fee"])
            realized_slippage_fees += float(tr["slippage_fee"])
        else:
            qty = float(tr["qty"])
            b_slip = qty * float(tr["entry_price"]) * trading_cm.side_slippage
            s_gross = qty * float(tr["exit_price"])
            s_slip = s_gross * trading_cm.side_slippage
            s_fee = max(0.0, s_gross - s_slip) * trading_cm.fee_rate
            realized_slippage_fees += b_slip + s_slip
            realized_trade_fees += s_fee

    open_entry_slip = sum(float(p.get("entry_fees", 0.0)) for p in open_positions)
    all_in_fees = realized_trade_fees + realized_slippage_fees + open_entry_slip + liq_slip + liq_trade_fee + withdraw_fee
    cash_out_pnl = cash_out_eq - capital_base
    cash_out_ret = cash_out_pnl / capital_base if capital_base > 0 else 0.0
    bench_out_ret = (bench_out_eq - capital_base) / capital_base if capital_base > 0 else 0.0

    # 外部钱包协同口径：已提现至钱包的资金不重复计提现费，也不误计为亏损
    wallet_bal = float((wallet or {}).get("wallet_balance", 0.0))
    total_dep = float((wallet or {}).get("total_deposited", initial)) or initial
    paid_w_fees = float((wallet or {}).get("total_withdraw_fees_paid", 0.0))
    total_with_wallet_eq = cash + mv + wallet_bal
    in_plat_wallet_pnl = total_with_wallet_eq - total_dep
    in_plat_wallet_ret = in_plat_wallet_pnl / total_dep if total_dep > 0 else 0.0
    cash_out_with_wallet_eq = cash_out_eq + wallet_bal
    cash_out_with_wallet_pnl = cash_out_with_wallet_eq - total_dep
    cash_out_with_wallet_ret = cash_out_with_wallet_pnl / total_dep if total_dep > 0 else 0.0

    summary.update(
        {
            "fee_rate": round(trading_cm.fee_rate, 4),
            "withdraw_fee_rate": round(withdraw_rate, 4),
            "side_slippage_rate": round(trading_cm.side_slippage, 4),
            "round_trip_trade_cost": round(trading_cm.round_trip_rate, 4),
            "round_trip_cash_out_cost": round(full_cm.round_trip_rate, 4),
            "realized_trade_fees": round(realized_trade_fees, 2),
            "realized_slippage_fees": round(realized_slippage_fees, 2),
            "open_entry_slippage": round(open_entry_slip, 2),
            "liquidation_trade_fee": round(liq_trade_fee, 2),
            "liquidation_slippage": round(liq_slip, 2),
            "withdraw_fee": round(withdraw_fee, 2),
            "all_in_fees": round(all_in_fees, 2),
            "all_in_fee_drag_pct": round(all_in_fees / capital_base, 4) if capital_base > 0 else 0.0,
            "cash_out_equity": round(cash_out_eq, 2),
            "cash_out_pnl": round(cash_out_pnl, 2),
            "cash_out_return": round(cash_out_ret, 4),
            "wallet_balance": round(wallet_bal, 2),
            "total_deposited": round(total_dep, 2),
            "total_withdraw_fees_paid": round(paid_w_fees, 2),
            "total_with_wallet_equity": round(total_with_wallet_eq, 2),
            "in_platform_with_wallet_pnl": round(in_plat_wallet_pnl, 2),
            "in_platform_with_wallet_return": round(in_plat_wallet_ret, 4),
            "cash_out_with_wallet_equity": round(cash_out_with_wallet_eq, 2),
            "cash_out_with_wallet_pnl": round(cash_out_with_wallet_pnl, 2),
            "cash_out_with_wallet_return": round(cash_out_with_wallet_ret, 4),
            "benchmark_cash_out_equity": round(bench_out_eq, 2),
            "benchmark_cash_out_return": round(bench_out_ret, 4),
            "cash_out_excess_return": round(cash_out_ret - bench_out_ret, 4),
            "benchmark_withdraw_fee": round(bench_w_fee, 2),
            "cash_out_profitable": cash_out_with_wallet_pnl > 0,
            "cash_out_beats_benchmark": cash_out_with_wallet_ret > bench_out_ret,
            "platform_note": PLATFORM_NOTES.get(trading_cm.platform, ""),
        }
    )

    fee_breakdown = {
        "platform": trading_cm.platform,
        "platform_label": PLATFORM_DISPLAY_NAMES.get(trading_cm.platform, trading_cm.platform),
        "fee_rate": round(trading_cm.fee_rate, 4),
        "withdraw_fee_rate": round(withdraw_rate, 4),
        "side_slippage_rate": round(trading_cm.side_slippage, 4),
        "round_trip_trade_cost": round(trading_cm.round_trip_rate, 4),
        "round_trip_cash_out_cost": round(full_cm.round_trip_rate, 4),
        "realized_trade_fees": round(realized_trade_fees, 2),
        "realized_slippage_fees": round(realized_slippage_fees, 2),
        "open_entry_slippage": round(open_entry_slip, 2),
        "liquidation_trade_fee": round(liq_trade_fee, 2),
        "liquidation_slippage": round(liq_slip, 2),
        "withdraw_fee": round(withdraw_fee, 2),
        "all_in_fees": round(all_in_fees, 2),
        "note": PLATFORM_NOTES.get(trading_cm.platform, ""),
        "steam_cashout_warning": trading_cm.platform == "steam",
    }

    plat_compare = _compute_platform_comparison(capital_base, cash, closed_trades, open_positions, trading_cm)
    return summary, fee_breakdown, plat_compare


def _enrich_open_lots(
    lots: list[dict[str, Any]],
    close_map: dict[str, float],
    as_of: date,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for lot in lots:
        iid = str(lot["item_id"])
        mark = float(close_map.get(iid, lot.get("last_price", lot["entry_raw_price"])))
        qty = float(lot["qty"])
        cost_basis = float(lot["cost_basis"])
        mv = qty * mark
        upnl = mv - cost_basis
        unlock = _parse_date(lot["unlock_date"])
        days_left = max(0, (unlock - as_of).days)
        out.append(
            {
                **lot,
                "mark_price": round(mark, 2),
                "market_value": round(mv, 2),
                "unrealized_pnl": round(upnl, 2),
                "unrealized_return": round(upnl / cost_basis, 4) if cost_basis > 0 else 0.0,
                "days_to_unlock": days_left,
                "is_locked": days_left > 0,
            }
        )
    out.sort(key=lambda r: float(r["market_value"]), reverse=True)
    return out


def _execute_sell_lot(
    lot: dict[str, Any],
    sell_date: date,
    raw_price: float,
    cm: CostModel,
    exit_reason: str,
) -> tuple[float, float, dict[str, Any]]:
    qty = float(lot["qty"])
    entry_d = _parse_date(lot["entry_date"])
    unlock_d = _parse_date(lot["unlock_date"])
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(cm.trade_lock_days))
    if sell_date < unlock_d or (sell_date - entry_d).days < lock_days:
        raise ValueError(
            f"{lot['item_id']} 仍处于 T+{lock_days} 交易冷却期（买入 {entry_d.isoformat()}，"
            f"解锁 {unlock_d.isoformat()}），禁止卖出"
        )
    gross_proceeds = qty * raw_price
    sell_slip = gross_proceeds * cm.side_slippage
    after_slip = gross_proceeds - sell_slip
    trade_fee = after_slip * cm.fee_rate
    net_proceeds = after_slip - trade_fee
    sell_fees = gross_proceeds - net_proceeds
    entry_cost = float(lot["cost_basis"])
    entry_fees = float(lot.get("entry_fees", 0.0))
    net_pnl = net_proceeds - entry_cost
    hold_days = (sell_date - _parse_date(lot["entry_date"])).days
    trade = {
        "trade_id": uuid.uuid4().hex[:8],
        "item_id": lot["item_id"],
        "entry_date": lot["entry_date"],
        "exit_date": sell_date.isoformat(),
        "prediction_id": (lot.get('entry_analysis') or {}).get('prediction_id'),
        "unlock_date": lot["unlock_date"],
        "hold_days": hold_days,
        "qty": round(qty, 4),
        "entry_price": round(float(lot["entry_raw_price"]), 2),
        "exit_price": round(raw_price, 2),
        "entry_cost": round(entry_cost, 2),
        "proceeds": round(net_proceeds, 2),
        "gross_pnl": round(qty * (raw_price - float(lot["entry_raw_price"])), 2),
        "trade_fee": round(trade_fee, 2),
        "slippage_fee": round(entry_fees + sell_slip, 2),
        "fees": round(entry_fees + sell_fees, 2),
        "net_pnl": round(net_pnl, 2),
        "net_return": round(net_pnl / entry_cost, 4) if entry_cost > 0 else 0.0,
        "entry_prob": lot.get("entry_prob"),
        "entry_reason": lot.get("entry_reason", ""),
        "exit_reason": exit_reason,
    }
    return net_proceeds, sell_fees, trade
