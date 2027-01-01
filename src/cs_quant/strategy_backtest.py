"""事件驱动策略回测引擎（模拟实盘约束：T+7 冷却期、精确平台成本、熔断器、无前视）。

与 `backtest.py`（预测误差评估）的区别：
  - `backtest.py` 回答「预测准不准」（MAE / MAPE / 配对 t / FDR q）；
  - 本模块回答「按规则真金白银交易能不能活下来、赚不赚钱」（净值曲线、夏普、
    索提诺、卡尔玛、最大回撤、盈亏比、胜率、手续费拖累、T+7 锁定拦截次数）。

核心防作弊约束：
  1. **无前视成交**：第 ``t`` 日收盘生成信号，第 ``t+1`` 日成交；
  2. **CS2 T+7 交易冷却**：买入后 ``trade_lock_days`` 天内绝对禁止卖出；
  3. **精确复利成本**：买入 ``price * (1 + s)``，卖出 ``price * (1 - s) * (1 - f) * (1 - w)``；
  4. **回撤熔断（Kill Switch）**：权益回撤达到 ``max_drawdown_limit`` 时触发熔断，
     禁止开新仓并尝试平掉已解锁头寸。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from math import log, sqrt
from statistics import mean, pstdev

from .costs import DEFAULT_COST_MODEL, CostModel
from .data import MarketRecord
from .models import create_model
from .risk import ewma_volatility, horizon_volatility, suggested_position


@dataclass(frozen=True)
class SimulatedTrade:
    item_id: str
    entry_date: str
    exit_date: str
    holding_days: int
    qty: float
    entry_price: float
    exit_price: float
    gross_pnl: float
    net_pnl: float
    net_return: float
    fees: float
    reason: str


@dataclass(frozen=True)
class StrategyBacktestResult:
    item_id: str
    strategy: str
    model_id: str | None
    platform: str
    trade_lock_days: int
    round_trip_cost: float
    initial_capital: float
    final_equity: float
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: int
    benchmark_return: float
    excess_return: float
    total_trades: int
    win_rate: float
    profit_factor: float
    payoff_ratio: float
    expectancy_per_trade: float
    avg_holding_days: float
    total_fees_paid: float
    fee_drag_pct: float
    turnover: float
    exposure_pct: float
    blocked_by_lock_count: int
    kill_switch_triggered: bool
    kill_switch_date: str | None
    equity_curve: list[dict[str, object]]
    trades: list[dict[str, object]]
    warnings: list[str]

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def _compute_metrics(
    *,
    initial_capital: float,
    equity_curve: list[dict[str, object]],
    trades: list[SimulatedTrade],
    total_fees: float,
    total_traded_notional: float,
    exposed_days: int,
    benchmark_return: float,
) -> dict[str, float | int]:
    n_days = len(equity_curve)
    final_equity = float(equity_curve[-1]["equity"]) if equity_curve else initial_capital
    total_return = (final_equity - initial_capital) / initial_capital if initial_capital > 0 else 0.0
    years = max(n_days / 365.0, 1.0 / 365.0)
    cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0 if initial_capital > 0 and final_equity > 0 else -1.0

    daily_rets: list[float] = []
    for i in range(1, n_days):
        prev_e = float(equity_curve[i - 1]["equity"])
        curr_e = float(equity_curve[i]["equity"])
        if prev_e > 0:
            daily_rets.append((curr_e - prev_e) / prev_e)

    ann_vol = pstdev(daily_rets) * sqrt(365.0) if len(daily_rets) >= 2 else 0.0
    avg_ret = mean(daily_rets) if daily_rets else 0.0
    sharpe = (avg_ret * 365.0) / ann_vol if ann_vol > 1e-9 else 0.0

    downside = [r for r in daily_rets if r < 0]
    down_dev = sqrt(sum(r * r for r in downside) / len(daily_rets)) * sqrt(365.0) if daily_rets else 0.0
    sortino = (avg_ret * 365.0) / down_dev if down_dev > 1e-9 else 0.0

    peak = initial_capital
    max_dd = 0.0
    dd_start = 0
    max_dd_dur = 0
    for i, pt in enumerate(equity_curve):
        eq = float(pt["equity"])
        if eq >= peak:
            peak = eq
            dd_start = i
        dd = (peak - eq) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
        max_dd_dur = max(max_dd_dur, i - dd_start)

    calmar = cagr / max_dd if max_dd > 1e-6 else 0.0

    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl <= 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    gross_win = sum(t.net_pnl for t in wins)
    gross_loss = abs(sum(t.net_pnl for t in losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)
    avg_win = mean([t.net_pnl for t in wins]) if wins else 0.0
    avg_loss = abs(mean([t.net_pnl for t in losses])) if losses else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 1e-9 else 0.0
    expectancy = mean([t.net_pnl for t in trades]) if trades else 0.0
    avg_hold = mean([t.holding_days for t in trades]) if trades else 0.0
    avg_equity = mean([float(p["equity"]) for p in equity_curve]) if equity_curve else initial_capital
    turnover = total_traded_notional / max(avg_equity, 1.0)
    exposure = exposed_days / max(n_days, 1)
    fee_drag = total_fees / max(initial_capital, 1.0)

    return {
        "final_equity": round(final_equity, 2),
        "total_return": round(total_return, 4),
        "cagr": round(cagr, 4),
        "annualized_volatility": round(ann_vol, 4),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "max_drawdown": round(max_dd, 4),
        "max_drawdown_duration_days": int(max_dd_dur),
        "excess_return": round(total_return - benchmark_return, 4),
        "total_trades": len(trades),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(min(profit_factor, 99.0), 3),
        "payoff_ratio": round(min(payoff, 99.0), 3),
        "expectancy_per_trade": round(expectancy, 2),
        "avg_holding_days": round(avg_hold, 1),
        "total_fees_paid": round(total_fees, 2),
        "fee_drag_pct": round(fee_drag, 4),
        "turnover": round(turnover, 3),
        "exposure_pct": round(exposure, 4),
    }


def _signal_for_strategy(
    *,
    strategy: str,
    history: list[MarketRecord],
    model_id: str | None,
    horizon: int,
    cost_model: CostModel,
    day_index: int,
    rebalance_every: int,
) -> tuple[str, float]:
    """返回 (action, target_weight_hint)。仅使用 history（<= t），严禁前视。"""
    prices = [r.price for r in history]
    if len(prices) < 35:
        return "HOLD", 0.0

    daily_vol = ewma_volatility(prices)
    h_vol = horizon_volatility(daily_vol, horizon)
    pos_hint = suggested_position(h_vol, risk_budget=0.015, max_position=0.50)

    if strategy == "buy_and_hold":
        return "BUY", 0.98

    if strategy == "vol_managed_momentum":
        if day_index % max(1, rebalance_every) != 0:
            return "HOLD", 0.0
        ma_fast = mean(prices[-10:])
        ma_slow = mean(prices[-30:])
        mom_20 = (prices[-1] - prices[-21]) / prices[-21] if len(prices) > 21 and prices[-21] > 0 else 0.0
        be = cost_model.breakeven_move(horizon)
        if ma_fast > ma_slow and mom_20 > be * 0.8:
            return "BUY", pos_hint
        if ma_fast < ma_slow * 0.99:
            return "SELL", 0.0
        return "HOLD", 0.0

    if strategy == "mean_reversion_gated":
        if len(prices) < 40:
            return "HOLD", 0.0
        ma20 = mean(prices[-20:])
        sd20 = pstdev(prices[-20:]) or 1e-6
        z = (prices[-1] - ma20) / sd20
        # 仅在明显超跌且预期均值回归空间高于保本线时买入
        expected_bounce = max(0.0, (ma20 - prices[-1]) / prices[-1])
        be = cost_model.breakeven_move(horizon)
        if z <= -1.6 and expected_bounce > be * 1.1:
            return "BUY", pos_hint
        if z >= 0.4:
            return "SELL", 0.0
        return "HOLD", 0.0

    if strategy == "model_signal":
        if day_index % max(1, rebalance_every) != 0:
            return "HOLD", 0.0
        selected_id = model_id or "wyckoff_panel"
        try:
            model = create_model(selected_id).fit(history)
            path = model.predict(horizon)
        except Exception:
            return "HOLD", 0.0
        if not path or prices[-1] <= 0:
            return "HOLD", 0.0
        gross = (path[-1] - prices[-1]) / prices[-1]
        net = cost_model.net_return(gross, horizon)
        if net > 0.015:
            return "BUY", pos_hint
        if net < -0.025:
            return "SELL", 0.0
        return "HOLD", 0.0

    raise ValueError(f"Unknown strategy: {strategy}")


def run_strategy_backtest(
    records: list[MarketRecord],
    *,
    strategy: str = "vol_managed_momentum",
    model_id: str | None = "wyckoff_panel",
    cost_model: CostModel = DEFAULT_COST_MODEL,
    initial_capital: float = 100_000.0,
    horizon: int = 14,
    warmup: int = 60,
    rebalance_every: int = 3,
    max_position: float = 0.50,
    max_drawdown_limit: float = 0.15,
    stop_loss_pct: float | None = 0.12,
    take_profit_pct: float | None = 0.25,
) -> StrategyBacktestResult:
    """运行单个标的的 T+7 模拟实盘策略回测。"""
    ordered = sorted(records, key=lambda r: r.date)
    if len(ordered) < 20:
        raise ValueError("Need at least 20 daily records for strategy backtest")

    item_id = ordered[0].item_id
    start_idx = 0 if strategy == "buy_and_hold" else min(warmup, len(ordered) - 10)
    start_idx = max(0, start_idx)
    lock_days = max(0, int(cost_model.trade_lock_days))

    cash = float(initial_capital)
    qty = 0.0
    entry_price = 0.0
    entry_raw_price = 0.0
    entry_date: date | None = None
    entry_fee = 0.0

    peak_equity = float(initial_capital)
    kill_switch = False
    kill_switch_date: str | None = None
    blocked_by_lock = 0
    total_fees = 0.0
    total_traded = 0.0
    exposed_days = 0

    trades: list[SimulatedTrade] = []
    equity_curve: list[dict[str, object]] = []
    pending_action: tuple[str, float, str] | None = None

    bench_start = ordered[start_idx].price
    bench_buy_price = bench_start * cost_model.buy_cost_multiplier
    bench_qty = initial_capital / bench_buy_price if bench_buy_price > 0 else 0.0

    for i in range(start_idx, len(ordered)):
        bar = ordered[i]
        price = bar.price

        # 1) 执行昨日收盘产生的次日指令（无前视成交）
        if pending_action is not None:
            act, weight_hint, reason = pending_action
            pending_action = None

            if act == "BUY" and qty == 0.0 and not kill_switch:
                alloc_frac = max(0.0, min(max_position if strategy != "buy_and_hold" else 1.0, weight_hint))
                budget = cash * alloc_frac
                exec_price = price * cost_model.buy_cost_multiplier
                if budget > 10.0 and exec_price > 0:
                    qty = budget / exec_price
                    buy_slip_fee = qty * (exec_price - price)
                    cash -= budget
                    entry_price = exec_price
                    entry_raw_price = price
                    entry_date = bar.date
                    entry_fee = buy_slip_fee
                    total_fees += buy_slip_fee
                    total_traded += budget

            elif act == "SELL" and qty > 0.0 and entry_date is not None:
                held = (bar.date - entry_date).days
                if held < lock_days:
                    blocked_by_lock += 1
                else:
                    proceeds_gross = qty * price
                    proceeds_net = proceeds_gross * cost_model.sell_keep_ratio
                    sell_fee = proceeds_gross - proceeds_net
                    gross_pnl = (price - entry_raw_price) * qty
                    net_pnl = proceeds_net - (entry_price * qty)
                    net_ret = net_pnl / (entry_price * qty) if entry_price * qty > 0 else 0.0
                    cash += proceeds_net
                    total_fees += sell_fee
                    total_traded += proceeds_gross
                    trades.append(
                        SimulatedTrade(
                            item_id=item_id,
                            entry_date=entry_date.isoformat(),
                            exit_date=bar.date.isoformat(),
                            holding_days=held,
                            qty=round(qty, 4),
                            entry_price=round(entry_raw_price, 2),
                            exit_price=round(price, 2),
                            gross_pnl=round(gross_pnl, 2),
                            net_pnl=round(net_pnl, 2),
                            net_return=round(net_ret, 4),
                            fees=round(entry_fee + sell_fee, 2),
                            reason=reason,
                        )
                    )
                    qty = 0.0
                    entry_date = None
                    entry_fee = 0.0

        # 2) 按收盘价估值并更新回撤 / 熔断器
        # 持仓按卖出净折算还是基准价估值：采用基准价 Mark-to-Market（行业惯例）
        pos_val = qty * price
        if qty > 0:
            exposed_days += 1
        equity = cash + pos_val
        if equity > peak_equity:
            peak_equity = equity
        dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0

        if not kill_switch and strategy != "buy_and_hold" and dd >= max_drawdown_limit:
            kill_switch = True
            kill_switch_date = bar.date.isoformat()

        bench_eq = bench_qty * price * cost_model.sell_keep_ratio if i == len(ordered) - 1 else bench_qty * price
        equity_curve.append(
            {
                "date": bar.date.isoformat(),
                "equity": round(equity, 2),
                "benchmark_equity": round(bench_eq, 2),
                "drawdown": round(dd, 4),
                "cash": round(cash, 2),
                "position_value": round(pos_val, 2),
                "price": round(price, 2),
            }
        )

        # 3) 当日收盘后生成次日信号
        if i == len(ordered) - 1:
            continue

        if strategy == "buy_and_hold":
            if qty == 0.0 and i == start_idx:
                pending_action = ("BUY", 1.0, "benchmark_entry")
            continue

        if kill_switch:
            if qty > 0.0:
                pending_action = ("SELL", 0.0, "kill_switch")
            continue

        # 止损/止盈检查（同样受 T+7 锁定约束！）
        if qty > 0.0 and entry_raw_price > 0:
            unrealized = (price - entry_raw_price) / entry_raw_price
            if stop_loss_pct is not None and unrealized <= -abs(stop_loss_pct):
                pending_action = ("SELL", 0.0, "stop_loss")
                continue
            if take_profit_pct is not None and unrealized >= abs(take_profit_pct):
                pending_action = ("SELL", 0.0, "take_profit")
                continue

        act, w_hint = _signal_for_strategy(
            strategy=strategy,
            history=ordered[: i + 1],
            model_id=model_id,
            horizon=horizon,
            cost_model=cost_model,
            day_index=i - start_idx,
            rebalance_every=rebalance_every,
        )
        if act == "BUY" and qty == 0.0:
            pending_action = ("BUY", w_hint, f"{strategy}_entry")
        elif act == "SELL" and qty > 0.0:
            pending_action = ("SELL", 0.0, f"{strategy}_exit")

    # 基准收益（买入持有扣除进出全部真实成本）
    bench_final = bench_qty * ordered[-1].price * cost_model.sell_keep_ratio
    benchmark_return = (bench_final - initial_capital) / initial_capital if initial_capital > 0 else 0.0

    # 若期末仍有持仓，保留未平仓市值在 final_equity 中，并提示警告
    stats = _compute_metrics(
        initial_capital=initial_capital,
        equity_curve=equity_curve,
        trades=trades,
        total_fees=total_fees,
        total_traded_notional=total_traded,
        exposed_days=exposed_days,
        benchmark_return=benchmark_return,
    )

    warnings: list[str] = []
    if kill_switch:
        warnings.append(f"回测于 {kill_switch_date} 触发 {max_drawdown_limit:.0%} 最大回撤熔断。")
    if blocked_by_lock > 0:
        warnings.append(f"CS2 T+{lock_days} 交易冷却期共拦截了 {blocked_by_lock} 次提前卖出请求。")
    if qty > 0:
        warnings.append("回测期末仍有未平仓头寸，净值已按最新收盘价估值。")
    if len(trades) < 5 and strategy != "buy_and_hold":
        warnings.append(f"成交笔数仅 {len(trades)} 笔，夏普与胜率统计不显著。")

    return StrategyBacktestResult(
        item_id=item_id,
        strategy=strategy,
        model_id=model_id if strategy == "model_signal" else None,
        platform=cost_model.platform,
        trade_lock_days=lock_days,
        round_trip_cost=round(cost_model.round_trip_rate, 5),
        initial_capital=round(initial_capital, 2),
        final_equity=float(stats["final_equity"]),
        total_return=float(stats["total_return"]),
        cagr=float(stats["cagr"]),
        annualized_volatility=float(stats["annualized_volatility"]),
        sharpe_ratio=float(stats["sharpe_ratio"]),
        sortino_ratio=float(stats["sortino_ratio"]),
        calmar_ratio=float(stats["calmar_ratio"]),
        max_drawdown=float(stats["max_drawdown"]),
        max_drawdown_duration_days=int(stats["max_drawdown_duration_days"]),
        benchmark_return=round(benchmark_return, 4),
        excess_return=float(stats["excess_return"]),
        total_trades=int(stats["total_trades"]),
        win_rate=float(stats["win_rate"]),
        profit_factor=float(stats["profit_factor"]),
        payoff_ratio=float(stats["payoff_ratio"]),
        expectancy_per_trade=float(stats["expectancy_per_trade"]),
        avg_holding_days=float(stats["avg_holding_days"]),
        total_fees_paid=float(stats["total_fees_paid"]),
        fee_drag_pct=float(stats["fee_drag_pct"]),
        turnover=float(stats["turnover"]),
        exposure_pct=float(stats["exposure_pct"]),
        blocked_by_lock_count=blocked_by_lock,
        kill_switch_triggered=kill_switch,
        kill_switch_date=kill_switch_date,
        equity_curve=equity_curve,
        trades=[asdict(t) for t in trades],
        warnings=warnings,
    )
