"""模拟实盘账本与事前风控引擎（Paper Trading Ledger）。

在投入任何真金白银之前，必须先用模拟账户跑完足够周期的样本外验证。
本引擎严格模拟真实 CS2 交易约束：
  - 精确平台手续费 / 提现费 / 半价差 / 滑点；
  - **T+7 交易冷却期**：每个批次独立记录 ``unlock_date``，未到期严禁卖出；
  - **事前风控闸门**：单标的最大仓位限制、最小下单金额、可用现金检查、
    账户最大回撤熔断（Kill Switch）；
  - **完整审计流水**：每笔成交、拒绝原因、每日净值曲线均持久化至 JSON 文件。

v1.25.0 起补齐「绩效口径」：
  - 平仓交易逐笔台账 ``trades``（成本、净到手、净盈亏、净收益率、持有天数、出场原因）；
  - 等权基准 ``bench_shares``（按建账日全市场标的等权买入持有），净值曲线同时记录
    ``benchmark_equity / exposure``，可直接对比超额收益；
  - 夏普 / 索提诺 / 年化波动 / PSR / DSR / 自助法区间（复用 ``backtest_stats``）、
    胜率、盈亏比、换手、平均仓位、T+7 拦截次数、费用归因；
  - ``auto`` 自动策略状态位（由 ``paper_strategy`` 写入，本模块只负责账本与校验）。
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from .config import DATA_DIR
from .costs import DEFAULT_TRADE_LOCK_DAYS, CostModel, sell_fee_only_model


DEFAULT_LEDGER_FILE = DATA_DIR / "paper_account.json"

#: 基准初始化所需的最少标的数量（避免用残缺行情构造伪基准）
_BENCHMARK_MIN_ITEMS = 20


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_date(value: str | date | None) -> date:
    if isinstance(value, date):
        return value
    if value:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    return date.today()


def default_auto_state() -> dict[str, Any]:
    """模拟实盘自动策略（跟随 AI 信号）的默认状态。"""
    return {
        "enabled": True,
        "last_bar": None,
        "last_run_at": None,
        "pending": [],
        "imported_ids": [],
        "log": [],
    }


def _migrate_account(account: dict[str, Any]) -> dict[str, Any]:
    """为旧版账本补齐新字段（不改变已有持仓/现金/流水）。"""
    account.setdefault("positions", [])
    account.setdefault("orders", [])
    account.setdefault("equity_history", [])
    account.setdefault("trades", [])
    account.setdefault("total_traded_notional", 0.0)
    account.setdefault("t7_lock_blocks", 0)
    account.setdefault("bench_shares", {})
    account.setdefault("start_closes", {})
    account.setdefault("bench_base_date", None)
    auto = account.get("auto")
    if not isinstance(auto, dict):
        auto = default_auto_state()
        account["auto"] = auto
    for key, val in default_auto_state().items():
        auto.setdefault(key, val)
    return account


def default_account(
    *,
    initial_capital: float = 100_000.0,
    platform: str = "buff",
    max_single_position: float = 0.25,
    max_drawdown_limit: float = 0.15,
    min_order_notional: float = 50.0,
) -> dict[str, Any]:
    cm = sell_fee_only_model(platform)
    return {
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "initial_capital": round(float(initial_capital), 2),
        "cash": round(float(initial_capital), 2),
        "peak_equity": round(float(initial_capital), 2),
        "realized_pnl": 0.0,
        "total_fees_paid": 0.0,
        "total_traded_notional": 0.0,
        "t7_lock_blocks": 0,
        "platform": cm.platform,
        "trade_lock_days": cm.trade_lock_days,
        "max_single_position": float(max_single_position),
        "max_drawdown_limit": float(max_drawdown_limit),
        "min_order_notional": float(min_order_notional),
        "kill_switch_triggered": False,
        "kill_switch_reason": None,
        "positions": [],
        "orders": [],
        "trades": [],
        "bench_shares": {},
        "start_closes": {},
        "bench_base_date": None,
        "equity_history": [
            {
                "date": date.today().isoformat(),
                "equity": round(float(initial_capital), 2),
                "cash": round(float(initial_capital), 2),
                "market_value": 0.0,
                "drawdown": 0.0,
                "exposure": 0.0,
                "flow": 0.0,
            }
        ],
        "auto": default_auto_state(),
    }


def load_account(ledger_path: Path = DEFAULT_LEDGER_FILE) -> dict[str, Any]:
    if not ledger_path.exists():
        account = default_account()
        save_account(account, ledger_path)
        return account
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "cash" in data:
            return _migrate_account(data)
    except (OSError, json.JSONDecodeError):
        pass
    account = default_account()
    save_account(account, ledger_path)
    return account


def save_account(account: dict[str, Any], ledger_path: Path = DEFAULT_LEDGER_FILE) -> None:
    account["updated_at"] = _now_iso()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(account, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(ledger_path)


# ---------------------------------------------------------------------------
# 等权基准（建账日全市场等权买入持有）
# ---------------------------------------------------------------------------
def _init_benchmark(
    account: dict[str, Any],
    prices: dict[str, float],
    *,
    cost_model: CostModel | None = None,
    base_date: date | None = None,
) -> bool:
    clean = {str(iid): float(px) for iid, px in (prices or {}).items() if float(px or 0.0) > 0}
    if len(clean) < _BENCHMARK_MIN_ITEMS:
        return False
    cm = cost_model or sell_fee_only_model(str(account.get("platform") or "buff"))
    initial = float(account.get("initial_capital") or 0.0)
    if initial <= 0:
        return False
    alloc = initial / len(clean)
    mult = max(1e-6, float(cm.buy_cost_multiplier))
    account["bench_shares"] = {iid: round(alloc / (px * mult), 8) for iid, px in clean.items()}
    account["start_closes"] = {iid: round(px, 4) for iid, px in clean.items()}
    account["bench_base_date"] = (base_date or date.today()).isoformat()
    return True


def ensure_benchmark(
    account: dict[str, Any],
    *,
    grouped: dict[str, Any] | None = None,
    prices: dict[str, float] | None = None,
    base_date: date | None = None,
) -> bool:
    """确保账本拥有等权基准（幂等）；无完整行情时返回 False。

    优先用 ``grouped``（真实日线数据集）在建账日（或最近 7 天内有报价的交易日）
    取全市场收盘价等权买入；只给了当前报价时要求标的数 ≥20，避免用残缺行情误建基准。
    """
    if account.get("bench_shares"):
        return True
    created = str(account.get("created_at") or "")[:10]
    base = base_date or (_parse_date(created) if created else date.today())
    if grouped:
        closes: dict[str, float] = {}
        for iid, recs in grouped.items():
            for rec in reversed(recs or []):
                try:
                    d = rec.date if isinstance(rec.date, date) else _parse_date(rec.date)
                    px = float(rec.price or 0.0)
                except Exception:
                    continue
                if d <= base and (base - d).days <= 7 and px > 0:
                    closes[str(iid)] = px
                    break
        if len(closes) >= _BENCHMARK_MIN_ITEMS:
            return _init_benchmark(account, closes, base_date=base)
        return False
    if prices:
        return _init_benchmark(account, prices, base_date=base)
    return False


def _benchmark_value(account: dict[str, Any], prices: dict[str, float] | None) -> float | None:
    shares = account.get("bench_shares") or {}
    if not shares:
        return None
    start_closes = account.get("start_closes") or {}
    px_map = prices or {}
    hit = sum(1 for iid in shares if float(px_map.get(iid, 0.0) or 0.0) > 0)
    if hit == 0:
        return None
    val = 0.0
    for iid, sh in shares.items():
        px = float(px_map.get(iid, 0.0) or 0.0)
        if px <= 0:
            px = float(start_closes.get(iid, 0.0) or 0.0)
        val += float(sh) * px
    return val


def benchmark_equity_series(
    account: dict[str, Any],
    curve: list[dict[str, Any]],
    grouped: dict[str, Any] | None = None,
) -> list[float | None]:
    """为净值曲线每个点给出等权基准权益（优先用点内已存值，否则按持仓份额回算）。"""
    shares = account.get("bench_shares") or {}
    start_closes = account.get("start_closes") or {}
    out: list[float | None] = []
    if not shares:
        return [None for _ in curve]
    closes_by_date: dict[str, dict[str, float]] = {}
    if grouped:
        wanted = {str(p.get("date")) for p in curve if p.get("benchmark_equity") is None}
        if wanted:
            for iid in shares:
                for rec in grouped.get(iid) or []:
                    try:
                        d_iso = (rec.date if isinstance(rec.date, date) else _parse_date(rec.date)).isoformat()
                    except Exception:
                        continue
                    if d_iso in wanted:
                        px = float(rec.price or 0.0)
                        if px > 0:
                            closes_by_date.setdefault(d_iso, {})[str(iid)] = px
    last_val: float | None = None
    for pt in curve:
        v = pt.get("benchmark_equity")
        if v is None:
            cmap = closes_by_date.get(str(pt.get("date")), {})
            val = 0.0
            cnt = 0
            for iid, sh in shares.items():
                px = float(cmap.get(iid, start_closes.get(iid, 0.0)) or 0.0)
                if px > 0:
                    val += float(sh) * px
                    cnt += 1
            v = val if cnt > 0 else last_val
        fv = float(v) if v is not None else None
        out.append(fv)
        last_val = fv
    return out


# ---------------------------------------------------------------------------
# 账本快照与绩效
# ---------------------------------------------------------------------------
def sellable_qty(account: dict[str, Any], item_id: str, as_of: date | None = None) -> float:
    """返回某标的当前已解锁（满足 T+7）的可卖件数。"""
    today = as_of or date.today()
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(account.get("trade_lock_days") or DEFAULT_TRADE_LOCK_DAYS))
    total = 0.0
    for lot in account.get("positions", []):
        if str(lot.get("item_id")) != str(item_id):
            continue
        try:
            unlocked = _parse_date(lot.get("unlock_date")) <= today and (
                today - _parse_date(lot.get("entry_date"))
            ).days >= lock_days
        except (ValueError, TypeError):
            unlocked = False
        if unlocked:
            total += float(lot.get("qty", 0.0) or 0.0)
    return total


def _performance_block(
    account: dict[str, Any],
    *,
    equity: float,
    cash: float,
    mv: float,
    dd: float,
    bench_equity: float | None,
    today: date,
    grouped: dict[str, Any] | None,
    n_trials: int = 1,
) -> dict[str, Any]:
    initial = float(account.get("initial_capital") or 0.0)
    today_iso = today.isoformat()
    hist = [dict(p) for p in (account.get("equity_history") or []) if p.get("date")]
    current_pt: dict[str, Any] = {
        "date": today_iso,
        "equity": round(equity, 2),
        "cash": round(cash, 2),
        "market_value": round(mv, 2),
        "drawdown": round(dd, 4),
        "exposure": round(mv / equity, 4) if equity > 0 else 0.0,
        "benchmark_equity": round(bench_equity, 2) if bench_equity is not None else None,
        "flow": 0.0,
    }
    hist = [p for p in hist if str(p.get("date")) != today_iso] + [current_pt]
    hist.sort(key=lambda p: str(p.get("date")))

    total_ret = (equity - initial) / initial if initial > 0 else 0.0
    bench_series = benchmark_equity_series(account, hist, grouped)
    bench_final = bench_series[-1] if bench_series and bench_series[-1] is not None else None
    bench_ret = (bench_final - initial) / initial if (bench_final is not None and initial > 0) else None
    excess_ret = (total_ret - bench_ret) if bench_ret is not None else None

    daily_rets: list[float] = []
    exposures: list[float] = []
    for i, p in enumerate(hist):
        eq = float(p.get("equity") or 0.0)
        if i > 0:
            prev = float(hist[i - 1].get("equity") or 0.0)
            if prev > 0:
                daily_rets.append(eq / prev - 1.0)
        exp = p.get("exposure")
        if exp is None:
            exp = (1.0 - float(p.get("cash") or 0.0) / eq) if eq > 0 else 0.0
        exposures.append(max(0.0, min(1.0, float(exp))))

    from .backtest_stats import sharpe_significance_summary

    sig = sharpe_significance_summary(daily_rets, n_trials=max(1, int(n_trials)))

    rf_daily = 0.02 / 365.0
    sharpe = 0.0
    sortino = 0.0
    if len(daily_rets) >= 2:
        mu = mean(daily_rets)
        sd = pstdev(daily_rets)
        if sd > 1e-9:
            sharpe = ((mu - rf_daily) / sd) * math.sqrt(365.0)
        downside = [min(0.0, r - rf_daily) for r in daily_rets]
        dd_dev = math.sqrt(sum(d * d for d in downside) / len(downside))
        if dd_dev > 1e-9:
            sortino = ((mu - rf_daily) / dd_dev) * math.sqrt(365.0)
    volatility = pstdev(daily_rets) * math.sqrt(365.0) if len(daily_rets) >= 2 else None

    try:
        first_d = _parse_date(hist[0].get("date"))
        last_d = _parse_date(hist[-1].get("date"))
        span_days = (last_d - first_d).days
    except Exception:
        span_days = 0
    days = max(1, span_days if span_days > 0 else len(hist) - 1)
    growth = 1.0 + total_ret
    cagr = growth ** (365.0 / days) - 1.0 if (initial > 0 and growth > 0) else -1.0

    trades = list(account.get("trades") or [])
    wins = [t for t in trades if float(t.get("net_pnl", 0.0) or 0.0) > 0]
    losses = [t for t in trades if float(t.get("net_pnl", 0.0) or 0.0) <= 0]
    gross_win = sum(float(t.get("net_pnl", 0.0) or 0.0) for t in wins)
    gross_loss = abs(sum(float(t.get("net_pnl", 0.0) or 0.0) for t in losses))
    win_rate = (len(wins) / len(trades)) if trades else None
    profit_factor = (
        (gross_win / gross_loss)
        if gross_loss > 1e-6
        else (99.0 if gross_win > 0 else 0.0)
    )
    avg_hold = mean(float(t.get("hold_days", 0.0) or 0.0) for t in trades) if trades else 0.0
    avg_win = (gross_win / len(wins)) if wins else 0.0
    avg_loss = (-gross_loss / len(losses)) if losses else 0.0
    expectancy = (
        mean(float(t.get("net_pnl", 0.0) or 0.0) for t in trades) if trades else 0.0
    )

    avg_eq = mean(float(p.get("equity") or 0.0) for p in hist) or initial or 1.0
    total_traded = float(account.get("total_traded_notional", 0.0) or 0.0)
    turnover = total_traded / avg_eq if avg_eq > 0 else 0.0

    buy_fees = sum(
        float(o.get("fees", 0.0) or 0.0)
        for o in account.get("orders", [])
        if o.get("status") == "FILLED" and str(o.get("side")).upper() == "BUY"
    )
    sell_fees = sum(
        float(o.get("fees", 0.0) or 0.0)
        for o in account.get("orders", [])
        if o.get("status") == "FILLED" and str(o.get("side")).upper() == "SELL"
    )
    total_fees = float(account.get("total_fees_paid", 0.0) or 0.0)

    return {
        "benchmark_equity": round(bench_final, 2) if bench_final is not None else None,
        "benchmark_return": round(bench_ret, 4) if bench_ret is not None else None,
        "excess_return": round(excess_ret, 4) if excess_ret is not None else None,
        "cagr": round(cagr, 4),
        "volatility": round(volatility, 4) if volatility is not None else None,
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "sharpe_psr": sig.get("sharpe_psr"),
        "sharpe_dsr": sig.get("sharpe_dsr"),
        "dsr_trials": sig.get("dsr_trials"),
        "sharpe_ci_low": sig.get("sharpe_ci_low"),
        "sharpe_ci_high": sig.get("sharpe_ci_high"),
        "min_track_record_days": sig.get("min_track_record_days"),
        "return_skew": sig.get("return_skew"),
        "return_kurtosis": sig.get("return_kurtosis"),
        "return_obs": len(daily_rets),
        "closed_trades": len(trades),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate": round(win_rate, 4) if win_rate is not None else None,
        "profit_factor": round(min(profit_factor, 99.0), 3),
        "avg_hold_days": round(avg_hold, 1),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "expectancy": round(expectancy, 2),
        "total_traded_notional": round(total_traded, 2),
        "turnover": round(turnover, 2),
        "avg_exposure": round(mean(exposures), 4) if exposures else 0.0,
        "t7_lock_blocks": int(account.get("t7_lock_blocks", 0) or 0),
        "fee_breakdown": {
            "buy_fees": round(buy_fees, 2),
            "sell_fees": round(sell_fees, 2),
            "total_fees": round(total_fees, 2),
            "fee_drag_pct": round(total_fees / initial, 4) if initial > 0 else 0.0,
        },
    }


def _auto_view(account: dict[str, Any]) -> dict[str, Any]:
    auto = account.get("auto") or {}
    pending = list(auto.get("pending") or [])
    view: dict[str, Any] = {
        "enabled": bool(auto.get("enabled", True)),
        "last_bar": auto.get("last_bar"),
        "last_run_at": auto.get("last_run_at"),
        "pending": pending,
        "pending_count": len(pending),
        "log": list(reversed((auto.get("log") or [])[-40:])),
        "imported_count": len(auto.get("imported_ids") or []),
    }
    try:
        from .paper_strategy import paper_auto_config

        cfg = paper_auto_config(account)
        view.update(
            {
                "cost_mode": cfg.cost_mode,
                "max_positions": cfg.max_positions,
                "max_single_weight": cfg.max_single_weight,
                "buy_threshold": cfg.buy_threshold,
                "cost_stress_check": bool(cfg.cost_stress_check),
                "capacity_check": bool(cfg.capacity_check),
            }
        )
    except Exception:
        pass
    return view


def account_snapshot(
    account: dict[str, Any],
    prices: dict[str, float] | None = None,
    as_of: date | None = None,
    *,
    grouped: dict[str, Any] | None = None,
    n_trials: int = 1,
) -> dict[str, Any]:
    prices = prices or {}
    today = as_of or date.today()
    ensure_benchmark(account, grouped=grouped, prices=prices if len(prices) >= _BENCHMARK_MIN_ITEMS else None)

    positions_out: list[dict[str, Any]] = []
    market_value = 0.0
    unrealized_pnl = 0.0
    locked_value = 0.0

    for lot in account.get("positions", []):
        item_id = str(lot["item_id"])
        qty = float(lot["qty"])
        cost_basis = float(lot["cost_basis"])
        mark = float(prices.get(item_id, lot.get("last_price", lot["entry_raw_price"])))
        mv = qty * mark
        upnl = mv - cost_basis
        unlock = _parse_date(lot["unlock_date"])
        days_left = max(0, (unlock - today).days)
        is_locked = days_left > 0
        if is_locked:
            locked_value += mv
        market_value += mv
        unrealized_pnl += upnl
        positions_out.append(
            {
                **lot,
                "mark_price": round(mark, 2),
                "market_value": round(mv, 2),
                "unrealized_pnl": round(upnl, 2),
                "unrealized_return": round(upnl / cost_basis, 4) if cost_basis > 0 else 0.0,
                "days_to_unlock": days_left,
                "is_locked": is_locked,
            }
        )

    cash = float(account["cash"])
    equity = cash + market_value
    peak = max(float(account.get("peak_equity", equity)), equity)
    dd = (peak - equity) / peak if peak > 0 else 0.0
    initial = float(account["initial_capital"])
    total_ret = (equity - initial) / initial if initial > 0 else 0.0
    bench_eq = _benchmark_value(account, prices)

    perf = _performance_block(
        account,
        equity=equity,
        cash=cash,
        mv=market_value,
        dd=dd,
        bench_equity=bench_eq,
        today=today,
        grouped=grouped,
        n_trials=n_trials,
    )

    snap: dict[str, Any] = {
        "initial_capital": round(initial, 2),
        "cash": round(cash, 2),
        "market_value": round(market_value, 2),
        "locked_value": round(locked_value, 2),
        "total_equity": round(equity, 2),
        "peak_equity": round(peak, 2),
        "drawdown": round(dd, 4),
        "total_return": round(total_ret, 4),
        "realized_pnl": round(float(account.get("realized_pnl", 0.0)), 2),
        "unrealized_pnl": round(unrealized_pnl, 2),
        "total_fees_paid": round(float(account.get("total_fees_paid", 0.0)), 2),
        "platform": account.get("platform", "buff"),
        "trade_lock_days": int(account.get("trade_lock_days", 7)),
        "max_single_position": float(account.get("max_single_position", 0.25)),
        "max_drawdown_limit": float(account.get("max_drawdown_limit", 0.15)),
        "kill_switch_triggered": bool(account.get("kill_switch_triggered", False)),
        "kill_switch_reason": account.get("kill_switch_reason"),
        "positions": positions_out,
        "orders": list(reversed(account.get("orders", [])[-50:])),
        "trades": list(reversed(account.get("trades", [])[-200:])),
        "equity_history": account.get("equity_history", [])[-260:],
        "benchmark_base_date": account.get("bench_base_date"),
        "auto": _auto_view(account),
        "updated_at": account.get("updated_at"),
    }
    snap.update(perf)
    return snap


def _record_order(
    account: dict[str, Any],
    *,
    item_id: str,
    side: str,
    status: str,
    order_date: date,
    qty: float,
    price: float,
    exec_price: float,
    notional: float,
    fees: float,
    reason: str,
    note: str = "",
) -> dict[str, Any]:
    order = {
        "order_id": uuid.uuid4().hex[:10],
        "timestamp": _now_iso(),
        "date": order_date.isoformat(),
        "item_id": item_id,
        "side": side,
        "status": status,
        "qty": round(qty, 4),
        "price": round(price, 2),
        "exec_price": round(exec_price, 2),
        "notional": round(notional, 2),
        "fees": round(fees, 2),
        "reason": reason,
        "note": note,
    }
    account.setdefault("orders", []).append(order)
    return order


def place_paper_order(
    *,
    item_id: str,
    side: str,
    price: float,
    qty: float = 1.0,
    order_date: str | date | None = None,
    cost_model: CostModel | None = None,
    note: str = "",
    signal_date: str | None = None,
    exit_reason: str | None = None,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    prices_for_mark: dict[str, float] | None = None,
) -> dict[str, Any]:
    """执行模拟下单（含事前风控校验与 T+7 锁定拦截）。"""
    account = load_account(ledger_path)
    side_u = side.strip().upper()
    if side_u not in {"BUY", "SELL"}:
        raise ValueError("side must be BUY or SELL")
    if price <= 0 or qty <= 0:
        raise ValueError("price and qty must be positive")

    cm = cost_model or sell_fee_only_model(account.get("platform", "buff"))
    # 市场硬规则：CS2 饰品买入后至少冷却 7 天（T+7），任何成本模型覆盖都不得放宽
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(cm.trade_lock_days))
    today = _parse_date(order_date)
    marks = dict(prices_for_mark or {})
    marks[item_id] = price
    snap = account_snapshot(account, marks, as_of=today)
    equity = float(snap["total_equity"])

    if side_u == "BUY":
        if account.get("kill_switch_triggered"):
            order = _record_order(
                account,
                item_id=item_id,
                side=side_u,
                status="REJECTED",
                order_date=today,
                qty=qty,
                price=price,
                exec_price=0.0,
                notional=qty * price,
                fees=0.0,
                reason="账户已触发最大回撤熔断（Kill Switch），禁止开新仓",
                note=note,
            )
            save_account(account, ledger_path)
            return {"ok": False, "order": order, "account": account_snapshot(account, marks, today)}

        exec_price = price * cm.buy_cost_multiplier
        notional = qty * exec_price
        fees = qty * (exec_price - price)
        min_notional = float(account.get("min_order_notional", 50.0))
        if notional < min_notional:
            order = _record_order(
                account,
                item_id=item_id,
                side=side_u,
                status="REJECTED",
                order_date=today,
                qty=qty,
                price=price,
                exec_price=exec_price,
                notional=notional,
                fees=0.0,
                reason=f"下单金额 ¥{notional:.2f} 低于最小限制 ¥{min_notional:.2f}",
                note=note,
            )
            save_account(account, ledger_path)
            return {"ok": False, "order": order, "account": account_snapshot(account, marks, today)}

        if notional > float(account["cash"]):
            order = _record_order(
                account,
                item_id=item_id,
                side=side_u,
                status="REJECTED",
                order_date=today,
                qty=qty,
                price=price,
                exec_price=exec_price,
                notional=notional,
                fees=0.0,
                reason=f"可用现金不足（需 ¥{notional:.2f}，可用 ¥{account['cash']:.2f}）",
                note=note,
            )
            save_account(account, ledger_path)
            return {"ok": False, "order": order, "account": account_snapshot(account, marks, today)}

        existing_mv = sum(
            float(lot["qty"]) * float(marks.get(str(lot["item_id"]), lot.get("last_price", price)))
            for lot in account.get("positions", [])
            if lot["item_id"] == item_id
        )
        max_pos_val = equity * float(account.get("max_single_position", 0.25))
        if existing_mv + notional > max_pos_val + 1e-6:
            order = _record_order(
                account,
                item_id=item_id,
                side=side_u,
                status="REJECTED",
                order_date=today,
                qty=qty,
                price=price,
                exec_price=exec_price,
                notional=notional,
                fees=0.0,
                reason=(
                    f"超出单标的最大仓位限制 {account.get('max_single_position', 0.25):.0%}"
                    f"（上限 ¥{max_pos_val:.2f}，成交后 ¥{existing_mv + notional:.2f}）"
                ),
                note=note,
            )
            save_account(account, ledger_path)
            return {"ok": False, "order": order, "account": account_snapshot(account, marks, today)}

        unlock_date = today + timedelta(days=lock_days)
        account["cash"] = round(float(account["cash"]) - notional, 2)
        account["total_fees_paid"] = round(float(account.get("total_fees_paid", 0.0)) + fees, 2)
        account["total_traded_notional"] = round(float(account.get("total_traded_notional", 0.0)) + notional, 2)
        account.setdefault("positions", []).append(
            {
                "lot_id": uuid.uuid4().hex[:8],
                "item_id": item_id,
                "entry_date": today.isoformat(),
                "unlock_date": unlock_date.isoformat(),
                "signal_date": signal_date or today.isoformat(),
                "qty": round(qty, 4),
                "entry_raw_price": round(price, 2),
                "entry_exec_price": round(exec_price, 4),
                "cost_basis": round(notional, 2),
                "entry_fees": round(fees, 2),
                "last_price": round(price, 2),
                "entry_reason": note or "手工模拟买入",
            }
        )
        order = _record_order(
            account,
            item_id=item_id,
            side=side_u,
            status="FILLED",
            order_date=today,
            qty=qty,
            price=price,
            exec_price=exec_price,
            notional=notional,
            fees=fees,
            reason=f"成交，CS2 锁定至 {unlock_date.isoformat()}",
            note=note,
        )
        account["peak_equity"] = round(max(float(account.get("peak_equity", equity)), equity), 2)
        save_account(account, ledger_path)
        return {"ok": True, "order": order, "account": account_snapshot(account, marks, today)}

    # SELL: 按 FIFO 严格校验 T+7 市场冷却期（lock_days 已在函数开头取 max(7, cm.trade_lock_days)）
    unlocked_lots = [
        lot
        for lot in account.get("positions", [])
        if lot["item_id"] == item_id
        and _parse_date(lot["unlock_date"]) <= today
        and (today - _parse_date(lot["entry_date"])).days >= lock_days
    ]
    unlocked_qty = sum(float(lot["qty"]) for lot in unlocked_lots)
    if unlocked_qty + 1e-9 < qty:
        locked_lots = [
            lot
            for lot in account.get("positions", [])
            if lot["item_id"] == item_id
            and (
                _parse_date(lot["unlock_date"]) > today
                or (today - _parse_date(lot["entry_date"])).days < lock_days
            )
        ]
        locked_qty = sum(float(lot["qty"]) for lot in locked_lots)
        unlock_hint = ""
        if locked_lots:
            earliest_unlock = min(str(lot["unlock_date"]) for lot in locked_lots)
            unlock_hint = f"，最早解锁日 {earliest_unlock}"
        msg = (
            f"可卖数量不足：请求 {qty}，已解锁 {unlocked_qty:.4f}"
            + (
                f"（另有 {locked_qty:.4f} 处于 CS2 T+{lock_days} 冷却锁定中{unlock_hint}，严禁提前卖出）"
                if locked_qty > 0
                else ""
            )
        )
        if locked_qty > 0:
            account["t7_lock_blocks"] = int(account.get("t7_lock_blocks", 0)) + 1
        order = _record_order(
            account,
            item_id=item_id,
            side=side_u,
            status="REJECTED",
            order_date=today,
            qty=qty,
            price=price,
            exec_price=0.0,
            notional=qty * price,
            fees=0.0,
            reason=msg,
            note=note,
        )
        save_account(account, ledger_path)
        return {"ok": False, "order": order, "account": account_snapshot(account, marks, today)}

    remaining = qty
    total_cost_basis = 0.0
    new_positions: list[dict[str, Any]] = []
    closed_alloc: list[tuple[dict[str, Any], float, float]] = []
    for lot in account.get("positions", []):
        if (
            remaining > 1e-9
            and lot["item_id"] == item_id
            and _parse_date(lot["unlock_date"]) <= today
            and (today - _parse_date(lot["entry_date"])).days >= lock_days
        ):
            lot_qty = float(lot["qty"])
            take = min(lot_qty, remaining)
            fraction = take / lot_qty if lot_qty > 0 else 1.0
            cost_consumed = float(lot["cost_basis"]) * fraction
            total_cost_basis += cost_consumed
            closed_alloc.append((lot, take, cost_consumed))
            left = lot_qty - take
            remaining -= take
            if left > 1e-6:
                new_positions.append(
                    {
                        **lot,
                        "qty": round(left, 4),
                        "cost_basis": round(float(lot["cost_basis"]) * (1.0 - fraction), 2),
                    }
                )
        else:
            new_positions.append(lot)

    gross_proceeds = qty * price
    net_proceeds = gross_proceeds * cm.sell_keep_ratio
    sell_fee = gross_proceeds - net_proceeds
    pnl = net_proceeds - total_cost_basis
    account["positions"] = new_positions
    account["cash"] = round(float(account["cash"]) + net_proceeds, 2)
    account["realized_pnl"] = round(float(account.get("realized_pnl", 0.0)) + pnl, 2)
    account["total_fees_paid"] = round(float(account.get("total_fees_paid", 0.0)) + sell_fee, 2)
    account["total_traded_notional"] = round(float(account.get("total_traded_notional", 0.0)) + net_proceeds, 2)

    # 逐笔平仓台账：按批次拆分净到手与成本，供胜率/盈亏比/夏普等绩效统计
    trades = account.setdefault("trades", [])
    reason_final = str(exit_reason or note or "MANUAL")
    for lot, take, cost_consumed in closed_alloc:
        share = take / qty if qty > 0 else 0.0
        alloc_net = net_proceeds * share
        alloc_fee = sell_fee * share
        trade_pnl = alloc_net - cost_consumed
        try:
            entry_d = _parse_date(lot.get("entry_date"))
            hold_days = (today - entry_d).days
            entry_iso = entry_d.isoformat()
        except Exception:
            hold_days = 0
            entry_iso = str(lot.get("entry_date") or "")
        trades.append(
            {
                "trade_id": uuid.uuid4().hex[:8],
                "item_id": item_id,
                "lot_id": lot.get("lot_id"),
                "entry_date": entry_iso,
                "exit_date": today.isoformat(),
                "hold_days": hold_days,
                "qty": round(take, 4),
                "entry_raw_price": round(float(lot.get("entry_raw_price", 0.0)), 2),
                "exit_raw_price": round(float(price), 2),
                "exit_exec_price": round(float(price) * cm.sell_keep_ratio, 4),
                "cost_basis": round(cost_consumed, 2),
                "net_proceeds": round(alloc_net, 2),
                "sell_fee": round(alloc_fee, 2),
                "net_pnl": round(trade_pnl, 2),
                "net_return": round(trade_pnl / cost_consumed, 4) if cost_consumed > 0 else 0.0,
                "exit_reason": reason_final,
                "signal_date": signal_date,
                "note": note,
            }
        )

    order = _record_order(
        account,
        item_id=item_id,
        side=side_u,
        status="FILLED",
        order_date=today,
        qty=qty,
        price=price,
        exec_price=net_proceeds / qty,
        notional=net_proceeds,
        fees=sell_fee,
        reason=f"成交，实现盈亏 ¥{pnl:+.2f}",
        note=note,
    )
    save_account(account, ledger_path)
    return {"ok": True, "order": order, "account": account_snapshot(account, marks, today)}


def reset_account(
    *,
    initial_capital: float = 100_000.0,
    platform: str = "buff",
    max_single_position: float = 0.25,
    max_drawdown_limit: float = 0.15,
    prices: dict[str, float] | None = None,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
) -> dict[str, Any]:
    account = default_account(
        initial_capital=initial_capital,
        platform=platform,
        max_single_position=max_single_position,
        max_drawdown_limit=max_drawdown_limit,
    )
    if prices:
        _init_benchmark(account, prices, cost_model=sell_fee_only_model(platform), base_date=date.today())
    save_account(account, ledger_path)
    return _migrate_account(account)


def mark_to_market(
    prices: dict[str, float],
    *,
    as_of: str | date | None = None,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    grouped: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """用最新行情重估账户权益，更新峰值与回撤，必要时触发熔断。"""
    account = load_account(ledger_path)
    today = _parse_date(as_of)
    ensure_benchmark(account, grouped=grouped, prices=prices if len(prices or {}) >= _BENCHMARK_MIN_ITEMS else None)
    for lot in account.get("positions", []):
        item_id = str(lot["item_id"])
        if item_id in prices and prices[item_id] > 0:
            lot["last_price"] = round(float(prices[item_id]), 2)

    snap = account_snapshot(account, prices, as_of=today, grouped=grouped)
    equity = float(snap["total_equity"])
    peak = max(float(account.get("peak_equity", equity)), equity)
    dd = (peak - equity) / peak if peak > 0 else 0.0
    account["peak_equity"] = round(peak, 2)

    limit = float(account.get("max_drawdown_limit", 0.15))
    if not account.get("kill_switch_triggered") and dd >= limit:
        account["kill_switch_triggered"] = True
        account["kill_switch_reason"] = f"{today.isoformat()} 权益回撤 {dd:.2%} 触及熔断阈值 {limit:.0%}"

    point = {
        "date": today.isoformat(),
        "equity": round(equity, 2),
        "cash": round(float(account["cash"]), 2),
        "market_value": round(float(snap["market_value"]), 2),
        "drawdown": round(dd, 4),
        "exposure": round(float(snap["market_value"]) / equity, 4) if equity > 0 else 0.0,
        "benchmark_equity": snap.get("benchmark_equity"),
        "flow": 0.0,
    }
    hist = account.setdefault("equity_history", [])
    if hist and hist[-1].get("date") == point["date"]:
        hist[-1] = point
    else:
        hist.append(point)
    save_account(account, ledger_path)
    return account_snapshot(account, prices, as_of=today, grouped=grouped)


# 并发安全：账本为「读-改-写」JSON，统一进程内重入锁，避免并发下单/估值/重置互相覆盖
from .security import locked_state as _locked_state  # noqa: E402

place_paper_order = _locked_state(place_paper_order)
mark_to_market = _locked_state(mark_to_market)
reset_account = _locked_state(reset_account)
