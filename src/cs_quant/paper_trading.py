"""模拟实盘账本与事前风控引擎（Paper Trading Ledger）。

在投入任何真金白银之前，必须先用模拟账户跑完足够周期的样本外验证。
本引擎严格模拟真实 CS2 交易约束：
  - 精确平台手续费 / 提现费 / 半价差 / 滑点；
  - **T+7 交易冷却期**：每个批次独立记录 ``unlock_date``，未到期严禁卖出；
  - **事前风控闸门**：单标的最大仓位限制、最小下单金额、可用现金检查、
    账户最大回撤熔断（Kill Switch）；
  - **完整审计流水**：每笔成交、拒绝原因、每日净值曲线均持久化至 JSON 文件。
"""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import DATA_DIR
from .costs import DEFAULT_COST_MODEL, DEFAULT_TRADE_LOCK_DAYS, CostModel, get_cost_preset, sell_fee_only_model


DEFAULT_LEDGER_FILE = DATA_DIR / "paper_account.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_date(value: str | date | None) -> date:
    if isinstance(value, date):
        return value
    if value:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    return date.today()


def default_account(
    *,
    initial_capital: float = 100_000.0,
    platform: str = "buff",
    max_single_position: float = 0.25,
    max_drawdown_limit: float = 0.15,
    min_order_notional: float = 50.0,
) -> dict[str, Any]:
    cm = get_cost_preset(platform)
    return {
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "initial_capital": round(float(initial_capital), 2),
        "cash": round(float(initial_capital), 2),
        "peak_equity": round(float(initial_capital), 2),
        "realized_pnl": 0.0,
        "total_fees_paid": 0.0,
        "platform": cm.platform,
        "trade_lock_days": cm.trade_lock_days,
        "max_single_position": float(max_single_position),
        "max_drawdown_limit": float(max_drawdown_limit),
        "min_order_notional": float(min_order_notional),
        "kill_switch_triggered": False,
        "kill_switch_reason": None,
        "positions": [],
        "orders": [],
        "equity_history": [
            {
                "date": date.today().isoformat(),
                "equity": round(float(initial_capital), 2),
                "cash": round(float(initial_capital), 2),
                "market_value": 0.0,
                "drawdown": 0.0,
            }
        ],
    }


def load_account(ledger_path: Path = DEFAULT_LEDGER_FILE) -> dict[str, Any]:
    if not ledger_path.exists():
        account = default_account()
        save_account(account, ledger_path)
        return account
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "cash" in data:
            return data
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


def reset_account(
    *,
    initial_capital: float = 100_000.0,
    platform: str = "buff",
    max_single_position: float = 0.25,
    max_drawdown_limit: float = 0.15,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
) -> dict[str, Any]:
    account = default_account(
        initial_capital=initial_capital,
        platform=platform,
        max_single_position=max_single_position,
        max_drawdown_limit=max_drawdown_limit,
    )
    save_account(account, ledger_path)
    return account


def account_snapshot(
    account: dict[str, Any],
    prices: dict[str, float] | None = None,
    as_of: date | None = None,
) -> dict[str, Any]:
    prices = prices or {}
    today = as_of or date.today()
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

    return {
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
        "equity_history": account.get("equity_history", [])[-180:],
        "updated_at": account.get("updated_at"),
    }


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
        account.setdefault("positions", []).append(
            {
                "lot_id": uuid.uuid4().hex[:8],
                "item_id": item_id,
                "entry_date": today.isoformat(),
                "unlock_date": unlock_date.isoformat(),
                "qty": round(qty, 4),
                "entry_raw_price": round(price, 2),
                "entry_exec_price": round(exec_price, 4),
                "cost_basis": round(notional, 2),
                "last_price": round(price, 2),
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
            + (f"（另有 {locked_qty:.4f} 处于 CS2 T+{lock_days} 冷却锁定中{unlock_hint}，严禁提前卖出）" if locked_qty > 0 else "")
        )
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
            total_cost_basis += float(lot["cost_basis"]) * fraction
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


def mark_to_market(
    prices: dict[str, float],
    *,
    as_of: str | date | None = None,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
) -> dict[str, Any]:
    """用最新行情重估账户权益，更新峰值与回撤，必要时触发熔断。"""
    account = load_account(ledger_path)
    today = _parse_date(as_of)
    for lot in account.get("positions", []):
        item_id = str(lot["item_id"])
        if item_id in prices and prices[item_id] > 0:
            lot["last_price"] = round(float(prices[item_id]), 2)

    snap = account_snapshot(account, prices, as_of=today)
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
    }
    hist = account.setdefault("equity_history", [])
    if hist and hist[-1].get("date") == point["date"]:
        hist[-1] = point
    else:
        hist.append(point)
    save_account(account, ledger_path)
    return account_snapshot(account, prices, as_of=today)


# 并发安全：账本为「读-改-写」JSON，统一进程内重入锁，避免并发下单/估值/重置互相覆盖
from .security import locked_state as _locked_state  # noqa: E402

place_paper_order = _locked_state(place_paper_order)
mark_to_market = _locked_state(mark_to_market)
reset_account = _locked_state(reset_account)
