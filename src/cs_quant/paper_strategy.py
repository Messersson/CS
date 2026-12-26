"""模拟实盘账户（``paper_account.json``）自动策略：按 AI 托管同一套信号自动挂单、次日成交。

设计（v1.25.0，与 AI 托管账户共享同一套选品/风控结论，避免第二次拟合造成信号不一致）：

  1. **信号来源**：只跟随 AI 托管账户在**同一交易日**（``signal_date == 当前最新交易日``）
     新挂出的 ``pending_buys / pending_sells`` —— 它们已经通过了方向概率校准、成本硬门槛、
     成本压力测试、容量约束、品类/相关性/波动率分配等全部闸门；
  2. **资金比例缩放**：买入预算按 ``模拟实盘权益 / AI 托管权益`` 等比缩放（同一策略权重用
     不同本金执行），并按模拟实盘自身单标的上限再做一次约束；
  3. **T+1 成交**：信号日只写入模拟实盘自己的 ``auto.pending`` 挂单，必须等出现下一根真实
     日线（``as_of > signal_date``）才按该日收盘价调用 ``place_paper_order`` 成交；
  4. **独立成本与事前风控**：成交走模拟实盘自己的平台成本模型（默认 fee_only，可切
     conservative）与 T+7 锁定、单标的仓位上限、最小下单额、回撤熔断校验；
  5. **幂等**：每条 AI 挂单用 ``source_order_id`` 记录，只导入一次；同 bar 重复调用既不会
     重复导入，也不会重复成交。
"""

from __future__ import annotations

import dataclasses
import math
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .ai_autopilot import (
    DEFAULT_AUTOPILOT_FILE,
    AutopilotConfig,
    _latest_real_closes,
    _resolve_cost_models,
    load_autopilot_account,
)
from .paper_trading import (
    DEFAULT_LEDGER_FILE,
    account_snapshot,
    default_auto_state,
    load_account,
    place_paper_order,
    save_account,
    sellable_qty,
)
from .real_data import load_real_kline_dataset

_IMPORT_CAP = 400
_LOG_CAP = 80


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def paper_auto_config(account: dict[str, Any]) -> AutopilotConfig:
    """模拟实盘自动策略使用的配置（继承 AI 托管默认门槛，并叠加账户内覆盖项）。"""
    overrides = ((account.get("auto") or {}).get("config") or {}) if isinstance(account.get("auto"), dict) else {}
    valid = {f.name for f in dataclasses.fields(AutopilotConfig)}
    base = AutopilotConfig(
        initial_capital=float(account.get("initial_capital") or 100_000.0),
        platform=str(account.get("platform") or "buff"),
    )
    merged = {f.name: getattr(base, f.name) for f in dataclasses.fields(AutopilotConfig)}
    for key, val in (overrides or {}).items():
        if key in valid and val is not None:
            merged[key] = val
    return AutopilotConfig(**merged).normalized()


def set_paper_auto(
    enabled: bool,
    *,
    config: dict[str, Any] | None = None,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
) -> dict[str, Any]:
    """开关「模拟实盘自动跟随 AI 信号」。"""
    account = load_account(ledger_path)
    auto = account.setdefault("auto", default_auto_state())
    auto["enabled"] = bool(enabled)
    if config:
        valid = {f.name for f in dataclasses.fields(AutopilotConfig)}
        cur = dict(auto.get("config") or {})
        for key, val in config.items():
            if key in valid and val is not None:
                cur[key] = val
        auto["config"] = cur
    save_account(account, ledger_path)
    return account


def _paper_equity(cash: float, positions: list[dict[str, Any]], close_map: dict[str, float]) -> float:
    mv = 0.0
    for lot in positions:
        px = float(close_map.get(str(lot.get("item_id")), lot.get("last_price", lot.get("entry_raw_price", 0.0))) or 0.0)
        mv += float(lot.get("qty", 0.0)) * px
    return float(cash) + mv


def _ap_equity(account: dict[str, Any], close_map: dict[str, float]) -> float:
    mv = 0.0
    for lot in account.get("open_lots", []) or []:
        px = float(close_map.get(str(lot.get("item_id")), lot.get("last_price", lot.get("entry_raw_price", 0.0))) or 0.0)
        mv += float(lot.get("qty", 0.0)) * px
    return float(account.get("cash", 0.0) or 0.0) + mv


def step_paper_strategy(
    *,
    grouped: dict[str, list[Any]] | None = None,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    autopilot_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """执行一轮模拟实盘自动策略：先按新 bar 成交旧挂单，再导入 AI 当日新挂单。

    返回 ``ran`` 表示本轮是否做了实际处理（无待办且无新信号时跳过，后台 30 分钟轮询不重复计算）。
    ``force=True`` 时即使无待办也会返回完整快照（供「立即执行一轮」按钮使用）。
    """
    ap_path = autopilot_path or DEFAULT_AUTOPILOT_FILE
    account = load_account(ledger_path)
    auto = account.setdefault("auto", default_auto_state())
    for key, val in default_auto_state().items():
        auto.setdefault(key, val)

    if not auto.get("enabled", True) and not force:
        return {"ran": False, "reason": "auto_disabled"}

    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    if not grouped:
        return {"ran": False, "reason": "no_market_data"}
    as_of, close_map = _latest_real_closes(grouped)
    as_of_iso = as_of.isoformat()
    if not close_map:
        return {"ran": False, "reason": "no_market_data"}

    today = date.today()
    cfg = paper_auto_config(account)
    cm, _full_cm, _withdraw = _resolve_cost_models(cfg)
    lock_days = int(account.get("trade_lock_days") or 7)
    min_notional = float(account.get("min_order_notional", 50.0))

    ap = load_autopilot_account(ap_path)
    own_pending = list(auto.get("pending") or [])
    imported_list = [str(x) for x in (auto.get("imported_ids") or [])]
    imported_set = set(imported_list)

    due = [o for o in own_pending if str(o.get("signal_date") or "") and str(o.get("signal_date")) < as_of_iso]
    ap_orders = list(ap.get("pending_buys") or []) + list(ap.get("pending_sells") or [])
    fresh_ap_orders = [
        o
        for o in ap_orders
        if str(o.get("signal_date") or "") == as_of_iso and str(o.get("order_id") or "") not in imported_set
    ]
    if not due and not fresh_ap_orders and not force:
        return {"ran": False, "reason": "up_to_date", "bar": as_of_iso}

    logs: list[str] = []
    executed: list[str] = []
    keep: list[dict[str, Any]] = []

    # ---- 1) 执行此前交易日挂出的模拟实盘挂单（T+1：必须 as_of > signal_date） ----
    for order in own_pending:
        sig = str(order.get("signal_date") or "")
        if not sig or sig >= as_of_iso:
            keep.append(order)
            continue
        iid = str(order.get("item_id") or "")
        action = str(order.get("action") or "").upper()
        px = float(close_map.get(iid, 0.0) or 0.0)
        if px <= 0:
            logs.append(f"{iid} 无最新真实行情，{action} 挂单作废")
            continue
        cur = load_account(ledger_path)
        if action == "BUY":
            exec_px = px * cm.buy_cost_multiplier
            cash = float(cur.get("cash", 0.0) or 0.0)
            budget = min(float(order.get("budget") or 0.0), cash)
            qty = math.floor(budget / exec_px) if exec_px > 0 else 0
            # 模拟实盘自身单标的上限（账户参数可能比自动策略权重更严）
            equity_cur = _paper_equity(cash, cur.get("positions", []), close_map)
            held_val = sum(
                float(l.get("qty", 0.0))
                * float(close_map.get(iid, l.get("last_price", l.get("entry_raw_price", 0.0))) or 0.0)
                for l in cur.get("positions", [])
                if str(l.get("item_id")) == iid
            )
            room = equity_cur * float(cur.get("max_single_position", 0.25)) - held_val
            if room > 0 and exec_px > 0:
                qty = min(qty, math.floor(room / exec_px))
            else:
                qty = 0
            cap_qty = order.get("max_qty")
            if cap_qty is not None:
                qty = min(qty, int(cap_qty))
            if qty < 1 or qty * exec_px < min_notional:
                logs.append(f"跳过买入 {iid}：可用资金/单标的额度不足（预算 ¥{float(order.get('budget') or 0):.0f}）")
                continue
            res = place_paper_order(
                item_id=iid,
                side="BUY",
                price=px,
                qty=float(qty),
                order_date=today,
                cost_model=cm,
                note=str(order.get("reason") or ""),
                signal_date=sig,
                ledger_path=ledger_path,
                prices_for_mark=close_map,
            )
            if res.get("ok"):
                executed.append(f"BUY {iid}×{qty}@{px:.2f}")
                logs.append(f"买入成交 {iid}×{qty} @ ¥{px:.2f}（信号 {sig} → 成交 {as_of_iso}）")
            else:
                logs.append(f"跳过买入 {iid}：{(res.get('order') or {}).get('reason', '风控拦截')}")
        elif action == "SELL":
            sellable = sellable_qty(cur, iid, as_of=today)
            if sellable <= 0:
                held = sum(float(l.get("qty", 0.0)) for l in cur.get("positions", []) if str(l.get("item_id")) == iid)
                logs.append(
                    f"跳过卖出 {iid}：{'无持仓' if held <= 0 else 'T+7 冷却锁定中'}"
                )
                continue
            res = place_paper_order(
                item_id=iid,
                side="SELL",
                price=px,
                qty=float(sellable),
                order_date=today,
                cost_model=cm,
                note=str(order.get("reason") or ""),
                signal_date=sig,
                exit_reason=str(order.get("exit_reason") or order.get("reason") or "AUTO_SELL"),
                ledger_path=ledger_path,
                prices_for_mark=close_map,
            )
            if res.get("ok"):
                executed.append(f"SELL {iid}×{sellable:g}@{px:.2f}")
                logs.append(f"卖出成交 {iid}×{sellable:g} @ ¥{px:.2f}（信号 {sig} → 成交 {as_of_iso}）")
            else:
                logs.append(f"跳过卖出 {iid}：{(res.get('order') or {}).get('reason', '风控拦截')}")
        else:
            logs.append(f"未知方向 {action}，挂单作废")

    pending_after_exec = keep

    # ---- 2) 导入 AI 托管当前交易日落出的新挂单（按权益比例缩放） ----
    account = load_account(ledger_path)
    paper_eq = _paper_equity(float(account.get("cash", 0.0)), account.get("positions", []), close_map)
    ap_eq = _ap_equity(ap, close_map)
    scale = (paper_eq / ap_eq) if (ap_eq > 0 and paper_eq > 0) else 0.0
    imported_now: list[dict[str, Any]] = []
    if scale > 0:
        held_iids = {str(l.get("item_id")) for l in account.get("positions", [])}
        for ob in ap.get("pending_buys") or []:
            oid = str(ob.get("order_id") or "")
            if not oid or oid in imported_set:
                continue
            if str(ob.get("signal_date") or "") != as_of_iso:
                continue
            imported_list.append(oid)
            imported_set.add(oid)
            iid = str(ob.get("item_id") or "")
            if not iid:
                continue
            budget = round(float(ob.get("budget") or 0.0) * scale, 2)
            if budget < min_notional:
                logs.append(f"忽略 AI 买入信号 {iid}：缩放后预算 ¥{budget:.2f} 低于最小下单额 ¥{min_notional:.0f}")
                continue
            if any(o.get("action") == "BUY" and o.get("item_id") == iid for o in pending_after_exec + imported_now):
                continue
            scaled_max: int | None = None
            raw_max = ob.get("max_qty")
            if raw_max is not None:
                scaled_max = int(math.floor(float(raw_max) * scale))
                if scaled_max < 1 and raw_max is not None:
                    logs.append(f"忽略 AI 买入信号 {iid}：缩放后挂单深度容量不足 1 件")
                    continue
            imported_now.append(
                {
                    "order_id": uuid.uuid4().hex[:10],
                    "source_order_id": oid,
                    "action": "BUY",
                    "item_id": iid,
                    "signal_date": as_of_iso,
                    "budget": budget,
                    "max_qty": scaled_max,
                    "ref_price": ob.get("ref_price"),
                    "p_up": ob.get("p_up"),
                    "price_tier": ob.get("price_tier"),
                    "price_tier_label": ob.get("price_tier_label"),
                    "reason": str(ob.get("reason") or ""),
                    "created_at": _now_iso(),
                }
            )
        for os_ in ap.get("pending_sells") or []:
            oid = str(os_.get("order_id") or "")
            if not oid or oid in imported_set:
                continue
            if str(os_.get("signal_date") or "") != as_of_iso:
                continue
            imported_list.append(oid)
            imported_set.add(oid)
            iid = str(os_.get("item_id") or "")
            if not iid or iid not in held_iids:
                continue
            if any(
                o.get("action") == "SELL" and o.get("item_id") == iid
                for o in pending_after_exec + imported_now
            ):
                continue
            imported_now.append(
                {
                    "order_id": uuid.uuid4().hex[:10],
                    "source_order_id": oid,
                    "action": "SELL",
                    "item_id": iid,
                    "signal_date": as_of_iso,
                    "qty_mode": "all_unlocked",
                    "ref_price": os_.get("ref_price"),
                    "reason": str(os_.get("reason") or "AUTO_SELL"),
                    "exit_reason": str(os_.get("reason") or "AUTO_SELL"),
                    "created_at": _now_iso(),
                }
            )
    else:
        logs.append("AI 托管或模拟实盘权益为 0，跳过本轮信号导入")

    all_pending = pending_after_exec + imported_now

    # ---- 3) 回写自动状态与日志 ----
    note_parts = []
    if executed:
        note_parts.append(f"成交 {len(executed)} 笔")
    if imported_now:
        note_parts.append(f"导入新信号 {len(imported_now)} 笔（待下一交易日收盘成交）")
    if not note_parts:
        note_parts.append("无新挂单")
    log_entry = {
        "at": _now_iso(),
        "date": today.isoformat(),
        "bar": as_of_iso,
        "equity": round(paper_eq, 2),
        "executed": executed,
        "imported": len(imported_now),
        "pending": len(all_pending),
        "note": "；".join(note_parts),
        "detail": logs[-12:],
    }
    account = load_account(ledger_path)
    auto = account.setdefault("auto", default_auto_state())
    auto["pending"] = all_pending
    auto["imported_ids"] = imported_list[-_IMPORT_CAP:]
    auto["last_bar"] = as_of_iso
    auto["last_run_at"] = _now_iso()
    log = list(auto.get("log") or [])
    log.append(log_entry)
    auto["log"] = log[-_LOG_CAP:]
    save_account(account, ledger_path)

    out: dict[str, Any] = {
        "ran": True,
        "bar": as_of_iso,
        "executed": executed,
        "imported": len(imported_now),
        "pending": len(all_pending),
        "log": logs[-12:],
        "note": log_entry["note"],
        "scale": round(scale, 4) if scale else 0.0,
    }
    if force:
        fresh = load_account(ledger_path)
        out["account"] = account_snapshot(fresh, close_map, grouped=grouped)
    return out
