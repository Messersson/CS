"""真实账户成交回写：把平台成交 CSV 幂等导入账户（fills / holdings / balances / realized_pnl）。

与 ``execution_reconcile``（只读对账）互补：
  - **预览模式（``apply=False``，默认）**：不改账户，只输出将新增的成交、能匹配到已有手工记录的成交、
    已导入过的成交、CSV 重复行、解析错误，以及每笔新成交对现金余额 / 持仓批次 / 已实现盈亏 /
    手续费的影响预览；
  - **应用模式（``apply=True``）**：先在一份账户副本上重放全部新成交并校验（平台是否支持、
    卖出持仓是否足够、现金余额是否为负等）；全部通过后一次性原子写回账户 JSON，随后写入
    训练日志（与手工确认成交同口径，卖出带 ``label_win`` / ``net_return``）；任一阻断问题则不写入；
  - **幂等**：每笔平台成交带 ``external_key``（优先 ``order_id``，否则
    ``日期|平台|动作|标的|数量|价格`` 的 SHA1 前缀）。写入的 fills 带 ``external_key`` 与
    ``source="broker_import"``；同一 CSV 重复导入直接跳过。对历史上已经手工入账但没有
    ``external_key`` 的等价成交（动作/平台/标的/数量一致、日期差 ≤1 天、价格差 ≤1%），
    只补写 ``external_key`` 关联，不重复建仓、不重复计盈亏。
"""

from __future__ import annotations

import copy
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .execution_reconcile import _fill_brief, parse_broker_fills_csv
from .real_desk import (
    PLATFORMS,
    REAL_ACCOUNTS_FILE,
    _price_tier,
    _record_equity_point,
    _record_journal_safely,
    load_real_accounts,
    save_real_accounts,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _date_gap_days(left: str, right: str) -> int:
    try:
        return abs((date.fromisoformat(str(left)[:10]) - date.fromisoformat(str(right)[:10])).days)
    except (TypeError, ValueError):
        return 999


def _find_existing_match(
    row: dict[str, Any],
    fills: list[dict[str, Any]],
    used: set[int],
    *,
    date_tolerance_days: int,
    price_tolerance_pct: float,
) -> int | None:
    """在账户已有 fills 中找语义等价、尚未关联平台单号的记录。"""
    best: tuple[tuple[int, float], int] | None = None
    for idx, f in enumerate(fills):
        if idx in used:
            continue
        if f.get("external_key"):
            continue
        if str(f.get("action") or "").upper() != row["action"]:
            continue
        if str(f.get("platform") or "").upper() != row["platform"]:
            continue
        if str(f.get("item_id") or "") != row["item_id"]:
            continue
        try:
            if int(f.get("qty") or 0) != int(row["qty"]):
                continue
        except (TypeError, ValueError):
            continue
        gap = _date_gap_days(row["date"], str(f.get("date") or ""))
        if gap > int(date_tolerance_days):
            continue
        acc_px = float(f.get("price") or 0.0)
        rel = abs(acc_px - row["price"]) / max(abs(row["price"]), 1e-9)
        if rel > float(price_tolerance_pct):
            continue
        score = (gap, rel)
        if best is None or score < best[0]:
            best = (score, idx)
    return best[1] if best is not None else None


def _allocate_lots(
    lots: list[dict[str, Any]],
    item_id: str,
    qty: int,
    platform: str,
) -> tuple[list[tuple[int, int]], int]:
    """FIFO 分配卖出数量：先同平台按买入日先后，不够再跨平台。返回 ([(lot_index, take)], remaining)。"""
    candidates = [
        i
        for i, lot in enumerate(lots)
        if str(lot.get("item_id") or "") == item_id and int(lot.get("qty") or 0) > 0
    ]
    candidates.sort(
        key=lambda i: (
            0 if str(lots[i].get("platform") or "").upper() == platform else 1,
            str(lots[i].get("buy_date") or ""),
            str(lots[i].get("lot_id") or ""),
        )
    )
    remaining = int(qty)
    alloc: list[tuple[int, int]] = []
    for i in candidates:
        if remaining <= 0:
            break
        take = min(int(lots[i]["qty"]), remaining)
        alloc.append((i, take))
        remaining -= take
    return alloc, remaining


def _journal_for_row(
    row: dict[str, Any],
    *,
    lot_id: str | None,
    entry_date: str | None,
    entry_raw_price: float | None,
    exec_price: float,
    notional: float,
    fee: float,
    pnl: float,
    net_return: float,
    hold_days: int | None,
    entry_prob: float | None,
    action: str,
) -> dict[str, Any]:
    today_s = row["date"]
    base: dict[str, Any] = {
        "account_mode": "real_desk_live",
        "engine": "blend",
        "platform": str(row["platform"]).lower(),
        "trade_lock_days": 7,
        "action": action,
        "lot_id": lot_id,
        "item_id": row["item_id"],
        "signal_date": entry_date or today_s,
        "exec_date": today_s,
        "exec_price_basis": "broker_csv_import",
        "raw_market_price": row["price"],
        "exec_price": exec_price,
        "qty": int(row["qty"]),
        "notional": round(notional, 2),
        "trade_fee": round(fee, 2),
        "slippage_fee": 0.0,
        "p_up": entry_prob,
        "buy_reason": row.get("note") or "平台成交 CSV 导入",
    }
    if action == "BUY":
        base["unlock_date"] = (date.fromisoformat(today_s) + timedelta(days=7)).isoformat()
        base["buy_analysis"] = {}
        base["features"] = []
    else:
        base.update(
            {
                "entry_date": entry_date,
                "entry_raw_price": entry_raw_price,
                "hold_days": hold_days if hold_days is not None else 0,
                "exit_reason": "BROKER_IMPORT_SELL",
                "gross_return": round((float(row["price"]) / max(float(entry_raw_price or 0.0), 1e-6)) - 1.0, 4)
                if entry_raw_price
                else 0.0,
                "net_pnl": round(pnl, 2),
                "net_return": round(net_return, 4),
                "label_win": 1 if pnl > 0 else 0,
                "entry_analysis": {},
                "entry_features": [],
            }
        )
    return base


def _import_plan(
    acc: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    update_balances: bool,
    allow_negative_balance: bool,
    date_tolerance_days: int,
    price_tolerance_pct: float,
    fee_tolerance: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """在 ``acc``（应为副本）上重放成交并返回 (plan_report, journal_entries)。"""
    balances = acc.setdefault("balances", {"BUFF": 0.0, "YOUPIN": 0.0, "C5": 0.0})
    for k in ("BUFF", "YOUPIN", "C5"):
        balances.setdefault(k, float(0.0))
    lots: list[dict[str, Any]] = acc.setdefault("holdings", [])
    fills: list[dict[str, Any]] = acc.setdefault("fills", [])
    holdings_before = len(lots)
    balances_before = {k: round(float(balances.get(k, 0.0)), 2) for k in ("BUFF", "YOUPIN", "C5")}
    realized_before = float(acc.get("realized_pnl", 0.0) or 0.0)
    fees_before = float(acc.get("total_fees_paid", 0.0) or 0.0)

    used_fill_idx: set[int] = set()
    new_fills: list[dict[str, Any]] = []
    matched_existing: list[dict[str, Any]] = []
    already_imported: list[dict[str, Any]] = []
    journal_entries: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    cash_delta_total = 0.0

    # 按时间正序重放，同日买入优先于卖出，防止平台倒序导出 CSV 时误报持仓不足
    ordered_rows = sorted(
        rows,
        key=lambda r: (str(r.get("date") or ""), 0 if str(r.get("action") or "").upper() == "BUY" else 1, int(r.get("row") or 0)),
    )
    for row in ordered_rows:
        key = row["external_key"]
        # 1) 已导入过（同一 external_key 已在账户 fills 中）
        dup_fill = next((f for f in fills if str(f.get("external_key") or "") == key), None)
        if dup_fill is not None:
            already_imported.append(
                {"external_key": key, "date": row["date"], "action": row["action"], "item_id": row["item_id"],
                 "account_fill": _fill_brief(dup_fill)}
            )
            continue
        # 2) 能匹配到已有手工入账记录 → 仅补写 external_key 关联
        match_idx = _find_existing_match(
            row,
            fills,
            used_fill_idx,
            date_tolerance_days=date_tolerance_days,
            price_tolerance_pct=price_tolerance_pct,
        )
        if match_idx is not None:
            used_fill_idx.add(match_idx)
            af = fills[match_idx]
            fee_diff = round(row["fee"] - float(af.get("fee") or 0.0), 2)
            if abs(fee_diff) > float(fee_tolerance):
                warnings.append(
                    {"row": row["row"], "code": "fee_diff_on_matched", "detail": f"平台手续费与账户记录相差 ¥{fee_diff:.2f}", "external_key": key}
                )
            matched_existing.append(
                {
                    "external_key": key,
                    "row": row["row"],
                    "fill": _fill_brief(row),
                    "account_fill": _fill_brief(af),
                    "date_gap_days": _date_gap_days(row["date"], str(af.get("date") or "")),
                    "fee_diff": fee_diff,
                    "action_taken": "link_external_key_only",
                }
            )
            # 写入关联（apply 时随副本保存；预览时仅影响副本）
            af["external_key"] = key
            if row.get("order_id"):
                af["broker_order_id"] = row["order_id"]
            af["broker_matched_at"] = _now_iso()
            continue

        # 3) 新成交：重放
        plat = row["platform"]
        if plat not in PLATFORMS:
            issues.append(
                {"row": row["row"], "code": "unsupported_platform", "detail": f"平台 {plat} 不在真实账户支持列表（BUFF/YOUPIN/C5）"}
            )
            continue
        action = row["action"]
        qty = int(row["qty"])
        px = float(row["price"])
        gross = round(px * qty, 2)
        user_fee = float(row.get("fee") or 0.0)
        bal = float(balances.get(plat, 0.0))
        plan_row: dict[str, Any] = {
            "row": row["row"],
            "external_key": key,
            "order_id": row.get("order_id") or None,
            "date": row["date"],
            "platform": plat,
            "action": action,
            "item_id": row["item_id"],
            "qty": qty,
            "price": px,
            "gross": gross,
            "balance_before": round(bal, 2),
        }

        if action == "BUY":
            fee = round(user_fee, 2)
            total_out = round(gross + fee, 2)
            new_bal = round(bal - total_out, 2) if update_balances else bal
            if update_balances and not allow_negative_balance and new_bal < -1e-6:
                issues.append(
                    {
                        "row": row["row"],
                        "code": "insufficient_balance",
                        "detail": f"{plat} 余额 ¥{bal:.2f} 不足以支付买入 ¥{total_out:.2f}（可先校准余额或允许 allow_negative_balance）",
                    }
                )
                continue
            if update_balances:
                balances[plat] = new_bal
                cash_delta = -total_out
            else:
                acc["total_deposited"] = round(float(acc.get("total_deposited", 0.0)) + gross, 2)
                cash_delta = 0.0
            acc["total_fees_paid"] = round(float(acc.get("total_fees_paid", fees_before)) + fee, 2)
            tk, tlbl = _price_tier(px)
            lot_id = uuid.uuid4().hex[:8]
            lot = {
                "lot_id": lot_id,
                "platform": plat,
                "item_id": row["item_id"],
                "qty": qty,
                "buy_price": px,
                "cost_basis": gross,
                "buy_date": row["date"],
                "unlock_date": (date.fromisoformat(row["date"]) + timedelta(days=7)).isoformat(),
                "price_tier": tk,
                "price_tier_label": tlbl,
                "entry_prob": None,
                "entry_analysis": {},
                "entry_features": [],
                "note": (row.get("note") or "平台成交 CSV 导入")[:120],
                "created_at": _now_iso(),
                "source": "broker_import",
                "external_key": key,
            }
            lots.append(lot)
            fill = {
                "date": row["date"],
                "action": "BUY",
                "platform": plat,
                "item_id": row["item_id"],
                "qty": qty,
                "price": px,
                "fee": fee,
                "pnl": 0.0,
                "note": (row.get("note") or "平台成交 CSV 导入")[:120],
                "source": "broker_import",
                "external_key": key,
                "order_id": row.get("order_id") or None,
                "imported_at": _now_iso(),
            }
            fills.append(fill)
            cash_delta_total += cash_delta
            journal_entries.append(
                _journal_for_row(
                    row,
                    lot_id=lot_id,
                    entry_date=None,
                    entry_raw_price=None,
                    exec_price=px,
                    notional=gross,
                    fee=fee,
                    pnl=0.0,
                    net_return=0.0,
                    hold_days=None,
                    entry_prob=None,
                    action="BUY",
                )
            )
            plan_row.update(
                {
                    "fee": fee,
                    "fee_source": "csv" if user_fee > 0 else "none",
                    "cash_delta": round(cash_delta, 2),
                    "balance_after": round(balances.get(plat, bal), 2),
                    "holding_effect": f"新增持仓批次 {lot_id}：{qty} 件 @ ¥{px:.2f}，解锁日 {lot['unlock_date']}",
                    "lot_id": lot_id,
                    "pnl": 0.0,
                    "realized_pnl_delta": 0.0,
                    "warnings": [],
                }
            )
            new_fills.append(plan_row)
            continue

        # SELL
        alloc, remaining = _allocate_lots(lots, row["item_id"], qty, plat)
        if remaining > 0:
            issues.append(
                {
                    "row": row["row"],
                    "code": "insufficient_holding",
                    "detail": f"{row['item_id']} 可卖持仓不足：需要 {qty} 件，实际可分配 {qty - remaining} 件",
                }
            )
            continue
        fee_source = "csv"
        fee = round(user_fee, 2)
        if fee <= 0:
            fee = round(gross * float(PLATFORMS[plat].get("sell_fee", 0.0)), 2)
            fee_source = "platform_default_rate"
        proceeds = round(gross - fee, 2)
        cost_part = 0.0
        affected_lot_ids: list[str] = []
        entry_dates: list[str] = []
        entry_prices: list[tuple[float, int]] = []
        earliest_unlock: str | None = None
        early_sell = False
        cross_platform = False
        for idx, take in alloc:
            lot = lots[idx]
            lot_px = float(lot.get("buy_price") or 0.0)
            cost_part += lot_px * take
            entry_prices.append((lot_px, take))
            entry_dates.append(str(lot.get("buy_date") or ""))
            affected_lot_ids.append(str(lot.get("lot_id") or ""))
            if str(lot.get("platform") or "").upper() != plat:
                cross_platform = True
            unlock = str(lot.get("unlock_date") or "")
            if unlock and row["date"] < unlock[:10]:
                early_sell = True
            if earliest_unlock is None or (unlock and unlock < earliest_unlock):
                earliest_unlock = unlock
            lot["qty"] = int(lot.get("qty") or 0) - take
            lot["cost_basis"] = round(lot_px * int(lot["qty"]), 2)
        lots[:] = [l for l in lots if int(l.get("qty") or 0) > 0]
        pnl = round(proceeds - cost_part, 2)
        net_return = round(pnl / max(cost_part, 1e-6), 4)
        if update_balances:
            balances[plat] = round(bal + proceeds, 2)
            cash_delta = proceeds
        else:
            cash_delta = 0.0
        acc["total_fees_paid"] = round(float(acc.get("total_fees_paid", 0.0)) + fee, 2)
        acc["realized_pnl"] = round(float(acc.get("realized_pnl", 0.0)) + pnl, 2)
        fill = {
            "date": row["date"],
            "action": "SELL",
            "platform": plat,
            "item_id": row["item_id"],
            "qty": qty,
            "price": px,
            "fee": fee,
            "pnl": pnl,
            "note": (row.get("note") or "平台成交 CSV 导入")[:120],
            "source": "broker_import",
            "external_key": key,
            "order_id": row.get("order_id") or None,
            "imported_at": _now_iso(),
        }
        fills.append(fill)
        cash_delta_total += cash_delta
        row_warnings: list[dict[str, Any]] = []
        if early_sell:
            row_warnings.append({"row": row["row"], "code": "t7_early_sell", "detail": f"卖出日 {row['date']} 早于最早解锁日 {earliest_unlock}，请确认平台记录"})
            warnings.append(row_warnings[-1])
        if cross_platform:
            row_warnings.append({"row": row["row"], "code": "cross_platform_sell", "detail": "卖出平台与部分买入批次平台不同，按 FIFO 跨平台匹配成本"})
            warnings.append(row_warnings[-1])
        # 成本加权买入日均价（供日志使用）
        total_qty_alloc = sum(t for _, t in entry_prices)
        avg_entry = round(sum(px0 * t for px0, t in entry_prices) / max(total_qty_alloc, 1), 2)
        earliest_entry = min(entry_dates) if entry_dates else row["date"]
        hold_days = _date_gap_days(row["date"], earliest_entry)
        journal_entries.append(
            _journal_for_row(
                row,
                lot_id=affected_lot_ids[0] if affected_lot_ids else None,
                entry_date=earliest_entry,
                entry_raw_price=avg_entry,
                exec_price=round(proceeds / max(qty, 1), 2),
                notional=proceeds,
                fee=fee,
                pnl=pnl,
                net_return=net_return,
                hold_days=hold_days,
                entry_prob=None,
                action="SELL",
            )
        )
        plan_row.update(
            {
                "fee": fee,
                "fee_source": fee_source,
                "cash_delta": round(cash_delta, 2),
                "balance_after": round(balances.get(plat, bal), 2),
                "holding_effect": f"按 FIFO 扣减持仓批次 {','.join(affected_lot_ids)}（成本 ¥{cost_part:.2f}）",
                "lot_id": affected_lot_ids[0] if affected_lot_ids else None,
                "pnl": pnl,
                "net_return": net_return,
                "realized_pnl_delta": pnl,
                "warnings": row_warnings,
            }
        )
        new_fills.append(plan_row)

    if new_fills or matched_existing:
        try:
            _record_equity_point(acc)
        except Exception:
            pass

    holdings_after = len(lots)
    summary = {
        "rows_parsed": len(rows),
        "new_fills": len(new_fills),
        "new_buys": sum(1 for f in new_fills if f["action"] == "BUY"),
        "new_sells": sum(1 for f in new_fills if f["action"] == "SELL"),
        "matched_existing": len(matched_existing),
        "already_imported": len(already_imported),
        "issues": len(issues),
        "warnings": len(warnings),
        "cash_delta": round(cash_delta_total, 2),
        "realized_pnl_delta": round(float(acc.get("realized_pnl", 0.0)) - realized_before, 2),
        "fees_delta": round(float(acc.get("total_fees_paid", 0.0)) - fees_before, 2),
        "holdings_before": holdings_before,
        "holdings_after": holdings_after,
        "balances_before": balances_before,
        "balances_after": {k: round(float(balances.get(k, 0.0)), 2) for k in ("BUFF", "YOUPIN", "C5")},
        "update_balances": bool(update_balances),
    }
    report = {
        "ok": not issues,
        "summary": summary,
        "new_fills": new_fills,
        "matched_existing": matched_existing,
        "already_imported": already_imported,
        "issues": issues,
        "warnings": warnings,
    }
    return report, journal_entries


def import_broker_fills(
    csv_text: str,
    *,
    apply: bool = False,
    path: Path = REAL_ACCOUNTS_FILE,
    update_balances: bool = True,
    allow_negative_balance: bool = False,
    allow_duplicates: bool = False,
    journal_path: Path | None = None,
    date_tolerance_days: int = 1,
    price_tolerance_pct: float = 0.01,
    fee_tolerance: float = 0.02,
) -> dict[str, Any]:
    """幂等导入平台成交 CSV：默认仅预览，``apply=True`` 才真正写账户。

    返回结构：``ok / applied / summary / new_fills / matched_existing / already_imported /
    duplicates / parse_errors / issues / warnings``。
    """
    rows, parse_errors = parse_broker_fills_csv(csv_text)
    # CSV 内部重复行
    first_row: dict[str, int] = {}
    unique_rows: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    for row in rows:
        key = row["external_key"]
        if key in first_row:
            duplicates.append(
                {"external_key": key, "row": row["row"], "first_row": first_row[key], "fill": _fill_brief(row)}
            )
            continue
        first_row[key] = row["row"]
        unique_rows.append(row)

    acc = load_real_accounts(path)
    work = copy.deepcopy(acc)
    plan, journal_entries = _import_plan(
        work,
        unique_rows,
        update_balances=update_balances,
        allow_negative_balance=allow_negative_balance,
        date_tolerance_days=date_tolerance_days,
        price_tolerance_pct=price_tolerance_pct,
        fee_tolerance=fee_tolerance,
    )
    blocking = bool(parse_errors) or (bool(duplicates) and not allow_duplicates) or bool(plan["issues"])
    plan["parse_errors"] = parse_errors
    plan["duplicates"] = duplicates
    plan["ok"] = not blocking
    plan["applied"] = False
    plan["journal_entries"] = len(journal_entries)

    if not apply:
        plan["summary"]["blocking_reasons"] = (
            (["parse_errors"] if parse_errors else [])
            + (["duplicates_in_csv"] if duplicates and not allow_duplicates else [])
            + (["issues"] if plan["issues"] else [])
        )
        return plan

    if blocking:
        plan["summary"]["blocking_reasons"] = (
            (["parse_errors"] if parse_errors else [])
            + (["duplicates_in_csv"] if duplicates and not allow_duplicates else [])
            + (["issues"] if plan["issues"] else [])
        )
        plan["error"] = "存在阻断问题，账户未做任何修改（请查看 parse_errors / duplicates / issues）"
        return plan

    # 提交：原子写回 + 训练日志
    save_real_accounts(work, path)
    if journal_entries:
        try:
            _record_journal_safely(journal_entries, path == REAL_ACCOUNTS_FILE, journal_path=journal_path)
        except Exception:
            pass
    plan["applied"] = True
    plan["summary"]["blocking_reasons"] = []
    return plan
