"""真实账户只读执行对账：平台成交 CSV ↔ 账户 fills / holdings。

设计原则：
  - **只读**：不修改账户 JSON、不写成交，只输出差异报告；
  - **幂等语义**：平台 CSV 内重复行（同日同平台同标的同数量同价，或相同 order_id）
    标记为 duplicate，不重复计入 matched；
  - **可解释差异**：逐笔列出价格差、手续费差、日期差；未匹配/缺失/持仓溯源缺失分开报告；
  - **保守判定**：任何解析错误、重复、未匹配、缺失、价格/费用超差或持仓找不到对应
    买入 fill，都会让 ``ok=False``，避免「看起来对上了」的假安心。

标准 CSV 列：``date,platform,action,item_id,qty,price,fee,order_id``
（platform 取 BUFF/YOUPIN/C5；action 取 BUY/SELL；后两列可空）。
"""

from __future__ import annotations

import csv
import hashlib
import io
from datetime import date, datetime
from typing import Any

REQUIRED_COLUMNS = ("date", "platform", "action", "item_id", "qty", "price")
TEMPLATE_HEADER = "date,platform,action,item_id,qty,price,fee,order_id"


def reconcile_csv_template() -> str:
    return TEMPLATE_HEADER + "\n"


def _parse_date(text: str) -> str | None:
    raw = str(text or "").strip()[:10]
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date().isoformat()
    except ValueError:
        return None


def _date_gap(left: str, right: str) -> int:
    try:
        return abs((date.fromisoformat(str(left)[:10]) - date.fromisoformat(str(right)[:10])).days)
    except (ValueError, TypeError):
        return 999


def parse_broker_fills_csv(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """解析平台导出的成交 CSV（宽松表头大小写），返回 ``(rows, errors)``。"""
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    content = (text or "").lstrip("\ufeff").strip()
    if not content:
        return [], [{"row": 1, "error": "empty_csv"}]
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        return [], [{"row": 1, "error": "missing_header"}]
    headers = {str(h).strip().lower(): h for h in reader.fieldnames if h}
    missing = [c for c in REQUIRED_COLUMNS if c not in headers]
    if missing:
        return [], [{"row": 1, "error": f"missing_columns:{','.join(missing)}"}]

    for line_no, raw in enumerate(reader, start=2):
        def _get(col: str) -> str:
            header = headers.get(col)
            if not header:
                return ""
            return str(raw.get(header, "") or "").strip()

        try:
            dt = _parse_date(_get("date"))
            platform = _get("platform").upper()
            action = _get("action").upper()
            if action in {"B", "BUY", "买入"}:
                action = "BUY"
            elif action in {"S", "SELL", "卖出"}:
                action = "SELL"
            item_id = _get("item_id")
            qty = int(float(_get("qty") or 0))
            price = float(_get("price") or 0)
            fee = float(_get("fee") or 0)
        except (TypeError, ValueError) as exc:
            errors.append({"row": line_no, "error": f"parse_error:{exc}"})
            continue
        if dt is None or not platform or action not in {"BUY", "SELL"} or not item_id or qty <= 0 or price <= 0:
            errors.append({"row": line_no, "error": "invalid_values"})
            continue
        order_id = _get("order_id")
        key_src = (
            f"oid:{order_id}"
            if order_id
            else f"{dt}|{platform}|{action}|{item_id}|{qty}|{price:.2f}"
        )
        rows.append(
            {
                "row": line_no,
                "date": dt,
                "platform": platform,
                "action": action,
                "item_id": item_id,
                "qty": qty,
                "price": round(price, 2),
                "fee": round(fee, 2),
                "order_id": order_id,
                "note": _get("note"),
                "external_key": hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:16],
            }
        )
    return rows, errors


def _fill_brief(f: dict[str, Any]) -> dict[str, Any]:
    return {
        "date": f.get("date"),
        "action": f.get("action"),
        "platform": f.get("platform"),
        "item_id": f.get("item_id"),
        "qty": f.get("qty"),
        "price": f.get("price"),
        "fee": f.get("fee"),
        "note": f.get("note"),
    }


def _match_score(
    broker: dict[str, Any],
    account_fill: dict[str, Any],
    *,
    date_tolerance_days: int,
) -> tuple[int, float] | None:
    if broker["action"] != str(account_fill.get("action") or "").upper():
        return None
    if broker["platform"] != str(account_fill.get("platform") or "").upper():
        return None
    if broker["item_id"] != str(account_fill.get("item_id") or ""):
        return None
    try:
        if int(broker["qty"]) != int(account_fill.get("qty") or 0):
            return None
        gap = _date_gap(broker["date"], str(account_fill.get("date") or ""))
    except (TypeError, ValueError):
        return None
    if gap > date_tolerance_days:
        return None
    acc_price = float(account_fill.get("price") or 0.0)
    rel = abs(acc_price - broker["price"]) / max(abs(broker["price"]), 1e-9)
    return (gap, rel)


def reconcile_real_account(
    account: dict[str, Any],
    broker_csv: str,
    *,
    date_tolerance_days: int = 1,
    price_tolerance_pct: float = 0.01,
    fee_tolerance: float = 0.02,
) -> dict[str, Any]:
    """把平台 CSV 与账户 fills 对账，并校验每笔持仓是否有对应 BUY fill。"""
    broker, parse_errors = parse_broker_fills_csv(broker_csv)

    # 1) CSV 内部去重（同 external_key 只认第一次出现）
    first_row: dict[str, int] = {}
    unique_broker: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    for row in broker:
        key = row["external_key"]
        if key in first_row:
            duplicates.append(
                {"external_key": key, "row": row["row"], "first_row": first_row[key], "fill": _fill_brief(row)}
            )
            continue
        first_row[key] = row["row"]
        unique_broker.append(row)

    # 2) 与账户 fills 贪心匹配（日期差优先、价格差次优）
    account_fills = list(account.get("fills") or [])
    used = [False] * len(account_fills)
    matched: list[dict[str, Any]] = []
    unmatched_broker: list[dict[str, Any]] = []

    for b in unique_broker:
        best_idx: int | None = None
        best_score: tuple[int, float] | None = None
        for idx, af in enumerate(account_fills):
            if used[idx]:
                continue
            score = _match_score(b, af, date_tolerance_days=date_tolerance_days)
            if score is None:
                continue
            if best_score is None or score < best_score:
                best_score, best_idx = score, idx
        if best_idx is None:
            unmatched_broker.append(b)
            continue
        used[best_idx] = True
        af = account_fills[best_idx]
        acc_price = float(af.get("price") or 0.0)
        acc_fee = float(af.get("fee") or 0.0)
        price_diff = round(b["price"] - acc_price, 2)
        price_diff_pct = abs(price_diff) / max(acc_price, 1e-9)
        fee_diff = round(b["fee"] - acc_fee, 2)
        matched.append(
            {
                "broker": b,
                "account": _fill_brief(af),
                "date_gap_days": _date_gap(b["date"], str(af.get("date") or "")),
                "price_diff": price_diff,
                "price_diff_pct": round(price_diff_pct, 4),
                "fee_diff": fee_diff,
                "price_mismatch": price_diff_pct > float(price_tolerance_pct),
                "fee_mismatch": abs(fee_diff) > float(fee_tolerance),
            }
        )

    mismatches = [m for m in matched if m["price_mismatch"] or m["fee_mismatch"]]
    missing_in_broker = [
        {"index": idx, "fill": _fill_brief(af)} for idx, af in enumerate(account_fills) if not used[idx]
    ]

    # 3) 持仓溯源：每笔在仓是否能在账户 BUY fills 中找到对应记录
    buys = [f for f in account_fills if str(f.get("action") or "").upper() == "BUY"]
    holding_issues: list[dict[str, Any]] = []
    holdings = list(account.get("holdings") or [])
    for lot in holdings:
        iid = str(lot.get("item_id") or "")
        plat = str(lot.get("platform") or "").upper()
        qty = int(lot.get("qty") or 0)
        px = float(lot.get("buy_price") or 0.0)
        buy_date = str(lot.get("buy_date") or "")
        found = False
        for f in buys:
            try:
                if (
                    str(f.get("platform") or "").upper() == plat
                    and str(f.get("item_id") or "") == iid
                    and int(f.get("qty") or 0) == qty
                    and abs(float(f.get("price") or 0.0) - px) <= max(0.01, px * 0.005)
                    and _date_gap(str(f.get("date") or ""), buy_date) <= 1
                ):
                    found = True
                    break
            except (TypeError, ValueError):
                continue
        if not found:
            holding_issues.append(
                {
                    "lot_id": lot.get("lot_id"),
                    "item_id": iid,
                    "platform": plat,
                    "qty": qty,
                    "buy_price": px,
                    "buy_date": buy_date,
                    "issue": "no_matching_buy_fill",
                }
            )

    ok = not (
        parse_errors
        or duplicates
        or unmatched_broker
        or missing_in_broker
        or mismatches
        or holding_issues
    )
    return {
        "ok": ok,
        "summary": {
            "broker_rows": len(broker),
            "unique_broker_rows": len(unique_broker),
            "account_fills": len(account_fills),
            "matched": len(matched),
            "price_or_fee_mismatches": len(mismatches),
            "unmatched_broker": len(unmatched_broker),
            "missing_in_broker": len(missing_in_broker),
            "duplicates": len(duplicates),
            "holdings_checked": len(holdings),
            "holding_issues": len(holding_issues),
            "parse_errors": len(parse_errors),
        },
        "matched": matched,
        "mismatches": mismatches,
        "unmatched_broker": unmatched_broker,
        "missing_in_broker": missing_in_broker,
        "duplicates": duplicates,
        "holding_issues": holding_issues,
        "parse_errors": parse_errors,
    }
