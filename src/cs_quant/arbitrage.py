"""跨平台套利路线与 T+7 保本跌幅引擎（参考 SkinPan 的展示/计算方法论）。

与 SkinPan 相同的三条原则：
  1. **逐件计算**：每件饰品、每条「买入平台 → 卖出平台」路线单独算，不用平台均值；
  2. **扣费后利润**：利润扣卖出平台交易手续费；提现费单独给出「场内滚存」与「提现到手」
     两个口径；买入手续费默认 0，可用 ``fees`` 覆盖；
  3. **如实标注时效与风险**：每条路线带报价更新时间；输出「保本卖价 / 保本跌幅」（T+7 保护期内
     卖出价最多能跌多少不亏），并用该饰品真实日线统计「过去 N 个交易日买入后 T+7 内最低价
     相对买入价的最大跌幅」超过保本跌幅的天数占比，直接回答「这个价差扛不扛得过 T+7」。

不包含（不要当成无风险套利）：T+7 期间的价格漂移预测、挂单排队成交概率、平台充值/提现门槛、
汇兑成本、封号/交易限制风险。输出仅供研究，不构成投资建议。
"""

from __future__ import annotations

from datetime import datetime, timezone
from math import log10
from statistics import mean
from typing import Any

from .platform_compare import PLATFORM_FEE_SCHEDULE

#: 流动性分级阈值（0~100 综合分）。
LIQUIDITY_GRADE_HIGH = 60.0
LIQUIDITY_GRADE_MID = 35.0

#: 历史 T+7 跌破保本线比例的判定阈值（用于风险结论）。
BREACH_SAFE_RATIO = 0.10
BREACH_WARN_RATIO = 0.30

HONEST_NOTE = (
    "逐件按当前最低在售价静态试算：利润已扣卖出平台交易手续费，买入费默认 0；"
    "未计 T+7 期间价格波动、挂单成交概率、充提门槛与汇兑成本。"
    "「保本跌幅」是卖出价在保护期内可下跌而不亏损的幅度，历史跌破比例见 t7_risk；不构成投资建议。"
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if q <= 0:
        return sorted_values[0]
    if q >= 1:
        return sorted_values[-1]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    w = pos - lo
    return sorted_values[lo] * (1.0 - w) + sorted_values[hi] * w


def _fee_book(fees: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """复制默认平台费率表，并允许调用方按平台覆盖（对应 SkinPan 计算器的可改费率）。"""
    book: dict[str, dict[str, Any]] = {}
    for plat, meta in PLATFORM_FEE_SCHEDULE.items():
        book[plat] = {
            "platform": plat,
            "label": str(meta["label"]),
            "key": str(meta["key"]),
            "buy_fee": float(meta["buy_fee"]),
            "sell_fee": float(meta["sell_fee"]),
            "withdraw_fee": float(meta["withdraw_fee"]),
            "cashable": bool(meta["cashable"]),
            "note": str(meta.get("note") or ""),
        }
    for plat, override in (fees or {}).items():
        code = str(plat or "").strip().upper()
        if code not in book or not isinstance(override, dict):
            continue
        for field in ("buy_fee", "sell_fee", "withdraw_fee"):
            if field in override and override[field] is not None:
                try:
                    book[code][field] = _clamp(float(override[field]), 0.0, 1.0)
                except (TypeError, ValueError):
                    continue
        if "cashable" in override:
            book[code]["cashable"] = bool(override["cashable"])
    return book


def protection_risk(
    records: list[Any] | None,
    breakeven_drawdown: float,
    *,
    lock_days: int = 7,
    lookback_days: int = 90,
) -> dict[str, Any]:
    """交易保护期（T+N）价格风险的历史回看。

    对过去 ``lookback_days`` 个「可买入日」逐个统计：
    ``drop_t = max(0, 1 - min(close[t+1 .. t+lock_days]) / close[t])``
    即假设在 t 日收盘买入，T+N 锁定期内最低价相对买入价的最大跌幅。
    再把 ``drop_t > breakeven_drawdown`` 的交易日视为「跌破保本线」。

    这比「区间最大回撤」更贴近实盘问题：锁定期内不能卖，只看锁定窗口内最低价；
    而未必需要突破保本线才叫风险——跌破就意味着这笔价差由盈转亏。
    """
    ordered = sorted(records or [], key=lambda r: r.date)
    prices = [float(getattr(r, "price", 0.0) or 0.0) for r in ordered]
    prices = [p for p in prices if p > 0]
    lock = max(1, int(lock_days))
    lookback = max(10, int(lookback_days))
    n = len(prices)
    if n < lock + 5:
        return {
            "available": False,
            "reason": "历史日线不足，无法评估 T+7 价格风险",
            "lock_days": lock,
            "samples": 0,
            "breakeven_drawdown": round(max(0.0, breakeven_drawdown), 4),
        }
    last_t = n - 1 - lock
    first_t = max(0, last_t - lookback + 1)
    drops: list[float] = []
    for t in range(first_t, last_t + 1):
        entry = prices[t]
        if entry <= 0:
            continue
        low = min(prices[t + 1 : t + lock + 1])
        drops.append(max(0.0, 1.0 - low / entry))
    if not drops:
        return {
            "available": False,
            "reason": "没有完整的 T+7 窗口样本",
            "lock_days": lock,
            "samples": 0,
            "breakeven_drawdown": round(max(0.0, breakeven_drawdown), 4),
        }
    ordered_drops = sorted(drops)
    samples = len(ordered_drops)
    breach_days = sum(1 for d in ordered_drops if d > breakeven_drawdown + 1e-12)
    breach_ratio = breach_days / samples
    max_drop = ordered_drops[-1]
    if breach_days == 0:
        verdict = "安全"
    elif breach_ratio <= BREACH_SAFE_RATIO:
        verdict = "偏低"
    elif breach_ratio <= BREACH_WARN_RATIO:
        verdict = "警戒"
    else:
        verdict = "高危"
    return {
        "available": True,
        "lock_days": lock,
        "lookback_days": lookback,
        "samples": samples,
        "breakeven_drawdown": round(max(0.0, breakeven_drawdown), 4),
        "max_drop": round(max_drop, 4),
        "p90_drop": round(_quantile(ordered_drops, 0.90), 4),
        "median_drop": round(_quantile(ordered_drops, 0.50), 4),
        "breach_days": breach_days,
        "breach_ratio": round(breach_ratio, 4),
        "verdict": verdict,
    }


def liquidity_grade(
    records: list[Any] | None,
    *,
    buy_sell_count: int,
    sell_sell_count: int,
    bid_count_total: int,
) -> dict[str, Any]:
    """高/中/低流动性分级（0~100）：挂单深度 45 + 双边求购 20 + 近 7 日活跃度 35。"""
    depths = [max(0, int(buy_sell_count)), max(0, int(sell_sell_count))]
    depth = min(depths)
    bids = max(0, int(bid_count_total))
    recent = sorted(records or [], key=lambda r: r.date)[-7:]
    activity_vals: list[float] = []
    for r in recent:
        ah = getattr(r, "active_hours", None)
        if ah is not None:
            activity_vals.append(float(ah))
        else:
            v = getattr(r, "volume", None)
            if v is not None:
                activity_vals.append(float(v))
    if activity_vals:
        avg_active = _clamp(mean(activity_vals), 0.0, 24.0)
        activity_known = True
    else:
        avg_active = 6.0  # 无小时线历史时给中性偏低假设，并在说明中标注
        activity_known = False

    depth_score = 45.0 * _clamp(log10(1.0 + depth) / log10(501.0), 0.0, 1.0)
    bid_score = 20.0 * _clamp(log10(1.0 + bids) / log10(201.0), 0.0, 1.0)
    activity_score = 35.0 * _clamp(avg_active / 12.0, 0.0, 1.0)
    score = round(depth_score + bid_score + activity_score, 1)
    if score >= LIQUIDITY_GRADE_HIGH:
        grade = "高"
    elif score >= LIQUIDITY_GRADE_MID:
        grade = "中"
    else:
        grade = "低"
    reasons = [
        f"买入/卖出平台挂单数 {buy_sell_count}/{sell_sell_count}（取较小值 {depth}）",
        f"双边求购单合计 {bids}",
        (
            f"近 7 日日均活跃 {avg_active:.1f} 小时"
            if activity_known
            else "缺少小时线活跃数据（按中性值估算）"
        ),
    ]
    return {
        "score": score,
        "grade": grade,
        "depth": depth,
        "bid_count_total": bids,
        "avg_active_hours": round(avg_active, 2),
        "activity_known": activity_known,
        "reasons": reasons,
    }


def _quote_ts_age_minutes(ts: int, now_ts: float) -> float | None:
    if not ts or ts <= 0:
        return None
    return round(max(0.0, (now_ts - float(ts)) / 60.0), 1)


def _iso_from_ts(ts: int) -> str:
    if not ts or ts <= 0:
        return ""
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat()


def build_item_arbitrage(
    item_id: str,
    raw_quotes: list[dict[str, Any]],
    *,
    records: list[Any] | None = None,
    fees: dict[str, dict[str, Any]] | None = None,
    lock_days: int = 7,
    lookback_days: int = 90,
    include_steam: bool = False,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """单件饰品的跨平台套利路线（逐条买入平台→卖出平台，扣费后利润为正才进入 routes）。"""
    book = _fee_book(fees)
    now = float(now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp())
    platforms: list[dict[str, Any]] = []
    for q in raw_quotes or []:
        code = str(q.get("platform") or "").strip().upper()
        meta = book.get(code)
        if not meta:
            continue
        try:
            sell_px = float(q.get("sell_price") or 0.0)
            sell_cnt = int(q.get("sell_count") or 0)
            bid_px = float(q.get("bidding_price") or 0.0)
            bid_cnt = int(q.get("bidding_count") or 0)
            ts = int(q.get("update_time") or 0)
        except (TypeError, ValueError):
            continue
        if sell_px <= 0 or sell_cnt <= 0:
            continue
        listed_net = sell_px * (1.0 - meta["sell_fee"])
        platforms.append(
            {
                "platform": code,
                "label": meta["label"],
                "cashable": meta["cashable"],
                "sell_price": round(sell_px, 2),
                "sell_count": sell_cnt,
                "bidding_price": round(bid_px, 2),
                "bidding_count": bid_cnt,
                "buy_fee_rate": meta["buy_fee"],
                "sell_fee_rate": meta["sell_fee"],
                "withdraw_fee_rate": meta["withdraw_fee"],
                "listed_net_per_unit": round(listed_net, 2),
                "cash_out_net_per_unit": round(listed_net * (1.0 - meta["withdraw_fee"]), 2),
                "instant_sell_net_per_unit": round(bid_px * (1.0 - meta["sell_fee"]), 2) if bid_px > 0 else None,
                "update_time": ts,
                "updated_at": _iso_from_ts(ts),
                "quote_age_minutes": _quote_ts_age_minutes(ts, now),
            }
        )
    platforms.sort(key=lambda p: (not p["cashable"], p["sell_price"]))

    if not platforms:
        return {
            "item_id": item_id,
            "available": False,
            "checked_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "platform_count": 0,
            "platforms": [],
            "positive_route_count": 0,
            "best_route": None,
            "routes": [],
            "message": "暂无有效多平台在售报价",
            "note": HONEST_NOTE,
        }

    eligible = [p for p in platforms if p["cashable"] or (include_steam and p["platform"] == "STEAM")]
    risk_cache: dict[float, dict[str, Any]] = {}
    all_routes: list[dict[str, Any]] = []
    for b in eligible:
        buy_px = float(b["sell_price"])
        buy_cost = buy_px * (1.0 + float(b["buy_fee_rate"]))
        for s in eligible:
            if s["platform"] == b["platform"]:
                continue
            sp = float(s["sell_price"])
            sell_keep = 1.0 - float(s["sell_fee_rate"])
            if sell_keep <= 1e-9 or sp <= 0:
                continue
            listed_net = sp * sell_keep
            profit = listed_net - buy_cost
            roi = profit / buy_cost if buy_cost > 0 else 0.0
            cash_out_net = listed_net * (1.0 - float(s["withdraw_fee_rate"]))
            cash_out_profit = cash_out_net - buy_cost
            cash_out_roi = cash_out_profit / buy_cost if buy_cost > 0 else 0.0
            breakeven_px = buy_cost / sell_keep
            breakeven_drop = max(0.0, 1.0 - breakeven_px / sp)
            instant_profit = None
            instant_roi = None
            if s.get("bidding_price") and float(s["bidding_price"]) > 0:
                instant_net = float(s["bidding_price"]) * sell_keep
                instant_profit = round(instant_net - buy_cost, 2)
                instant_roi = round((instant_net - buy_cost) / buy_cost, 4) if buy_cost > 0 else 0.0
            if records:
                key = round(breakeven_drop, 6)
                if key not in risk_cache:
                    risk_cache[key] = protection_risk(
                        records, breakeven_drop, lock_days=lock_days, lookback_days=lookback_days
                    )
                risk = risk_cache[key]
            else:
                risk = None
            liq = liquidity_grade(
                records,
                buy_sell_count=int(b["sell_count"]),
                sell_sell_count=int(s["sell_count"]),
                bid_count_total=int(b["bidding_count"]) + int(s["bidding_count"]),
            )
            ages = [a for a in (b.get("quote_age_minutes"), s.get("quote_age_minutes")) if a is not None]
            all_routes.append(
                {
                    "item_id": item_id,
                    "buy_platform": b["platform"],
                    "buy_label": b["label"],
                    "buy_price": round(buy_px, 2),
                    "buy_sell_count": int(b["sell_count"]),
                    "buy_bid_count": int(b["bidding_count"]),
                    "sell_platform": s["platform"],
                    "sell_label": s["label"],
                    "sell_price": round(sp, 2),
                    "sell_sell_count": int(s["sell_count"]),
                    "sell_bid_price": round(float(s["bidding_price"]), 2),
                    "sell_bid_count": int(s["bidding_count"]),
                    "buy_fee_rate": round(float(b["buy_fee_rate"]), 4),
                    "sell_fee_rate": round(float(s["sell_fee_rate"]), 4),
                    "withdraw_fee_rate": round(float(s["withdraw_fee_rate"]), 4),
                    "profit": round(profit, 2),
                    "roi": round(roi, 4),
                    "cash_out_profit": round(cash_out_profit, 2),
                    "cash_out_roi": round(cash_out_roi, 4),
                    "breakeven_sell_price": round(breakeven_px, 2),
                    "breakeven_drop": round(breakeven_drop, 4),
                    "instant_profit": instant_profit,
                    "instant_roi": instant_roi,
                    "liquidity": liq,
                    "liquidity_grade": liq["grade"],
                    "t7_risk": risk,
                    "quote_age_minutes": max(ages) if ages else None,
                    "stale": bool(ages and max(ages) > 30.0),
                    "updated_at": _iso_from_ts(
                        min(int(x) for x in (b["update_time"], s["update_time"]) if x)
                    )
                    if (b["update_time"] or s["update_time"])
                    else "",
                }
            )

    all_routes.sort(key=lambda r: (r["profit"], r["roi"]), reverse=True)
    positive = [r for r in all_routes if r["profit"] > 0]
    best_any = all_routes[0] if all_routes else None
    return {
        "item_id": item_id,
        "available": True,
        "checked_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        "platform_count": len(platforms),
        "platforms": platforms,
        "positive_route_count": len(positive),
        "best_route": positive[0] if positive else None,
        "closest_route": best_any if (best_any is not None and best_any["profit"] <= 0) else None,
        "routes": positive,
        "max_route_profit": round(best_any["profit"], 2) if best_any else 0.0,
        "note": HONEST_NOTE,
    }


def screen_arbitrage(
    quotes_by_item: dict[str, list[dict[str, Any]]],
    grouped: dict[str, list[Any]] | None = None,
    *,
    fees: dict[str, dict[str, Any]] | None = None,
    min_profit: float = 0.0,
    min_roi: float = 0.0,
    liquidity: list[str] | tuple[str, ...] | None = None,
    buy_platforms: list[str] | tuple[str, ...] | None = None,
    sell_platforms: list[str] | tuple[str, ...] | None = None,
    limit: int = 50,
    include_steam: bool = False,
    lock_days: int = 7,
    lookback_days: int = 90,
    max_age_minutes: float | None = None,
    sort_by: str = "profit",
    now_ts: float | None = None,
) -> dict[str, Any]:
    """全池扫描：把每件饰品的所有正利润路线汇总、筛选、排序。"""
    allowed_liq = {str(x).strip() for x in (liquidity or []) if str(x).strip()} or None
    buy_set = {str(x).strip().upper() for x in (buy_platforms or []) if str(x).strip()} or None
    sell_set = {str(x).strip().upper() for x in (sell_platforms or []) if str(x).strip()} or None
    now = float(now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp())
    grouped = grouped or {}
    routes: list[dict[str, Any]] = []
    items_scanned = 0
    items_with_quotes = 0
    items_with_positive = 0
    for iid in sorted(quotes_by_item):
        raw = quotes_by_item.get(iid) or []
        if not raw:
            continue
        items_scanned += 1
        res = build_item_arbitrage(
            iid,
            raw,
            records=grouped.get(iid),
            fees=fees,
            lock_days=lock_days,
            lookback_days=lookback_days,
            include_steam=include_steam,
            now_ts=now,
        )
        if not res.get("available"):
            continue
        items_with_quotes += 1
        if res.get("positive_route_count"):
            items_with_positive += 1
        for r in res.get("routes") or []:
            if float(r["profit"]) < float(min_profit) - 1e-9:
                continue
            if float(r["roi"]) < float(min_roi) - 1e-9:
                continue
            if allowed_liq and r["liquidity_grade"] not in allowed_liq:
                continue
            if buy_set and r["buy_platform"] not in buy_set:
                continue
            if sell_set and r["sell_platform"] not in sell_set:
                continue
            if max_age_minutes is not None and r.get("quote_age_minutes") is not None and float(r["quote_age_minutes"]) > float(max_age_minutes):
                continue
            routes.append(r)

    sort_key = "roi" if str(sort_by).lower() == "roi" else "profit"
    routes.sort(key=lambda r: (float(r[sort_key]), float(r["profit"])), reverse=True)
    filtered_total = len(routes)
    top = routes[: max(1, min(int(limit), 500))]
    profits = sorted(float(r["profit"]) for r in routes)
    rois = sorted(float(r["roi"]) for r in routes)
    liq_counts = {"高": 0, "中": 0, "低": 0}
    for r in routes:
        g = str(r.get("liquidity_grade") or "低")
        if g in liq_counts:
            liq_counts[g] += 1
    return {
        "generated_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        "items_scanned": items_scanned,
        "items_with_quotes": items_with_quotes,
        "items_with_positive": items_with_positive,
        "route_count": filtered_total,
        "liquidity_counts": liq_counts,
        "median_profit": round(_quantile(profits, 0.5), 2) if profits else 0.0,
        "median_roi": round(_quantile(rois, 0.5), 4) if rois else 0.0,
        "max_profit": round(profits[-1], 2) if profits else 0.0,
        "max_roi": round(rois[-1], 4) if rois else 0.0,
        "filters": {
            "min_profit": min_profit,
            "min_roi": min_roi,
            "liquidity": sorted(allowed_liq) if allowed_liq else "全部",
            "buy_platforms": sorted(buy_set) if buy_set else "全部",
            "sell_platforms": sorted(sell_set) if sell_set else "全部",
            "include_steam": bool(include_steam),
            "lock_days": int(lock_days),
            "lookback_days": int(lookback_days),
            "max_age_minutes": max_age_minutes,
            "sort_by": sort_key,
        },
        "fee_schedule": [
            {
                "platform": code,
                "label": meta["label"],
                "buy_fee": meta["buy_fee"],
                "sell_fee": meta["sell_fee"],
                "withdraw_fee": meta["withdraw_fee"],
                "cashable": meta["cashable"],
                "note": meta["note"],
            }
            for code, meta in _fee_book(fees).items()
        ],
        "routes": top,
        "note": HONEST_NOTE,
    }


def fee_schedule(fees: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """返回当前生效的平台费率表（供前端计算器/说明使用）。"""
    return [
        {
            "platform": code,
            "label": meta["label"],
            "buy_fee": meta["buy_fee"],
            "sell_fee": meta["sell_fee"],
            "withdraw_fee": meta["withdraw_fee"],
            "cashable": meta["cashable"],
            "note": meta["note"],
        }
        for code, meta in _fee_book(fees).items()
    ]
