"""挂单深度容量约束：限制单笔仓位不超过可见挂单深度的参与率上限。

审计指出系统只按「净值 × 单仓上限」下单，完全没考虑 CS2 平台真实挂单深度：
几十元的冷门饰品可能全平台只有个位数在售挂单，买入后 T+7 解锁时未必卖得掉。
顶级量化系统会给每个标的算容量（capacity / market impact），再把仓位截断到
「可在合理冲击内成交」的规模。

本模块只做纯计算（不读写文件）：
  - 输入平台最新报价（SteamDT 报价里的 ``sell_price / sell_count / bidding_count``）；
  - 买入侧深度 = 买入平台的最低价挂单数（我们吃掉的就是这一档）；
  - 卖出侧深度 = 各平台中最大的在售挂单数（到期时可选择最厚的平台挂卖）；
  - ``max_qty = floor(min(买入深度, 卖出深度) × participation_rate)``；
  - 同时给出流动性分级（复用 ``arbitrage.liquidity_grade``，需要日线记录时）、
    深度金额与拦截原因。

假设与局限：``sell_count`` 是平台返回的该价位挂单数（并非全盘口档位深度），
因此这是「一阶容量估计」，不含排队成交概率与逐档冲击；报价过旧时页面应提示时效。
"""

from __future__ import annotations

from datetime import datetime, timezone
from math import floor
from typing import Any, Iterable, Mapping, Sequence

from .arbitrage import liquidity_grade

#: 默认最多吃掉可见挂单深度的 15%，避免自己的挂单成为盘口主要卖压。
DEFAULT_PARTICIPATION_RATE = 0.15


def _clamp_rate(value: Any, default: float = DEFAULT_PARTICIPATION_RATE) -> float:
    try:
        rate = float(value)
    except (TypeError, ValueError):
        rate = default
    if not (rate > 0):
        rate = default
    return max(0.01, min(0.50, rate))


def normalize_quotes(raw_quotes: Iterable[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """清洗平台报价，仅保留有有效在售价与挂单数的记录。"""
    out: list[dict[str, Any]] = []
    for q in raw_quotes or []:
        if not isinstance(q, Mapping):
            continue
        platform = str(q.get("platform") or "").strip().upper()
        try:
            px = float(q.get("sell_price") or 0.0)
            cnt = int(q.get("sell_count") or 0)
            bid_px = float(q.get("bidding_price") or 0.0)
            bid_cnt = int(q.get("bidding_count") or 0)
            ts = int(q.get("update_time") or 0)
        except (TypeError, ValueError):
            continue
        if not platform or px <= 0 or cnt <= 0:
            continue
        out.append(
            {
                "platform": platform,
                "sell_price": px,
                "sell_count": max(0, cnt),
                "bidding_price": max(0.0, bid_px),
                "bidding_count": max(0, bid_cnt),
                "update_time": max(0, ts),
            }
        )
    return out


def capacity_from_quotes(
    item_id: str,
    raw_quotes: Iterable[Mapping[str, Any]] | None,
    *,
    participation_rate: float = DEFAULT_PARTICIPATION_RATE,
    buy_platform: str | None = None,
    sell_platform: str | None = None,
    reference_price: float | None = None,
    records: Sequence[Any] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """按平台挂单深度计算某标的可承载的最大下单件数。

    返回字段：
      - ``available``：是否存在有效报价且 ``max_qty >= 1``；
      - ``max_qty``：允许的最大件数（受最小买入深度与最大卖出深度共同约束）；
      - ``entry_depth`` / ``exit_depth`` / ``bid_depth``：挂单/求购深度；
      - ``depth_notional``：``max_qty × 参考价``（可成交金额上限）；
      - ``liquidity_grade`` / ``liquidity_score``：有日线记录时的流动性分级；
      - ``quote_age_minutes``：所引用报价的最大年龄（分钟）；
      - ``reasons``：人类可读的拦截/限仓说明。
    """
    quotes = normalize_quotes(raw_quotes)
    rate = _clamp_rate(participation_rate)
    if not quotes:
        return {
            "item_id": item_id,
            "available": True,
            "checked": False,
            "max_qty": None,
            "reason": "no_quotes",
            "reasons": ["暂无有效平台挂单报价，未施加容量约束"],
            "participation_rate": rate,
        }

    buy_key = str(buy_platform or "").strip().upper()
    buy_q = next((q for q in quotes if q["platform"] == buy_key), None) if buy_key else None
    if buy_q is None:
        buy_q = min(quotes, key=lambda q: q["sell_price"])

    sell_key = str(sell_platform or "").strip().upper()
    exit_q = next((q for q in quotes if q["platform"] == sell_key), None) if sell_key else None
    if exit_q is None:
        exit_q = max(quotes, key=lambda q: (q["sell_count"], q["bidding_count"]))

    bid_q = max(quotes, key=lambda q: (q["bidding_count"], q["bidding_price"]))
    entry_depth = int(buy_q["sell_count"])
    exit_depth = int(exit_q["sell_count"])
    bid_depth = int(bid_q["bidding_count"])

    max_qty_entry = int(floor(entry_depth * rate))
    max_qty_exit = int(floor(exit_depth * rate))
    max_qty = max(0, min(max_qty_entry, max_qty_exit))

    ref_px = float(reference_price) if (reference_price and float(reference_price) > 0) else float(buy_q["sell_price"])
    depth_notional = round(max_qty * ref_px, 2)

    reasons: list[str] = [
        f"买入平台 {buy_q['platform']} 最低价挂单 {entry_depth} 件，按参与率 {rate:.0%} 最多买 {max_qty_entry} 件",
        f"最厚卖出平台 {exit_q['platform']} 在售挂单 {exit_depth} 件，按参与率最多卖 {max_qty_exit} 件",
        f"即时求购深度 {bid_depth} 件（{bid_q['platform']} 最高求购单数）",
    ]

    grade: str | None = None
    score: float | None = None
    if records:
        try:
            liq = liquidity_grade(
                list(records),
                buy_sell_count=entry_depth,
                sell_sell_count=exit_depth,
                bid_count_total=max(bid_depth, sum(int(q["bidding_count"]) for q in quotes)),
            )
            grade = str(liq.get("grade")) if liq.get("grade") else None
            score = float(liq.get("score")) if liq.get("score") is not None else None
        except Exception:
            grade = None
            score = None

    age_minutes: float | None = None
    if now_ts is not None:
        stamps = [q["update_time"] for q in (buy_q, exit_q) if q["update_time"] > 0]
        if stamps:
            age_minutes = round(max(0.0, (float(now_ts) - min(stamps)) / 60.0), 1)

    available = max_qty >= 1
    if not available:
        reasons.append(
            f"按当前参与率 {rate:.0%} 计算可承载件数为 0（需深度 ≥ {int(1 / rate) + 1} 件才允许 1 件），流动性不足"
        )

    return {
        "item_id": item_id,
        "available": available,
        "checked": True,
        "max_qty": int(max_qty),
        "max_qty_entry": max_qty_entry,
        "max_qty_exit": max_qty_exit,
        "entry_depth": entry_depth,
        "exit_depth": exit_depth,
        "bid_depth": bid_depth,
        "buy_platform": buy_q["platform"],
        "exit_platform": exit_q["platform"],
        "bid_platform": bid_q["platform"],
        "reference_price": round(ref_px, 2),
        "depth_notional": depth_notional,
        "participation_rate": rate,
        "liquidity_grade": grade,
        "liquidity_score": score,
        "quote_age_minutes": age_minutes,
        "stale": bool(age_minutes is not None and age_minutes > 60.0),
        "reasons": reasons,
    }


def capacity_map_for_items(
    quotes_by_item: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    grouped: Mapping[str, Sequence[Any]] | None = None,
    price_hint_map: Mapping[str, float] | None = None,
    participation_rate: float = DEFAULT_PARTICIPATION_RATE,
    buy_platforms: Mapping[str, str] | None = None,
    now_ts: float | None = None,
) -> dict[str, dict[str, Any]]:
    """对一批标的批量计算容量；仅返回有报价的标的（无报价视为未知，不施加约束）。"""
    now = float(now_ts) if now_ts is not None else datetime.now(timezone.utc).timestamp()
    out: dict[str, dict[str, Any]] = {}
    for iid, raw in (quotes_by_item or {}).items():
        if not raw:
            continue
        cap = capacity_from_quotes(
            str(iid),
            raw,
            participation_rate=participation_rate,
            buy_platform=(buy_platforms or {}).get(iid),
            reference_price=(price_hint_map or {}).get(iid),
            records=(grouped or {}).get(iid),
            now_ts=now,
        )
        if cap.get("checked"):
            out[str(iid)] = cap
    return out


def capacity_blocks_item(
    cap: Mapping[str, Any] | None,
    *,
    exec_price: float,
    min_order_notional: float,
) -> tuple[bool, str | None]:
    """判断某标的在容量约束下是否连最小下单额都放不下。"""
    if not cap or not cap.get("checked", True):
        return False, None
    if not cap.get("available", False):
        return True, "max_qty=0"
    max_qty = int(cap.get("max_qty") or 0)
    if max_qty <= 0:
        return True, "max_qty=0"
    px = float(exec_price)
    if px > 0:
        min_lots = max(1, int(-(-float(min_order_notional) // px)))
        if min_lots > max_qty:
            return True, f"min_lots {min_lots} > max_qty {max_qty}"
    return False, None
