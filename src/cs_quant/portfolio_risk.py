"""组合级风控门（接入 AI 托管的新开仓规划）。

顶级量化系统的风控不止「单仓上限 + 总仓位上限」，至少还包括：
  1. **回撤节流**：净值从高点回撤越大，新开仓预算越小，触及熔断线前平滑降杠杆；
  2. **品类集中度上限**：同一品类（枪皮 / 刀 / 手套 / 箱子 / 其他）按市值占比封顶，
     避免 5 个仓位里有 4 个都是刀；
  3. **相关性约束**：新候选与现有持仓/本次已选标的的 60 日收益相关性超过阈值时拒绝，
     防止用「不同饰品」的名义买成同一个 beta（CS2 饰品普遍受大盘同涨同跌影响）。

所有函数只做纯计算，不读写文件，便于单测与在不同模块复用。
"""

from __future__ import annotations

from datetime import date
from math import log, sqrt
from typing import Any, Mapping, Sequence


def drawdown_throttle(
    drawdown: float,
    max_drawdown_limit: float,
    *,
    start_ratio: float = 0.50,
) -> float:
    """回撤节流系数 ∈ [0, 1]：回撤未到起始线返 1；到熔断线返 0；中间线性递减。"""
    limit = max(1e-9, float(max_drawdown_limit))
    dd = max(0.0, float(drawdown))
    start = limit * max(0.0, min(1.0, float(start_ratio)))
    if dd <= start:
        return 1.0
    if dd >= limit:
        return 0.0
    return max(0.0, (limit - dd) / max(limit - start, 1e-9))


def dated_log_returns(
    records: Sequence[Any] | None,
    *,
    as_of: date | None = None,
    lookback: int = 60,
) -> dict[date, float]:
    """把 MarketRecord 序列转为 ``{日期: 日对数收益}``，严格截断到 ``as_of``（防前视）。"""
    if not records:
        return {}
    recs = [r for r in records if (as_of is None or getattr(r, "date", None) is not None and r.date <= as_of)]
    recs = sorted(recs, key=lambda r: r.date)
    if len(recs) < 2:
        return {}
    window = max(2, int(lookback) + 1)
    tail = recs[-window:]
    out: dict[date, float] = {}
    for prev, cur in zip(tail, tail[1:]):
        p0 = float(getattr(prev, "price", 0.0) or 0.0)
        p1 = float(getattr(cur, "price", 0.0) or 0.0)
        if p0 > 0 and p1 > 0:
            out[cur.date] = log(p1 / p0)
    return out


def returns_map_for_items(
    grouped: Mapping[str, Sequence[Any]],
    item_ids: Sequence[str],
    *,
    as_of: date | None = None,
    lookback: int = 60,
) -> dict[str, dict[date, float]]:
    """批量生成所需标的的日收益序列（只对传入的 ids 计算，避免全池开销）。"""
    out: dict[str, dict[date, float]] = {}
    for raw in item_ids:
        iid = str(raw)
        if iid in out:
            continue
        recs = grouped.get(iid)
        if recs:
            out[iid] = dated_log_returns(recs, as_of=as_of, lookback=lookback)
    return out


def correlation_from_dated(
    a: Mapping[date, float] | None,
    b: Mapping[date, float] | None,
    *,
    min_common: int = 15,
) -> float:
    """按共同交易日对齐的 Pearson 相关系数；共同样本不足返回 0（不阻断交易）。"""
    if not a or not b:
        return 0.0
    common = sorted(set(a) & set(b))
    n = len(common)
    if n < max(1, int(min_common)):
        return 0.0
    xs = [float(a[d]) for d in common]
    ys = [float(b[d]) for d in common]
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
    vx = sum((x - mx) ** 2 for x in xs) / n
    vy = sum((y - my) ** 2 for y in ys) / n
    if vx <= 1e-18 or vy <= 1e-18:
        return 0.0
    return max(-1.0, min(1.0, cov / sqrt(vx * vy)))


def max_correlation(
    candidate_returns: Mapping[date, float] | None,
    others: Sequence[Mapping[date, float] | None],
    *,
    min_common: int = 15,
) -> float:
    """候选与一组标的的最大相关性；没有可比样本时返回 0。"""
    worst = 0.0
    for other in others:
        if not other:
            continue
        corr = correlation_from_dated(candidate_returns, other, min_common=min_common)
        if corr > worst:
            worst = corr
    return worst


def category_room(
    *,
    equity: float,
    max_category_weight: float,
    category_spent: Mapping[str, float],
    category: str,
) -> float:
    """某品类剩余可买金额（currency），已满返回 0。"""
    cap = max(0.0, float(equity)) * max(0.0, float(max_category_weight))
    return max(0.0, cap - float(category_spent.get(category, 0.0) or 0.0))
