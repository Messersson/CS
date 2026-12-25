"""数据质量与时效校验。

真实接入 SteamDT / Buff 之后，历史数据常见的坑：
  - 同日重复记录（多次抓取合并）；
  - 中间缺日（停服、抓取失败）；
  - 价格为 0 / 负数 / 异常跳变（挂错价、币种切换）；
  - 数据停在几天前却当成「今天」在预测。

这些都会让模型看起来准确率很高（因为序列平滑）却完全不能实盘。
所以把校验独立成模块，并让它的结论进入交易计划的风控环节。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from math import log
from statistics import pstdev

from .data import MarketRecord

#: 单日跳变超过这个对数收益，标记为疑似异常价。
JUMP_THRESHOLD = 0.35
#: 数据新鲜度阈值（天）。
STALE_DAYS = 3
VERY_STALE_DAYS = 10
#: 缺口比例超过该值，序列不适合做长 horizon 预测。
MAX_GAP_RATIO = 0.2


@dataclass(frozen=True)
class DataQuality:
    item_id: str
    rows: int
    first_date: str | None
    last_date: str | None
    duplicates: int
    missing_days: int
    gap_ratio: float
    non_positive_prices: int
    jumps: list[str]
    stale_days: int
    score: float
    warnings: list[str] = field(default_factory=list)
    usable: bool = True

    def to_json(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "rows": self.rows,
            "first_date": self.first_date,
            "last_date": self.last_date,
            "duplicates": self.duplicates,
            "missing_days": self.missing_days,
            "gap_ratio": round(self.gap_ratio, 4),
            "non_positive_prices": self.non_positive_prices,
            "jumps": self.jumps,
            "stale_days": self.stale_days,
            "score": round(self.score, 4),
            "warnings": self.warnings,
            "usable": self.usable,
        }


def _dedupe(records: list[MarketRecord]) -> tuple[list[MarketRecord], int]:
    """同日重复时保留最后一条（通常是最新抓取）。"""
    by_date: dict[date, MarketRecord] = {}
    duplicates = 0
    for record in records:
        if record.date in by_date:
            duplicates += 1
        by_date[record.date] = record
    return [by_date[key] for key in sorted(by_date)], duplicates


def check_quality(
    records: list[MarketRecord],
    as_of: date | None = None,
) -> tuple[list[MarketRecord], DataQuality]:
    """清洗并给出质量报告。返回清洗后的记录（已排序、已去重）。"""
    ordered = sorted(records, key=lambda record: record.date)
    item_id = ordered[0].item_id if ordered else ""
    cleaned, duplicates = _dedupe(ordered)

    non_positive = sum(1 for record in cleaned if record.price <= 0)
    cleaned = [record for record in cleaned if record.price > 0]

    warnings: list[str] = []
    if duplicates:
        warnings.append(f"发现 {duplicates} 条重复日期记录，已按最新一条覆盖。")
    if non_positive:
        warnings.append(f"发现 {non_positive} 条非正价格记录，已剔除。")

    if not cleaned:
        return cleaned, DataQuality(
            item_id=item_id,
            rows=0,
            first_date=None,
            last_date=None,
            duplicates=duplicates,
            missing_days=0,
            gap_ratio=0.0,
            non_positive_prices=non_positive,
            jumps=[],
            stale_days=10**6,
            score=0.0,
            warnings=warnings + ["该标的没有可用历史数据。"],
            usable=False,
        )

    first = cleaned[0].date
    last = cleaned[-1].date
    total_days = (last - first).days + 1
    missing_days = max(0, total_days - len(cleaned))
    gap_ratio = missing_days / total_days if total_days else 0.0

    jumps: list[str] = []
    for index in range(1, len(cleaned)):
        previous = cleaned[index - 1].price
        current = cleaned[index].price
        if previous > 0 and current > 0:
            move = log(current / previous)
            if abs(move) > JUMP_THRESHOLD:
                jumps.append(
                    f"{cleaned[index].date.isoformat()} 单日变动 {move:+.1%}，疑似异常报价。"
                )

    today = as_of or date.today()
    stale_days = max(0, (today - last).days)

    score = 1.0
    score -= min(0.35, gap_ratio * 0.8)
    score -= min(0.25, len(jumps) * 0.05)
    score -= min(0.20, max(0, stale_days - STALE_DAYS) * 0.02)
    score -= min(0.20, non_positive * 0.02)
    score = max(0.0, round(score, 4))

    if gap_ratio > MAX_GAP_RATIO:
        warnings.append(f"历史缺口比例 {gap_ratio:.0%}，跨缺口的长周期预测可信度下降。")
    if len(jumps) > 3:
        warnings.append(f"检测到 {len(jumps)} 处异常跳变，建议核对原始数据源。")
    if stale_days > VERY_STALE_DAYS:
        warnings.append(f"数据已停更 {stale_days} 天，禁止据此开新仓。")
    elif stale_days > STALE_DAYS:
        warnings.append(f"数据延迟 {stale_days} 天，预测起点可能已过时。")
    if len(cleaned) < 60:
        warnings.append(f"仅 {len(cleaned)} 个历史交易日，统计模型结论不稳定。")

    usable = (
        len(cleaned) >= 30
        and stale_days <= VERY_STALE_DAYS
        and gap_ratio <= 0.5
    )

    return cleaned, DataQuality(
        item_id=item_id,
        rows=len(cleaned),
        first_date=first.isoformat(),
        last_date=last.isoformat(),
        duplicates=duplicates,
        missing_days=missing_days,
        gap_ratio=gap_ratio,
        non_positive_prices=non_positive,
        jumps=jumps[:5],
        stale_days=stale_days,
        score=score,
        warnings=warnings,
        usable=usable,
    )


def realized_volatility(records: list[MarketRecord], window: int = 30) -> float:
    """年化波动率，便于跨标的横向比较。"""
    prices = [record.price for record in records][-(window + 1) :]
    returns = [
        log(prices[index] / prices[index - 1])
        for index in range(1, len(prices))
        if prices[index - 1] > 0 and prices[index] > 0
    ]
    if len(returns) < 3:
        return 0.0
    return pstdev(returns) * (365**0.5)


def projected_dates(last_date: date, horizon: int) -> list[date]:
    return [last_date + timedelta(days=index) for index in range(1, horizon + 1)]
