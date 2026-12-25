from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean, pstdev

from .config import DEFAULT_DATA_FILE
from .data import MarketRecord, group_by_item, load_market_data, split_item_id


@dataclass(frozen=True)
class MarketFlowRow:
    item_id: str
    weapon: str
    finish: str
    wear: str
    rarity: str
    latest_price: float
    expected_return: float
    flow_score: float
    accumulation_score: float
    liquidity_score: float
    risk_score: float
    momentum_7d: float
    momentum_30d: float
    volume_ratio_7d_30d: float
    volume_expansion_7d_60d: float
    supply_change_30d: float
    volatility_30d: float
    turnover_7d: float
    phase: str
    evidence: list[str]


@dataclass(frozen=True)
class MarketFlowReport:
    item_count: int
    generated_from: str
    market_temperature: float
    capital_bias: str
    summary: str
    top_returns: list[MarketFlowRow]
    top_accumulation: list[MarketFlowRow]
    high_risk: list[MarketFlowRow]
    rows: list[MarketFlowRow]

    def to_json(self) -> dict[str, object]:
        payload = asdict(self)
        return payload


def _pct_change(values: list[float], days: int) -> float:
    if len(values) <= days or values[-days - 1] == 0:
        return 0.0
    return (values[-1] - values[-days - 1]) / values[-days - 1]


def _returns(values: list[float], window: int) -> list[float]:
    rows = values[-(window + 1) :]
    return [
        (rows[index] - rows[index - 1]) / rows[index - 1]
        for index in range(1, len(rows))
        if rows[index - 1]
    ]


def _avg(values: list[float], days: int) -> float:
    return mean(values[-days:]) if values else 0.0


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _percentile(values: list[float], frac: float) -> float:
    """低分位数，用作「安静期成交地板」。

    为什么不用中位数：放量若已持续超过半个窗口，中位数被抬高，
    放量倍数会回落到 1.0，等于换了个更长的窗口重犯「量比天然贴 1」的错。
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round(frac * (len(ordered) - 1)))))
    return ordered[index]


def _row_from_records(item_id: str, records: list[MarketRecord]) -> MarketFlowRow:
    ordered = sorted(records, key=lambda record: record.date)
    prices = [record.price for record in ordered]
    volumes = [record.volume for record in ordered]
    supplies = [record.supply for record in ordered]
    latest = ordered[-1]
    parsed = split_item_id(item_id)

    momentum_7d = _pct_change(prices, 7)
    momentum_30d = _pct_change(prices, 30)
    volume_7 = _avg(volumes, 7)
    volume_30 = _avg(volumes, 30)
    volume_ratio = volume_7 / volume_30 if volume_30 else 1.0
    # 「放量」要对安静期的地板度量，不能用 7/30 比值的涨幅当强度：
    # volume_ratio 天然贴 1.0，持续放量时反而回落到 1 附近。
    # 这里与 market_maker 保持一致，用近 120 日成交量的 20% 分位数做基线。
    quiet_baseline = _percentile(volumes[-120:], 0.20) if len(volumes) >= 20 else volume_30
    volume_expansion = volume_7 / quiet_baseline if quiet_baseline else 1.0
    supply_change_30d = _pct_change(supplies, 30)
    volatility_30d = pstdev(_returns(prices, 30)) if len(prices) >= 32 else 0.0
    turnover_7d = volume_7 / latest.supply if latest.supply else 0.0
    ma_30 = _avg(prices, 30)
    price_vs_ma30 = (latest.price - ma_30) / ma_30 if ma_30 else 0.0

    accumulation_score = 50.0
    accumulation_score += _clamp((volume_expansion - 1.0) * 16, -14, 28)
    accumulation_score += _clamp(-supply_change_30d * 260, -18, 26)
    accumulation_score += _clamp((0.08 - abs(momentum_30d)) * 90, -12, 12)
    accumulation_score += _clamp(turnover_7d * 420, 0, 18)
    accumulation_score = _clamp(accumulation_score, 0, 100)

    liquidity_score = _clamp(turnover_7d * 900 + min(volume_expansion, 2.2) * 14, 0, 100)
    risk_score = _clamp(volatility_30d * 900 + max(momentum_30d, 0) * 80 - turnover_7d * 160, 0, 100)
    flow_score = _clamp(
        accumulation_score * 0.44
        + liquidity_score * 0.24
        + _clamp(momentum_7d * 300 + momentum_30d * 140, -28, 32)
        + _clamp(-supply_change_30d * 120, -14, 20)
        - risk_score * 0.18,
        0,
        100,
    )

    expected_return = (
        0.24 * momentum_7d
        + 0.16 * momentum_30d
        + 0.018 * (volume_ratio - 1.0)
        - 0.2 * supply_change_30d
        - 0.45 * volatility_30d
        - 0.08 * max(price_vs_ma30, 0)
    )
    expected_return = _clamp(expected_return, -0.18, 0.28)

    evidence: list[str] = []
    if volume_ratio > 1.2:
        evidence.append("近 7 日成交量明显高于 30 日均量")
    if supply_change_30d < -0.02:
        evidence.append("公开供给近 30 日收缩")
    if momentum_7d > 0.035:
        evidence.append("短期价格动量转强")
    if turnover_7d < 0.006:
        evidence.append("流动性不足，成交效率偏弱")
    if volatility_30d > 0.04:
        evidence.append("波动率偏高，追高风险上升")
    if not evidence:
        evidence.append("量价结构中性，暂未出现极端信号")

    if flow_score >= 72 and expected_return > 0.025:
        phase = "资金流入"
    elif accumulation_score >= 70 and -0.04 <= momentum_30d <= 0.12:
        phase = "吸筹增强"
    elif risk_score >= 68 and momentum_30d > 0.08:
        phase = "高位换手"
    elif expected_return < -0.035:
        phase = "资金流出"
    else:
        phase = "震荡观察"

    return MarketFlowRow(
        item_id=item_id,
        weapon=parsed["weapon"],
        finish=parsed["finish"],
        wear=parsed["wear"],
        rarity=latest.rarity,
        latest_price=round(latest.price, 2),
        expected_return=round(expected_return, 4),
        flow_score=round(flow_score, 2),
        accumulation_score=round(accumulation_score, 2),
        liquidity_score=round(liquidity_score, 2),
        risk_score=round(risk_score, 2),
        momentum_7d=round(momentum_7d, 4),
        momentum_30d=round(momentum_30d, 4),
        volume_ratio_7d_30d=round(volume_ratio, 4),
        volume_expansion_7d_60d=round(volume_expansion, 4),
        supply_change_30d=round(supply_change_30d, 4),
        volatility_30d=round(volatility_30d, 4),
        turnover_7d=round(turnover_7d, 4),
        phase=phase,
        evidence=evidence[:5],
    )


def build_market_flow_report(
    data_file: Path | str = DEFAULT_DATA_FILE,
    *,
    limit: int = 12,
) -> MarketFlowReport:
    grouped = group_by_item(load_market_data(data_file))
    rows = [
        _row_from_records(item_id, records)
        for item_id, records in grouped.items()
        if len(records) >= 45
    ]
    rows.sort(key=lambda row: row.item_id)
    top_returns = sorted(
        rows,
        key=lambda row: (row.expected_return, row.flow_score, -row.risk_score),
        reverse=True,
    )[:limit]
    top_accumulation = sorted(
        rows,
        key=lambda row: (row.accumulation_score, row.flow_score, row.liquidity_score),
        reverse=True,
    )[:limit]
    high_risk = sorted(
        rows,
        key=lambda row: (row.risk_score, abs(row.momentum_30d), row.latest_price),
        reverse=True,
    )[:limit]
    avg_flow = mean([row.flow_score for row in rows]) if rows else 0.0
    avg_return = mean([row.expected_return for row in rows]) if rows else 0.0
    inflow_count = sum(1 for row in rows if row.phase in {"资金流入", "吸筹增强"})
    outflow_count = sum(1 for row in rows if row.phase == "资金流出")

    if avg_return > 0.025 and inflow_count > outflow_count * 1.4:
        capital_bias = "偏流入"
    elif avg_return < -0.02 or outflow_count > inflow_count:
        capital_bias = "偏流出"
    else:
        capital_bias = "结构分化"

    summary = (
        f"全市场扫描 {len(rows)} 个饰品磨损度标的，平均资金热度 {avg_flow:.1f}，"
        f"平均预期回报 {avg_return * 100:.2f}%。资金状态为{capital_bias}。"
    )
    return MarketFlowReport(
        item_count=len(rows),
        generated_from=str(Path(data_file)),
        market_temperature=round(avg_flow, 2),
        capital_bias=capital_bias,
        summary=summary,
        top_returns=top_returns,
        top_accumulation=top_accumulation,
        high_risk=high_risk,
        rows=rows,
    )
