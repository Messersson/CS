from __future__ import annotations

from statistics import mean, pstdev

from .data import MarketRecord

# 所有特征都必须是「无量纲 / 尺度无关」的。
# 早期版本把绝对价格 latest / ma_7 / volume_ma_7 直接放进特征向量，
# 导致：
#   1) 标准化后价格水平仍然携带时间信息，树模型只能记住训练期区间；
#   2) KNN / SVR 在递归多步预测时，把预测价格回填特征后立刻离开训练分布，
#      路径会单调坍缩（实测 14 步 -19%）。
# 因此这里只保留收益率、波动率、比值、z-score 这类平稳特征。
FEATURE_NAMES: tuple[str, ...] = (
    "return_1d",
    "return_5d",
    "return_21d",
    "volatility_7",
    "volatility_30",
    "momentum_7",
    "momentum_14",
    "momentum_30",
    "momentum_90",
    "price_vs_ma7",
    "price_vs_ma30",
    "price_vs_ma90",
    "volume_ratio_7_30",
    "volume_ratio_3_30",
    "liquidity",
    "supply_trend_30",
    "sentiment",
    "steam_index_dev",
    "return_z",
    "trend_strength",
)

FEATURE_COUNT = len(FEATURE_NAMES)

# 防止极端值把标准化参数和核函数距离拉爆。
_CLIP = 6.0


def _clip(value: float, limit: float = _CLIP) -> float:
    if value != value:  # NaN 保护
        return 0.0
    return max(-limit, min(limit, value))


def _window(values: list[float], end: int, size: int) -> list[float]:
    start = max(0, end - size + 1)
    return values[start : end + 1]


def _log_returns(prices: list[float]) -> list[float]:
    returns: list[float] = []
    for index in range(1, len(prices)):
        previous = prices[index - 1]
        current = prices[index]
        if previous > 0 and current > 0:
            returns.append(_log(current / previous))
    return returns


def _log(ratio: float) -> float:
    from math import log

    return log(ratio)


def enrich_records(records: list[MarketRecord]) -> list[dict[str, float | str]]:
    """给历史序列补充展示用指标（前端折线、表格用）。"""
    ordered = sorted(records, key=lambda record: record.date)
    prices = [record.price for record in ordered]
    volumes = [record.volume for record in ordered]
    supplies = [record.supply for record in ordered]
    rows: list[dict[str, float | str]] = []
    ema_12 = prices[0] if prices else 0.0
    alpha = 2 / (12 + 1)

    for index, record in enumerate(ordered):
        price_window_7 = _window(prices, index, 7)
        price_window_14 = _window(prices, index, 14)
        price_window_30 = _window(prices, index, 30)
        volume_window_7 = _window(volumes, index, 7)
        previous_price = prices[index - 1] if index else record.price
        previous_supply = supplies[index - 1] if index else record.supply
        ema_12 = alpha * record.price + (1 - alpha) * ema_12

        returns = _log_returns(price_window_14)
        volatility = pstdev(returns) if len(returns) > 1 else 0.0
        momentum_7 = (
            (record.price - prices[index - 7]) / prices[index - 7]
            if index >= 7 and prices[index - 7]
            else 0.0
        )
        momentum_30 = (
            (record.price - prices[index - 30]) / prices[index - 30]
            if index >= 30 and prices[index - 30]
            else 0.0
        )
        supply_change = (
            (record.supply - previous_supply) / previous_supply if previous_supply else 0.0
        )
        rows.append(
            {
                "item_id": record.item_id,
                "date": record.date.isoformat(),
                "price": record.price,
                "volume": record.volume,
                "supply": record.supply,
                "rarity": record.rarity,
                "sentiment": record.sentiment,
                "steam_index": record.steam_index,
                "return_1d": (record.price - previous_price) / previous_price
                if previous_price
                else 0.0,
                "ma_7": mean(price_window_7),
                "ma_30": mean(price_window_30),
                "ema_12": ema_12,
                "volatility_14": volatility,
                "momentum_7": momentum_7,
                "momentum_30": momentum_30,
                "volume_ma_7": mean(volume_window_7),
                "supply_change": supply_change,
                "liquidity_score": record.volume / record.supply if record.supply else 0.0,
            }
        )
    return rows


def feature_vector_from_history(
    prices: list[float],
    volumes: list[float],
    supplies: list[float],
    sentiment: float,
    steam_index: float,
) -> list[float]:
    """构造尺度无关的特征向量，长度恒为 FEATURE_COUNT。"""
    if not prices:
        return [0.0] * FEATURE_COUNT

    latest = prices[-1]
    if latest <= 0:
        return [0.0] * FEATURE_COUNT

    def _pct(lag: int) -> float:
        if len(prices) <= lag:
            return 0.0
        base = prices[-lag - 1]
        return (latest - base) / base if base > 0 else 0.0

    return_1d = _pct(1)
    return_5d = _pct(5)
    return_21d = _pct(21)
    momentum_7 = _pct(7)
    momentum_14 = _pct(14)
    momentum_30 = _pct(30)
    momentum_90 = _pct(90)

    volatility_7 = pstdev(_log_returns(prices[-8:])) if len(prices) >= 3 else 0.0
    volatility_30 = pstdev(_log_returns(prices[-31:])) if len(prices) >= 3 else 0.0
    scale = volatility_30 if volatility_30 > 1e-6 else max(volatility_7, 1e-6)

    ma_7 = mean(prices[-7:])
    ma_30 = mean(prices[-30:])
    ma_90 = mean(prices[-90:])

    volume_ma_3 = mean(volumes[-3:]) if volumes else 0.0
    volume_ma_7 = mean(volumes[-7:]) if volumes else 0.0
    volume_ma_30 = mean(volumes[-30:]) if volumes else volume_ma_7
    volume_ratio_7_30 = volume_ma_7 / volume_ma_30 if volume_ma_30 > 0 else 1.0
    volume_ratio_3_30 = volume_ma_3 / volume_ma_30 if volume_ma_30 > 0 else 1.0

    supply_latest = supplies[-1] if supplies else 0.0
    supply_30 = supplies[-31] if len(supplies) >= 31 else supply_latest
    supply_trend_30 = (supply_latest - supply_30) / supply_30 if supply_30 > 0 else 0.0
    liquidity = volumes[-1] / supply_latest if volumes and supply_latest > 0 else 0.0

    return [
        _clip(return_1d),
        _clip(return_5d),
        _clip(return_21d),
        _clip(volatility_7),
        _clip(volatility_30),
        _clip(momentum_7),
        _clip(momentum_14),
        _clip(momentum_30),
        _clip(momentum_90),
        _clip((latest - ma_7) / ma_7 if ma_7 > 0 else 0.0),
        _clip((latest - ma_30) / ma_30 if ma_30 > 0 else 0.0),
        _clip((latest - ma_90) / ma_90 if ma_90 > 0 else 0.0),
        _clip(volume_ratio_7_30, 4.0),
        _clip(volume_ratio_3_30, 4.0),
        _clip(liquidity, 1.0),
        _clip(supply_trend_30),
        _clip(sentiment, 1.0),
        _clip(steam_index / 100.0 - 1.0 if steam_index else 0.0),
        _clip(return_1d / max(scale, 1e-6)),
        _clip((ma_7 - ma_30) / ma_30 / max(scale, 1e-6) if ma_30 > 0 else 0.0),
    ]
