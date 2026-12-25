from __future__ import annotations

import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.config import DEFAULT_DATA_FILE
from cs_quant.catalog import SKIN_TEMPLATES, WEAR_PRICE_MULTIPLIERS, make_item_id
from cs_quant.data import MarketRecord, save_market_data


ITEMS = [
    (
        make_item_id(template, wear),
        template.base_price * WEAR_PRICE_MULTIPLIERS[wear],
        template.drift,
        template.base_supply / WEAR_PRICE_MULTIPLIERS[wear],
        template.rarity,
    )
    for template in SKIN_TEMPLATES
    for wear in template.wears
]


def _previous_event_shock(day: int) -> float:
    """上一天的事件冲击，用于把「水平项」转成「每日增量」。"""
    previous = day - 1
    if previous < 0:
        return 0.0
    shock = 0.0
    if 110 <= previous <= 132:
        shock += 0.045
    if 266 <= previous <= 288:
        shock -= 0.035
    return shock


def _previous_level(day: int, item_phase: float) -> float:
    """上一交易日的组合趋势水平，用于取一阶差分。"""
    if day < 0:
        return 0.0
    market_cycle = math.sin(day / 22) * 0.018 + math.sin(day / 91) * 0.035
    return (
        market_cycle
        + _previous_event_shock(day + 1)
        + math.sin(day / 13 + item_phase) * 0.022
        + math.sin(day / 67 + item_phase) * 0.045
    )


def generate_records(days: int = 420) -> list[MarketRecord]:
    random.seed(20260607)
    # 以「今天」为终点生成，否则样例数据会随时间变旧，
    # 被数据质量校验判定为停更并阻断买入（这会让演示永远停在 WATCH）。
    end = date.today()
    start = end - timedelta(days=days - 1)
    records: list[MarketRecord] = []
    steam_index = 100.0

    # 每个标的维护自己的「对数价格」，按收益率逐日演进。
    #
    # 这是关键修复：早期实现把随机噪声直接加到价格 LEVEL 上
    # （price = base * (1 + noise)），等价于对白噪声做一阶差分，
    # 会产生一个 θ→-1 的 MA(1) 结构，使收益率呈现约 -0.5 的自相关。
    # 那会让任何「均值回归」模型看起来神准，但那是合成数据的人为产物，
    # 不是市场特征——真实数据上没有这个可赚的价差。
    # 正确做法是让噪声进入「收益率」，价格始终是正数且路径连续。
    log_price = {item[0]: math.log(item[1]) for item in ITEMS}

    for day in range(days):
        steam_index *= 1 + 0.00025 + random.gauss(0, 0.0035)
        market_cycle = math.sin(day / 22) * 0.018 + math.sin(day / 91) * 0.035
        event_shock = 0.0
        if 110 <= day <= 132:
            event_shock += 0.045
        if 266 <= day <= 288:
            event_shock -= 0.035

        for item_index, (item_id, base_price, drift, base_supply, rarity) in enumerate(ITEMS):
            item_phase = item_index * 0.8
            season = math.sin(day / 13 + item_phase) * 0.022
            long_cycle = math.sin(day / 67 + item_phase) * 0.045
            sentiment = max(-1.0, min(1.0, market_cycle * 7 + event_shock * 5 + random.gauss(0, 0.12)))

            # 噪声按天落在收益率上；稀有度越高、成交越薄，日波动越大。
            # 真实 CS 饰品日波动大致在 1%~4%，这里控制在 1.2%~2.6%。
            daily_vol = 0.012 + (item_index % 12) * 0.0012

            # 趋势部分：慢漂移 + 周期项的一阶差分（把「水平」转成「每日增量」）。
            # 周期项的幅度本身已经是收益率尺度（约 ±2%~4%），
            # 必须在一天内走完，所以除以周期长度，避免把 2% 当每日漂移而指数爆炸。
            level = (
                market_cycle
                + event_shock
                + season
                + long_cycle
            )
            previous_level = _previous_level(day - 1, item_phase)
            drift_daily = drift + (level - previous_level)

            shock = random.gauss(0, daily_vol)
            log_price[item_id] += drift_daily + shock
            price = max(math.exp(log_price[item_id]), base_price * 0.45)

            supply = max(base_supply * (1 - 0.00025 * day) + random.gauss(0, base_supply * 0.008), 25)
            volume = max(
                supply
                * (0.010 + 0.003 * math.sin(day / 8 + item_phase))
                * (1 + abs(sentiment) * 1.8)
                + random.gauss(0, max(supply * 0.0015, 1)),
                1,
            )
            records.append(
                MarketRecord(
                    item_id=item_id,
                    date=start + timedelta(days=day),
                    price=price,
                    volume=volume,
                    supply=supply,
                    rarity=rarity,
                    sentiment=sentiment,
                    steam_index=steam_index,
                )
            )
    return records


def main() -> None:
    save_market_data(DEFAULT_DATA_FILE, generate_records())
    print(f"Wrote {DEFAULT_DATA_FILE}")


if __name__ == "__main__":
    main()
