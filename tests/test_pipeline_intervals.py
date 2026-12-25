"""流水线区间与包络的职责分离测试。

这里锁住一个曾经真实存在的 bug：
价格包络（防止模型外推离谱）和预测区间（如实反映风险）
被同一个 clip 操作耦合在一起，导致 horizon 较大时
校准好的区间被包络截断，覆盖率系统性低于名义值。
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.data import MarketRecord
from cs_quant.pipeline import _prediction_bounds, _stabilize_points
from datetime import date, timedelta


def _records(prices: list[float]) -> list[MarketRecord]:
    base = date(2026, 1, 1)
    return [
        MarketRecord(
            item_id="test",
            date=base + timedelta(days=index),
            price=price,
            volume=100.0,
            supply=1000.0,
            rarity="Covert",
            sentiment=0.0,
            steam_index=100.0,
        )
        for index, price in enumerate(prices)
    ]


def _flat_records(price: float = 100.0, size: int = 60) -> list[MarketRecord]:
    return _records([price] * size)


class EnvelopeTests(unittest.TestCase):
    def test_envelope_scales_with_horizon(self):
        records = _records([100.0 + (i % 5) for i in range(60)])
        lo7, hi7 = _prediction_bounds(records, 7)
        lo60, hi60 = _prediction_bounds(records, 60)
        self.assertGreater(hi60 - lo60, hi7 - lo7)

    def test_envelope_can_accommodate_calibrated_k(self):
        """包络必须至少能容纳 k=2.2 的校准区间。

        这正是 horizon=60 时暴露的问题：旧的 2.8σ 包络只能容纳 k=2.14，
        导致校准区间被切掉，覆盖率不达标。
        """
        import math
        from statistics import pstdev

        # 造一段日波动约 2% 的序列
        prices = [100.0]
        for i in range(80):
            prices.append(prices[-1] * math.exp(0.02 if i % 2 == 0 else -0.02))
        records = _records(prices)
        last = prices[-1]
        rets = [
            math.log(prices[i] / prices[i - 1]) for i in range(1, len(prices))
        ]
        sigma = pstdev(rets)
        for horizon in (7, 14, 30, 60):
            lo, hi = _prediction_bounds(records, horizon)
            needed_band = 2.2 * sigma * math.sqrt(horizon)
            available = math.log(hi / last)
            self.assertGreater(
                available,
                needed_band,
                msg=f"horizon={horizon} 包络放不下 k=2.2 的区间",
            )


class StabilizeTests(unittest.TestCase):
    def test_interval_not_clipped_by_envelope(self):
        """区间上界可以超出价格包络——它反映的是风险，不是预测。"""
        records = _flat_records()
        points = [{"date": "2026-03-01", "price": 100.0, "lower": 99.0, "upper": 101.0}]
        result = _stabilize_points(
            records, points, anchor_price=100.0, shrink=0.0, sigma=0.02, k=2.2
        )
        point = result[0]
        # k*sigma*sqrt(1) = 2.2*0.02 = 0.044 -> 约 95.7 ~ 104.5
        self.assertLess(point["lower"], 99.0)
        self.assertGreater(point["upper"], 101.0)

    def test_upper_is_never_below_price(self):
        records = _flat_records()
        points = [{"date": "2026-03-01", "price": 100.0, "lower": 99.0, "upper": 101.0}]
        for shrink in (0.0, 0.5, 0.9):
            result = _stabilize_points(
                records, points, anchor_price=100.0, shrink=shrink, sigma=0.02, k=2.2
            )
            self.assertGreaterEqual(result[0]["upper"], result[0]["price"])

    def test_shrink_pulls_price_toward_anchor(self):
        records = _flat_records()
        points = [{"date": "2026-03-01", "price": 130.0, "lower": 120.0, "upper": 140.0}]
        full = _stabilize_points(
            records, points, anchor_price=100.0, shrink=0.0, sigma=0.02, k=2.2
        )
        shrunk = _stabilize_points(
            records, points, anchor_price=100.0, shrink=0.9, sigma=0.02, k=2.2
        )
        self.assertLess(shrunk[0]["price"], full[0]["price"])
        self.assertGreater(shrunk[0]["price"], 100.0)

    def test_absurd_path_is_flagged(self):
        """离谱外推被包络拦下时必须留下标记，不能悄悄改数字。"""
        records = _flat_records()
        points = [{"date": "2026-03-01", "price": 500.0, "lower": 490.0, "upper": 510.0}]
        result = _stabilize_points(
            records, points, anchor_price=100.0, shrink=0.0, sigma=0.02, k=2.2
        )
        self.assertTrue(result[0].get("envelope_clipped"))
        self.assertLess(result[0]["price"], 200.0)

    def test_empty_points(self):
        self.assertEqual(_stabilize_points(_flat_records(), [], 100.0), [])


if __name__ == "__main__":
    unittest.main()
