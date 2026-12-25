import os
import sys
import unittest
from datetime import date, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.costs import (
    CostModel,
    DEFAULT_COST_MODEL,
    PLATFORM_PRESETS,
    describe_cost_presets,
    get_cost_preset,
    net_expected_return,
)
from cs_quant.data import MarketRecord
from cs_quant.quality import check_quality


def _record(day: date, price: float, item_id: str = "AK-47 | Redline (Field-Tested)") -> MarketRecord:
    return MarketRecord(
        item_id=item_id,
        date=day,
        price=price,
        volume=100.0,
        supply=1000.0,
        rarity="Classified",
        sentiment=0.0,
        steam_index=100.0,
    )


class CostModelTests(unittest.TestCase):
    def test_round_trip_cost_matches_components(self):
        model = CostModel(fee_rate=0.025, half_spread=0.008, slippage=0.004)
        # 精确复利往返损耗：1 - (1 - 0.012)*(1 - 0.025) / (1 + 0.012)
        expected_exact = 1.0 - (1.0 - 0.012) * (1.0 - 0.025) / (1.0 + 0.012)
        self.assertAlmostEqual(model.round_trip_rate, expected_exact, places=6)
        self.assertAlmostEqual(model.round_trip_linear_approx, 0.049, places=6)
        # 保本涨幅精确解大于零涨幅损耗
        self.assertGreater(model.breakeven_move(0), model.round_trip_rate)
        # 在保本涨幅处净收益恰好为 0
        be = model.breakeven_move(14)
        self.assertAlmostEqual(model.net_return(be, 14), 0.0, places=9)

    def test_platform_presets_and_trade_lock(self):
        presets = describe_cost_presets()
        self.assertGreaterEqual(len(presets), 5)
        self.assertLess(get_cost_preset("youpin").round_trip_rate, get_cost_preset("steam").round_trip_rate)
        self.assertEqual(get_cost_preset("buff").trade_lock_days, 7)
        self.assertEqual(get_cost_preset("buff").effective_holding_days(2), 7)
        self.assertEqual(get_cost_preset("buff").effective_holding_days(14), 14)

    def test_small_gain_is_consumed_by_cost(self):
        """+3% 的毛收益在 4.9% 往返成本下必须是亏的。"""
        self.assertLess(net_expected_return(0.03, 14), 0)

    def test_large_gain_survives_cost(self):
        self.assertGreater(net_expected_return(0.15, 14), 0.09)

    def test_required_return_grows_with_horizon(self):
        model = CostModel(capital_rate_annual=0.12)
        self.assertGreater(model.required_return(60), model.required_return(1))


class QualityTests(unittest.TestCase):
    def _series(self, prices: list[float], start: date, gap_at: int | None = None):
        records = []
        day = start
        for index, price in enumerate(prices):
            if gap_at is not None and index == gap_at:
                day += timedelta(days=3)  # 制造缺口
            records.append(_record(day, price))
            day += timedelta(days=1)
        return records

    def test_duplicate_dates_are_deduped(self):
        start = date(2026, 1, 1)
        records = self._series([100.0] * 40, start)
        records.append(_record(start + timedelta(days=39), 111.0))
        cleaned, quality = check_quality(records, as_of=start + timedelta(days=39))

        self.assertEqual(quality.duplicates, 1)
        self.assertEqual(len(cleaned), 40)
        self.assertEqual(cleaned[-1].price, 111.0)  # 保留最新一条

    def test_non_positive_price_removed(self):
        start = date(2026, 1, 1)
        records = self._series([100.0] * 38 + [0.0, 102.0], start)
        cleaned, quality = check_quality(records, as_of=start + timedelta(days=40))

        self.assertEqual(quality.non_positive_prices, 1)
        self.assertTrue(all(row.price > 0 for row in cleaned))

    def test_stale_data_detected(self):
        start = date(2026, 1, 1)
        records = self._series([100.0] * 40, start)
        last = start + timedelta(days=39)
        _, quality = check_quality(records, as_of=last + timedelta(days=30))

        self.assertEqual(quality.stale_days, 30)
        self.assertFalse(quality.usable)
        self.assertTrue(any("停更" in warning for warning in quality.warnings))

    def test_jump_detected(self):
        start = date(2026, 1, 1)
        prices = [100.0] * 20 + [200.0] + [200.0] * 20
        records = self._series(prices, start)
        _, quality = check_quality(records, as_of=start + timedelta(days=40))

        self.assertTrue(quality.jumps)

    def test_clean_series_is_usable(self):
        start = date(2026, 1, 1)
        prices = [100.0 + index * 0.1 for index in range(80)]
        records = self._series(prices, start)
        _, quality = check_quality(records, as_of=start + timedelta(days=79))

        self.assertTrue(quality.usable)
        self.assertGreater(quality.score, 0.8)
        self.assertEqual(quality.missing_days, 0)


if __name__ == "__main__":
    unittest.main()
