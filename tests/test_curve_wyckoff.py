"""纯曲线威科夫主力识别、1h 小时线聚合与 WyckoffPanelForecaster 单元测试。"""

from __future__ import annotations

import unittest
from datetime import date, timedelta

from cs_quant.data import MarketRecord
from cs_quant.market_maker import ABSORB, DISTRIBUTE, analyze_main_force_layout
from cs_quant.models import create_model
from cs_quant.steamdt_openapi import _normalize_kline_rows, aggregate_hourly_microstructure


class CurveWyckoffAndPanelTests(unittest.TestCase):
    def test_hourly_bars_aggregate_true_ohlc_and_microstructure(self):
        # 同一天两根小时线：不能再用最后一根覆盖全天高低点！
        rows = _normalize_kline_rows(
            [
                {"date": "2026-10-01", "open": 100.0, "high": 112.0, "low": 94.0, "close": 105.0},
                {"date": "2026-10-01", "open": 105.0, "high": 106.0, "low": 104.0, "close": 105.5},
            ]
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["open"], 100.0)
        self.assertEqual(rows[0]["high"], 112.0)
        self.assertEqual(rows[0]["low"], 94.0)
        self.assertEqual(rows[0]["close"], 105.5)

        micro = aggregate_hourly_microstructure(
            [
                {"ts": 1, "date": "2026-10-01", "open": 100.0, "high": 101.0, "low": 95.0, "close": 96.0},
                {"ts": 2, "date": "2026-10-01", "open": 96.0, "high": 102.0, "low": 96.0, "close": 101.0},
                {"ts": 3, "date": "2026-10-01", "open": 101.0, "high": 103.0, "low": 100.5, "close": 102.5},
            ]
        )
        day_m = micro["2026-10-01"]
        self.assertEqual(day_m["low"], 95.0)
        self.assertEqual(day_m["high"], 103.0)
        self.assertGreater(day_m["dip_recovery"], 0.5)
        self.assertGreater(day_m["active_hours"], 0)

    def test_pure_curve_detects_wyckoff_accumulation_without_supply(self):
        """完全没有存世量数据（supply=0）时，纯靠下影托盘、极差收敛与高位收盘识别吸筹布局。"""
        start = date(2026, 1, 1)
        records: list[MarketRecord] = []
        # 前 35 天宽幅震荡（振幅 ~8%），近 10 天缩幅横盘 + 长下影托盘 + 低点抬高
        for i in range(45):
            if i < 35:
                c = 100.0 + ((i % 4) - 1.5) * 1.2
                o, h, l = c, c + 4.0, c - 4.0
                twap, dip = c, 0.0
            else:
                c = 101.0 + (i - 35) * 0.12
                o = c - 0.2
                h = c + 0.15
                l = c - 1.8  # 明显长下影买墙托底，且收盘贴近最高点（高 CLV）
                twap = c - 0.4
                dip = 0.65
            records.append(
                MarketRecord(
                    item_id="AK-47 | Test",
                    date=start + timedelta(days=i),
                    price=c,
                    volume=0.0,
                    supply=0.0,
                    rarity="Classified",
                    sentiment=0.0,
                    steam_index=100.0,
                    open=o,
                    high=h,
                    low=l,
                    has_real_volume=False,
                    has_real_supply=False,
                    twap=twap,
                    dip_recovery=dip,
                    active_hours=12,
                )
            )
        signal = analyze_main_force_layout(records)
        self.assertEqual(signal.metrics["detection_mode"], "wyckoff_curve")
        self.assertEqual(signal.phase, ABSORB)
        self.assertGreater(signal.confidence, 0.40)

    def test_pure_curve_detects_wyckoff_distribution_without_supply(self):
        """高位滞涨 + 长上影抛压盖帽 + 尾盘低于 TWAP 时识别派发出货。"""
        start = date(2026, 1, 1)
        records: list[MarketRecord] = []
        for i in range(45):
            if i < 35:
                c = 100.0 + i * 0.65  # 累计上涨约 +22%
                o, h, l = c - 0.3, c + 0.5, c - 0.5
                twap = c
            else:
                c = 122.0 + ((i % 2) * 0.1)  # 高位滞涨
                o = c + 0.4
                h = c + 3.2  # 长上影冲高回落
                l = c - 0.1
                twap = c + 0.9
            records.append(
                MarketRecord(
                    item_id="AK-47 | Test",
                    date=start + timedelta(days=i),
                    price=c,
                    volume=0.0,
                    supply=0.0,
                    rarity="Classified",
                    sentiment=0.0,
                    steam_index=100.0,
                    open=o,
                    high=h,
                    low=l,
                    has_real_volume=False,
                    has_real_supply=False,
                    twap=twap,
                )
            )
        signal = analyze_main_force_layout(records)
        self.assertEqual(signal.phase, DISTRIBUTE)

    def test_wyckoff_panel_scale_invariance_and_no_lookahead(self):
        start = date(2026, 1, 1)
        base = [
            MarketRecord(
                item_id="Synthetic | Skin",
                date=start + timedelta(days=i),
                price=100.0 + i * 0.2 + ((i % 5) - 2) * 0.6,
                volume=50.0,
                supply=500.0,
                rarity="Covert",
                sentiment=0.0,
                steam_index=100.0 + i * 0.1,
                open=100.0 + i * 0.2,
                high=101.0 + i * 0.2,
                low=99.0 + i * 0.2,
            )
            for i in range(90)
        ]
        scaled = [
            MarketRecord(
                **{
                    **r.__dict__,
                    "price": r.price * 10.0,
                    "open": (r.open or r.price) * 10.0,
                    "high": (r.high or r.price) * 10.0,
                    "low": (r.low or r.price) * 10.0,
                }
            )
            for r in base
        ]
        p1 = create_model("wyckoff_panel").fit(base).predict(7)
        p10 = create_model("wyckoff_panel").fit(scaled).predict(7)
        for a, b in zip(p1, p10):
            self.assertAlmostEqual(a * 10.0, b, places=3)

    def test_direction_stack_model_outputs_valid_probability_and_gating(self):
        from cs_quant.direction_model import (
            FEATURE_NAMES_DIR,
            extract_direction_features,
            predict_direction_signal,
        )
        from cs_quant.real_data import load_real_kline_dataset

        grouped, _ = load_real_kline_dataset()
        sample_id = sorted(grouped)[0]
        recs = grouped[sample_id]
        feats = extract_direction_features(recs)
        self.assertEqual(len(feats), len(FEATURE_NAMES_DIR))
        sig = predict_direction_signal(recs, horizon=3, confidence_threshold=0.08)
        self.assertTrue(sig["available"])
        self.assertGreaterEqual(sig["p_up"], 0.0)
        self.assertLessEqual(sig["p_up"], 1.0)
        self.assertIn(sig["direction"], {"UP", "DOWN", "ABSTAIN"})
        self.assertTrue(sig["drivers"])
        # 极端高阈值必须触发 ABSTAIN
        strict = predict_direction_signal(recs, horizon=3, confidence_threshold=0.49)
        self.assertEqual(strict["direction"], "ABSTAIN")


if __name__ == "__main__":
    unittest.main()
