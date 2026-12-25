"""主力阶段检测器的回归测试。

这些测试针对三个曾经真实存在的问题：
  1. 置信度公式饱和 —— score=1.4 和 1.8 都输出 0.92，失去分辨能力；
  2. 派发阶段召回率 0% —— 量比阈值 1.35 在真实派发期从不成立；
  3. 震荡期被白送吸筹分 —— 「价格横盘」是独立加分项，而震荡期必然横盘。

每个测试都写得能失败：如果以后有人把打分改回硬阈值或独立加分，测试会红。
"""

import os
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.data import MarketRecord
from cs_quant.market_maker import (
    ABSORB,
    DISTRIBUTE,
    MARKDOWN,
    MARKUP,
    QUIET,
    QUIET_THRESHOLD,
    analyze_main_force_layout,
)


def build(
    *,
    days: int = 160,
    price_path=None,
    supply_path=None,
    volume_path=None,
) -> list[MarketRecord]:
    """构造可控的合成序列。三条曲线分别注入，便于隔离被测变量。"""
    start = date(2026, 1, 1)
    records = []
    for index in range(days):
        price = price_path(index) if price_path else 100.0
        supply = supply_path(index) if supply_path else 500.0
        volume = volume_path(index) if volume_path else supply * 0.01
        records.append(
            MarketRecord(
                item_id="Test | Item (Field-Tested)",
                date=start + timedelta(days=index),
                price=price,
                volume=volume,
                supply=supply,
                rarity="Covert",
                sentiment=0.0,
                steam_index=100.0,
            )
        )
    return records


class ConfidenceTests(unittest.TestCase):
    def test_confidence_is_not_pinned_to_ceiling(self):
        """不同强度的信号必须给出不同的置信度。

        旧公式 min(0.92, ... + min(len(evidence),5)*0.035) 只要触发一条规则
        就顶到 0.92，实测 41% 的样本钉在上限，且那一档命中率最低（38.9%）。
        """
        strong = analyze_main_force_layout(
            build(
                price_path=lambda i: 100.0 * (1.012 ** max(0, i - 100)),
                supply_path=lambda i: 500.0 * (0.9995 ** i),
                volume_path=lambda i: 12.0 if i > 100 else 5.0,
            )
        )
        weak = analyze_main_force_layout(
            build(
                price_path=lambda i: 100.0 * (1.0003 ** i),
                supply_path=lambda i: 500.0 * (0.99998 ** i),
                volume_path=lambda i: 5.0,
            )
        )
        self.assertNotAlmostEqual(strong.confidence, weak.confidence, places=3)
        self.assertLessEqual(strong.confidence, 0.90)
        self.assertGreaterEqual(weak.confidence, 0.24)

    def test_confidence_within_bounds_for_degenerate_input(self):
        layout = analyze_main_force_layout(build(price_path=lambda i: 100.0))
        self.assertGreaterEqual(layout.confidence, 0.24)
        self.assertLessEqual(layout.confidence, 0.90)


class DistributionTests(unittest.TestCase):
    def test_distribution_detected_without_volume_threshold(self):
        """派发必须能在「成交温和」时被识别。

        旧规则要求 volume_ratio_7d_30d > 1.35，而实测真实派发期该比值中位数
        只有 1.05（它天然贴着 1.0），导致派发召回率恒为 0%。
        派发真正的痕迹是「中期涨幅还在、短期推不动、供给开始回流」。
        """
        records = build(
            # 中期上涨 40%，在最近 7 日走平（派发的定义要求 30 日涨幅仍可观，
            # 所以涨价段必须贴近观察点，不能早早结束）。
            price_path=lambda i: 100.0
            if i <= 100
            else 100.0 * (1.40 ** ((i - 100) / 52.0))
            if i <= 152
            else 140.0,
            # 供给由持续下降转为回升
            supply_path=lambda i: 500.0 * (0.998 ** min(i, 120)) * (1.0015 ** max(0, i - 120)),
            volume_path=lambda i: 6.0,
        )
        layout = analyze_main_force_layout(records)
        self.assertEqual(layout.phase, DISTRIBUTE)
        self.assertIn("momentum_decel", layout.metrics)

    def test_markup_and_distribution_are_separated_by_supply(self):
        """拉升与派发的分水岭是供给方向，不是成交量大小。"""
        rising_supply_down = build(
            price_path=lambda i: 100.0 * (1.010 ** max(0, i - 110)),
            supply_path=lambda i: 500.0 * (0.9990 ** i),
            volume_path=lambda i: 8.0,
        )
        self.assertEqual(analyze_main_force_layout(rising_supply_down).phase, MARKUP)

        rising_supply_up = build(
            price_path=lambda i: 100.0 * (1.010 ** max(0, i - 110)),
            supply_path=lambda i: 500.0 * (1.0012 ** max(0, i - 110)),
            volume_path=lambda i: 8.0,
        )
        self.assertNotEqual(analyze_main_force_layout(rising_supply_up).phase, MARKUP)


class QuietTests(unittest.TestCase):
    def test_flat_price_without_supply_drop_is_quiet(self):
        """横盘本身不能构成吸筹理由。

        旧实现里「30 日价格横盘」是独立加分项，而震荡期必然横盘，
        等于给每个震荡日白送一分，实测震荡期误报率达 39%。
        吸筹的定义是「一边横盘、一边有人吸筹码」，必须是乘积关系。
        """
        layout = analyze_main_force_layout(build(price_path=lambda i: 100.0))
        self.assertEqual(layout.phase, QUIET)

    def test_absorb_requires_supply_contraction(self):
        records = build(
            price_path=lambda i: 100.0,
            supply_path=lambda i: 500.0 * (0.997 ** i),
            volume_path=lambda i: 9.0,
        )
        layout = analyze_main_force_layout(records)
        self.assertEqual(layout.phase, ABSORB)
        self.assertLess(layout.metrics["supply_change_14d"], 0)

    def test_markdown_detected_on_sharp_drop(self):
        records = build(
            price_path=lambda i: 100.0 if i <= 145 else 100.0 * (0.985 ** (i - 145)),
            supply_path=lambda i: 500.0 * (1.004 ** max(0, i - 145)),
            volume_path=lambda i: 9.0,
        )
        self.assertEqual(analyze_main_force_layout(records).phase, MARKDOWN)


class MetricTests(unittest.TestCase):
    def test_volume_expansion_uses_long_baseline(self):
        """放量必须对长期基线度量，否则「持续放量」会被读成「没放量」。"""
        records = build(
            price_path=lambda i: 100.0,
            volume_path=lambda i: 10.0 if i >= 100 else 3.0,
        )
        layout = analyze_main_force_layout(records)
        self.assertGreater(layout.metrics["volume_expansion_7d_60d"], 1.5)
        # 同一段数据里，7/30 量比必然小于放量倍数，因为 30 日基线已被抬高
        self.assertLess(
            layout.metrics["volume_ratio_7d_30d"],
            layout.metrics["volume_expansion_7d_60d"],
        )

    def test_metrics_contract_is_stable(self):
        """API 与前端依赖这些键，不能悄悄改名。"""
        layout = analyze_main_force_layout(build())
        for key in (
            "change_7d",
            "change_30d",
            "volume_ratio_7d_30d",
            "volume_expansion_7d_60d",
            "supply_change_14d",
            "supply_change_30d",
            "turnover_proxy",
            "volatility_30d",
            "score_margin",
        ):
            self.assertIn(key, layout.metrics)


class RobustnessTests(unittest.TestCase):
    def test_short_history_does_not_crash(self):
        records = build(days=20, price_path=lambda i: 100.0 + i)
        layout = analyze_main_force_layout(records)
        self.assertTrue(layout.phase)
        self.assertGreaterEqual(layout.confidence, 0.24)

    def test_quiet_threshold_is_respected(self):
        layout = analyze_main_force_layout(build(price_path=lambda i: 100.0))
        if layout.phase == QUIET:
            self.assertLessEqual(layout.score, QUIET_THRESHOLD + 1e-9)


if __name__ == "__main__":
    unittest.main()
