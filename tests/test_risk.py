"""风险模块测试。

重点锁住三个容易写错的地方：

1. **波动率随持有期按平方根放大**，不是线性放大。
   线性放大会把 14 天风险高估 3.7 倍（14/√14），仓位随之被压到 1/3.7，
   等于系统性放弃仓位。这是量化里最常见的单位错误之一。

2. **概率必须落在 [0,1] 且随波动率单调递减**。
   波动越大，成本相对越不致命，覆盖概率越高——方向不能反。

3. **仓位与波动率成反比且有上限**。
   没有上限的话，一个几乎不动的标的会算出 200% 仓位，等于加杠杆。
"""

from __future__ import annotations

import sys
from math import sqrt
from pathlib import Path
from unittest import TestCase, main

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.costs import DEFAULT_COST_MODEL
from cs_quant.risk import (
    DEFAULT_MAX_POSITION,
    DEFAULT_RISK_BUDGET,
    assess,
    ewma_volatility,
    horizon_volatility,
    prob_clear_cost,
    risk_level,
    suggested_position,
    summarize,
)


def _series(prices: list[float]) -> list[float]:
    return list(prices)


class VolatilityTests(TestCase):
    def test_horizon_scales_by_sqrt_not_linear(self) -> None:
        """H 天波动 = 日波动 × sqrt(H)。用 H 会高估 3.7 倍。"""
        daily = 0.02
        self.assertAlmostEqual(horizon_volatility(daily, 14), daily * sqrt(14), places=9)
        self.assertAlmostEqual(horizon_volatility(daily, 1), daily, places=9)
        # 明确区分于线性放大
        self.assertNotAlmostEqual(horizon_volatility(daily, 14), daily * 14, places=3)

    def test_horizon_vol_monotonic(self) -> None:
        vols = [horizon_volatility(0.02, h) for h in (1, 7, 14, 30, 60, 90)]
        self.assertEqual(vols, sorted(vols), "持有期越长，波动应越大")

    def test_ewma_reacts_to_volatility_change(self) -> None:
        """先平后剧烈波动，EWMA 必须显著上升。"""
        calm = [100.0 + (0.01 if i % 2 else -0.01) for i in range(60)]
        wild = calm + [100.0 + (5.0 if i % 2 else -5.0) for i in range(20)]
        self.assertGreater(ewma_volatility(wild), ewma_volatility(calm) * 5)

    def test_ewma_handles_short_series(self) -> None:
        """数据不足时必须返回 0 而不是抛错。"""
        self.assertEqual(ewma_volatility([]), 0.0)
        self.assertEqual(ewma_volatility([100.0]), 0.0)

    def test_ewma_ignores_non_positive_prices(self) -> None:
        """价格为 0 或负数时不能产生 log 域异常。"""
        vol = ewma_volatility([100.0, 0.0, 102.0, -5.0, 103.0])
        self.assertGreaterEqual(vol, 0.0)


class ProbClearCostTests(TestCase):
    def test_bounds(self) -> None:
        for vol in (0.001, 0.01, 0.05, 0.2, 1.0):
            p = prob_clear_cost(vol, 0.049)
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_decreasing_in_cost(self) -> None:
        """成本越高，越难覆盖。"""
        vol = 0.07
        p_low = prob_clear_cost(vol, 0.01)
        p_high = prob_clear_cost(vol, 0.10)
        self.assertGreater(p_low, p_high)

    def test_increasing_in_volatility(self) -> None:
        """波动越大，成本相对越不致命，覆盖概率越高。方向不能反。"""
        p_low_vol = prob_clear_cost(0.02, 0.049)
        p_high_vol = prob_clear_cost(0.15, 0.049)
        self.assertGreater(p_high_vol, p_low_vol)

    def test_zero_vol_returns_zero(self) -> None:
        """没有波动就不可能覆盖成本。"""
        self.assertEqual(prob_clear_cost(0.0, 0.049), 0.0)

    def test_matches_normal_cdf(self) -> None:
        """P(r>c) 在零漂移下应等于 1-Φ(c/σ)。"""
        from statistics import NormalDist

        vol, cost = 0.08, 0.049
        expected = 1 - NormalDist().cdf(cost / vol)
        self.assertAlmostEqual(prob_clear_cost(vol, cost), expected, places=9)

    def test_never_reaches_half_for_typical_vol(self) -> None:
        """4.9% 成本下，即使 15% 的波动，覆盖概率也远低于 50%。

        这是本项目的核心事实：成本太高，靠运气赢不了。
        """
        self.assertLess(prob_clear_cost(0.15, 0.049), 0.40)


class PositionTests(TestCase):
    def test_inverse_to_volatility(self) -> None:
        """未触上限时，仓位与波动严格成反比。

        注意必须放开上限再测：默认 max_position=0.25 时，
        低波动标的会被截断，比值就不再是 4 倍了。
        """
        low = suggested_position(0.03, max_position=1.0)
        high = suggested_position(0.12, max_position=1.0)
        self.assertGreater(low, high, "波动越大，仓位应越小")
        self.assertAlmostEqual(low / high, 4.0, places=2)

    def test_capped_by_max(self) -> None:
        """近乎不动的标的不能算出超过上限的仓位。"""
        pos = suggested_position(0.0001)
        self.assertLessEqual(pos, DEFAULT_MAX_POSITION)
        self.assertAlmostEqual(pos, DEFAULT_MAX_POSITION, places=9)

    def test_zero_vol_gives_zero_position(self) -> None:
        self.assertEqual(suggested_position(0.0), 0.0)

    def test_position_risk_equals_budget_when_uncapped(self) -> None:
        """未触上限时，仓位 × 波动应恰好等于风险预算。"""
        vol = 0.10
        pos = suggested_position(vol, risk_budget=0.01, max_position=0.5)
        self.assertAlmostEqual(pos * vol, 0.01, places=9)


class RiskLevelTests(TestCase):
    def test_thresholds(self) -> None:
        self.assertEqual(risk_level(0.01), "低")
        self.assertEqual(risk_level(0.05), "中")
        self.assertEqual(risk_level(0.20), "高")


class AssessTests(TestCase):
    def test_full_assessment(self) -> None:
        prices = _series([100.0 + 0.5 * (i % 5) for i in range(80)])
        result = assess("test-item", prices, 14, DEFAULT_COST_MODEL)
        self.assertEqual(result.item_id, "test-item")
        self.assertEqual(result.horizon, 14)
        self.assertAlmostEqual(result.cost_rate, DEFAULT_COST_MODEL.breakeven_move(14), places=4)
        self.assertGreater(result.horizon_vol, 0)
        self.assertGreaterEqual(result.prob_clear_cost, 0.0)
        self.assertLessEqual(result.prob_clear_cost, 1.0)
        self.assertLessEqual(result.suggested_position, DEFAULT_MAX_POSITION)
        self.assertIn(result.risk_level, {"低", "中", "高"})

    def test_empty_series_does_not_crash(self) -> None:
        result = assess("empty", [], 14, DEFAULT_COST_MODEL)
        self.assertEqual(result.horizon_vol, 0.0)
        self.assertEqual(result.prob_clear_cost, 0.0)
        self.assertEqual(result.suggested_position, 0.0)

    def test_required_sigma_matches_definition(self) -> None:
        prices = _series([100.0 + 0.5 * (i % 5) for i in range(80)])
        result = assess("test-item", prices, 14, DEFAULT_COST_MODEL)
        expected = result.cost_rate / result.horizon_vol
        self.assertAlmostEqual(result.required_sigma, expected, places=2)


class SummarizeTests(TestCase):
    def test_empty(self) -> None:
        result = summarize([])
        self.assertEqual(result["count"], 0)

    def test_verdict_warns_when_hopeless(self) -> None:
        """绝大多数标的覆盖不了成本时，结论必须说「不是入场时机」。"""
        prices = _series([100.0 + 0.01 * (i % 3) for i in range(80)])
        assessments = [assess(f"i{i}", prices, 14, DEFAULT_COST_MODEL) for i in range(10)]
        result = summarize(assessments)
        self.assertEqual(result["count"], 10)
        self.assertLess(result["median_prob_clear_cost"], 0.30)
        self.assertIn("不是入场时机", result["verdict"])


if __name__ == "__main__":
    main()
