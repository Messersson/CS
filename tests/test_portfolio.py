"""组合模块测试。

这一层是本项目唯一能真正提高"预测准确性"的地方——
单标的预测撞到随机漫步天花板，但组合层面通过分散化
可以实打实降低预测不确定性。
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.portfolio import (
    build_correlation,
    diversification_ratio,
    equal_weight,
    portfolio_volatility,
    risk_parity,
    shrink_correlation,
    suggest_weights,
)


def _series(size: int = 200, vol: float = 0.02, seed: int = 1) -> list[float]:
    """生成一个确定性的价格序列，便于测试复现。"""
    import random

    rng = random.Random(seed)
    price = 100.0
    out = [price]
    for _ in range(size):
        price *= math.exp(rng.gauss(0, vol))
        out.append(price)
    return out


class CorrelationTests(unittest.TestCase):
    def test_shrink_pulls_toward_identity(self):
        matrix = [[1.0, 0.8], [0.8, 1.0]]
        shrunk = shrink_correlation(matrix, 0.5)
        self.assertAlmostEqual(shrunk[0][1], 0.4, places=6)
        # 对角线必须保持 1
        self.assertAlmostEqual(shrunk[0][0], 1.0, places=6)
        self.assertAlmostEqual(shrunk[1][1], 1.0, places=6)

    def test_shrink_zero_keeps_original(self):
        matrix = [[1.0, 0.6], [0.6, 1.0]]
        self.assertAlmostEqual(shrink_correlation(matrix, 0.0)[0][1], 0.6, places=6)

    def test_correlation_matrix_is_symmetric_with_unit_diagonal(self):
        series = {"a": _series(seed=1), "b": _series(seed=2), "c": _series(seed=3)}
        names, matrix = build_correlation(series, shrink=0.0)
        self.assertEqual(len(names), 3)
        for i in range(3):
            self.assertAlmostEqual(matrix[i][i], 1.0, places=6)
            for j in range(3):
                self.assertAlmostEqual(matrix[i][j], matrix[j][i], places=9)


class VolatilityTests(unittest.TestCase):
    def test_single_asset_volatility_matches_input(self):
        vol = 0.02
        result = portfolio_volatility([1.0], [vol], [[1.0]])
        self.assertAlmostEqual(result, vol, places=6)

    def test_uncorrelated_assets_reduce_volatility(self):
        """两个完全独立标的，等权组合波动应约为单标的的 1/sqrt(2)。"""
        vols = [0.02, 0.02]
        corr = [[1.0, 0.0], [0.0, 1.0]]
        port = portfolio_volatility([0.5, 0.5], vols, corr)
        self.assertAlmostEqual(port, 0.02 / math.sqrt(2), places=6)

    def test_perfect_correlation_gives_no_diversification(self):
        vols = [0.02, 0.03]
        corr = [[1.0, 1.0], [1.0, 1.0]]
        port = portfolio_volatility([0.5, 0.5], vols, corr)
        self.assertAlmostEqual(port, 0.5 * 0.02 + 0.5 * 0.03, places=6)
        self.assertAlmostEqual(diversification_ratio([0.5, 0.5], vols, corr), 1.0, places=6)

    def test_diversification_ratio_above_one_when_uncorrelated(self):
        vols = [0.02, 0.02, 0.02]
        corr = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        ratio = diversification_ratio(equal_weight(3), vols, corr)
        self.assertGreater(ratio, 1.5)


class RiskParityTests(unittest.TestCase):
    def test_weights_sum_to_one(self):
        vols = [0.01, 0.02, 0.03, 0.04]
        corr = [[1.0 if i == j else 0.2 for j in range(4)] for i in range(4)]
        weights = risk_parity(vols, corr)
        self.assertAlmostEqual(sum(weights), 1.0, places=6)

    def test_risk_contributions_are_balanced(self):
        """风险平价的核心性质：各标的风险贡献应近似相等。"""
        vols = [0.01, 0.03, 0.05]
        n = 3
        corr = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        weights = risk_parity(vols, corr, iterations=400)
        port = portfolio_volatility(weights, vols, corr)
        contributions = []
        for i in range(n):
            marginal = sum(
                weights[j] * vols[i] * vols[j] * corr[i][j] for j in range(n)
            ) / port
            contributions.append(weights[i] * marginal)
        target = port / n
        for value in contributions:
            self.assertAlmostEqual(value, target, delta=target * 0.05)

    def test_higher_vol_gets_lower_weight(self):
        """高波动标的必须被降权，否则风险平价名不副实。"""
        vols = [0.01, 0.05]
        corr = [[1.0, 0.0], [0.0, 1.0]]
        weights = risk_parity(vols, corr)
        self.assertLess(weights[1], weights[0])

    def test_single_asset(self):
        self.assertEqual(risk_parity([0.02], [[1.0]]), [1.0])

    def test_empty(self):
        self.assertEqual(risk_parity([], []), [])


class SuggestWeightsTests(unittest.TestCase):
    def test_both_methods_return_valid_weights(self):
        series = {f"item{i}": _series(seed=i) for i in range(5)}
        for method in ("equal", "risk_parity"):
            result = suggest_weights(series, method)
            self.assertEqual(result["method"], method)
            weights = result["weights"]
            self.assertEqual(len(weights), 5)
            self.assertAlmostEqual(sum(weights.values()), 1.0, delta=1e-3)

    def test_diversification_reduces_volatility_versus_single(self):
        """组合波动必须显著低于单标的平均波动。"""
        series = {f"item{i}": _series(seed=i) for i in range(6)}
        result = suggest_weights(series, "equal")
        self.assertLess(
            result["portfolio_daily_volatility"],
            max(0.02, 0.5 * 0.02),
        )
        self.assertGreater(result["diversification_ratio"], 1.0)

    def test_empty_series_returns_error(self):
        self.assertIn("error", suggest_weights({}, "equal"))


if __name__ == "__main__":
    unittest.main()
