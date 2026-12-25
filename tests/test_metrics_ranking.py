import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.backtest import is_reliable, ranking_key
from cs_quant.metrics import (
    directional_accuracy,
    hit_rate_coverage,
    mape,
    path_directional_accuracy,
)


class MetricRegressionTests(unittest.TestCase):
    def test_flat_forecast_gets_no_direction_credit(self):
        """恒定预测不应因「每天都不跌」被算成高方向命中率。

        修复前 naive 在此类比较下能拿到 82%，直接污染模型排序。
        """
        actual = [100, 101, 102, 103, 104]
        flat = [100] * 5
        self.assertAlmostEqual(path_directional_accuracy(actual, flat), 0.5, places=6)
        self.assertAlmostEqual(hit_rate_coverage(actual, flat), 0.0, places=6)

    def test_matching_trend_scores_high(self):
        actual = [100, 102, 104, 106, 108]
        predicted = [100, 101.5, 103, 104.5, 106]
        self.assertEqual(path_directional_accuracy(actual, predicted), 1.0)

    def test_opposite_trend_scores_zero(self):
        actual = [100, 102, 104, 106, 108]
        predicted = [100, 98, 96, 94, 92]
        self.assertEqual(path_directional_accuracy(actual, predicted), 0.0)

    def test_directional_accuracy_skips_flat_predictions(self):
        """单步版本对零变化预测直接跳过，不产生虚假命中。"""
        previous = [100, 100]
        actual = [101, 99]
        predictions = [100, 100]
        self.assertEqual(directional_accuracy(previous, actual, predictions), 0.5)

    def test_mape_ignores_zero_actuals(self):
        self.assertAlmostEqual(mape([0.0, 100.0], [1.0, 101.0]), 0.01, places=6)


class RankingTests(unittest.TestCase):
    def test_invalid_model_never_ranks_first(self):
        """回测失败的模型（指标全 0）不能被排成最优。"""
        broken = {
            "mape": 0.0,
            "directional_accuracy": 0.0,
            "valid": 0.0,
            "sample_count": 0.0,
            "folds": 0.0,
        }
        honest = {
            "mape": 0.04,
            "directional_accuracy": 0.55,
            "valid": 1.0,
            "sample_count": 60.0,
            "folds": 8.0,
        }

        self.assertFalse(is_reliable(broken))
        self.assertTrue(is_reliable(honest))
        self.assertLess(ranking_key(honest)[:2], ranking_key(broken)[:2])

    def test_low_sample_is_not_reliable(self):
        metrics = {
            "mape": 0.01,
            "directional_accuracy": 0.9,
            "valid": 1.0,
            "sample_count": 5.0,
            "folds": 8.0,
        }
        self.assertFalse(is_reliable(metrics))
        self.assertEqual(ranking_key(metrics)[0], 1)

    def test_too_few_folds_is_not_reliable(self):
        """只有 1~2 折时无法估计折间波动，也就无法做显著性检验。

        实测：随机漫步 MAPE 的折间标准差是均值的 46%，
        2 折 28 个样本给出的排名基本是噪声。
        """
        metrics = {
            "mape": 0.04,
            "directional_accuracy": 0.6,
            "valid": 1.0,
            "sample_count": 112.0,
            "folds": 2.0,
        }
        self.assertFalse(is_reliable(metrics))
        self.assertEqual(ranking_key(metrics)[0], 1)

    def test_lower_mape_wins_among_reliable(self):
        better = {
            "mape": 0.02,
            "directional_accuracy": 0.55,
            "valid": 1.0,
            "sample_count": 60.0,
            "folds": 8.0,
        }
        worse = {
            "mape": 0.05,
            "directional_accuracy": 0.70,
            "valid": 1.0,
            "sample_count": 60.0,
            "folds": 8.0,
        }
        self.assertLess(ranking_key(better)[:2], ranking_key(worse)[:2])


class SignificanceTests(unittest.TestCase):
    """配对显著性检验是这次准确率改造的核心，必须有回归测试。"""

    def _metrics(self, **kwargs):
        base = {
            "mape": 0.030,
            "baseline_mape": 0.032,
            "directional_accuracy": 0.55,
            "valid": 1.0,
            "sample_count": 112.0,
            "folds": 8.0,
            "edge_t_stat": 3.0,
        }
        base.update(kwargs)
        return base

    def test_significant_edge_beats_baseline(self):
        from cs_quant.backtest import beats_baseline

        self.assertTrue(beats_baseline(self._metrics()))

    def test_insignificant_edge_does_not_beat_baseline(self):
        """平均 edge 好看但 t 不显著时，不能认为有预测力。

        这正是旧实现的漏洞：只看平均 edge，很容易被一两折的
        极端值撑起来。
        """
        from cs_quant.backtest import beats_baseline

        self.assertFalse(beats_baseline(self._metrics(edge_t_stat=1.2)))

    def test_naive_metrics_never_beat_baseline(self):
        """naive 与基准重合时 edge 恒为 0，必须判为没有优势。"""
        from cs_quant.backtest import beats_baseline

        metrics = self._metrics(mape=0.0336, baseline_mape=0.0336, edge_t_stat=0.0)
        self.assertFalse(beats_baseline(metrics))

    def test_negative_edge_does_not_beat_baseline(self):
        from cs_quant.backtest import beats_baseline

        metrics = self._metrics(mape=0.040, baseline_mape=0.032, edge_t_stat=3.0)
        self.assertFalse(beats_baseline(metrics))


if __name__ == "__main__":
    unittest.main()
