"""校准模块的回归测试。

这里锁住的每一个断言，都对应一次真实踩过的坑。
准确率相关的 bug 有个共同特点：**改错了反而看起来更好**，
所以必须有测试钉死，否则下次重构会再犯一遍。
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.calibration import (
    MAX_SHRINK,
    PRIOR_K,
    estimate_k,
    interval_from_band,
    point_shrink,
)


class PointShrinkTests(unittest.TestCase):
    def test_no_evidence_collapses_to_random_walk(self):
        """没有任何样本外优势时，预测必须几乎退化为随机漫步。

        理由：在纯随机漫步序列上，最小化期望平方误差的解就是随机漫步本身。
        保留模型偏离等于用方差换一个不存在的收益。
        """
        self.assertAlmostEqual(point_shrink(0.0, 0.0), MAX_SHRINK, places=6)
        self.assertAlmostEqual(point_shrink(-1.5, 0.0), MAX_SHRINK, places=6)
        self.assertAlmostEqual(point_shrink(-3.0, -0.02), MAX_SHRINK, places=6)

    def test_significant_evidence_keeps_model_information(self):
        shrink = point_shrink(3.5, 0.05)
        self.assertLess(shrink, 0.05)
        self.assertGreaterEqual(shrink, 0.0)

    def test_shrink_decreases_monotonically_with_evidence(self):
        """证据越强，收缩越少——否则排序就失去意义。"""
        values = [point_shrink(t, 0.02) for t in (-1.0, 0.0, 1.0, 2.0, 3.0, 5.0)]
        for earlier, later in zip(values, values[1:]):
            self.assertGreaterEqual(earlier, later)

    def test_positive_edge_without_significance_still_shrinks_heavily(self):
        """edge 为正但 t 很小时，仍应大幅收缩。

        旧实现只看 skill_score，只要 MAPE 略好就大幅相信模型，
        而实测同一模型的 MAPE 变异系数达 50%~65%——
        这种"略好"绝大多数是噪声。
        """
        self.assertGreater(point_shrink(0.5, 0.04), 0.6)


class EstimateKTests(unittest.TestCase):
    def test_insufficient_samples_returns_prior(self):
        self.assertAlmostEqual(estimate_k([]), PRIOR_K, places=6)
        self.assertAlmostEqual(estimate_k([0.1, 0.2, 0.3]), PRIOR_K, places=6)

    def test_small_sample_pulls_toward_prior(self):
        """小样本必须被先验拉住。

        这是最危险的一类 bug：第 1 折后只有 14 个样本，
        直接取 q90 会得到 0.0120（真实约 0.0255），
        实测覆盖率瞬间掉到 28.6%。区间看起来"精准"，实际一戳就破。
        """
        tiny = [1.0, 1.1, 0.9, 1.05, 0.95, 1.02, 0.98, 1.08]
        k = estimate_k(tiny)
        shortfall_from_prior = abs(k - PRIOR_K)
        shortfall_from_empirical = abs(k - 1.05)
        self.assertLess(shortfall_from_prior, shortfall_from_empirical)

    def test_large_sample_converges_to_empirical(self):
        """样本足够多时应收敛到实测分位数，而不是永远被先验钉住。"""
        # 构造一组绝对值恒为 3 的残差：q90 = 3
        many = [3.0 if i % 2 == 0 else -3.0 for i in range(600)]
        k = estimate_k(many)
        self.assertGreater(k, 2.8)
        self.assertLess(k, 3.2)

    def test_k_is_clamped_against_extreme_outliers(self):
        crazy = [100.0] + [0.01] * 99
        k = estimate_k(crazy)
        self.assertLessEqual(k, 6.0)
        self.assertGreater(k, 0.0)


class IntervalTests(unittest.TestCase):
    def test_interval_is_positive_and_symmetric_in_log_space(self):
        predicted = 100.0
        lower, upper = interval_from_band(predicted, 2.2, 0.02, 1)
        self.assertGreater(lower, 0.0)
        self.assertLess(lower, predicted)
        self.assertGreater(upper, predicted)
        # 对数尺度对称：几何均值应回到预测值附近
        self.assertAlmostEqual((lower * upper) ** 0.5, predicted, delta=predicted * 0.01)

    def test_interval_widens_with_horizon(self):
        """多步预测的不确定性应随 sqrt(step) 增长。"""
        widths = []
        for step in (1, 4, 9, 16):
            lower, upper = interval_from_band(100.0, 2.2, 0.02, step)
            widths.append(upper - lower)
        for earlier, later in zip(widths, widths[1:]):
            self.assertLess(earlier, later)

    def test_wider_k_gives_wider_interval(self):
        narrow = interval_from_band(100.0, 1.0, 0.02, 5)
        wide = interval_from_band(100.0, 3.0, 0.02, 5)
        self.assertGreater(wide[1] - wide[0], narrow[1] - narrow[0])

    def test_interval_scales_with_volatility(self):
        """波动率翻倍，带宽也应翻倍——这是适应波动率漂移的关键。"""
        low = interval_from_band(100.0, 2.2, 0.01, 5)
        high = interval_from_band(100.0, 2.2, 0.02, 5)
        self.assertGreater(high[1] - high[0], 1.5 * (low[1] - low[0]))

    def test_zero_price_is_handled(self):
        lower, upper = interval_from_band(0.0, 2.2, 0.02, 1)
        self.assertGreaterEqual(lower, 0.01)
        self.assertGreaterEqual(upper, lower)


if __name__ == "__main__":
    unittest.main()


class HorizonConsistencyTests(unittest.TestCase):
    """k 应当跨 horizon 大致一致——因为残差已按 sigma*sqrt(step) 归一化。

    如果 k 随 horizon 系统性漂移，说明归一化指数写错了（比如多步误差
    其实按线性而非开方增长）。实测本项目 p=0.494，接近 0.5，
    所以这里用较松的容差来捕捉"指数写错"这类结构性错误。
    """

    def test_band_growth_exponent_is_close_to_sqrt(self):
        from cs_quant.calibration import interval_from_band

        # 同一 k/sigma 下，第 16 步带宽应约为第 1 步的 4 倍
        def band(step):
            lower, upper = interval_from_band(100.0, 2.0, 0.02, step)
            # 对数带宽
            import math

            return math.log(upper / 100.0)

        self.assertAlmostEqual(band(16) / band(1), 4.0, delta=0.1)
        self.assertAlmostEqual(band(9) / band(1), 3.0, delta=0.1)
        self.assertAlmostEqual(band(4) / band(1), 2.0, delta=0.1)


class CoverageTargetTests(unittest.TestCase):
    """区间应当在真实数据上达到接近名义目标的覆盖率。

    这是整个校准模块存在的意义：报 90% 就必须真的覆盖 90%。
    旧实现固定 1.65σ 只有 81%~85%，这里断言至少 87%。
    """

    def test_empirical_coverage_reaches_target_on_real_data(self):
        from pathlib import Path

        from cs_quant.calibration import walk_forward_coverage
        from cs_quant.config import DEFAULT_DATA_FILE
        from cs_quant.data import group_by_item, load_market_data

        if not Path(DEFAULT_DATA_FILE).exists():
            self.skipTest("样例数据不存在")

        grouped = group_by_item(load_market_data(DEFAULT_DATA_FILE))
        names = sorted(grouped)[:3]
        coverages = []
        for name in names:
            result = walk_forward_coverage(grouped[name], "naive", horizon=14)
            if result["samples"] > 0:
                coverages.append(result["empirical_coverage"])
        if not coverages:
            self.skipTest("样本不足")

        average = sum(coverages) / len(coverages)
        self.assertGreaterEqual(
            average, 0.87, msg=f"实际覆盖率仅 {average:.1%}，低于 87%"
        )
        self.assertLessEqual(average, 0.98, msg="区间过宽，缺乏信息量")
