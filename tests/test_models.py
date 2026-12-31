import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.data import group_by_item
from cs_quant.models import create_model, model_ids
from scripts.generate_sample_data import generate_records


class ModelSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        grouped = group_by_item(generate_records(days=180))
        cls.records = grouped["AK-47 | Redline (Field-Tested)"]

    def test_all_models_forecast_positive_prices(self):
        for model_id in model_ids():
            with self.subTest(model_id=model_id):
                model = create_model(model_id).fit(self.records)
                predictions = model.predict(7)
                self.assertEqual(len(predictions), 7)
                self.assertTrue(all(price > 0 for price in predictions))

    def test_forecast_points_include_bands(self):
        model = create_model("ensemble").fit(self.records)
        points = model.to_points(model.predict(5))
        self.assertEqual(len(points), 5)
        for point in points:
            self.assertLessEqual(point.lower, point.price)
            self.assertGreaterEqual(point.upper, point.price)


class NoCollapseRegressionTests(unittest.TestCase):
    """回归测试：多步路径不得坍缩或爆炸。

    修复前 KNN/SVR 在 14 步上跌了 19%（把预测价回填绝对价格特征），
    集成则因为累积收益被重复累加冲到 +18%。
    现在所有模型都在收益空间递推，且被波动率包络约束。
    """

    @classmethod
    def setUpClass(cls):
        grouped = group_by_item(generate_records(days=200))
        cls.records = grouped["AK-47 | Redline (Field-Tested)"]
        cls.anchor = cls.records[-1].price

    def _assert_reasonable(self, model_id: str, horizon: int = 14):
        model = create_model(model_id).fit(self.records)
        path = model.predict(horizon)
        total_move = abs(path[-1] / self.anchor - 1)
        # 波动率包络上限 55%，任何模型都不该越过。
        self.assertLess(total_move, 0.56, f"{model_id} 在 {horizon} 步内移动 {total_move:.1%}")
        return path

    def test_no_model_collapses(self):
        for model_id in model_ids():
            with self.subTest(model_id=model_id):
                self._assert_reasonable(model_id)

    def test_long_horizon_stays_bounded(self):
        for model_id in ("analog_p50", "huber_direct", "alpha_v3_curve", "ensemble", "direct_ridge"):
            with self.subTest(model_id=model_id):
                self._assert_reasonable(model_id, horizon=60)

    def test_mean_reversion_is_conservative_on_random_walk(self):
        """样例数据现在是干净随机漫步，AR(1) 必须拒绝启用，不能硬拟合。"""
        model = create_model("mean_reversion").fit(self.records)
        if abs(model.t_stat) < 2.58:
            self.assertFalse(model.enabled)
            path = model.predict(10)
            # 未启用时应退化为平坦随机漫步
            self.assertTrue(all(abs(value / self.anchor - 1) < 0.02 for value in path))

    def test_ensemble_path_is_stable(self):
        """集成不能因为成员分歧把路径推到荒谬位置。"""
        model = create_model("ensemble").fit(self.records)
        path = model.predict(30)
        sigma = model.recent_volatility()
        for previous, current in zip(path, path[1:]):
            self.assertLess(abs(current / previous - 1), max(6 * sigma, 0.12))


class FeatureScaleTests(unittest.TestCase):
    def test_features_are_scale_invariant(self):
        """同一形状、不同价位的序列应得到几乎相同的特征向量。

        早期特征包含绝对价格，导致低价饰品与高价饰品无法共享模型。
        """
        from cs_quant.features import feature_vector_from_history

        base = [100.0 * (1.005**index) for index in range(60)]
        scaled = [value * 37.0 for value in base]
        volumes = [100.0] * 60
        supplies = [1000.0] * 60

        left = feature_vector_from_history(base, volumes, supplies, 0.1, 101.0)
        right = feature_vector_from_history(scaled, volumes, supplies, 0.1, 101.0)

        for a, b in zip(left, right):
            self.assertAlmostEqual(a, b, places=6)


if __name__ == "__main__":
    unittest.main()
