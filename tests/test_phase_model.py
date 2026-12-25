"""学习式主力阶段模型的回归测试。

这些测试锁定四件事，任何一件失守都意味着模型不可信：

  1. **不使用未来数据**：特征只在 records[:t+1] 上计算，
     改动未来价格不得影响当下的判断。
  2. **样本不足时拒绝训练**：小样本学出来的权重是噪声，宁可退回规则。
  3. **置信度校准后必须单调**：模型说更有把握时，实测准确率必须更高。
  4. **模型缺失时系统仍可用**：规则兜底不能因为模型文件丢失而崩溃。
"""

import json
import os
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.data import MarketRecord
from cs_quant.market_maker import (
    analyze_main_force_layout,
    learned_layout,
    load_phase_model,
)
from cs_quant.phase_model import (
    FEATURE_NAMES,
    PHASES,
    PhaseModel,
    extract_features,
    train_phase_model,
)


def build_series(days: int = 200, drift: float = 0.0, seed: int = 0) -> list[MarketRecord]:
    import random

    rng = random.Random(seed)
    start = date(2026, 1, 1)
    price = 100.0
    supply = 500.0
    out = []
    for index in range(days):
        price *= 1 + drift + rng.gauss(0, 0.012)
        supply *= 1 + rng.gauss(0, 0.002)
        out.append(
            MarketRecord(
                item_id="T | X (Field-Tested)",
                date=start + timedelta(days=index),
                price=max(price, 1.0),
                volume=max(supply * 0.01 * (1 + rng.gauss(0, 0.15)), 1.0),
                supply=max(supply, 30.0),
                rarity="Covert",
                sentiment=0.0,
                steam_index=100.0,
            )
        )
    return out


class NoLookaheadTests(unittest.TestCase):
    def test_features_ignore_future_bars(self):
        """改动未来价格不得影响当前特征。这是最容易犯也最致命的错误。"""
        records = build_series(180)
        cut = 150
        feats_a = extract_features(records, cut)

        tampered = records[: cut + 1] + [
            MarketRecord(
                item_id=r.item_id,
                date=r.date,
                price=r.price * 3.0,
                volume=r.volume * 5.0,
                supply=r.supply * 0.4,
                rarity=r.rarity,
                sentiment=r.sentiment,
                steam_index=r.steam_index,
            )
            for r in records[cut + 1 :]
        ]
        feats_b = extract_features(tampered, cut)
        self.assertEqual(feats_a, feats_b)

    def test_short_history_returns_none(self):
        records = build_series(30)
        self.assertIsNone(extract_features(records, len(records) - 1))


class TrainingGuardTests(unittest.TestCase):
    def test_refuses_to_train_on_tiny_sample(self):
        x = np.random.default_rng(0).normal(size=(50, len(FEATURE_NAMES)))
        y = np.zeros(50, dtype=int)
        model, metrics = train_phase_model(x, y)
        self.assertIsNone(model)
        self.assertEqual(metrics["reason"], "insufficient_samples")

    def test_refuses_when_a_class_is_rare(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(900, len(FEATURE_NAMES)))
        y = np.zeros(900, dtype=int)
        y[:3] = 1  # 某个类别只有 3 个样本
        model, metrics = train_phase_model(x, y)
        self.assertIsNone(model)
        self.assertEqual(metrics["reason"], "class_too_small")


class CalibrationTests(unittest.TestCase):
    def test_calibrator_is_monotonic(self):
        """校准表必须单调不减，否则「更有把握」反而更不准。"""
        model = PhaseModel(
            mean=[0.0] * len(FEATURE_NAMES),
            scale=[1.0] * len(FEATURE_NAMES),
            weights=[[0.0] * len(PHASES) for _ in FEATURE_NAMES],
            calibrator_x=[0.3, 0.5, 0.7, 0.9],
            calibrator_y=[0.35, 0.55, 0.72, 0.88],
        )
        values = [model.calibrate(p) for p in (0.1, 0.3, 0.4, 0.6, 0.8, 0.95, 1.0)]
        for a, b in zip(values, values[1:]):
            self.assertLessEqual(a, b, f"校准非单调: {values}")

    def test_uncalibrated_model_shrinks_confidence(self):
        """没有校准表时必须往 0.5 收缩，不能直接信任 softmax 概率。"""
        model = PhaseModel(
            mean=[0.0] * len(FEATURE_NAMES),
            scale=[1.0] * len(FEATURE_NAMES),
            weights=[[0.0] * len(PHASES) for _ in FEATURE_NAMES],
        )
        self.assertLess(model.calibrate(1.0), 0.80)
        self.assertGreaterEqual(model.calibrate(0.0), 0.25)

    def test_predict_returns_valid_distribution(self):
        model = PhaseModel(
            mean=[0.0] * len(FEATURE_NAMES),
            scale=[1.0] * len(FEATURE_NAMES),
            weights=[[0.0] * len(PHASES) for _ in FEATURE_NAMES],
        )
        phase, conf, probs = model.predict([0.0] * len(FEATURE_NAMES))
        self.assertIn(phase, PHASES)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)
        self.assertGreaterEqual(conf, 0.0)


class PersistenceTests(unittest.TestCase):
    def test_roundtrip_through_json(self):
        model = PhaseModel(
            mean=[0.1] * len(FEATURE_NAMES),
            scale=[2.0] * len(FEATURE_NAMES),
            weights=[[0.5] * len(PHASES) for _ in FEATURE_NAMES],
            calibrator_x=[0.4, 0.8],
            calibrator_y=[0.5, 0.85],
            samples=1234,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            model.save(path)
            loaded = PhaseModel.load(path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.samples, 1234)
            feats = [0.2] * len(FEATURE_NAMES)
            self.assertAlmostEqual(
                model.probabilities(feats)[0], loaded.probabilities(feats)[0], places=9
            )

    def test_corrupt_file_returns_none_instead_of_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            self.assertIsNone(PhaseModel.load(path))

    def test_missing_file_returns_none(self):
        self.assertIsNone(load_phase_model(Path("does/not/exist.json")))


class FallbackTests(unittest.TestCase):
    def test_learned_layout_falls_back_without_model(self):
        records = build_series(160)
        rule = analyze_main_force_layout(records)
        result = learned_layout(records, None, rule)
        self.assertIs(result, rule)
        self.assertEqual(result.source, "rule")

    def test_learned_layout_overrides_when_model_present(self):
        records = build_series(160)
        # 把权重压在「波动率」上而不是「7 日收益」上：
        # 收益率有正有负，乘正权重后方向不确定，测试会变得不稳定。
        # 波动率恒为正，才能构造出确定的判断。
        vol_index = FEATURE_NAMES.index("volatility_30")
        weights = [[0.0] * len(PHASES) for _ in FEATURE_NAMES]
        weights[vol_index][PHASES.index("markdown")] = 200.0
        model = PhaseModel(
            mean=[0.0] * len(FEATURE_NAMES),
            scale=[1.0] * len(FEATURE_NAMES),
            weights=weights,
            calibrator_x=[0.2, 0.9],
            calibrator_y=[0.3, 0.9],
        )
        rule = analyze_main_force_layout(records)
        result = learned_layout(records, model, rule)
        self.assertEqual(result.source, "learned")
        self.assertEqual(result.phase, "砸盘下行")
        self.assertIsNotNone(result.probabilities)
        self.assertIn("model_agreement", result.metrics)
        # 数值指标必须原样保留，前端与交易计划都依赖它们
        self.assertIn("supply_change_14d", result.metrics)
        self.assertIn("volume_expansion_7d_60d", result.metrics)

    def test_disagreement_lowers_confidence(self):
        records = build_series(160)
        vol_index = FEATURE_NAMES.index("volatility_30")
        weights = [[0.0] * len(PHASES) for _ in FEATURE_NAMES]
        weights[vol_index][PHASES.index("markdown")] = 200.0
        model = PhaseModel(
            mean=[0.0] * len(FEATURE_NAMES),
            scale=[1.0] * len(FEATURE_NAMES),
            weights=weights,
            calibrator_x=[0.2, 0.9],
            calibrator_y=[0.3, 0.5],
        )
        rule = analyze_main_force_layout(records)
        result = learned_layout(records, model, rule)
        if result.phase != rule.phase:
            self.assertLessEqual(result.confidence, 0.5 * 0.85 + 1e-6)


if __name__ == "__main__":
    unittest.main()
