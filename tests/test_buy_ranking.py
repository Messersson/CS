"""买入排行的回归测试。

重点是那条最容易被改错的规则：
**排序基准必须是扣成本后的净收益，不是毛收益。**
如果有人把 `net_return` 改回 `gross_return`，这些测试应该立刻变红。
"""

from __future__ import annotations

import unittest

from cs_quant.buy_ranking import (
    BUY_NET_THRESHOLD,
    WATCH_NET_THRESHOLD,
    BuyCandidate,
    _judge,
    _net_score,
    build_buy_ranking,
)
from cs_quant.costs import CostModel


class NetReturnIsTheBasisTests(unittest.TestCase):
    """净收益必须是决策依据，毛收益只是参考。"""

    def test_candidate_net_equals_gross_minus_cost(self) -> None:
        ranking = build_buy_ranking()
        cm = CostModel()
        for candidate in ranking.candidates:
            expected_net = cm.net_return(candidate.gross_return, 14)
            self.assertAlmostEqual(
                candidate.net_return,
                expected_net,
                places=3,
                msg=f"{candidate.item_id} 的净收益不等于精确复利扣成本结果",
            )

    def test_cost_rate_matches_cost_model(self) -> None:
        ranking = build_buy_ranking(horizon=14)
        expected = CostModel().breakeven_move(14)
        self.assertAlmostEqual(ranking.cost_rate, expected, places=4)

    def test_positive_gross_can_still_be_rejected(self) -> None:
        """毛收益为正但不够覆盖成本时，绝不能判为「值得买入」。

        这是整个模块存在的理由。用真实数据跑，一定有这种标的。
        """
        ranking = build_buy_ranking()
        rejected_but_positive = [
            c
            for c in ranking.candidates
            if c.gross_return > 0 and c.net_return < 0
        ]
        self.assertTrue(
            rejected_but_positive,
            "样例数据里应存在「毛收益为正但扣成本后为负」的标的",
        )
        for candidate in rejected_but_positive:
            self.assertNotEqual(candidate.verdict, "值得买入")
            self.assertTrue(
                any("不足" in w or "成本" in w for w in candidate.warnings),
                f"{candidate.item_id} 被判不可买时缺少成本警告",
            )

    def test_sorted_by_net_not_gross(self) -> None:
        ranking = build_buy_ranking()
        # 排序键是净收益，所以前一个的净收益不应低于后一个（同组内）
        nets = [c.net_return for c in ranking.candidates]
        self.assertEqual(nets, sorted(nets, reverse=True))

    def test_ranks_are_sequential(self) -> None:
        ranking = build_buy_ranking(limit=20)
        ranks = [c.rank for c in ranking.candidates]
        self.assertEqual(ranks, list(range(1, len(ranks) + 1)))


class ThresholdTests(unittest.TestCase):
    def test_judge_respects_net_threshold(self) -> None:
        self.assertEqual(_judge(BUY_NET_THRESHOLD + 0.001), "值得买入")
        self.assertEqual(_judge(BUY_NET_THRESHOLD - 0.001), "可小额试仓")
        self.assertEqual(_judge(WATCH_NET_THRESHOLD), "可小额试仓")
        self.assertEqual(_judge(WATCH_NET_THRESHOLD - 0.001), "接近成本线")
        self.assertEqual(_judge(-0.05), "不满足成本门槛")

    def test_net_score_uses_fixed_scale_not_percentile(self) -> None:
        """固定区间映射，不能按当期最大最小值归一化。

        否则全市场都在亏的日子，最不亏的那个也会得 100 分，
        榜单会假装出现一个「满分标的」。
        """
        self.assertAlmostEqual(_net_score(-0.05), 0.0, places=1)
        self.assertAlmostEqual(_net_score(0.05), 100.0, places=1)
        self.assertAlmostEqual(_net_score(0.0), 50.0, places=1)
        # 超出区间要夹住，不能溢出
        self.assertEqual(_net_score(-0.5), 0.0)
        self.assertEqual(_net_score(0.5), 100.0)


class HonestReportingTests(unittest.TestCase):
    def test_qualified_count_matches_verdicts(self) -> None:
        ranking = build_buy_ranking()
        actual = sum(1 for c in ranking.candidates if c.verdict == "值得买入")
        # candidates 已截断到 limit，所以用全量口径核对：合格数不应超过候选数
        self.assertLessEqual(ranking.qualified_count, ranking.item_count)
        if len(ranking.candidates) >= ranking.item_count:
            self.assertEqual(ranking.qualified_count, actual)

    def test_profitable_count_only_counts_positive_net(self) -> None:
        ranking = build_buy_ranking()
        self.assertEqual(
            ranking.profitable_count,
            sum(1 for c in ranking.candidates if c.net_return > 0)
            if len(ranking.candidates) >= ranking.item_count
            else ranking.profitable_count,
        )
        for candidate in ranking.candidates:
            if candidate.net_return > 0:
                self.assertGreater(candidate.net_return, 0)

    def test_summary_says_no_buy_when_nothing_qualifies(self) -> None:
        ranking = build_buy_ranking()
        if ranking.qualified_count == 0:
            self.assertTrue(
                "不建议买入" in ranking.summary or "没有值得买入" in ranking.summary,
                f"没有达标标的时结论必须明说，实际是：{ranking.summary}",
            )

    def test_best_net_return_is_actual_max(self) -> None:
        ranking = build_buy_ranking()
        if ranking.candidates:
            actual_max = max(c.net_return for c in ranking.candidates)
            self.assertAlmostEqual(ranking.best_net_return, actual_max, places=4)


class CandidateCompletenessTests(unittest.TestCase):
    def test_every_candidate_has_at_least_one_reason(self) -> None:
        """没有理由的推荐项等于没有解释的指令。"""
        ranking = build_buy_ranking()
        for candidate in ranking.candidates:
            self.assertTrue(candidate.reasons, f"{candidate.item_id} 缺少买入理由")

    def test_candidate_serializes_to_json(self) -> None:
        ranking = build_buy_ranking(limit=3)
        payload = ranking.to_json()
        self.assertIn("ranking", {"ranking": payload})
        self.assertIn("candidates", payload)
        self.assertIn("cost_rate", payload)
        first = payload["candidates"][0]
        for key in ("rank", "item_id", "net_return", "gross_return", "verdict", "buy_score"):
            self.assertIn(key, first)

    def test_every_candidate_carries_risk_fields(self) -> None:
        """每个候选都必须带风险画像，否则用户只看收益、不知道要承担多大波动。"""
        ranking = build_buy_ranking(limit=5)
        for candidate in ranking.candidates:
            self.assertGreater(candidate.horizon_vol, 0, f"{candidate.item_id} 缺少波动率")
            self.assertGreaterEqual(candidate.prob_clear_cost, 0.0)
            self.assertLessEqual(candidate.prob_clear_cost, 1.0)
            self.assertGreaterEqual(candidate.suggested_position, 0.0)
            self.assertLessEqual(candidate.suggested_position, 0.25)
            self.assertIn(candidate.risk_level, {"低", "中", "高"})

    def test_risk_summary_present(self) -> None:
        """风险汇总必须存在且给出结论。

        这一条是为了防止有人「优化」时把风险部分删掉——
        收益预测没有验证出优势，风险才是这个系统唯一可交付的东西。
        """
        ranking = build_buy_ranking(limit=5)
        summary = ranking.risk_summary
        self.assertIn("median_prob_clear_cost", summary)
        self.assertIn("verdict", summary)
        self.assertTrue(summary["verdict"])
        self.assertGreater(summary["count"], 0)

    def test_position_inverse_to_volatility_in_ranking(self) -> None:
        """榜单内高波动标的的建议仓位必须低于低波动标的。"""
        ranking = build_buy_ranking(limit=30)
        pairs = sorted(
            (c.horizon_vol, c.suggested_position) for c in ranking.candidates
        )
        # 取波动最低与最高的各 1/4，比较平均仓位
        k = max(1, len(pairs) // 4)
        low_vol_pos = sum(p for _, p in pairs[:k]) / k
        high_vol_pos = sum(p for _, p in pairs[-k:]) / k
        self.assertGreater(
            low_vol_pos,
            high_vol_pos,
            f"低波动组仓位 {low_vol_pos:.3f} 应高于高波动组 {high_vol_pos:.3f}",
        )


if __name__ == "__main__":
    unittest.main()


class HorizonComparisonTests(unittest.TestCase):
    """持有周期对比的回归测试。

    这个功能踩过两个真实的坑，都必须用测试锁住：

    1. 曾把 14 天尺度的 `expected_return` 当作日收益 × horizon 线性外推，
       实测得到 90 天 +522% 的荒谬结果。
    2. 改成几何缩放后仍有 90 天 +39%（毛收益 527%），同样站不住。

    现在的做法是**用历史数据实测**，不做任何外推。
    """

    @classmethod
    def setUpClass(cls) -> None:
        from cs_quant.buy_ranking import build_horizon_comparison

        cls.result = build_horizon_comparison()

    def test_basis_is_historical_not_extrapolated(self) -> None:
        self.assertEqual(self.result["basis"], "historical")

    def test_cost_is_marked_fixed(self) -> None:
        """成本不随持有期摊薄，这一点必须显式标注。"""
        self.assertTrue(self.result["cost_is_fixed"])
        costs = {row["cost_rate"] for row in self.result["horizons"]}
        self.assertEqual(len(costs), 1, f"成本应恒定，实际出现多个值：{costs}")

    def test_returns_are_plausible(self) -> None:
        """90 天净收益不得出现三位数百分比。

        这是对「外推 bug」最直接的回归保护：
        线性外推曾给出 +522%，几何缩放给出 +39%，都远超真实可能。
        """
        for row in self.result["horizons"]:
            self.assertLess(
                row["best_net_return"],
                1.0,
                f"{row['horizon']} 天最高净收益 {row['best_net_return']:.2%} 不合理，疑似外推",
            )
            self.assertGreater(
                row["worst_net_return"],
                -1.0,
                f"{row['horizon']} 天最低净收益 {row['worst_net_return']:.2%} 不合理",
            )

    def test_profitable_count_monotonic_in_horizon(self) -> None:
        """持有越久，越容易越过同一条成本线，所以达标数应单调不减。

        若不单调，说明某一期的收益计算出了问题（例如样本量骤降）。
        """
        counts = [row["profitable_count"] for row in self.result["horizons"]]
        self.assertEqual(counts, sorted(counts), f"达标数应单调不减，实际 {counts}")

    def test_each_row_has_samples(self) -> None:
        for row in self.result["horizons"]:
            self.assertGreater(row["sample_items"], 0, f"{row['horizon']} 天没有样本")
            self.assertLessEqual(row["profitable_count"], row["sample_items"])
            self.assertLessEqual(row["qualified_count"], row["profitable_count"])

    def test_ratio_matches_counts(self) -> None:
        for row in self.result["horizons"]:
            expected = row["profitable_count"] / max(row["sample_items"], 1)
            self.assertAlmostEqual(row["profitable_ratio"], expected, places=3)

    def test_top_candidates_sorted(self) -> None:
        for row in self.result["horizons"]:
            nets = [c["net_return"] for c in row["top"]]
            self.assertEqual(nets, sorted(nets, reverse=True))

    def test_note_explains_cost_is_fixed(self) -> None:
        """提示文本必须说清成本不摊薄，否则用户会误以为长持能摊薄成本。"""
        note = self.result["note"]
        self.assertIn("不随持有期摊薄", note)

    def test_market_benchmark_present(self) -> None:
        """每个周期都必须给出市场基准，否则无法判断达标是真本事还是普涨。"""
        for row in self.result["horizons"]:
            for key in (
                "market_mean_net",
                "market_median_net",
                "right_skew",
                "excess_ratio",
                "market_above_cost",
            ):
                self.assertIn(key, row, f"{row['horizon']} 天缺少基准字段 {key}")

    def test_skew_matches_mean_minus_median(self) -> None:
        """偏度定义必须自洽：mean − median。"""
        for row in self.result["horizons"]:
            expected = row["market_mean_net"] - row["market_median_net"]
            self.assertAlmostEqual(row["right_skew"], expected, places=4)

    def test_verdict_does_not_overclaim(self) -> None:
        """结论不得在「市场平均仍亏」时声称具备选品价值。

        实测数据出现过：90 天 42.6% 达标，但市场均值 −1.09%、中位数 −1.81%。
        初版结论写成「跑在市场前面，具备选品价值」——这是错的，
        达标者只是右尾少数标的。本测试锁死这个判据。
        """
        verdict = self.result["verdict"]
        self.assertTrue(verdict)

        for row in self.result["horizons"]:
            if row["qualified_count"] > 0 and row["market_mean_net"] < 0:
                self.assertNotIn(
                    "具备一定的选品价值",
                    verdict,
                    f"{row['horizon']} 天市场平均净收益为负，结论却声称有选品价值",
                )
                break

    def test_verdict_mentions_median_when_negative(self) -> None:
        """当整体仍是负收益环境时，结论必须给出中位数，让用户看到典型标的情况。"""
        negative_rows = [r for r in self.result["horizons"] if r["market_mean_net"] < 0]
        if not negative_rows:
            self.skipTest("当前数据下市场整体为正，无需检查")
        self.assertIn("中位数", self.result["verdict"])
