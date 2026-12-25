import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.costs import CostModel
from cs_quant.trade_plan import build_trade_plan


def _metrics(
    mape=0.04,
    direction=0.60,
    samples=64,
    valid=True,
    baseline=0.06,
    folds=6,
    edge_t_stat=2.8,
    fdr_q_value=0.02,
) -> dict[str, float]:
    return {
        "mape": mape,
        "baseline_mape": baseline,
        "directional_accuracy": direction,
        "sample_count": float(samples),
        "folds": float(folds),
        "edge_t_stat": edge_t_stat,
        "fdr_q_value": fdr_q_value,
        "valid": 1.0 if valid else 0.0,
    }


def _layout(**overrides) -> dict[str, object]:
    metrics = {
        "turnover_proxy": 0.02,
        "platform_spread": 0.04,
        "volatility_30d": 0.018,
    }
    metrics.update(overrides)
    return {"phase": "拉升进攻", "metrics": metrics}


def _signal(action="BUY", gross=0.08, net=None, confidence=0.72, take_profit=108, stop_loss=94):
    return {
        "action": action,
        "expected_return": gross,
        "net_expected_return": gross if net is None else net,
        "confidence": confidence,
        "take_profit": take_profit,
        "stop_loss": stop_loss,
    }


class TradePlanTests(unittest.TestCase):
    def test_buy_plan_blocks_low_liquidity(self):
        plan = build_trade_plan(
            signal=_signal(),
            layout=_layout(turnover_proxy=0.002),
            metrics=_metrics(),
            last_price=100,
            target_price=108,
        )

        self.assertEqual(plan.status, "BLOCKED")
        self.assertEqual(plan.position_fraction, 0.0)
        self.assertTrue(plan.blockers)

    def test_clean_buy_plan_has_position_fraction(self):
        plan = build_trade_plan(
            signal=_signal(),
            layout=_layout(),
            metrics=_metrics(),
            last_price=100,
            target_price=108,
        )

        self.assertEqual(plan.status, "READY")
        self.assertGreater(plan.position_fraction, 0.0)
        self.assertEqual(plan.order_intent, "LIMIT_BUY")

    def test_negative_net_return_blocks_buy(self):
        """毛收益为正但扣完成本为负时，必须阻断买入。

        这是最能体现「真实投入使用」差异的用例：+3% 的预测在
        2.5% 手续费 + 2.4% 价差滑点下实际是亏的。
        """
        plan = build_trade_plan(
            signal=_signal(gross=0.03, net=-0.019),
            layout=_layout(),
            metrics=_metrics(),
            last_price=100,
            target_price=103,
        )

        self.assertEqual(plan.action, "BUY")
        self.assertEqual(plan.status, "BLOCKED")
        self.assertEqual(plan.position_fraction, 0.0)
        self.assertTrue(any("成本" in blocker for blocker in plan.blockers))

    def test_invalid_backtest_blocks_buy(self):
        """回测没跑通时不能开出买入计划。"""
        plan = build_trade_plan(
            signal=_signal(),
            layout=_layout(),
            metrics=_metrics(valid=False, samples=0),
            last_price=100,
            target_price=108,
        )

        self.assertEqual(plan.status, "BLOCKED")

    def test_low_sample_blocks_buy(self):
        plan = build_trade_plan(
            signal=_signal(),
            layout=_layout(),
            metrics=_metrics(samples=6),
            last_price=100,
            target_price=108,
        )

        self.assertEqual(plan.status, "BLOCKED")
        self.assertTrue(any("样本" in blocker for blocker in plan.blockers))

    def test_stale_data_blocks_buy(self):
        plan = build_trade_plan(
            signal=_signal(),
            layout=_layout(),
            metrics=_metrics(),
            last_price=100,
            target_price=108,
            quality={"score": 0.6, "usable": True, "stale_days": 45},
        )

        self.assertEqual(plan.status, "BLOCKED")
        self.assertTrue(any("停更" in blocker for blocker in plan.blockers))

    def test_holding_cost_is_reported(self):
        plan = build_trade_plan(
            signal=_signal(),
            layout=_layout(),
            metrics=_metrics(),
            last_price=100,
            target_price=108,
            cost_model=CostModel(fee_rate=0.025, half_spread=0.008, slippage=0.004),
            horizon=14,
        )

        # 精确复利往返保本涨幅：(1+0.012) / ((1-0.012)*(1-0.025)) - 1 ≈ 0.05056
        cm = CostModel(fee_rate=0.025, half_spread=0.008, slippage=0.004)
        self.assertAlmostEqual(plan.expected_cost, cm.breakeven_move(14), places=4)
        self.assertGreater(plan.expected_cost, 0.049)
        self.assertEqual(plan.holding_days, 14)

    def test_hold_action_is_watch_not_trade(self):
        plan = build_trade_plan(
            signal=_signal(action="HOLD", gross=0.004, net=-0.045, take_profit=101, stop_loss=96),
            layout=_layout(),
            metrics=_metrics(),
            last_price=100,
            target_price=100.4,
        )

        self.assertIn(plan.status, {"WATCH", "REDUCE"})
        self.assertEqual(plan.position_fraction, 0.0)
        self.assertEqual(plan.order_intent, "OBSERVE")

    def test_no_edge_over_random_walk_blocks_buy(self):
        """样本外跑不赢随机漫步的模型，即使预测收益很高也不能买入。

        这是最容易被忽略的失败模式：模型「回测有效」但毫无预测力，
        此时任何方向性结论都是在为噪声付费。
        """
        plan = build_trade_plan(
            signal=_signal(gross=0.12, net=0.071),
            layout=_layout(),
            # MAPE 0.05 比随机漫步 0.04 还差
            metrics=_metrics(mape=0.05, baseline=0.04),
            last_price=100,
            target_price=112,
        )

        self.assertEqual(plan.status, "BLOCKED")
        self.assertEqual(plan.position_fraction, 0.0)
        self.assertTrue(any("随机漫步" in blocker for blocker in plan.blockers))

    def test_insignificant_t_stat_blocks_buy(self):
        """即使平均 edge 为正，t 统计量 < 2.0 也不得放行真实买入。"""
        plan = build_trade_plan(
            signal=_signal(gross=0.12, net=0.071),
            layout=_layout(),
            metrics=_metrics(mape=0.03, baseline=0.05, edge_t_stat=1.2),
            last_price=100,
            target_price=112,
        )

        self.assertEqual(plan.status, "BLOCKED")
        self.assertEqual(plan.position_fraction, 0.0)
        self.assertTrue(any("t 统计量" in blocker for blocker in plan.blockers))

    def test_fdr_failure_blocks_buy(self):
        """多重检验校正 q > 0.10 时，即使单模型 t >= 2.0 也必须阻断。"""
        plan = build_trade_plan(
            signal=_signal(gross=0.12, net=0.071),
            layout=_layout(),
            metrics=_metrics(mape=0.03, baseline=0.05, edge_t_stat=2.3, fdr_q_value=0.25),
            last_price=100,
            target_price=112,
        )

        self.assertEqual(plan.status, "BLOCKED")
        self.assertEqual(plan.position_fraction, 0.0)
        self.assertTrue(any("FDR" in blocker for blocker in plan.blockers))

    def test_real_edge_allows_buy(self):
        """确有超额准确率的模型应能放行。"""
        plan = build_trade_plan(
            signal=_signal(gross=0.12, net=0.071),
            layout=_layout(),
            metrics=_metrics(mape=0.02, baseline=0.04),
            last_price=100,
            target_price=112,
        )

        self.assertEqual(plan.status, "READY")
        self.assertGreater(plan.position_fraction, 0.0)


if __name__ == "__main__":
    unittest.main()
