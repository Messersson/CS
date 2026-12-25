"""量化升级模块单元测试：成本精确复利、FDR/MASE/QLIKE、OHLC 波动率、策略回测 T+7、模拟实盘、真实数据诚实度。"""

from __future__ import annotations

import shutil
import unittest
from datetime import date, timedelta
from pathlib import Path

from cs_quant.backtest import apply_fdr_adjustment, build_folds
from cs_quant.calibration import conformal_k_for_model, conformal_quantile
from cs_quant.costs import CostModel, get_cost_preset
from cs_quant.data import MarketRecord
from cs_quant.metrics import (
    benjamini_hochberg_fdr,
    mase,
    pinball_loss,
    qlike,
    smape,
    spearman_ic,
    winkler_interval_score,
)
from cs_quant.models import create_model
from cs_quant.paper_trading import (
    account_snapshot,
    mark_to_market,
    place_paper_order,
    reset_account,
)
from cs_quant.portfolio import build_correlation_from_records, suggest_weights_from_records
from cs_quant.real_data import load_real_kline_dataset, real_data_status
from cs_quant.risk import (
    fractional_kelly_fraction,
    full_risk_report,
    garch11_volatility,
    garman_klass_volatility,
    har_volatility_forecast,
    historical_var_cvar,
    parkinson_volatility,
    volatility_regime,
)
from cs_quant.steamdt_openapi import records_from_kline
from cs_quant.strategy_backtest import run_strategy_backtest


def _make_series(prices: list[float], item_id: str = "Test | Skin (FN)", start: date = date(2026, 1, 1)):
    return [
        MarketRecord(
            item_id=item_id,
            date=start + timedelta(days=i),
            price=p,
            volume=100.0,
            supply=1000.0,
            rarity="Covert",
            sentiment=0.0,
            steam_index=100.0,
            open=p * 0.99,
            high=p * 1.02,
            low=p * 0.98,
        )
        for i, p in enumerate(prices)
    ]


class MetricsAndValidationUpgradeTests(unittest.TestCase):
    def test_smape_mase_qlike_pinball_winkler(self):
        self.assertAlmostEqual(smape([100, 100], [100, 100]), 0.0)
        self.assertLess(mase([100, 110], [102, 108], [100, 100]), 1.0)
        self.assertGreater(qlike([0.04, 0.09], [0.01, 0.01]), qlike([0.04, 0.09], [0.04, 0.09]))
        self.assertAlmostEqual(pinball_loss(10.0, 10.0, 0.9), 0.0)
        self.assertGreater(winkler_interval_score(120, 90, 110, alpha=0.10), winkler_interval_score(100, 90, 110, alpha=0.10))
        self.assertAlmostEqual(spearman_ic([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=5)

    def test_bh_fdr_monotonic_and_controls_false_positives(self):
        q = benjamini_hochberg_fdr([0.001, 0.04, 0.2, 0.5, 0.9])
        self.assertEqual(len(q), 5)
        self.assertTrue(all(0.0 <= val <= 1.0 for val in q))
        self.assertLess(q[0], q[1])
        self.assertGreater(q[1], 0.04)

    def test_build_folds_respects_embargo(self):
        records = _make_series([100.0 + i * 0.1 for i in range(180)])
        folds = build_folds(records, horizon=10, folds=4, min_train=60, embargo=7)
        self.assertTrue(folds)
        for train, test in folds:
            gap = (test[0].date - train[-1].date).days
            self.assertGreaterEqual(gap, 8)

    def test_apply_fdr_adjustment_populates_q_values(self):
        outputs = [
            {"model_id": "a", "metrics": {"valid": 1.0, "sample_count": 60, "folds": 5, "edge_p_value": 0.01}},
            {"model_id": "b", "metrics": {"valid": 1.0, "sample_count": 60, "folds": 5, "edge_p_value": 0.4}},
            {"model_id": "bad", "metrics": {"valid": 0.0, "sample_count": 0, "folds": 0}},
        ]
        apply_fdr_adjustment(outputs)
        self.assertAlmostEqual(outputs[0]["metrics"]["fdr_q_value"], 0.02, places=3)
        self.assertEqual(outputs[2]["metrics"]["fdr_q_value"], 1.0)


class RiskAndConformalUpgradeTests(unittest.TestCase):
    def test_ohlc_volatility_estimators_and_regime(self):
        prices = [100.0 * (1.01 if i % 2 == 0 else 0.99) for i in range(120)]
        records = _make_series(prices)
        self.assertGreater(parkinson_volatility(records), 0.0)
        self.assertGreater(garman_klass_volatility(records), 0.0)
        self.assertGreater(garch11_volatility(prices, horizon=14), 0.0)
        self.assertGreater(har_volatility_forecast(prices), 0.0)
        reg = volatility_regime(prices)
        self.assertIn(reg["regime"], {"LOW", "NORMAL", "ELEVATED", "CRISIS"})
        tail = historical_var_cvar(prices, horizon=14)
        self.assertGreaterEqual(tail["cvar_95"], tail["var_95"])

    def test_kelly_returns_zero_without_statistical_edge(self):
        self.assertEqual(
            fractional_kelly_fraction(0.05, 0.10, beats_baseline=False),
            0.0,
        )
        self.assertGreater(
            fractional_kelly_fraction(0.05, 0.10, beats_baseline=True),
            0.0,
        )

    def test_conformal_quantile_finite_sample_guarantee(self):
        scores = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
        q90 = conformal_quantile(scores, coverage=0.90)
        self.assertGreaterEqual(q90, 4.5)

    def test_full_risk_report_shape(self):
        prices = [100.0 + (i % 7) - 3 for i in range(90)]
        records = _make_series(prices)
        report = full_risk_report("Test", records, 14, get_cost_preset("buff"))
        for key in ("volatility_estimators", "regime", "tail_risk", "fractional_kelly_position"):
            self.assertIn(key, report)


class PortfolioAlignmentTests(unittest.TestCase):
    def test_date_aligned_correlation_handles_missing_days(self):
        start = date(2026, 1, 1)
        a = _make_series([100.0 + i for i in range(60)], "A", start)
        b_full = _make_series([100.0 + i * 2 for i in range(60)], "B", start)
        b_gapped = [r for i, r in enumerate(b_full) if i % 5 != 0]
        names, corr, vols = build_correlation_from_records({"A": a, "B": b_gapped}, shrink=0.0)
        self.assertEqual(names, ["A", "B"])
        self.assertEqual(len(vols), 2)
        res = suggest_weights_from_records({"A": a, "B": b_gapped}, method="risk_parity")
        self.assertTrue(res["date_aligned"])
        self.assertAlmostEqual(sum(res["weights"].values()), 1.0, places=3)


class RealDataAndModelsTests(unittest.TestCase):
    def test_steamdt_kline_does_not_fabricate_volume(self):
        rows = [{"date": "2026-01-01", "open": 100, "high": 105, "low": 98, "close": 102}]
        recs = records_from_kline("Test", rows)
        self.assertEqual(recs[0].volume, 0.0)
        self.assertEqual(recs[0].supply, 0.0)
        self.assertFalse(recs[0].has_real_volume)
        self.assertFalse(recs[0].has_real_supply)
        self.assertEqual(recs[0].high, 105.0)
        self.assertEqual(recs[0].low, 98.0)

    def test_new_models_fit_and_predict_cleanly(self):
        prices = [100.0 + i * 0.15 + ((i % 5) - 2) * 0.4 for i in range(120)]
        records = _make_series(prices)
        for model_id in ("direct_ridge", "hgb_sklearn"):
            preds = create_model(model_id).fit(records).predict(14)
            self.assertEqual(len(preds), 14)
            self.assertTrue(all(p > 0 for p in preds))

    def test_real_data_status_discovers_local_klines(self):
        status = real_data_status()
        self.assertGreaterEqual(status["item_count"], 10)
        grouped, _ = load_real_kline_dataset()
        self.assertGreaterEqual(len(grouped), 10)


class StrategyBacktestTests(unittest.TestCase):
    def test_t7_trade_lock_blocks_early_sell_and_tracks_metrics(self):
        # 构造快速先涨后跌，迫使策略想在 T+7 内止损卖出
        prices = [100.0] * 60 + [102.0, 105.0, 108.0, 112.0, 116.0, 95.0, 90.0, 88.0, 86.0, 85.0, 84.0] + [84.0] * 20
        records = _make_series(prices)
        res = run_strategy_backtest(
            records,
            strategy="vol_managed_momentum",
            cost_model=CostModel(fee_rate=0.025, half_spread=0.008, slippage=0.004, trade_lock_days=7),
            initial_capital=100_000.0,
            warmup=40,
            rebalance_every=1,
            stop_loss_pct=0.08,
        )
        self.assertEqual(res.trade_lock_days, 7)
        self.assertTrue(res.equity_curve)
        for t in res.trades:
            self.assertGreaterEqual(t["holding_days"], 7)

    def test_buy_and_hold_deducts_fees(self):
        prices = [100.0] * 40
        records = _make_series(prices)
        cm = get_cost_preset("buff")
        res = run_strategy_backtest(records, strategy="buy_and_hold", cost_model=cm, initial_capital=10_000.0)
        self.assertLess(res.benchmark_return, 0.0)
        self.assertAlmostEqual(res.benchmark_return, -cm.round_trip_rate, places=3)


class PaperTradingTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(__file__).resolve().parents[1] / "data" / "test_paper_tmp"
        if self.tmp_dir.exists():
            shutil.rmtree(self.tmp_dir)
        self.tmp_dir.mkdir(parents=True)
        self.ledger = self.tmp_dir / "ledger.json"

    def tearDown(self):
        if self.tmp_dir.exists():
            shutil.rmtree(self.tmp_dir)

    def test_paper_trading_enforces_t7_and_position_limits_and_kill_switch(self):
        reset_account(
            initial_capital=10_000.0,
            platform="buff",
            max_single_position=0.25,
            max_drawdown_limit=0.15,
            ledger_path=self.ledger,
        )
        # 超仓位限制拦截（买 4000 > 2500）
        over = place_paper_order(
            item_id="AWP | Asiimov",
            side="BUY",
            price=400.0,
            qty=10.0,
            order_date=date(2026, 5, 1),
            ledger_path=self.ledger,
        )
        self.assertFalse(over["ok"])
        self.assertIn("仓位", over["order"]["reason"])

        # 合法买入
        buy = place_paper_order(
            item_id="AWP | Asiimov",
            side="BUY",
            price=500.0,
            qty=4.0,
            order_date=date(2026, 5, 1),
            ledger_path=self.ledger,
        )
        self.assertTrue(buy["ok"])

        # T+3 提前卖出必须被 CS2 冷却期拦截
        early_sell = place_paper_order(
            item_id="AWP | Asiimov",
            side="SELL",
            price=550.0,
            qty=4.0,
            order_date=date(2026, 5, 4),
            ledger_path=self.ledger,
        )
        self.assertFalse(early_sell["ok"])
        self.assertIn("冷却锁定", early_sell["order"]["reason"])

        # T+7 解锁后允许卖出
        ok_sell = place_paper_order(
            item_id="AWP | Asiimov",
            side="SELL",
            price=550.0,
            qty=4.0,
            order_date=date(2026, 5, 8),
            ledger_path=self.ledger,
        )
        self.assertTrue(ok_sell["ok"])
        self.assertGreater(ok_sell["account"]["realized_pnl"], 0.0)

        # 触发熔断验证
        place_paper_order(
            item_id="AK | Test",
            side="BUY",
            price=2000.0,
            qty=1.0,
            order_date=date(2026, 5, 9),
            ledger_path=self.ledger,
        )
        snap = mark_to_market({"AK | Test": 100.0}, as_of=date(2026, 5, 10), ledger_path=self.ledger)
        self.assertTrue(snap["kill_switch_triggered"])
        blocked = place_paper_order(
            item_id="M4 | Test",
            side="BUY",
            price=100.0,
            qty=1.0,
            order_date=date(2026, 5, 11),
            ledger_path=self.ledger,
        )
        self.assertFalse(blocked["ok"])
        self.assertIn("熔断", blocked["order"]["reason"])


if __name__ == "__main__":
    unittest.main()
