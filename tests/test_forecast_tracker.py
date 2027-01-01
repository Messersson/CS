"""预测曲线追踪账本与闭环递归自优化引擎单元测试。"""

from __future__ import annotations

import shutil
import unittest
from datetime import date, timedelta
from pathlib import Path

from cs_quant.auto_optimizer import (
    backfill_ledger_from_records,
    get_bucket_calibration,
    load_optimizer_history,
    run_optimization_cycle,
)
from cs_quant.data import MarketRecord
from cs_quant.forecast_tracker import (
    evaluate_ledger_entry,
    list_comparisons,
    load_ledger,
    prune_forecast_ledger,
    record_forecast_run,
    retention_status,
    summarize_tracking,
    sync_two_week_retention,
)


class ForecastTrackerAndOptimizerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(__file__).resolve().parents[1] / "data" / "test_tracker_tmp"
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True)
        self.ledger = self.tmp / "ledger.jsonl"
        self.state = self.tmp / "model_state.json"
        self.history = self.tmp / "history.jsonl"

    def tearDown(self):
        if self.tmp.exists():
            shutil.rmtree(self.tmp)

    def _sample_payload(self, as_of: str = "2026-06-01", source: str = "steamdt_real", synthetic: bool = False):
        return {
            "item_id": "AK-47 | Redline (Field-Tested)",
            "as_of_price_date": as_of,
            "last_price": 100.0,
            "horizon": 3,
            "data_source": source,
            "data_provenance": {"is_synthetic": synthetic},
            "annualized_volatility": 0.38,
            "models": [
                {
                    "model_id": "good_model",
                    "name": "Good",
                    "interval_k": 2.2,
                    "shrink": 0.0,
                    "signal": {"action": "BUY"},
                    "forecast": [
                        {"date": "2026-06-02", "price": 101.0, "lower": 97.0, "upper": 105.0},
                        {"date": "2026-06-03", "price": 102.0, "lower": 96.0, "upper": 108.0},
                        {"date": "2026-06-04", "price": 103.0, "lower": 95.0, "upper": 111.0},
                    ],
                },
                {
                    "model_id": "bad_model",
                    "name": "Bad",
                    "interval_k": 2.2,
                    "shrink": 0.0,
                    "signal": {"action": "SELL"},
                    "forecast": [
                        {"date": "2026-06-02", "price": 90.0, "lower": 89.0, "upper": 91.0},
                        {"date": "2026-06-03", "price": 85.0, "lower": 84.0, "upper": 86.0},
                        {"date": "2026-06-04", "price": 80.0, "lower": 79.0, "upper": 81.0},
                    ],
                },
            ],
        }

    def test_record_dedupes_same_day_and_matches_actual_curve(self):
        p = self._sample_payload()
        self.assertEqual(record_forecast_run(p, ledger_path=self.ledger), 2)
        # 重复写入同一天同一标的必须去重
        self.assertEqual(record_forecast_run(p, ledger_path=self.ledger), 0)
        self.assertEqual(len(load_ledger(self.ledger)), 2)

        actual_index = {
            "AK-47 | Redline (Field-Tested)": {
                "2026-06-02": 101.2,
                "2026-06-03": 102.1,
                "2026-06-04": 102.9,
            }
        }
        tk = summarize_tracking(ledger_path=self.ledger, actual_index=actual_index, source_bucket="real")
        self.assertEqual(tk["matured_forecasts"], 2)
        self.assertEqual(tk["total_matched_points"], 6)
        lb = {r["model_id"]: r for r in tk["leaderboard"]}
        self.assertLess(lb["good_model"]["mape"], lb["bad_model"]["mape"])
        self.assertEqual(lb["good_model"]["coverage_rate"], 1.0)
        self.assertEqual(lb["bad_model"]["coverage_rate"], 0.0)
        self.assertGreater(lb["good_model"]["edge_vs_rw"], 0.0)
        self.assertLess(lb["bad_model"]["edge_vs_rw"], 0.0)

        comps = list_comparisons(ledger_path=self.ledger, actual_index=actual_index, source_bucket="real")
        self.assertEqual(len(comps), 2)
        self.assertEqual(len(comps[0]["curve"]), 3)

    def test_optimizer_isolates_buckets_and_improves_weights_and_k(self):
        # 12 个信号日 × 2 个标的 = 每模型 24 条实时前瞻到期预测，超过 MIN_MATURED_FOR_ADAPT（20）
        start = date(2026, 1, 1)
        actual_index: dict[str, dict[str, float]] = {}
        for item_idx, (item_name, base) in enumerate((("Item A", 100.0), ("Item B", 110.0))):
            dates_prices: dict[str, float] = {}
            for day_i in range(20):
                d = (start + timedelta(days=day_i)).isoformat()
                dates_prices[d] = base + day_i * 0.5
            actual_index[item_name] = dates_prices

        for day_i in range(12):
            as_of = start + timedelta(days=day_i)
            for item_name in ("Item A", "Item B"):
                dates_prices = actual_index[item_name]
                p0 = dates_prices[as_of.isoformat()]
                pts_good = []
                pts_bad = []
                for s in (1, 2, 3):
                    fd = (as_of + timedelta(days=s)).isoformat()
                    act = dates_prices[fd]
                    pts_good.append({"date": fd, "price": act * 0.999, "lower": act * 0.95, "upper": act * 1.05})
                    pts_bad.append({"date": fd, "price": act * 0.80, "lower": act * 0.79, "upper": act * 0.81})
                payload = {
                    "item_id": item_name,
                    "as_of_price_date": as_of.isoformat(),
                    "last_price": p0,
                    "horizon": 3,
                    "data_source": "steamdt_real",
                    "data_provenance": {"is_synthetic": False},
                    "annualized_volatility": 0.30,
                    "models": [
                        {"model_id": "good", "name": "Good", "interval_k": 2.2, "shrink": 0.0, "forecast": pts_good},
                        {"model_id": "bad", "name": "Bad", "interval_k": 2.2, "shrink": 0.0, "forecast": pts_bad},
                    ],
                }
                record_forecast_run(payload, ledger_path=self.ledger)

        # synthetic 分桶必须与 real 完全隔离
        syn_res = run_optimization_cycle(
            source_bucket="synthetic",
            ledger_path=self.ledger,
            state_path=self.state,
            history_path=self.history,
            actual_index=actual_index,
        )
        self.assertFalse(syn_res["ok"])

        real_res = run_optimization_cycle(
            source_bucket="real",
            ledger_path=self.ledger,
            state_path=self.state,
            history_path=self.history,
            actual_index=actual_index,
        )
        self.assertTrue(real_res["ok"])
        st = real_res["state"]
        self.assertGreater(st["model_weights"]["good"], st["model_weights"]["bad"])
        self.assertGreater(st["shrink_overrides"]["bad"], st["shrink_overrides"]["good"])
        # bad 区间完全脱靶 → k_overrides 必须显著高于 good
        self.assertGreater(st["k_overrides"]["bad"], st["k_overrides"]["good"])
        self.assertLess(st["weighted_mape"], st["equal_mape"])
        self.assertEqual(get_bucket_calibration("real", state_path=self.state)["version"], 1)
        self.assertIsNone(get_bucket_calibration("synthetic", state_path=self.state))
        self.assertEqual(len(load_optimizer_history(self.history)), 1)

    def test_backfill_and_closed_loop_end_to_end(self):
        start = date(2026, 2, 1)
        recs = [
            MarketRecord(
                item_id="Skin X",
                date=start + timedelta(days=i),
                price=100.0 + i * 0.2 + ((i % 3) - 1) * 0.5,
                volume=50.0,
                supply=500.0,
                rarity="Classified",
                sentiment=0.0,
                steam_index=100.0,
            )
            for i in range(70)
        ]
        bf = backfill_ledger_from_records(
            {"Skin X": recs},
            model_ids=("naive", "wyckoff_panel"),
            horizon=5,
            min_train=35,
            step=2,
            retention_days=14,
            source_bucket="real",
            ledger_path=self.ledger,
            real_retention_path=self.tmp / "real_14d.jsonl",
            paired_path=self.tmp / "paired_14d.json",
        )
        self.assertGreater(bf["entries_written"], 0)
        self.assertEqual(bf["retention_days"], 14)
        actual_idx = {"Skin X": {r.date.isoformat(): r.price for r in recs}}
        res = run_optimization_cycle(
            source_bucket="real",
            ledger_path=self.ledger,
            state_path=self.state,
            history_path=self.history,
            actual_index=actual_idx,
        )
        self.assertTrue(res["ok"])
        self.assertGreater(res["tracking"]["total_matched_points"], 0)

    def test_two_week_retention_prunes_older_than_14_days_and_builds_paired_dataset(self):
        real_file = self.tmp / "real_14d.jsonl"
        paired_file = self.tmp / "paired_14d.json"
        # 写入 20 天前（应被自动清理）与 5 天前、今天（应被保留）的预测记录
        record_forecast_run(
            self._sample_payload(as_of="2026-06-01"),
            ledger_path=self.ledger,
            retention_days=None,
        )
        record_forecast_run(
            self._sample_payload(as_of="2026-06-16"),
            ledger_path=self.ledger,
            retention_days=None,
        )
        # 写入最新日期 2026-06-21 时默认触发 14 天清理（2026-06-01 < 2026-06-07 被淘汰）
        record_forecast_run(
            self._sample_payload(as_of="2026-06-21"),
            ledger_path=self.ledger,
            retention_days=14,
        )
        kept = load_ledger(self.ledger)
        kept_dates = {r["as_of_date"] for r in kept}
        self.assertNotIn("2026-06-01", kept_dates)
        self.assertIn("2026-06-16", kept_dates)
        self.assertIn("2026-06-21", kept_dates)

        sync_res = sync_two_week_retention(
            retention_days=14,
            ledger_path=self.ledger,
            real_retention_path=real_file,
            paired_path=paired_file,
            reference_date="2026-06-21",
            prefer_real=False,
        )
        self.assertEqual(sync_res["retention_days"], 14)
        self.assertTrue(paired_file.exists())
        st = retention_status(
            ledger_path=self.ledger,
            real_retention_path=real_file,
            paired_path=paired_file,
        )
        self.assertEqual(st["forecast_curves_kept"], 4)
        self.assertTrue(st["paired_dataset_exists"])


if __name__ == "__main__":
    unittest.main()
