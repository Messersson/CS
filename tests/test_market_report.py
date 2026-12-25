import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.data import save_market_data
from cs_quant.market_report import build_market_flow_report
from cs_quant.vnpy_bridge import EVENT_SKIN_MARKET_REPORT, run_vnpy_market_report
from scripts.generate_sample_data import generate_records


class MarketReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).resolve().parents[1] / "data" / "test_market_report.csv"
        save_market_data(cls.path, generate_records(days=100))

    def test_market_report_contains_rankings(self):
        report = build_market_flow_report(self.path, limit=8)

        self.assertGreater(report.item_count, 20)
        self.assertEqual(len(report.top_returns), 8)
        self.assertEqual(len(report.top_accumulation), 8)
        self.assertIn(report.capital_bias, {"偏流入", "偏流出", "结构分化"})
        self.assertGreaterEqual(report.top_returns[0].expected_return, report.top_returns[-1].expected_return)

    def test_vnpy_market_report_emits_event(self):
        payload = run_vnpy_market_report(data_file=self.path, limit=5)
        event_types = [event["type"] for event in payload["vnpy"]["recent_events"]]

        self.assertEqual(len(payload["report"]["top_returns"]), 5)
        self.assertIn(EVENT_SKIN_MARKET_REPORT, event_types)
        self.assertEqual(payload["vnpy"]["report_count"], 1)


if __name__ == "__main__":
    unittest.main()
