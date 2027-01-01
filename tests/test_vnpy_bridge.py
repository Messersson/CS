import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.data import save_market_data
from cs_quant.vnpy_bridge import (
    EVENT_SKIN_BAR,
    EVENT_SKIN_FORECAST,
    EVENT_SKIN_PLAN,
    SkinVnpyBridge,
    run_vnpy_replay,
)
from scripts.generate_sample_data import generate_records


class VnpyBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).resolve().parents[1] / "data" / "test_vnpy_prices.csv"
        save_market_data(cls.path, generate_records(days=90))
        cls.item_id = "AK-47 | Redline (Factory New)"

    def test_publish_contracts_and_bars(self):
        bridge = SkinVnpyBridge(data_file=self.path)
        contracts = bridge.publish_contracts([self.item_id])
        bars = bridge.publish_history_bars(self.item_id, limit=20)

        self.assertEqual(len(contracts), 1)
        self.assertEqual(contracts[0].vt_symbol, f"{self.item_id}.LOCAL")
        self.assertEqual(len(bars), 20)
        self.assertEqual(bars[-1].vt_symbol, f"{self.item_id}.LOCAL")
        self.assertIn(self.item_id, bridge.ticks)

    def test_replay_publishes_forecast_and_plan_events(self):
        payload = run_vnpy_replay(
            self.item_id,
            data_file=self.path,
            limit=30,
            horizon=5,
            models=["analog_p50", "wyckoff_panel"],
        )
        event_types = {event["type"] for event in payload["snapshot"]}

        self.assertEqual(payload["contract"]["vt_symbol"], f"{self.item_id}.LOCAL")
        self.assertEqual(len(payload["bars"]), 30)
        self.assertIn(EVENT_SKIN_BAR, event_types)
        self.assertIn(EVENT_SKIN_FORECAST, event_types)
        self.assertIn(EVENT_SKIN_PLAN, event_types)
        self.assertIn("trade_plan", payload["forecast"])


if __name__ == "__main__":
    unittest.main()
