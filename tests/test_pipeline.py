import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.data import save_market_data
from cs_quant.pipeline import forecast_item
from scripts.generate_sample_data import generate_records


class PipelineTests(unittest.TestCase):
    def test_forecast_item_payload_shape(self):
        path = Path(__file__).resolve().parents[1] / "data" / "test_prices.csv"
        records = generate_records(days=170)
        save_market_data(path, records)
        payload = forecast_item(
            "AWP | Asiimov (Field-Tested)",
            data_file=path,
            horizon=10,
            selected_models=["analog_p50", "wyckoff_panel", "elite_blend"],
            use_live=False,
        )
        self.assertEqual(payload["horizon"], 10)
        self.assertEqual(len(payload["models"]), 3)
        self.assertIn(payload["best_model_id"], {"analog_p50", "wyckoff_panel", "elite_blend"})
        self.assertTrue(payload["history"])
        self.assertIn("trade_plan", payload)
        self.assertIn("trade_plan", payload["models"][0])
        self.assertIn(payload["trade_plan"]["status"], {"READY", "WATCH", "REDUCE", "BLOCKED"})


if __name__ == "__main__":
    unittest.main()
