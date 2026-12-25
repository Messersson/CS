import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.data import group_by_item
from cs_quant.market_maker import analyze_main_force_layout
from cs_quant.steamdt import parse_steamdt_snapshot
from scripts.generate_sample_data import generate_records


class SteamDTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = Path(__file__).resolve().parents[1] / "data" / "steamdt_ak47_redline.html"

    def test_parse_steamdt_snapshot_from_nuxt_payload(self):
        if not self.fixture.exists():
            self.skipTest("SteamDT fixture was not downloaded")
        snapshot = parse_steamdt_snapshot(
            self.fixture.read_text(encoding="utf-8"),
            "AK-47 | Redline (Minimal Wear)",
        )
        self.assertEqual(snapshot.market_hash_name, "AK-47 | Redline (Minimal Wear)")
        self.assertGreater(snapshot.lowest_price, 0)
        self.assertGreater(snapshot.survive_num, 0)
        self.assertGreaterEqual(len(snapshot.quotes), 3)
        self.assertTrue(any(quote.platform == "buff" for quote in snapshot.quotes))

    def test_main_force_layout_returns_explainable_signal(self):
        records = group_by_item(generate_records(days=170))["AK-47 | Redline (Field-Tested)"]
        layout = analyze_main_force_layout(records)
        self.assertTrue(layout.phase)
        self.assertTrue(layout.summary)
        self.assertIn("change_30d", layout.metrics)
        self.assertGreaterEqual(layout.confidence, 0)


if __name__ == "__main__":
    unittest.main()

