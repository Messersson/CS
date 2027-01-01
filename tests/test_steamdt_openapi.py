import json
import os
import shutil
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cs_quant.data import MarketRecord, save_market_data
from cs_quant.pipeline import forecast_item
from cs_quant.steamdt_openapi import (
    _normalize_kline_rows,
    load_base_items,
    records_from_kline,
)


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class SteamDTOpenAPITests(unittest.TestCase):
    def setUp(self):
        self.runtime_dir = Path(__file__).resolve().parents[1] / "data" / "test_runtime"
        if self.runtime_dir.exists():
            shutil.rmtree(self.runtime_dir)
        self.runtime_dir.mkdir(parents=True)

    def tearDown(self):
        if self.runtime_dir.exists():
            shutil.rmtree(self.runtime_dir)

    def test_load_base_items_normalizes_official_response(self):
        payload = {
            "success": True,
            "data": [
                {
                    "marketHashName": "AK-47 | Redline (Field-Tested)",
                    "name": "AK-47 | Redline (Field-Tested)",
                    "itemId": 123,
                    "platformList": [{"platform": "buff", "itemId": "456"}],
                }
            ],
        }
        cache_path = self.runtime_dir / "base.json"
        with patch.dict(os.environ, {"STEAMDT_API_KEY": "test-key"}):
            with patch("cs_quant.steamdt_openapi.urlopen", return_value=FakeHTTPResponse(payload)):
                items = load_base_items(refresh=True, cache_path=cache_path)

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["item_id"], "AK-47 | Redline (Field-Tested)")
        self.assertEqual(items[0]["weapon"], "AK-47")
        self.assertEqual(items[0]["finish"], "Redline")
        self.assertEqual(items[0]["wear"], "Field-Tested")
        self.assertEqual(items[0]["platform_count"], 1)

    def test_records_from_kline_accepts_multiple_ohlc_orders(self):
        rows = _normalize_kline_rows(
            [
                [1767139200, 100.0, 102.0, 103.0, 99.0],
                [1767225600, 102.0, 105.0, 101.0, 104.0],
            ]
        )
        records = records_from_kline("Test Item", rows)

        self.assertEqual([record.price for record in records], [102.0, 104.0])
        self.assertEqual(records[0].date.isoformat(), "2025-12-31")
        self.assertEqual(records[1].date.isoformat(), "2026-01-01")

    def test_forecast_item_can_use_remote_records_for_unknown_local_item(self):
        data_file = self.runtime_dir / "empty.csv"
        save_market_data(data_file, [])
        start = date(2026, 1, 1)
        remote_records = [
            MarketRecord(
                item_id="Remote Skin (Factory New)",
                date=start + timedelta(days=index),
                price=100 + index * 0.25,
                volume=10,
                supply=1000,
                rarity="Covert",
                sentiment=0,
                steam_index=100,
            )
            for index in range(80)
        ]
        with patch("cs_quant.pipeline.openapi_configured", return_value=True):
            with patch("cs_quant.pipeline._steamdt_rarity_for_item", return_value="Covert"):
                with patch(
                    "cs_quant.pipeline.load_market_records_for_item",
                    return_value=remote_records,
                ):
                        payload = forecast_item(
                            "Remote Skin (Factory New)",
                            data_file=data_file,
                            horizon=7,
                            selected_models=["analog_p50", "wyckoff_panel"],
                            use_live=False,
                        )

        self.assertEqual(payload["data_source"], "steamdt_openapi")
        self.assertEqual(payload["horizon"], 7)
        self.assertEqual(len(payload["models"]), 2)
        self.assertTrue(payload["history"])


if __name__ == "__main__":
    unittest.main()
