from __future__ import annotations

from pathlib import Path

from cs_quant.platform_compare import _append_spread_history, _normalize_raw_quotes, get_platform_quotes_history_summary
from cs_quant.training_manifest import build_training_data_inventory


def test_spread_history_archive_and_dedup(tmp_path: Path) -> None:
    hist = tmp_path / "spreads.jsonl"
    sample = _normalize_raw_quotes(
        [
            {"platform": "BUFF", "sellPrice": 100.0, "sellCount": 100, "biddingPrice": 98.0, "biddingCount": 10, "updateTime": 1798258220},
            {"platform": "YOUPIN", "sellPrice": 98.0, "sellCount": 80, "biddingPrice": 96.0, "biddingCount": 10, "updateTime": 1798258220},
        ]
    )
    assert _append_spread_history({"AK-47 | Redline (Field-Tested)": sample}, path=hist) == 1
    # Duplicate inside same 30m slot is skipped
    assert _append_spread_history({"AK-47 | Redline (Field-Tested)": sample}, path=hist) == 0
    s = get_platform_quotes_history_summary(path=hist)
    assert s["snapshots"] == 1
    assert s["unique_items"] == 1
    assert s["retention_days"] == 90


def test_training_data_inventory_shape() -> None:
    inv = build_training_data_inventory(save_manifest=False)
    assert inv["source_count"] == 11
    keys = {s["key"] for s in inv["sources"]}
    assert {
        "real_market_14d",
        "forecast_ledger",
        "forecast_30m",
        "market_boards",
        "platform_spreads",
        "ai_trade_journal",
        "steamdt_snapshots",
        "direction_predictions",
        "model_experiments",
        "calibration_state",
        "pit_market_db",
    }.issubset(keys)
    assert inv["total_size_kb"] >= 0
