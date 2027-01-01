"""Unit tests for honest neutral-aware evaluation & causal regime classification."""

from __future__ import annotations

import json
from pathlib import Path

from cs_quant.regime_models import classify_market_regime, evaluate_paired_curves_honest


def test_classify_market_regime_boundaries() -> None:
    assert classify_market_regime(70.0, 0.80) == "BULL"
    assert classify_market_regime(35.0, 0.65) == "BEAR"
    assert classify_market_regime(50.0, 0.40) == "BEAR"
    assert classify_market_regime(50.0, 0.55) == "NEUTRAL"


def test_evaluate_paired_curves_honest_skips_neutral_naive(tmp_path: Path) -> None:
    sample = {
        "window_start": "2026-12-18",
        "window_end": "2027-01-01",
        "paired_curves": [
            {
                "item_id": "A",
                "as_of_date": "2026-12-18",
                "horizon": 7,
                "model_id": "naive",
                "is_matured": True,
                "anchor_price": 100.0,
                "mape": 0.05,
                "rw_mape": 0.05,
                "matched_curve": [{"predicted": 100.0, "actual": 108.0}],
            },
            {
                "item_id": "A",
                "as_of_date": "2026-12-18",
                "horizon": 7,
                "model_id": "wyckoff_panel",
                "is_matured": True,
                "anchor_price": 100.0,
                "mape": 0.04,
                "rw_mape": 0.05,
                "matched_curve": [{"predicted": 104.0, "actual": 108.0}],
            },
        ],
    }
    fp = tmp_path / "paired.json"
    fp.write_text(json.dumps(sample), encoding="utf-8")
    res = evaluate_paired_curves_honest(fp)
    by_m = {m["model_id"]: m for m in res["models"]}
    assert by_m["naive"]["n_dir_calls"] == 0
    assert by_m["naive"]["n_neutral_skipped"] == 1
    assert by_m["naive"]["abs_hit_rate"] is None  # NEVER miscounted as bearish!
    assert by_m["wyckoff_panel"]["abs_hit_rate"] == 1.0
    assert res["market_base_up_rate"] == 1.0
