from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from cs_quant.fee_hurdle_trainer import (
    _apply_platt,
    _platt_calibrate,
    augment_with_spread_features,
    load_daily_spread_map,
    replay_fee_hurdle,
)


def test_spread_augmentation_keeps_missing_nan(tmp_path: Path) -> None:
    qpath = tmp_path / "platform_quotes.jsonl"
    qpath.write_text(
        json.dumps(
            {
                "date": "2026-12-30",
                "item_id": "AK-47 | Redline (Field-Tested)",
                "spread_in_pct": 0.02,
                "spread_out_pct": 0.01,
                "platform_count": 4,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    smap = load_daily_spread_map(qpath)
    X = np.zeros((2, 4), dtype=np.float32)
    dates = np.array(["2026-12-29", "2026-12-30"])
    items = np.array(["AK-47 | Redline (Field-Tested)", "AK-47 | Redline (Field-Tested)"])
    X_aug, cov = augment_with_spread_features(X, dates, items, smap)
    assert X_aug.shape == (2, 7)
    assert cov == 0.5
    assert np.isnan(X_aug[0, 4:]).all()
    assert np.isclose(X_aug[1, 4], 0.02)
    assert np.isclose(X_aug[1, 6], 4.0)


def test_platt_calibrate_and_fee_hurdle_cash_preservation() -> None:
    rng = np.random.default_rng(7)
    raw = rng.uniform(0.1, 0.9, 200)
    y = (rng.random(200) < raw).astype(np.int32)
    params = _platt_calibrate(raw, y)
    assert params is not None
    cal = _apply_platt(raw, params)
    assert np.all((cal >= 0.0) & (cal <= 1.0))

    base = date(2026, 12, 1)
    prices = {}
    preds = {}
    for i in range(25):
        d_s = (base + timedelta(days=i)).isoformat()
        prices[d_s] = {"ITEM_A": (100.0 - i, 100.0 - i)}
        if i < 16:
            preds[d_s] = {"ITEM_A": (-0.03, 0.20)}  # fails hurdle gate -> must stay in cash!
    res = replay_fee_hurdle(
        preds,
        prices,
        topk=5,
        use_hurdle_gate=True,
        min_prob=0.45,
        min_pred_net=0.005,
        use_turnover_buffer=True,
    )
    assert res["buys"] == 0
    assert res["fees"] == 0.0
    assert res["net_return"] == 0.0
