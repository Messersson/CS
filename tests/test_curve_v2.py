"""Curve v2 精英单品分析图模型单元测试。"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from cs_quant.data import MarketRecord
from cs_quant.models.curve_v2 import (
    AlphaV3CurveForecaster,
    AnalogP50Forecaster,
    EliteBlendForecaster,
    QuantileDirectL1Forecaster,
)


def _mk_records(n: int = 160, seed: int = 7) -> list[MarketRecord]:
    rng = np.random.default_rng(seed)
    px = 100.0
    out = []
    start = date(2025, 6, 1)
    for i in range(n):
        px *= float(np.exp(0.02 * rng.normal()))
        out.append(
            MarketRecord(
                date=start + timedelta(days=i),
                item_id="TEST_ITEM_NO_V3",
                price=round(px, 2),
                volume=15.0,
                supply=100.0,
                rarity=1.0,
                sentiment=0.0,
                steam_index=100.0,
                open=round(px * 0.996, 2),
                high=round(px * 1.015, 2),
                low=round(px * 0.985, 2),
            )
        )
    return out


def test_elite_single_item_models_produce_finite_bounded_paths() -> None:
    recs = _mk_records(160)
    anchor = recs[-1].price
    for cls in (AnalogP50Forecaster, QuantileDirectL1Forecaster, EliteBlendForecaster):
        mdl = cls().fit(recs)
        pts = mdl.predict(14)
        assert len(pts) == 14
        assert all(np.isfinite(p) and 0.01 < p < anchor * 2.0 for p in pts)


def test_alpha_v3_curve_safe_fallback_when_absent() -> None:
    recs = _mk_records(80)
    mdl = AlphaV3CurveForecaster().fit(recs)
    pts = mdl.predict(7)
    assert len(pts) == 7
    assert all(abs(p - recs[-1].price) < 1e-6 for p in pts)
