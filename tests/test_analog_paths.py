"""相似历史路径（Analog Paths）与非对称分位数扇形单元测试。"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from cs_quant.analog_paths import find_analog_paths
from cs_quant.data import MarketRecord


def _make_series(item_id: str, start: date, n_days: int, seed: int, drift: float = 0.0) -> list[MarketRecord]:
    rng = np.random.default_rng(seed)
    log_p = np.log(100.0) + np.cumsum(drift + 0.02 * rng.normal(size=n_days))
    recs = []
    for i in range(n_days):
        px = float(np.exp(log_p[i]))
        recs.append(
            MarketRecord(
                date=start + timedelta(days=i),
                item_id=item_id,
                price=round(px, 2),
                volume=10.0,
                supply=100.0,
                rarity=1.0,
                sentiment=0.0,
                steam_index=100.0,
                open=round(px * 0.995, 2),
                high=round(px * 1.01, 2),
                low=round(px * 0.99, 2),
            )
        )
    return recs


def test_find_analog_paths_no_lookahead_and_quantile_order() -> None:
    start = date(2025, 1, 1)
    grouped = {
        f"item_{i}": _make_series(f"item_{i}", start, 120, seed=100 + i, drift=0.001 * (i % 3 - 1))
        for i in range(12)
    }
    res = find_analog_paths(
        "item_0",
        horizon=7,
        window=20,
        top_k_fan=15,
        top_k_paths=5,
        grouped=grouped,
    )
    assert res["summary"]["sample_count"] >= 5
    assert len(res["quantile_fan"]) == 7
    assert len(res["top_analogs"]) <= 5
    anchor = res["anchor_date"]
    # 严格无前视：任何相似历史样本的 end_date 必须严格早于 anchor - horizon
    cutoff = (date.fromisoformat(anchor) - timedelta(days=7)).isoformat()
    for path in res["top_analogs"]:
        assert path["match_date"] <= cutoff
        assert len(path["prices"]) == 7
    # 分位数单调性：P10 <= P25 <= P50 <= P75 <= P90
    for pt in res["quantile_fan"]:
        assert pt["p10"] <= pt["p25"] <= pt["p50"] <= pt["p75"] <= pt["p90"]
