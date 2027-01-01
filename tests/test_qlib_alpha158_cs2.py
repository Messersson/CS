"""Unit tests for Qlib Alpha158 CS2 vectorized factors (zero lookahead & math accuracy)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from cs_quant.data import MarketRecord
from cs_quant.panel_ml import build_panel_matrix
from cs_quant.qlib_alpha158_cs2 import QLIB_ALPHA158_CS2_NAMES, build_qlib_alpha158_matrix


def _make_grouped(n_days: int = 80, spike_last: bool = False) -> dict[str, list[MarketRecord]]:
    rng = np.random.default_rng(123)
    start = date(2026, 1, 1)
    grouped: dict[str, list[MarketRecord]] = {}
    for iid in ("AK-47 | Redline (Field-Tested)", "★ Bayonet | Doppler (Factory New)"):
        px = 200.0
        recs: list[MarketRecord] = []
        for t in range(n_days):
            r = float(rng.normal(0.002, 0.02))
            if spike_last and t == n_days - 1:
                r = 0.50
            px = max(10.0, px * (1.0 + r))
            recs.append(
                MarketRecord(
                    item_id=iid,
                    date=start + timedelta(days=t),
                    price=round(px, 2),
                    open=round(px * 0.99, 2),
                    high=round(px * 1.02, 2),
                    low=round(px * 0.98, 2),
                    volume=100.0,
                    supply=1000.0,
                    rarity="covert",
                    sentiment=0.0,
                    steam_index=100.0,
                )
            )
        grouped[iid] = recs
    return grouped


def test_qlib_alpha158_strictly_causal_and_finite() -> None:
    g1 = _make_grouped(80, spike_last=False)
    g2 = _make_grouped(80, spike_last=True)

    p1 = build_panel_matrix(g1, horizon=7, include_live_tail=True)
    p2 = build_panel_matrix(g2, horizon=7, include_live_tail=True)

    m1 = build_qlib_alpha158_matrix(g1, p1["dates"], p1["items"])
    m2 = build_qlib_alpha158_matrix(g2, p2["dates"], p2["items"])

    assert m1.shape == (len(p1["dates"]), len(QLIB_ALPHA158_CS2_NAMES))
    assert len(QLIB_ALPHA158_CS2_NAMES) == 35
    assert np.all(np.isfinite(m1))

    # Every day strictly before the final perturbed date must be bit-identical
    last_d = str(max(p1["dates"]))
    earlier = np.asarray([str(d) < last_d for d in p1["dates"]])
    assert np.allclose(m1[earlier], m2[earlier], atol=0.0, rtol=0.0)
    # Final day must shift noticeably (e.g. qlib_resi_7 / qlib_beta_7)
    assert not np.allclose(m1[~earlier], m2[~earlier])
