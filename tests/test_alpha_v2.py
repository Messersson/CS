"""alpha_v2 单元测试：Alpha158 增量因子 / Rank-Gauss / Numerai 中性化 / AFML 概率仓位。"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from cs_quant.alpha_v2 import (
    ALPHA_V2_NAMES,
    afml_bet_size,
    build_alpha_v2_features,
    feature_neutralize_by_date,
    rank_gauss_by_date,
)
from cs_quant.data import MarketRecord


def _mk(item_id: str, n: int, seed: int) -> list[MarketRecord]:
    rng = np.random.default_rng(seed)
    px = 100.0
    out = []
    start = date(2026, 1, 1)
    for i in range(n):
        px *= float(np.exp(0.02 * rng.normal()))
        hi = px * (1.0 + abs(float(0.015 * rng.normal())))
        lo = px * (1.0 - abs(float(0.015 * rng.normal())))
        out.append(
            MarketRecord(
                date=start + timedelta(days=i),
                item_id=item_id,
                price=round(px, 2),
                volume=float(10 + rng.integers(0, 20)),
                supply=100.0,
                rarity=1.0,
                sentiment=0.0,
                steam_index=100.0,
                open=round(px * 0.995, 2),
                high=round(hi, 2),
                low=round(lo, 2),
            )
        )
    return out


def test_build_alpha_v2_features_shape_and_breadth() -> None:
    grouped = {"A": _mk("A", 40, 1), "B": _mk("B", 40, 2)}
    dates = np.array([grouped["A"][-1].date.isoformat(), grouped["B"][-1].date.isoformat()])
    items = np.array(["A", "B"])
    ret7 = np.array([0.05, -0.02])
    X2 = build_alpha_v2_features(grouped, dates, items, ret_7d=ret7)
    assert X2.shape == (2, len(ALPHA_V2_NAMES))
    assert np.isfinite(X2).all()
    # 1 涨 1 跌 => 当日横截面宽度严格为 0.5
    assert abs(float(X2[0, ALPHA_V2_NAMES.index("mkt_breadth_up_7d")]) - 0.5) < 1e-6


def test_rank_gauss_and_feature_neutralize() -> None:
    rng = np.random.default_rng(3)
    n = 100
    dates = np.array(["2026-05-01"] * n)
    style = rng.normal(size=(n, 2))
    # 预测分数故意高度暴露于 style[:, 0]
    preds = 2.0 * style[:, 0] + 0.5 * rng.normal(size=n)
    corr_before = abs(float(np.corrcoef(preds, style[:, 0])[0, 1]))
    neut = feature_neutralize_by_date(preds, style, dates, proportion=1.0)
    corr_after = abs(float(np.corrcoef(neut, style[:, 0])[0, 1]))
    assert corr_before > 0.85
    assert corr_after < 1e-6

    rg = rank_gauss_by_date(preds, dates)
    assert abs(float(rg.mean())) < 0.05
    assert 0.90 < float(rg.std()) < 1.10


def test_afml_bet_size_monotonic_and_bounded() -> None:
    m_lo = afml_bet_size(0.45, min_mult=0.4, max_mult=1.6)
    m_mid = afml_bet_size(0.50, min_mult=0.4, max_mult=1.6)
    m_hi = afml_bet_size(0.75, min_mult=0.4, max_mult=1.6)
    assert 0.4 <= m_lo < m_mid < m_hi <= 1.6
    assert abs(m_mid - 1.0) < 1e-6
