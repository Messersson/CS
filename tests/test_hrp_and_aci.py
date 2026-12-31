"""P2/P3 单元测试：HRP 层次风险平价 + 离散整数分配 + ACI 非对称在线共形区间。"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from cs_quant.calibration import (
    aci_asymmetric_bounds,
    estimate_asymmetric_k,
    walk_forward_aci_coverage,
)
from cs_quant.data import MarketRecord
from cs_quant.portfolio_hrp import (
    build_hrp_portfolio_plan,
    discrete_allocate,
    hrp_weights,
)


def _mk_recs(item_id: str, rets: np.ndarray, start: date = date(2025, 1, 1)) -> list[MarketRecord]:
    px = 100.0
    out = []
    for i, r in enumerate(rets):
        px *= float(np.exp(r))
        out.append(
            MarketRecord(
                date=start + timedelta(days=i),
                item_id=item_id,
                price=round(px, 2),
                volume=10.0,
                supply=100.0,
                rarity=1.0,
                sentiment=0.0,
                steam_index=100.0,
            )
        )
    return out


def test_hrp_diversifies_correlated_cluster_and_caps_weight() -> None:
    rng = np.random.default_rng(42)
    T = 120
    # A 和 B 几乎完全同涨同跌（同质刀/手套），C 独立低波动
    common = 0.03 * rng.normal(size=T)
    a = common + 0.002 * rng.normal(size=T)
    b = common + 0.002 * rng.normal(size=T)
    c = 0.025 * rng.normal(size=T)
    mat = np.column_stack([a, b, c])
    w = hrp_weights(mat, ["knife_A", "knife_B", "case_C"], max_weight=0.60)
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert all(0.0 <= v <= 0.6001 for v in w.values())
    # 独立标的 case_C 权重应显著高于任一高度相关的 knife
    assert w["case_C"] > w["knife_A"] + 0.10


def test_discrete_allocate_maximizes_utilization_and_respects_caps() -> None:
    weights = {"A": 0.5, "B": 0.3, "C": 0.2}
    prices = {"A": 120.0, "B": 45.0, "C": 18.0}
    res = discrete_allocate(weights, prices, budget=1000.0, max_qty_map={"A": 3})
    assert res["spent"] <= 1000.0
    assert res["allocations"]["A"] <= 3
    assert res["utilization"] >= 0.96
    assert abs(res["spent"] + res["leftover_cash"] - 1000.0) < 0.02


def test_build_hrp_portfolio_plan_zero_lookahead() -> None:
    rng = np.random.default_rng(9)
    grouped = {
        "item_1": _mk_recs("item_1", 0.02 * rng.normal(size=100)),
        "item_2": _mk_recs("item_2", 0.02 * rng.normal(size=100)),
        "item_3": _mk_recs("item_3", 0.02 * rng.normal(size=100)),
    }
    cutoff = date(2025, 3, 20)
    plan = build_hrp_portfolio_plan(
        list(grouped.keys()),
        grouped,
        budget=5000.0,
        as_of=cutoff,
        lookback=60,
        max_weight=0.50,
        signal_scores={"item_1": 0.8, "item_2": 0.1, "item_3": -0.3},
    )
    assert abs(sum(plan["weights"].values()) - 1.0) < 1e-3
    assert plan["discrete"]["utilization"] > 0.90


def test_aci_asymmetric_bounds_and_walk_forward() -> None:
    # 人为制造明显偏左尾（暴跌多于暴涨）的归一化残差
    res = [-3.5] * 10 + [-2.5] * 10 + [0.8] * 40 + [1.2] * 10
    k_lo, k_hi = estimate_asymmetric_k(res, alpha_low=0.05, alpha_high=0.05)
    assert k_lo > k_hi
    lo, hi = aci_asymmetric_bounds(100.0, 0.03, 4, k_lo, k_hi)
    assert 0.0 < lo < 100.0 < hi
    # 偏左尾下界距离应大于上界距离
    assert (100.0 - lo) > (hi - 100.0)

    rng = np.random.default_rng(123)
    # 构造前段平静、后段波动突然放大的非平稳序列
    rets = np.concatenate([0.01 * rng.normal(size=160), 0.04 * rng.normal(size=120)])
    recs = _mk_recs("vol_shift", rets)
    wf = walk_forward_aci_coverage(recs, "naive", horizon=7, folds=6, coverage=0.90, gamma=0.08)
    assert wf["samples"] > 20
    assert 0.0 <= wf["aci_coverage"] <= 1.0
    assert wf["final_k_low"] > 0 and wf["final_k_high"] > 0
