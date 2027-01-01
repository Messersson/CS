"""Unit tests for upstream-grounded CS2 market sentiment adapters."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from cs_quant.data import MarketRecord
from cs_quant.panel_ml import build_panel_matrix
from cs_quant.upstream_sentiment import (
    backtest_hackingthemarkets_strategies,
    build_fingpt_v3_sentiment_prompt,
    combine_linguistic_and_quant_sentiment,
    compute_cnn7_cs2_fear_greed,
    cs2_price_surprise_impact,
)


def _synth_grouped(n_days: int = 85, perturb_last: bool = False) -> dict[str, list[MarketRecord]]:
    rng = np.random.default_rng(19)
    start = date(2026, 1, 1)
    names = (
        [f"AK-47 | Rifle {i} (Field-Tested)" for i in range(6)]
        + [f"★ Bayonet | Knife {i} (Factory New)" for i in range(4)]
        + [f"★ Sport Gloves | Glove {i} (Field-Tested)" for i in range(4)]
        + [f"Chroma Case {i}" for i in range(4)]
    )
    out: dict[str, list[MarketRecord]] = {}
    for i, iid in enumerate(names):
        px = 120.0 + i * 15.0
        recs: list[MarketRecord] = []
        for t in range(n_days):
            r = float(rng.normal(0.0005, 0.025))
            if perturb_last and t == n_days - 1:
                r = -0.35
            px = max(5.0, px * (1.0 + r))
            recs.append(
                MarketRecord(
                    item_id=iid,
                    date=start + timedelta(days=t),
                    price=round(px, 2),
                    open=round(px * 0.995, 2),
                    high=round(px * 1.015, 2),
                    low=round(px * 0.985, 2),
                    volume=100.0,
                    supply=1000.0,
                    rarity="covert",
                    sentiment=0.0,
                    steam_index=100.0,
                )
            )
        out[iid] = recs
    return out


def test_cnn7_is_strictly_causal_and_emits_7_indicators() -> None:
    p1 = build_panel_matrix(_synth_grouped(85, False), horizon=7, include_live_tail=True)
    p2 = build_panel_matrix(_synth_grouped(85, True), horizon=7, include_live_tail=True)

    r1 = compute_cnn7_cs2_fear_greed(p1)
    r2 = compute_cnn7_cs2_fear_greed(p2)

    assert len(r1["latest_indicators_report"]) == 7
    names = {x["indicator"] for x in r1["latest_indicators_report"]}
    assert "Safe Haven Demand" in names
    assert "Put and Call Options" in names

    # Every day strictly before the last perturbed day is bit-identical
    for a, b in zip(r1["daily"][:-1], r2["daily"][:-1]):
        assert a["fear_greed_7"] == b["fear_greed_7"]
        assert a["put_call_ratio"] == b["put_call_ratio"]
    assert r2["daily"][-1]["fear_greed_7"] < r1["daily"][-1]["fear_greed_7"]


def test_fingpt_upstream_quantitative_sentiment_and_prompt() -> None:
    imp = cs2_price_surprise_impact(0.08, 0.01, threshold=0.03)
    assert imp["label"] == "positive"
    assert imp["surprise"] > 0.05

    combined = combine_linguistic_and_quant_sentiment("neutral", -0.09, 0.0, threshold=0.03)
    assert combined["linguistic_label"] == "neutral"
    assert combined["quantitative_impact"]["label"] == "negative"
    assert combined["combined_score"] == -0.5

    prompt = build_fingpt_v3_sentiment_prompt("Valve removed Prisma 2 Case from rare drop pool")
    assert "{negative/neutral/positive}" in prompt


def test_hackingthemarkets_three_strategies_run_cleanly() -> None:
    g = _synth_grouped(85, False)
    panel = build_panel_matrix(g, horizon=7, include_live_tail=True)
    cnn7 = compute_cnn7_cs2_fear_greed(panel)
    res = backtest_hackingthemarkets_strategies(cnn7["daily"], g, platform="youpin")
    assert len(res["strategies"]) == 3
    assert "buy_and_hold_net_return" in res
