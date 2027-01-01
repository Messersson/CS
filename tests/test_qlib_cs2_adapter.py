"""Unit tests for Qlib TopkDropoutStrategy CS2 adapter (T+7, no sell-high-buy-low)."""

from __future__ import annotations

from datetime import date, timedelta

from cs_quant.data import MarketRecord
from cs_quant.qlib_cs2_adapter import run_qlib_topk_dropout_cs2


def _make_panel(n_days: int = 30) -> tuple[dict[str, list[MarketRecord]], dict[str, dict[str, float]]]:
    start = date(2026, 1, 1)
    items = [f"AK-47 | Gun {i} (Field-Tested)" for i in range(6)] + [
        f"★ Bayonet | Knife {i} (Factory New)" for i in range(4)
    ]
    grouped: dict[str, list[MarketRecord]] = {}
    scores: dict[str, dict[str, float]] = {}
    for idx, iid in enumerate(items):
        px = 100.0 + idx * 10.0
        recs: list[MarketRecord] = []
        for t in range(n_days):
            d = start + timedelta(days=t)
            px = px * (1.003 if idx < 5 else 0.998)
            recs.append(
                MarketRecord(
                    item_id=iid,
                    date=d,
                    price=round(px, 2),
                    open=round(px, 2),
                    high=round(px * 1.01, 2),
                    low=round(px * 0.99, 2),
                    volume=50.0,
                    supply=500.0,
                    rarity="covert",
                    sentiment=0.0,
                    steam_index=100.0,
                )
            )
            # Flip rankings on day 12 to trigger dropout swaps after T+7 lock
            sc = float(10 - idx) if t < 12 else float(idx)
            scores.setdefault(d.isoformat(), {})[iid] = sc
        grouped[iid] = recs
    return grouped, scores


def test_qlib_topk_dropout_respects_t7_and_reduces_turnover() -> None:
    grouped, scores = _make_panel(20)
    low_turn = run_qlib_topk_dropout_cs2(scores, grouped, topk=4, n_drop=1, hold_thresh=7, rebalance_freq=7)
    high_turn = run_qlib_topk_dropout_cs2(scores, grouped, topk=4, n_drop=4, hold_thresh=7, rebalance_freq=7)
    zero_turn = run_qlib_topk_dropout_cs2(scores, grouped, topk=4, n_drop=0, hold_thresh=7, rebalance_freq=1)

    assert low_turn["buys"] == 5  # 4 initial (step 7) + 1 single dropout swap (step 14)
    assert high_turn["buys"] == 8  # 4 initial (step 7) + 4 full replacement swaps (step 14)
    assert zero_turn["buys"] == 4
    assert low_turn["turnover_x"] < high_turn["turnover_x"]
    assert low_turn["fees"] < high_turn["fees"]
    # Category cap=1 across 2 categories (gun, knife) should cap open buys cleanly
    capped = run_qlib_topk_dropout_cs2(scores, grouped, topk=4, n_drop=1, hold_thresh=7, category_cap=1)
    assert capped["category_capped_skips"] > 0
    # Integer lot execution: items above per_slot cannot be fractionally bought
    whole = run_qlib_topk_dropout_cs2(
        scores, grouped, initial_capital=500.0, topk=4, n_drop=1, hold_thresh=7, max_weight_per_item=0.25, integer_qty=True
    )
    assert whole["buys"] >= 1
    assert whole["final_equity"] > 0.0
