"""Unit tests for live hybrid_50_50 scoring & TargetPortfolio contract."""

from __future__ import annotations

from cs_quant.hybrid_live import (
    build_target_portfolio_snapshot,
    load_hybrid_live_boost_map,
)


def _sample_rankings() -> list[dict]:
    items = [
        ("AK-47 | Skin A (Field-Tested)", 120.0, 2.4),
        ("AK-47 | Skin B (Field-Tested)", 210.0, 2.1),
        ("AK-47 | Skin C (Field-Tested)", 180.0, 2.0),  # 3rd gun -> blocked by category_cap=2
        ("★ Bayonet | Knife A (Factory New)", 2200.0, 1.9),
        ("★ Karambit | Expensive (Factory New)", 25000.0, 1.85),  # > 12% of 100k -> skipped by integer_qty
        ("★ Sport Gloves | Glove A (Field-Tested)", 1500.0, 1.7),
        ("Cheap Case", 1.5, 2.9),  # < min_price=20 -> skipped
    ]
    return [
        {
            "item_id": iid,
            "last_price": px,
            "hybrid_score_z": sc,
            "tier": "S" if sc >= 1.5 else "A",
            "family_agreement": "both_bull",
        }
        for iid, px, sc in items
    ]


def test_target_portfolio_enforces_cap_weight_and_integer_qty() -> None:
    tp = build_target_portfolio_snapshot(
        _sample_rankings(),
        account_id="test_paper",
        capital=100_000.0,
        platform="youpin",
        topk=10,
        n_drop=3,
        min_price=20.0,
        category_cap=2,
        max_weight_per_item=0.12,
        fear_greed_score=80.0,  # EXTREME_GREED -> risk_degree=0.50
        as_of_date="2026-12-31",
    )
    assert tp["schema_version"] == "target_portfolio.v1"
    assert tp["mode"] == "advisory_only"
    assert tp["rules"]["risk_degree"] == 0.50
    buys = tp["target_buys"]
    ids = [b["item_id"] for b in buys]

    # Cheap Case (< ¥20) and ¥25k Karambit (> 12% slot) must be excluded
    assert "Cheap Case" not in ids
    assert "★ Karambit | Expensive (Factory New)" not in ids
    # 3rd AK-47 blocked by category_cap=2
    assert "AK-47 | Skin C (Field-Tested)" not in ids
    assert tp["summary"]["category_capped_skips"] >= 1

    # Every buy must be whole-integer qty and <= max_weight_per_item (12%)
    for b in buys:
        assert isinstance(b["target_qty"], int) and b["target_qty"] >= 1
        assert b["target_weight"] <= 0.12 + 1e-6


def test_target_portfolio_suggests_sell_only_from_qlib_comb_bottom() -> None:
    rankings = _sample_rankings()
    # Add a weak held item that should land in comb bottom n_drop=1
    rankings.append({
        "item_id": "M4A4 | Weak Held (Field-Tested)",
        "last_price": 100.0,
        "hybrid_score_z": -1.5,
        "tier": "C",
        "family_agreement": "both_bear",
    })
    tp = build_target_portfolio_snapshot(
        rankings,
        capital=100_000.0,
        topk=3,
        n_drop=1,
        category_cap=2,
        current_holdings={
            "AK-47 | Skin A (Field-Tested)": 10,
            "M4A4 | Weak Held (Field-Tested)": 5,
        },
    )
    assert [s["item_id"] for s in tp["sell_suggestions"]] == ["M4A4 | Weak Held (Field-Tested)"]


def test_boost_map_missing_file_returns_empty(tmp_path) -> None:
    assert load_hybrid_live_boost_map(tmp_path / "does_not_exist.json") == {}
