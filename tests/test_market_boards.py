from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from cs_quant.data import MarketRecord
from cs_quant.market_boards import (
    BOARD_KEYS,
    archive_market_boards_snapshot,
    compute_all_boards,
    evaluate_board_forecasts,
)


def _make_panel(days: int = 50, n_items: int = 16) -> dict[str, list[MarketRecord]]:
    start = date(2026, 10, 1)
    out: dict[str, list[MarketRecord]] = {}
    for i in range(n_items):
        iid = f"AK-47 | BoardTest{i} (Field-Tested)"
        recs: list[MarketRecord] = []
        base = 50.0 + i * 35.0
        for d in range(days):
            drift = (0.012 if i % 2 == 0 else -0.008) * (1.0 + 0.1 * (d % 5))
            px = round(max(10.0, base * ((1.0 + drift) ** (d / 3.0))), 2)
            recs.append(
                MarketRecord(
                    item_id=iid,
                    date=start + timedelta(days=d),
                    price=px,
                    volume=float(4 + (i + d) % 18),
                    supply=0.0,
                    rarity="Classified",
                    sentiment=0.0,
                    steam_index=100.0,
                    open=round(px * 0.98, 2),
                    high=round(px * 1.04, 2),
                    low=round(px * 0.96, 2),
                    has_real_volume=False,
                    has_real_supply=False,
                    source="steamdt_real",
                    active_hours=4 + (i + d) % 18,
                    intraday_rv=0.03 + 0.005 * ((i + d) % 10),
                    dip_recovery=0.2 + 0.05 * (i % 6),
                )
            )
        out[iid] = recs
    return out


def test_compute_all_boards_and_archive_hit_at_10(tmp_path: Path) -> None:
    grouped = _make_panel()
    zh = {k: f"中文_{k}" for k in grouped}
    boards = compute_all_boards(grouped, zh, top_n=10, horizon=7)

    assert boards["top_n"] == 10
    assert boards["pool_size"] == 16
    for k in BOARD_KEYS:
        assert len(boards["real"][k]) == 10
        assert len(boards["forecast_7d"][k]) == 10
        assert [r["rank"] for r in boards["real"][k]] == list(range(1, 11))
        assert [r["rank"] for r in boards["forecast_7d"][k]] == list(range(1, 11))

    # Archive day 1 and matured day 1+7
    hist = tmp_path / "boards.jsonl"
    res1 = archive_market_boards_snapshot(boards, path=hist)
    assert res1["archived_days"] == 1
    assert res1["matured_pairs"] == 0

    matured_date = boards["target_date_7d"]
    b_future = {**boards, "latest_date": matured_date, "target_date_7d": (date.fromisoformat(matured_date) + timedelta(days=7)).isoformat()}
    res2 = archive_market_boards_snapshot(b_future, path=hist)
    assert res2["archived_days"] == 2
    assert res2["matured_pairs"] == 1
    assert res2["hit_at_10"]["gainers"]["samples"] == 1
    assert 0.0 <= res2["hit_at_10"]["gainers"]["hit_at_10"] <= 1.0
