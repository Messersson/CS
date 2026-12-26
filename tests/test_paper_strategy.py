from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from cs_quant.ai_autopilot import load_autopilot_account, reset_autopilot_account, save_autopilot_account
from cs_quant.data import MarketRecord
from cs_quant.paper_strategy import set_paper_auto, step_paper_strategy
from cs_quant.paper_trading import account_snapshot, load_account, reset_account


def _make_grouped(prices_by_day: list[tuple[date, float]]) -> dict[str, list[MarketRecord]]:
    out: dict[str, list[MarketRecord]] = {}
    for iid in ("AK-47 | Redline (Field-Tested)", "M4A4 | Asiimov (Field-Tested)"):
        out[iid] = [
            MarketRecord(
                item_id=iid,
                date=d,
                price=px,
                volume=100.0,
                supply=1000.0,
                rarity="Classified",
                sentiment=0.5,
                steam_index=100.0,
                open=px,
                high=px,
                low=px,
            )
            for d, px in prices_by_day
        ]
    return out


def test_paper_strategy_follow_scale_idempotent_and_t1_fill(tmp_path: Path) -> None:
    ledger = tmp_path / "paper_account.json"
    ap_path = tmp_path / "ai_autopilot_account.json"

    reset_account(initial_capital=10_000.0, platform="buff", max_single_position=0.50, ledger_path=ledger)
    set_paper_auto(True, ledger_path=ledger)

    d1 = date.today() - timedelta(days=2)
    d2 = date.today() - timedelta(days=1)

    reset_autopilot_account({"initial_capital": 20_000.0, "platform": "buff"}, path=ap_path)
    ap_acc = load_autopilot_account(ap_path)
    ap_acc["pending_buys"] = [
        {
            "order_id": "ap_buy_1",
            "item_id": "AK-47 | Redline (Field-Tested)",
            "signal_date": d1.isoformat(),
            "budget": 4_000.0,
            "max_qty": 20,
            "ref_price": 100.0,
            "p_up": 0.72,
            "reason": "test_buy",
        }
    ]
    ap_acc["pending_sells"] = []
    save_autopilot_account(ap_acc, ap_path)

    # Day 1: imports AI pending buy scaled by equity ratio (10,000 / 20,000 = 0.5 -> ¥2,000 budget), does NOT fill on signal day
    g1 = _make_grouped([(d1, 100.0)])
    r1 = step_paper_strategy(grouped=g1, ledger_path=ledger, autopilot_path=ap_path)
    assert r1["ran"] is True
    assert r1["imported"] == 1
    assert r1["executed"] == []
    assert r1["scale"] == pytest.approx(0.5)
    acc1 = load_account(ledger)
    assert len(acc1["auto"]["pending"]) == 1
    assert acc1["auto"]["pending"][0]["budget"] == pytest.approx(2_000.0)
    assert acc1["auto"]["pending"][0]["max_qty"] == 10

    # Same bar again -> idempotent (no duplicate import, no fill)
    r1_dup = step_paper_strategy(grouped=g1, ledger_path=ledger, autopilot_path=ap_path)
    assert r1_dup["ran"] is False
    assert r1_dup["reason"] == "up_to_date"

    # Day 2: next bar arrives -> executes BUY at Day 2 close (¥105.00), capped by max_qty=10 (¥1,050 <= ¥2,000)
    g2 = _make_grouped([(d1, 100.0), (d2, 105.0)])
    r2 = step_paper_strategy(grouped=g2, ledger_path=ledger, autopilot_path=ap_path)
    assert r2["ran"] is True
    assert len(r2["executed"]) == 1
    assert "BUY AK-47 | Redline (Field-Tested)×10@105.00" in r2["executed"][0]

    acc2 = load_account(ledger)
    assert acc2["auto"]["pending"] == []
    assert len(acc2["positions"]) == 1
    assert acc2["positions"][0]["qty"] == 10

    snap = account_snapshot(acc2, {"AK-47 | Redline (Field-Tested)": 108.0}, grouped=g2)
    assert snap["cash"] == pytest.approx(10_000.0 - 1_050.0)
    assert snap["market_value"] == pytest.approx(1_080.0)
    assert snap["auto"]["enabled"] is True


def test_paper_strategy_t7_blocks_early_sell_and_respects_disable(tmp_path: Path) -> None:
    ledger = tmp_path / "paper_account.json"
    ap_path = tmp_path / "ai_autopilot_account.json"

    reset_account(initial_capital=10_000.0, platform="buff", max_single_position=0.50, ledger_path=ledger)
    set_paper_auto(False, ledger_path=ledger)
    d1 = date.today() - timedelta(days=2)
    g1 = _make_grouped([(d1, 100.0)])
    r_off = step_paper_strategy(grouped=g1, ledger_path=ledger, autopilot_path=ap_path)
    assert r_off == {"ran": False, "reason": "auto_disabled"}

    # Re-enable, execute buy on d2, then try AI sell on d3 while inside T+7 -> skipped cleanly
    set_paper_auto(True, ledger_path=ledger)
    d2 = date.today() - timedelta(days=1)
    reset_autopilot_account({"initial_capital": 10_000.0, "platform": "buff"}, path=ap_path)
    ap_b = load_autopilot_account(ap_path)
    ap_b["pending_buys"] = [
        {
            "order_id": "b1",
            "item_id": "AK-47 | Redline (Field-Tested)",
            "signal_date": d1.isoformat(),
            "budget": 1_000.0,
            "ref_price": 100.0,
        }
    ]
    ap_b["pending_sells"] = []
    save_autopilot_account(ap_b, ap_path)
    step_paper_strategy(grouped=g1, ledger_path=ledger, autopilot_path=ap_path)
    step_paper_strategy(grouped=_make_grouped([(d1, 100.0), (d2, 100.0)]), ledger_path=ledger, autopilot_path=ap_path)

    d3 = date.today()
    ap_s = load_autopilot_account(ap_path)
    ap_s["pending_buys"] = []
    ap_s["pending_sells"] = [
        {
            "order_id": "s1",
            "item_id": "AK-47 | Redline (Field-Tested)",
            "signal_date": d2.isoformat(),
            "ref_price": 110.0,
            "reason": "TAKE_PROFIT",
        }
    ]
    save_autopilot_account(ap_s, ap_path)
    step_paper_strategy(grouped=_make_grouped([(d1, 100.0), (d2, 100.0)]), ledger_path=ledger, autopilot_path=ap_path)
    r_sell = step_paper_strategy(
        grouped=_make_grouped([(d1, 100.0), (d2, 100.0), (d3, 110.0)]),
        ledger_path=ledger,
        autopilot_path=ap_path,
    )
    assert r_sell["ran"] is True
    assert r_sell["executed"] == []
    assert any("T+7" in msg for msg in r_sell["log"])
    assert len(load_account(ledger)["positions"]) == 1
