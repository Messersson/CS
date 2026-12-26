"""审计修复回归测试：成交价滞后一根 bar、成本硬门槛、实盘挂单次日成交、台账实时/回填分家、停更标的剔除。"""

from __future__ import annotations

from datetime import date, timedelta
from math import sin
from pathlib import Path

import pytest

from cs_quant.ai_autopilot import (
    AutopilotConfig,
    _exec_bar_price,
    _plan_diversified_buys,
    _resolve_cost_models,
    _stress_cost_model,
    load_autopilot_account,
    reset_autopilot_account,
    step_autopilot_live,
)
from cs_quant.auto_optimizer import run_optimization_cycle
from cs_quant.data import MarketRecord
from cs_quant.forecast_tracker import load_ledger, record_forecast_run, summarize_tracking
from cs_quant.market_boards import compute_all_boards


def _build_panel(n_days: int = 160, n_items: int = 12) -> dict[str, list[MarketRecord]]:
    start = date(2026, 6, 1)
    grouped: dict[str, list[MarketRecord]] = {}
    for i in range(n_items):
        iid = f"Item_{i:02d}"
        if i % 3 == 0:
            iid = f"AK-47 | Test_{i}"
        elif i % 3 == 1:
            iid = f"★ Knife | Test_{i}"
        else:
            iid = f"Case_{i}"
        recs: list[MarketRecord] = []
        price = 200.0 + i * 80.0
        for d in range(n_days):
            cur = start + timedelta(days=d)
            drift = 0.0018 if i % 2 == 0 else -0.0008
            wave = 0.015 * sin(d / 4.5 + i * 0.7)
            nxt = max(10.0, price * (1.0 + drift + wave))
            hi = max(price, nxt) * 1.015
            lo = min(price, nxt) * 0.985
            recs.append(
                MarketRecord(
                    item_id=iid,
                    date=cur,
                    price=round(nxt, 2),
                    volume=100.0,
                    supply=1000.0,
                    rarity=0.5,
                    sentiment=0.0,
                    steam_index=100.0,
                    open=round(price, 2),
                    high=round(hi, 2),
                    low=round(lo, 2),
                )
            )
            price = nxt
        grouped[iid] = recs
    return grouped


def test_exec_bar_price_uses_close_not_open() -> None:
    rec = MarketRecord(
        item_id="X",
        date=date(2026, 1, 2),
        price=105.0,
        volume=0.0,
        supply=0.0,
        rarity="",
        sentiment=0.0,
        steam_index=100.0,
        open=100.0,
        high=106.0,
        low=99.0,
    )
    # open=100 是前收（信号日收盘），成交必须落在执行日收盘 105
    assert _exec_bar_price(rec) == 105.0


def test_plan_diversified_buys_requires_positive_net_and_stress_cost() -> None:
    close_map = {"weak": 100.0, "edge": 100.0, "strong": 100.0}
    candidates = [
        ("weak", {"p_up": 0.70, "edge": 0.20, "exp_ret": 0.010, "vol": 0.03, "driver": "weak"}),
        ("edge", {"p_up": 0.70, "edge": 0.20, "exp_ret": 0.032, "vol": 0.03, "driver": "edge"}),
        ("strong", {"p_up": 0.72, "edge": 0.22, "exp_ret": 0.060, "vol": 0.03, "driver": "strong"}),
    ]
    cfg = AutopilotConfig(
        initial_capital=10_000.0,
        platform="buff",
        sizing_mode="inverse_vol",
        max_positions=5,
        max_single_weight=0.25,
        cash_reserve=0.0,
        horizon=7,
    ).normalized()
    cm, _, _ = _resolve_cost_models(cfg)
    stress_cm = _stress_cost_model(cfg, cm)

    # 1) 旧行为：fee_only 下 exp_ret=3.2% 扣 2.5% 费后仍为正，但叠加价差+滑点后为负
    plan_no_stress = _plan_diversified_buys(
        candidates, close_map, {}, cfg, cm, 10_000.0, 10_000.0, 5, stress_cm=None
    )
    ids_no_stress = {iid for iid, *_ in plan_no_stress}
    assert "weak" not in ids_no_stress  # 扣 fee_only 成本后为负 → 任何模式下都不买
    assert "edge" in ids_no_stress

    # 2) 新默认：再加保守成本压力测试，只有 strong 通过
    plan_stress = _plan_diversified_buys(
        candidates, close_map, {}, cfg, cm, 10_000.0, 10_000.0, 5, stress_cm=stress_cm
    )
    ids_stress = {iid for iid, *_ in plan_stress}
    assert ids_stress == {"strong"}


def test_live_autopilot_queues_buys_then_fills_on_next_bar_close(tmp_path: Path) -> None:
    grouped = _build_panel()
    ledger = tmp_path / "ap_pending.json"
    reset_autopilot_account(
        {
            "initial_capital": 50_000.0,
            "engine": "blend",
            "platform": "buff",
            "cost_mode": "fee_only",
            "buy_threshold": 0.05,
            "max_positions": 4,
            "max_single_weight": 0.25,
            "cash_reserve": 0.10,
            "horizon": 7,
        },
        grouped=grouped,
        path=ledger,
    )
    last_date = grouped["AK-47 | Test_0"][-1].date

    snap1 = step_autopilot_live(grouped=grouped, path=ledger)
    acc1 = load_autopilot_account(ledger)
    assert acc1["open_lots"] == []  # 信号日当天绝不成交
    assert len(acc1["pending_buys"]) >= 1
    assert {o["item_id"] for o in acc1["pending_buys"]} <= set(grouped)
    assert all(o["signal_date"] == last_date.isoformat() for o in acc1["pending_buys"])
    assert len(snap1["pending_buys"]) == len(acc1["pending_buys"])

    # 推进一根新 bar（open=前收、close 明显更高），模拟下一交易日行情
    next_date = last_date + timedelta(days=1)
    for iid, recs in grouped.items():
        last = recs[-1]
        new_px = round(last.price * 1.03, 2)
        recs.append(
            MarketRecord(
                item_id=iid,
                date=next_date,
                price=new_px,
                volume=100.0,
                supply=1000.0,
                rarity=0.5,
                sentiment=0.0,
                steam_index=100.0,
                open=last.price,
                high=round(max(last.price, new_px) * 1.01, 2),
                low=round(min(last.price, new_px) * 0.99, 2),
            )
        )

    snap2 = step_autopilot_live(grouped=grouped, path=ledger)
    acc2 = load_autopilot_account(ledger)
    lots = [l for l in acc2["open_lots"] if l.get("exec_price_basis") == "next_bar_close"]
    assert len(lots) >= 1
    assert snap2["summary"]["buy_count"] == len(lots)
    for lot in lots:
        iid = lot["item_id"]
        assert lot["signal_date"] == last_date.isoformat()
        # 成交价必须是下一根 bar 的收盘价，而不是信号日收盘/新 bar 开盘
        assert lot["entry_raw_price"] == pytest.approx(grouped[iid][-1].price)
        assert lot["entry_raw_price"] > grouped[iid][-2].price
        assert lot["entry_date"] == date.today().isoformat()
        assert (date.fromisoformat(lot["unlock_date"]) - date.today()).days == 7
    # 当日已 step 过，不会在同一交易日再次生成新挂单
    assert acc2["pending_buys"] == []


def _forecast_payload(as_of: str, *, origin: str | None = None) -> dict:
    payload = {
        "item_id": "Item X",
        "as_of_price_date": as_of,
        "last_price": 100.0,
        "horizon": 2,
        "data_source": "steamdt_real",
        "data_provenance": {"is_synthetic": False},
        "annualized_volatility": 0.30,
        "models": [
            {
                "model_id": "m1",
                "name": "M1",
                "interval_k": 2.2,
                "shrink": 0.0,
                "forecast": [
                    {"date": (date.fromisoformat(as_of) + timedelta(days=1)).isoformat(), "price": 101.0, "lower": 96.0, "upper": 106.0},
                    {"date": (date.fromisoformat(as_of) + timedelta(days=2)).isoformat(), "price": 102.0, "lower": 96.0, "upper": 108.0},
                ],
            }
        ],
    }
    if origin:
        payload["forecast_origin"] = origin
    return payload


def test_ledger_separates_live_and_backfill_and_optimizer_requires_live_evidence(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    state = tmp_path / "state.json"
    hist = tmp_path / "history.jsonl"
    # 回填台账（批量生成的历史预测）
    assert record_forecast_run(_forecast_payload("2026-12-01", origin="backfill"), ledger_path=ledger) == 1
    # 同一 (item, as_of, horizon, model) 的实时前瞻预测不得被回填记录去重掉
    assert record_forecast_run(_forecast_payload("2026-12-01"), ledger_path=ledger) == 1
    rows = load_ledger(ledger)
    assert len(rows) == 2
    assert {r["origin"] for r in rows} == {"backfill", "live"}

    actual_index = {"Item X": {"2026-12-02": 101.5, "2026-12-03": 102.5}}
    live_sum = summarize_tracking(ledger_path=ledger, actual_index=actual_index, source_bucket="real", origin="live")
    all_sum = summarize_tracking(ledger_path=ledger, actual_index=actual_index, source_bucket="real")
    assert live_sum["matured_forecasts"] == 1
    assert all_sum["matured_forecasts"] == 2

    res = run_optimization_cycle(
        source_bucket="real",
        ledger_path=ledger,
        state_path=state,
        history_path=hist,
        actual_index=actual_index,
    )
    assert res["ok"] is True
    st = res["state"]
    # 实时到期样本只有 1 条（< MIN_MATURED_FOR_ADAPT=20）：回填台账不得改写生产参数
    assert st["evidence_status"] == "insufficient_live_evidence"
    assert st["gate_status"] == "kept_previous_insufficient_live_evidence"
    assert st["model_weights"] == {}
    assert st["shrink_overrides"] == {}


def test_market_boards_exclude_stale_items() -> None:
    start = date(2026, 10, 1)
    days = 50
    grouped: dict[str, list[MarketRecord]] = {}
    for i in range(16):
        iid = f"AK-47 | Fresh{i} (Field-Tested)"
        base = 50.0 + i * 35.0
        recs = []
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
                )
            )
        grouped[iid] = recs

    # 停更标的：最后日期早 10 天，但尾部一天 +200% 的涨幅足以霸榜
    stale_id = "AK-47 | Stale (Field-Tested)"
    stale = []
    for d in range(days):
        px = 100.0 if d < days - 1 else 300.0
        stale.append(
            MarketRecord(
                item_id=stale_id,
                date=start + timedelta(days=d - 10),
                price=px,
                volume=5.0,
                supply=0.0,
                rarity="Classified",
                sentiment=0.0,
                steam_index=100.0,
                open=100.0,
                high=px,
                low=100.0,
                source="steamdt_real",
                active_hours=5.0,
            )
        )
    grouped[stale_id] = stale

    boards = compute_all_boards(grouped, {k: k for k in grouped}, top_n=10, horizon=7)
    assert boards["pool_size"] == 16
    for side in ("real", "forecast_7d"):
        for key, rows in boards[side].items():
            assert all(r["item_id"] != stale_id for r in rows), (side, key)
