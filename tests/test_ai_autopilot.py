from __future__ import annotations

import json
from datetime import date, timedelta
from math import sin
from pathlib import Path

import pytest

from cs_quant.ai_autopilot import (
    AutopilotConfig,
    load_autopilot_account,
    mark_autopilot_live,
    reset_autopilot_account,
    run_autopilot_simulation,
    save_autopilot_account,
    step_autopilot_live,
)
from cs_quant.costs import CostModel, get_cost_preset
from cs_quant.data import MarketRecord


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


@pytest.mark.parametrize("engine", ["wyckoff_panel", "direction_stack", "blend"])
def test_autopilot_simulation_invariants(engine: str) -> None:
    grouped = _build_panel()
    cfg = AutopilotConfig(
        initial_capital=100_000.0,
        platform="buff",
        engine=engine,
        horizon=7,
        lookback_days=60,
        rebalance_every=3,
        refit_every=15,
        max_positions=4,
        max_single_weight=0.25,
        buy_threshold=0.03,
    )
    res = run_autopilot_simulation(cfg, grouped=grouped)
    s = res["summary"]
    assert s["initial_capital"] == 100_000.0
    assert s["trading_days"] >= 30
    assert len(res["equity_curve"]) == s["trading_days"]

    # 权益恒等式：现金 + 持仓市值 == 总资产
    last_pt = res["equity_curve"][-1]
    assert last_pt["equity"] == pytest.approx(last_pt["cash"] + last_pt["market_value"], abs=0.05)

    # 强制 T+7：所有已平仓交易持有天数 >= 7 天
    for tr in res["trades"]:
        assert tr["hold_days"] >= 7

    # 归因守恒：单饰品总盈亏之和 == 已实现 + 浮动
    attr_sum = sum(float(r["total_pnl"]) for r in res["item_attribution"])
    expected_sum = float(s["realized_pnl"]) + float(s["unrealized_pnl"])
    assert attr_sum == pytest.approx(expected_sum, abs=0.5)


def test_persistent_autopilot_starts_today_without_backdating(tmp_path: Path) -> None:
    grouped = _build_panel()
    ledger = tmp_path / "ai_autopilot.json"

    snap0 = reset_autopilot_account(
        {"initial_capital": 50_000.0, "engine": "wyckoff_panel", "buy_threshold": 0.03},
        grouped=grouped,
        path=ledger,
    )
    assert ledger.exists()
    assert snap0["summary"]["initial_capital"] == 50_000.0

    loaded = load_autopilot_account(ledger)
    today = date.today()
    assert loaded["config"]["initial_capital"] == 50_000.0
    # 严格从当前日起算：无历史持仓、无历史成交、无历史净值曲线
    assert loaded["started_at_date"] == today.isoformat()
    assert loaded["open_lots"] == []
    assert loaded["closed_trades"] == []
    assert [pt["date"] for pt in loaded["equity_curve"]] == [today.isoformat()]
    assert loaded["cash"] == 50_000.0

    # 禁止以「近 N 天」回溯历史日期提前建仓
    with pytest.raises(ValueError):
        reset_autopilot_account(
            {"initial_capital": 50_000.0, "engine": "wyckoff_panel"},
            seed_days=40,
            grouped=grouped,
            path=ledger,
        )

    snap_mtm = mark_autopilot_live(execute_exits=True, grouped=grouped, path=ledger)
    assert snap_mtm["summary"]["final_equity"] == pytest.approx(50_000.0, abs=0.01)

    snap_step = step_autopilot_live(grouped=grouped, path=ledger)
    assert snap_step["decision_log"]
    loaded = load_autopilot_account(ledger)
    # 今日成交只能落在今日，且解锁日严格为 T+7
    for lot in loaded["open_lots"]:
        assert lot["entry_date"] == today.isoformat()
        assert (date.fromisoformat(lot["unlock_date"]) - today).days == 7
        assert lot["entry_raw_price"] <= float(grouped[lot["item_id"]][-1].price)
    for tr in loaded["closed_trades"]:
        assert tr["entry_date"] >= today.isoformat()
        assert tr["hold_days"] >= 7
    # 同一交易日重复执行不会再次开新仓
    buys_before = loaded["buy_count"]
    step_autopilot_live(grouped=grouped, path=ledger)
    loaded = load_autopilot_account(ledger)
    assert loaded["buy_count"] == buys_before


def _live_account_with_lot(
    ledger: Path,
    grouped: dict[str, list[MarketRecord]],
    *,
    entry_date: date,
    unlock_date: date,
    started_date: date,
) -> None:
    reset_autopilot_account(
        {"initial_capital": 50_000.0, "engine": "wyckoff_panel", "take_profit": 0.05, "stop_loss": 0.05},
        grouped=grouped,
        path=ledger,
    )
    acc = load_autopilot_account(ledger)
    iid = "AK-47 | Test_0"
    raw_close = float(grouped[iid][-1].price)
    entry_px = round(raw_close * 0.5, 2)  # 成本仅为现价一半 → 止盈信号必定触发
    cm = get_cost_preset("buff")
    qty = 2
    cost_basis = round(qty * entry_px * cm.buy_cost_multiplier, 2)
    acc["started_at_date"] = started_date.isoformat()
    acc["cash"] = round(float(acc["cash"]) - cost_basis, 2)
    acc["peak_equity"] = 50_000.0
    acc["open_lots"] = [
        {
            "lot_id": "lot_test",
            "item_id": iid,
            "signal_date": entry_date.isoformat(),
            "entry_date": entry_date.isoformat(),
            "unlock_date": unlock_date.isoformat(),
            "qty": qty,
            "entry_raw_price": entry_px,
            "entry_exec_price": round(entry_px * cm.buy_cost_multiplier, 2),
            "cost_basis": cost_basis,
            "entry_fees": round(qty * entry_px * cm.side_slippage, 2),
            "last_price": entry_px,
            "entry_prob": 0.7,
            "entry_reason": "test",
            "entry_analysis": {},
            "entry_features": [],
        }
    ]
    acc["equity_curve"] = [
        {
            "date": started_date.isoformat(),
            "equity": round(float(acc["cash"]) + qty * entry_px, 2),
            "cash": float(acc["cash"]),
            "market_value": round(qty * entry_px, 2),
            "benchmark_equity": 50_000.0,
            "drawdown": 0.0,
            "exposure": round(qty * entry_px / 50_000.0, 4),
            "open_count": 1,
        }
    ]
    save_autopilot_account(acc, ledger)


def test_live_autopilot_blocks_sell_inside_t7_even_at_take_profit(tmp_path: Path) -> None:
    grouped = _build_panel()
    ledger = tmp_path / "ai_autopilot.json"
    today = date.today()
    _live_account_with_lot(
        ledger,
        grouped,
        entry_date=today,
        unlock_date=today + timedelta(days=7),
        started_date=today,
    )
    snap = mark_autopilot_live(execute_exits=True, grouped=grouped, path=ledger)
    loaded = load_autopilot_account(ledger)
    assert len(loaded["open_lots"]) == 1
    assert loaded["closed_trades"] == []
    assert loaded["t7_lock_blocks"] >= 1
    assert snap["summary"]["sell_count"] == 0

    snap_step = step_autopilot_live(grouped=grouped, path=ledger)
    loaded = load_autopilot_account(ledger)
    assert any(l.get("lot_id") == "lot_test" for l in loaded["open_lots"])
    assert loaded["closed_trades"] == []
    assert snap_step["summary"]["sell_count"] == 0
    # step 新买入的批次同样必须全部处于 T+7 锁定期内
    for lot in loaded["open_lots"]:
        assert lot["entry_date"] == today.isoformat()
        assert (date.fromisoformat(lot["unlock_date"]) - today).days == 7


def test_live_autopilot_sells_only_after_t7_at_real_close(tmp_path: Path) -> None:
    grouped = _build_panel()
    ledger = tmp_path / "ai_autopilot.json"
    today = date.today()
    entry = today - timedelta(days=8)
    _live_account_with_lot(
        ledger,
        grouped,
        entry_date=entry,
        unlock_date=today - timedelta(days=1),
        started_date=entry,
    )
    # 第 1 次盯市：止盈信号在信号日收盘生成，只挂卖单，当日绝不成交（消除同 bar 偏差）
    mark_autopilot_live(execute_exits=True, grouped=grouped, path=ledger)
    loaded = load_autopilot_account(ledger)
    signal_date = grouped["AK-47 | Test_0"][-1].date
    assert len(loaded["open_lots"]) == 1
    assert loaded["closed_trades"] == []
    assert len(loaded["pending_sells"]) == 1
    assert loaded["pending_sells"][0]["lot_id"] == "lot_test"
    assert loaded["pending_sells"][0]["signal_date"] == signal_date.isoformat()
    assert loaded["pending_sells"][0]["reason"] == "TAKE_PROFIT"

    # 同一天重复盯市（行情未推进）不得成交，也不重复挂单
    mark_autopilot_live(execute_exits=True, grouped=grouped, path=ledger)
    loaded = load_autopilot_account(ledger)
    assert len(loaded["open_lots"]) == 1
    assert len(loaded["pending_sells"]) == 1
    assert loaded["closed_trades"] == []

    # 推进一根新 bar：卖单才按该 bar 的真实收盘价成交
    next_date = signal_date + timedelta(days=1)
    last = grouped["AK-47 | Test_0"][-1]
    next_px = round(float(last.price) * 1.05, 2)
    grouped["AK-47 | Test_0"].append(
        MarketRecord(
            item_id="AK-47 | Test_0",
            date=next_date,
            price=next_px,
            volume=100.0,
            supply=1000.0,
            rarity=0.5,
            sentiment=0.0,
            steam_index=100.0,
            open=last.price,
            high=round(max(last.price, next_px) * 1.01, 2),
            low=round(min(last.price, next_px) * 0.99, 2),
        )
    )
    mark_autopilot_live(execute_exits=True, grouped=grouped, path=ledger)
    loaded = load_autopilot_account(ledger)
    assert loaded["open_lots"] == []
    assert loaded["pending_sells"] == []
    assert len(loaded["closed_trades"]) == 1
    trade = loaded["closed_trades"][0]
    assert trade["exit_price"] == next_px  # 成交价必须是下一根 bar 的收盘价
    assert trade["signal_date"] == signal_date.isoformat()
    assert trade["exec_price_basis"] == "next_bar_close"
    assert trade["exit_date"] == today.isoformat()
    assert trade["hold_days"] == 8 >= 7


def test_tainted_backdated_live_account_is_auto_reset(tmp_path: Path) -> None:
    ledger = tmp_path / "ai_autopilot.json"
    cfg = AutopilotConfig(initial_capital=30_000.0).normalized()
    tainted = {
        "created_at": "2026-12-25T04:40:59+00:00",
        "updated_at": "2026-12-25T04:40:59+00:00",
        "mode": "live_autopilot",
        "started_at_date": None,
        "config": cfg.__dict__,
        "cash": 87_419.17,
        "peak_equity": 103_940.26,
        "realized_pnl": 2_599.17,
        "total_fees_paid": 0.0,
        "total_traded_notional": 0.0,
        "buy_count": 5,
        "sell_count": 4,
        "t7_lock_blocks": 0,
        "kill_switch_triggered": False,
        "kill_switch_reason": None,
        "bench_shares": {},
        "start_closes": {},
        "open_lots": [
            {
                "item_id": "A",
                "entry_date": "2026-12-07",
                "unlock_date": "2026-12-14",
                "qty": 1,
                "entry_raw_price": 100.0,
                "cost_basis": 101.2,
            }
        ],
        "closed_trades": [
            {"item_id": "A", "entry_date": "2026-11-23", "exit_date": "2026-12-22", "hold_days": 29}
        ],
        "equity_curve": [{"date": "2026-09-27", "equity": 100_000.0, "cash": 100_000.0}],
        "decision_log": [],
        "last_date": "2026-12-25",
    }
    ledger.write_text(json.dumps(tainted, ensure_ascii=False), encoding="utf-8")
    loaded = load_autopilot_account(ledger)
    assert loaded["started_at_date"] == date.today().isoformat()
    assert loaded["open_lots"] == []
    assert loaded["closed_trades"] == []
    assert loaded["cash"] == 30_000.0
    assert loaded["realized_pnl"] == 0.0
    assert [pt["date"] for pt in loaded["equity_curve"]] == [date.today().isoformat()]


def test_paper_account_lock_cannot_be_weakened_and_rejects_early_sell(tmp_path: Path) -> None:
    from cs_quant.paper_trading import place_paper_order, reset_account

    ledger = tmp_path / "paper.json"
    reset_account(initial_capital=10_000.0, ledger_path=ledger)
    weak = CostModel(fee_rate=0.025, half_spread=0.008, slippage=0.004, trade_lock_days=0)
    buy = place_paper_order(
        item_id="AWP | Test",
        side="BUY",
        price=100.0,
        qty=10.0,
        order_date=date(2026, 5, 1),
        cost_model=weak,
        ledger_path=ledger,
    )
    assert buy["ok"]
    same_day = place_paper_order(
        item_id="AWP | Test",
        side="SELL",
        price=110.0,
        qty=10.0,
        order_date=date(2026, 5, 1),
        cost_model=weak,
        ledger_path=ledger,
    )
    assert not same_day["ok"]
    assert "冷却" in same_day["order"]["reason"]
    day6 = place_paper_order(
        item_id="AWP | Test",
        side="SELL",
        price=110.0,
        qty=10.0,
        order_date=date(2026, 5, 7),
        cost_model=weak,
        ledger_path=ledger,
    )
    assert not day6["ok"]
    day7 = place_paper_order(
        item_id="AWP | Test",
        side="SELL",
        price=110.0,
        qty=10.0,
        order_date=date(2026, 5, 8),
        cost_model=weak,
        ledger_path=ledger,
    )
    assert day7["ok"]


def test_fee_and_withdrawal_accounting() -> None:
    grouped = _build_panel()
    res = run_autopilot_simulation(
        AutopilotConfig(
            initial_capital=100_000.0,
            platform="buff",
            fee_rate=0.025,
            withdraw_fee_rate=0.01,
            engine="wyckoff_panel",
            lookback_days=60,
            buy_threshold=0.03,
        ),
        grouped=grouped,
    )
    s = res["summary"]
    fb = res["fee_breakdown"]
    assert fb["withdraw_fee_rate"] == pytest.approx(0.01)
    assert s["withdraw_fee"] > 0
    # 扣除提现费和在仓变现费后，真实提现到手净值严格低于场内账面净值
    assert s["cash_out_equity"] < s["final_equity"]
    assert s["cash_out_pnl"] == pytest.approx(s["cash_out_equity"] - s["initial_capital"], abs=0.05)

    # 平台横向对比：包含 6 个主流平台，且 Steam 因高交易费显著低于 BUFF / 悠悠
    comp = {row["platform"]: row for row in res["platform_comparison"]}
    assert set(comp.keys()) == {"buff", "youpin", "csfloat", "c5", "steam", "otc_low"}
    assert comp["steam"]["round_trip_cash_out"] > comp["buff"]["round_trip_cash_out"]
    assert comp["csfloat"]["withdraw_fee_rate"] == pytest.approx(0.025)
    assert comp["buff"]["withdraw_fee_rate"] == pytest.approx(0.01)


def test_trade_journal_persistence_and_export(tmp_path: Path) -> None:
    from cs_quant.trade_journal import (
        append_journal_entries,
        export_trade_journal_csv,
        export_trade_journal_jsonl,
        load_trade_journal,
        trade_journal_stats,
    )

    jf = tmp_path / "journal.jsonl"
    feats = [0.1 * i for i in range(17)]
    sample_buy = {
        "account_mode": "live_autopilot",
        "engine": "blend",
        "platform": "buff",
        "action": "BUY",
        "lot_id": "lot1",
        "item_id": "AK-47 | Redline",
        "signal_date": "2026-12-01",
        "exec_date": "2026-12-02",
        "raw_market_price": 120.5,
        "exec_price": 121.95,
        "qty": 2,
        "notional": 243.9,
        "buy_reason": "P(UP)=64.2% · 威科夫强承接 CLV=+0.12",
        "buy_analysis": {"p_up": 0.642, "p_lr": 0.66, "p_hgb": 0.62, "p_et": 0.63, "edge": 0.142},
        "features": feats,
    }
    sample_sell = {
        "account_mode": "live_autopilot",
        "engine": "blend",
        "platform": "buff",
        "action": "SELL",
        "lot_id": "lot1",
        "item_id": "AK-47 | Redline",
        "signal_date": "2026-12-01",
        "exec_date": "2026-12-12",
        "raw_market_price": 140.0,
        "exec_price": 134.8,
        "qty": 2,
        "notional": 269.6,
        "hold_days": 10,
        "exit_reason": "TAKE_PROFIT",
        "net_pnl": 25.7,
        "net_return": 0.1054,
        "label_win": 1,
        "buy_reason": sample_buy["buy_reason"],
        "entry_analysis": sample_buy["buy_analysis"],
        "entry_features": feats,
    }
    r1 = append_journal_entries([sample_buy, sample_sell], journal_path=jf)
    assert r1 == {"appended": 2, "skipped_duplicates": 0}
    # 幂等去重：重复追加不应产生脏数据
    r2 = append_journal_entries([sample_buy, sample_sell], journal_path=jf)
    assert r2 == {"appended": 0, "skipped_duplicates": 2}

    st = trade_journal_stats(jf)
    assert st["total_records"] == 2
    assert st["buy_records"] == 1
    assert st["sell_records"] == 1
    assert st["training_ready_samples"] == 1
    assert st["sell_win_rate"] == 1.0

    sells = load_trade_journal(action="SELL", journal_path=jf)
    assert len(sells) == 1
    assert sells[0]["entry_features"] == feats

    csv_text = export_trade_journal_csv(journal_path=jf)
    header = csv_text.splitlines()[0]
    assert "feat_clv_7d" in header
    assert "buy_reason" in header
    assert "label_win" in header

    jsonl_text = export_trade_journal_jsonl(journal_path=jf)
    assert len(jsonl_text.strip().splitlines()) == 2




def test_max_return_unrestricted_config_and_auto_best_platform() -> None:
    from cs_quant.ai_autopilot import AutopilotConfig, _resolve_cost_models

    cfg = AutopilotConfig(
        initial_capital=10_000.0,
        platform="auto_best",
        focus="all",
        max_positions=50,
        max_single_weight=1.0,
        cash_reserve=0.0,
        sizing_mode="max_return",
    ).normalized()
    assert cfg.platform == "auto_best"
    assert cfg.max_positions == 50
    assert cfg.max_single_weight == 1.0
    assert cfg.cash_reserve == 0.0
    assert cfg.sizing_mode == "max_return"
    t_cm, _, w = _resolve_cost_models(cfg)
    assert t_cm.buy_cost_multiplier == 1.0
    assert t_cm.fee_rate == 0.02
    assert w == 0.0


def test_autopilot_wallet_deposit_and_withdraw_fee(tmp_path: Path) -> None:
    from cs_quant.ai_autopilot import deposit_to_autopilot, reset_autopilot_account, withdraw_from_autopilot

    ledger = tmp_path / "ap_wallet.json"
    grouped = {}
    reset_autopilot_account({"initial_capital": 5000.0, "platform": "buff"}, grouped=grouped, path=ledger)

    # Deposit is 0% fee
    s1 = deposit_to_autopilot(2000.0, grouped=grouped, path=ledger)
    assert s1["summary"]["cash"] == 7000.0
    assert s1["wallet"]["total_deposited"] == 7000.0
    assert s1["wallet"]["total_withdraw_fees_paid"] == 0.0

    # Withdraw charges exact 1.0% fee ONLY on the withdrawn amount
    s2 = withdraw_from_autopilot(1000.0, grouped=grouped, path=ledger)
    assert s2["summary"]["cash"] == 6000.0
    assert s2["wallet"]["wallet_balance"] == 990.0
    assert s2["wallet"]["total_withdraw_fees_paid"] == 10.0
    assert s2["wallet"]["total_withdrawn_gross"] == 1000.0
    assert s2["wallet"]["total_withdrawn_net"] == 990.0

    # Conservation check: wallet balance is counted in total assets (no fake -1000 loss)
    assert s2["summary"]["total_with_wallet_equity"] == 6990.0
    assert s2["summary"]["in_platform_with_wallet_pnl"] == -10.0
    assert s2["summary"]["cash_out_with_wallet_equity"] == 6930.0  # 6000*0.99 + 990
    assert s2["summary"]["cash_out_with_wallet_pnl"] == -70.0  # exact 1% fee on 7000

    # Cannot withdraw more than available cash
    with pytest.raises(ValueError, match="可用现金不足"):
        withdraw_from_autopilot(99999.0, grouped=grouped, path=ledger)


def test_plan_diversified_buys_spreads_tiers_and_recycles_cash() -> None:
    from cs_quant.ai_autopilot import _plan_diversified_buys, _price_tier_bucket, _resolve_cost_models

    # 3 high-return knives in same bracket ¥700-¥900 + profitable items across other tiers + 1 negative-return trap
    # 使用可被 item_category 识别为 knife/gun/case/glove 的真实命名，避免全部落入 "other" 而触发品类集中度上限
    knife_a, knife_b, knife_c = "★ Knife | A", "★ Knife | B", "★ Knife | C"
    rifle_mid, skin_low = "AK-47 | Mid", "Glock-18 | Low"
    case_cheap, glove_hi, bad_trap = "Case | Cheap", "Gloves | Hi", "P250 | Trap"
    close_map = {
        knife_a: 700.0,
        knife_b: 800.0,
        knife_c: 900.0,
        rifle_mid: 200.0,
        skin_low: 75.0,
        case_cheap: 25.0,
        glove_hi: 1500.0,
        bad_trap: 40.0,
    }
    candidates = [
        (knife_a, {"p_up": 0.78, "edge": 0.28, "exp_ret": 0.08, "vol": 0.03, "driver": "k1"}),
        (knife_b, {"p_up": 0.77, "edge": 0.27, "exp_ret": 0.078, "vol": 0.03, "driver": "k2"}),
        (knife_c, {"p_up": 0.76, "edge": 0.26, "exp_ret": 0.075, "vol": 0.03, "driver": "k3"}),
        (rifle_mid, {"p_up": 0.74, "edge": 0.24, "exp_ret": 0.07, "vol": 0.03, "driver": "r1"}),
        (skin_low, {"p_up": 0.73, "edge": 0.23, "exp_ret": 0.068, "vol": 0.03, "driver": "s1"}),
        (case_cheap, {"p_up": 0.72, "edge": 0.22, "exp_ret": 0.065, "vol": 0.03, "driver": "c1"}),
        (glove_hi, {"p_up": 0.71, "edge": 0.21, "exp_ret": 0.06, "vol": 0.03, "driver": "g1"}),
        (bad_trap, {"p_up": 0.65, "edge": 0.15, "exp_ret": 0.005, "vol": 0.03, "driver": "neg"}),
    ]
    cfg = AutopilotConfig(
        initial_capital=8000.0,
        platform="auto_best",
        max_positions=10,
        max_single_weight=0.25,
        cash_reserve=0.0,
        sizing_mode="max_return",
        diversify_tiers=True,
    ).normalized()
    cm, _, _ = _resolve_cost_models(cfg)

    plan = _plan_diversified_buys(
        candidates=candidates,
        close_map=close_map,
        held_tier_counts={},
        cfg=cfg,
        cm=cm,
        equity=8000.0,
        investable_cash=8000.0,
        slots_free=10,
    )
    ids = {iid for iid, _, _, _, _ in plan}
    tiers = {t for _, _, _, t, _ in plan}
    total_spent = sum(cost for _, _, cost, _, _ in plan)
    total_units = sum(qty for _, _, _, _, qty in plan)

    assert bad_trap not in ids  # negative expected net return skipped
    assert tiers == {_price_tier_bucket(p) for k, p in close_map.items() if k != bad_trap}
    assert len(tiers) == 5  # covers all 5 distinct price tiers
    assert len(plan) >= 6  # buys broadly instead of only 3 knives
    assert total_units >= 15  # buys many units via cash recycling
    assert total_spent >= 7800.0  # >97% cash deployed (no 60% idle cash)
    assert total_spent <= 8000.0 + 1e-6


def test_live_instant_uses_prior_close_signal_and_strict_t7(tmp_path: Path) -> None:
    """实时托管 live_instant：信号严格只用昨日及更早日线，按今日实时价立即成交，严格锁 T+7。"""
    today = date.today()
    grouped = _build_panel(n_days=140, n_items=8)
    ledger = tmp_path / "ap_instant.json"
    reset_autopilot_account(
        {
            "initial_capital": 20_000.0,
            "platform": "buff",
            "max_positions": 5,
            "buy_threshold": 0.0,
            "cost_stress_check": False,
        },
        path=ledger,
        grouped=grouped,
    )
    snap = step_autopilot_live(
        grouped=grouped,
        path=ledger,
        execution_mode="live_instant",
    )
    acc = load_autopilot_account(ledger)
    assert acc.get("pending_buys") == []
    assert acc.get("pending_sells") == []
    for lot in acc["open_lots"]:
        assert lot["exec_price_basis"] == "live_quote_from_prior_close_signal"
        assert lot["signal_date"] < lot["entry_date"]
        assert lot["entry_date"] == today.isoformat()
        assert lot["unlock_date"] == (today + timedelta(days=7)).isoformat()
    assert acc["closed_trades"] == []
    assert snap["summary"]["sell_count"] == 0
    assert acc.get("last_hourly_decision_slot")
