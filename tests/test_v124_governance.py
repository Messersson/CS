"""v1.24.0 测试：市场广度分层校准、校准器版本化/冠军门控、真实账户成交幂等导入。"""

from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta
from math import sin
from pathlib import Path
from typing import Any

import pytest

from cs_quant.broker_import import import_broker_fills
from cs_quant.calibration_registry import (
    load_calibration_state,
    resolve_active_calibrator,
    summarize_calibration_state,
)
from cs_quant.data import MarketRecord
from cs_quant.probability_calibration import (
    apply_calibration,
    brier_score,
    classify_breadth,
    compute_market_breadth,
    select_calibrator,
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# 1) 市场广度与状态字典校准
# ---------------------------------------------------------------------------


def test_market_breadth_is_causal_and_classified() -> None:
    start = date(2026, 1, 1)
    days = [start + timedelta(days=i) for i in range(9)]
    # A 每天 +1，B 第 6 天起转跌，C 恒平
    close_by_date: dict[date, dict[str, float]] = {}
    for i, d in enumerate(days):
        close_by_date[d] = {"A": 100.0 + i, "B": 100.0 + i if i <= 5 else 105.0 - (i - 5), "C": 50.0}
    breadth = compute_market_breadth(close_by_date, days, lookback=5, min_items=2)
    # 前 5 天（索引 0..4）没有 5 日前的基准 → 不输出
    assert all(d not in breadth for d in days[:5])
    assert breadth[days[5]] == pytest.approx(2 / 3, abs=1e-4)  # A、B 涨，C 平
    assert breadth[days[6]] == pytest.approx(2 / 3, abs=1e-4)  # 与 days[1] 比仍 A、B 涨
    # 修改未来价格不影响过去广度（严格因果）
    mutated = {d: dict(v) for d, v in close_by_date.items()}
    for d in days[7:]:
        mutated[d] = {"A": 1.0, "B": 2.0, "C": 3.0}
    breadth2 = compute_market_breadth(mutated, days, lookback=5, min_items=2)
    assert breadth2[days[6]] == breadth[days[6]]
    assert breadth2[days[5]] == breadth[days[5]]

    assert classify_breadth(0.2) == "weak"
    assert classify_breadth(0.45) == "mid"
    assert classify_breadth(0.5) == "mid"
    assert classify_breadth(0.55) == "mid"
    assert classify_breadth(0.8) == "strong"
    assert classify_breadth(None) == "unknown"


def test_apply_calibration_state_mapping_and_fallback() -> None:
    art_breadth = {
        "method": "platt",
        "stratified": True,
        "state_key": "breadth",
        "regimes": {
            "strong": {"method": "platt", "a": 1.0, "b": 1.0},
            "weak": {"method": "platt", "a": 1.0, "b": -1.0},
        },
        "global": {"method": "platt", "a": 1.0, "b": 0.0},
    }
    assert apply_calibration(0.5, art_breadth, regime={"trend": "bear", "breadth": "strong"}) == pytest.approx(
        _sigmoid(1.0), abs=1e-4
    )
    assert apply_calibration(0.5, art_breadth, regime={"trend": "bear", "breadth": "weak"}) == pytest.approx(
        _sigmoid(-1.0), abs=1e-4
    )
    # 状态缺失 → 回退全局
    assert apply_calibration(0.5, art_breadth, regime={"trend": "bear", "breadth": "mid"}) == pytest.approx(
        0.5, abs=1e-4
    )
    # 旧趋势分层器：字符串状态与状态字典均可
    art_trend = {
        "method": "platt",
        "stratified": True,
        "regimes": {"bull": {"method": "platt", "a": 1.0, "b": 2.0}},
        "global": {"method": "platt", "a": 1.0, "b": 0.0},
    }
    assert apply_calibration(0.5, art_trend, regime="bull") == pytest.approx(_sigmoid(2.0), abs=1e-4)
    assert apply_calibration(0.5, art_trend, regime={"trend": "bull"}) == pytest.approx(_sigmoid(2.0), abs=1e-4)
    # 简单 platt / 空校准器
    assert apply_calibration(0.5, {"method": "platt", "a": 2.0, "b": 0.0}) == pytest.approx(0.5, abs=1e-6)
    assert apply_calibration(0.5, None) == pytest.approx(0.5)


def test_select_calibrator_picks_breadth_variant_when_dominant() -> None:
    rng = random.Random(20261226)
    start = date(2026, 1, 1)
    scores: list[float] = []
    labels: list[int] = []
    dates: list[date] = []
    trend: list[str] = []
    breadth: list[str] = []
    ends: list[date] = []
    for day_i in range(120):
        d = start + timedelta(days=day_i)
        # 广度按天轮换：strong 时上涨率 ~78%，weak 时 ~18%，mid ~45%
        state = "strong" if day_i % 3 == 0 else ("weak" if day_i % 3 == 1 else "mid")
        up_p = {"strong": 0.78, "weak": 0.18, "mid": 0.45}[state]
        trend_state = "side"  # 趋势状态无信息
        for _ in range(10):
            raw = 0.45 + rng.random() * 0.20
            scores.append(round(raw, 4))
            labels.append(1 if rng.random() < up_p else 0)
            dates.append(d)
            trend.append(trend_state)
            breadth.append(state)
            ends.append(d + timedelta(days=7))
    cal = select_calibrator(
        scores,
        labels,
        dates=dates,
        regimes=trend,
        state_variants={"breadth": breadth},
        label_end_dates=ends,
    )
    assert cal["method"] in {"platt", "isotonic"}
    assert cal["selected_candidate"] == "platt_breadth"
    assert cal["state_key"] == "breadth"
    assert {"strong", "weak", "mid"} <= set(cal["regimes"])
    assert cal["brier_cal"] < cal["brier_raw"] - 1e-4
    assert {"platt", "isotonic", "platt_decay", "platt_breadth"} <= set(cal["candidate_briers"])
    assert cal["split_method"] == "date_purged"
    p_strong = apply_calibration(0.55, cal, regime={"trend": "side", "breadth": "strong"})
    p_weak = apply_calibration(0.55, cal, regime={"trend": "side", "breadth": "weak"})
    assert p_strong > p_weak + 0.1
    mapped = [apply_calibration(scores[i], cal, regime={"trend": trend[i], "breadth": breadth[i]}) for i in range(len(scores))]
    assert brier_score(mapped, labels) < brier_score(scores, labels)


# ---------------------------------------------------------------------------
# 2) 校准器版本化与冠军/挑战者门控
# ---------------------------------------------------------------------------


def _oof_dataset_for_registry(n_days: int = 60, per_day: int = 10, *, invert: bool = False) -> dict:
    rng = random.Random(11)
    start = date(2026, 1, 1)
    scores: list[float] = []
    labels: list[int] = []
    dates: list[Any] = []
    states: list[dict[str, str]] = []
    for day_i in range(n_days):
        d = start + timedelta(days=day_i)
        breadth_state = "strong" if day_i % 2 == 0 else "weak"
        up_p = 0.80 if breadth_state == "strong" else 0.20
        if invert:
            up_p = 0.5
        for _ in range(per_day):
            scores.append(round(0.45 + rng.random() * 0.15, 4))
            if invert:
                labels.append(0)  # 全跌：让“强广度=高概率”的旧冠军严重错判
            else:
                labels.append(1 if rng.random() < up_p else 0)
            dates.append(d)
            states.append({"trend": "side", "breadth": breadth_state})
    return {"scores": scores, "labels": labels, "dates": dates, "states": states}


def test_calibration_registry_promote_keep_demote(tmp_path: Path) -> None:
    state_path = tmp_path / "calibration_state.json"
    data = _oof_dataset_for_registry()
    good = {
        "method": "platt",
        "stratified": True,
        "state_key": "breadth",
        "regimes": {
            "strong": {"method": "platt", "a": 0.2, "b": 1.4},
            "weak": {"method": "platt", "a": 0.2, "b": -1.4},
        },
        "global": {"method": "platt", "a": 1.0, "b": 0.0},
    }
    worse = {"method": "platt", "a": 1.0, "b": -3.0}

    r1 = resolve_active_calibrator(
        state_path, engine="blend", horizon=7, new_calibrator=good,
        scores=data["scores"], labels=data["labels"], dates=data["dates"],
        label_end_dates=[d + timedelta(days=7) for d in data["dates"]], states=data["states"],
    )
    assert r1["decision"] == "promoted" and r1["version"] == 1
    assert r1["calibrator"]["state_key"] == "breadth"
    assert r1["holdout"]["brier_candidate"] is not None

    r2 = resolve_active_calibrator(
        state_path, engine="blend", horizon=7, new_calibrator=worse,
        scores=data["scores"], labels=data["labels"], dates=data["dates"],
        label_end_dates=[d + timedelta(days=7) for d in data["dates"]], states=data["states"],
    )
    assert r2["decision"] == "kept_persisted" and r2["version"] == 2
    assert r2["calibrator"]["state_key"] == "breadth"
    assert "未优于" in r2["reason"]
    assert r2["holdout"]["brier_champion"] < r2["holdout"]["brier_candidate"]

    # 新数据全部下跌：旧冠军在新 holdout 上比原始分还差，且本轮无更优候选 → 降级为恒等
    bad_data = _oof_dataset_for_registry(invert=True)
    r3 = resolve_active_calibrator(
        state_path, engine="blend", horizon=7, new_calibrator={"method": "none", "reason": "no_brier_gain"},
        scores=bad_data["scores"], labels=bad_data["labels"], dates=bad_data["dates"],
        label_end_dates=[d + timedelta(days=7) for d in bad_data["dates"]], states=bad_data["states"],
    )
    assert r3["decision"] == "demoted_to_identity" and r3["version"] == 3
    assert r3["calibrator"]["method"] == "none"

    saved = load_calibration_state(state_path)
    assert saved["active"]["blend:7"]["version"] == 3
    assert [h["decision"] for h in saved["history"]] == ["promoted", "kept_persisted", "demoted_to_identity"]
    summary = summarize_calibration_state(state_path)
    assert summary["active"][0]["slot"] == "blend:7"
    assert summary["history"][0]["decision"] == "demoted_to_identity"
    assert summary["history_count"] == 3


def test_fit_engines_with_calibration_state_keeps_champion(tmp_path: Path) -> None:
    from cs_quant.ai_autopilot import _fit_engines_as_of, _prepare_panel_data

    start = date(2025, 6, 1)
    grouped: dict[str, list[MarketRecord]] = {}
    for i in range(12):
        iid = f"AK-47 | Gov_{i}" if i % 2 == 0 else f"★ Knife | Gov_{i}"
        recs: list[MarketRecord] = []
        price = 200.0 + i * 30.0
        for d in range(520):
            cur = start + timedelta(days=d)
            drift = 0.0022 if d < 360 else -0.0012
            wave = 0.01 * sin(d / 5.0 + i * 0.6)
            nxt = max(10.0, price * (1.0 + drift + wave))
            recs.append(
                MarketRecord(
                    item_id=iid, date=cur, price=round(nxt, 2), volume=100.0, supply=1000.0,
                    rarity=0.5, sentiment=0.0, steam_index=100.0,
                    open=round(price, 2), high=round(max(price, nxt) * 1.01, 2), low=round(min(price, nxt) * 0.99, 2),
                )
            )
            price = nxt
        grouped[iid] = recs
    panel = _prepare_panel_data(grouped)
    as_of = panel["dates"][-1]
    state_path = tmp_path / "cal_state.json"

    b1 = _fit_engines_as_of(panel, as_of, 7, "blend", calibration_state_path=state_path)
    assert b1 is not None and b1["calibration_source"] == "walk_forward_oof"
    assert b1["calibration_version"] == 1 and b1["calibration_decision"] == "promoted"
    assert b1["market_breadth"] and b1["market_breadth_values"]
    assert all(0.0 <= v <= 1.0 for v in b1["market_breadth_values"].values())
    assert b1["calibrator"]["method"] in {"platt", "isotonic", "none"}
    if b1["calibrator"]["method"] != "none":
        assert b1["calibrator"].get("state_key") in {"trend", "breadth"}

    b2 = _fit_engines_as_of(panel, as_of, 7, "blend", calibration_state_path=state_path)
    assert b2 is not None
    assert b2["calibration_version"] == 2
    # 同一份数据重训得到的候选不会比线上冠军更好 → 保留线上版本，不来回切换
    assert b2["calibration_decision"] == "kept_persisted"
    assert b2["calibrator"].get("state_key") == b1["calibrator"].get("state_key")
    saved = load_calibration_state(state_path)
    assert saved["active"]["blend:7"]["version"] == 2
    assert len(saved["history"]) == 2

    # 不传 state_path 时是纯函数，不写状态文件
    pure = _fit_engines_as_of(panel, as_of, 7, "blend")
    assert pure is not None and "calibration_version" not in pure


# ---------------------------------------------------------------------------
# 3) 真实账户成交幂等导入
# ---------------------------------------------------------------------------


def _seed_real_account(path: Path) -> None:
    acc = {
        "updated_at": "2026-01-05T00:00:00+00:00",
        "balances": {"BUFF": 5000.0, "YOUPIN": 0.0, "C5": 0.0},
        "wallet_balance": 0.0,
        "total_deposited": 5000.0,
        "total_withdrawn_gross": 0.0,
        "total_withdrawn_net": 0.0,
        "total_withdraw_fees_paid": 0.0,
        "wallet_ledger": [],
        "realized_pnl": 0.0,
        "total_fees_paid": 0.0,
        "holdings": [
            {
                "lot_id": "lot00001",
                "platform": "BUFF",
                "item_id": "AK-47 | Test",
                "qty": 2,
                "buy_price": 100.0,
                "cost_basis": 200.0,
                "buy_date": "2026-01-05",
                "unlock_date": "2026-01-12",
                "price_tier": "t100_300",
                "price_tier_label": "百元低¥100-299",
                "entry_prob": None,
                "entry_analysis": {},
                "entry_features": [],
                "note": "手工录入",
                "created_at": "2026-01-05T00:00:00+00:00",
            }
        ],
        "tickets": [],
        "fills": [
            {
                "date": "2026-01-05",
                "action": "BUY",
                "platform": "BUFF",
                "item_id": "AK-47 | Test",
                "qty": 2,
                "price": 100.0,
                "fee": 0.0,
                "pnl": 0.0,
                "note": "手工录入",
            }
        ],
        "equity_curve": [],
    }
    path.write_text(json.dumps(acc, ensure_ascii=False, indent=2), encoding="utf-8")


CSV_MIXED = """date,platform,action,item_id,qty,price,fee,order_id
2026-01-05,BUFF,BUY,AK-47 | Test,2,100.0,0,ORD-1
2026-01-20,YOUPIN,SELL,AK-47 | Test,1,130.0,2.6,ORD-2
2026-01-21,BUFF,BUY,★ Knife | B,1,500.0,0,ORD-3
"""


def test_broker_import_preview_apply_idempotent_and_links_existing(tmp_path: Path) -> None:
    path = tmp_path / "real_accounts.json"
    journal = tmp_path / "journal.jsonl"
    _seed_real_account(path)

    # 预览：不改文件
    pv = import_broker_fills(CSV_MIXED, apply=False, path=path)
    assert pv["ok"] is True and pv["applied"] is False
    s = pv["summary"]
    assert s["new_fills"] == 2 and s["new_buys"] == 1 and s["new_sells"] == 1
    assert s["matched_existing"] == 1 and s["already_imported"] == 0
    assert pv["matched_existing"][0]["fill"]["action"] == "BUY"
    # 预览：卖出按 FIFO 跨平台分配（同平台无持仓，从 BUFF 批次扣 1 件）
    sell_plan = next(f for f in pv["new_fills"] if f["action"] == "SELL")
    assert sell_plan["fee"] == 2.6 and sell_plan["fee_source"] == "csv"
    assert sell_plan["cash_delta"] == pytest.approx(127.4)
    assert sell_plan["pnl"] == pytest.approx(27.4)
    assert any(w["code"] == "cross_platform_sell" for w in sell_plan["warnings"])
    assert s["balances_after"] == {"BUFF": 4500.0, "YOUPIN": 127.4, "C5": 0.0}
    before = json.loads(path.read_text(encoding="utf-8"))
    assert len(before["fills"]) == 1 and before["holdings"][0]["qty"] == 2 and before["balances"]["BUFF"] == 5000.0

    # 正式应用
    res = import_broker_fills(CSV_MIXED, apply=True, path=path, journal_path=journal)
    assert res["ok"] is True and res["applied"] is True
    acc = json.loads(path.read_text(encoding="utf-8"))
    assert acc["balances"]["BUFF"] == 4500.0
    assert acc["balances"]["YOUPIN"] == 127.4
    assert acc["realized_pnl"] == pytest.approx(27.4)
    assert acc["total_fees_paid"] == pytest.approx(2.6)
    assert len(acc["fills"]) == 3
    # 已存在的手工 BUY 仅补写 external_key，不重复建仓
    manual_fill = acc["fills"][0]
    assert manual_fill.get("external_key")
    assert manual_fill.get("broker_order_id") == "ORD-1"
    holdings = {h["item_id"]: h for h in acc["holdings"]}
    assert holdings["AK-47 | Test"]["qty"] == 1 and holdings["AK-47 | Test"]["cost_basis"] == pytest.approx(100.0)
    assert holdings["★ Knife | B"]["qty"] == 1 and holdings["★ Knife | B"]["buy_price"] == 500.0
    assert holdings["★ Knife | B"]["unlock_date"] == "2026-01-28"

    entries = [json.loads(ln) for ln in journal.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) == 2
    sell_entry = next(e for e in entries if e["action"] == "SELL")
    assert sell_entry["label_win"] == 1 and sell_entry["net_pnl"] == pytest.approx(27.4)
    assert sell_entry["exec_price_basis"] == "broker_csv_import"
    assert sell_entry["exit_reason"] == "BROKER_IMPORT_SELL"

    # 幂等：重复导入同一 CSV 不再新增任何成交/持仓/余额变化
    again = import_broker_fills(CSV_MIXED, apply=True, path=path, journal_path=journal)
    assert again["ok"] is True and again["applied"] is True
    assert again["summary"]["new_fills"] == 0
    assert again["summary"]["already_imported"] == 3
    acc2 = json.loads(path.read_text(encoding="utf-8"))
    assert acc2["balances"] == acc["balances"]
    assert len(acc2["fills"]) == 3 and len(acc2["holdings"]) == 2
    assert len(journal.read_text(encoding="utf-8").splitlines()) == 2

    # 在账户里再导入一次含「新卖单」的 CSV：只有新增部分生效
    csv_more = "date,platform,action,item_id,qty,price,fee,order_id\n2026-01-22,YOUPIN,SELL,AK-47 | Test,1,140.0,2.8,ORD-4\n"
    more = import_broker_fills(csv_more, apply=True, path=path, journal_path=journal)
    assert more["ok"] is True and more["summary"]["new_sells"] == 1
    acc3 = json.loads(path.read_text(encoding="utf-8"))
    assert all(h["item_id"] != "AK-47 | Test" for h in acc3["holdings"])  # 已清仓
    assert acc3["balances"]["YOUPIN"] == pytest.approx(127.4 + 137.2)
    assert acc3["realized_pnl"] == pytest.approx(27.4 + 37.2)


def test_broker_import_blocks_on_holding_balance_and_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "real_accounts.json"
    _seed_real_account(path)
    base = json.loads(path.read_text(encoding="utf-8"))

    # 卖出超过持仓 → 阻断，账户不变
    csv_over = "date,platform,action,item_id,qty,price,fee,order_id\n2026-01-20,BUFF,SELL,AK-47 | Test,5,130.0,0,ORD-X\n"
    res = import_broker_fills(csv_over, apply=True, path=path)
    assert res["ok"] is False and res["applied"] is False
    assert res["issues"][0]["code"] == "insufficient_holding"
    assert json.loads(path.read_text(encoding="utf-8")) == base

    # 买入超过余额 → 阻断；allow_negative_balance=True 时允许并产生负余额
    csv_big = "date,platform,action,item_id,qty,price,fee,order_id\n2026-01-21,BUFF,BUY,AK-47 | Rich,10,1000.0,0,ORD-BIG\n"
    res2 = import_broker_fills(csv_big, apply=True, path=path)
    assert res2["ok"] is False and res2["issues"][0]["code"] == "insufficient_balance"
    assert json.loads(path.read_text(encoding="utf-8")) == base
    res3 = import_broker_fills(csv_big, apply=True, path=path, allow_negative_balance=True)
    assert res3["ok"] is True and res3["applied"] is True
    assert json.loads(path.read_text(encoding="utf-8"))["balances"]["BUFF"] == pytest.approx(-5000.0)
    _seed_real_account(path)  # 还原

    # 无 order_id 的重复行 → 默认阻断；allow_duplicates=True 可跳过重复
    csv_dup = (
        "date,platform,action,item_id,qty,price,fee,order_id\n"
        "2026-01-21,BUFF,BUY,Case | Dup,1,30.0,0,\n"
        "2026-01-21,BUFF,BUY,Case | Dup,1,30.0,0,\n"
    )
    res4 = import_broker_fills(csv_dup, apply=True, path=path)
    assert res4["ok"] is False and res4["applied"] is False
    assert len(res4["duplicates"]) == 1
    assert json.loads(path.read_text(encoding="utf-8")) == base
    res5 = import_broker_fills(csv_dup, apply=True, path=path, allow_duplicates=True)
    assert res5["ok"] is True and res5["applied"] is True
    assert res5["summary"]["new_fills"] == 1

    # 解析错误 → 阻断
    res6 = import_broker_fills("date,platform,action,item_id,qty,price,fee,order_id\nbad-row\n", apply=True, path=path)
    assert res6["ok"] is False and res6["applied"] is False and res6["parse_errors"]


def test_broker_import_fee_default_and_cross_platform_flag(tmp_path: Path) -> None:
    path = tmp_path / "real_accounts.json"
    _seed_real_account(path)
    # 平台手续费留空 → 按平台默认费率（BUFF 2.5%）补算并标注 fee_source
    csv_sell = "date,platform,action,item_id,qty,price,fee,order_id\n2026-01-20,BUFF,SELL,AK-47 | Test,1,100.0,,ORD-FEE\n"
    res = import_broker_fills(csv_sell, apply=True, path=path)
    assert res["ok"] is True
    row = res["new_fills"][0]
    assert row["fee_source"] == "platform_default_rate"
    assert row["fee"] == pytest.approx(2.5)
    assert row["pnl"] == pytest.approx(-2.5)
    acc = json.loads(path.read_text(encoding="utf-8"))
    assert acc["total_fees_paid"] == pytest.approx(2.5)
    assert acc["realized_pnl"] == pytest.approx(-2.5)
    assert acc["balances"]["BUFF"] == pytest.approx(5000.0 + 97.5)


def test_monitor_records_breadth_and_groups_metrics(tmp_path: Path) -> None:
    from cs_quant.model_monitor import evaluate_direction_monitor, record_direction_predictions

    path = tmp_path / "dir.jsonl"
    rows = [
        {"item_id": "A", "p_up": 0.6, "p_up_raw": 0.55, "anchor_price": 100.0, "regime": "bull", "breadth_regime": "strong"},
        {"item_id": "B", "p_up": 0.4, "p_up_raw": 0.45, "anchor_price": 50.0, "regime": "bull", "breadth_regime": "weak"},
    ]
    record_direction_predictions(rows, as_of_date="2026-01-01", horizon=7, engine="blend", path=path)
    actual = {"A": {"2026-01-01": 100.0, "2026-01-08": 104.0}, "B": {"2026-01-01": 50.0, "2026-01-08": 48.0}}
    mon = evaluate_direction_monitor(actual_index=actual, path=path, window_days=30, now=date(2026, 1, 12))
    assert mon["evaluated"] == 2
    assert set(mon["by_breadth"]) == {"strong", "weak"}
    assert mon["by_breadth"]["strong"]["n"] == 1 and mon["by_breadth"]["weak"]["n"] == 1


def test_broker_import_reverse_chronological_csv(tmp_path: Path) -> None:
    path = tmp_path / "real_accounts.json"
    _seed_real_account(path)
    # 倒序 CSV：SELL 在第 2 行，对应的 BUY 在第 3 行；按时间正序重放后应成功匹配且不报错
    csv_rev = (
        "date,platform,action,item_id,qty,price,fee,order_id\n"
        "2026-01-20,BUFF,SELL,AWP | RevOrder,1,120.0,3.0,ORD-S1\n"
        "2026-01-10,BUFF,BUY,AWP | RevOrder,1,100.0,0.0,ORD-B1\n"
    )
    res = import_broker_fills(csv_rev, apply=True, path=path)
    assert res["ok"] is True and res["applied"] is True
    assert res["summary"]["new_buys"] == 1 and res["summary"]["new_sells"] == 1
    assert res["summary"]["realized_pnl_delta"] == pytest.approx(17.0)
