"""v1.23.0 测试：挂单深度容量约束、状态分层概率校准、在线校准监控/实验记录、采集进程锁。"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from math import sin
from pathlib import Path

import pytest

from cs_quant.capacity import (
    capacity_blocks_item,
    capacity_from_quotes,
    capacity_map_for_items,
)
from cs_quant.data import MarketRecord
from cs_quant.probability_calibration import (
    apply_calibration,
    brier_score,
    classify_regime,
    compute_market_regimes,
    expected_calibration_error,
    fit_platt,
    market_regime_at,
    recency_weights,
    select_calibrator,
)


# ---------------------------------------------------------------------------
# 1) 容量 / 流动性约束
# ---------------------------------------------------------------------------


def test_capacity_from_quotes_limits_by_depth() -> None:
    quotes = [
        {"platform": "BUFF", "sell_price": 100.0, "sell_count": 20, "bidding_price": 96.0, "bidding_count": 2},
        {"platform": "C5", "sell_price": 105.0, "sell_count": 60, "bidding_price": 99.0, "bidding_count": 8},
    ]
    cap = capacity_from_quotes("AK-47 | A", quotes, participation_rate=0.15)
    assert cap["checked"] is True and cap["available"] is True
    assert cap["buy_platform"] == "BUFF" and cap["exit_platform"] == "C5"
    assert cap["entry_depth"] == 20 and cap["exit_depth"] == 60 and cap["bid_depth"] == 8
    assert cap["max_qty_entry"] == 3 and cap["max_qty_exit"] == 9
    assert cap["max_qty"] == 3
    assert cap["depth_notional"] == pytest.approx(300.0)
    assert cap["reasons"] and any("参与率" in r for r in cap["reasons"])

    # 参与率越高可承载件数越多；更低参与率时向下取整
    assert capacity_from_quotes("x", quotes, participation_rate=0.5)["max_qty"] == 10
    assert capacity_from_quotes("x", quotes, participation_rate=0.05)["max_qty"] == 1
    # 指定买入平台：按该平台挂单数计算
    cap_c5 = capacity_from_quotes("x", quotes, participation_rate=0.15, buy_platform="C5")
    assert cap_c5["buy_platform"] == "C5" and cap_c5["max_qty_entry"] == 9

    # 挂单深度不足以支撑 1 件（4×15%=0）→ 不可交易
    thin = [{"platform": "BUFF", "sell_price": 100.0, "sell_count": 4, "bidding_count": 1}]
    cap_thin = capacity_from_quotes("thin", thin, participation_rate=0.15)
    assert cap_thin["available"] is False and cap_thin["max_qty"] == 0
    assert any("流动性不足" in r for r in cap_thin["reasons"])

    # 无报价：未检查/不约束（不能因为缺数据就误杀）
    none = capacity_from_quotes("none", [], participation_rate=0.15)
    assert none["checked"] is False and none["available"] is True and none["max_qty"] is None

    # 有日线记录时附带流动性分级
    recs = [
        MarketRecord(
            item_id="AK-47 | A",
            date=date(2026, 1, 1) + timedelta(days=i),
            price=100.0,
            volume=10.0,
            supply=100.0,
            rarity=0.5,
            sentiment=0.0,
            steam_index=100.0,
            active_hours=10.0,
        )
        for i in range(8)
    ]
    graded = capacity_from_quotes("AK-47 | A", quotes, records=recs, participation_rate=0.15)
    assert graded["liquidity_grade"] in {"高", "中", "低"}
    assert graded["liquidity_score"] is not None


def test_capacity_blocks_item_and_map_skips_unknown() -> None:
    cap = {"checked": True, "available": True, "max_qty": 2}
    assert capacity_blocks_item(cap, exec_price=100.0, min_order_notional=100.0) == (False, None)
    assert capacity_blocks_item(cap, exec_price=60.0, min_order_notional=100.0) == (False, None)  # 2×60=120 够门槛
    blocked, why = capacity_blocks_item(cap, exec_price=40.0, min_order_notional=100.0)
    assert blocked is True and "min_lots" in str(why)  # 需 3 件才够门槛，但容量只允许 2 件
    assert capacity_blocks_item({"checked": True, "available": False, "max_qty": 0}, exec_price=10.0, min_order_notional=10.0)[0] is True
    assert capacity_blocks_item(None, exec_price=10.0, min_order_notional=10.0) == (False, None)
    assert capacity_blocks_item({"checked": False, "available": True, "max_qty": None}, exec_price=10.0, min_order_notional=10.0) == (False, None)

    qmap = {
        "A": [{"platform": "BUFF", "sell_price": 100.0, "sell_count": 30, "bidding_count": 3}],
        "B": [],
    }
    out = capacity_map_for_items(qmap, price_hint_map={"A": 100.0}, participation_rate=0.15, now_ts=1_700_000_000.0)
    assert set(out) == {"A"}  # 无报价的标的不进容量 map（视为未知、不约束）
    assert out["A"]["max_qty"] == 4


def test_plan_respects_capacity_and_excludes_thin_items() -> None:
    from cs_quant.ai_autopilot import AutopilotConfig, _plan_diversified_buys, _resolve_cost_models

    cands = [
        ("AK-47 | Deep", {"p_up": 0.8, "edge": 0.3, "exp_ret": 0.12, "vol": 0.03, "driver": "a"}),
        ("AK-47 | Thin", {"p_up": 0.79, "edge": 0.29, "exp_ret": 0.12, "vol": 0.03, "driver": "b"}),
        ("AK-47 | Zero", {"p_up": 0.78, "edge": 0.28, "exp_ret": 0.12, "vol": 0.03, "driver": "c"}),
    ]
    close = {"AK-47 | Deep": 100.0, "AK-47 | Thin": 60.0, "AK-47 | Zero": 100.0}
    cfg = AutopilotConfig(
        initial_capital=10_000.0,
        platform="buff",
        max_positions=5,
        max_single_weight=1.0,
        max_category_weight=1.0,
        cash_reserve=0.0,
        sizing_mode="max_return",
        diversify_tiers=False,
        min_order_notional=100.0,
    ).normalized()
    cm, _, _ = _resolve_cost_models(cfg)

    # 无容量数据时 Deep 会吃掉全部 10,000 元（100 件）
    plan_unbounded = _plan_diversified_buys(cands[:1], close, {}, cfg, cm, 10_000.0, 10_000.0, 5)
    assert plan_unbounded and plan_unbounded[0][4] == 100

    capacity_map = {
        # 深度上限 2 件：最多买 200 元
        "AK-47 | Deep": {"checked": True, "available": True, "max_qty": 2},
        # 深度 1 件 × ¥60 = 60 元，达不到最小下单额 100 → 应被剔除
        "AK-47 | Thin": {"checked": True, "available": True, "max_qty": 1},
        "AK-47 | Zero": {"checked": True, "available": False, "max_qty": 0},
    }
    plan = _plan_diversified_buys(cands, close, {}, cfg, cm, 10_000.0, 10_000.0, 5, capacity_map=capacity_map)
    by_id = {iid: (cost, qty) for iid, _, cost, _, qty in plan}
    assert set(by_id) == {"AK-47 | Deep"}
    assert by_id["AK-47 | Deep"][1] == 2
    assert by_id["AK-47 | Deep"][0] == pytest.approx(200.0, abs=1.0)

    # 容量充足时不应影响原计划
    generous = {"AK-47 | Deep": {"checked": True, "available": True, "max_qty": 500}}
    plan_ok = _plan_diversified_buys(cands[:1], close, {}, cfg, cm, 10_000.0, 10_000.0, 5, capacity_map=generous)
    assert plan_ok and plan_ok[0][4] == 100


def test_autopilot_config_has_capacity_fields() -> None:
    from cs_quant.ai_autopilot import AutopilotConfig

    cfg = AutopilotConfig(capacity_check=True, max_liquidity_participation=0.05).normalized()
    assert cfg.capacity_check is True and cfg.max_liquidity_participation == pytest.approx(0.05)
    clamped = AutopilotConfig(max_liquidity_participation=5.0).normalized()
    assert clamped.max_liquidity_participation == pytest.approx(0.5)
    assert AutopilotConfig(max_liquidity_participation=0.0).normalized().max_liquidity_participation == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# 2) 状态分层概率校准
# ---------------------------------------------------------------------------


def test_market_regime_helpers() -> None:
    assert classify_regime(0.05) == "bull"
    assert classify_regime(-0.05) == "bear"
    assert classify_regime(0.0) == "side"
    assert classify_regime(None) == "unknown"

    start = date(2026, 1, 1)
    mkt: dict[date, float] = {}
    for i in range(19):
        mkt[start + timedelta(days=i)] = 0.005  # 19 天累计 +9.5%
    mkt[start + timedelta(days=19)] = -0.02
    regimes = compute_market_regimes(mkt, lookback=20, bull_threshold=0.03, bear_threshold=-0.03)
    # 前 19 天历史不足 → 不输出
    assert len(regimes) == 1
    assert regimes[start + timedelta(days=19)] == "bull"  # 0.095 - 0.02 = +7.5% > 3%
    # market_regime_at 严格只看 <= as_of 的收益
    snap = market_regime_at(mkt, start + timedelta(days=19), lookback=20)
    assert snap["regime"] == "bull" and snap["window"] == 20 and snap["trailing_return"] == pytest.approx(0.075, abs=1e-6)
    early = market_regime_at(mkt, start + timedelta(days=5), lookback=20)
    assert early["regime"] == "unknown" and early["trailing_return"] is None

    # 时间衰减权重：越近权重越大，最新样本权重为 1
    dates = [start + timedelta(days=i * 30) for i in range(4)]
    w = recency_weights(dates, half_life_days=30.0)
    assert w[-1] == pytest.approx(1.0)
    assert w[0] == pytest.approx(0.125, abs=1e-9)
    assert w == sorted(w)


def test_select_calibrator_stratified_and_monotone_clamp() -> None:
    rng = random.Random(20261226)
    rows: list[tuple[date, str, float, int]] = []
    start = date(2026, 1, 1)
    # 构造 120 个交易日：bear 状态下上涨率 ~20%，bull 状态下 ~80%，原始分与结果几乎无关
    for day_i in range(120):
        d = start + timedelta(days=day_i)
        regime = "bear" if day_i % 3 != 0 else "bull"
        up_prob = 0.20 if regime == "bear" else 0.80
        for _ in range(12):
            p_raw = 0.45 + rng.random() * 0.25
            label = 1 if rng.random() < up_prob else 0
            rows.append((d, regime, round(p_raw, 4), label))
    scores = [r[2] for r in rows]
    labels = [r[3] for r in rows]
    dates = [r[0] for r in rows]
    regimes = [r[1] for r in rows]
    label_ends = [r[0] + timedelta(days=7) for r in rows]

    raw_brier = brier_score(scores, labels)
    cal = select_calibrator(scores, labels, dates=dates, regimes=regimes, label_end_dates=label_ends)
    assert cal["method"] in {"platt", "isotonic"}
    assert cal["split_method"] == "date_purged"
    assert cal["brier_cal"] < cal["brier_raw"] - 1e-4
    assert cal["selected_candidate"] in {"platt_regime", "platt_decay", "platt", "isotonic"}
    assert cal.get("stratified") is True
    assert set(cal["regimes"]) >= {"bear", "bull"}
    assert {"platt", "isotonic", "platt_decay", "platt_regime"} <= set(cal["candidate_briers"])

    # 分层校准：bull 状态应显著高于 bear 状态；且整体 Brier 优于原始分
    p_bull = apply_calibration(0.55, cal, regime="bull")
    p_bear = apply_calibration(0.55, cal, regime="bear")
    assert p_bull > 0.55 > p_bear
    mapped = [apply_calibration(p, cal, regime=regimes[i]) for i, p in enumerate(scores)]
    assert brier_score(mapped, labels) < raw_brier
    # 未知状态回退到全局校准器（存在且可调用）
    assert 0.01 <= apply_calibration(0.55, cal, regime="unknown") <= 0.99
    assert cal["brier_gain"] > 0

    # 单调约束：状态内拟合出负斜率时夹到 min_slope 并重算截距，禁止排序反转
    inverted = fit_platt([0.2, 0.4, 0.6, 0.8] * 40, [1, 1, 0, 0] * 40)
    assert inverted["a"] == pytest.approx(0.05)
    assert inverted.get("clamped") is True
    # 分数越高，校准概率不得更低
    assert apply_calibration(0.8, inverted) >= apply_calibration(0.2, inverted) - 1e-9


def test_walk_forward_calibration_bundle_fields() -> None:
    from cs_quant.ai_autopilot import _fit_engines_as_of, _prepare_panel_data

    start = date(2025, 6, 1)
    grouped: dict[str, list[MarketRecord]] = {}
    for i in range(12):
        iid = f"AK-47 | WF_{i}" if i % 2 == 0 else f"★ Knife | WF_{i}"
        recs: list[MarketRecord] = []
        price = 200.0 + i * 30.0
        # 前 360 天温和上涨、之后回调：制造跨市场状态切换，让 OOF 校准覆盖不同状态
        for d in range(520):
            cur = start + timedelta(days=d)
            drift = 0.0022 if d < 360 else -0.0012
            wave = 0.01 * sin(d / 5.0 + i * 0.6)
            nxt = max(10.0, price * (1.0 + drift + wave))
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
                    high=round(max(price, nxt) * 1.01, 2),
                    low=round(min(price, nxt) * 0.99, 2),
                )
            )
            price = nxt
        grouped[iid] = recs
    panel = _prepare_panel_data(grouped)
    as_of = panel["dates"][-1]
    bundle = _fit_engines_as_of(panel, as_of, 7, "blend")
    assert bundle is not None
    assert bundle["calibration_source"] == "walk_forward_oof"
    assert bundle["oof_folds"] >= 2
    assert bundle["calibration_samples"] >= 300
    assert bundle["train_samples"] == bundle["total_samples"]  # 最终模型用全部样本重训
    assert bundle["calibration_min_start"] <= bundle["calibration_max_end"] <= as_of.isoformat()
    assert bundle["regime_counts"]
    cal = bundle["calibrator"]
    assert cal["method"] in {"platt", "isotonic", "none"}
    if cal["method"] != "none":
        assert cal["split_method"] == "date_purged"
        assert cal["brier_cal"] < cal["brier_raw"]


# ---------------------------------------------------------------------------
# 3) 在线校准监控 / 冠军-挑战者 / 实验记录
# ---------------------------------------------------------------------------


def test_direction_ledger_record_dedupe_and_evaluate(tmp_path: Path) -> None:
    from cs_quant.model_monitor import (
        evaluate_direction_monitor,
        load_direction_predictions,
        record_direction_predictions,
    )

    path = tmp_path / "direction_predictions.jsonl"
    rows = [
        {"item_id": "A", "p_up": 0.7, "p_up_raw": 0.6, "p_lr": 0.65, "p_hgb": 0.62, "p_et": 0.58,
         "edge": 0.2, "exp_ret": 0.03, "calibration_method": "platt", "regime": "bull", "anchor_price": 100.0},
        {"item_id": "B", "p_up": 0.3, "p_up_raw": 0.35, "p_lr": 0.3, "p_hgb": 0.4, "p_et": 0.33,
         "edge": -0.2, "exp_ret": -0.02, "calibration_method": "platt", "regime": "bull", "anchor_price": 50.0},
    ]
    assert record_direction_predictions(rows, as_of_date="2026-01-01", horizon=7, engine="blend", path=path) == 2
    # 同日重复写入 → 幂等（去重键 as_of|item|horizon|engine|source）
    assert record_direction_predictions(rows, as_of_date="2026-01-01", horizon=7, engine="blend", path=path) == 0
    rows2 = [
        {"item_id": "A", "p_up": 0.8, "p_up_raw": 0.75, "anchor_price": 105.0, "regime": "bull"},
        {"item_id": "B", "p_up": 0.2, "p_up_raw": 0.25, "anchor_price": 52.0, "regime": "bull"},
    ]
    assert record_direction_predictions(rows2, as_of_date="2026-01-08", horizon=7, engine="blend", path=path) == 2
    # 尚未到期的第三天
    rows3 = [{"item_id": "A", "p_up": 0.9, "p_up_raw": 0.85, "anchor_price": 110.0, "regime": "bull"}]
    assert record_direction_predictions(rows3, as_of_date="2026-01-15", horizon=7, engine="blend", path=path) == 1
    assert len(load_direction_predictions(path)) == 5

    actual_index = {
        "A": {"2026-01-01": 100.0, "2026-01-08": 110.0, "2026-01-15": 115.0},
        "B": {"2026-01-01": 50.0, "2026-01-08": 45.0, "2026-01-15": 44.0},
    }
    mon = evaluate_direction_monitor(actual_index=actual_index, path=path, window_days=90, now=date(2026, 1, 20))
    assert mon["evaluated"] == 4  # 01-01 与 01-08 两期到期；01-15 那期 target=01-22 未到期
    assert mon["pending"] == 1
    assert mon["dates"] == 2 and mon["items"] == 2
    # 冠军概率 0.7/0.3 → 对 A/B 全对；第二期 0.8/0.2 也对
    assert mon["brier_champion"] == pytest.approx(
        ((0.7 - 1) ** 2 + (0.3 - 0) ** 2 + (0.8 - 1) ** 2 + (0.2 - 0) ** 2) / 4, abs=1e-6
    )
    assert mon["mean_actual"] == pytest.approx(0.5)
    keys = {m["key"] for m in mon["models"]}
    assert {"champion", "raw", "lr", "hgb", "et", "climatology"} <= keys
    assert sum(b["count"] for b in mon["reliability"]) == 4
    assert len(mon["champion_challenger"]) >= 2
    assert "bull" in mon["by_regime"] and mon["by_regime"]["bull"]["n"] == 4
    assert mon["weekly_drift"] and sum(w["n"] for w in mon["weekly_drift"]) == 4
    assert mon["promotion"]["action"] == "keep_champion"  # 样本远小于 200，不得轻率晋级

    empty = evaluate_direction_monitor(path=tmp_path / "missing.jsonl", actual_index=actual_index)
    assert empty["ready"] is False and empty["records_total"] == 0


def test_monitor_promotes_only_on_significant_challenger_gain(tmp_path: Path) -> None:
    from cs_quant.model_monitor import evaluate_direction_monitor, record_direction_predictions

    path = tmp_path / "dir.jsonl"
    rows = []
    # 50 天 × 6 标的 = 300 条到期样本；涨跌各半
    anchor = date(2026, 1, 1)
    for d in range(50):
        as_of = anchor + timedelta(days=d)
        for k in range(6):
            # 该标的在 as_of+7 日相对锚定价上涨 ⇔ ((d + 7) + k) 为偶数 ⇔ (d + k) 为奇数
            up = (d + k) % 2 == 1
            rows.append(
                {
                    "item_id": f"I{k}",
                    "p_up": 0.1 if up else 0.9,  # 冠军完全反着给（误差极大）
                    "p_up_raw": 0.9 if up else 0.1,  # 原始分完美
                    "p_lr": 0.5, "p_hgb": 0.5, "p_et": 0.5,
                    "anchor_price": 100.0, "regime": "side", "calibration_method": "platt",
                }
            )
        record_direction_predictions(rows[-6:], as_of_date=as_of, horizon=7, engine="blend", path=path)
    actual_index = {}
    for k in range(6):
        series = {}
        for d in range(60):
            day = anchor + timedelta(days=d)
            # 结果取决于 (d + k) 的奇偶：d 为偶数时 k 偶数上涨，d 为奇数时 k 奇数上涨
            series[day.isoformat()] = 110.0 if ((d + k) % 2 == 0) else 90.0
        actual_index[f"I{k}"] = series
    mon = evaluate_direction_monitor(actual_index=actual_index, path=path, window_days=120, now=date(2026, 3, 1))
    assert mon["evaluated"] == 300
    raw_cmp = next(c for c in mon["champion_challenger"] if c["challenger"] == "raw")
    assert raw_cmp["verdict"] == "challenger_better"
    assert raw_cmp["delta_brier"] < 0 and raw_cmp["p_value"] < 0.05
    assert mon["promotion"]["action"] == "review_recalibration"
    assert mon["promotion"]["challenger"] == "raw"
    assert mon["calibration_gap"] == pytest.approx(0.0, abs=1e-6)  # 均值为 0.5，但排序完全反向
    assert mon["brier_skill_score"] is not None and mon["brier_skill_score"] < -1.0


def test_experiment_registry_dedupe_and_list(tmp_path: Path) -> None:
    from cs_quant.model_monitor import list_experiments, record_experiment

    path = tmp_path / "model_experiments.jsonl"
    e1 = record_experiment(
        "fit", {"engine": "blend", "as_of": "2026-01-01", "calibration_samples": 16081},
        path=path, dedupe_key="2026-01-01|blend|7",
    )
    e2 = record_experiment(
        "fit", {"engine": "blend", "as_of": "2026-01-01", "calibration_samples": 16081},
        path=path, dedupe_key="2026-01-01|blend|7",
    )
    assert e2.get("duplicate") is True and e2["run_id"] == e1["run_id"]
    record_experiment("fit", {"engine": "blend", "as_of": "2026-01-02"}, path=path, dedupe_key="2026-01-02|blend|7")
    rows = list_experiments(path)
    assert len(rows) == 2 and rows[0]["as_of"] == "2026-01-02"
    assert len(list_experiments(path, kind="other")) == 0


def test_step_live_records_direction_ledger_and_experiment(tmp_path: Path) -> None:
    from cs_quant.ai_autopilot import (
        load_autopilot_account,
        reset_autopilot_account,
        step_autopilot_live,
    )

    grouped = _build_panel(n_days=160, n_items=12)
    ledger = tmp_path / "ap.json"
    monitor = tmp_path / "dir.jsonl"
    experiments = tmp_path / "exp.jsonl"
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
    snap = step_autopilot_live(
        grouped=grouped, path=ledger, monitor_path=monitor, experiment_path=experiments
    )
    assert "calibration" in snap and "market_regime" in snap
    lines = [json.loads(ln) for ln in monitor.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 12  # 全横截面，而非仅 TopN
    first = lines[0]
    assert {"as_of", "item_id", "horizon", "engine", "p_up", "p_up_raw", "p_lr", "p_hgb", "p_et", "regime"} <= set(first)
    assert first["horizon"] == 7 and first["engine"] == "blend"
    assert all(0.0 <= r["p_up"] <= 1.0 for r in lines)

    exps = [json.loads(ln) for ln in experiments.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(exps) == 1
    exp = exps[0]
    assert exp["kind"] == "fit" and exp["engine"] == "blend" and exp["scored_items"] == 12
    assert "calibration" in exp and "calibration_source" in exp

    # 同日重复 step：预测台账与实验记录均不重复追加
    step_autopilot_live(grouped=grouped, path=ledger, monitor_path=monitor, experiment_path=experiments)
    lines2 = [json.loads(ln) for ln in monitor.read_text(encoding="utf-8").splitlines() if ln.strip()]
    exps2 = [json.loads(ln) for ln in experiments.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines2) == len(lines)
    assert len(exps2) == 1
    # 未显式传入 monitor_path 且为合成行情时不得向真实 data/ 目录落盘
    acc = load_autopilot_account(ledger)
    assert acc["pending_buys"] is not None


# ---------------------------------------------------------------------------
# 4) 采集器进程锁
# ---------------------------------------------------------------------------


def test_collector_serve_process_lock(tmp_path: Path, monkeypatch) -> None:
    from cs_quant.collector import scheduler
    from cs_quant.collector.budget import ApiBudget
    from cs_quant.collector.store import connect

    lock = tmp_path / "market.sqlite3.serve.lock"
    h1 = scheduler.acquire_process_lock(lock)
    try:
        conn = connect(tmp_path / "market.sqlite3")
        budget = ApiBudget(conn)
        with pytest.raises(RuntimeError):
            scheduler.serve(conn, budget=budget, config=scheduler.TierConfig(), max_cycles=1, lock_path=lock)
    finally:
        scheduler.release_process_lock(h1)

    # 释放后可以正常获取，serve 循环结束会释放锁
    monkeypatch.setattr(scheduler, "run_cycle", lambda *a, **kw: {"status": "ok"})
    conn = connect(tmp_path / "market.sqlite3")
    budget = ApiBudget(conn)
    reports = scheduler.serve(
        conn, budget=budget, config=scheduler.TierConfig(), max_cycles=2, sleep_fn=lambda _s: None, lock_path=lock
    )
    assert len(reports) == 2
    h2 = scheduler.acquire_process_lock(lock)
    scheduler.release_process_lock(h2)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _build_panel(n_days: int = 160, n_items: int = 12) -> dict[str, list[MarketRecord]]:
    start = date(2026, 6, 1)
    grouped: dict[str, list[MarketRecord]] = {}
    for i in range(n_items):
        iid = f"AK-47 | Test_{i}" if i % 3 == 0 else (f"★ Knife | Test_{i}" if i % 3 == 1 else f"Case_{i}")
        recs: list[MarketRecord] = []
        price = 200.0 + i * 80.0
        for d in range(n_days):
            cur = start + timedelta(days=d)
            drift = 0.0018 if i % 2 == 0 else -0.0008
            wave = 0.015 * sin(d / 4.5 + i * 0.7)
            nxt = max(10.0, price * (1.0 + drift + wave))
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
                    high=round(max(price, nxt) * 1.015, 2),
                    low=round(min(price, nxt) * 0.985, 2),
                )
            )
            price = nxt
        grouped[iid] = recs
    return grouped
