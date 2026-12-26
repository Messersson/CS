from __future__ import annotations

import random
from datetime import date, timedelta
from math import sin

import pytest

from cs_quant.backtest_stats import (
    block_bootstrap_sharpe_ci,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_significance_summary,
)
from cs_quant.data import MarketRecord
from cs_quant.portfolio_risk import (
    correlation_from_dated,
    dated_log_returns,
    drawdown_throttle,
    returns_map_for_items,
)


def test_psr_dsr_bootstrap_and_min_track_record() -> None:
    rng = random.Random(7)
    rets = []
    for _ in range(260):
        if rng.random() < 0.56:
            rets.append(0.012 + rng.uniform(-0.006, 0.006))
        else:
            rets.append(-0.009 + rng.uniform(-0.005, 0.005))

    psr = probabilistic_sharpe_ratio(rets, benchmark_sr=0.0)
    assert psr is not None and psr > 0.95
    dsr_1 = deflated_sharpe_ratio(rets, n_trials=1)
    dsr_50 = deflated_sharpe_ratio(rets, n_trials=50)
    assert dsr_1 == pytest.approx(psr, abs=1e-9)
    assert dsr_50 is not None and dsr_50 <= psr + 1e-9
    assert expected_max_sharpe(50, 0.05) > expected_max_sharpe(5, 0.05) > 0

    lo, hi = block_bootstrap_sharpe_ci(rets, n_boot=200, seed=42)
    assert lo is not None and hi is not None and lo <= hi
    mtrl = min_track_record_length(rets)
    assert mtrl is not None and mtrl >= 2
    assert min_track_record_length(rets, target_sr=100.0) is None  # 不可能达到的目标 → None

    summary = sharpe_significance_summary(rets, n_trials=10)
    for key in (
        "sharpe", "sharpe_psr", "sharpe_dsr", "sharpe_ci_low", "sharpe_ci_high",
        "min_track_record_days", "return_skew", "return_kurtosis", "n_obs",
    ):
        assert key in summary
    assert summary["n_obs"] == 260 and summary["dsr_trials"] == 10

    # 退化序列：无波动或样本不足时必须返回 None，不能伪装成确定结论
    assert probabilistic_sharpe_ratio([0.001] * 30) is None
    assert deflated_sharpe_ratio([0.001] * 30, n_trials=5) is None
    assert block_bootstrap_sharpe_ci([0.01, -0.01]) == (None, None)
    assert probabilistic_sharpe_ratio([0.01, -0.01]) is None


def test_compute_metrics_embeds_significance_stats() -> None:
    from cs_quant.ai_autopilot import AutopilotConfig, _compute_metrics, _resolve_cost_models

    cfg = AutopilotConfig(initial_capital=10_000.0, platform="buff").normalized()
    cm, _, _ = _resolve_cost_models(cfg)
    start = date(2026, 1, 1)
    curve = []
    eq = 10_000.0
    for i in range(90):
        # 日均漂移很小 + 隔日 ±0.4% 噪声：年化 Sharpe 约 1，PSR 中等，DSR(10 次试验) 应明显更低
        eq *= 1.0 + (0.0042 if i % 2 == 0 else -0.0038)
        curve.append(
            {
                "date": (start + timedelta(days=i)).isoformat(),
                "equity": round(eq, 2),
                "cash": round(eq, 2),
                "market_value": 0.0,
                "benchmark_equity": 10_000.0,
                "drawdown": 0.0,
                "exposure": 0.0,
            }
        )
    s = _compute_metrics(
        cfg=cfg,
        cm=cm,
        equity_curve=curve,
        closed_trades=[],
        open_positions=[],
        buy_count=0,
        sell_count=0,
        total_fees=0.0,
        realized_pnl=0.0,
        t7_lock_blocks=0,
        total_traded_notional=0.0,
        kill_switch_triggered=False,
        kill_switch_reason=None,
        universe_size=0,
        data_source="test",
        n_trials=10,
    )
    assert s["sharpe_psr"] is not None and 0.0 <= s["sharpe_psr"] <= 1.0
    assert s["sharpe_dsr"] is not None and s["sharpe_dsr"] <= s["sharpe_psr"] + 1e-6
    assert s["sharpe_dsr"] < s["sharpe_psr"] - 0.1  # 10 次试验的多重检验惩罚可见
    assert s["dsr_trials"] == 10
    assert s["sharpe_ci_low"] is not None and s["sharpe_ci_high"] is not None
    assert s["sharpe_ci_low"] <= s["sharpe_ci_high"]
    assert s["min_track_record_days"] is None or isinstance(s["min_track_record_days"], int)
    assert s["return_skew"] is not None and s["return_kurtosis"] is not None


def _build_long_panel(n_days: int = 280, n_items: int = 12) -> dict[str, list[MarketRecord]]:
    start = date(2026, 1, 1)
    grouped: dict[str, list[MarketRecord]] = {}
    for i in range(n_items):
        iid = f"AK-47 | Panel_{i}" if i % 3 == 0 else (f"★ Knife | Panel_{i}" if i % 3 == 1 else f"Case_Panel_{i}")
        recs: list[MarketRecord] = []
        price = 200.0 + i * 70.0
        for d in range(n_days):
            cur = start + timedelta(days=d)
            drift = 0.0015 if i % 2 == 0 else -0.0006
            wave = 0.014 * sin(d / 4.2 + i * 0.8)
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


def test_training_samples_are_non_overlapping_and_purged() -> None:
    from cs_quant.ai_autopilot import _fit_engines_as_of, _prepare_panel_data

    grouped = _build_long_panel()
    panel = _prepare_panel_data(grouped)
    as_of = panel["dates"][-1]
    bundle = _fit_engines_as_of(panel, as_of, 7, "blend")
    assert bundle is not None
    assert bundle["label_stride"] == 7
    per_item = panel["feat_rows_by_item"]
    non_overlap_upper = sum(len(rows) // 7 + 1 for rows in per_item.values())
    overlap_bound = sum(len(rows) // 2 + 1 for rows in per_item.values())
    assert 0 < bundle["total_samples"] <= non_overlap_upper
    # 去重叠后样本量应约为旧「步长 2」口径的 1/3 左右
    assert bundle["total_samples"] < overlap_bound * 0.45
    # 校准集经过 purge：最早校准样本的起始日不得早于训练集最后标签结束日
    if bundle["calibration_samples"] > 0:
        assert bundle["calibration_purged"] is True
        assert bundle["purge_boundary"] is not None
        assert bundle["calibration_min_start"] >= bundle["purge_boundary"]
        assert bundle["calibration_samples"] <= bundle["total_samples"] - bundle["train_samples"]


def test_drawdown_throttle_and_category_cap() -> None:
    assert drawdown_throttle(0.0, 0.15, start_ratio=0.5) == 1.0
    assert drawdown_throttle(0.075, 0.15, start_ratio=0.5) == 1.0
    assert drawdown_throttle(0.15, 0.15, start_ratio=0.5) == 0.0
    assert drawdown_throttle(0.1125, 0.15, start_ratio=0.5) == pytest.approx(0.5, abs=1e-9)
    assert drawdown_throttle(0.30, 0.15, start_ratio=0.5) == 0.0

    from cs_quant.ai_autopilot import AutopilotConfig, _plan_diversified_buys, _resolve_cost_models

    cands = [
        ("AK-47 | A", {"p_up": 0.8, "edge": 0.3, "exp_ret": 0.12, "vol": 0.03, "driver": "a"}),
        ("AK-47 | B", {"p_up": 0.79, "edge": 0.29, "exp_ret": 0.12, "vol": 0.03, "driver": "b"}),
    ]
    close = {"AK-47 | A": 100.0, "AK-47 | B": 100.0}
    cfg = AutopilotConfig(
        initial_capital=10_000.0,
        platform="buff",
        max_positions=5,
        max_single_weight=1.0,
        max_category_weight=0.35,
        cash_reserve=0.0,
        sizing_mode="max_return",
        diversify_tiers=False,
    ).normalized()
    cm, _, _ = _resolve_cost_models(cfg)
    plan = _plan_diversified_buys(cands, close, {}, cfg, cm, 10_000.0, 10_000.0, 5)
    spent = sum(cost for _, _, cost, _, _ in plan)
    assert 0 < spent <= 10_000.0 * 0.35 + 1e-6  # 同一品类（gun）不超过 35% 净值
    assert {iid for iid, *_ in plan} == {"AK-47 | A"}

    # 放宽品类上限后，risk_scale=0.5 应把可投资金/单仓上限同步减半
    cfg2 = AutopilotConfig(
        initial_capital=10_000.0,
        platform="buff",
        max_positions=5,
        max_single_weight=1.0,
        max_category_weight=1.0,
        cash_reserve=0.0,
        sizing_mode="max_return",
        diversify_tiers=False,
    ).normalized()
    plan_full = _plan_diversified_buys(cands, close, {}, cfg2, cm, 10_000.0, 10_000.0, 5)
    plan_half = _plan_diversified_buys(cands, close, {}, cfg2, cm, 10_000.0, 10_000.0, 5, risk_scale=0.5)
    assert sum(c for _, _, c, _, _ in plan_full) == pytest.approx(10_000.0, abs=1.0)
    assert sum(c for _, _, c, _, _ in plan_half) == pytest.approx(5_000.0, abs=1.0)
    assert _plan_diversified_buys(cands, close, {}, cfg2, cm, 10_000.0, 10_000.0, 5, risk_scale=0.0) == []


def test_correlation_gate_blocks_duplicate_beta() -> None:
    from cs_quant.ai_autopilot import AutopilotConfig, _plan_diversified_buys, _resolve_cost_models

    days = [date(2026, 1, 1) + timedelta(days=i) for i in range(40)]
    base = {d: (0.012 if i % 2 == 0 else -0.010) for i, d in enumerate(days)}
    dup = dict(base)
    anti = {d: -v for d, v in base.items()}
    assert correlation_from_dated(base, dup) == pytest.approx(1.0, abs=1e-9)
    assert correlation_from_dated(base, anti) == pytest.approx(-1.0, abs=1e-9)

    cands = [
        ("AK-47 | Dup", {"p_up": 0.8, "edge": 0.3, "exp_ret": 0.12, "vol": 0.03, "driver": "dup"}),
        ("Gloves | Anti", {"p_up": 0.78, "edge": 0.28, "exp_ret": 0.12, "vol": 0.03, "driver": "anti"}),
    ]
    close = {"AK-47 | Dup": 100.0, "Gloves | Anti": 100.0}
    cfg = AutopilotConfig(
        initial_capital=10_000.0,
        platform="buff",
        max_positions=5,
        max_single_weight=0.5,
        max_category_weight=1.0,
        max_pair_correlation=0.9,
        cash_reserve=0.0,
        sizing_mode="inverse_vol",
        diversify_tiers=False,
    ).normalized()
    cm, _, _ = _resolve_cost_models(cfg)
    corr_returns = {"AK-47 | Held": base, "AK-47 | Dup": dup, "Gloves | Anti": anti}
    plan = _plan_diversified_buys(
        cands,
        close,
        {},
        cfg,
        cm,
        10_000.0,
        10_000.0,
        5,
        corr_returns=corr_returns,
        held_corr_items=["AK-47 | Held"],
    )
    ids = {iid for iid, *_ in plan}
    assert ids == {"Gloves | Anti"}  # 与持仓相关性 1.0 的重复 beta 被拒绝


def test_returns_map_respects_as_of_and_correlation() -> None:
    start = date(2026, 1, 1)
    recs = [
        MarketRecord(
            item_id="A",
            date=start + timedelta(days=i),
            price=100.0 + i,
            volume=1.0,
            supply=1.0,
            rarity=0.5,
            sentiment=0.0,
            steam_index=100.0,
        )
        for i in range(30)
    ]
    full = dated_log_returns(recs)
    truncated = dated_log_returns(recs, as_of=start + timedelta(days=10))
    assert len(full) == 29
    assert len(truncated) == 10
    assert max(truncated) <= start + timedelta(days=10)
    mapping = returns_map_for_items({"A": recs}, ["A", "missing"])
    assert set(mapping) == {"A"}
    assert correlation_from_dated({"x": 1}, {"x": 1}, min_common=15) == 0.0  # 共同样本不足不阻断
