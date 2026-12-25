from __future__ import annotations

from pathlib import Path

import pytest

from cs_quant.auto_optimizer import (
    DEFAULT_DIRECTION_WEIGHTS,
    compute_direction_weights_from_journal,
    get_active_direction_weights,
    save_model_state,
)
from cs_quant.trade_journal import append_journal_entries


def _sell_row(
    idx: int,
    *,
    p_lr: float,
    p_hgb: float,
    p_et: float,
    label_win: int,
    mode: str = "live_autopilot",
    hold_days: int = 10,
) -> dict:
    return {
        "account_mode": mode,
        "engine": "blend",
        "platform": "buff",
        "action": "SELL",
        "lot_id": f"lot_{idx}",
        "item_id": f"AK-47 | Test_{idx}",
        "signal_date": f"2026-12-{(idx % 20) + 1:02d}",
        "exec_date": f"2027-01-{(idx % 20) + 1:02d}",
        "raw_market_price": 500.0,
        "exec_price": 490.0,
        "qty": 1,
        "notional": 490.0,
        "hold_days": hold_days,
        "exit_reason": "TAKE_PROFIT" if label_win else "STOP_LOSS",
        "net_pnl": 30.0 if label_win else -25.0,
        "net_return": 0.06 if label_win else -0.05,
        "label_win": label_win,
        "entry_analysis": {"p_lr": p_lr, "p_hgb": p_hgb, "p_et": p_et, "edge": 0.14},
    }


def test_direction_feedback_accumulates_and_filters_unsafe_rows(tmp_path: Path) -> None:
    jf = tmp_path / "journal.jsonl"
    # 写入 25 条历史回放 + 10 条不满 T+7 样本，全部必须被严格过滤
    rows = [
        _sell_row(i, p_lr=0.8, p_hgb=0.8, p_et=0.8, label_win=1, mode="sim_replay", hold_days=14)
        for i in range(25)
    ] + [
        _sell_row(100 + i, p_lr=0.8, p_hgb=0.8, p_et=0.8, label_win=1, mode="live_autopilot", hold_days=3)
        for i in range(10)
    ] + [
        _sell_row(200 + i, p_lr=0.7, p_hgb=0.6, p_et=0.6, label_win=1, mode="live_autopilot", hold_days=10)
        for i in range(5)
    ]
    append_journal_entries(rows, journal_path=jf)
    res = compute_direction_weights_from_journal(journal_path=jf, min_samples=20)
    assert res["status"] == "accumulating"
    assert res["applied"] is False
    assert res["sample_count"] == 5
    assert res["samples_needed"] == 15
    assert res["weights"] == DEFAULT_DIRECTION_WEIGHTS


def test_direction_feedback_accepts_only_when_oos_brier_improves(tmp_path: Path) -> None:
    jf = tmp_path / "journal.jsonl"
    # 30 笔真实 T+7 平仓：ET 远优于 LR / HGB
    rows = []
    for i in range(30):
        y = 1 if i % 2 == 0 else 0
        rows.append(
            _sell_row(
                i,
                p_lr=0.75 if y == 0 else 0.25,  # 反向错误
                p_hgb=0.52,                      # 接近随机
                p_et=0.85 if y == 1 else 0.15,   # 高准确
                label_win=y,
            )
        )
    append_journal_entries(rows, journal_path=jf)
    res = compute_direction_weights_from_journal(journal_path=jf, min_samples=20)
    assert res["status"] == "accepted"
    assert res["applied"] is True
    assert res["val_brier_new"] < res["val_brier_old"]
    assert res["weights"]["et"] > DEFAULT_DIRECTION_WEIGHTS["et"]
    assert sum(res["weights"].values()) == pytest.approx(1.0, abs=0.002)
    assert all(0.15 <= v <= 0.60 for v in res["weights"].values())


def test_get_active_direction_weights_persistence(tmp_path: Path) -> None:
    sp = tmp_path / "model_state.json"
    assert get_active_direction_weights("real", state_path=sp) == DEFAULT_DIRECTION_WEIGHTS
    save_model_state(
        {"buckets": {"real": {"direction_weights": {"lr": 0.3, "hgb": 0.3, "et": 0.4}}}},
        sp,
    )
    loaded = get_active_direction_weights("real", state_path=sp)
    assert loaded == {"lr": 0.3, "hgb": 0.3, "et": 0.4}


def test_biweekly_schedule_and_hit_rate_weights(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone
    from cs_quant.auto_optimizer import _compute_model_weights, get_auto_opt_schedule

    sp = tmp_path / "model_state.json"
    now = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    # 从未运行 -> 立即到期
    assert get_auto_opt_schedule("real", state_path=sp, now_dt=now)["due"] is True

    # 3 天前刚跑过 -> 未满 14 天，不可触发
    save_model_state({"buckets": {"real": {"updated_at": (now - timedelta(days=3)).isoformat()}}}, sp)
    s_wait = get_auto_opt_schedule("real", state_path=sp, now_dt=now)
    assert s_wait["due"] is False
    assert "11天" in s_wait["remaining_label"]

    # 15 天前跑过 -> 满 14 天，自动触发
    save_model_state({"buckets": {"real": {"updated_at": (now - timedelta(days=15)).isoformat()}}}, sp)
    assert get_auto_opt_schedule("real", state_path=sp, now_dt=now)["due"] is True

    # 误差相同时，方向命中率更高的模型必须获得更高权重
    w = _compute_model_weights(
        [
            {"model_id": "high_hit", "matured_forecasts": 40, "edge_vs_rw": 0.0, "edge_t_stat": 0.5, "direction_hit": 0.68, "curve_ic": 0.1},
            {"model_id": "low_hit", "matured_forecasts": 40, "edge_vs_rw": 0.0, "edge_t_stat": 0.5, "direction_hit": 0.38, "curve_ic": -0.05},
        ]
    )
    assert w["high_hit"] > w["low_hit"]

