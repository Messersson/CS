from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from cs_quant.ai_committee import (
    evaluate_committee_for_decision,
    get_committee_settings,
    save_committee_settings,
)
from cs_quant.auto_optimizer import DEFAULT_DIRECTION_WEIGHTS, get_active_direction_weights, load_model_state, save_model_state
from cs_quant.monthly_ai_trainer import (
    _append_history,
    _normalize_dir_weights,
    apply_monthly_proposal,
    rollback_monthly_proposal,
)


def test_committee_settings_roundtrip_and_mode_guard(tmp_path: Path) -> None:
    cfg_path = tmp_path / "committee.json"
    st = save_committee_settings(
        {
            "autopilot_enabled": True,
            "autopilot_mode": "vote_gate",
            "realdesk_enabled": True,
            "realdesk_mode": "invalid_mode",
            "profile_ids": ["p1", " p2 "],
            "monthly_auto_apply": True,
        },
        path=cfg_path,
    )
    assert st["autopilot_enabled"] is True
    assert st["autopilot_mode"] == "vote_gate"
    assert st["realdesk_enabled"] is True
    assert st["realdesk_mode"] == "advisory"
    assert st["profile_ids"] == ["p1", "p2"]
    assert st["monthly_auto_apply"] is True
    loaded = get_committee_settings(cfg_path)
    assert loaded["autopilot_mode"] == "vote_gate"


def test_committee_vote_gate_and_supplement_nomination() -> None:
    mock_batch = {
        "items": {
            "ITEM_A": {
                "action": "SELL",
                "model_count": 2,
                "votes": {"BUY": 0, "HOLD": 1, "SELL": 1},
                "net_return_sell_fee_only": -0.02,
            },
            "ITEM_EXTRA": {
                "action": "BUY",
                "model_count": 2,
                "votes": {"BUY": 2, "HOLD": 0, "SELL": 0},
                "target_price": 120.0,
                "expected_return": 0.08,
                "net_return_sell_fee_only": 0.05,
                "smart_money_attitude": "低位吸筹",
                "summary": "放量企稳",
            },
        },
        "profile_ids": ["p1", "p2"],
        "cached_count": 1,
        "failed": [],
    }
    with patch("cs_quant.ai_committee.predict_items_committee", return_value=mock_batch):
        res = evaluate_committee_for_decision(
            ["ITEM_A"],
            mode="supplement",
            extra_candidates=["ITEM_EXTRA"],
        )
    assert res["enabled"] is True
    assert res["vetoed_items"] == ["ITEM_A"]
    assert len(res["nominated_items"]) == 1
    assert res["nominated_items"][0]["item_id"] == "ITEM_EXTRA"


def test_monthly_trainer_weight_clamp_apply_and_rollback(tmp_path: Path) -> None:
    prev = {"lr": 0.45, "hgb": 0.30, "et": 0.25}
    # Extreme proposal must be clamped to ±0.15 step and normalized to 1.0
    norm = _normalize_dir_weights({"lr": 0.99, "hgb": 0.01, "et": 0.01}, prev)
    assert abs(sum(norm.values()) - 1.0) < 1e-3
    assert all(0.10 <= v <= 0.70 for v in norm.values())

    state_path = tmp_path / "model_state.json"
    hist_path = tmp_path / "monthly_hist.jsonl"
    tr_state_path = tmp_path / "monthly_state.json"
    save_model_state({"version": 1, "buckets": {"real": {"direction_weights": dict(DEFAULT_DIRECTION_WEIGHTS)}}}, state_path)
    _append_history(
        {
            "run_id": "mt_test_1",
            "date": "2026-12-27",
            "consensus_direction_weights": norm,
        },
        hist_path,
    )
    apply_res = apply_monthly_proposal(
        "mt_test_1",
        state_path=state_path,
        history_path=hist_path,
        train_state_path=tr_state_path,
    )
    assert apply_res["ok"] is True
    assert get_active_direction_weights(state_path=state_path) != prev

    rb_res = rollback_monthly_proposal(state_path=state_path, train_state_path=tr_state_path)
    assert rb_res["ok"] is True
    restored = load_model_state(state_path)["buckets"]["real"]["direction_weights"]
    assert restored == prev
