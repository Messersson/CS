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
    import pytest
    with pytest.raises(ValueError, match='旧提案'):
        apply_monthly_proposal('mt_test_1', state_path=state_path, history_path=hist_path, train_state_path=tr_state_path)
    assert get_active_direction_weights(state_path=state_path) == prev


def test_frozen_apply_rollback_once(tmp_path, monkeypatch):
    import pytest
    from datetime import date, timedelta
    from dataclasses import asdict
    from cs_quant import monthly_ai_trainer as mt
    from cs_quant.ai_autopilot import load_autopilot_account, save_autopilot_account
    account_path = tmp_path / 'account.json'
    history = tmp_path / 'history.jsonl'
    state = tmp_path / 'train.json'
    account = load_autopilot_account(account_path)
    save_autopilot_account(account, account_path)
    baseline = asdict(mt.AutopilotConfig(**account['config']).normalized())
    candidate = dict(baseline, buy_threshold=.08)
    frozen = date.today() - timedelta(days=40)
    mt._append_history(dict(run_id='isolated',schema_version=2,date=frozen.isoformat(),baseline_config=baseline,candidate_config=candidate),history)
    monkeypatch.setattr(mt,'load_real_kline_dataset',lambda: ({},None))
    def simulate(cfg, grouped):
        return {'equity_curve':[{'date':(frozen+timedelta(days=i)).isoformat()} for i in range(1,31)],'summary':{'total_return':.05 if cfg['buy_threshold']==.08 else .01,'max_drawdown':.02,'closed_trades':8}}
    monkeypatch.setattr(mt,'run_autopilot_simulation',simulate)
    kwargs=dict(train_state_path=state,autopilot_path=account_path)
    mt.apply_monthly_proposal('isolated',history_path=history,**kwargs)
    assert load_autopilot_account(account_path)['config']['buy_threshold']==.08
    mt.rollback_monthly_proposal(**kwargs)
    assert load_autopilot_account(account_path)['config']==account['config']
    with pytest.raises(ValueError,match='已经验收'):
        mt.apply_monthly_proposal('isolated',history_path=history,**kwargs)


def test_gate_and_month_boundaries():
    from datetime import date
    from cs_quant.monthly_ai_trainer import _gate, _recent
    b = dict(total_return=-.02,max_drawdown=.1,trade_count=10)
    for r,n,dd in [(-.01,8,.1),(.1,0,.1),(.1,8,.3)]:
        assert not _gate(b, dict(total_return=r,max_drawdown=dd,trade_count=n), .15)
    assert _gate(b,dict(total_return=.01,max_drawdown=.1,trade_count=5),.15)
    assert _recent([{'d':v} for v in ('2026-11-27','2026-11-28','2026-12-28')],'d',date(2026,12,27)) == [{'d':'2026-11-28'}]
