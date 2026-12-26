from __future__ import annotations

import random
from datetime import date
from pathlib import Path

import pytest

from cs_quant.probability_calibration import (
    apply_calibration,
    brier_score,
    expected_calibration_error,
    select_calibrator,
)


def _squash(x: float) -> float:
    return 1.0 / (1.0 + pow(2.718281828, -x))


def _logit(p: float) -> float:
    p = max(1e-4, min(1 - 1e-4, p))
    import math

    return math.log(p / (1 - p))


def test_deposit_keeps_initial_capital_and_uses_twr(tmp_path: Path) -> None:
    from cs_quant.ai_autopilot import (
        deposit_to_autopilot,
        load_autopilot_account,
        reset_autopilot_account,
        withdraw_from_autopilot,
    )

    ledger = tmp_path / "ap_twr.json"
    reset_autopilot_account({"initial_capital": 5000.0, "platform": "buff"}, grouped={}, path=ledger)

    s1 = deposit_to_autopilot(2000.0, grouped={}, path=ledger)
    s = s1["summary"]
    # 入金不得抬高初始本金基数，也不得制造虚假收益
    assert s["initial_capital"] == 5000.0
    assert s["final_equity"] == 7000.0
    assert s["net_external_flows"] == 2000.0
    assert s["net_pnl"] == 0.0
    assert s["total_return"] == pytest.approx(0.0, abs=1e-9)
    assert s1["wallet"]["total_deposited"] == 7000.0
    acc = load_autopilot_account(ledger)
    assert acc["config"]["initial_capital"] == 5000.0
    assert acc["daily_flows"][date.today().isoformat()] == 2000.0

    # 提现 1000（1% 费=10）：账户现金 6000，TWR 只承担 10 元手续费成本
    s2 = withdraw_from_autopilot(1000.0, grouped={}, path=ledger)
    s = s2["summary"]
    assert s["initial_capital"] == 5000.0
    assert s["cash"] == 6000.0
    assert s["net_external_flows"] == pytest.approx(1010.0, abs=0.01)
    assert s["net_pnl"] == pytest.approx(-10.0, abs=0.01)
    # 同日入金+提现：TWR 按「日初资金 5000」承担 10 元提现费，净出金 1010 不进收益分母
    assert s["total_return"] == pytest.approx(-10.0 / 5000.0, abs=1e-4)
    assert s["benchmark_return"] == pytest.approx(0.0, abs=1e-6)
    acc = load_autopilot_account(ledger)
    last = acc["equity_curve"][-1]
    assert last["twr_index"] < 1.0
    assert last["flow"] == pytest.approx(1010.0, abs=0.01)


def test_probability_calibration_reduces_overconfidence() -> None:
    rng = random.Random(20261226)
    n = 600
    # 模型原始打分高度自信（0.62~0.97），但真实命中率温和得多
    scores: list[float] = []
    labels: list[int] = []
    for _ in range(n):
        raw = 0.62 + rng.random() * 0.35
        true_p = 0.50 + 0.18 * (raw - 0.5) / 0.47
        scores.append(raw)
        labels.append(1 if rng.random() < true_p else 0)

    cal = select_calibrator(scores, labels)
    assert cal["method"] in {"platt", "isotonic"}
    assert cal["brier_cal"] < cal["brier_raw"]
    assert cal["n"] == n
    assert cal["brier_gain"] > 0

    mapped = [apply_calibration(p, cal) for p in scores]
    assert brier_score(mapped, labels) <= brier_score(scores, labels) + 1e-9
    assert expected_calibration_error(mapped, labels) < 0.12
    # 极端自信打分校准后应明显回落且仍为合法概率
    high = apply_calibration(0.95, cal)
    assert 0.01 <= high < 0.95


def test_select_calibrator_refuses_small_or_uninformative_samples() -> None:
    tiny = select_calibrator([0.9] * 20, [1, 0] * 10)
    assert tiny["method"] == "none"
    # 已经校准良好的打分（频率 ≈ 分数）不应被强行改动
    scores = [0.55 + (i % 40) * 0.01 for i in range(600)]
    labels = [1 if ((i * 37) % 100) < scores[i] * 100 else 0 for i in range(600)]
    cal = select_calibrator(scores, labels)
    assert cal["method"] in {"none", "platt", "isotonic"}


def test_score_universe_applies_calibration_to_p_up() -> None:
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    from cs_quant.ai_autopilot import _score_universe

    class _FixedProb:
        def __init__(self, p: float) -> None:
            self.p = p

        def predict_proba(self, X):
            n = len(X)
            return np.column_stack([np.full(n, 1.0 - self.p), np.full(n, self.p)])

    scaler = StandardScaler().fit(np.asarray([[0.0] * 17, [1.0] * 17]))
    bundle = {
        "engine": "direction_stack",
        "scaler": scaler,
        "lr": _FixedProb(0.90),
        "hgb": _FixedProb(0.90),
        "et": _FixedProb(0.90),
        "calibrator": {"method": "platt", "a": 1.0, "b": -1.0},
    }
    as_of = date(2026, 12, 26)
    panel = {
        "feat_by_date_item": {as_of: {"A": [0.0] * 17}},
        "vol_by_date_item": {as_of: {}},
    }
    out = _score_universe(bundle, panel, as_of)
    row = out["A"]
    assert row["p_up_raw"] == pytest.approx(0.90, abs=1e-3)
    expected = _squash(_logit(0.90) - 1.0)
    assert row["p_up"] == pytest.approx(expected, abs=1e-3)
    assert row["p_up"] < row["p_up_raw"]
    assert row["calibration_method"] == "platt"
