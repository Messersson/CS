"""机构级量化升级单元测试（AFML 唯一性权重 / LambdaRank / DoubleEnsemble / FreqAI DI 门控）。"""

from __future__ import annotations

import numpy as np

from cs_quant.fee_hurdle_trainer import replay_fee_hurdle
from cs_quant.quant_upgrades import (
    DissimilarityIndexGate,
    build_lambdarank_groups_and_labels,
    compute_afml_sample_weights,
    cross_sectional_zscore,
    fit_predict_double_ensemble,
)


def test_afml_sample_weights_overlap_and_decay() -> None:
    # 构造前段高密度重叠日期 + 后段稀疏最新日期
    dates = np.array(
        ["2026-01-01"] * 10
        + ["2026-01-02"] * 10
        + ["2026-04-01"] * 2
    )
    w = compute_afml_sample_weights(dates, horizon=7, half_life_days=45.0)
    assert w.shape == (len(dates),)
    assert np.isfinite(w).all()
    assert abs(float(w.mean()) - 1.0) < 1e-6
    # 最新且低并发样本权重应显著高于旧且高并发样本
    assert w[-1] > w[0]

    # 回归测试：模拟 700 品大面板高并发场景，绝不能被 min_weight 截平为全 1.0
    big_dates = np.array(["2026-01-01"] * 500 + ["2026-03-01"] * 500 + ["2026-06-01"] * 500)
    wb = compute_afml_sample_weights(big_dates, horizon=7, half_life_days=90.0)
    assert float(wb.std()) > 0.1
    assert wb[-1] > wb[0] * 2.0


def test_lambdarank_grouping_and_labels() -> None:
    dates = np.array(["2026-05-02"] * 10 + ["2026-05-01"] * 10 + ["2026-05-03"] * 3)
    y = np.linspace(-0.1, 0.2, len(dates))
    order, groups, labels = build_lambdarank_groups_and_labels(dates, y, n_bins=5, min_group_size=8)
    # 仅保留样本数 >= 8 的两个交易日（按日期升序排列）
    assert groups == [10, 10]
    assert len(order) == 20
    assert len(labels) == 20
    assert int(labels.min()) == 0
    assert int(labels.max()) == 4
    # 排序后前 10 行应全部来自 2026-05-01
    assert set(dates[order[:10]].tolist()) == {"2026-05-01"}


def test_cross_sectional_zscore_zero_mean_unit_var() -> None:
    dates = np.array(["2026-06-01"] * 5 + ["2026-06-02"] * 5)
    raw = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    z = cross_sectional_zscore(raw, dates)
    assert abs(float(z[:5].mean())) < 1e-6
    assert abs(float(z[:5].std()) - 1.0) < 1e-6
    # 常数横截面应安全归零而不是 NaN
    assert np.allclose(z[5:], 0.0)


def test_double_ensemble_runs_and_selects_features() -> None:
    rng = np.random.default_rng(7)
    n_tr, n_te, n_feat = 240, 40, 24
    X_tr = rng.normal(size=(n_tr, n_feat))
    X_te = rng.normal(size=(n_te, n_feat))
    y_tr = 0.4 * X_tr[:, 0] - 0.3 * X_tr[:, 1] + 0.05 * rng.normal(size=n_tr)
    preds, meta = fit_predict_double_ensemble(
        X_tr, y_tr, X_te, n_rounds=3, keep_ratio=0.75, min_features=12
    )
    assert preds.shape == (n_te,)
    assert np.isfinite(preds).all()
    assert meta["rounds"][0]["n_features"] == 24
    assert meta["final_features"] < 24
    assert meta["final_features"] >= 12


def test_dissimilarity_index_gate_detects_ood_and_handles_nans() -> None:
    rng = np.random.default_rng(11)
    X_tr = rng.normal(size=(300, 10))
    # 模拟历史全缺失的跨平台价差列（第 9 列）
    X_tr[:, 9] = np.nan
    gate = DissimilarityIndexGate(threshold_quantile=0.95).fit(X_tr)
    assert gate.summary()["n_active_features"] == 9

    X_normal = rng.normal(size=(5, 10))
    X_normal[:, 9] = np.nan
    X_ood = np.full((2, 10), 12.0)
    X_ood[:, 9] = np.nan
    di_n, ok_n = gate.score(X_normal)
    di_o, ok_o = gate.score(X_ood)
    assert np.all(di_o > di_n.max())
    assert not np.any(ok_o)
    assert ok_n.mean() >= 0.8


def test_replay_fee_hurdle_respects_di_gate() -> None:
    daily_preds = {"2026-10-01": {"A": (0.08, 0.80), "B": (0.05, 0.70)}}
    prices = {
        "2026-10-02": {"A": (100.0, 100.0), "B": (100.0, 100.0)},
        "2026-10-09": {"A": (100.0, 100.0), "B": (105.0, 105.0)},
    }
    di_map = {"2026-10-01": {"A": 3.5, "B": 0.9}}
    res = replay_fee_hurdle(
        daily_preds,
        prices,
        topk=2,
        fee=0.02,
        slip=0.0,
        use_hurdle_gate=True,
        min_prob=0.45,
        min_pred_net=0.005,
        di_map=di_map,
        di_threshold=1.8,
    )
    assert res["di_blocked_candidates"] == 1
    assert res["buys"] == 1
