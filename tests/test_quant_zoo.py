"""异构多族模型动物园（quant_zoo）单元测试。"""

from __future__ import annotations

import numpy as np

from cs_quant.quant_zoo import fit_predict_zoo_fold, fit_simplex_meta_weights


def test_fit_simplex_meta_weights_identifies_signal_model() -> None:
    rng = np.random.default_rng(5)
    y = rng.normal(size=400)
    preds = {
        "good": y + 0.2 * rng.normal(size=400),
        "noise": rng.normal(size=400),
        "anti": -y + 0.2 * rng.normal(size=400),
    }
    w = fit_simplex_meta_weights(preds, y, shrink_to_equal=0.10)
    assert abs(sum(w.values()) - 1.0) < 1e-3
    assert all(v >= 0.0 for v in w.values())
    assert w["good"] > 0.80
    assert w["anti"] < 0.06


def test_fit_predict_zoo_fold_produces_all_diverse_families() -> None:
    rng = np.random.default_rng(12)
    n_tr, n_te, p = 320, 80, 12
    # 16 个交易日 × 20 标的，满足 groupby >= 10 个交易日
    dates_tr = np.repeat(np.array([f"2026-01-{d:02d}" for d in range(1, 17)]), 20)
    dates_te = np.repeat(np.array([f"2026-02-{d:02d}" for d in range(1, 5)]), 20)
    X_tr = rng.normal(size=(n_tr, p))
    X_te = rng.normal(size=(n_te, p))
    fwd_tr = 0.04 * X_tr[:, 0] - 0.03 * (X_tr[:, 1] ** 2) + 0.02 * rng.normal(size=n_tr)
    exc_tr = fwd_tr - fwd_tr.mean()
    y_up_tr = (fwd_tr > 0.0).astype(np.int32)

    preds = fit_predict_zoo_fold(
        X_tr,
        dates_tr,
        fwd_tr,
        exc_tr,
        y_up_tr,
        X_te,
        dates_te,
        horizon=7,
        include_catboost_rank=False,  # 单元测试保持极速，真实冠军联赛开启 CatBoost QuerySoftMax
    )
    for key in ("mlp_smooth", "spline_ridge", "huber_robust", "ens_non_tree", "ens_super_diverse"):
        assert key in preds
        assert preds[key].shape == (n_te,)
        assert np.isfinite(preds[key]).all()
    # 确认验证集真实信号方向正确（与 X_te[:, 0] 正相关）
    corr_sup = float(np.corrcoef(preds["ens_super_diverse"], X_te[:, 0])[0, 1])
    assert corr_sup > 0.30
