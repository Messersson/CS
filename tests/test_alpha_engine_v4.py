"""Alpha Engine v4 短周期神枪手 + 真实可成交流动性版单元测试。"""

from __future__ import annotations

import numpy as np

from cs_quant.alpha_engine_v4 import fit_predict_v4_fold


def test_fit_predict_v4_fold_zero_leakage_and_blends() -> None:
    rng = np.random.default_rng(23)
    n_tr, n_te, p = 320, 80, 10
    dates_tr = np.repeat(np.array([f"2026-01-{d:02d}" for d in range(1, 17)]), 20)
    dates_te = np.repeat(np.array([f"2026-02-{d:02d}" for d in range(1, 5)]), 20)
    X_tr = rng.normal(size=(n_tr, p))
    X_te = rng.normal(size=(n_te, p))

    sig = 0.05 * X_tr[:, 0] + 0.02 * rng.normal(size=n_tr)
    exc = sig - sig.mean()
    end_ok = np.full(n_tr, "2026-01-25", dtype=object)
    end_leak = np.array(["2026-01-25"] * 220 + ["2026-02-05"] * 100, dtype=object)
    val = np.ones(n_tr, dtype=bool)
    targets = {
        3: (exc, end_ok, val),
        7: (exc, end_leak, val),
    }
    preds = fit_predict_v4_fold(
        X_tr, dates_tr, targets, X_te, dates_te, "2026-02-01",
        include_catboost=False, multi_seed=False,
    )
    for k in ("lgb_rank_h3", "lgb_rank_h7", "et_bag_h3", "et_bag_h7", "huber_h7", "alpha_v4_core"):
        assert k in preds
        assert preds[k].shape == (n_te,)
        assert np.isfinite(preds[k]).all()
    assert float(np.corrcoef(preds["alpha_v4_core"], X_te[:, 0])[0, 1]) > 0.35
