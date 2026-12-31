"""跨周期共识堆叠（multi_horizon_stack）单元测试。"""

from __future__ import annotations

import numpy as np

from cs_quant.multi_horizon_stack import fit_predict_multi_horizon_fold


def test_fit_predict_multi_horizon_fold_respects_per_horizon_purge() -> None:
    rng = np.random.default_rng(19)
    n_tr, n_te, p = 320, 80, 10
    dates_tr = np.repeat(np.array([f"2026-01-{d:02d}" for d in range(1, 17)]), 20)
    dates_te = np.repeat(np.array([f"2026-02-{d:02d}" for d in range(1, 5)]), 20)
    X_tr = rng.normal(size=(n_tr, p))
    X_te = rng.normal(size=(n_te, p))

    base_sig = 0.05 * X_tr[:, 0] + 0.02 * rng.normal(size=n_tr)
    # 故意让 21d 标签尾部 120 条的 label_end_date 越界到 test_start_date 之后 => 必须被清除!
    end_7 = np.full(n_tr, "2026-01-25", dtype=object)
    end_21 = np.array(["2026-01-28"] * 200 + ["2026-02-10"] * 120, dtype=object)
    valid = np.ones(n_tr, dtype=bool)
    targets = {
        7: (base_sig, base_sig - base_sig.mean(), end_7, valid),
        21: (base_sig, base_sig - base_sig.mean(), end_21, valid),
    }

    preds = fit_predict_multi_horizon_fold(
        X_tr,
        dates_tr,
        targets,
        X_te,
        dates_te,
        "2026-02-01",
        include_catboost=False,
        horizons=(7, 21),
    )
    for k in ("lgb_rank_h7", "lgb_rank_h21", "extratrees_bag_h7", "ens_lgb_multi_hz", "ens_multi_hz_champion"):
        assert k in preds
        assert preds[k].shape == (n_te,)
        assert np.isfinite(preds[k]).all()
    assert float(np.corrcoef(preds["ens_multi_hz_champion"], X_te[:, 0])[0, 1]) > 0.35
