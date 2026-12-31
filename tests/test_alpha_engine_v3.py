"""Alpha Engine v3 核心引擎单元测试。"""

from __future__ import annotations

import numpy as np

from cs_quant.alpha_engine_v3 import combine_v3_signal


def test_combine_v3_signal_and_family_agreement() -> None:
    dates = np.array(["2026-12-31"] * 4)
    z_map = {
        "cat_qsm_h3": np.array([2.2, 1.1, -1.1, -2.2]),
        "cat_query_softmax": np.array([2.0, 1.0, -1.0, -2.0]),
        "lgb_lambdarank": np.array([1.8, 0.5, -0.5, -1.8]),
        "xgb_rank_ndcg": np.array([1.5, -0.4, 0.2, -1.5]),
        "extratrees_bag": np.array([1.4, 0.6, -0.7, -1.4]),
        "mlp_smooth": np.array([1.2, 0.8, -0.8, -1.2]),
        "huber_robust": np.array([1.0, -0.9, 0.6, -1.0]),
    }
    v3_z, agree, fams = combine_v3_signal(z_map, dates)
    assert v3_z.shape == (4,)
    assert agree.shape == (4,)
    assert len(fams) == 5
    # 第 0 项与第 3 项：5 大数学家族 100% 同向一致
    assert abs(float(agree[0]) - 1.0) < 1e-6
    assert abs(float(agree[3]) - 1.0) < 1e-6
    assert v3_z[0] > v3_z[1] > v3_z[2] > v3_z[3]
    # 第 1 项存在分歧（cat/neural/gbdt正, linear负），一致度 < 1.0
    assert float(agree[1]) < 1.0
