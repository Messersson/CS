"""直接从 Microsoft Qlib `vendor/qlib/qlib/contrib/data/loader.py`（`Alpha158DL`）迁移的 CS2 因子库。

对照 `Alpha158DL.get_feature_config` 源码表达式（MIT License），剔除 CS2 缺失的真实成交额/VWAP
以及完全共线重复项（如 `CNTP+CNTN=1`、`SUMP+SUMN=1` 保留差分项 `CNTD`/`SUMD`），
按 CS2 `T+7` 周期选择窗口 `(7, 14, 30)`，产出 **35 个严格因果、零前视的 Qlib Alpha158 增强因子**：

  - **K 线微观结构 5 项**（补充 `panel_ml.py` 已晋级的 `kmid/klen/ksft`）：
    - `qlib_kup`   = `(high - max(open, close)) / open`
    - `qlib_kup2`  = `(high - max(open, close)) / (high - low + eps)`
    - `qlib_klow`  = `(min(open, close) - low) / open`
    - `qlib_klow2` = `(min(open, close) - low) / (high - low + eps)`
    - `qlib_ksft2` = `(2*close - high - low) / (high - low + eps)`
  - **趋势线性度与回归残差（`w ∈ {7, 14, 30}`）**：
    - `qlib_beta_{w}` = `Slope(close, w) / close`
    - `qlib_rsqr_{w}` = `Rsquare(close, w)`（区分流畅趋势 vs 震荡噪声）
    - `qlib_resi_{w}` = `Resi(close, w) / close`（价格偏离线性趋势的弹弓距离）
  - **分布分位包络（`w ∈ {7, 14, 30}`）**：
    - `qlib_qtlu_{w}` = `Quantile(close, w, 0.8) / close`
    - `qlib_qtld_{w}` = `Quantile(close, w, 0.2) / close`
  - **Aroon 极值时距（`w ∈ {7, 14, 30}`）**：
    - `qlib_imax_{w}` = `IdxMax(high, w) / w`
    - `qlib_imin_{w}` = `IdxMin(low, w) / w`
    - `qlib_imxd_{w}` = `(IdxMax(high, w) - IdxMin(low, w)) / w`
  - **涨跌持续性与 Gain/Loss 动量差（`w ∈ {7, 14, 30}`）**：
    - `qlib_cntd_{w}` = `Mean(close > ref(close,1), w) - Mean(close < ref(close,1), w)`
    - `qlib_sumd_{w}` = `(Sum(gain, w) - Sum(loss, w)) / (Sum(|diff|, w) + eps)`

严格因果保证：第 `t` 行仅使用 `[max(0, t-w+1) .. t]` 历史 OHLC，绝不使用任何未来值。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .data import MarketRecord

ALPHA158_WINDOWS: tuple[int, ...] = (7, 14, 30)
_ROLLING_BASES: tuple[str, ...] = (
    "beta", "rsqr", "resi",
    "qtlu", "qtld",
    "imax", "imin", "imxd",
    "cntd", "sumd",
)

QLIB_ALPHA158_CS2_NAMES: tuple[str, ...] = (
    "qlib_kup",
    "qlib_kup2",
    "qlib_klow",
    "qlib_klow2",
    "qlib_ksft2",
) + tuple(f"qlib_{b}_{w}" for w in ALPHA158_WINDOWS for b in _ROLLING_BASES)


def _compute_item_alpha158(
    opn: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """向量化计算单个饰品在指定时间索引 `indices` 上的 35 个 Qlib Alpha158 因子。"""
    n = len(close)
    m = len(indices)
    out = np.zeros((m, len(QLIB_ALPHA158_CS2_NAMES)), dtype=np.float32)
    eps = 1e-12

    span = np.maximum(high - low, eps)
    opn_s = np.maximum(opn, eps)
    hi_body = np.maximum(opn, close)
    lo_body = np.minimum(opn, close)

    kup = np.clip((high - hi_body) / opn_s, 0.0, 2.0)
    kup2 = np.clip((high - hi_body) / span, 0.0, 1.0)
    klow = np.clip((lo_body - low) / opn_s, 0.0, 2.0)
    klow2 = np.clip((lo_body - low) / span, 0.0, 1.0)
    ksft2 = np.clip((2.0 * close - high - low) / span, -1.0, 1.0)

    out[:, 0] = kup[indices]
    out[:, 1] = kup2[indices]
    out[:, 2] = klow[indices]
    out[:, 3] = klow2[indices]
    out[:, 4] = ksft2[indices]

    diff = np.zeros(n, dtype=np.float64)
    diff[1:] = np.diff(close)
    up_ind = (diff > 0.0).astype(np.float64)
    dn_ind = (diff < 0.0).astype(np.float64)
    gain = np.maximum(diff, 0.0)
    loss = np.maximum(-diff, 0.0)
    abs_d = np.abs(diff)

    # 预计算前缀和加速 CNTD / SUMD
    cs_up = np.concatenate(([0.0], np.cumsum(up_ind)))
    cs_dn = np.concatenate(([0.0], np.cumsum(dn_ind)))
    cs_g = np.concatenate(([0.0], np.cumsum(gain)))
    cs_l = np.concatenate(([0.0], np.cumsum(loss)))
    cs_abs = np.concatenate(([0.0], np.cumsum(abs_d)))

    col_base = 5
    for w_idx, w in enumerate(ALPHA158_WINDOWS):
        c0 = col_base + w_idx * len(_ROLLING_BASES)
        # 预计算标准自变量 t = [0..w-1] 中心化常数（OLS 闭式解）
        t_grid = np.arange(w, dtype=np.float64)
        t_mean = 0.5 * (w - 1)
        t_centered = t_grid - t_mean
        ss_tt = float(np.dot(t_centered, t_centered))

        for k, i in enumerate(indices):
            lo = max(0, int(i) - w + 1)
            seg_c = close[lo : int(i) + 1]
            seg_h = high[lo : int(i) + 1]
            seg_l = low[lo : int(i) + 1]
            cur_c = max(float(close[i]), eps)
            lw = len(seg_c)

            if lw == w:
                y_mean = float(np.mean(seg_c))
                yc = seg_c - y_mean
                s_xy = float(np.dot(t_centered, yc))
                slope = s_xy / max(ss_tt, eps)
                ss_yy = float(np.dot(yc, yc))
                y_hat_last = y_mean + slope * (w - 1 - t_mean)
                rsqr = (s_xy * s_xy) / (ss_tt * ss_yy) if (ss_tt > 0.0 and ss_yy > eps) else 0.0
                beta = slope / cur_c
                resi = (cur_c - y_hat_last) / cur_c
            else:
                beta = 0.0
                rsqr = 0.0
                resi = 0.0

            qtlu = float(np.quantile(seg_c, 0.8)) / cur_c
            qtld = float(np.quantile(seg_c, 0.2)) / cur_c

            # Qlib IdxMax / IdxMin: 与 `w` 归一化（0 表示最远端，1 表示最新日）
            idx_max = float(np.argmax(seg_h) + 1) / float(lw)
            idx_min = float(np.argmin(seg_l) + 1) / float(lw)
            imxd = idx_max - idx_min

            # CNTD & SUMD（忽略 index 0 的伪 diff=0）
            lo_d = max(1, lo)
            cnt_d = max(1, int(i) + 1 - lo_d)
            cntd = float(((cs_up[int(i) + 1] - cs_up[lo_d]) - (cs_dn[int(i) + 1] - cs_dn[lo_d])) / cnt_d)
            denom = float(cs_abs[int(i) + 1] - cs_abs[lo_d]) + eps
            sumd = float(((cs_g[int(i) + 1] - cs_g[lo_d]) - (cs_l[int(i) + 1] - cs_l[lo_d])) / denom)

            out[k, c0 + 0] = max(-1.0, min(1.0, beta))
            out[k, c0 + 1] = max(0.0, min(1.0, rsqr if math.isfinite(rsqr) else 0.0))
            out[k, c0 + 2] = max(-1.5, min(1.5, resi))
            out[k, c0 + 3] = max(0.2, min(3.0, qtlu))
            out[k, c0 + 4] = max(0.2, min(3.0, qtld))
            out[k, c0 + 5] = idx_max
            out[k, c0 + 6] = idx_min
            out[k, c0 + 7] = imxd
            out[k, c0 + 8] = cntd
            out[k, c0 + 9] = sumd

    return out


def build_qlib_alpha158_matrix(
    grouped: dict[str, list[MarketRecord]],
    dates: np.ndarray,
    items: np.ndarray,
) -> np.ndarray:
    """按 `build_panel_matrix` 返回的 `(dates, items)` 行顺序精确对齐构造 35 个 Qlib 因子。"""
    n_rows = len(dates)
    out = np.zeros((n_rows, len(QLIB_ALPHA158_CS2_NAMES)), dtype=np.float32)

    # 先收集每只饰品在目标面板中出现的位置
    item_to_positions: dict[str, list[tuple[int, str]]] = {}
    for row_i in range(n_rows):
        iid = str(items[row_i])
        ds = str(dates[row_i])[:10]
        item_to_positions.setdefault(iid, []).append((row_i, ds))

    for iid, pos_list in item_to_positions.items():
        recs = grouped.get(iid)
        if not recs:
            continue
        recs_s = sorted(recs, key=lambda r: r.date)
        date_to_idx = {
            (r.date.isoformat() if hasattr(r.date, "isoformat") else str(r.date)[:10]): i
            for i, r in enumerate(recs_s)
        }
        close = np.array([max(1e-6, float(r.price)) for r in recs_s], dtype=np.float64)
        high = np.array(
            [max(close[i], float(r.high if r.high is not None else close[i])) for i, r in enumerate(recs_s)],
            dtype=np.float64,
        )
        low = np.array(
            [min(close[i], max(1e-6, float(r.low if r.low is not None else close[i]))) for i, r in enumerate(recs_s)],
            dtype=np.float64,
        )
        opn = np.array(
            [max(1e-6, float(r.open if r.open is not None else close[i])) for i, r in enumerate(recs_s)],
            dtype=np.float64,
        )

        row_targets: list[int] = []
        time_idxs: list[int] = []
        for row_i, ds in pos_list:
            ti = date_to_idx.get(ds)
            if ti is not None:
                row_targets.append(row_i)
                time_idxs.append(ti)
        if not row_targets:
            continue
        mat = _compute_item_alpha158(opn, high, low, close, np.asarray(time_idxs, dtype=np.int64))
        out[np.asarray(row_targets, dtype=np.int64)] = mat

    return out
