r"""下一代金融量化因子与后处理模块（对标 Qlib Alpha158 / Numerai / AFML Ch.10）。

全部零新增依赖（纯 NumPy + SciPy），严格因果（Zero Lookahead）：
  1. **Qlib Alpha158 精选增量因子 + Parkinson 波动率 + 全市场宽度（12 维）**：
     - `kmid`, `klen`, `ksft`, `kup`, `klow`（K线微观实体与上下影线结构）
     - `imax_14`, `imin_14`, `imxd_14`（Aroon 极值时间索引：精准识别见底/见顶）
     - `sump_14`（14 日正向变动占比）、`parkinson_vol_14`（极差波动率，效率高于收盘波动率）
     - `cord_14`（价量增速相关性）、`ret_accel_3_7`（动量二阶导加速度）
     - `mkt_breadth_up_7d`（横截面宽度：7 日上涨占比，无 HMM 轻量化市场状态指标）
  2. **Numerai 风格特征中性化（Feature Neutralization）**：
     逐日对风格暴露（如价格档位、长周期动量、波动率）做 OLS 正交剥离，降低风格押注。
  3. **Rank-Gauss（分位正态化）**：
     逐日把异构模型分数映射为标准正态分布，压制极值并对齐多模型融合尺度。
  4. **AFML Ch.10 概率仓位缩放（Bet Sizing）**：
     将校准后的胜率 `p` 平滑映射为仓位乘子 $m = 2\Phi((p - 0.5)/\sqrt{p(1-p)}) - 1$。
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import norm


ALPHA_V2_NAMES = [
    "kmid",
    "klen",
    "ksft",
    "kup",
    "klow",
    "imax_14",
    "imin_14",
    "imxd_14",
    "sump_14",
    "parkinson_vol_14",
    "cord_14",
    "ret_accel_3_7",
    "mkt_breadth_up_7d",
]


def _safe_pos(v: Any, fallback: float) -> float:
    try:
        x = float(v)
        return x if (math.isfinite(x) and x > 0) else fallback
    except (TypeError, ValueError):
        return fallback


def build_alpha_v2_features(
    grouped: Mapping[str, Sequence[Any]],
    dates: np.ndarray,
    items: np.ndarray,
    ret_7d: np.ndarray | None = None,
) -> np.ndarray:
    """为给定面板 `(dates, items)` 对齐计算 13 维严格因果增量因子矩阵 `(N, 13)`。"""
    n_rows = len(dates)
    n_feat = len(ALPHA_V2_NAMES)
    out = np.zeros((n_rows, n_feat), dtype=np.float32)
    if n_rows == 0:
        return out

    idx_f = {name: j for j, name in enumerate(ALPHA_V2_NAMES)}
    # 预先按标的建立 (date_str -> row_values) 字典，保证与 panel_ml 任意过滤/排序完全对齐
    by_item_rows: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for r_idx in range(n_rows):
        by_item_rows[str(items[r_idx])].append((r_idx, str(dates[r_idx])[:10]))

    pk_const = 1.0 / (4.0 * math.log(2.0))
    for iid, pairs in by_item_rows.items():
        recs = grouped.get(iid)
        if not recs:
            continue
        recs_s = sorted(recs, key=lambda r: r.date)
        m = len(recs_s)
        d_to_i = {r.date.isoformat(): i for i, r in enumerate(recs_s)}

        close = np.array([_safe_pos(r.price, 1.0) for r in recs_s], dtype=np.float64)
        opn = np.array([_safe_pos(getattr(r, "open", None), close[i]) for i, r in enumerate(recs_s)], dtype=np.float64)
        high = np.array([max(close[i], opn[i], _safe_pos(getattr(r, "high", None), close[i])) for i, r in enumerate(recs_s)], dtype=np.float64)
        low = np.array([min(close[i], opn[i], _safe_pos(getattr(r, "low", None), close[i])) for i, r in enumerate(recs_s)], dtype=np.float64)
        vol = np.array([max(0.0, float(getattr(r, "volume", 0.0) or 0.0)) for r in recs_s], dtype=np.float64)
        log_p = np.log(np.maximum(close, 1e-6))

        # 单步日差分与成交量对数增速
        dc = np.zeros(m, dtype=np.float64)
        dlog_v = np.zeros(m, dtype=np.float64)
        lr1 = np.zeros(m, dtype=np.float64)
        if m > 1:
            dc[1:] = close[1:] - close[:-1]
            lr1[1:] = log_p[1:] - log_p[:-1]
            lv = np.log1p(vol)
            dlog_v[1:] = lv[1:] - lv[:-1]

        hl_log_sq = np.log(np.maximum(high / np.maximum(low, 1e-6), 1.0)) ** 2
        w = 14
        for r_idx, d_str in pairs:
            i = d_to_i.get(d_str)
            if i is None:
                continue
            o = max(opn[i], 1e-6)
            h = high[i]
            lo = low[i]
            c = close[i]
            out[r_idx, idx_f["kmid"]] = float(np.clip((c - o) / o, -1.0, 1.0))
            out[r_idx, idx_f["klen"]] = float(np.clip((h - lo) / o, 0.0, 1.5))
            out[r_idx, idx_f["ksft"]] = float(np.clip((2.0 * c - h - lo) / o, -1.5, 1.5))
            out[r_idx, idx_f["kup"]] = float(np.clip((h - max(o, c)) / o, 0.0, 1.0))
            out[r_idx, idx_f["klow"]] = float(np.clip((min(o, c) - lo) / o, 0.0, 1.0))

            s = max(0, i - w + 1)
            win_len = i - s + 1
            hi_win = high[s : i + 1]
            lo_win = low[s : i + 1]
            imax = float(np.argmax(hi_win) + 1) / float(win_len)
            imin = float(np.argmin(lo_win) + 1) / float(win_len)
            out[r_idx, idx_f["imax_14"]] = imax
            out[r_idx, idx_f["imin_14"]] = imin
            out[r_idx, idx_f["imxd_14"]] = imax - imin

            dc_win = dc[max(1, s) : i + 1]
            if len(dc_win) > 0:
                abs_sum = float(np.abs(dc_win).sum())
                pos_sum = float(dc_win[dc_win > 0].sum())
                out[r_idx, idx_f["sump_14"]] = pos_sum / (abs_sum + 1e-12)
            else:
                out[r_idx, idx_f["sump_14"]] = 0.5

            pk_var = float(hl_log_sq[s : i + 1].mean()) * pk_const
            out[r_idx, idx_f["parkinson_vol_14"]] = float(math.sqrt(max(0.0, pk_var)))

            if win_len >= 5:
                r_w = lr1[s : i + 1]
                v_w = dlog_v[s : i + 1]
                if np.std(r_w) > 1e-8 and np.std(v_w) > 1e-8:
                    cc = float(np.corrcoef(r_w, v_w)[0, 1])
                    out[r_idx, idx_f["cord_14"]] = cc if math.isfinite(cc) else 0.0

            if i >= 7:
                r3 = float(log_p[i] - log_p[i - 3])
                r7 = float(log_p[i] - log_p[i - 7])
                out[r_idx, idx_f["ret_accel_3_7"]] = float(np.clip(r3 - r7 * (3.0 / 7.0), -0.5, 0.5))

    # 当日横截面宽度（7 日上涨标的占比，严格仅用当日 t）
    if ret_7d is not None and len(ret_7d) == n_rows:
        date_groups: dict[str, list[int]] = defaultdict(list)
        for r_idx in range(n_rows):
            date_groups[str(dates[r_idx])[:10]].append(r_idx)
        col_b = idx_f["mkt_breadth_up_7d"]
        for _, idxs in date_groups.items():
            ix = np.asarray(idxs, dtype=np.int64)
            out[ix, col_b] = float((ret_7d[ix] > 0.0).mean())

    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def rank_gauss_by_date(scores: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """按当日横截面执行 Rank-Gauss 映射为标准正态分布（稳定厚尾与极值）。"""
    n = len(scores)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    d_strs = np.asarray([str(d)[:10] for d in dates])
    for ds in set(d_strs.tolist()):
        m = d_strs == ds
        vals = scores[m].astype(np.float64)
        k = len(vals)
        if k <= 2:
            out[m] = 0.0
            continue
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(k, dtype=np.float64)
        ranks[order] = (np.arange(k, dtype=np.float64) + 0.5) / float(k)
        ranks = np.clip(ranks, 1e-4, 1.0 - 1e-4)
        out[m] = norm.ppf(ranks)
    return out


def feature_neutralize_by_date(
    scores: np.ndarray,
    X_style: np.ndarray,
    dates: np.ndarray,
    *,
    proportion: float = 0.35,
) -> np.ndarray:
    """Numerai 风格逐日特征中性化：从预测分数中剥离线性风格暴露 `proportion ∈ [0, 1]`。"""
    prop = float(np.clip(proportion, 0.0, 1.0))
    if prop <= 1e-9 or len(scores) == 0:
        return scores.astype(np.float64, copy=True)

    out = scores.astype(np.float64, copy=True)
    Xs = np.asarray(X_style, dtype=np.float64)
    if Xs.ndim == 1:
        Xs = Xs.reshape(-1, 1)
    d_strs = np.asarray([str(d)[:10] for d in dates])
    for ds in set(d_strs.tolist()):
        m = d_strs == ds
        p = out[m]
        F = Xs[m]
        if len(p) <= F.shape[1] + 5:
            continue
        # 居中并加截距项，使用伪逆防止共线性炸开
        F_std = np.std(F, axis=0)
        F_norm = (F - np.mean(F, axis=0)) / np.where(F_std > 1e-8, F_std, 1.0)
        F_norm = np.nan_to_num(F_norm, nan=0.0, posinf=0.0, neginf=0.0)
        F_design = np.column_stack([np.ones(len(p)), F_norm])
        coef, *_ = np.linalg.lstsq(F_design, p, rcond=None)
        exposure = F_design @ coef
        out[m] = p - prop * (exposure - float(np.mean(p)))
    return out


def afml_bet_size(
    probs: np.ndarray | float,
    *,
    min_mult: float = 0.40,
    max_mult: float = 1.60,
    neutral_prob: float = 0.50,
) -> np.ndarray | float:
    r"""AFML Ch.10 基于概率的连续仓位缩放乘子。

    映射关系：$z = (p - p_0) / \sqrt{p(1-p)}$, $m = 2\Phi(z) - 1$，
    仅用于调整正期望标的的相对预算比例，不替代风控硬上限。
    """
    is_scalar = np.ndim(probs) == 0
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    z = (p - float(neutral_prob)) / np.sqrt(p * (1.0 - p))
    m = 2.0 * norm.cdf(z) - 1.0  # ∈ [-1, 1]
    # 对 p >= neutral_prob 平滑映射到 [min_mult, max_mult]
    mult = np.where(
        m >= 0.0,
        1.0 + m * (float(max_mult) - 1.0),
        np.maximum(float(min_mult), 1.0 + m * (1.0 - float(min_mult))),
    )
    mult = np.clip(mult, float(min_mult), float(max_mult))
    return float(mult) if is_scalar else mult
