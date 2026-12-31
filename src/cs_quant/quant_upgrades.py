"""机构级金融量化升级组件（零新依赖，直接对标 Qlib / AFML / FreqAI）。

包含四个严格因果（Zero Lookahead）的可复用模块：
  1. **AFML Sample Uniqueness + 时间衰减权重**（López de Prado Ch.4）：
     修正 T+7 / 14d 重叠标签导致的样本伪独立与过拟合，同时按指数半衰期赋予近期行情更高权重。
  2. **Qlib `LambdaRank` 横截面排序构建器**：
     按交易日分组并生成离散相关性等级（0..n_bins-1），让 LightGBM 直接优化当日 Top-K 排序。
  3. **简化版 Qlib `DoubleEnsemble`（ICDM 2020）**：
     迭代执行阻尼样本重加权（避免噪声极值主导）与特征子集筛选（剔除冗余/失效因子）。
  4. **FreqAI Dissimilarity Index (DI) 分布外门控**：
     仅在训练集上拟合标准化中心与典型距离，预测时识别极端未见行情（OOD）并触发观望保护。
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np


def compute_afml_sample_weights(
    dates: np.ndarray,
    *,
    horizon: int = 7,
    half_life_days: float = 90.0,
    min_weight: float = 0.05,
) -> np.ndarray:
    """计算重叠标签唯一性权重 × 指数时间衰减权重，并归一化至均值 = 1.0。

    对于面板中处于日期 `d` 的样本，其持有标签窗口近似覆盖 `[d, d + horizon - 1]`；
    同日及窗口内并存样本越多，单个样本提供的新增独立信息越少，按 `1 / avg_concurrency`
    降低权重，同时乘以 `0.5 ** (age_days / half_life_days)`。
    """
    n = len(dates)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    hz = max(1, int(horizon))

    # 解析为整数 ordinal（支持 ISO 字符串数组或 date 数组）
    ords = np.empty(n, dtype=np.int64)
    cache: dict[Any, int] = {}
    for i in range(n):
        d_val = dates[i]
        o = cache.get(d_val)
        if o is None:
            o = d_val.toordinal() if isinstance(d_val, date) else date.fromisoformat(str(d_val)[:10]).toordinal()
            cache[d_val] = o
        ords[i] = o

    min_o = int(ords.min())
    max_o = int(ords.max())
    span = max_o - min_o + hz + 2

    # 差分数组快速统计每个日历日的并发活跃标签数 c[t]
    diff = np.zeros(span + 1, dtype=np.float64)
    rel = ords - min_o
    np.add.at(diff, rel, 1.0)
    np.add.at(diff, rel + hz, -1.0)
    daily_conc = np.cumsum(diff[:span])
    daily_conc = np.maximum(daily_conc, 1.0)

    # 前缀和 O(1) 计算每个样本窗口 `[rel, rel + hz - 1]` 的平均并发度的倒数
    inv_conc = 1.0 / daily_conc
    prefix = np.concatenate(([0.0], np.cumsum(inv_conc)))
    uniqueness = (prefix[rel + hz] - prefix[rel]) / float(hz)

    # 先分别归一化唯一性与时间衰减，避免大面板（700品×7d并发≈4900）被绝对 min_weight 截平为常数 1.0
    u_mean = float(uniqueness.mean())
    if u_mean > 0:
        uniqueness = uniqueness / u_mean

    # 指数时间衰减（仅依赖当前训练集自身的最大日期，零前视）
    if half_life_days > 0:
        age = (max_o - ords).astype(np.float64)
        decay = np.power(0.5, age / float(half_life_days))
        d_mean = float(decay.mean())
        if d_mean > 0:
            decay = decay / d_mean
    else:
        decay = np.ones(n, dtype=np.float64)

    w = uniqueness * decay
    mean_w = float(w.mean())
    if mean_w > 0:
        w = w / mean_w
    w = np.clip(w, min_weight, 5.0)
    mean_w = float(w.mean())
    if mean_w > 0:
        w = w / mean_w
    return w


def build_lambdarank_groups_and_labels(
    dates: np.ndarray,
    y_target: np.ndarray,
    *,
    n_bins: int = 5,
    min_group_size: int = 8,
) -> tuple[np.ndarray, list[int], np.ndarray]:
    """按交易日分组构建 LightGBM LambdaRank 所需的排序索引、group 列表和整数相关性标签。"""
    n = len(dates)
    if n == 0:
        return np.empty(0, dtype=np.int64), [], np.empty(0, dtype=np.int32)
    bins = max(2, int(n_bins))

    # 稳定按日期字符串分组
    date_strs = np.asarray([str(d)[:10] for d in dates])
    buckets: dict[str, list[int]] = {}
    for idx, ds in enumerate(date_strs):
        buckets.setdefault(ds, []).append(idx)

    order_parts: list[int] = []
    groups: list[int] = []
    rel_parts: list[int] = []

    for ds in sorted(buckets.keys()):
        idxs = buckets[ds]
        m = len(idxs)
        if m < min_group_size:
            continue
        vals = np.asarray([y_target[i] for i in idxs], dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            keep_pos = [pos for pos in range(m) if np.isfinite(vals[pos])]
            if len(keep_pos) < min_group_size:
                continue
            idxs = [idxs[pos] for pos in keep_pos]
            vals = vals[keep_pos]
            m = len(idxs)
        # 百分位秩映射为 0 .. bins-1 整数等级（处理平局）
        ranks = np.argsort(np.argsort(vals, kind="mergesort"), kind="mergesort")
        pct = ranks / float(max(m - 1, 1))
        grades = np.clip(np.floor(pct * bins).astype(np.int32), 0, bins - 1)
        order_parts.extend(idxs)
        groups.append(m)
        rel_parts.extend(grades.tolist())

    return (
        np.asarray(order_parts, dtype=np.int64),
        groups,
        np.asarray(rel_parts, dtype=np.int32),
    )


def cross_sectional_zscore(scores: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """按当日横截面做稳健 z-score，便于融合回归分数与 LambdaRank 排序分数。"""
    out = np.zeros(len(scores), dtype=np.float64)
    if len(scores) == 0:
        return out
    date_strs = np.asarray([str(d)[:10] for d in dates])
    for ds in set(date_strs.tolist()):
        m = date_strs == ds
        s = scores[m].astype(np.float64)
        std = float(np.std(s))
        if std > 1e-8:
            out[m] = np.clip((s - float(np.mean(s))) / std, -4.0, 4.0)
        else:
            out[m] = 0.0
    return out


def fit_predict_double_ensemble(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    n_rounds: int = 3,
    keep_ratio: float = 0.78,
    min_features: int = 16,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """简化版 Qlib DoubleEnsemble（样本重加权 + 迭代特征筛选，基于 LightGBM）。

    相比原始 MSE 树模型：
      - 第 1 轮使用全部特征和 AFML 基础权重训练；
      - 后续轮次对训练残差排序做**温和 Huber 阻尼重加权**（降权极端插针噪声、提权常规难样本），
        并依据本轮增益重要性剔除尾部弱特征，迫使多轮子模型互补降噪。
    """
    import lightgbm as lgb

    n_tr, n_feat = X_tr.shape
    base_w = (
        np.ones(n_tr, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).copy()
    )
    cur_w = base_w.copy()
    active_cols = np.arange(n_feat, dtype=np.int64)
    round_preds: list[np.ndarray] = []
    round_meta: list[dict[str, Any]] = []
    cum_tr_pred = np.zeros(n_tr, dtype=np.float64)

    for r in range(max(1, int(n_rounds))):
        model = lgb.LGBMRegressor(
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=23,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_samples=60,
            reg_alpha=1.5,
            reg_lambda=3.0,
            n_jobs=-1,
            random_state=random_state + r * 17,
            verbose=-1,
        )
        model.fit(X_tr[:, active_cols], y_tr, sample_weight=cur_w)
        p_te = model.predict(X_te[:, active_cols])
        p_tr = model.predict(X_tr[:, active_cols])
        round_preds.append(p_te)

        cum_tr_pred = (cum_tr_pred * r + p_tr) / float(r + 1)
        round_meta.append({"round": r + 1, "n_features": int(len(active_cols))})

        if r < n_rounds - 1:
            # 温和样本重加权：中等误差样本权重大，极端噪声离群点（top 10% 残差）封顶防过拟合
            abs_err = np.abs(y_tr - cum_tr_pred)
            p50 = float(np.median(abs_err)) or 1e-4
            p90 = float(np.quantile(abs_err, 0.90)) or (p50 * 2.0)
            ratio = np.clip(abs_err / p50, 0.5, 2.0)
            outlier_damp = np.where(abs_err > p90, 0.55, 1.0)
            # 按 Qlib SR 思路把样本权重温和向难度倾斜
            reweight = 0.6 + 0.4 * ratio
            cur_w = base_w * reweight * outlier_damp
            mw = float(cur_w.mean())
            if mw > 0:
                cur_w = cur_w / mw

            # 迭代特征筛选：按 gain 重要性剔除尾部弱特征，保留至少 min_features
            imp = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
            target_k = max(min(min_features, len(active_cols)), int(round(len(active_cols) * keep_ratio)))
            if target_k < len(active_cols):
                top_local = np.argsort(imp)[-target_k:]
                active_cols = np.sort(active_cols[top_local])

    return np.mean(round_preds, axis=0), {"rounds": round_meta, "final_features": int(len(active_cols))}


class DissimilarityIndexGate:
    """FreqAI 风格 Dissimilarity Index (DI) 分布外异常门控。

    严格仅在训练集上拟合中位数填补值、标准化尺度（IQR/MAD 抗离群）和中心距离基准；
    预测样本的 `DI = distance_to_train_center / mean_train_distance`：
      - `DI <= 1.0`：处于训练集常见分布内；
      - `DI > threshold`（例如 `> 1.8` 或训练集 `P97`）：标记为极端未见行情（OOD），触发观望保护。
    """

    def __init__(self, threshold_quantile: float = 0.97, max_ratio_cap: float = 2.6) -> None:
        self.threshold_quantile = float(np.clip(threshold_quantile, 0.80, 0.999))
        self.max_ratio_cap = float(max_ratio_cap)
        self.medians_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None
        self.center_: np.ndarray | None = None
        self.mean_dist_: float = 1.0
        self.threshold_di_: float = 2.0
        self.valid_cols_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "DissimilarityIndexGate":
        X = np.asarray(X_train, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 10:
            raise ValueError("DissimilarityIndexGate 需要至少 10 行二维特征矩阵")

        # 仅使用覆盖率 >= 20% 且方差非零的列（自动跳过历史全空价差列）
        fin_ratio = np.isfinite(X).mean(axis=0)
        keep = fin_ratio >= 0.20
        if not keep.any():
            keep = np.ones(X.shape[1], dtype=bool)
        self.valid_cols_ = np.where(keep)[0]
        Xv = X[:, self.valid_cols_]

        med = np.nanmedian(Xv, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X_imp = np.where(np.isfinite(Xv), Xv, med)

        q75 = np.percentile(X_imp, 75, axis=0)
        q25 = np.percentile(X_imp, 25, axis=0)
        iqr_scale = (q75 - q25) / 1.3489795
        std_scale = np.std(X_imp, axis=0)
        scale = np.where(iqr_scale > 1e-6, iqr_scale, std_scale)
        scale = np.where(scale > 1e-6, scale, 1.0)

        Z = np.clip((X_imp - med) / scale, -6.0, 6.0)
        center = Z.mean(axis=0)
        dists = np.sqrt(np.mean((Z - center) ** 2, axis=1))
        mean_d = float(np.mean(dists)) or 1.0
        di_train = dists / mean_d
        q_thresh = float(np.quantile(di_train, self.threshold_quantile))

        self.medians_ = med
        self.scales_ = scale
        self.center_ = center
        self.mean_dist_ = mean_d
        self.threshold_di_ = float(min(max(q_thresh, 1.25), self.max_ratio_cap))
        return self

    def score(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 `(di_values, allow_mask)`，`allow_mask=True` 表示分布正常可参与决策。"""
        if self.valid_cols_ is None or self.medians_ is None or self.scales_ is None or self.center_ is None:
            raise RuntimeError("DissimilarityIndexGate 尚未拟合")
        Xv = np.asarray(X, dtype=np.float64)[:, self.valid_cols_]
        X_imp = np.where(np.isfinite(Xv), Xv, self.medians_)
        Z = np.clip((X_imp - self.medians_) / self.scales_, -6.0, 6.0)
        dists = np.sqrt(np.mean((Z - self.center_) ** 2, axis=1))
        di = dists / self.mean_dist_
        return di, (di <= self.threshold_di_)

    def summary(self) -> dict[str, Any]:
        return {
            "n_active_features": int(len(self.valid_cols_)) if self.valid_cols_ is not None else 0,
            "threshold_quantile": self.threshold_quantile,
            "threshold_di": round(self.threshold_di_, 4),
            "mean_train_dist": round(self.mean_dist_, 4),
        }
