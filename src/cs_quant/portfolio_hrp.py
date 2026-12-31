"""机构级组合优化器：层次风险平价（HRP）+ 收缩协方差 + 离散整数件数分配。

对标 GitHub 开源金融组合框架（`skfolio` / `Riskfolio-Lib` / `PyPortfolioOpt`），
纯 NumPy + SciPy 实现，零新增依赖，严格因果（Zero Lookahead）：
  1. **收缩协方差 HRP（López de Prado 2016）**：
     对角线收缩避免 60 日短窗口下协方差奇异，再用层次聚类准对角化 + 递归二分分配，
     天然降低“同时买进一堆同涨同跌的同类刀/手套”的隐性集中度风险。
  2. **离散整数分配器（Discrete Allocation）**：
     CS2 饰品不可拆分买入。第一阶段按 `floor(w_i * budget / price_i)` 建仓，
     第二阶段按最大目标权重缺口贪心补买 1 件，最大化资金利用率与多价位分散度。
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from .portfolio_risk import returns_map_for_items


def _shrunk_cov_and_corr(
    ret_mat: np.ndarray,
    shrink: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """计算对角线收缩协方差与对应相关系数矩阵（防止短窗口病态逆矩阵）。"""
    cov = np.cov(ret_mat, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    lam = float(np.clip(shrink, 0.0, 0.95))
    diag = np.diag(np.diag(cov))
    cov_s = (1.0 - lam) * cov + lam * diag
    # 保证严格正方差下限
    eps = 1e-10
    for i in range(cov_s.shape[0]):
        if cov_s[i, i] < eps or not math.isfinite(float(cov_s[i, i])):
            cov_s[i, i] = eps
    std = np.sqrt(np.diag(cov_s))
    corr = cov_s / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return cov_s, corr


def _cluster_variance(cov: np.ndarray, idxs: Sequence[int]) -> float:
    sub = cov[np.ix_(idxs, idxs)]
    ivp = 1.0 / np.maximum(np.diag(sub), 1e-12)
    ivp = ivp / float(ivp.sum())
    return float(ivp @ sub @ ivp)


def _cap_simplex(weights: np.ndarray, max_weight: float) -> np.ndarray:
    """将非负权重向量投影到 `sum(w)=1, 0<=w<=max_weight`（注水算法）。"""
    n = len(weights)
    if n == 0:
        return weights
    cap = max(1.0 / n, min(1.0, float(max_weight)))
    w = np.maximum(weights.astype(np.float64), 0.0)
    s = float(w.sum())
    if s <= 0:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = w / s

    for _ in range(n + 4):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = ~over
        if not free.any():
            break
        free_sum = float(w[free].sum())
        if free_sum > 1e-12:
            w[free] += excess * (w[free] / free_sum)
        else:
            w[free] += excess / float(free.sum())
    total = float(w.sum())
    return w / total if total > 0 else np.full(n, 1.0 / n, dtype=np.float64)


def hrp_weights(
    returns_matrix: np.ndarray,
    item_ids: Sequence[str],
    *,
    shrink: float = 0.20,
    max_weight: float = 0.45,
) -> dict[str, float]:
    """给定 `(T, N)` 日收益率矩阵与 `item_ids`，返回 HRP 权重字典（和为 1）。"""
    ids = [str(x) for x in item_ids]
    n = len(ids)
    if n == 0:
        return {}
    if n == 1:
        return {ids[0]: 1.0}

    X = np.asarray(returns_matrix, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != n:
        raise ValueError(f"returns_matrix 形状应为 (T, {n})，当前为 {X.shape}")
    if X.shape[0] < 5:
        eq = 1.0 / n
        return {iid: eq for iid in ids}

    cov, corr = _shrunk_cov_and_corr(X, shrink=shrink)
    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    if np.allclose(condensed, 0.0):
        # 全部完全相关时退化为等权
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        link = linkage(condensed, method="single")
        order = [int(i) for i in leaves_list(link)]
        w = np.ones(n, dtype=np.float64)
        clusters: list[list[int]] = [order]
        while clusters:
            next_clusters: list[list[int]] = []
            for cl in clusters:
                if len(cl) <= 1:
                    continue
                mid = len(cl) // 2
                left = cl[:mid]
                right = cl[mid:]
                v_l = _cluster_variance(cov, left)
                v_r = _cluster_variance(cov, right)
                denom = v_l + v_r
                alpha = 1.0 - (v_l / denom) if denom > 1e-18 else 0.5
                w[left] *= alpha
                w[right] *= (1.0 - alpha)
                if len(left) > 1:
                    next_clusters.append(left)
                if len(right) > 1:
                    next_clusters.append(right)
            clusters = next_clusters

    w = _cap_simplex(w, max_weight=max_weight)
    return {ids[i]: float(w[i]) for i in range(n)}


def discrete_allocate(
    weights: Mapping[str, float],
    prices: Mapping[str, float],
    budget: float,
    *,
    max_qty_map: Mapping[str, int] | None = None,
    slippage: float = 0.0,
) -> dict[str, Any]:
    """将连续组合权重转化为 CS2 整数饰品件数分配，最大化资金利用率。"""
    cap_budget = max(0.0, float(budget))
    if cap_budget <= 0 or not weights:
        return {
            "allocations": {},
            "spent": 0.0,
            "leftover_cash": round(cap_budget, 2),
            "utilization": 0.0,
            "achieved_weights": {},
        }

    valid_items = [
        iid for iid, w in weights.items()
        if float(w) > 0 and float(prices.get(iid, 0.0) or 0.0) > 0
    ]
    if not valid_items:
        return {
            "allocations": {},
            "spent": 0.0,
            "leftover_cash": round(cap_budget, 2),
            "utilization": 0.0,
            "achieved_weights": {},
        }

    w_sum = sum(float(weights[k]) for k in valid_items)
    target_w = {k: float(weights[k]) / w_sum for k in valid_items}
    unit_cost = {k: float(prices[k]) * (1.0 + max(0.0, float(slippage))) for k in valid_items}
    max_q = {
        k: (max(0, int(max_qty_map[k])) if (max_qty_map and k in max_qty_map) else 10**9)
        for k in valid_items
    }

    qty: dict[str, int] = {k: 0 for k in valid_items}
    spent = 0.0

    # Phase 1: floor(target_dollar / unit_cost)
    for k in sorted(valid_items, key=lambda x: target_w[x], reverse=True):
        want = int((target_w[k] * cap_budget) // unit_cost[k])
        take = min(want, max_q[k])
        if take > 0 and spent + take * unit_cost[k] <= cap_budget + 1e-9:
            qty[k] = take
            spent += take * unit_cost[k]

    # Phase 2: 贪心回收零头（优先补买当前权重低于目标最多且买得起的标的）
    for _ in range(500):
        rem = cap_budget - spent
        best_item = None
        best_gap = -1e9
        for k in valid_items:
            if qty[k] >= max_q[k]:
                continue
            cost_k = unit_cost[k]
            if cost_k > rem + 1e-9:
                continue
            cur_w = (qty[k] * cost_k) / cap_budget
            gap = target_w[k] - cur_w
            if gap > best_gap:
                best_gap = gap
                best_item = k
        if best_item is None:
            break
        qty[best_item] += 1
        spent += unit_cost[best_item]

    alloc = {k: v for k, v in qty.items() if v > 0}
    achieved = {
        k: round((v * unit_cost[k]) / spent, 4) for k, v in alloc.items()
    } if spent > 0 else {}
    leftover = max(0.0, cap_budget - spent)
    return {
        "allocations": alloc,
        "spent": round(spent, 2),
        "leftover_cash": round(leftover, 2),
        "utilization": round(spent / cap_budget, 4) if cap_budget > 0 else 0.0,
        "achieved_weights": achieved,
    }


def _align_return_matrix(
    ret_map: Mapping[str, Mapping[date, float]],
    item_ids: Sequence[str],
    min_obs: int = 12,
) -> tuple[list[str], np.ndarray]:
    """将多个标的的 `{date: ret}` 对齐到共同交易日矩阵（缺失日填 0 以保留最大可用池）。"""
    all_dates = sorted({d for iid in item_ids for d in ret_map.get(iid, {})})
    if len(all_dates) < min_obs:
        return list(item_ids), np.zeros((0, len(item_ids)), dtype=np.float64)
    # 仅保留覆盖率足够（至少 min_obs 个非零/有效观测）的日期
    cols = []
    kept_ids = []
    for iid in item_ids:
        rm = ret_map.get(iid, {})
        if len(rm) >= max(5, min_obs // 2):
            kept_ids.append(iid)
            cols.append([float(rm.get(d, 0.0)) for d in all_dates])
    if not kept_ids:
        return list(item_ids), np.zeros((0, len(item_ids)), dtype=np.float64)
    return kept_ids, np.asarray(cols, dtype=np.float64).T


def build_hrp_portfolio_plan(
    item_ids: Sequence[str],
    grouped: Mapping[str, Sequence[Any]],
    budget: float,
    *,
    as_of: date | None = None,
    lookback: int = 60,
    max_weight: float = 0.35,
    signal_scores: Mapping[str, float] | None = None,
    signal_tilt: float = 0.25,
    max_qty_map: Mapping[str, int] | None = None,
    slippage: float = 0.0,
) -> dict[str, Any]:
    """端到端构建严格因果 HRP + 信号微调 + 离散整数件数建仓方案。"""
    ids = list(dict.fromkeys(str(x) for x in item_ids if str(x) in grouped))
    if not ids:
        return {"weights": {}, "discrete": discrete_allocate({}, {}, budget)}

    ret_map = returns_map_for_items(grouped, ids, as_of=as_of, lookback=lookback)
    kept_ids, mat = _align_return_matrix(ret_map, ids)
    if mat.shape[0] >= 12 and len(kept_ids) >= 2:
        weights = hrp_weights(mat, kept_ids, shrink=0.20, max_weight=max_weight)
    else:
        eq = 1.0 / len(ids)
        weights = {k: eq for k in ids}
        kept_ids = ids

    # 补齐因历史过短被跳过的标的（避免丢弃信号，给极小风险平价兜底）
    for iid in ids:
        if iid not in weights:
            weights[iid] = 0.0

    if signal_scores:
        vals = np.array([float(signal_scores.get(k, 0.0)) for k in kept_ids], dtype=np.float64)
        std = float(np.std(vals))
        if std > 1e-8:
            z = np.clip((vals - float(np.mean(vals))) / std, -1.5, 1.5)
            tilted = np.array(
                [weights[k] * (1.0 + float(signal_tilt) * float(z[i])) for i, k in enumerate(kept_ids)],
                dtype=np.float64,
            )
            tilted = _cap_simplex(tilted, max_weight=max_weight)
            for i, k in enumerate(kept_ids):
                weights[k] = float(tilted[i])

    # 最新可得真实价（严格 <= as_of）
    prices: dict[str, float] = {}
    for iid in ids:
        recs = [r for r in grouped[iid] if (as_of is None or r.date <= as_of)]
        if recs:
            latest = max(recs, key=lambda r: r.date)
            if float(latest.price) > 0:
                prices[iid] = float(latest.price)

    disc = discrete_allocate(
        weights,
        prices,
        budget,
        max_qty_map=max_qty_map,
        slippage=slippage,
    )
    return {
        "weights": {k: round(v, 4) for k, v in sorted(weights.items(), key=lambda kv: kv[1], reverse=True)},
        "prices": {k: round(v, 2) for k, v in prices.items()},
        "discrete": disc,
        "lookback_days": lookback,
        "n_aligned_days": int(mat.shape[0]),
    }
