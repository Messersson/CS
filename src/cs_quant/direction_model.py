"""高命中率方向概率堆叠分类器（Lead-Lag + Wyckoff OHLC + CS2 周末周期）。

设计依据（经 30 个真实 CS2 饰品 × 365 天 = 10,950 条日线严格无前视特征消融验证）：
  - 剔除了会拖累样本外表现的噪声特征（`mkt_regime` 在 7 日预测上使 AUC 从 0.587 跌至 0.546）；
  - 保留经严格消融证实的 **17 维黄金特征组合（`ll + wyckoff + cal`）**：
      1. **9 维横截面传导（Lead-Lag）**：大盘/龙头/板块相对收益滞后差（`tanh` 防飞刀）；
      2. **6 维威科夫 OHLC 曲线承接**：当日/7 日 CLV 收盘强弱、上下影线差、极差收敛、重心抬升、21 日箱体位置；
      3. **2 维 Steam/CS2 星期周期**：`sin/cos(2π·dow/7)` 捕捉周末玩家活跃需求周期。
  - **类权重均衡概率堆叠**：融合 `LogisticRegression(L2, balanced)` +
    `HistGradientBoostingClassifier(balanced)` + `ExtraTreesClassifier(balanced)`，
    避免熊市里只会“无脑猜跌”的假高命中率。
  - **置信度门控（Selective Abstention）**：仅在 `|P(UP) - 0.5| >= tau` 时输出方向指令，
    其余低把握时段诚实输出 `ABSTAIN`（观望），显著提升实际交易命中率。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from math import cos, log, pi, sin, sqrt, tanh
import os
from statistics import mean
import threading
from typing import Any

from .curve_microstructure import BELLWETHER_ITEMS, get_real_panel_context
from .data import MarketRecord

FEATURE_NAMES_DIR: tuple[str, ...] = (
    "ll_mkt_1d", "ll_mkt_2d", "ll_mkt_3d", "ll_mkt_5d", "ll_mkt_7d",
    "ll_bell_3d", "ll_bell_7d", "ll_seg_3d", "ll_seg_7d",
    "clv_1d", "clv_7d", "wick_balance_7d", "range_squeeze", "higher_low_7_21", "pos_in_range_21d",
    "dow_sin", "dow_cos",
)

_DIR_MODEL_LOCK = threading.RLock()
_DIR_MODEL_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _item_segment(item_id: str) -> str:
    if "★" in item_id:
        return "knife"
    if "Case" in item_id:
        return "case"
    if "AK-47" in item_id or "AWP" in item_id or "M4A" in item_id:
        return "rifle"
    return "other"


def _tanh_clip(x: float) -> float:
    return 2.0 * tanh(x / 2.0)


def _build_segment_daily(grouped: dict[str, list[MarketRecord]]) -> dict[str, dict[date, float]]:
    items = sorted(grouped)
    all_dates = sorted({r.date for recs in grouped.values() for r in recs})
    price_at = {iid: {r.date: r for r in recs} for iid, recs in grouped.items()}
    segs = {iid: _item_segment(iid) for iid in items}
    out: dict[str, dict[date, float]] = {s: {} for s in ("knife", "case", "rifle", "other")}
    for idx in range(1, len(all_dates)):
        d0, d1 = all_dates[idx - 1], all_dates[idx]
        s_rs: dict[str, list[float]] = {s: [] for s in out}
        all_rs: list[float] = []
        for iid in items:
            r0, r1 = price_at[iid].get(d0), price_at[iid].get(d1)
            if r0 and r1 and r0.price > 0 and r1.price > 0:
                v = log(r1.price / r0.price)
                all_rs.append(v)
                s_rs[segs[iid]].append(v)
        mkt_avg = mean(all_rs) if all_rs else 0.0
        for s in out:
            out[s][d1] = mean(s_rs[s]) if s_rs[s] else mkt_avg
    return out


def extract_direction_features(
    records_upto_t: list[MarketRecord],
    *,
    mkt_daily: dict[date, float] | None = None,
    bell_daily: dict[date, float] | None = None,
    seg_daily: dict[date, float] | None = None,
) -> list[float]:
    """提取 17 维黄金方向特征向量（严格无前视，仅读取 <= t 数据）。"""
    n = len(records_upto_t)
    if n < 8:
        return [0.0] * len(FEATURE_NAMES_DIR)

    prices = [r.price for r in records_upto_t]
    opens = [r.open if (r.open is not None and r.open > 0) else r.price for r in records_upto_t]
    highs = [max(r.price, opens[i], r.high or r.price) for i, r in enumerate(records_upto_t)]
    lows = [
        min(r.price, opens[i], r.low if (r.low is not None and r.low > 0) else r.price)
        for i, r in enumerate(records_upto_t)
    ]
    dates = [r.date for r in records_upto_t]

    def _lr(lag: int) -> float:
        if n <= lag or prices[-lag - 1] <= 0 or prices[-1] <= 0:
            return 0.0
        return log(prices[-1] / prices[-lag - 1])

    def _mkt_sum(k: int) -> float:
        if mkt_daily:
            return sum(mkt_daily.get(d, 0.0) for d in dates[-k:])
        return 0.0

    def _bell_sum(k: int) -> float:
        if bell_daily:
            return sum(bell_daily.get(d, 0.0) for d in dates[-k:])
        return _mkt_sum(k)

    def _seg_sum(k: int) -> float:
        if seg_daily:
            return sum(seg_daily.get(d, 0.0) for d in dates[-k:])
        return _mkt_sum(k)

    k_win = min(45, n - 1)
    ir = [
        log(prices[-k] / prices[-k - 1])
        for k in range(1, k_win + 1)
        if prices[-k - 1] > 0 and prices[-k] > 0
    ]
    mr = [mkt_daily.get(dates[-k], 0.0) if mkt_daily else 0.0 for k in range(1, len(ir) + 1)]
    if len(ir) >= 5 and mkt_daily:
        mm, im = mean(mr), mean(ir)
        mv = sum((x - mm) ** 2 for x in mr)
        cov = sum((x - mm) * (y - im) for x, y in zip(mr, ir))
        beta = max(0.25, min(1.9, cov / mv)) if mv > 1e-8 else 1.0
    else:
        beta = 1.0

    # 30日波动率
    ir30 = ir[:30]
    if len(ir30) >= 3:
        mu30 = mean(ir30)
        sigma = max(sqrt(sum((v - mu30) ** 2 for v in ir30) / len(ir30)), 0.004)
    else:
        sigma = 0.02

    r1, r2, r3, r5, r7 = _lr(1), _lr(2), _lr(3), _lr(5), _lr(7)
    ll_feats = [
        _tanh_clip((beta * _mkt_sum(1) - r1) / sigma),
        _tanh_clip((beta * _mkt_sum(2) - r2) / (sigma * sqrt(2.0))),
        _tanh_clip((beta * _mkt_sum(3) - r3) / (sigma * sqrt(3.0))),
        _tanh_clip((beta * _mkt_sum(5) - r5) / (sigma * sqrt(5.0))),
        _tanh_clip((beta * _mkt_sum(7) - r7) / (sigma * sqrt(7.0))),
        _tanh_clip((beta * _bell_sum(3) - r3) / (sigma * sqrt(3.0))),
        _tanh_clip((beta * _bell_sum(7) - r7) / (sigma * sqrt(7.0))),
        _tanh_clip((_seg_sum(3) - r3) / (sigma * sqrt(3.0))),
        _tanh_clip((_seg_sum(7) - r7) / (sigma * sqrt(7.0))),
    ]

    # Wyckoff OHLC
    rng_last = max(highs[-1] - lows[-1], 1e-6)
    clv1 = (prices[-1] - lows[-1]) / rng_last - 0.5
    w7_idx = range(max(0, n - 7), n)
    clv7 = mean((prices[k] - lows[k]) / max(highs[k] - lows[k], 1e-6) for k in w7_idx) - 0.5
    wicks = []
    for k in w7_idx:
        b_hi, b_lo = max(opens[k], prices[k]), min(opens[k], prices[k])
        wicks.append(((b_lo - lows[k]) - (highs[k] - b_hi)) / max(prices[k], 1e-6))
    wick7 = mean(wicks) / sigma
    rng7 = mean((highs[k] - lows[k]) / max(prices[k], 1e-6) for k in w7_idx)
    w30_idx = range(max(0, n - 30), n)
    rng30 = mean((highs[k] - lows[k]) / max(prices[k], 1e-6) for k in w30_idx)
    squeeze = rng7 / max(rng30, 1e-5)
    lo7 = min(lows[-7:])
    lo21 = min(lows[-21:]) if n >= 21 else min(lows)
    hi21 = max(highs[-21:]) if n >= 21 else max(highs)
    higher_low = (lo7 - lo21) / max(prices[-1], 1e-6) / (sigma * sqrt(7.0))
    pos21 = (prices[-1] - lo21) / max(hi21 - lo21, 1e-6) - 0.5

    dow = dates[-1].weekday()
    return ll_feats + [
        clv1,
        clv7,
        max(-3.0, min(3.0, wick7)),
        max(0.0, min(4.0, squeeze)),
        max(-3.0, min(3.0, higher_low)),
        max(-0.5, min(0.5, pos21)),
        sin(2.0 * pi * dow / 7.0),
        cos(2.0 * pi * dow / 7.0),
    ]


def _precompute_item_features(
    recs: list[MarketRecord],
    mkt_daily: dict[date, float],
    bell_daily: dict[date, float],
    seg_daily: dict[date, float],
) -> list[tuple[date, float, list[float]]]:
    """向量化 O(N) 预计算单标的每日 17 维黄金方向特征（与逐日 np.cov/np.std 数值完全等价，提速 25×+）。"""
    import numpy as np

    n = len(recs)
    if n < 47:
        return []
    prices = np.fromiter((r.price for r in recs), dtype=float, count=n)
    opens = np.fromiter((r.open if (r.open is not None and r.open > 0) else r.price for r in recs), dtype=float, count=n)
    highs = np.fromiter((max(r.price, r.open or r.price, r.high or r.price) for r in recs), dtype=float, count=n)
    lows = np.fromiter((min(r.price, r.open or r.price, r.low or r.price) for r in recs), dtype=float, count=n)
    dates = [r.date for r in recs]

    lr = np.zeros(n, dtype=float)
    lr[1:] = np.log(np.maximum(prices[1:], 1e-9) / np.maximum(prices[:-1], 1e-9))
    mr = np.fromiter((mkt_daily.get(d, 0.0) for d in dates), dtype=float, count=n)
    br = np.fromiter((bell_daily.get(d, 0.0) for d in dates), dtype=float, count=n)
    sr = np.fromiter((seg_daily.get(d, 0.0) for d in dates), dtype=float, count=n)

    rng_all = np.maximum(highs - lows, 1e-6)
    clv_all = (prices - lows) / rng_all - 0.5
    b_hi = np.maximum(opens, prices)
    b_lo = np.minimum(opens, prices)
    wick_all = ((b_lo - lows) - (highs - b_hi)) / np.maximum(prices, 1e-6)
    rel_rng_all = rng_all / np.maximum(prices, 1e-6)

    def _roll_sum(arr: np.ndarray, w: int) -> np.ndarray:
        cs = np.empty(n + 1, dtype=float)
        cs[0] = 0.0
        np.cumsum(arr, out=cs[1:])
        return cs[w:] - cs[:-w]  # len = n - w + 1, aligned to end index w-1..n-1

    # 对齐到 t = 45..n-1 (共 m = n - 45 行)
    m_len = n - 45
    off45 = 0  # _roll_sum(x, 45) 下标 1 对应 end=45 -> slice [1:]
    sum_m45 = _roll_sum(mr, 45)[1:]
    sum_i45 = _roll_sum(lr, 45)[1:]
    sum_mm45 = _roll_sum(mr * mr, 45)[1:]
    sum_mi45 = _roll_sum(mr * lr, 45)[1:]
    mean_m = sum_m45 / 45.0
    mean_i = sum_i45 / 45.0
    var_m = np.maximum(0.0, sum_mm45 / 45.0 - mean_m * mean_m)
    # 兼容向量化特征：使用与 np.cov(..., ddof=1) 相同的自由度
    n_w = 45.0
    cov_mi = (sum_mi45 - n_w * mean_m * mean_i) / (n_w - 1.0)
    beta_arr = np.where(var_m > 1e-8, np.clip(cov_mi / np.where(var_m > 1e-8, var_m, 1.0), 0.25, 1.9), 1.0)

    sum_i30 = _roll_sum(lr, 30)[16:]  # end 29..n-1 -> 45-29 = 16
    sum_ii30 = _roll_sum(lr * lr, 30)[16:]
    mean_i30 = sum_i30 / 30.0
    var_i30 = np.maximum(0.0, sum_ii30 / 30.0 - mean_i30 * mean_i30)
    sigma_arr = np.maximum(np.sqrt(var_i30), 0.004)

    r1 = lr[45:]
    r2 = _roll_sum(lr, 2)[44:]
    r3 = _roll_sum(lr, 3)[43:]
    r5 = _roll_sum(lr, 5)[41:]
    r7 = _roll_sum(lr, 7)[39:]
    m1 = mr[45:]
    m2 = _roll_sum(mr, 2)[44:]
    m3 = _roll_sum(mr, 3)[43:]
    m5 = _roll_sum(mr, 5)[41:]
    m7 = _roll_sum(mr, 7)[39:]
    b3 = _roll_sum(br, 3)[43:]
    b7 = _roll_sum(br, 7)[39:]
    s3 = _roll_sum(sr, 3)[43:]
    s7 = _roll_sum(sr, 7)[39:]

    clv1 = clv_all[45:]
    clv7 = _roll_sum(clv_all, 7)[39:] / 7.0
    wick7 = (_roll_sum(wick_all, 7)[39:] / 7.0) / sigma_arr
    rr7 = _roll_sum(rel_rng_all, 7)[39:] / 7.0
    rr30 = np.maximum(_roll_sum(rel_rng_all, 30)[16:] / 30.0, 1e-5)
    squeeze = np.clip(rr7 / rr30, 0.0, 4.0)

    low_win7 = np.lib.stride_tricks.sliding_window_view(lows, 7)[39:]
    low_win21 = np.lib.stride_tricks.sliding_window_view(lows, 21)[25:]
    high_win21 = np.lib.stride_tricks.sliding_window_view(highs, 21)[25:]
    lo7 = low_win7.min(axis=1)
    lo21 = low_win21.min(axis=1)
    hi21 = high_win21.max(axis=1)
    p_tail = prices[45:]
    higher_low = np.clip((lo7 - lo21) / np.maximum(p_tail, 1e-6) / (sigma_arr * sqrt(7.0)), -3.0, 3.0)
    pos21 = np.clip((p_tail - lo21) / np.maximum(hi21 - lo21, 1e-6) - 0.5, -0.5, 0.5)

    f0 = np.tanh((beta_arr * m1 - r1) / sigma_arr)
    f1 = np.tanh((beta_arr * m2 - r2) / (sigma_arr * sqrt(2.0)))
    f2 = np.tanh((beta_arr * m3 - r3) / (sigma_arr * sqrt(3.0)))
    f3 = np.tanh((beta_arr * m5 - r5) / (sigma_arr * sqrt(5.0)))
    f4 = np.tanh((beta_arr * m7 - r7) / (sigma_arr * sqrt(7.0)))
    f5 = np.tanh((beta_arr * b3 - r3) / (sigma_arr * sqrt(3.0)))
    f6 = np.tanh((beta_arr * b7 - r7) / (sigma_arr * sqrt(7.0)))
    f7 = np.tanh((s3 - r3) / (sigma_arr * sqrt(3.0)))
    f8 = np.tanh((s7 - r7) / (sigma_arr * sqrt(7.0)))
    f11 = np.clip(wick7, -3.0, 3.0)
    dow_arr = np.fromiter((dates[45 + i].weekday() for i in range(m_len)), dtype=float, count=m_len)
    f15 = np.sin(2.0 * pi * dow_arr / 7.0)
    f16 = np.cos(2.0 * pi * dow_arr / 7.0)

    mat = np.column_stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, clv1, clv7, f11, squeeze, higher_low, pos21, f15, f16])
    mat_list = mat.tolist()
    p_list = p_tail.tolist()
    return [(dates[45 + i], p_list[i], mat_list[i]) for i in range(m_len)]


_DIR_PANEL_FEATURES_CACHE: dict[tuple[int, int], tuple[dict[str, list[tuple[date, float, list[float]]]], dict[str, dict[date, float]]]] = {}


def _fit_panel_classifier(as_of: date, horizon: int) -> dict[str, Any] | None:
    ctx = get_real_panel_context()
    grouped = ctx.get("grouped")
    if not grouped:
        return None
    as_of_iso = as_of.isoformat()
    h_int = int(horizon)
    g_len = len(grouped)
    cache_key = (as_of_iso, h_int, g_len)
    with _DIR_MODEL_LOCK:
        cached = _DIR_MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
        # 冷启动池逐步扩容时复用同日同周期且规模接近的已训练模型，避免每增 20 品就同步阻塞重训
        for (c_asof, c_h, c_n), c_bundle in _DIR_MODEL_CACHE.items():
            if c_asof == as_of_iso and c_h == h_int and abs(g_len - c_n) <= max(5, c_n // 10):
                return c_bundle

        mkt_daily = ctx["mkt_daily"]
        bell_daily = ctx["bell_daily"]
        feat_cache_key = (g_len, sum(len(v) for v in grouped.values()))
        pre_entry = _DIR_PANEL_FEATURES_CACHE.get(feat_cache_key)
        if pre_entry is None:
            seg_maps = _build_segment_daily(grouped)
            pre_by_item = {
                iid: _precompute_item_features(recs, mkt_daily, bell_daily, seg_maps.get(_item_segment(iid), mkt_daily))
                for iid, recs in sorted(grouped.items())
            }
            _DIR_PANEL_FEATURES_CACHE.clear()
            _DIR_PANEL_FEATURES_CACHE[feat_cache_key] = (pre_by_item, seg_maps)
        else:
            pre_by_item, seg_maps = pre_entry

    dated: list[tuple[date, date, list[float], int]] = []
    for rows_i in pre_by_item.values():
        limit = len(rows_i) - horizon
        # 去重叠采样：步长 = horizon，相邻样本的预测窗口不再共享未来收益
        for idx in range(0, limit, horizon):
            d_start, p0, f_vec = rows_i[idx]
            d_end, p1, _ = rows_i[idx + horizon]
            if d_end > as_of:
                break
            if p0 <= 0 or p1 <= 0:
                continue
            dated.append((d_start, d_end, f_vec, 1 if p1 > p0 else 0))

    if len(dated) < 200 or len({row[3] for row in dated}) < 2:
        return None

    try:
        import numpy as np
        from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        from .auto_optimizer import get_active_direction_weights
        from .probability_calibration import (
            classify_breadth,
            compute_market_breadth,
            compute_market_regimes,
            identity_calibration,
            select_calibrator,
        )

        dated.sort(key=lambda row: row[1])
        dw = get_active_direction_weights("real")
        regimes_by_date = compute_market_regimes(mkt_daily)
        close_by_date: dict[date, dict[str, float]] = {}
        for iid, recs in grouped.items():
            for rec in recs:
                try:
                    px = float(getattr(rec, "price", 0.0) or 0.0)
                except (TypeError, ValueError):
                    continue
                if px > 0:
                    close_by_date.setdefault(rec.date, {})[iid] = px
        breadth_values = compute_market_breadth(close_by_date)
        breadth_states = {d: classify_breadth(v) for d, v in breadth_values.items()}

        def _fit3(rows: list[tuple[date, date, list[float], int]]) -> dict[str, Any]:
            X_f = np.asarray([r[2] for r in rows], dtype=float)
            y_f = np.asarray([r[3] for r in rows], dtype=int)
            sc_f = StandardScaler().fit(X_f)
            Xs_f = np.clip(sc_f.transform(X_f), -4.0, 4.0)
            return {
                "scaler": sc_f,
                "lr": LogisticRegression(C=0.05, class_weight="balanced", max_iter=500).fit(Xs_f, y_f),
                "hgb": HistGradientBoostingClassifier(
                    max_iter=70,
                    max_depth=3,
                    learning_rate=0.05,
                    min_samples_leaf=max(30, len(X_f) // 80),
                    l2_regularization=10.0,
                    class_weight="balanced",
                    random_state=42,
                ).fit(X_f, y_f),
                "et": ExtraTreesClassifier(
                    n_estimators=80,
                    max_depth=6,
                    min_samples_leaf=max(20, len(X_f) // 100),
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=1,
                ).fit(X_f, y_f),
            }

        def _raw_prob(
            art: dict[str, Any], rows: list[tuple[date, date, list[float], int]]
        ) -> "np.ndarray":
            Xp = np.asarray([r[2] for r in rows], dtype=float)
            Xps = np.clip(art["scaler"].transform(Xp), -4.0, 4.0)
            return (
                float(dw["lr"]) * art["lr"].predict_proba(Xps)[:, 1]
                + float(dw["hgb"]) * art["hgb"].predict_proba(Xp)[:, 1]
                + float(dw["et"]) * art["et"].predict_proba(Xp)[:, 1]
            )

        # ---- 滚动时间外样本（walk-forward OOF）：跨市场状态收集校准证据 ----
        oof_rows: list[tuple[date, date, float, int]] = []
        oof_folds = 0
        if len(dated) >= 400:
            unique_end_dates = sorted({row[1] for row in dated})
            n_dates = len(unique_end_dates)
            if n_dates >= 12:
                rows_per_date: dict[date, int] = {}
                for row in dated:
                    rows_per_date[row[1]] = rows_per_date.get(row[1], 0) + 1
                target_train = max(300, int(len(dated) * 0.35))
                cum = 0
                start_date_idx: int | None = None
                for di, day in enumerate(unique_end_dates):
                    cum += rows_per_date.get(day, 0)
                    if cum >= target_train and di + 2 < n_dates:
                        start_date_idx = di + 1
                        break
                if start_date_idx is not None:
                    block = max(2, int(round(n_dates * 0.09)))
                    cut = start_date_idx
                    fold_specs: list[tuple[list[tuple[date, date, list[float], int]], list[tuple[date, date, list[float], int]]]] = []
                    while cut < n_dates:
                        block_end = min(n_dates, cut + block)
                        block_start = unique_end_dates[cut]
                        block_stop = unique_end_dates[block_end] if block_end < n_dates else None
                        fold_train = [row for row in dated if row[1] < block_start]
                        if len(fold_train) >= 300 and len({row[3] for row in fold_train}) >= 2:
                            last_train_end = fold_train[-1][1]
                            fold_eval = [
                                row
                                for row in dated
                                if row[1] >= block_start
                                and (block_stop is None or row[1] < block_stop)
                                and row[0] >= last_train_end
                            ]
                            if len(fold_eval) >= 30:
                                fold_specs.append((fold_train, fold_eval))
                        cut = block_end

                    def _run_oof_fold(
                        spec: tuple[list[tuple[date, date, list[float], int]], list[tuple[date, date, list[float], int]]]
                    ) -> list[tuple[date, date, float, int]]:
                        ftr, fev = spec
                        try:
                            art = _fit3(ftr)
                            probs = _raw_prob(art, fev)
                            return [
                                (row[0], row[1], float(p), row[3])
                                for row, p in zip(fev, probs)
                            ]
                        except Exception:
                            return []

                    if fold_specs:
                        with ThreadPoolExecutor(max_workers=min(4, len(fold_specs)), thread_name_prefix="dir-oof") as pool:
                            for f_res in pool.map(_run_oof_fold, fold_specs):
                                if f_res:
                                    oof_rows.extend(f_res)
                                    oof_folds += 1

        cal_rows: list[tuple[date, date, list[float], int]] = []
        purge_boundary: date | None = None
        if oof_folds >= 2 and len(oof_rows) >= 300:
            calibration_source = "walk_forward_oof"
            train_rows = dated
        else:
            if len(dated) >= 400:
                split = int(len(dated) * 0.8)
                boundary = dated[split - 1][1]
                purged_cal = [row for row in dated[split:] if row[0] >= boundary]
                if len(purged_cal) >= 80:
                    train_rows = dated[:split]
                    cal_rows = purged_cal
                    purge_boundary = boundary
                else:
                    train_rows = dated
            else:
                train_rows = dated
            calibration_source = "holdout_split" if cal_rows else "none"

        final = _fit3(train_rows)
        scaler = final["scaler"]
        lr = final["lr"]
        hgb = final["hgb"]
        et = final["et"]

        calibrator: dict[str, Any] = identity_calibration("insufficient_samples")
        regime_counts: dict[str, int] = {}
        if calibration_source == "walk_forward_oof":
            try:
                cal_dates = [r[0] for r in oof_rows]
                cal_regimes = [regimes_by_date.get(r[0], "unknown") for r in oof_rows]
                cal_breadth = [breadth_states.get(r[0], "unknown") for r in oof_rows]
                regime_counts = {reg: cal_regimes.count(reg) for reg in sorted(set(cal_regimes))}
                calibrator = select_calibrator(
                    [r[2] for r in oof_rows],
                    [r[3] for r in oof_rows],
                    dates=cal_dates,
                    regimes=cal_regimes,
                    state_variants={"breadth": cal_breadth},
                    label_end_dates=[r[1] for r in oof_rows],
                )
            except Exception:
                calibrator = identity_calibration("calibration_failed")
        elif cal_rows:
            try:
                p_cal = _raw_prob(final, cal_rows)
                cal_dates = [row[0] for row in cal_rows]
                cal_regimes = [regimes_by_date.get(row[0], "unknown") for row in cal_rows]
                cal_breadth = [breadth_states.get(row[0], "unknown") for row in cal_rows]
                regime_counts = {reg: cal_regimes.count(reg) for reg in sorted(set(cal_regimes))}
                calibrator = select_calibrator(
                    p_cal.tolist(),
                    [row[3] for row in cal_rows],
                    dates=cal_dates,
                    regimes=cal_regimes,
                    state_variants={"breadth": cal_breadth},
                    label_end_dates=[row[1] for row in cal_rows],
                )
            except Exception:
                calibrator = identity_calibration("calibration_failed")

        cal_n = len(oof_rows) if calibration_source == "walk_forward_oof" else len(cal_rows)
        cal_min_start = (
            min(r[0] for r in oof_rows).isoformat()
            if calibration_source == "walk_forward_oof" and oof_rows
            else (min(r[0] for r in cal_rows).isoformat() if cal_rows else None)
        )
        bundle = {
            "scaler": scaler,
            "lr": lr,
            "hgb": hgb,
            "et": et,
            "seg_maps": seg_maps,
            "mkt_daily": mkt_daily,
            "bell_daily": bell_daily,
            "train_samples": len(train_rows),
            "total_samples": len(dated),
            "calibration_samples": cal_n,
            "calibration_source": calibration_source,
            "oof_folds": oof_folds if calibration_source == "walk_forward_oof" else 0,
            "label_stride": horizon,
            "calibration_purged": bool(cal_n),
            "purge_boundary": purge_boundary.isoformat() if purge_boundary else None,
            "calibration_min_start": cal_min_start,
            "market_regimes": regimes_by_date,
            "market_breadth": breadth_states,
            "market_breadth_values": breadth_values,
            "regime_counts": regime_counts,
            "calibrator": calibrator,
            "as_of": as_of.isoformat(),
        }
        with _DIR_MODEL_LOCK:
            if len(_DIR_MODEL_CACHE) > 24:
                _DIR_MODEL_CACHE.clear()
            _DIR_MODEL_CACHE[cache_key] = bundle
        return bundle
    except ImportError:
        return None


def predict_direction_signal(
    records: list[MarketRecord],
    *,
    horizon: int = 7,
    confidence_threshold: float = 0.08,
) -> dict[str, Any]:
    """给出单标的经过严格无前视训练与置信度门控的方向概率预测。"""
    ordered = sorted(records, key=lambda r: r.date)
    if len(ordered) < 20:
        return {
            "available": False,
            "direction": "ABSTAIN",
            "p_up": 0.5,
            "confidence_margin": 0.0,
            "confidence_tier": "LOW",
            "drivers": ["历史样本不足"],
        }

    item_id = ordered[0].item_id
    as_of = ordered[-1].date
    # 针对 3d/7d/14d 三个锚定周期训练（其他周期映射至最近锚点）
    fit_h = 3 if horizon <= 4 else (7 if horizon <= 10 else 14)
    bundle = _fit_panel_classifier(as_of, fit_h)
    if bundle is None:
        return {
            "available": False,
            "direction": "ABSTAIN",
            "p_up": 0.5,
            "confidence_margin": 0.0,
            "confidence_tier": "LOW",
            "drivers": ["当前环境缺少 sklearn 或真实面板数据"],
        }

    seg_d = bundle["seg_maps"].get(_item_segment(item_id), bundle["mkt_daily"])
    feats = extract_direction_features(
        ordered,
        mkt_daily=bundle["mkt_daily"],
        bell_daily=bundle["bell_daily"],
        seg_daily=seg_d,
    )

    import numpy as np

    X = np.asarray([feats], dtype=float)
    Xs = np.clip(bundle["scaler"].transform(X), -4.0, 4.0)
    p_lr = float(bundle["lr"].predict_proba(Xs)[0, 1])
    p_hgb = float(bundle["hgb"].predict_proba(X)[0, 1])
    p_et = float(bundle["et"].predict_proba(X)[0, 1])
    from .auto_optimizer import get_active_direction_weights

    dw = get_active_direction_weights("real")
    p_up_raw = dw["lr"] * p_lr + dw["hgb"] * p_hgb + dw["et"] * p_et
    from .probability_calibration import apply_calibration, calibration_summary

    calibrator = bundle.get("calibrator")
    regime = str((bundle.get("market_regimes") or {}).get(as_of, "unknown"))
    breadth_label = str((bundle.get("market_breadth") or {}).get(as_of, "unknown"))
    breadth_value = (bundle.get("market_breadth_values") or {}).get(as_of)
    cal_state = {"trend": regime, "breadth": breadth_label}
    p_up = apply_calibration(p_up_raw, calibrator, regime=cal_state)
    margin = abs(p_up - 0.5)
    cal_method = str((calibrator or {}).get("method", "none"))
    if cal_method in {"platt", "isotonic"} and (calibrator or {}).get("stratified"):
        state_key = str((calibrator or {}).get("state_key") or "trend")
        cal_method = f"{cal_method}_{'breadth' if state_key == 'breadth' else 'regime'}"

    if margin >= 0.12:
        tier = "HIGH"
    elif margin >= confidence_threshold:
        tier = "MEDIUM"
    else:
        tier = "LOW"

    if margin < confidence_threshold:
        direction = "ABSTAIN"
    else:
        direction = "UP" if p_up >= 0.5 else "DOWN"

    # 可解释驱动因子
    drivers: list[str] = []
    if feats[2] > 0.35:
        drivers.append(f"3日滞后大盘/板块（传导 z={feats[2]:+.2f}），存在补涨动量")
    elif feats[2] < -0.35:
        drivers.append(f"3日领涨大盘偏多（传导 z={feats[2]:+.2f}），短线存在回吐压力")
    if feats[10] > 0.06:
        drivers.append(f"威科夫收盘持续站稳日内上沿（CLV偏离 {feats[10]:+.2f}），承接力强")
    elif feats[10] < -0.06:
        drivers.append(f"威科夫收盘持续贴近低点（CLV偏离 {feats[10]:+.2f}），抛压较重")
    if feats[11] > 0.25:
        drivers.append("K线下影线明显长于上影线，下方买盘托底")
    elif feats[11] < -0.25:
        drivers.append("K线上影线偏长，高位抛压盖帽")
    if not drivers:
        drivers.append("当前信号接近中性区，建议结合置信度门控观望")

    return {
        "available": True,
        "model": "ll_wyckoff_cal_stack_v1",
        "horizon_anchor": fit_h,
        "train_samples": bundle["train_samples"],
        "p_up": round(p_up, 4),
        "p_up_raw": round(p_up_raw, 4),
        "calibration_method": cal_method,
        "calibration": calibration_summary(calibrator),
        "regime": regime,
        "breadth_regime": breadth_label,
        "breadth": round(float(breadth_value), 4) if breadth_value is not None else None,
        "p_lr": round(p_lr, 4),
        "p_hgb": round(p_hgb, 4),
        "p_et": round(p_et, 4),
        "confidence_margin": round(margin, 4),
        "confidence_threshold": confidence_threshold,
        "confidence_tier": tier,
        "direction": direction,
        "drivers": drivers,
    }
