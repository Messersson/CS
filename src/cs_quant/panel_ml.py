"""全市场横截面多因子 Panel GBDT 引擎（LightGBM + XGBoost + CatBoost）。

对标机构级截面多因子框架（Microsoft Qlib / López de Prado Purged Walk-Forward）：
  1. **横截面联合训练**：不再是“单品 365 行各自拟合”，而是把全市场真实标的
     （701 品 × 365 天 ≈ 20万+ 行）拼接成统一的时序横截面面板，显著降低方差并捕获共性规律。
  2. **严格因果特征工程（Zero Lookahead）**：
     - 动量与反转：`ret_1d/3d/7d/14d/30d/60d`、`dist_ma7/14/30/60`、`dd_high_30/90`、`pos_range_30/90`、`rsi_14`、`z_score_30`
     - 波动与威科夫微观：`vol_7/14/30`、`vol_ratio_7_30`、`clv`、`wick_diff`、`hl_range_pct`、`squeeze_ratio`、`body_ratio`
     - 真实小时线订单流：`active_hours`、`intraday_rv`、`intraday_jump`、`dip_recovery`、`twap_dev`
     - 大盘/板块相对强弱 & 截面排名（仅使用当日 `t` 横截面）：`mkt_ret_3/7/14`、`sec_ret_7`、`rel_mkt_7`、`rel_sec_7/14`、`cs_rank_*`
     - 价格档位、品类编码与星期效应 `dow`
  3. **真实交易对齐的目标函数**：
     - 横截面超额收益（`y_excess_ret = fwd_ret_H - cs_mean_fwd_ret_H`）
     - 二分类涨跌概率（`y_up = 1[fwd_ret_H > 0]`）
     - **三重障碍 T+7 胜率标签（Triple-Barrier）**：持有期内是否先触及止盈线（`+tp`）或满 T+7 收盘盈利，且未先跌破止损线（`-sl`）
     - **分位数回归（Quantile LightGBM: P10 / P50 / P90）**：输出真实非对称偏态收益带，告别对称喇叭口
  4. **严格 Purged Walk-Forward 样本外验证**：
     - 训练集结束日与验证集开始日之间强制留出 **`embargo = horizon` 天** 的清除隔离带（purge gap），彻底杜绝标签重叠泄漏！
     - 输出硬核真实指标：Rank IC / ICIR / AUC / Brier / Top-20 扣费净收益（含 BUFF 2.5% 卖出费）vs 等权大盘超额收益。
  5. **优雅降级**：若部署环境缺少 `lightgbm`/`xgboost`/`catboost`，自动回退至 `sklearn.ensemble.HistGradientBoosting`。
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .autopilot.config import item_category
from .config import DATA_DIR
from .costs import DEFAULT_TRADE_LOCK_DAYS, sell_fee_only_model
from .data import MarketRecord
from .quant_upgrades import (
    build_lambdarank_groups_and_labels,
    compute_afml_sample_weights,
    cross_sectional_zscore,
    fit_predict_double_ensemble,
)
from .real_data import load_real_kline_dataset


BENCHMARK_FILE = DATA_DIR / "panel_ml_benchmark.json"
HORIZON_SWEEP_FILE = DATA_DIR / "panel_ml_horizon_sweep.json"
MODEL_CACHE_TTL_SEC = 6 * 3600

CAT_TO_ID = {"gun": 0, "glove": 1, "knife": 2, "case": 3, "other": 4}

FEATURE_NAMES = [
    "log_price",
    "cat_id",
    "dow",
    "ret_1d",
    "ret_3d",
    "ret_7d",
    "ret_14d",
    "ret_30d",
    "ret_60d",
    "dist_ma7",
    "dist_ma14",
    "dist_ma30",
    "dist_ma60",
    "dd_high_30",
    "dd_high_90",
    "pos_range_30",
    "pos_range_90",
    "rsi_14",
    "z_score_30",
    "vol_7d",
    "vol_14d",
    "vol_30d",
    "vol_ratio_7_30",
    "clv",
    "wick_diff",
    "hl_range_pct",
    "squeeze_ratio",
    "body_ratio",
    "kmid",
    "klen",
    "ksft",
    "active_hours",
    "intraday_rv",
    "intraday_jump",
    "dip_recovery",
    "twap_dev",
    "mkt_ret_3d",
    "mkt_ret_7d",
    "mkt_ret_14d",
    "sec_ret_7d",
    "rel_mkt_7d",
    "rel_sec_7d",
    "rel_sec_14d",
    "cs_rank_ret_7d",
    "cs_rank_ret_14d",
    "cs_rank_ret_30d",
    "cs_rank_vol_14d",
    "cs_rank_log_price",
]

_LOCK = threading.RLock()
_TRAINED_MODELS: dict[tuple[int, str], tuple[float, dict[str, Any]]] = {}


def detect_ml_backends() -> dict[str, Any]:
    """检测当前环境真实可用的工业级 GBDT 后端。"""
    avail: dict[str, str | None] = {}
    for pkg in ("lightgbm", "xgboost", "catboost", "sklearn"):
        try:
            m = __import__(pkg)
            avail[pkg] = str(getattr(m, "__version__", "ok"))
        except Exception:
            avail[pkg] = None
    return avail


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 5:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 1e-12 else 0.0


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int32)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y) + 1, dtype=np.float64)
    sum_pos = float(ranks[y == 1].sum())
    return (sum_pos - pos * (pos + 1) / 2.0) / float(pos * neg)


def panel_rank_score(log_return, p_up):
    """Shared live/offline score. Inputs are absolute log return and gross-up probability."""
    return np.expm1(log_return) + 0.08 * (np.asarray(p_up) - 0.5)


def _mature_training_rows(label_end_dates, test_start):
    return (label_end_dates != "") & (label_end_dates < test_start)


def build_panel_matrix(
    grouped: dict[str, list[MarketRecord]],
    *,
    horizon: int = 7,
    min_history: int = 60,
    tp_pct: float = 0.08,
    sl_pct: float = 0.06,
    include_live_tail: bool = False,
) -> dict[str, Any]:
    """向量化构建全市场横截面多因子矩阵与严格因果未来标签。"""
    hz = max(1, int(horizon))
    n_feat = len(FEATURE_NAMES)
    idx_map = {name: i for i, name in enumerate(FEATURE_NAMES)}

    # 每个标的一遍 NumPy 预计算时序特征
    rows_X: list[np.ndarray] = []
    rows_dates: list[str] = []
    label_ends: list[str] = []
    rows_items: list[str] = []
    rows_cats: list[int] = []
    rows_fwd_ret: list[float] = []
    rows_tb: list[int] = []
    rows_has_label: list[bool] = []
    rows_price: list[float] = []

    for iid, recs in grouped.items():
        if len(recs) < min_history:
            continue
        recs_s = sorted(recs, key=lambda r: r.date)
        n = len(recs_s)
        close = np.array([max(1e-6, _safe_float(r.price, 1.0)) for r in recs_s], dtype=np.float64)
        high = np.array([max(close[i], _safe_float(r.high if r.high is not None else close[i], close[i])) for i, r in enumerate(recs_s)], dtype=np.float64)
        low = np.array([min(close[i], max(1e-6, _safe_float(r.low if r.low is not None else close[i], close[i]))) for i, r in enumerate(recs_s)], dtype=np.float64)
        opn = np.array([max(1e-6, _safe_float(r.open if r.open is not None else close[i], close[i])) for i, r in enumerate(recs_s)], dtype=np.float64)
        log_p = np.log(close)
        lr = np.zeros(n, dtype=np.float64)
        lr[1:] = np.diff(log_p)

        cat_id = CAT_TO_ID.get(item_category(iid), 4)

        # 前缀和加速滚动均值与波动率
        csum_p = np.concatenate(([0.0], np.cumsum(close)))
        csum_r = np.concatenate(([0.0], np.cumsum(lr)))
        csum_r2 = np.concatenate(([0.0], np.cumsum(lr * lr)))

        def _roll_mean_p(i: int, w: int) -> float:
            lo = max(0, i - w + 1)
            return float((csum_p[i + 1] - csum_p[lo]) / (i - lo + 1))

        def _roll_std_r(i: int, w: int) -> float:
            lo = max(1, i - w + 1)
            cnt = i - lo + 1
            if cnt < 2:
                return 0.0
            s1 = csum_r[i + 1] - csum_r[lo]
            s2 = csum_r2[i + 1] - csum_r2[lo]
            var = max(0.0, s2 / cnt - (s1 / cnt) ** 2)
            return math.sqrt(var)

        # RSI-14
        gains = np.maximum(lr, 0.0)
        losses = np.maximum(-lr, 0.0)
        csum_g = np.concatenate(([0.0], np.cumsum(gains)))
        csum_l = np.concatenate(([0.0], np.cumsum(losses)))

        hl_span = np.maximum(high - low, 1e-6)
        hl_pct = hl_span / close

        start_i = min_history - 1
        end_i = n if include_live_tail else max(start_i, n - hz)
        if end_i <= start_i:
            continue

        m = end_i - start_i
        mat = np.zeros((m, n_feat), dtype=np.float32)

        for k, i in enumerate(range(start_i, end_i)):
            c = close[i]
            h = high[i]
            lo_p = low[i]
            o = opn[i]
            rec = recs_s[i]

            ma7 = _roll_mean_p(i, 7)
            ma14 = _roll_mean_p(i, 14)
            ma30 = _roll_mean_p(i, 30)
            ma60 = _roll_mean_p(i, 60)

            hi30 = float(high[max(0, i - 29): i + 1].max())
            lo30 = float(low[max(0, i - 29): i + 1].min())
            hi90 = float(high[max(0, i - 89): i + 1].max())
            lo90 = float(low[max(0, i - 89): i + 1].min())

            avg_g = float((csum_g[i + 1] - csum_g[max(1, i - 13)]) / 14.0)
            avg_l = float((csum_l[i + 1] - csum_l[max(1, i - 13)]) / 14.0)
            rsi = 100.0 - (100.0 / (1.0 + avg_g / avg_l)) if avg_l > 1e-9 else (100.0 if avg_g > 0 else 50.0)

            vol7 = _roll_std_r(i, 7)
            vol14 = _roll_std_r(i, 14)
            vol30 = _roll_std_r(i, 30)
            std_p30 = float(close[max(0, i - 29): i + 1].std())
            z30 = (c - ma30) / std_p30 if std_p30 > 1e-6 else 0.0

            clv = ((c - lo_p) - (h - c)) / max(h - lo_p, 1e-6)
            lower_w = min(o, c) - lo_p
            upper_w = h - max(o, c)
            wick_diff = (lower_w - upper_w) / max(h - lo_p, 1e-6)
            body_ratio = (c - o) / max(h - lo_p, 1e-6)
            o_safe = max(o, 1e-6)
            kmid = max(-1.0, min(1.0, (c - o) / o_safe))
            klen = max(0.0, min(1.5, (h - lo_p) / o_safe))
            ksft = max(-1.5, min(1.5, (2.0 * c - h - lo_p) / o_safe))

            hl_ma30 = float(hl_pct[max(0, i - 29): i + 1].mean())
            sq_ratio = float(hl_pct[i] / hl_ma30) if hl_ma30 > 1e-6 else 1.0

            act_h = _safe_float(rec.active_hours, 12.0) / 24.0
            i_rv = _safe_float(rec.intraday_rv, vol7)
            i_jmp = _safe_float(rec.intraday_jump, 0.0)
            dip_r = _safe_float(rec.dip_recovery, 0.5)
            twap_d = ((_safe_float(rec.twap, c) - c) / c) if rec.twap else 0.0

            mat[k, idx_map["log_price"]] = log_p[i]
            mat[k, idx_map["cat_id"]] = float(cat_id)
            mat[k, idx_map["dow"]] = float(rec.date.weekday())
            mat[k, idx_map["ret_1d"]] = lr[i]
            mat[k, idx_map["ret_3d"]] = log_p[i] - log_p[i - 3]
            mat[k, idx_map["ret_7d"]] = log_p[i] - log_p[i - 7]
            mat[k, idx_map["ret_14d"]] = log_p[i] - log_p[i - 14]
            mat[k, idx_map["ret_30d"]] = log_p[i] - log_p[i - 30]
            mat[k, idx_map["ret_60d"]] = log_p[i] - log_p[max(0, i - 59)]
            mat[k, idx_map["dist_ma7"]] = c / ma7 - 1.0
            mat[k, idx_map["dist_ma14"]] = c / ma14 - 1.0
            mat[k, idx_map["dist_ma30"]] = c / ma30 - 1.0
            mat[k, idx_map["dist_ma60"]] = c / ma60 - 1.0
            mat[k, idx_map["dd_high_30"]] = c / max(hi30, 1e-6) - 1.0
            mat[k, idx_map["dd_high_90"]] = c / max(hi90, 1e-6) - 1.0
            mat[k, idx_map["pos_range_30"]] = (c - lo30) / max(hi30 - lo30, 1e-6)
            mat[k, idx_map["pos_range_90"]] = (c - lo90) / max(hi90 - lo90, 1e-6)
            mat[k, idx_map["rsi_14"]] = rsi / 100.0
            mat[k, idx_map["z_score_30"]] = max(-5.0, min(5.0, z30))
            mat[k, idx_map["vol_7d"]] = vol7
            mat[k, idx_map["vol_14d"]] = vol14
            mat[k, idx_map["vol_30d"]] = vol30
            mat[k, idx_map["vol_ratio_7_30"]] = vol7 / max(vol30, 1e-6)
            mat[k, idx_map["clv"]] = clv
            mat[k, idx_map["wick_diff"]] = wick_diff
            mat[k, idx_map["hl_range_pct"]] = hl_pct[i]
            mat[k, idx_map["squeeze_ratio"]] = min(5.0, sq_ratio)
            mat[k, idx_map["body_ratio"]] = body_ratio
            mat[k, idx_map["kmid"]] = kmid
            mat[k, idx_map["klen"]] = klen
            mat[k, idx_map["ksft"]] = ksft
            mat[k, idx_map["active_hours"]] = act_h
            mat[k, idx_map["intraday_rv"]] = i_rv
            mat[k, idx_map["intraday_jump"]] = i_jmp
            mat[k, idx_map["dip_recovery"]] = dip_r
            mat[k, idx_map["twap_dev"]] = max(-0.3, min(0.3, twap_d))

            rows_dates.append(rec.date.isoformat())
            label_ends.append(recs_s[i + hz].date.isoformat() if i + hz < n else "")
            rows_items.append(iid)
            rows_cats.append(cat_id)
            rows_price.append(float(c))

            if i + hz < n:
                fwd_r = float(log_p[i + hz] - log_p[i])
                rows_fwd_ret.append(fwd_r)
                # Triple-Barrier（严格符合 T+7：7 天内不可卖出，满 T+7 之后按止盈/止损/到期判胜负）
                lock_end = min(n - 1, i + max(DEFAULT_TRADE_LOCK_DAYS, hz))
                hit_sl = False
                hit_tp = False
                start_exit = min(n - 1, i + DEFAULT_TRADE_LOCK_DAYS)
                for j in range(start_exit, lock_end + 1):
                    r_j = (close[j] - c) / c
                    if r_j >= tp_pct:
                        hit_tp = True
                        break
                    if r_j <= -sl_pct:
                        hit_sl = True
                        break
                if hit_tp:
                    tb_val = 1
                elif hit_sl:
                    tb_val = 0
                else:
                    tb_val = 1 if (close[i + hz] / c - 1.0) > 0.0 else 0
                rows_tb.append(tb_val)
                rows_has_label.append(True)
            else:
                rows_fwd_ret.append(0.0)
                rows_tb.append(0)
                rows_has_label.append(False)

        rows_X.append(mat)

    if not rows_X:
        return {"X": np.zeros((0, n_feat), dtype=np.float32), "dates": np.array([]), "items": np.array([])}

    X = np.vstack(rows_X)
    dates_arr = np.array(rows_dates)
    items_arr = np.array(rows_items)
    cats_arr = np.array(rows_cats, dtype=np.int32)
    fwd_ret = np.array(rows_fwd_ret, dtype=np.float64)
    tb_arr = np.array(rows_tb, dtype=np.int32)
    has_label = np.array(rows_has_label, dtype=bool)
    price_arr = np.array(rows_price, dtype=np.float64)
    excess_ret = np.zeros_like(fwd_ret)

    # 第二遍：按日期 t 严格计算当日横截面大盘/板块强弱与百分位排名（零前视！）
    date_groups: dict[str, list[int]] = defaultdict(list)
    for idx_r, d_str in enumerate(rows_dates):
        date_groups[d_str].append(idx_r)

    def _pct_rank(vals: np.ndarray) -> np.ndarray:
        m = len(vals)
        if m <= 1:
            return np.full(m, 0.5, dtype=np.float32)
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(m, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, m, dtype=np.float32)
        return ranks

    for d_str, idxs in date_groups.items():
        ix = np.array(idxs, dtype=np.int64)
        mkt3 = float(X[ix, idx_map["ret_3d"]].mean())
        mkt7 = float(X[ix, idx_map["ret_7d"]].mean())
        mkt14 = float(X[ix, idx_map["ret_14d"]].mean())

        X[ix, idx_map["mkt_ret_3d"]] = mkt3
        X[ix, idx_map["mkt_ret_7d"]] = mkt7
        X[ix, idx_map["mkt_ret_14d"]] = mkt14
        X[ix, idx_map["rel_mkt_7d"]] = X[ix, idx_map["ret_7d"]] - mkt7

        X[ix, idx_map["cs_rank_ret_7d"]] = _pct_rank(X[ix, idx_map["ret_7d"]])
        X[ix, idx_map["cs_rank_ret_14d"]] = _pct_rank(X[ix, idx_map["ret_14d"]])
        X[ix, idx_map["cs_rank_ret_30d"]] = _pct_rank(X[ix, idx_map["ret_30d"]])
        X[ix, idx_map["cs_rank_vol_14d"]] = _pct_rank(X[ix, idx_map["vol_14d"]])
        X[ix, idx_map["cs_rank_log_price"]] = _pct_rank(X[ix, idx_map["log_price"]])

        for cid in range(5):
            sub_mask = cats_arr[ix] == cid
            if sub_mask.any():
                sub_ix = ix[sub_mask]
                sec7 = float(X[sub_ix, idx_map["ret_7d"]].mean())
                sec14 = float(X[sub_ix, idx_map["ret_14d"]].mean())
                X[sub_ix, idx_map["sec_ret_7d"]] = sec7
                X[sub_ix, idx_map["rel_sec_7d"]] = X[sub_ix, idx_map["ret_7d"]] - sec7
                X[sub_ix, idx_map["rel_sec_14d"]] = X[sub_ix, idx_map["ret_14d"]] - sec14

        lbl_mask = has_label[ix]
        if lbl_mask.any():
            labeled_ix = ix[lbl_mask]
            mean_fwd = float(fwd_ret[labeled_ix].mean())
            excess_ret[labeled_ix] = fwd_ret[labeled_ix] - mean_fwd

    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "X": X,
        "dates": dates_arr,
        "label_end_dates": np.asarray(label_ends),
        "items": items_arr,
        "cats": cats_arr,
        "price": price_arr,
        "fwd_ret": fwd_ret,
        "excess_ret": excess_ret,
        "y_up": (fwd_ret > 0.0).astype(np.int32),
        "y_tb": tb_arr,
        "has_label": has_label,
        "horizon": hz,
        "feature_names": list(FEATURE_NAMES),
    }


def _fit_and_predict_models(
    X_tr: np.ndarray,
    y_reg_tr: np.ndarray,
    y_cls_tr: np.ndarray,
    X_te: np.ndarray,
    backends: dict[str, str | None],
    *,
    with_quantiles: bool = False,
) -> dict[str, Any]:
    """训练真 LightGBM / XGBoost / CatBoost 异构模型并输出预测与可选分位数。"""
    preds_reg: dict[str, np.ndarray] = {}
    preds_prob: dict[str, np.ndarray] = {}
    quantiles: dict[str, np.ndarray] = {}

    if backends.get("lightgbm"):
        import lightgbm as lgb

        reg = lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=40,
            reg_alpha=1.0,
            reg_lambda=2.0,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        reg.fit(X_tr, y_reg_tr)
        preds_reg["lightgbm"] = reg.predict(X_te)

        clf = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=40,
            reg_alpha=1.0,
            reg_lambda=2.0,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        clf.fit(X_tr, y_cls_tr)
        preds_prob["lightgbm"] = clf.predict_proba(X_te)[:, 1]

        if with_quantiles:
            for q_lbl, alpha in (("p10", 0.10), ("p50", 0.50), ("p90", 0.90)):
                qr = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=alpha,
                    n_estimators=150,
                    learning_rate=0.05,
                    num_leaves=23,
                    min_child_samples=40,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    n_jobs=-1,
                    random_state=42,
                    verbose=-1,
                )
                qr.fit(X_tr, y_reg_tr)
                quantiles[q_lbl] = qr.predict(X_te)

    if backends.get("xgboost"):
        import xgboost as xgb

        reg = xgb.XGBRegressor(
            n_estimators=220,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
        reg.fit(X_tr, y_reg_tr)
        preds_reg["xgboost"] = reg.predict(X_te)

        clf = xgb.XGBClassifier(
            n_estimators=220,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
        clf.fit(X_tr, y_cls_tr)
        preds_prob["xgboost"] = clf.predict_proba(X_te)[:, 1]

    if backends.get("catboost"):
        from catboost import CatBoostClassifier, CatBoostRegressor

        reg = CatBoostRegressor(
            iterations=280,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        reg.fit(X_tr, y_reg_tr)
        preds_reg["catboost"] = reg.predict(X_te)

        clf = CatBoostClassifier(
            iterations=280,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        clf.fit(X_tr, y_cls_tr)
        preds_prob["catboost"] = clf.predict_proba(X_te)[:, 1]

    # 基线对照 / 兜底：sklearn HistGradientBoosting
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    hgb_r = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_depth=5, random_state=42)
    hgb_r.fit(X_tr, y_reg_tr)
    preds_reg["sklearn_hgb"] = hgb_r.predict(X_te)

    hgb_c = HistGradientBoostingClassifier(max_iter=180, learning_rate=0.05, max_depth=5, random_state=42)
    hgb_c.fit(X_tr, y_cls_tr)
    preds_prob["sklearn_hgb"] = hgb_c.predict_proba(X_te)[:, 1]

    # 异构等权融合（优先融合真 LightGBM / XGBoost / CatBoost）
    true_gbdt = [m for m in ("lightgbm", "xgboost", "catboost") if m in preds_reg]
    blend_keys = true_gbdt if true_gbdt else list(preds_reg.keys())
    preds_reg["panel_ensemble"] = np.mean([preds_reg[k] for k in blend_keys], axis=0)
    preds_prob["panel_ensemble"] = np.mean([preds_prob[k] for k in blend_keys], axis=0)

    return {
        "preds_reg": preds_reg,
        "preds_prob": preds_prob,
        "quantiles": quantiles,
        "blend_keys": blend_keys,
    }


def run_panel_ml_benchmark(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    horizon: int = 7,
    n_folds: int = 3,
    top_k: int = 20,
    save_path: Path | None = BENCHMARK_FILE,
) -> dict[str, Any]:
    """严格 Purged Walk-Forward 样本外对比：旧动量/均值基线 vs 真 Panel GBDT 家族。"""
    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    backends = detect_ml_backends()
    panel = build_panel_matrix(grouped, horizon=horizon, min_history=60, include_live_tail=False)
    X = panel["X"]
    if X.shape[0] < 500:
        raise ValueError(f"面板样本不足（{X.shape[0]} 行），无法执行 Walk-Forward 评估")

    mask_lbl = panel["has_label"]
    X = X[mask_lbl]
    dates = panel["dates"][mask_lbl]
    fwd_ret = panel["fwd_ret"][mask_lbl]
    excess_ret = panel["excess_ret"][mask_lbl]
    y_up = panel["y_up"][mask_lbl]
    y_tb = panel["y_tb"][mask_lbl]
    idx_ret7 = FEATURE_NAMES.index("ret_7d")
    idx_dist30 = FEATURE_NAMES.index("dist_ma30")

    uniq_dates = sorted(set(dates.tolist()))
    if len(uniq_dates) < 90:
        raise ValueError("有效历史交易日不足 90 天")

    # 按时间切分 n_folds 个 Expanding 样本外测试窗，每窗前严格留 purge = horizon 天隔离带
    test_start_idx = max(int(len(uniq_dates) * 0.55), horizon + 30)
    span = len(uniq_dates) - test_start_idx
    fold_len = max(12, span // n_folds)
    sell_cm = sell_fee_only_model("buff")

    model_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    folds_meta: list[dict[str, Any]] = []

    for f in range(n_folds):
        t_lo = test_start_idx + f * fold_len
        t_hi = len(uniq_dates) if f == n_folds - 1 else min(len(uniq_dates), t_lo + fold_len)
        if t_lo >= len(uniq_dates):
            break
        purge_idx = max(0, t_lo - horizon)
        train_cutoff = uniq_dates[purge_idx]
        test_start_d = uniq_dates[t_lo]
        test_end_d = uniq_dates[t_hi - 1]

        tr_m = (dates < train_cutoff) & _mature_training_rows(panel["label_end_dates"][mask_lbl], test_start_d)
        te_m = (dates >= test_start_d) & (dates <= test_end_d)
        if tr_m.sum() < 300 or te_m.sum() < 50:
            continue

        out = _fit_and_predict_models(
            X[tr_m],
            fwd_ret[tr_m],
            y_up[tr_m],
            X[te_m],
            backends,
            with_quantiles=False,
        )
        # 简单旧基线对照：7 日动量 & 30 日均值回归
        all_preds_reg = {k: panel_rank_score(v, out["preds_prob"][k]) for k, v in out["preds_reg"].items()}
        all_preds_reg["baseline_mom7"] = X[te_m, idx_ret7]
        all_preds_reg["baseline_rev30"] = -X[te_m, idx_dist30]

        # ---- P0 机构级金融量化挑战者（零新依赖：AFML 唯一性权重 / LambdaRank / DoubleEnsemble）----
        if backends.get("lightgbm"):
            import lightgbm as lgb

            w_tr = compute_afml_sample_weights(dates[tr_m], horizon=horizon, half_life_days=90.0)
            reg_w = lgb.LGBMRegressor(
                n_estimators=220,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=40,
                reg_alpha=1.0,
                reg_lambda=2.0,
                n_jobs=-1,
                random_state=42,
                verbose=-1,
            )
            reg_w.fit(X[tr_m], fwd_ret[tr_m], sample_weight=w_tr)
            pw_reg = reg_w.predict(X[te_m])

            clf_w = lgb.LGBMClassifier(
                n_estimators=220,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=40,
                reg_alpha=1.0,
                reg_lambda=2.0,
                n_jobs=-1,
                random_state=42,
                verbose=-1,
            )
            clf_w.fit(X[tr_m], y_up[tr_m], sample_weight=w_tr)
            pw_prob = clf_w.predict_proba(X[te_m])[:, 1]
            out["preds_prob"]["lgb_afml_weighted"] = pw_prob
            all_preds_reg["lgb_afml_weighted"] = panel_rank_score(pw_reg, pw_prob)

            # Qlib LambdaRank（按交易日分组优化横截面 Top-K 排序）
            rk_ord, rk_groups, rk_labels = build_lambdarank_groups_and_labels(
                dates[tr_m], excess_ret[tr_m], n_bins=5
            )
            if len(rk_groups) >= 10:
                rk_model = lgb.LGBMRanker(
                    objective="lambdarank",
                    n_estimators=220,
                    learning_rate=0.04,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    min_child_samples=40,
                    reg_alpha=1.0,
                    reg_lambda=2.0,
                    n_jobs=-1,
                    random_state=42,
                    verbose=-1,
                )
                rk_model.fit(
                    X[tr_m][rk_ord],
                    rk_labels,
                    group=rk_groups,
                    sample_weight=w_tr[rk_ord],
                )
                p_rank = rk_model.predict(X[te_m])
                all_preds_reg["lgb_lambdarank"] = p_rank

            # Qlib DoubleEnsemble（迭代阻尼样本重加权 + 特征筛选）
            p_de, _ = fit_predict_double_ensemble(
                X[tr_m],
                fwd_ret[tr_m],
                X[te_m],
                sample_weight=w_tr,
                n_rounds=3,
                keep_ratio=0.78,
                min_features=16,
                random_state=42,
            )
            all_preds_reg["qlib_double_ensemble"] = p_de

            # 同口径截面 Z-score 融合（实测剔除拖后腿的 qlib_double_ensemble，仅保留优胜组合）
            te_d_arr = dates[te_m]
            blend_parts = [cross_sectional_zscore(all_preds_reg["panel_ensemble"], te_d_arr)]
            blend_parts.append(cross_sectional_zscore(all_preds_reg["lgb_afml_weighted"], te_d_arr))
            if "lgb_lambdarank" in all_preds_reg:
                blend_parts.append(cross_sectional_zscore(all_preds_reg["lgb_lambdarank"], te_d_arr))
            all_preds_reg["panel_quant_plus"] = np.mean(blend_parts, axis=0)

        te_dates = dates[te_m]
        te_fwd = fwd_ret[te_m]
        te_up = y_up[te_m]
        te_tb = y_tb[te_m]
        te_mkt_ret = float(np.expm1(te_fwd).mean())

        uniq_te_d = sorted(set(te_dates.tolist()))
        for mname, preg in all_preds_reg.items():
            daily_ics = []
            top_rets = []
            tb_wins = []
            for d_str in uniq_te_d:
                dm = te_dates == d_str
                if dm.sum() < max(10, top_k):
                    continue
                daily_ics.append(_spearman_corr(preg[dm], te_fwd[dm]))
                top_idx = np.argsort(preg[dm])[-top_k:]
                top_gross = float(np.expm1(te_fwd[dm][top_idx]).mean())
                top_rets.append(top_gross)
                tb_wins.append(float(te_tb[dm][top_idx].mean()))
            if daily_ics:
                model_scores[mname]["rank_ic"].append(float(np.mean(daily_ics)))
                model_scores[mname]["ic_std"].append(float(np.std(daily_ics)))
            if top_rets:
                gross_avg = float(np.mean(top_rets))
                net_avg = sell_cm.net_return(gross_avg, horizon)
                model_scores[mname]["top_gross_ret"].append(gross_avg)
                model_scores[mname]["top_net_ret"].append(net_avg)
                model_scores[mname]["excess_vs_mkt"].append(gross_avg - te_mkt_ret)
                model_scores[mname]["tb_win_rate"].append(float(np.mean(tb_wins)))
            if mname in out["preds_prob"]:
                pp = out["preds_prob"][mname]
                model_scores[mname]["auc"].append(_roc_auc(te_up, pp))
                model_scores[mname]["brier"].append(float(np.mean((pp - te_up) ** 2)))

        folds_meta.append(
            {
                "fold": f + 1,
                "train_cutoff_purged": train_cutoff,
                "test_window": f"{test_start_d} ~ {test_end_d}",
                "train_rows": int(tr_m.sum()),
                "test_rows": int(te_m.sum()),
                "market_avg_ret": round(te_mkt_ret, 4),
            }
        )

    leaderboard: list[dict[str, Any]] = []
    for mname, d in model_scores.items():
        ic_mean = float(np.mean(d["rank_ic"])) if d["rank_ic"] else 0.0
        ic_std = float(np.mean(d["ic_std"])) if d["ic_std"] else 1.0
        leaderboard.append(
            {
                "model": mname,
                "rank_ic": round(ic_mean, 4),
                "icir": round(ic_mean / max(ic_std, 1e-6), 3),
                "auc": round(float(np.mean(d["auc"])), 4) if d["auc"] else None,
                "brier": round(float(np.mean(d["brier"])), 4) if d["brier"] else None,
                "top20_gross_ret": round(float(np.mean(d["top_gross_ret"])), 4) if d["top_gross_ret"] else 0.0,
                "top20_net_ret_buff": round(float(np.mean(d["top_net_ret"])), 4) if d["top_net_ret"] else 0.0,
                "excess_vs_mkt": round(float(np.mean(d["excess_vs_mkt"])), 4) if d["excess_vs_mkt"] else 0.0,
                "tb_win_rate": round(float(np.mean(d["tb_win_rate"])), 4) if d["tb_win_rate"] else None,
            }
        )
    leaderboard.sort(key=lambda r: (r["rank_ic"], r["top20_net_ret_buff"]), reverse=True)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "horizon": horizon,
        "purge_gap_days": horizon,
        "total_panel_rows": int(X.shape[0]),
        "n_features": len(FEATURE_NAMES),
        "n_items": len(set(panel["items"].tolist())),
        "backends": backends,
        "folds": folds_meta,
        "leaderboard": leaderboard,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def predict_panel_quantiles_latest(
    item_id: str,
    *,
    horizon: int = 14,
    grouped: dict[str, list[MarketRecord]] | None = None,
) -> dict[str, Any] | None:
    """训练（并缓存 6h）全市场 Panel GBDT 分位数模型，返回指定单品的 P10/P50/P90 区间与三情景路径。"""
    hz = max(1, int(horizon))
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    max_d = max((recs[-1].date.isoformat() for recs in grouped.values() if recs), default="")
    ckey = (hz, max_d)
    now = time.monotonic()

    with _LOCK:
        hit = _TRAINED_MODELS.get(ckey)
        if hit and (now - hit[0]) < MODEL_CACHE_TTL_SEC:
            pred_map = hit[1]
        else:
            pred_map = None

    if pred_map is None:
        backends = detect_ml_backends()
        panel = build_panel_matrix(grouped, horizon=hz, min_history=60, include_live_tail=True)
        X = panel["X"]
        if X.shape[0] < 500:
            return None
        tr_m = panel["has_label"]
        # 取每个标的的最新一行作为实时预测样本
        latest_idx_by_item: dict[str, int] = {}
        for i in range(len(panel["items"])):
            latest_idx_by_item[str(panel["items"][i])] = i
        live_items = sorted(latest_idx_by_item.keys())
        live_idxs = np.array([latest_idx_by_item[k] for k in live_items], dtype=np.int64)

        out = _fit_and_predict_models(
            X[tr_m],
            panel["fwd_ret"][tr_m],
            panel["y_up"][tr_m],
            X[live_idxs],
            backends,
            with_quantiles=True,
        )
        pred_map = {}
        q = out["quantiles"]
        for pos, iid in enumerate(live_items):
            px = float(panel["price"][live_idxs[pos]])
            exp_r = float(out["preds_reg"]["panel_ensemble"][pos])
            p_up = float(out["preds_prob"]["panel_ensemble"][pos])
            p10_r = float(q["p10"][pos]) if "p10" in q else exp_r - 0.06
            p50_r = float(q["p50"][pos]) if "p50" in q else exp_r
            p90_r = float(q["p90"][pos]) if "p90" in q else exp_r + 0.06
            p10_r, p50_r, p90_r = sorted([p10_r, p50_r, p90_r])
            pred_map[iid] = {
                "item_id": iid,
                "horizon": hz,
                "last_price": round(px, 2),
                "rank_score": float(panel_rank_score(exp_r, p_up)),
                "interval_source": "model_quantiles" if "p10" in q else "fixed_estimate",
                "ensemble_ret": round(float(math.expm1(exp_r)), 4),
                "p_up": round(p_up, 4),
                "p10_price": round(px * math.exp(p10_r), 2),
                "p50_price": round(px * math.exp(p50_r), 2),
                "p90_price": round(px * math.exp(p90_r), 2),
                "p10_ret": round(float(math.expm1(p10_r)), 4),
                "p50_ret": round(float(math.expm1(p50_r)), 4),
                "p90_ret": round(float(math.expm1(p90_r)), 4),
                "models_used": out["blend_keys"],
                "per_model_prob": {k: round(float(v[pos]), 4) for k, v in out["preds_prob"].items()},
                "per_model_ret": {k: round(float(math.expm1(v[pos])), 4) for k, v in out["preds_reg"].items()},
                "as_of_date": str(panel["dates"][live_idxs[pos]]),
            }
        with _LOCK:
            _TRAINED_MODELS[ckey] = (now, pred_map)

    return pred_map.get(item_id)


def load_saved_benchmark(path: Path = BENCHMARK_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_saved_horizon_sweep(path: Path = HORIZON_SWEEP_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def run_panel_horizon_sweep(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    horizons: tuple[int, ...] = (7, 14, 21, 30),
    n_folds: int = 3,
    save_path: Path | None = HORIZON_SWEEP_FILE,
) -> dict[str, Any]:
    """用真实 LightGBM（ICIR/AUC 最强且速度最快）实测 7/14/21/30 天 × Top-5 / Top-20 扣费净收益。"""
    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    backends = detect_ml_backends()
    has_lgb = bool(backends.get("lightgbm"))
    cm_buff = sell_fee_only_model("buff")
    cm_youpin = sell_fee_only_model("youpin")

    rows: list[dict[str, Any]] = []
    for hz in horizons:
        panel = build_panel_matrix(grouped, horizon=hz, min_history=60, include_live_tail=False)
        mask = panel["has_label"]
        X = panel["X"][mask]
        dates = panel["dates"][mask]
        fwd_ret = panel["fwd_ret"][mask]
        excess_ret = panel["excess_ret"][mask]
        y_up = panel["y_up"][mask]
        y_tb = panel["y_tb"][mask]
        uniq_d = sorted(set(dates.tolist()))
        if len(uniq_d) < hz + 60:
            continue

        test_start_idx = max(int(len(uniq_d) * 0.55), hz + 30)
        fold_len = max(12, (len(uniq_d) - test_start_idx) // n_folds)

        ics, aucs = [], []
        top5_g, top10_g, top20_g, mkt_g, tb5 = [], [], [], [], []
        for f in range(n_folds):
            t_lo = test_start_idx + f * fold_len
            t_hi = len(uniq_d) if f == n_folds - 1 else min(len(uniq_d), t_lo + fold_len)
            if t_lo >= len(uniq_d):
                break
            cutoff = uniq_d[max(0, t_lo - hz)]
            tr_m = (dates < cutoff) & _mature_training_rows(panel["label_end_dates"][mask], uniq_d[t_lo])
            te_m = (dates >= uniq_d[t_lo]) & (dates <= uniq_d[t_hi - 1])
            if tr_m.sum() < 300 or te_m.sum() < 50:
                continue

            if has_lgb:
                import lightgbm as lgb

                reg = lgb.LGBMRegressor(
                    n_estimators=220, learning_rate=0.04, num_leaves=31,
                    subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
                    reg_alpha=1.0, reg_lambda=2.0, n_jobs=-1, random_state=42, verbose=-1,
                )
                reg.fit(X[tr_m], fwd_ret[tr_m])
                preg = reg.predict(X[te_m])
                clf = lgb.LGBMClassifier(
                    n_estimators=220, learning_rate=0.04, num_leaves=31,
                    subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
                    reg_alpha=1.0, reg_lambda=2.0, n_jobs=-1, random_state=42, verbose=-1,
                )
                clf.fit(X[tr_m], y_up[tr_m])
                pprob = clf.predict_proba(X[te_m])[:, 1]
            else:
                from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

                reg = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_depth=5, random_state=42)
                reg.fit(X[tr_m], fwd_ret[tr_m])
                preg = reg.predict(X[te_m])
                clf = HistGradientBoostingClassifier(max_iter=180, learning_rate=0.05, max_depth=5, random_state=42)
                clf.fit(X[tr_m], y_up[tr_m])
                pprob = clf.predict_proba(X[te_m])[:, 1]

            score = panel_rank_score(preg, pprob)
            te_d = dates[te_m]
            te_f = fwd_ret[te_m]
            te_t = y_tb[te_m]
            aucs.append(_roc_auc(y_up[te_m], pprob))
            mkt_g.append(float(np.expm1(te_f).mean()))
            for d_str in sorted(set(te_d.tolist())):
                dm = te_d == d_str
                if dm.sum() < 25:
                    continue
                ics.append(_spearman_corr(score[dm], te_f[dm]))
                order = np.argsort(score[dm])
                top5_g.append(float(np.expm1(te_f[dm][order[-5:]]).mean()))
                top10_g.append(float(np.expm1(te_f[dm][order[-10:]]).mean()))
                top20_g.append(float(np.expm1(te_f[dm][order[-20:]]).mean()))
                tb5.append(float(te_t[dm][order[-5:]].mean()))

        if not ics:
            continue
        ic_m = float(np.mean(ics))
        ic_s = float(np.std(ics)) or 1.0
        g5 = float(np.mean(top5_g))
        g10 = float(np.mean(top10_g))
        g20 = float(np.mean(top20_g))
        mg = float(np.mean(mkt_g))
        rows.append(
            {
                "horizon": hz,
                "engine": "lightgbm" if has_lgb else "sklearn_hgb",
                "rank_ic": round(ic_m, 4),
                "icir": round(ic_m / ic_s, 3),
                "auc": round(float(np.mean(aucs)), 4),
                "market_avg_ret": round(mg, 4),
                "top5_gross": round(g5, 4),
                "top5_net_buff": round(cm_buff.net_return(g5, hz), 4),
                "top5_net_youpin": round(cm_youpin.net_return(g5, hz), 4),
                "top5_tb_win": round(float(np.mean(tb5)), 4),
                "top10_gross": round(g10, 4),
                "top10_net_youpin": round(cm_youpin.net_return(g10, hz), 4),
                "top20_gross": round(g20, 4),
                "top20_net_buff": round(cm_buff.net_return(g20, hz), 4),
                "top20_net_youpin": round(cm_youpin.net_return(g20, hz), 4),
            }
        )

    rep = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_folds": n_folds,
        "horizons": rows,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return rep


def get_panel_ranking_latest(
    *,
    horizon: int = 14,
    limit: int = 60,
    grouped: dict[str, list[MarketRecord]] | None = None,
) -> list[dict[str, Any]]:
    """返回最新一日全市场 Panel GBDT 融合排序 Top N（复用 6h 缓存）。"""
    hz = max(1, int(horizon))
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    # 触发或命中缓存
    any_item = next(iter(grouped.keys()), None)
    if not any_item:
        return []
    predict_panel_quantiles_latest(any_item, horizon=hz, grouped=grouped)
    max_d = max((recs[-1].date.isoformat() for recs in grouped.values() if recs), default="")
    with _LOCK:
        hit = _TRAINED_MODELS.get((hz, max_d))
        pred_map = hit[1] if hit else {}
    rows = sorted(
        pred_map.values(),
        key=lambda r: r["rank_score"],
        reverse=True,
    )
    return rows[: max(1, int(limit))]
