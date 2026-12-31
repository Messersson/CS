"""异构多族横截面量化模型动物园（Quant Model Zoo v2）。

对标 Kaggle Jane Street / Ubiquant / Optiver 冠军方案与 Microsoft Qlib：
单一 GBDT 家族容易同质化过拟合；本模块在同一套严格因果（Zero Lookahead）
Purged Walk-Forward 面板上引入 **4 大截然不同的数学家族** 实现低相关互补融合：
  1. **三大独立排序树引擎（Learning-to-Rank Trio）**：
     - `lgb_lambdarank`（LightGBM leaf-wise 排序 + AFML 唯一性/时间衰减权重）
     - `xgb_rank_ndcg`（XGBoost depth-wise `rank:ndcg` + 指数相关性增益）
     - `cat_querysmooth`（CatBoost 对称树 `QuerySoftMax` / `YetiRank` 列表式排序）
  2. **平滑神经网络（Tabular MLP）**：
     - `QuantileTransformer(normal)` / `RobustScaler` + L2 正则双隐层感知机（`MLPRegressor`），
       输出平滑连续预测，消除树模型的阶梯切分伪影。
  3. **稳健线性与样条核模型（Smooth Linear / Robust Family）**：
     - `spline_ridge`（三次 B 样条非线性展开 + 强 L2 岭回归）
     - `huber_robust`（抗极端插针厚尾的 Huber 稳健回归）
  4. **低相关异构超级融合（Heterogeneous Super-Ensemble）**：
     - 按每日横截面 z-score 对齐各家族输出，并计算 **家族间预测相关性矩阵**，
       用真实样本外 `Rank IC / ICIR / Top-20 扣费净收益 / T+7 胜率` 检验多样性增益。
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler, SplineTransformer

from .config import DATA_DIR
from .costs import sell_fee_only_model
from .data import MarketRecord
from .panel_ml import (
    FEATURE_NAMES,
    _mature_training_rows,
    _roc_auc,
    _spearman_corr,
    build_panel_matrix,
    detect_ml_backends,
    panel_rank_score,
)
from .quant_upgrades import (
    build_lambdarank_groups_and_labels,
    compute_afml_sample_weights,
    cross_sectional_zscore,
)
from .real_data import load_real_kline_dataset


ZOO_REPORT_FILE = DATA_DIR / "quant_zoo_benchmark.json"


def _fit_predict_mlp_weighted(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    sample_weight: np.ndarray,
    *,
    max_samples: int = 80_000,
    random_state: int = 42,
) -> np.ndarray:
    """Jane Street / Ubiquant 风格轻量平滑双隐层 MLP（仅在训练集拟合尺度，加权抽样对齐 AFML 权重）。"""
    rng = np.random.default_rng(random_state)
    n_tr = X_tr.shape[0]
    p = np.asarray(sample_weight, dtype=np.float64)
    p = np.maximum(p, 1e-8)
    p = p / float(p.sum())
    n_draw = min(n_tr, max_samples)
    idx = rng.choice(n_tr, size=n_draw, replace=(n_draw > n_tr), p=p)

    scaler = RobustScaler()
    X_s = np.clip(scaler.fit_transform(np.nan_to_num(X_tr[idx], nan=0.0)), -5.0, 5.0)
    X_te_s = np.clip(scaler.transform(np.nan_to_num(X_te, nan=0.0)), -5.0, 5.0)
    y_s = np.clip(np.asarray(y_tr[idx], dtype=np.float64), -0.5, 0.5)

    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=0.08,
        batch_size=512,
        learning_rate_init=1.5e-3,
        max_iter=35,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=5,
        random_state=random_state,
    )
    mlp.fit(X_s, y_s)
    return mlp.predict(X_te_s)


def _fit_predict_spline_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    sample_weight: np.ndarray,
) -> np.ndarray:
    """光滑 B 样条非线性展开 + 强正则 Ridge（擅长捕捉低信噪比连续 U 型反转规律）。"""
    scaler = RobustScaler()
    X_s = np.clip(scaler.fit_transform(np.nan_to_num(X_tr, nan=0.0)), -4.0, 4.0)
    X_te_s = np.clip(scaler.transform(np.nan_to_num(X_te, nan=0.0)), -4.0, 4.0)
    y_c = np.clip(np.asarray(y_tr, dtype=np.float64), -0.5, 0.5)

    # 对前 24 个最核心连续因子或全部方差显著因子做轻量 4 节点 B 样条展开
    sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
    Z_tr = sp.fit_transform(X_s)
    Z_te = sp.transform(X_te_s)

    model = Ridge(alpha=500.0)
    model.fit(Z_tr, y_c, sample_weight=sample_weight)
    return model.predict(Z_te)


def _fit_predict_huber(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    sample_weight: np.ndarray,
) -> np.ndarray:
    """Huber 抗极端插针厚尾线性稳健回归（零树结构伪影）。"""
    scaler = RobustScaler()
    X_s = np.clip(scaler.fit_transform(np.nan_to_num(X_tr, nan=0.0)), -4.0, 4.0)
    X_te_s = np.clip(scaler.transform(np.nan_to_num(X_te, nan=0.0)), -4.0, 4.0)
    y_c = np.clip(np.asarray(y_tr, dtype=np.float64), -0.5, 0.5)

    model = HuberRegressor(alpha=50.0, epsilon=1.35, max_iter=350)
    model.fit(X_s, y_c, sample_weight=sample_weight)
    return model.predict(X_te_s)


def fit_predict_zoo_fold(
    X_tr: np.ndarray,
    dates_tr: np.ndarray,
    fwd_tr: np.ndarray,
    exc_tr: np.ndarray,
    y_up_tr: np.ndarray,
    X_te: np.ndarray,
    dates_te: np.ndarray,
    *,
    horizon: int = 7,
    backends: dict[str, str | None] | None = None,
    include_catboost_rank: bool = True,
) -> dict[str, np.ndarray]:
    """在单折严格因果训练集上拟合 4 大异构模型族，返回同口径当日 z-score 预测字典。"""
    bk = backends if backends is not None else detect_ml_backends()
    w_tr = compute_afml_sample_weights(dates_tr, horizon=horizon, half_life_days=90.0)
    ord_, grp, rel = build_lambdarank_groups_and_labels(dates_tr, exc_tr, n_bins=5)

    raw_preds: dict[str, np.ndarray] = {}

    # 1. LightGBM (Reg+Clf 回归分类基线 + LambdaRank 排序)
    if bk.get("lightgbm"):
        import lightgbm as lgb

        kw = dict(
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
        r_lgb = lgb.LGBMRegressor(**kw).fit(X_tr, fwd_tr, sample_weight=w_tr).predict(X_te)
        c_lgb = lgb.LGBMClassifier(**kw).fit(X_tr, y_up_tr, sample_weight=w_tr).predict_proba(X_te)[:, 1]
        raw_preds["lgb_regclf"] = panel_rank_score(r_lgb, c_lgb)
        if len(grp) >= 10:
            raw_preds["lgb_lambdarank"] = (
                lgb.LGBMRanker(objective="lambdarank", **kw)
                .fit(X_tr[ord_], rel, group=grp, sample_weight=w_tr[ord_])
                .predict(X_te)
            )

    # 2. XGBoost (`rank:ndcg` depth-wise 排序树 — XGBoost 要求 weight 按 group 长度对齐)
    if bk.get("xgboost") and len(grp) >= 10:
        import xgboost as xgb

        w_ord = w_tr[ord_]
        g_weights = np.empty(len(grp), dtype=np.float64)
        pos = 0
        for gi, gsz in enumerate(grp):
            g_weights[gi] = float(w_ord[pos : pos + gsz].mean())
            pos += gsz
        dtr = xgb.DMatrix(X_tr[ord_], label=rel, weight=g_weights)
        dtr.set_group(grp)
        dte = xgb.DMatrix(X_te)
        params = {
            "objective": "rank:ndcg",
            "eta": 0.04,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "alpha": 1.0,
            "lambda": 2.0,
            "tree_method": "hist",
            "nthread": -1,
            "seed": 42,
        }
        bst = xgb.train(params, dtr, num_boost_round=220)
        raw_preds["xgb_rank_ndcg"] = bst.predict(dte)

    # 3. CatBoost (`QuerySoftMax` 对称树列表式排序)
    if include_catboost_rank and bk.get("catboost") and len(grp) >= 10:
        from catboost import CatBoostRanker, Pool

        # 构造连续整数 group_id（CatBoost 要求同组相邻且按 group_id 升序）
        gids = np.repeat(np.arange(len(grp), dtype=np.int32), grp)
        # QuerySoftMax 需要非负连续相关性权重，这里直接归一化 0..4 到 [0, 1]
        y_q = rel.astype(np.float64) / 4.0
        pool = Pool(data=X_tr[ord_], label=y_q, group_id=gids, weight=w_tr[ord_])
        cbr = CatBoostRanker(
            loss_function="QuerySoftMax",
            iterations=280,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        cbr.fit(pool)
        raw_preds["cat_query_softmax"] = cbr.predict(X_te)

    # 4. 平滑双隐层神经网络（Jane Street / Ubiquant Tabular MLP）
    raw_preds["mlp_smooth"] = _fit_predict_mlp_weighted(X_tr, exc_tr, X_te, w_tr)

    # 5. 非线性 B 样条岭回归 & 抗极端插针 Huber 线性稳健模型
    raw_preds["spline_ridge"] = _fit_predict_spline_ridge(X_tr, exc_tr, X_te, w_tr)
    raw_preds["huber_robust"] = _fit_predict_huber(X_tr, exc_tr, X_te, w_tr)

    # 统一按当日横截面 Z-score 对齐量纲，方便公平对比与低相关融合
    z_preds = {k: cross_sectional_zscore(v, dates_te) for k, v in raw_preds.items()}

    # 构造三大结构化融合：
    #   (a) rank_trio: 仅三大独立排序树引擎 (LGB-Rank + XGB-NDCG + Cat-QuerySoftMax)
    rank_keys = [k for k in ("lgb_lambdarank", "xgb_rank_ndcg", "cat_query_softmax") if k in z_preds]
    if len(rank_keys) >= 2:
        z_preds["ens_rank_trio"] = np.mean([z_preds[k] for k in rank_keys], axis=0)

    #   (b) non_tree_family: 仅非树异构家族 (MLP + Spline-Ridge + Huber)
    nt_keys = [k for k in ("mlp_smooth", "spline_ridge", "huber_robust") if k in z_preds]
    if len(nt_keys) >= 2:
        z_preds["ens_non_tree"] = np.mean([z_preds[k] for k in nt_keys], axis=0)

    #   (c) super_ensemble_diverse: 4 大家族平衡融合（树回归 + 排序树群 + 神经网络 + 样条/Huber）
    #       刻意限制单族占比，验证真正的多样性红利
    parts: list[np.ndarray] = []
    if "lgb_regclf" in z_preds:
        parts.append(0.25 * z_preds["lgb_regclf"])
    if "ens_rank_trio" in z_preds:
        parts.append(0.45 * z_preds["ens_rank_trio"])
    elif "lgb_lambdarank" in z_preds:
        parts.append(0.45 * z_preds["lgb_lambdarank"])
    if "mlp_smooth" in z_preds:
        parts.append(0.15 * z_preds["mlp_smooth"])
    if "spline_ridge" in z_preds and "huber_robust" in z_preds:
        parts.append(0.15 * (0.5 * z_preds["spline_ridge"] + 0.5 * z_preds["huber_robust"]))
    if parts:
        z_preds["ens_super_diverse"] = cross_sectional_zscore(np.sum(parts, axis=0), dates_te)

    return z_preds


def _pairwise_corr_matrix(preds_by_model: dict[str, list[np.ndarray]], keys: list[str]) -> dict[str, dict[str, float]]:
    mat: dict[str, dict[str, float]] = {}
    flat = {k: np.concatenate(preds_by_model[k]) for k in keys if preds_by_model.get(k)}
    valid = [k for k in keys if k in flat]
    for a in valid:
        mat[a] = {}
        for b in valid:
            ca = flat[a]
            cb = flat[b]
            if np.std(ca) < 1e-9 or np.std(cb) < 1e-9:
                mat[a][b] = 0.0
            else:
                mat[a][b] = round(float(np.corrcoef(ca, cb)[0, 1]), 3)
    return mat


def run_quant_zoo_benchmark(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    horizon: int = 7,
    n_folds: int = 3,
    top_k: int = 20,
    include_catboost_rank: bool = True,
    save_path: Path | None = ZOO_REPORT_FILE,
) -> dict[str, Any]:
    """运行 4 大异构模型族严格 Purged Walk-Forward 冠军联赛，输出排行榜与相关性矩阵。"""
    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    backends = detect_ml_backends()
    panel = build_panel_matrix(grouped, horizon=horizon, min_history=60, include_live_tail=False)
    m = panel["has_label"]
    X = panel["X"][m]
    dates = panel["dates"][m]
    fwd = panel["fwd_ret"][m]
    exc = panel["excess_ret"][m]
    y_up = panel["y_up"][m]
    y_tb = panel["y_tb"][m]
    lends = panel["label_end_dates"][m]

    uniq_d = sorted(set(dates.tolist()))
    test_start = max(int(len(uniq_d) * 0.55), horizon + 30)
    fold_len = max(12, (len(uniq_d) - test_start) // n_folds)
    cm_b = sell_fee_only_model("buff")
    cm_y = sell_fee_only_model("youpin")

    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    saved_preds: dict[str, list[np.ndarray]] = defaultdict(list)

    for f in range(n_folds):
        t_lo = test_start + f * fold_len
        t_hi = len(uniq_d) if f == n_folds - 1 else min(len(uniq_d), t_lo + fold_len)
        if t_lo >= len(uniq_d):
            break
        cutoff = uniq_d[max(0, t_lo - horizon)]
        tr_m = (dates < cutoff) & _mature_training_rows(lends, uniq_d[t_lo])
        te_m = (dates >= uniq_d[t_lo]) & (dates <= uniq_d[t_hi - 1])
        if tr_m.sum() < 500 or te_m.sum() < 50:
            continue

        z_map = fit_predict_zoo_fold(
            X[tr_m],
            dates[tr_m],
            fwd[tr_m],
            exc[tr_m],
            y_up[tr_m],
            X[te_m],
            dates[te_m],
            horizon=horizon,
            backends=backends,
            include_catboost_rank=include_catboost_rank,
        )
        te_d = dates[te_m]
        te_f = fwd[te_m]
        te_t = y_tb[te_m]
        te_mkt = float(np.expm1(te_f).mean())

        for mname, sc in z_map.items():
            saved_preds[mname].append(sc)
            daily_ics, top_g, tb_w = [], [], []
            for ds_v in sorted(set(te_d.tolist())):
                dm = te_d == ds_v
                if dm.sum() < max(10, top_k):
                    continue
                daily_ics.append(_spearman_corr(sc[dm], te_f[dm]))
                top_idx = np.argsort(sc[dm])[-top_k:]
                top_g.append(float(np.expm1(te_f[dm][top_idx]).mean()))
                tb_w.append(float(te_t[dm][top_idx].mean()))
            if daily_ics:
                scores[mname]["rank_ic"].append(float(np.mean(daily_ics)))
                scores[mname]["ic_std"].append(float(np.std(daily_ics)))
            if top_g:
                g = float(np.mean(top_g))
                scores[mname]["gross_20"].append(g)
                scores[mname]["net_buff_20"].append(cm_b.net_return(g, horizon))
                scores[mname]["net_youpin_20"].append(cm_y.net_return(g, horizon))
                scores[mname]["excess_vs_mkt"].append(g - te_mkt)
                scores[mname]["tb_win"].append(float(np.mean(tb_w)))

    leaderboard: list[dict[str, Any]] = []
    for mname, d in scores.items():
        ic_m = float(np.mean(d["rank_ic"])) if d["rank_ic"] else 0.0
        ic_s = float(np.mean(d["ic_std"])) if d["ic_std"] else 1.0
        leaderboard.append(
            {
                "model": mname,
                "rank_ic": round(ic_m, 4),
                "icir": round(ic_m / max(ic_s, 1e-6), 3),
                "top20_gross": round(float(np.mean(d["gross_20"])), 4),
                "top20_net_buff": round(float(np.mean(d["net_buff_20"])), 4),
                "top20_net_youpin": round(float(np.mean(d["net_youpin_20"])), 4),
                "excess_vs_mkt": round(float(np.mean(d["excess_vs_mkt"])), 4),
                "tb_win_rate": round(float(np.mean(d["tb_win"])), 4),
            }
        )
    leaderboard.sort(key=lambda r: (r["rank_ic"], r["top20_net_youpin"]), reverse=True)

    base_keys = [k for k in ("lgb_regclf", "lgb_lambdarank", "xgb_rank_ndcg", "cat_query_softmax", "mlp_smooth", "spline_ridge", "huber_robust") if k in saved_preds]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "horizon": horizon,
        "n_folds": n_folds,
        "n_features": len(FEATURE_NAMES),
        "total_panel_rows": int(X.shape[0]),
        "backends": backends,
        "leaderboard": leaderboard,
        "diversity_corr_matrix": _pairwise_corr_matrix(saved_preds, base_keys),
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


ZOO_ACCOUNT_FILE = DATA_DIR / "quant_zoo_account_replay.json"


def fit_simplex_meta_weights(
    pred_dict: dict[str, np.ndarray],
    y_target: np.ndarray,
    *,
    keys: list[str] | None = None,
    shrink_to_equal: float = 0.20,
) -> dict[str, float]:
    """用非负最小二乘（NNLS）自动学习异构多族融合权重，并轻度向等权收缩防过拟合。"""
    use_keys = [k for k in (keys or sorted(pred_dict.keys())) if k in pred_dict]
    if not use_keys:
        return {}
    if len(use_keys) == 1:
        return {use_keys[0]: 1.0}

    ok = np.isfinite(y_target)
    M = np.column_stack([np.asarray(pred_dict[k], dtype=np.float64) for k in use_keys])
    ok &= np.all(np.isfinite(M), axis=1)
    if ok.sum() < 50:
        eq = 1.0 / len(use_keys)
        return {k: round(eq, 4) for k in use_keys}

    y = np.asarray(y_target[ok], dtype=np.float64)
    y = y - float(np.mean(y))
    w_raw, _ = nnls(M[ok], y)
    s = float(w_raw.sum())
    if s <= 1e-12:
        w = np.full(len(use_keys), 1.0 / len(use_keys), dtype=np.float64)
    else:
        w = w_raw / s

    lam = float(np.clip(shrink_to_equal, 0.0, 1.0))
    eq_vec = np.full(len(use_keys), 1.0 / len(use_keys), dtype=np.float64)
    w = (1.0 - lam) * w + lam * eq_vec
    w = w / float(w.sum())
    return {use_keys[i]: round(float(w[i]), 4) for i in range(len(use_keys))}


def run_zoo_account_replay(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    horizon: int = 7,
    n_folds: int = 3,
    save_path: Path | None = ZOO_ACCOUNT_FILE,
) -> dict[str, Any]:
    """用 4 大异构家族冠军（含 NNLS 元权重 + FreqAI DI 门控 + 换仓缓冲）跑真实 ¥100,000 账户回放与今日推荐。"""
    from .fee_hurdle_trainer import replay_fee_hurdle
    from .quant_upgrades import DissimilarityIndexGate

    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    backends = detect_ml_backends()

    prices: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for iid, recs in grouped.items():
        for r in recs:
            prices[r.date.isoformat()][iid] = (float(r.open or 0.0), float(r.price))

    panel = build_panel_matrix(grouped, horizon=horizon, min_history=60, include_live_tail=True)
    X_all, ds, ids = panel["X"], panel["dates"], panel["items"]
    fwd, exc, y_up, lends = panel["fwd_ret"], panel["excess_ret"], panel["y_up"], panel["label_end_dates"]
    has_lbl = panel["has_label"]

    uniq_d = sorted(set(ds[has_lbl].tolist()))
    test_start = max(int(len(uniq_d) * 0.55), horizon + 30)
    fold_len = max(12, (len(uniq_d) - test_start) // n_folds)

    base_keys = ("lgb_regclf", "lgb_lambdarank", "xgb_rank_ndcg", "cat_query_softmax", "mlp_smooth", "spline_ridge", "huber_robust")
    # 存储逐日 (p_net_proxy, p_prob_proxy) 给 replay_fee_hurdle，同时记录 DI 分值
    preds_super: dict[str, dict[str, tuple[float, float]]] = {}
    preds_trio: dict[str, dict[str, tuple[float, float]]] = {}
    preds_nnls: dict[str, dict[str, tuple[float, float]]] = {}
    di_map: dict[str, dict[str, float]] = {}
    di_thresholds: list[float] = []
    # 累积历史 OOF 预测供后续折严格因果学习 NNLS 权重
    hist_oof_preds: dict[str, list[np.ndarray]] = defaultdict(list)
    hist_oof_y: list[np.ndarray] = []
    nnls_weights_log: list[dict[str, float]] = []

    for f in range(n_folds):
        t_lo = test_start + f * fold_len
        t_hi = len(uniq_d) if f == n_folds - 1 else min(len(uniq_d), t_lo + fold_len)
        if t_lo >= len(uniq_d):
            break
        cutoff = uniq_d[max(0, t_lo - horizon)]
        tr_m = has_lbl & (ds < cutoff) & _mature_training_rows(lends, uniq_d[t_lo])
        te_m = has_lbl & (ds >= uniq_d[t_lo]) & (ds <= uniq_d[t_hi - 1])
        if tr_m.sum() < 500 or te_m.sum() < 50:
            continue

        di_gate = DissimilarityIndexGate(threshold_quantile=0.95).fit(X_all[tr_m])
        di_te, _ = di_gate.score(X_all[te_m])
        di_thresholds.append(di_gate.threshold_di_)

        z_map = fit_predict_zoo_fold(
            X_all[tr_m], ds[tr_m], fwd[tr_m], exc[tr_m], y_up[tr_m],
            X_all[te_m], ds[te_m], horizon=horizon, backends=backends, include_catboost_rank=True,
        )

        # 用前序折的严格样本外预测拟合 NNLS 元权重（第 1 折无历史 OOF 时使用平衡 4 族权重）
        avail_keys = [k for k in base_keys if k in z_map]
        if hist_oof_y and len(np.concatenate(hist_oof_y)) >= 500:
            oof_dict = {k: np.concatenate(hist_oof_preds[k]) for k in avail_keys if hist_oof_preds[k]}
            w_meta = fit_simplex_meta_weights(oof_dict, np.concatenate(hist_oof_y), keys=list(oof_dict.keys()), shrink_to_equal=0.20)
        else:
            w_meta = {k: round(1.0 / len(avail_keys), 4) for k in avail_keys}
        nnls_weights_log.append(w_meta)
        z_nnls = cross_sectional_zscore(
            sum(w_meta.get(k, 0.0) * z_map[k] for k in avail_keys), ds[te_m]
        )

        # 记录本折 OOF 供下一折使用
        for k in avail_keys:
            hist_oof_preds[k].append(z_map[k])
        hist_oof_y.append(exc[te_m])

        # 把标准化 z 分数映射为保守的预期毛收益/概率代理（仅作成本门槛相对筛选对比）
        te_d, te_i = ds[te_m], ids[te_m]
        for target_d, arr in (
            (preds_super, z_map.get("ens_super_diverse", z_nnls)),
            (preds_trio, z_map.get("ens_rank_trio", z_nnls)),
            (preds_nnls, z_nnls),
        ):
            for ds_v in sorted(set(te_d.tolist())):
                dm = te_d == ds_v
                # 以温和 1.8% / σ 映射，保证只有极端高分（z > 1.2~1.5）才能跨过 2.0% 手续费门槛
                target_d[str(ds_v)] = {
                    str(te_i[k]): (float(arr[k] * 0.018), float(1.0 / (1.0 + np.exp(-0.65 * arr[k]))))
                    for k in np.where(dm)[0]
                }
        for ds_v in sorted(set(te_d.tolist())):
            dm = te_d == ds_v
            di_map[str(ds_v)] = {str(te_i[k]): float(di_te[k]) for k in np.where(dm)[0]}

    avg_di = float(np.mean(di_thresholds)) if di_thresholds else 1.9
    replay = {
        "super_forced_top20_youpin": replay_fee_hurdle(
            preds_super, prices, topk=20, fee=0.020, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
        "super_forced_top10_youpin": replay_fee_hurdle(
            preds_super, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
        "super_hurdle_buffer_di_youpin": replay_fee_hurdle(
            preds_super, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.68, min_pred_net=0.022,
            use_turnover_buffer=True, switch_buffer=0.012,
            di_map=di_map, di_threshold=avg_di,
        ),
        "trio_hurdle_buffer_di_youpin": replay_fee_hurdle(
            preds_trio, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.68, min_pred_net=0.022,
            use_turnover_buffer=True, switch_buffer=0.012,
            di_map=di_map, di_threshold=avg_di,
        ),
        "nnls_hurdle_buffer_di_youpin": replay_fee_hurdle(
            preds_nnls, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.68, min_pred_net=0.022,
            use_turnover_buffer=True, switch_buffer=0.012,
            di_map=di_map, di_threshold=avg_di,
        ),
        "super_hurdle_buffer_di_buff": replay_fee_hurdle(
            preds_super, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=True, min_prob=0.70, min_pred_net=0.026,
            use_turnover_buffer=True, switch_buffer=0.015,
            di_map=di_map, di_threshold=avg_di,
        ),
    }

    # 最新截至今日全量训练，生成 4 大家族冠军实时 Top-15 推荐（附 DI 异常检测）
    latest_date = max(prices.keys())
    live_idx_by_item: dict[str, int] = {}
    for i in range(len(ids)):
        live_idx_by_item[str(ids[i])] = i
    live_items = sorted(live_idx_by_item.keys())
    live_idxs = np.array([live_idx_by_item[k] for k in live_items], dtype=np.int64)
    full_tr = has_lbl & (lends <= latest_date)

    live_di = DissimilarityIndexGate(threshold_quantile=0.95).fit(X_all[full_tr])
    di_live_vals, di_live_ok = live_di.score(X_all[live_idxs])
    z_live = fit_predict_zoo_fold(
        X_all[full_tr], ds[full_tr], fwd[full_tr], exc[full_tr], y_up[full_tr],
        X_all[live_idxs], ds[live_idxs], horizon=horizon, backends=backends, include_catboost_rank=True,
    )
    final_w = nnls_weights_log[-1] if nnls_weights_log else {}
    sup_live = z_live.get("ens_super_diverse", np.zeros(len(live_items)))
    trio_live = z_live.get("ens_rank_trio", sup_live)

    picks = []
    for pos, iid in enumerate(live_items):
        picks.append({
            "item_id": iid,
            "as_of_date": str(ds[live_idxs[pos]]),
            "last_price": round(float(panel["price"][live_idxs[pos]]), 2),
            "super_z": round(float(sup_live[pos]), 3),
            "rank_trio_z": round(float(trio_live[pos]), 3),
            "di_score": round(float(di_live_vals[pos]), 3),
            "di_is_ood": not bool(di_live_ok[pos]),
            "safe_candidate": bool(di_live_ok[pos] and sup_live[pos] >= 1.2),
        })
    picks.sort(key=lambda r: (r["safe_candidate"], r["super_z"]), reverse=True)

    rep = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "latest_market_date": latest_date,
        "n_features": len(FEATURE_NAMES),
        "di_gate": live_di.summary(),
        "nnls_weights_last": final_w,
        "account_replay": replay,
        "live_top15": picks[:15],
        "live_safe_count": sum(1 for r in picks if r["safe_candidate"]),
        "live_ood_count": sum(1 for r in picks if r["di_is_ood"]),
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return rep
