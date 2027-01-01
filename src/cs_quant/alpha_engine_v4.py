"""CS2 量化核心引擎 v4（Alpha Engine v4 — 短周期神枪手 + 真实可成交流动性版）。

基于 Alpha Engine v3 实测的两项关键洞察继续重构升级：
  1. **深挖短周期超跌均值回归发现**：
     在 `multi_horizon_stack` 实测中，`cat_qsm_h3`（3d 目标训练、预测 7d）单模型 `IC=0.1771`
     击败 7d/14d/21d 全线。本引擎进一步系统评测 **短周期专家群 `h2 / h3 / h5 / h7`**：
       - `cat_qsm_h2` / `cat_qsm_h3` / `cat_qsm_h5` / `cat_qsm_h7`（对称树列表式排序）
       - `lgb_rank_h3` / `lgb_rank_h7`（梯度排序标杆）
       - `et_bag_h3` / `et_bag_h7`（Bagging 家族收益之王）
       - `huber_h7`（抗极端插针低相关线性）
  2. **真实可成交流动性硬约束（告别 ¥0.89 不可执行纸面富贵）**：
     实盘回放与推荐池同步引入 **`price >= min_price`（默认 `¥20.0`）** 流动性过滤，
     同时给出 **全池 vs 可成交池（`≥¥20`）** 双口径真实对比，确保每一笔回放都真正买得进、卖得出！
  3. **多随机种子稳定化（Multi-Seed Bagging，对标 Kaggle Jane Street / Optiver）**：
     核心 `CatBoost QuerySoftMax (h3/h7)` 支持双种子均值输出，降低单种子切分方差。
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import RobustScaler

from .alpha_engine_v3 import _atomic_write_json
from .config import DATA_DIR
from .costs import sell_fee_only_model
from .data import MarketRecord
from .multi_horizon_stack import _compute_forward_excess_for_horizon, align_horizon_targets
from .panel_ml import (
    FEATURE_NAMES,
    _mature_training_rows,
    _spearman_corr,
    build_panel_matrix,
    detect_ml_backends,
)
from .quant_upgrades import (
    DissimilarityIndexGate,
    build_lambdarank_groups_and_labels,
    compute_afml_sample_weights,
    cross_sectional_zscore,
)
from .real_data import load_real_kline_dataset


V4_REPORT_FILE = DATA_DIR / "alpha_engine_v4_benchmark.json"
V4_SNAPSHOT_FILE = DATA_DIR / "alpha_engine_v4_latest.json"


def _fit_cat_qsm(
    X_tr: np.ndarray,
    ds_tr: np.ndarray,
    exc_tr: np.ndarray,
    X_te: np.ndarray,
    ds_te: np.ndarray,
    *,
    horizon: int,
    seeds: tuple[int, ...] = (42,),
) -> np.ndarray | None:
    from catboost import CatBoostRanker, Pool

    w = compute_afml_sample_weights(ds_tr, horizon=horizon, half_life_days=90.0)
    ord_, grp, rel = build_lambdarank_groups_and_labels(ds_tr, exc_tr, n_bins=5)
    if len(grp) < 10:
        return None
    gids = np.repeat(np.arange(len(grp), dtype=np.int32), grp)
    pool = Pool(data=X_tr[ord_], label=rel.astype(np.float64) / 4.0, group_id=gids, weight=w[ord_])

    preds = []
    for sd in seeds:
        cbr = CatBoostRanker(
            loss_function="QuerySoftMax",
            iterations=240,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=sd,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        cbr.fit(pool)
        preds.append(cross_sectional_zscore(cbr.predict(X_te), ds_te))
    return cross_sectional_zscore(np.mean(preds, axis=0), ds_te)


def _fit_lgb_rank(
    X_tr: np.ndarray,
    ds_tr: np.ndarray,
    exc_tr: np.ndarray,
    X_te: np.ndarray,
    ds_te: np.ndarray,
    *,
    horizon: int,
    seed: int = 42,
) -> np.ndarray | None:
    import lightgbm as lgb

    w = compute_afml_sample_weights(ds_tr, horizon=horizon, half_life_days=90.0)
    ord_, grp, rel = build_lambdarank_groups_and_labels(ds_tr, exc_tr, n_bins=5)
    if len(grp) < 10:
        return None
    rk = lgb.LGBMRanker(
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
        random_state=seed,
        verbose=-1,
    )
    rk.fit(X_tr[ord_], rel, group=grp, sample_weight=w[ord_])
    return cross_sectional_zscore(rk.predict(X_te), ds_te)


def _fit_et_bag(
    X_tr: np.ndarray,
    ds_tr: np.ndarray,
    exc_tr: np.ndarray,
    X_te: np.ndarray,
    ds_te: np.ndarray,
    *,
    horizon: int,
    seed: int = 42,
) -> np.ndarray:
    w = compute_afml_sample_weights(ds_tr, horizon=horizon, half_life_days=90.0)
    et = ExtraTreesRegressor(
        n_estimators=180,
        max_depth=12,
        min_samples_leaf=25,
        max_features=0.6,
        n_jobs=-1,
        random_state=seed,
    )
    et.fit(X_tr, np.clip(exc_tr, -0.5, 0.5), sample_weight=w)
    return cross_sectional_zscore(et.predict(X_te), ds_te)


def _fit_huber_scaled(
    X_tr: np.ndarray,
    ds_tr: np.ndarray,
    exc_tr: np.ndarray,
    X_te: np.ndarray,
    ds_te: np.ndarray,
    *,
    horizon: int,
) -> np.ndarray:
    w = compute_afml_sample_weights(ds_tr, horizon=horizon, half_life_days=90.0)
    scaler = RobustScaler()
    X_s = np.clip(scaler.fit_transform(np.nan_to_num(X_tr, nan=0.0)), -4.0, 4.0)
    X_te_s = np.clip(scaler.transform(np.nan_to_num(X_te, nan=0.0)), -4.0, 4.0)
    model = HuberRegressor(alpha=80.0, epsilon=1.35, max_iter=500)
    model.fit(X_s, np.clip(exc_tr, -0.5, 0.5), sample_weight=w)
    return cross_sectional_zscore(model.predict(X_te_s), ds_te)


def fit_predict_v4_fold(
    X_tr: np.ndarray,
    ds_tr: np.ndarray,
    targets_by_hz: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    X_te: np.ndarray,
    ds_te: np.ndarray,
    test_start_date: str,
    *,
    backends: dict[str, str | None] | None = None,
    include_catboost: bool = True,
    multi_seed: bool = True,
) -> dict[str, np.ndarray]:
    """训练 Alpha Engine v4 短周期神枪手专家群，返回标准化预测字典（严格逐周期清除）。"""
    bk = backends if backends is not None else detect_ml_backends()
    preds: dict[str, np.ndarray] = {}
    seeds = (42, 2026) if multi_seed else (42,)

    for hz in (2, 3, 5, 7):
        if hz not in targets_by_hz:
            continue
        exc_h, end_h, val_h = targets_by_hz[hz]
        mature = val_h & _mature_training_rows(end_h, test_start_date)
        if mature.sum() < 150:
            continue
        Xh, dh, eh = X_tr[mature], ds_tr[mature], exc_h[mature]

        if include_catboost and bk.get("catboost"):
            cs = seeds if hz in (3, 7) else (42 + hz,)
            p_cat = _fit_cat_qsm(Xh, dh, eh, X_te, ds_te, horizon=hz, seeds=cs)
            if p_cat is not None:
                preds[f"cat_qsm_h{hz}"] = p_cat

        if bk.get("lightgbm") and hz in (3, 7):
            p_lgb = _fit_lgb_rank(Xh, dh, eh, X_te, ds_te, horizon=hz, seed=42 + hz)
            if p_lgb is not None:
                preds[f"lgb_rank_h{hz}"] = p_lgb

        if hz in (3, 7):
            preds[f"et_bag_h{hz}"] = _fit_et_bag(Xh, dh, eh, X_te, ds_te, horizon=hz, seed=42 + hz)

        if hz == 7:
            preds["huber_h7"] = _fit_huber_scaled(Xh, dh, eh, X_te, ds_te, horizon=7)

    # 短周期 sniper 融合（CatBoost h2+h3+h5 + LGB h3 + ET h3）
    def _blend(weight_map: dict[str, float]) -> np.ndarray | None:
        parts = [(w, preds[k]) for k, w in weight_map.items() if k in preds]
        if not parts:
            return None
        ws = sum(w for w, _ in parts)
        return cross_sectional_zscore(sum((w / ws) * a for w, a in parts), ds_te)

    cat_short = _blend({"cat_qsm_h2": 0.25, "cat_qsm_h3": 0.45, "cat_qsm_h5": 0.30})
    if cat_short is not None:
        preds["ens_cat_short"] = cat_short

    # v4 核心融合：短周期 CatBoost 神枪手 + 7d 多家族稳定锚点 + 双周期 Bagging 收益之王 + Huber 抗厚尾
    v4_core = _blend({
        "cat_qsm_h2": 0.08,
        "cat_qsm_h3": 0.22,
        "cat_qsm_h5": 0.10,
        "cat_qsm_h7": 0.12,
        "lgb_rank_h3": 0.10,
        "lgb_rank_h7": 0.12,
        "et_bag_h3": 0.08,
        "et_bag_h7": 0.10,
        "huber_h7": 0.08,
    })
    if v4_core is not None:
        preds["alpha_v4_core"] = v4_core

    return preds


def run_v4_executable_benchmark(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    n_folds: int = 3,
    min_price: float = 20.0,
    save_report: Path | None = V4_REPORT_FILE,
    save_snapshot: Path | None = V4_SNAPSHOT_FILE,
) -> dict[str, Any]:
    """运行真实可成交流动性约束（price >= ¥20）下的 v4 严格 Purged Walk-Forward 认证与全池快照。"""
    from .fee_hurdle_trainer import replay_fee_hurdle

    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    backends = detect_ml_backends()

    prices_map: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for iid, recs in grouped.items():
        for r in recs:
            prices_map[r.date.isoformat()][iid] = (float(r.open or 0.0), float(r.price))

    panel = build_panel_matrix(grouped, horizon=7, min_history=60, include_live_tail=True)
    X_all, ds, ids, px_arr = panel["X"], panel["dates"], panel["items"], panel["price"]
    fwd7, tb7, end7, has_lbl = panel["fwd_ret"], panel["y_tb"], panel["label_end_dates"], panel["has_label"]

    aligned_hz: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for hz in (2, 3, 5, 7):
        lk = _compute_forward_excess_for_horizon(grouped, hz)
        _, eh, endh, vh = align_horizon_targets(ds, ids, lk)
        aligned_hz[hz] = (eh, endh, vh)

    uniq_d = sorted(set(ds[has_lbl].tolist()))
    test_start = max(int(len(uniq_d) * 0.55), 37)
    fold_len = max(12, (len(uniq_d) - test_start) // n_folds)
    cm_b, cm_y = sell_fee_only_model("buff"), sell_fee_only_model("youpin")

    scores_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    scores_liq: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    replay_v4_all: dict[str, dict[str, tuple[float, float]]] = {}
    replay_v4_liq: dict[str, dict[str, tuple[float, float]]] = {}
    replay_v4_mid: dict[str, dict[str, tuple[float, float]]] = {}

    for f in range(n_folds):
        t_lo = test_start + f * fold_len
        t_hi = len(uniq_d) if f == n_folds - 1 else min(len(uniq_d), t_lo + fold_len)
        if t_lo >= len(uniq_d):
            break
        test_start_d = uniq_d[t_lo]
        te_m = has_lbl & (ds >= test_start_d) & (ds <= uniq_d[t_hi - 1])
        tr_m = has_lbl & (ds < test_start_d)
        if tr_m.sum() < 500 or te_m.sum() < 50:
            continue

        tr_t = {hz: (a[tr_m], b[tr_m], c[tr_m]) for hz, (a, b, c) in aligned_hz.items()}
        pmap = fit_predict_v4_fold(
            X_all[tr_m], ds[tr_m], tr_t, X_all[te_m], ds[te_m], test_start_d,
            backends=backends, include_catboost=True, multi_seed=True,
        )
        te_d, te_i, te_f, te_t, te_p = ds[te_m], ids[te_m], fwd7[te_m], tb7[te_m], px_arr[te_m]

        for mname, sc in pmap.items():
            for bucket, mask_extra in ((scores_all, np.ones(len(sc), dtype=bool)), (scores_liq, te_p >= min_price)):
                d_ics, g20, tbw = [], [], []
                for ds_v in sorted(set(te_d.tolist())):
                    dm = (te_d == ds_v) & mask_extra
                    if dm.sum() < 20:
                        continue
                    d_ics.append(_spearman_corr(sc[dm], te_f[dm]))
                    top = np.argsort(sc[dm])[-20:]
                    g20.append(float(np.expm1(te_f[dm][top]).mean()))
                    tbw.append(float(te_t[dm][top].mean()))
                if d_ics:
                    bucket[mname]["rank_ic"].append(float(np.mean(d_ics)))
                    bucket[mname]["ic_std"].append(float(np.std(d_ics)))
                if g20:
                    g = float(np.mean(g20))
                    bucket[mname]["gross_20"].append(g)
                    bucket[mname]["net_buff_20"].append(cm_b.net_return(g, 7))
                    bucket[mname]["net_youpin_20"].append(cm_y.net_return(g, 7))
                    bucket[mname]["tb_win"].append(float(np.mean(tbw)))

        if "alpha_v4_core" in pmap:
            av4 = pmap["alpha_v4_core"]
            for ds_v in sorted(set(te_d.tolist())):
                dm = te_d == ds_v
                ix = np.where(dm)[0]
                replay_v4_all[str(ds_v)] = {str(te_i[k]): (float(av4[k] * 0.018), 0.7) for k in ix}
                replay_v4_liq[str(ds_v)] = {str(te_i[k]): (float(av4[k] * 0.018), 0.7) for k in ix if te_p[k] >= min_price}
                replay_v4_mid[str(ds_v)] = {str(te_i[k]): (float(av4[k] * 0.018), 0.7) for k in ix if 50.0 <= te_p[k] <= 2500.0}

    def _summarize(bucket: dict[str, dict[str, list[float]]]) -> list[dict[str, Any]]:
        rows = []
        for mname, d in bucket.items():
            ic_m = float(np.mean(d["rank_ic"])) if d["rank_ic"] else 0.0
            ic_s = float(np.mean(d["ic_std"])) if d["ic_std"] else 1.0
            rows.append({
                "model": mname,
                "rank_ic": round(ic_m, 4),
                "icir": round(ic_m / max(ic_s, 1e-6), 3),
                "top20_gross": round(float(np.mean(d["gross_20"])), 4),
                "top20_net_buff": round(float(np.mean(d["net_buff_20"])), 4),
                "top20_net_youpin": round(float(np.mean(d["net_youpin_20"])), 4),
                "tb_win_rate": round(float(np.mean(d["tb_win"])), 4),
            })
        rows.sort(key=lambda r: (r["rank_ic"], r["top20_net_youpin"]), reverse=True)
        return rows

    account_replay = {
        "v4_all_top10_youpin": replay_fee_hurdle(replay_v4_all, prices_map, topk=10, fee=0.020, slip=0.002, use_hurdle_gate=False, use_turnover_buffer=False),
        "v4_liq20_top10_youpin": replay_fee_hurdle(replay_v4_liq, prices_map, topk=10, fee=0.020, slip=0.002, use_hurdle_gate=False, use_turnover_buffer=False),
        "v4_liq20_top10_buff": replay_fee_hurdle(replay_v4_liq, prices_map, topk=10, fee=0.025, slip=0.002, use_hurdle_gate=False, use_turnover_buffer=False),
        "v4_liq20_top10_buf_youpin": replay_fee_hurdle(replay_v4_liq, prices_map, topk=10, fee=0.020, slip=0.002, use_hurdle_gate=False, use_turnover_buffer=True, switch_buffer=0.012),
        "v4_mid50_2500_top10_youpin": replay_fee_hurdle(replay_v4_mid, prices_map, topk=10, fee=0.020, slip=0.002, use_hurdle_gate=False, use_turnover_buffer=False),
        "v4_mid50_2500_top10_buff": replay_fee_hurdle(replay_v4_mid, prices_map, topk=10, fee=0.025, slip=0.002, use_hurdle_gate=False, use_turnover_buffer=False),
    }

    report = {
        "engine": "alpha_engine_v4",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "min_price_filter": min_price,
        "n_features": len(FEATURE_NAMES),
        "leaderboard_all_items": _summarize(scores_all),
        "leaderboard_liquid_ge20": _summarize(scores_liq),
        "account_replay": account_replay,
    }
    if save_report is not None:
        _atomic_write_json(save_report, report)

    # 全量重训输出最新可成交（>= ¥20）Top-20 快照
    latest_date = max(prices_map.keys())
    live_idx_by_item: dict[str, int] = {}
    for i in range(len(ids)):
        live_idx_by_item[str(ids[i])] = i
    live_items = sorted(live_idx_by_item.keys())
    live_idxs = np.array([live_idx_by_item[k] for k in live_items], dtype=np.int64)
    full_tr = has_lbl & (ds < latest_date)
    tr_t_full = {hz: (a[full_tr], b[full_tr], c[full_tr]) for hz, (a, b, c) in aligned_hz.items()}
    di_gate = DissimilarityIndexGate(threshold_quantile=0.95).fit(X_all[full_tr])
    di_live, _ = di_gate.score(X_all[live_idxs])

    live_pmap = fit_predict_v4_fold(
        X_all[full_tr], ds[full_tr], tr_t_full, X_all[live_idxs], ds[live_idxs], latest_date,
        backends=backends, include_catboost=True, multi_seed=True,
    )
    av4_live = live_pmap.get("alpha_v4_core", np.zeros(len(live_items)))
    cat_s_live = live_pmap.get("ens_cat_short", av4_live)
    snap_rows = []
    for pos, iid in enumerate(live_items):
        px = float(px_arr[live_idxs[pos]])
        snap_rows.append({
            "item_id": iid,
            "as_of_date": str(ds[live_idxs[pos]]),
            "last_price": round(px, 2),
            "v4_score_z": round(float(av4_live[pos]), 3),
            "cat_short_z": round(float(cat_s_live[pos]), 3),
            "di_score": round(float(di_live[pos]), 3),
            "executable_ge20": px >= min_price,
            "sweet_spot_50_2500": 50.0 <= px <= 2500.0,
        })
    snap_rows.sort(key=lambda r: r["v4_score_z"], reverse=True)
    snap = {
        "engine": "alpha_engine_v4",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "latest_market_date": latest_date,
        "min_price_filter": min_price,
        "n_items": len(snap_rows),
        "top20_executable": [r for r in snap_rows if r["executable_ge20"]][:20],
        "top15_sweet_spot": [r for r in snap_rows if r["sweet_spot_50_2500"]][:15],
        "items": snap_rows,
    }
    if save_snapshot is not None:
        _atomic_write_json(save_snapshot, snap)

    return {"report": report, "snapshot_top10_exec": snap["top20_executable"][:10], "snapshot_top10_sweet": snap["top15_sweet_spot"][:10]}
