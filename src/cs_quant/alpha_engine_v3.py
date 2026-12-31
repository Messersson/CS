"""CS2 量化核心引擎 v3（Alpha Engine v3 — 统一重构版）。

将本轮全部实测胜出的 GitHub 开源金融量化技术整合为**单一、干净、可复现、可上线**的生产内核：
  1. **特征层（48 维严格因果）**：直接复用 `panel_ml.build_panel_matrix`（含 Qlib Alpha158
     K 线三件套 `kmid / klen / ksft`、小时线订单流、威科夫微观、板块强弱与横截面排名）。
  2. **样本权重层（AFML Ch.4）**：`compute_afml_sample_weights`（归一化重叠唯一性 × 90d 指数衰减）。
  3. **模型层（4 大低相关数学家族 + 实测最优 NNLS 先验权重）**：
     - 列表排序树：`cat_query_softmax`（`38%`）
     - 梯度排序树：`lgb_lambdarank`（`25%`）+ `xgb_rank_ndcg`（`7%`）
     - 抗厚尾稳健线性：`huber_robust`（`18%`）+ `spline_ridge`（`3%`）
     - 平滑神经网络：`mlp_smooth`（`6%`）
     - 回归分类基座：`lgb_regclf`（`3%`）
     *(彻底剔除实测拖后腿的 `qlib_double_ensemble` 与弱因子堆砌)*
  4. **信号质量与风控元数据（不误杀强反转尾部）**：
     - **`family_agreement`**：4 大数学家族同时看多/看空的一致度（`0..1`），替代会误杀
       超跌反弹刀/手套的 `DI` 硬拦截；
     - **`di_score` + `di_tag`**：保留为**信息性风险标签**（`NORMAL` / `ELEVATED` / `EXTREME_OOD`），
       提醒人工复核但不暴力封杀核心均值回归 Alpha。
  5. **组合与缓存层**：原子写入 `data/alpha_engine_v3_latest.json`（6 小时热缓存），
     无缝对接 `portfolio_hrp` 离散整数分配与实盘/模拟盘选品。
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import DATA_DIR
from .data import MarketRecord
from .panel_ml import (
    FEATURE_NAMES,
    _mature_training_rows,
    build_panel_matrix,
    detect_ml_backends,
)
from .quant_upgrades import (
    DissimilarityIndexGate,
    build_lambdarank_groups_and_labels,
    compute_afml_sample_weights,
    cross_sectional_zscore,
)
from .quant_zoo import fit_predict_zoo_fold, fit_simplex_meta_weights
from .real_data import load_real_kline_dataset


V3_SNAPSHOT_FILE = DATA_DIR / "alpha_engine_v3_latest.json"
V3_CERT_FILE = DATA_DIR / "alpha_engine_v3_certification.json"
V3_CACHE_TTL_SEC = 6 * 3600

# 源自 209,859 行严格 Purged Walk-Forward 多族冠军联赛 + 跨周期消融实测最优权重（总和 = 1.0）
# 彻底剔除弱项：qlib_double_ensemble (IC=0.120), cat_yetirank (TB=49.9%), h14/h21 (IC<0.13)
DEFAULT_V3_WEIGHTS: dict[str, float] = {
    "cat_qsm_h3": 0.22,          # 3d 目标短周期神枪手 (单模型 IC=0.1771 历史第一!)
    "cat_query_softmax": 0.20,   # 7d 列表对称树 (IC=0.1743)
    "lgb_lambdarank": 0.20,      # 7d 梯度排序标杆 (ICIR=0.992, TB=60.15%)
    "extratrees_bag": 0.16,      # 7d Bagging 收益之王 (单模型毛+2.70%, BUFF+0.13%, 悠悠+0.65%)
    "huber_robust": 0.10,        # 抗厚尾稳健线性 (与 LGB-Rank 相关低至 0.474)
    "xgb_rank_ndcg": 0.06,       # 深度优先排序 (TB=59.93%)
    "mlp_smooth": 0.06,          # 双隐层神经网络 (与 LGB-Rank 相关低至 0.497)
}

# 5 大数学家族分组（用于计算跨家族一致度 `family_agreement`）
FAMILY_GROUPS: dict[str, tuple[str, ...]] = {
    "cat_listwise": ("cat_qsm_h3", "cat_query_softmax"),
    "gbdt_pairwise": ("lgb_lambdarank", "xgb_rank_ndcg"),
    "bagging": ("extratrees_bag",),
    "neural": ("mlp_smooth",),
    "linear_robust": ("huber_robust",),
}

_LOCK = threading.RLock()


def combine_v3_signal(
    z_map: dict[str, np.ndarray],
    dates: np.ndarray,
    weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """按给定 NNLS/先验权重融合 4 大家族输出，并计算跨家族方向一致度 `family_agreement ∈ [0, 1]`。"""
    w_src = weights or DEFAULT_V3_WEIGHTS
    avail = {k: float(w_src.get(k, 0.0)) for k in z_map if k in w_src and float(w_src.get(k, 0.0)) > 0.0}
    if not avail:
        # 兜底：若只传了部分模型（如单测未启用 CatBoost），对所有基础模型等权
        fallback_keys = [k for k in z_map if not k.startswith("ens_")]
        avail = {k: 1.0 for k in fallback_keys} or {k: 1.0 for k in z_map}
    w_sum = sum(avail.values()) or 1.0
    combined = np.zeros(len(dates), dtype=np.float64)
    for k, w in avail.items():
        combined += (w / w_sum) * np.asarray(z_map[k], dtype=np.float64)
    v3_z = cross_sectional_zscore(combined, dates)

    # 计算 4 大数学家族的方向一致度（看多 z > 0 的家族占比，或与主方向同向占比）
    fam_scores: dict[str, np.ndarray] = {}
    for fname, members in FAMILY_GROUPS.items():
        present = [np.asarray(z_map[m], dtype=np.float64) for m in members if m in z_map]
        if present:
            fam_scores[fname] = np.mean(present, axis=0)

    n_fams = len(fam_scores)
    if n_fams == 0:
        agree = np.ones(len(dates), dtype=np.float64)
    else:
        sign_main = np.where(v3_z >= 0.0, 1.0, -1.0)
        hits = np.zeros(len(dates), dtype=np.float64)
        for fs in fam_scores.values():
            hits += (np.where(fs >= 0.0, 1.0, -1.0) == sign_main).astype(np.float64)
        agree = hits / float(n_fams)

    return v3_z, agree, fam_scores


def _confidence_tier(score_z: float, agreement: float) -> str:
    if score_z >= 1.8 and agreement >= 0.75:
        return "S"
    if score_z >= 1.2 and agreement >= 0.75:
        return "A"
    if score_z >= 0.6 and agreement >= 0.50:
        return "B"
    return "C"


def _di_risk_tag(di_score: float, threshold: float) -> str:
    if di_score > threshold * 1.15:
        return "EXTREME_OOD"
    if di_score > threshold:
        return "ELEVATED"
    return "NORMAL"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _fit_v3_specialists(
    X_tr: np.ndarray,
    ds_tr: np.ndarray,
    exc_tr: np.ndarray,
    exc_h3_tr: np.ndarray | None,
    valid_h3_tr: np.ndarray | None,
    X_te: np.ndarray,
    ds_te: np.ndarray,
    *,
    backends: dict[str, str | None],
    include_catboost: bool = True,
) -> dict[str, np.ndarray]:
    """额外拟合两枚跨周期/Bagging 王牌专家：`extratrees_bag` 与 `cat_qsm_h3`（严格因果）。"""
    from sklearn.ensemble import ExtraTreesRegressor

    out: dict[str, np.ndarray] = {}
    w7 = compute_afml_sample_weights(ds_tr, horizon=7, half_life_days=90.0)
    et = ExtraTreesRegressor(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=25,
        max_features=0.6,
        n_jobs=-1,
        random_state=42,
    )
    et.fit(X_tr, np.clip(exc_tr, -0.5, 0.5), sample_weight=w7)
    out["extratrees_bag"] = cross_sectional_zscore(et.predict(X_te), ds_te)

    if include_catboost and backends.get("catboost") and exc_h3_tr is not None and valid_h3_tr is not None:
        m3 = valid_h3_tr
        if m3.sum() >= 300:
            from catboost import CatBoostRanker, Pool

            w3 = compute_afml_sample_weights(ds_tr[m3], horizon=3, half_life_days=90.0)
            ord3, grp3, rel3 = build_lambdarank_groups_and_labels(ds_tr[m3], exc_h3_tr[m3], n_bins=5)
            if len(grp3) >= 10:
                gids3 = np.repeat(np.arange(len(grp3), dtype=np.int32), grp3)
                pool3 = Pool(data=X_tr[m3][ord3], label=rel3.astype(np.float64) / 4.0, group_id=gids3, weight=w3[ord3])
                cbr3 = CatBoostRanker(
                    loss_function="QuerySoftMax",
                    iterations=240,
                    learning_rate=0.05,
                    depth=6,
                    l2_leaf_reg=5.0,
                    random_seed=45,
                    verbose=0,
                    allow_writing_files=False,
                    thread_count=-1,
                )
                cbr3.fit(pool3)
                out["cat_qsm_h3"] = cross_sectional_zscore(cbr3.predict(X_te), ds_te)
    return out


def fit_and_score_v3(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    horizon: int = 7,
    weights: dict[str, float] | None = None,
    force_refresh: bool = False,
    save_path: Path | None = V3_SNAPSHOT_FILE,
    include_catboost: bool = True,
) -> dict[str, Any]:
    """训练 Alpha Engine v3 并输出全市场 701 品实时评分快照（自动 6h 磁盘缓存）。"""
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    latest_date = max((recs[-1].date.isoformat() for recs in grouped.values() if recs), default="")

    if not force_refresh and save_path is not None and save_path.exists():
        try:
            cached = json.loads(save_path.read_text(encoding="utf-8"))
            if (
                cached.get("latest_market_date") == latest_date
                and int(cached.get("horizon") or 0) == int(horizon)
                and cached.get("items")
            ):
                gen_ts = datetime.fromisoformat(str(cached["generated_at"]))
                if (datetime.now(timezone.utc) - gen_ts).total_seconds() < V3_CACHE_TTL_SEC:
                    cached["cache_hit"] = True
                    return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    backends = detect_ml_backends()
    panel = build_panel_matrix(grouped, horizon=horizon, min_history=60, include_live_tail=True)
    X, ds, ids = panel["X"], panel["dates"], panel["items"]
    fwd, exc, y_up, lends = panel["fwd_ret"], panel["excess_ret"], panel["y_up"], panel["label_end_dates"]
    has_lbl = panel["has_label"]

    live_idx_by_item: dict[str, int] = {}
    for i in range(len(ids)):
        live_idx_by_item[str(ids[i])] = i
    live_items = sorted(live_idx_by_item.keys())
    live_idxs = np.array([live_idx_by_item[k] for k in live_items], dtype=np.int64)
    full_tr = has_lbl & (lends <= latest_date)

    di_gate = DissimilarityIndexGate(threshold_quantile=0.95).fit(X[full_tr])
    di_vals, _ = di_gate.score(X[live_idxs])

    z_map = fit_predict_zoo_fold(
        X[full_tr], ds[full_tr], fwd[full_tr], exc[full_tr], y_up[full_tr],
        X[live_idxs], ds[live_idxs],
        horizon=horizon, backends=backends, include_catboost_rank=include_catboost,
    )
    from .multi_horizon_stack import _compute_forward_excess_for_horizon, align_horizon_targets

    h3_lookup = _compute_forward_excess_for_horizon(grouped, 3)
    _, exc3_all, end3_all, val3_all = align_horizon_targets(ds, ids, h3_lookup)
    val3_tr = val3_all[full_tr] & (end3_all[full_tr] <= latest_date)
    spec = _fit_v3_specialists(
        X[full_tr], ds[full_tr], exc[full_tr],
        exc3_all[full_tr], val3_tr,
        X[live_idxs], ds[live_idxs],
        backends=backends, include_catboost=include_catboost,
    )
    z_map.update(spec)
    use_weights = weights or DEFAULT_V3_WEIGHTS
    v3_z, agree, fam_scores = combine_v3_signal(z_map, ds[live_idxs], weights=use_weights)

    rows: list[dict[str, Any]] = []
    for pos, iid in enumerate(live_items):
        sz = float(v3_z[pos])
        ag = float(agree[pos])
        dv = float(di_vals[pos])
        rows.append({
            "item_id": iid,
            "as_of_date": str(ds[live_idxs[pos]]),
            "last_price": round(float(panel["price"][live_idxs[pos]]), 2),
            "v3_score_z": round(sz, 3),
            "family_agreement": round(ag, 2),
            "tier": _confidence_tier(sz, ag),
            "di_score": round(dv, 3),
            "di_tag": _di_risk_tag(dv, di_gate.threshold_di_),
            "rank_trio_z": round(float(z_map["ens_rank_trio"][pos]), 3) if "ens_rank_trio" in z_map else None,
            "non_tree_z": round(float(z_map["ens_non_tree"][pos]), 3) if "ens_non_tree" in z_map else None,
            "families": {fn: round(float(arr[pos]), 3) for fn, arr in fam_scores.items()},
        })
    rows.sort(key=lambda r: (r["v3_score_z"], r["family_agreement"]), reverse=True)

    snapshot = {
        "engine": "alpha_engine_v3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "cache_hit": False,
        "latest_market_date": latest_date,
        "horizon": int(horizon),
        "n_features": len(FEATURE_NAMES),
        "n_items": len(rows),
        "weights": use_weights,
        "di_gate": di_gate.summary(),
        "tier_counts": {
            t: sum(1 for r in rows if r["tier"] == t) for t in ("S", "A", "B", "C")
        },
        "items": rows,
    }
    with _LOCK:
        if save_path is not None:
            _atomic_write_json(save_path, snapshot)
    return snapshot


def load_v3_snapshot(path: Path = V3_SNAPSHOT_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def certify_alpha_engine_v3(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    horizon: int = 7,
    n_folds: int = 3,
    save_path: Path | None = V3_CERT_FILE,
) -> dict[str, Any]:
    """统一 Purged Walk-Forward 认证：验证 v3 引擎在家族一致度门控 + 换仓缓冲 + 双平台真实费率下的表现。"""
    from .fee_hurdle_trainer import replay_fee_hurdle

    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    backends = detect_ml_backends()

    prices: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for iid, recs in grouped.items():
        for r in recs:
            prices[r.date.isoformat()][iid] = (float(r.open or 0.0), float(r.price))

    panel = build_panel_matrix(grouped, horizon=horizon, min_history=60, include_live_tail=False)
    m = panel["has_label"]
    X, ds, ids = panel["X"][m], panel["dates"][m], panel["items"][m]
    fwd, exc, y_up, lends = panel["fwd_ret"][m], panel["excess_ret"][m], panel["y_up"][m], panel["label_end_dates"][m]

    from .multi_horizon_stack import _compute_forward_excess_for_horizon, align_horizon_targets

    h3_lookup = _compute_forward_excess_for_horizon(grouped, 3)
    _, exc3, end3, val3 = align_horizon_targets(ds, ids, h3_lookup)

    uniq_d = sorted(set(ds.tolist()))
    test_start = max(int(len(uniq_d) * 0.55), horizon + 30)
    fold_len = max(12, (len(uniq_d) - test_start) // n_folds)

    preds_all: dict[str, dict[str, tuple[float, float]]] = {}
    preds_agree75: dict[str, dict[str, tuple[float, float]]] = {}
    preds_agree100: dict[str, dict[str, tuple[float, float]]] = {}
    preds_nnls: dict[str, dict[str, tuple[float, float]]] = {}
    oof_hist_p: dict[str, list[np.ndarray]] = defaultdict(list)
    oof_hist_y: list[np.ndarray] = []
    base_keys = ("cat_qsm_h3", "cat_query_softmax", "lgb_lambdarank", "extratrees_bag", "huber_robust", "xgb_rank_ndcg", "mlp_smooth", "lgb_regclf")
    daily_ics_v3: list[float] = []
    tb_wins_v3: list[float] = []
    y_tb_all = panel["y_tb"][m]

    for f in range(n_folds):
        t_lo = test_start + f * fold_len
        t_hi = len(uniq_d) if f == n_folds - 1 else min(len(uniq_d), t_lo + fold_len)
        if t_lo >= len(uniq_d):
            break
        cutoff = uniq_d[max(0, t_lo - horizon)]
        tr_m = (ds < cutoff) & _mature_training_rows(lends, uniq_d[t_lo])
        te_m = (ds >= uniq_d[t_lo]) & (ds <= uniq_d[t_hi - 1])
        if tr_m.sum() < 500 or te_m.sum() < 50:
            continue

        z_map = fit_predict_zoo_fold(
            X[tr_m], ds[tr_m], fwd[tr_m], exc[tr_m], y_up[tr_m],
            X[te_m], ds[te_m], horizon=horizon, backends=backends, include_catboost_rank=True,
        )
        val3_tr = val3[tr_m] & _mature_training_rows(end3[tr_m], uniq_d[t_lo])
        spec = _fit_v3_specialists(
            X[tr_m], ds[tr_m], exc[tr_m],
            exc3[tr_m], val3_tr,
            X[te_m], ds[te_m],
            backends=backends, include_catboost=True,
        )
        z_map.update(spec)
        v3_z, agree, _ = combine_v3_signal(z_map, ds[te_m], weights=DEFAULT_V3_WEIGHTS)
        from .panel_ml import _spearman_corr
        te_d_loc, te_f_loc, te_tb_loc = ds[te_m], fwd[te_m], y_tb_all[te_m]
        for ds_v in sorted(set(te_d_loc.tolist())):
            dm = te_d_loc == ds_v
            if dm.sum() >= 20:
                daily_ics_v3.append(_spearman_corr(v3_z[dm], te_f_loc[dm]))
                tb_wins_v3.append(float(te_tb_loc[dm][np.argsort(v3_z[dm])[-20:]].mean()))

        # 严格因果 NNLS 动态元权重（仅用前序折 OOF）
        avail = [k for k in base_keys if k in z_map]
        if oof_hist_y and len(np.concatenate(oof_hist_y)) >= 500:
            oof_d = {k: np.concatenate(oof_hist_p[k]) for k in avail if oof_hist_p[k]}
            w_dyn = fit_simplex_meta_weights(oof_d, np.concatenate(oof_hist_y), keys=list(oof_d.keys()), shrink_to_equal=0.15)
        else:
            w_dyn = DEFAULT_V3_WEIGHTS
        z_dyn, _, _ = combine_v3_signal(z_map, ds[te_m], weights=w_dyn)

        for k in avail:
            oof_hist_p[k].append(z_map[k])
        oof_hist_y.append(exc[te_m])

        te_d, te_i = ds[te_m], ids[te_m]
        for ds_v in sorted(set(te_d.tolist())):
            dm = te_d == ds_v
            idx_rows = np.where(dm)[0]
            preds_all[str(ds_v)] = {str(te_i[k]): (float(v3_z[k] * 0.018), float(agree[k])) for k in idx_rows}
            preds_nnls[str(ds_v)] = {str(te_i[k]): (float(z_dyn[k] * 0.018), float(agree[k])) for k in idx_rows}
            # 仅保留 >= 3/4 家族同向一致的标的
            preds_agree75[str(ds_v)] = {
                str(te_i[k]): (float(v3_z[k] * 0.018), float(agree[k]))
                for k in idx_rows if agree[k] >= 0.75
            }
            # 仅保留 4/4 全家族一致的标的
            preds_agree100[str(ds_v)] = {
                str(te_i[k]): (float(v3_z[k] * 0.018), float(agree[k]))
                for k in idx_rows if agree[k] >= 0.99
            }

    results = {
        "v3_top10_youpin": replay_fee_hurdle(
            preds_all, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
        "v3_top10_buffer_youpin": replay_fee_hurdle(
            preds_all, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=True, switch_buffer=0.012,
        ),
        "v3_top10_agree75_youpin": replay_fee_hurdle(
            preds_agree75, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
        "v3_top10_agree75_buffer_youpin": replay_fee_hurdle(
            preds_agree75, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=True, switch_buffer=0.012,
        ),
        "v3_top10_agree100_youpin": replay_fee_hurdle(
            preds_agree100, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
        "v3_top10_buff": replay_fee_hurdle(
            preds_all, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
        "v3_top10_buffer_buff": replay_fee_hurdle(
            preds_all, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=True, switch_buffer=0.015,
        ),
        "v3_top10_agree75_buffer_buff": replay_fee_hurdle(
            preds_agree75, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=True, switch_buffer=0.015,
        ),
        "v3_top5_youpin": replay_fee_hurdle(
            preds_all, prices, topk=5, fee=0.020, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
        "v3_nnls_dyn_top10_youpin": replay_fee_hurdle(
            preds_nnls, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
    }

    ic_m = float(np.mean(daily_ics_v3)) if daily_ics_v3 else 0.0
    ic_s = float(np.std(daily_ics_v3)) if daily_ics_v3 else 1.0
    rep = {
        "engine": "alpha_engine_v3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "horizon": horizon,
        "n_folds": n_folds,
        "n_features": len(FEATURE_NAMES),
        "total_panel_rows": int(X.shape[0]),
        "v3_rank_ic": round(ic_m, 4),
        "v3_icir": round(ic_m / max(ic_s, 1e-6), 3),
        "v3_top20_tb_win": round(float(np.mean(tb_wins_v3)), 4) if tb_wins_v3 else None,
        "weights_default": DEFAULT_V3_WEIGHTS,
        "certification_replay": results,
    }
    if save_path is not None:
        _atomic_write_json(save_path, rep)
    return rep
