"""跨周期共识堆叠与 Bagging/CatBoost 排序变体架构（Multi-Horizon Consensus Stack）。

对标 GitHub 量化开源方案：
  - `yupoet/aurumq-rl` & `Iva5858/stock_model_tester`（多周期 3d/7d/14d/21d 协同预测）
  - `catboost/benchmarks/ranking`（CatBoost 对称树 `QuerySoftMax` vs `YetiRank` vs `QueryRMSE`）
  - `sklearn.ensemble.ExtraTreesRegressor`（Bagging 家族，与 Boosting/MLP 低相关互补）

核心假设（严格因果、零前视，每一周期均使用各自的 `label_end_date < test_start` 清除隔离带！）：
  单一 7d 标签包含大量短期插针与择时噪音；同时训练 `3d / 7d / 14d / 21d` 四个独立周期专家头，
  再做横截面 Z-score 共识融合，有望筛选出**真正跨周期持续修复**的高胜率标的并抬高 `ICIR` 与 `Top-20` 净收益。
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

from .config import DATA_DIR
from .costs import sell_fee_only_model
from .data import MarketRecord
from .panel_ml import (
    FEATURE_NAMES,
    _mature_training_rows,
    _spearman_corr,
    build_panel_matrix,
    detect_ml_backends,
)
from .quant_upgrades import (
    build_lambdarank_groups_and_labels,
    compute_afml_sample_weights,
    cross_sectional_zscore,
)
from .real_data import load_real_kline_dataset


REPORT_FILE = DATA_DIR / "multi_horizon_benchmark.json"


def _compute_forward_excess_for_horizon(
    grouped: dict[str, list[MarketRecord]],
    horizon: int,
) -> dict[tuple[str, str], tuple[float, float, str]]:
    """按 `(date, item_id)` 预计算指定周期 `horizon` 的 `(fwd_log_ret, excess_ret, label_end_date)`。"""
    raw: dict[str, list[tuple[str, float, str]]] = defaultdict(list)
    for iid, recs in grouped.items():
        if len(recs) <= horizon + 1:
            continue
        recs_s = sorted(recs, key=lambda r: r.date)
        closes = np.array([max(1e-6, float(r.price)) for r in recs_s], dtype=np.float64)
        log_p = np.log(closes)
        n = len(recs_s)
        for i in range(0, n - horizon):
            ds = recs_s[i].date.isoformat()
            end_ds = recs_s[i + horizon].date.isoformat()
            raw[ds].append((iid, float(log_p[i + horizon] - log_p[i]), end_ds))

    out: dict[tuple[str, str], tuple[float, float, str]] = {}
    for ds, rows in raw.items():
        mean_r = float(np.mean([x[1] for x in rows]))
        for iid, fr, end_ds in rows:
            out[(ds, iid)] = (fr, fr - mean_r, end_ds)
    return out


def align_horizon_targets(
    dates: np.ndarray,
    items: np.ndarray,
    lookup: dict[tuple[str, str], tuple[float, float, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将预计算的某周期标签严格对齐到主面板 `(dates, items)` 行顺序。"""
    n = len(dates)
    fwd = np.zeros(n, dtype=np.float64)
    exc = np.zeros(n, dtype=np.float64)
    end_d = np.full(n, "", dtype=object)
    valid = np.zeros(n, dtype=bool)
    for i in range(n):
        hit = lookup.get((str(dates[i])[:10], str(items[i])))
        if hit is not None:
            fwd[i] = hit[0]
            exc[i] = hit[1]
            end_d[i] = hit[2]
            valid[i] = True
    return fwd, exc, end_d, valid


def fit_predict_multi_horizon_fold(
    X_tr: np.ndarray,
    dates_tr: np.ndarray,
    targets_by_hz: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    X_te: np.ndarray,
    dates_te: np.ndarray,
    test_start_date: str,
    *,
    backends: dict[str, str | None] | None = None,
    include_catboost: bool = True,
    horizons: tuple[int, ...] = (3, 7, 14, 21),
) -> dict[str, np.ndarray]:
    """在单折内为每个周期严格用各自成熟的样本（`label_end_date < test_start_date`）训练专家头。"""
    bk = backends if backends is not None else detect_ml_backends()
    preds: dict[str, np.ndarray] = {}

    lgb_hz_keys: list[str] = []
    cat_hz_keys: list[str] = []

    for hz in horizons:
        fwd_h, exc_h, end_h, valid_h = targets_by_hz[hz]
        # 严格杜绝跨周期前视泄漏：21d 标签必须在测试窗口开始前已经彻底走完！
        mature = valid_h & _mature_training_rows(end_h, test_start_date)
        if mature.sum() < 150:
            continue
        Xh = X_tr[mature]
        dh = dates_tr[mature]
        eh = exc_h[mature]
        wh = compute_afml_sample_weights(dh, horizon=hz, half_life_days=90.0)
        ord_, grp, rel = build_lambdarank_groups_and_labels(dh, eh, n_bins=5)

        if bk.get("lightgbm") and len(grp) >= 10:
            import lightgbm as lgb

            rk = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=200,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=40,
                reg_alpha=1.0,
                reg_lambda=2.0,
                n_jobs=-1,
                random_state=42 + hz,
                verbose=-1,
            )
            rk.fit(Xh[ord_], rel, group=grp, sample_weight=wh[ord_])
            k_name = f"lgb_rank_h{hz}"
            preds[k_name] = cross_sectional_zscore(rk.predict(X_te), dates_te)
            lgb_hz_keys.append(k_name)

        if include_catboost and bk.get("catboost") and len(grp) >= 10:
            from catboost import CatBoostRanker, Pool

            gids = np.repeat(np.arange(len(grp), dtype=np.int32), grp)
            yq = rel.astype(np.float64) / 4.0
            pool = Pool(data=Xh[ord_], label=yq, group_id=gids, weight=wh[ord_])
            cbr = CatBoostRanker(
                loss_function="QuerySoftMax",
                iterations=240,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=5.0,
                random_seed=42 + hz,
                verbose=0,
                allow_writing_files=False,
                thread_count=-1,
            )
            cbr.fit(pool)
            c_name = f"cat_qsm_h{hz}"
            preds[c_name] = cross_sectional_zscore(cbr.predict(X_te), dates_te)
            cat_hz_keys.append(c_name)

        # 仅在主周期 7d 上额外测试 Bagging 家族（ExtraTrees）与 CatBoost YetiRank / QueryRMSE
        if hz == 7:
            et = ExtraTreesRegressor(
                n_estimators=160,
                max_depth=12,
                min_samples_leaf=25,
                max_features=0.6,
                n_jobs=-1,
                random_state=42,
            )
            et.fit(Xh, np.clip(eh, -0.5, 0.5), sample_weight=wh)
            preds["extratrees_bag_h7"] = cross_sectional_zscore(et.predict(X_te), dates_te)

            if include_catboost and bk.get("catboost") and len(grp) >= 10:
                from catboost import CatBoostRanker, Pool

                gids = np.repeat(np.arange(len(grp), dtype=np.int32), grp)
                yq = rel.astype(np.float64) / 4.0
                pool = Pool(data=Xh[ord_], label=yq, group_id=gids, weight=wh[ord_])
                for loss_name, tag in (("YetiRank", "cat_yetirank_h7"), ("QueryRMSE", "cat_qrmse_h7")):
                    try:
                        cm = CatBoostRanker(
                            loss_function=loss_name,
                            iterations=240,
                            learning_rate=0.05,
                            depth=6,
                            l2_leaf_reg=5.0,
                            random_seed=42,
                            verbose=0,
                            allow_writing_files=False,
                            thread_count=-1,
                        )
                        cm.fit(pool)
                        preds[tag] = cross_sectional_zscore(cm.predict(X_te), dates_te)
                    except Exception:
                        continue

    # 构造跨周期共识融合（偏重 7d/14d 主周期）
    def _w_blend(keys: list[str]) -> np.ndarray | None:
        if not keys:
            return None
        wmap = {"h3": 0.15, "h7": 0.35, "h14": 0.30, "h21": 0.20}
        ws = []
        arrs = []
        for k in keys:
            suffix = k.split("_")[-1]
            ws.append(wmap.get(suffix, 0.25))
            arrs.append(preds[k])
        ws_arr = np.asarray(ws, dtype=np.float64)
        ws_arr = ws_arr / float(ws_arr.sum())
        return cross_sectional_zscore(sum(ws_arr[i] * arrs[i] for i in range(len(arrs))), dates_te)

    lgb_mh = _w_blend(lgb_hz_keys)
    if lgb_mh is not None:
        preds["ens_lgb_multi_hz"] = lgb_mh
    cat_mh = _w_blend(cat_hz_keys)
    if cat_mh is not None:
        preds["ens_cat_multi_hz"] = cat_mh

    # 超级跨周期多家族共识：LGB多周期 + Cat多周期 + YetiRank/QRMSE + ExtraTrees Bagging
    sup_parts: list[tuple[float, np.ndarray]] = []
    if lgb_mh is not None:
        sup_parts.append((0.35, lgb_mh))
    if cat_mh is not None:
        sup_parts.append((0.35, cat_mh))
    if "cat_yetirank_h7" in preds:
        sup_parts.append((0.10, preds["cat_yetirank_h7"]))
    if "cat_qrmse_h7" in preds:
        sup_parts.append((0.10, preds["cat_qrmse_h7"]))
    if "extratrees_bag_h7" in preds:
        sup_parts.append((0.10, preds["extratrees_bag_h7"]))
    if sup_parts:
        wtot = sum(w for w, _ in sup_parts)
        preds["ens_multi_hz_champion"] = cross_sectional_zscore(
            sum((w / wtot) * a for w, a in sup_parts), dates_te
        )
    return preds


def run_multi_horizon_benchmark(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    horizons: tuple[int, ...] = (3, 7, 14, 21),
    eval_horizon: int = 7,
    n_folds: int = 3,
    top_k: int = 20,
    include_catboost: bool = True,
    save_path: Path | None = REPORT_FILE,
) -> dict[str, Any]:
    """严格 Purged Walk-Forward 评估跨周期共识堆叠 vs CatBoost 排序家族 vs ExtraTrees Bagging。"""
    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    backends = detect_ml_backends()
    panel = build_panel_matrix(grouped, horizon=eval_horizon, min_history=60, include_live_tail=False)
    m = panel["has_label"]
    X = panel["X"][m]
    dates = panel["dates"][m]
    items = panel["items"][m]
    fwd_eval = panel["fwd_ret"][m]
    y_tb_eval = panel["y_tb"][m]

    hz_lookups = {hz: _compute_forward_excess_for_horizon(grouped, hz) for hz in horizons}
    aligned = {hz: align_horizon_targets(dates, items, hz_lookups[hz]) for hz in horizons}

    uniq_d = sorted(set(dates.tolist()))
    test_start = max(int(len(uniq_d) * 0.55), max(horizons) + 30)
    fold_len = max(12, (len(uniq_d) - test_start) // n_folds)
    cm_b = sell_fee_only_model("buff")
    cm_y = sell_fee_only_model("youpin")
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for f in range(n_folds):
        t_lo = test_start + f * fold_len
        t_hi = len(uniq_d) if f == n_folds - 1 else min(len(uniq_d), t_lo + fold_len)
        if t_lo >= len(uniq_d):
            break
        test_start_d = uniq_d[t_lo]
        te_m = (dates >= test_start_d) & (dates <= uniq_d[t_hi - 1])
        # 训练候选行先取早于 test_start_d 的行，内部每个周期再严格按自身 label_end_date < test_start_d 二次清除
        tr_m = dates < test_start_d
        if tr_m.sum() < 500 or te_m.sum() < 50:
            continue

        tr_targets = {hz: (a[tr_m], b[tr_m], c[tr_m], d[tr_m]) for hz, (a, b, c, d) in aligned.items()}
        pred_map = fit_predict_multi_horizon_fold(
            X[tr_m], dates[tr_m], tr_targets, X[te_m], dates[te_m], test_start_d,
            backends=backends, include_catboost=include_catboost, horizons=horizons,
        )
        te_d, te_f, te_t = dates[te_m], fwd_eval[te_m], y_tb_eval[te_m]
        te_mkt = float(np.expm1(te_f).mean())
        for mname, sc in pred_map.items():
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
                scores[mname]["net_buff_20"].append(cm_b.net_return(g, eval_horizon))
                scores[mname]["net_youpin_20"].append(cm_y.net_return(g, eval_horizon))
                scores[mname]["excess_vs_mkt"].append(g - te_mkt)
                scores[mname]["tb_win"].append(float(np.mean(tb_w)))

    leaderboard = []
    for mname, d in scores.items():
        ic_m = float(np.mean(d["rank_ic"])) if d["rank_ic"] else 0.0
        ic_s = float(np.mean(d["ic_std"])) if d["ic_std"] else 1.0
        leaderboard.append({
            "model": mname,
            "rank_ic": round(ic_m, 4),
            "icir": round(ic_m / max(ic_s, 1e-6), 3),
            "top20_gross": round(float(np.mean(d["gross_20"])), 4),
            "top20_net_buff": round(float(np.mean(d["net_buff_20"])), 4),
            "top20_net_youpin": round(float(np.mean(d["net_youpin_20"])), 4),
            "excess_vs_mkt": round(float(np.mean(d["excess_vs_mkt"])), 4),
            "tb_win_rate": round(float(np.mean(d["tb_win"])), 4),
        })
    leaderboard.sort(key=lambda r: (r["rank_ic"], r["top20_net_youpin"]), reverse=True)

    rep = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "eval_horizon": eval_horizon,
        "horizons": list(horizons),
        "n_features": len(FEATURE_NAMES),
        "total_panel_rows": int(X.shape[0]),
        "leaderboard": leaderboard,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return rep
