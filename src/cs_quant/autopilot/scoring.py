"""AI 托管面板数据预处理、无前视引擎拟合与全池打分。"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean
from typing import Any

from ..curve_microstructure import get_real_panel_context
from ..data import MarketRecord
from ..direction_model import _build_segment_daily, _item_segment, _precompute_item_features
from .config import AutopilotConfig, item_matches_focus

_PANEL_DATA_CACHE: dict[tuple[int, int, str], tuple[float, dict[str, Any]]] = {}


def _prepare_panel_data(
    grouped: dict[str, list[MarketRecord]],
) -> dict[str, Any]:
    """多线程 + 内存缓存 + 向量化预计算所有标的每日 17 维黄金特征与 30 日波动率。"""
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor

    items = sorted(k for k, v in grouped.items() if len(v) >= 60)
    if not items:
        return {
            "items": [],
            "dates": [],
            "feat_rows_by_item": {},
            "feat_by_date_item": defaultdict(dict),
            "vol_by_date_item": defaultdict(dict),
            "rec_by_date_item": defaultdict(dict),
            "close_by_date_item": defaultdict(dict),
            "mkt_daily": {},
        }
    total_rows = sum(len(grouped[iid]) for iid in items)
    max_d = max((grouped[iid][-1].date.isoformat() for iid in items if grouped[iid]), default="")
    ckey = (len(items), total_rows, max_d)
    now = time.monotonic()
    hit = _PANEL_DATA_CACHE.get(ckey)
    if hit is not None and (now - hit[0]) < 300.0:
        return hit[1]

    sub_grouped = {iid: sorted(grouped[iid], key=lambda r: r.date) for iid in items}

    ctx = get_real_panel_context()
    mkt_daily = ctx.get("mkt_daily") or {}
    bell_daily = ctx.get("bell_daily") or {}
    all_dates = sorted({r.date for recs in sub_grouped.values() for r in recs})
    overlap = sum(1 for d in all_dates if d in mkt_daily)
    if not mkt_daily or overlap < max(10, len(all_dates) // 2):
        # 兜底：若面板缓存为空或日期不重合（例如单测传入合成数据），本地计算市场等权收益
        price_at = {iid: {r.date: r.price for r in recs} for iid, recs in sub_grouped.items()}
        mkt_daily = {}
        for i in range(1, len(all_dates)):
            d0, d1 = all_dates[i - 1], all_dates[i]
            rs = [
                math.log(price_at[iid][d1] / price_at[iid][d0])
                for iid in items
                if d0 in price_at[iid] and d1 in price_at[iid] and price_at[iid][d0] > 0
            ]
            mkt_daily[d1] = mean(rs) if rs else 0.0
        bell_daily = dict(mkt_daily)

    seg_maps = _build_segment_daily(sub_grouped)

    def _compute_one(iid: str) -> tuple[str, list[MarketRecord], list[tuple[date, float, list[float]]], list[tuple[date, float]]]:
        import numpy as np

        recs = sub_grouped[iid]
        seg_d = seg_maps.get(_item_segment(iid), mkt_daily)
        rows = _precompute_item_features(recs, mkt_daily, bell_daily, seg_d)
        n = len(recs)
        vols: list[tuple[date, float]] = []
        if n > 20:
            prices = np.fromiter((float(r.price) for r in recs), dtype=float, count=n)
            lrs = np.zeros(n, dtype=float)
            lrs[1:] = np.log(np.maximum(prices[1:], 1e-9) / np.maximum(prices[:-1], 1e-9))
            cs1 = np.empty(n + 1, dtype=float)
            cs2 = np.empty(n + 1, dtype=float)
            cs1[0] = 0.0
            cs2[0] = 0.0
            np.cumsum(lrs, out=cs1[1:])
            np.cumsum(lrs * lrs, out=cs2[1:])
            idx = np.arange(20, n)
            lo = np.maximum(1, idx - 29)
            cnt = (idx - lo + 1).astype(float)
            s1 = cs1[idx + 1] - cs1[lo]
            s2 = cs2[idx + 1] - cs2[lo]
            var = np.maximum(0.0, (s2 - (s1 * s1) / cnt) / np.maximum(cnt - 1.0, 1.0))
            v_arr = np.clip(np.sqrt(var), 0.006, 0.15).tolist()
            vols = [(recs[20 + k].date, float(v_arr[k])) for k in range(len(v_arr))]
        return iid, recs, rows, vols

    results = [_compute_one(iid) for iid in items]

    feat_rows_by_item: dict[str, list[tuple[date, float, list[float]]]] = {}
    feat_by_date_item: dict[date, dict[str, list[float]]] = defaultdict(dict)
    vol_by_date_item: dict[date, dict[str, float]] = defaultdict(dict)
    rec_by_date_item: dict[date, dict[str, MarketRecord]] = defaultdict(dict)
    close_by_date_item: dict[date, dict[str, float]] = defaultdict(dict)
    all_dates_set: set[date] = set()

    for iid, recs, rows, vols in results:
        for r in recs:
            rec_by_date_item[r.date][iid] = r
            close_by_date_item[r.date][iid] = float(r.price)
            all_dates_set.add(r.date)
        feat_rows_by_item[iid] = rows
        for d, _, fv in rows:
            feat_by_date_item[d][iid] = fv
        for d, v in vols:
            vol_by_date_item[d][iid] = v

    panel_out = {
        "items": items,
        "dates": sorted(all_dates_set),
        "feat_rows_by_item": feat_rows_by_item,
        "feat_by_date_item": feat_by_date_item,
        "vol_by_date_item": vol_by_date_item,
        "rec_by_date_item": rec_by_date_item,
        "close_by_date_item": close_by_date_item,
        "mkt_daily": mkt_daily,
    }
    if len(_PANEL_DATA_CACHE) > 4:
        _PANEL_DATA_CACHE.clear()
    _PANEL_DATA_CACHE[ckey] = (time.monotonic(), panel_out)
    return panel_out


def _fit_engines_as_of(
    panel: dict[str, Any],
    as_of: date,
    horizon: int,
    engine: str,
    *,
    calibration_state_path: Path | None = None,
) -> dict[str, Any] | None:
    """严格因果训练：仅使用目标日 ``d_end <= as_of`` 的历史样本。

    v1.23.0 起校准证据改用「滚动时间外样本（walk-forward OOF）」：
      - 基础集成模型按扩展窗口多折训练：每折只用该折起始日之前已结束的标签，
        验证折做 purge（验证样本起始日 >= 训练集最后标签结束日），避免同 bar 泄漏；
      - 收集各折样本外原始概率（覆盖约 5~6 个月、跨越 bull/side/bear 多种市场状态），
        用于拟合 Platt / 时间衰减 Platt / 按状态分层 Platt，并在最后一段按日期分组
        且 purge 的 holdout 上比较 Brier，只有确实改善才启用（否则 method="none"）；
      - 最终生产模型用全部截至 ``as_of`` 的样本重训（校准证据来自折外预测，
        不再占用最后 20% 样本做单一留出）。
    小样本面板（<400 条）自动退回旧的 80/20 留出切分 + 单折校准。

    v1.24.0：
      - 新增市场广度状态 ``breadth``（近 5 日上涨标的占比 weak/mid/strong），作为
        ``state_variants={"breadth": ...}`` 候选参与择优（真实数据 holdout Brier
        0.2192，优于趋势分层的 0.2311 与原始分 0.2539）；
      - 传入 ``calibration_state_path`` 时，通过 ``calibration_registry`` 把本次候选与
        已持久化的线上校准器在同一 OOF holdout 上做冠军/挑战者比较，仅当显著更优才晋级。
    """
    import os
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    fit_h = 3 if horizon <= 4 else (7 if horizon <= 10 else 14)
    dated: list[tuple[date, date, list[float], int, float]] = []

    for rows_i in panel["feat_rows_by_item"].values():
        limit = len(rows_i) - fit_h
        # 采样步长 = 预测视界：同一标的相邻标签不再共享未来窗口（消除重叠样本导致的伪独立）
        for idx in range(0, limit, fit_h):
            d_start, p0, f_vec = rows_i[idx]
            d_end, p1, _ = rows_i[idx + fit_h]
            if d_end > as_of:
                break
            if p0 <= 0 or p1 <= 0:
                continue
            ret = math.log(p1 / p0)
            dated.append((d_start, d_end, f_vec, 1 if p1 > p0 else 0, max(-0.35, min(0.35, ret))))

    if len(dated) < 150 or len({row[3] for row in dated}) < 2:
        return None

    dated.sort(key=lambda row: row[1])
    et_jobs = min(8, max(2, (os.cpu_count() or 4) // 2))

    def _fit_classifiers(rows: list[tuple[date, date, list[float], int, float]]) -> dict[str, Any]:
        X_fold = np.asarray([r[2] for r in rows], dtype=float)
        y_fold = np.asarray([r[3] for r in rows], dtype=int)
        sc_fold = StandardScaler().fit(X_fold)
        Xs_fold = np.clip(sc_fold.transform(X_fold), -4.0, 4.0)
        return {
            "scaler": sc_fold,
            "lr": LogisticRegression(C=0.05, class_weight="balanced", max_iter=500).fit(Xs_fold, y_fold),
            "hgb": HistGradientBoostingClassifier(
                max_iter=60,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=max(30, len(X_fold) // 80),
                l2_regularization=10.0,
                class_weight="balanced",
                random_state=42,
            ).fit(X_fold, y_fold),
            "et": ExtraTreesClassifier(
                n_estimators=70,
                max_depth=6,
                min_samples_leaf=max(20, len(X_fold) // 100),
                class_weight="balanced",
                random_state=42,
                n_jobs=et_jobs,
            ).fit(X_fold, y_fold),
        }

    def _raw_probs(
        art: dict[str, Any],
        rows: list[tuple[date, date, list[float], int, float]],
        dw: dict[str, float],
    ) -> "np.ndarray":
        X_pred = np.asarray([r[2] for r in rows], dtype=float)
        Xs_pred = np.clip(art["scaler"].transform(X_pred), -4.0, 4.0)
        return (
            float(dw["lr"]) * art["lr"].predict_proba(Xs_pred)[:, 1]
            + float(dw["hgb"]) * art["hgb"].predict_proba(X_pred)[:, 1]
            + float(dw["et"]) * art["et"].predict_proba(X_pred)[:, 1]
        )

    from ..auto_optimizer import get_active_direction_weights
    from ..probability_calibration import (
        classify_breadth,
        compute_market_breadth,
        compute_market_regimes,
        identity_calibration,
        select_calibrator,
    )

    regimes_by_date = compute_market_regimes(panel.get("mkt_daily") or {})
    breadth_values = compute_market_breadth(
        panel.get("close_by_date_item") or {}, panel.get("dates") or []
    )
    breadth_states = {d: classify_breadth(v) for d, v in breadth_values.items()}
    dw = get_active_direction_weights("real")

    # ---- 1) 滚动时间外样本（walk-forward OOF），仅方向类引擎 ----
    oof_rows: list[tuple[date, date, float, int]] = []
    oof_folds = 0
    oof_failed_folds = 0
    if engine in {"direction_stack", "blend"} and len(dated) >= 400:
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
                while cut < n_dates:
                    block_end = min(n_dates, cut + block)
                    block_start = unique_end_dates[cut]
                    block_stop = unique_end_dates[block_end] if block_end < n_dates else None
                    fold_train = [row for row in dated if row[1] < block_start]
                    if len(fold_train) >= 300 and len({row[3] for row in fold_train}) >= 2:
                        # purge：验证样本起始日必须 >= 训练集最后标签结束日
                        last_train_end = fold_train[-1][1]
                        fold_eval = [
                            row
                            for row in dated
                            if row[1] >= block_start
                            and (block_stop is None or row[1] < block_stop)
                            and row[0] >= last_train_end
                        ]
                        if len(fold_eval) >= 30:
                            try:
                                art = _fit_classifiers(fold_train)
                                probs = _raw_probs(art, fold_eval, dw)
                                oof_rows.extend(
                                    (row[0], row[1], float(p), row[3]) for row, p in zip(fold_eval, probs)
                                )
                                oof_folds += 1
                            except Exception:
                                oof_failed_folds += 1
                    cut = block_end

    calibration_source = "none"
    holdout_cal_rows: list[tuple[date, date, list[float], int, float]] = []
    purge_boundary: date | None = None
    if oof_folds >= 2 and len(oof_rows) >= 300:
        calibration_source = "walk_forward_oof"
        train_rows = dated  # 最终生产模型使用全部截至 as_of 的样本
    else:
        if engine in {"direction_stack", "blend"} and len(dated) >= 300:
            split = int(len(dated) * 0.8)
            boundary = dated[split - 1][1]
            purged_cal = [row for row in dated[split:] if row[0] >= boundary]
            if len(purged_cal) >= 60:
                train_rows = dated[:split]
                holdout_cal_rows = purged_cal
                purge_boundary = boundary
            else:
                train_rows = dated
        else:
            train_rows = dated
        calibration_source = "holdout_split" if holdout_cal_rows else "none"

    # ---- 2) 最终生产模型（全部截至 as_of 的样本） ----
    X = np.asarray([row[2] for row in train_rows], dtype=float)
    y_c = np.asarray([row[3] for row in train_rows], dtype=int)
    scaler = StandardScaler().fit(X)
    Xs = np.clip(scaler.transform(X), -4.0, 4.0)

    X_all = np.asarray([row[2] for row in dated], dtype=float)
    y_r_all = np.asarray([row[4] for row in dated], dtype=float)
    Xs_all = np.clip(scaler.transform(X_all), -4.0, 4.0)

    if calibration_source == "walk_forward_oof":
        cal_sample_count = len(oof_rows)
        cal_min_start = min(r[0] for r in oof_rows).isoformat()
        cal_max_end = max(r[1] for r in oof_rows).isoformat()
    elif holdout_cal_rows:
        cal_sample_count = len(holdout_cal_rows)
        cal_min_start = min(row[0] for row in holdout_cal_rows).isoformat()
        cal_max_end = max(row[1] for row in holdout_cal_rows).isoformat()
    else:
        cal_sample_count = 0
        cal_min_start = None
        cal_max_end = None

    bundle: dict[str, Any] = {
        "as_of": as_of.isoformat(),
        "horizon_anchor": fit_h,
        "train_samples": len(train_rows),
        "total_samples": len(dated),
        "calibration_samples": cal_sample_count,
        "calibration_source": calibration_source,
        "oof_folds": oof_folds if calibration_source == "walk_forward_oof" else 0,
        "oof_failed_folds": oof_failed_folds,
        "label_stride": fit_h,
        "calibration_purged": bool(cal_sample_count),
        "purge_boundary": purge_boundary.isoformat() if purge_boundary else None,
        "calibration_min_start": cal_min_start,
        "calibration_max_end": cal_max_end,
        "market_regimes": regimes_by_date,
        "market_breadth": breadth_states,
        "market_breadth_values": breadth_values,
        "scaler": scaler,
        "engine": engine,
    }

    tasks: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        if engine in {"direction_stack", "blend"}:
            tasks["lr"] = pool.submit(
                lambda: LogisticRegression(C=0.05, class_weight="balanced", max_iter=500).fit(Xs, y_c)
            )
            tasks["hgb"] = pool.submit(
                lambda: HistGradientBoostingClassifier(
                    max_iter=60,
                    max_depth=3,
                    learning_rate=0.05,
                    min_samples_leaf=max(30, len(X) // 80),
                    l2_regularization=10.0,
                    class_weight="balanced",
                    random_state=42,
                ).fit(X, y_c)
            )
            tasks["et"] = pool.submit(
                lambda: ExtraTreesClassifier(
                    n_estimators=70,
                    max_depth=6,
                    min_samples_leaf=max(20, len(X) // 100),
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=et_jobs,
                ).fit(X, y_c)
            )
        if engine in {"wyckoff_panel", "blend"}:
            tasks["ridge"] = pool.submit(lambda: Ridge(alpha=120.0).fit(Xs_all, y_r_all))
        for key, fut in tasks.items():
            bundle[key] = fut.result()

    # ---- 3) 概率校准（状态分层：趋势/广度 + 时间衰减，仅当 OOF holdout Brier 改善才启用） ----
    calibrator: dict[str, Any] = identity_calibration("insufficient_samples")
    regime_counts: dict[str, int] = {}
    if calibration_source == "walk_forward_oof":
        try:
            cal_scores = [r[2] for r in oof_rows]
            cal_labels = [r[3] for r in oof_rows]
            cal_dates = [r[0] for r in oof_rows]
            cal_ends = [r[1] for r in oof_rows]
            cal_regimes = [regimes_by_date.get(r[0], "unknown") for r in oof_rows]
            cal_breadth = [breadth_states.get(r[0], "unknown") for r in oof_rows]
            regime_counts = {reg: cal_regimes.count(reg) for reg in sorted(set(cal_regimes))}
            calibrator = select_calibrator(
                cal_scores,
                cal_labels,
                dates=cal_dates,
                regimes=cal_regimes,
                state_variants={"breadth": cal_breadth},
                label_end_dates=cal_ends,
            )
            if calibration_state_path is not None:
                try:
                    from ..calibration_registry import resolve_active_calibrator

                    oof_states = [
                        {
                            "trend": regimes_by_date.get(r[0], "unknown"),
                            "breadth": breadth_states.get(r[0], "unknown"),
                        }
                        for r in oof_rows
                    ]
                    resolved = resolve_active_calibrator(
                        calibration_state_path,
                        engine=engine,
                        horizon=horizon,
                        new_calibrator=calibrator,
                        scores=cal_scores,
                        labels=cal_labels,
                        dates=cal_dates,
                        label_end_dates=cal_ends,
                        states=oof_states,
                    )
                    bundle["calibration_candidate"] = {
                        "method": calibrator.get("method"),
                        "selected_candidate": calibrator.get("selected_candidate"),
                        "state_key": calibrator.get("state_key"),
                        "brier_cal": calibrator.get("brier_cal"),
                        "brier_raw": calibrator.get("brier_raw"),
                    }
                    calibrator = resolved["calibrator"]
                    bundle["calibration_version"] = resolved["version"]
                    bundle["calibration_decision"] = resolved["decision"]
                    bundle["calibration_decision_reason"] = resolved.get("reason")
                    bundle["calibration_holdout"] = resolved.get("holdout")
                except Exception:
                    bundle["calibration_decision"] = "registry_error"
        except Exception:
            calibrator = identity_calibration("calibration_failed")
    elif holdout_cal_rows and "lr" in bundle:
        try:
            p_cal = _raw_probs(
                {"scaler": scaler, "lr": bundle["lr"], "hgb": bundle["hgb"], "et": bundle["et"]},
                holdout_cal_rows,
                dw,
            )
            cal_dates = [row[0] for row in holdout_cal_rows]
            cal_regimes = [regimes_by_date.get(row[0], "unknown") for row in holdout_cal_rows]
            cal_breadth = [breadth_states.get(row[0], "unknown") for row in holdout_cal_rows]
            regime_counts = {reg: cal_regimes.count(reg) for reg in sorted(set(cal_regimes))}
            calibrator = select_calibrator(
                p_cal.tolist(),
                [row[3] for row in holdout_cal_rows],
                dates=cal_dates,
                regimes=cal_regimes,
                state_variants={"breadth": cal_breadth},
                label_end_dates=[row[1] for row in holdout_cal_rows],
            )
        except Exception:
            calibrator = identity_calibration("calibration_failed")
    bundle["regime_counts"] = regime_counts
    bundle["calibrator"] = calibrator
    return bundle


def _score_universe(
    bundle: dict[str, Any] | None,
    panel: dict[str, Any],
    as_of: date,
) -> dict[str, dict[str, float | str]]:
    """批量为当日所有可交易饰品打分，输出概率、期望收益及综合交易分。"""
    if bundle is None:
        return {}
    import numpy as np

    feat_map = panel["feat_by_date_item"].get(as_of) or {}
    if not feat_map:
        return {}
    items = sorted(feat_map)
    X = np.asarray([feat_map[iid] for iid in items], dtype=float)
    Xs = np.clip(bundle["scaler"].transform(X), -4.0, 4.0)
    engine = bundle["engine"]

    p_up_raw_arr = np.full(len(items), 0.5)
    p_up = np.full(len(items), 0.5)
    p_lr_arr = np.full(len(items), 0.5)
    p_hgb_arr = np.full(len(items), 0.5)
    p_et_arr = np.full(len(items), 0.5)
    exp_ret = np.zeros(len(items))

    regime = str((bundle.get("market_regimes") or {}).get(as_of, "unknown"))
    breadth_label = str((bundle.get("market_breadth") or {}).get(as_of, "unknown"))
    breadth_value = (bundle.get("market_breadth_values") or {}).get(as_of)
    cal_state = {"trend": regime, "breadth": breadth_label}
    if "lr" in bundle:
        from ..auto_optimizer import get_active_direction_weights

        dw = get_active_direction_weights("real")
        p_lr_arr = bundle["lr"].predict_proba(Xs)[:, 1]
        p_hgb_arr = bundle["hgb"].predict_proba(X)[:, 1]
        p_et_arr = bundle["et"].predict_proba(X)[:, 1]
        p_up_raw_arr = dw["lr"] * p_lr_arr + dw["hgb"] * p_hgb_arr + dw["et"] * p_et_arr
        calibrator = bundle.get("calibrator") or {}
        if calibrator.get("method") in {"platt", "isotonic"}:
            from ..probability_calibration import apply_calibration

            p_up = np.asarray(
                [apply_calibration(float(x), calibrator, regime=cal_state) for x in p_up_raw_arr],
                dtype=float,
            )
        else:
            p_up = p_up_raw_arr
    if "ridge" in bundle:
        exp_ret = bundle["ridge"].predict(Xs)

    _cal = bundle.get("calibrator") or {}
    cal_method = str(_cal.get("method") or "none")
    if cal_method in {"platt", "isotonic"} and _cal.get("stratified"):
        state_key = str(_cal.get("state_key") or "trend")
        cal_method = f"{cal_method}_{'breadth' if state_key == 'breadth' else 'regime'}"
    out: dict[str, dict[str, Any]] = {}
    vol_map = panel["vol_by_date_item"].get(as_of) or {}
    for i, iid in enumerate(items):
        p_raw = float(p_up_raw_arr[i])
        p = float(p_up[i])
        er = float(exp_ret[i])
        fv = feat_map[iid]
        vol = float(vol_map.get(iid, 0.025))
        if engine == "direction_stack":
            edge = p - 0.5
        elif engine == "wyckoff_panel":
            # 期望对数收益映射到概率空间便于统一阈值展示
            edge = max(-0.35, min(0.35, er * 2.5))
            p = max(0.05, min(0.95, 0.5 + edge))
            p_raw = p
        else:  # blend: 方向与收益期望同向时加分，反向时压制
            e_dir = p - 0.5
            e_reg = max(-0.30, min(0.30, er * 2.5))
            if e_dir * e_reg > 0:
                edge = 0.65 * e_dir + 0.35 * e_reg
            else:
                edge = 0.0

        # 可解释主驱动
        if fv[2] > 0.35:
            drv = f"滞后板块补涨 z={fv[2]:+.2f}"
        elif fv[10] > 0.06:
            drv = f"威科夫强承接 CLV={fv[10]:+.2f}"
        elif fv[10] < -0.06:
            drv = f"威科夫抛压偏重 CLV={fv[10]:+.2f}"
        elif fv[11] > 0.25:
            drv = "下影线托底明显"
        else:
            drv = "曲线均值/周期共振"

        out[iid] = {
            "p_up": round(p, 4),
            "p_up_raw": round(p_raw, 4),
            "calibration_method": cal_method,
            "regime": regime,
            "breadth_regime": breadth_label,
            "breadth": round(float(breadth_value), 4) if breadth_value is not None else None,
            "p_lr": round(float(p_lr_arr[i]), 4),
            "p_hgb": round(float(p_hgb_arr[i]), 4),
            "p_et": round(float(p_et_arr[i]), 4),
            "edge": round(edge, 4),
            "exp_ret": round(er, 4),
            "vol": round(vol, 4),
            "driver": drv,
            "features": [round(float(x), 5) for x in fv],
        }
    return out
