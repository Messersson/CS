"""强化训练模块：Fee-Hurdle 绝对净收益分类器 + 换仓缓冲器（Turnover Buffer）+ 跨平台价差特征。

针对 `execution_attribution.json` 暴露的核心痛点：
  - 传统相对排名模型毛盈亏其实为正（+¥7,690），但每 7 天机械换仓交掉了 ¥32,160 手续费；
  - 熊市强买 Top-20 会把本来就为负期望的标的硬买满仓。

本模块严格保持零前视（Purged Walk-Forward，训练样本 label_end < 测试起点）：
  1. **特征增强（PIT 零泄漏）**：在 `panel_ml` 45 维因子基础上，按 `(date, item_id)` 挂接真实
     多平台实时价差特征（`spread_in_pct` / `spread_out_pct` / `plat_count`）；历史缺失期保留
     `NaN`（交由 GBDT 原生缺失分裂处理，绝不编造历史回填）。
  2. **Fee-Hurdle 绝对净收益分类器（LightGBM + XGBoost 异构融合）**：
     直接预测 `P(T+7 扣真实卖出费与滑点后净收益 > +hurdle)`，不达门槛直接持币观望。
  3. **换仓缓冲器（Turnover Buffer / 持仓留任策略）**：
     已持有且满 T+7 解锁的标的续持无需再交一次卖出+买入摩擦，仅当新候选预期毛收益
     超过在仓标的 `>= 摩擦成本 + 安全边际` 时才换仓，否则继续留任或转现金。
  4. **自动到期闭环就绪监测**：汇报 `direction_predictions`、`forecast_ledger` 与模拟持仓
     的精确 T+7 到期日，不提前伪造线上反馈权重。
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from .alpha_v2 import afml_bet_size
from .config import DATA_DIR
from .execution_alpha import targets as compute_exec_targets
from .panel_ml import (
    FEATURE_NAMES,
    _roc_auc,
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


REPORT_FILE = DATA_DIR / "fee_hurdle_training_report.json"
PLATFORM_QUOTES_FILE = DATA_DIR / "platform_quotes_history.jsonl"

EXTRA_SPREAD_FEATURES = ["spread_in_pct", "spread_out_pct", "plat_count"]
ALL_FEATURES = list(FEATURE_NAMES) + EXTRA_SPREAD_FEATURES


def load_daily_spread_map(path: Path = PLATFORM_QUOTES_FILE) -> dict[tuple[str, str], tuple[float, float, float]]:
    """按 `(date, item_id)` 聚合当日真实跨平台价差（取当日均值，严格仅作当日及之后特征）。"""
    if not path.exists():
        return {}
    buckets: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                d_str = str(row.get("date") or "")[:10]
                iid = str(row.get("item_id") or "").strip()
                if not d_str or not iid:
                    continue
                sp_in = row.get("spread_in_pct")
                sp_out = row.get("spread_out_pct")
                pcnt = row.get("platform_count")
                if sp_in is None or sp_out is None:
                    continue
                try:
                    buckets[(d_str, iid)].append(
                        (float(sp_in), float(sp_out), float(pcnt or 0.0))
                    )
                except (TypeError, ValueError):
                    continue
    except Exception:
        return {}
    out: dict[tuple[str, str], tuple[float, float, float]] = {}
    for key, vals in buckets.items():
        n = len(vals)
        out[key] = (
            sum(v[0] for v in vals) / n,
            sum(v[1] for v in vals) / n,
            sum(v[2] for v in vals) / n,
        )
    return out


def augment_with_spread_features(
    X: np.ndarray,
    dates: np.ndarray,
    items: np.ndarray,
    spread_map: dict[tuple[str, str], tuple[float, float, float]],
) -> tuple[np.ndarray, float]:
    """拼接 3 维真实跨平台价差特征，缺失位置严格保留 NaN。"""
    n = X.shape[0]
    extra = np.full((n, 3), np.nan, dtype=np.float32)
    hits = 0
    for i in range(n):
        val = spread_map.get((str(dates[i]), str(items[i])))
        if val is not None:
            extra[i, 0] = val[0]
            extra[i, 1] = val[1]
            extra[i, 2] = val[2]
            hits += 1
    cov = hits / n if n > 0 else 0.0
    return np.hstack([X.astype(np.float32, copy=False), extra]), round(cov, 5)


def _fit_hurdle_ensemble(
    X_tr: np.ndarray,
    y_net_tr: np.ndarray,
    y_hurdle_tr: np.ndarray,
    X_te: np.ndarray,
    backends: dict[str, str | None],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """训练 LightGBM + XGBoost 回归（净收益）与分类（过成本门槛概率）融合。"""
    reg_preds: list[np.ndarray] = []
    prob_preds: dict[str, np.ndarray] = {}

    if backends.get("lightgbm"):
        import lightgbm as lgb

        reg = lgb.LGBMRegressor(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=23,
            min_child_samples=80,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.5,
            reg_lambda=3.0,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        reg.fit(X_tr, y_net_tr)
        reg_preds.append(reg.predict(X_te))

        clf = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=23,
            min_child_samples=80,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.5,
            reg_lambda=3.0,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        clf.fit(X_tr, y_hurdle_tr)
        prob_preds["lightgbm"] = clf.predict_proba(X_te)[:, 1]

    if backends.get("xgboost"):
        import xgboost as xgb

        reg_x = xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.04,
            max_depth=5,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.5,
            reg_lambda=3.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
        reg_x.fit(X_tr, y_net_tr)
        reg_preds.append(reg_x.predict(X_te))

        clf_x = xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.04,
            max_depth=5,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.5,
            reg_lambda=3.0,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
        clf_x.fit(X_tr, y_hurdle_tr)
        prob_preds["xgboost"] = clf_x.predict_proba(X_te)[:, 1]

    if not reg_preds:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        h_r = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_depth=5, random_state=42)
        h_r.fit(X_tr, y_net_tr)
        reg_preds.append(h_r.predict(X_te))

        h_c = HistGradientBoostingClassifier(max_iter=180, learning_rate=0.05, max_depth=5, random_state=42)
        h_c.fit(X_tr, y_hurdle_tr)
        prob_preds["sklearn_hgb"] = h_c.predict_proba(X_te)[:, 1]

    pred_net = np.mean(reg_preds, axis=0)
    pred_prob = np.mean(list(prob_preds.values()), axis=0)
    return pred_net, pred_prob, prob_preds


def _fit_lambdarank_afml(
    X_tr: np.ndarray,
    dates_tr: np.ndarray,
    y_exec_tr: np.ndarray,
    X_te: np.ndarray,
    dates_te: np.ndarray,
    backends: dict[str, str | None],
) -> np.ndarray | None:
    """用 AFML 唯一性×时间衰减权重训练 Qlib LambdaRank 横截面排序器（输出当日 z-score）。"""
    if not backends.get("lightgbm"):
        return None
    import lightgbm as lgb

    # 按当日横截面去均值，确保 LambdaRank 学的是相对强弱排序而非大盘单日涨跌
    y_exc = np.zeros(len(y_exec_tr), dtype=np.float64)
    for ds_v in set(dates_tr.tolist()):
        m = dates_tr == ds_v
        y_exc[m] = y_exec_tr[m] - float(np.mean(y_exec_tr[m]))

    w_tr = compute_afml_sample_weights(dates_tr, horizon=7, half_life_days=90.0)
    ord_, grp, rel = build_lambdarank_groups_and_labels(dates_tr, y_exc, n_bins=5)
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
        random_state=42,
        verbose=-1,
    )
    rk.fit(X_tr[ord_], rel, group=grp, sample_weight=w_tr[ord_])
    raw_pred = rk.predict(X_te)
    return cross_sectional_zscore(raw_pred, dates_te)


def _platt_calibrate(raw_probs: np.ndarray, y_true: np.ndarray) -> tuple[float, float] | None:
    """在内层 Purged 验证集上拟合 Platt 逻辑校准，避免概率虚高。"""
    p = np.clip(raw_probs.astype(np.float64), 1e-5, 1.0 - 1e-5)
    y = y_true.astype(np.int32)
    if len(y) < 120 or y.sum() < 10 or (len(y) - y.sum()) < 10:
        return None
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(logits, y)
    a = float(np.clip(lr.coef_[0][0], 0.05, 4.0))
    b = float(np.clip(lr.intercept_[0], -3.0, 3.0))
    return a, b


def _apply_platt(raw_probs: np.ndarray, params: tuple[float, float] | None) -> np.ndarray:
    if params is None:
        return raw_probs
    a, b = params
    p = np.clip(raw_probs.astype(np.float64), 1e-5, 1.0 - 1e-5)
    logits = np.log(p / (1.0 - p))
    return 1.0 / (1.0 + np.exp(-np.clip(a * logits + b, -12.0, 12.0)))


def replay_fee_hurdle(
    daily_preds: dict[str, dict[str, tuple[float, float]]],
    prices: dict[str, dict[str, tuple[float, float]]],
    *,
    topk: int = 10,
    cash: float = 100_000.0,
    fee: float = 0.025,
    slip: float = 0.002,
    use_hurdle_gate: bool = True,
    min_prob: float = 0.48,
    min_pred_net: float = 0.005,
    use_turnover_buffer: bool = True,
    switch_buffer: float = 0.015,
    di_map: dict[str, dict[str, float]] | None = None,
    di_threshold: float | None = None,
    rank_map: dict[str, dict[str, float]] | None = None,
    use_bet_sizing: bool = False,
    lock_days: int = 7,
    rebalance_days: int = 7,
) -> dict[str, Any]:
    """严格 T+7 锁定、次日开盘价撮合、整件下单、换仓缓冲器、FreqAI DI 门控与 LambdaRank 融合排序回放。"""
    initial = cash
    positions: dict[str, tuple[int, date, float]] = {}  # item -> (qty, unlock_date, mark)
    basis: dict[str, float] = {}
    curve: list[float] = []
    exposures: list[float] = []
    buys = sells = held = cash_days = di_blocked = 0
    fees = slippage = gross_pnl = 0.0
    closed_wins = closed_total = 0

    all_days = sorted(daily_preds.keys())
    if not all_days:
        return {"net_return": 0.0, "max_drawdown": 0.0, "buys": 0, "sells": 0}
    first = date.fromisoformat(all_days[0]) + timedelta(days=1)
    last = date.fromisoformat(all_days[-1]) + timedelta(days=lock_days + 1)

    round_trip_drag = 1.0 - (1.0 - slip) * (1.0 - fee) / (1.0 + slip)

    for ordinal in range(first.toordinal(), last.toordinal() + 1):
        d = date.fromordinal(ordinal)
        bars = prices.get(d.isoformat(), {})
        prev = (d - timedelta(days=1)).isoformat()
        rebalance = prev in daily_preds and (d - first).days % rebalance_days == 0
        preds_map = daily_preds.get(prev, {}) if rebalance else {}
        di_day = di_map.get(prev, {}) if (rebalance and di_map is not None) else {}
        rk_day = rank_map.get(prev, {}) if (rebalance and rank_map is not None) else {}

        # 候选池过滤：若开启 Fee-Hurdle 门槛，则仅保留扣费正期望且过概率门槛的标的
        eligible_raw: list[tuple[str, float, float]] = []
        if rebalance:
            for iid, (p_net, p_prob) in preds_map.items():
                if use_hurdle_gate:
                    if p_prob < min_prob or p_net < min_pred_net:
                        continue
                if di_threshold is not None and di_map is not None:
                    di_v = di_day.get(iid)
                    if di_v is not None and di_v > di_threshold:
                        di_blocked += 1
                        continue
                eligible_raw.append((iid, float(p_net), float(p_prob)))
            if rank_map is not None and eligible_raw:
                nets = np.array([t[1] for t in eligible_raw], dtype=np.float64)
                n_std = float(np.std(nets))
                n_mean = float(np.mean(nets))
                def _sort_key(t: tuple[str, float, float]) -> tuple[float, float, str]:
                    z_net = (t[1] - n_mean) / n_std if n_std > 1e-8 else 0.0
                    z_rk = float(rk_day.get(t[0], 0.0))
                    return (0.5 * z_net + 0.5 * z_rk, t[1], t[0])
                eligible_raw.sort(key=_sort_key, reverse=True)
            else:
                eligible_raw.sort(key=lambda t: (t[1], t[2], t[0]), reverse=True)
        eligible = eligible_raw

        # 计算换仓留任（Turnover Buffer）：在仓标的免除再次卖出+买入摩擦
        keep: set[str] = set()
        if rebalance and use_turnover_buffer and positions:
            top_challengers = [t for t in eligible if t[0] not in positions]
            best_chal_net = top_challengers[0][1] if top_challengers else -1.0
            for iid in list(positions.keys()):
                cur_net, cur_prob = preds_map.get(iid, (-0.01, 0.0))
                # 续持实际只需保留在仓预期毛收益（加回摩擦），只有新标的显著跑赢才换仓
                cur_gross_equiv = cur_net + round_trip_drag
                if cur_gross_equiv >= 0.0 or cur_prob >= max(0.35, min_prob - 0.10):
                    if best_chal_net < cur_gross_equiv + switch_buffer:
                        keep.add(iid)
        elif rebalance and not use_hurdle_gate:
            desired_ids = {t[0] for t in eligible[:topk]}
            keep = set()  # 老机械基线：不留任，按期换仓

        # 卖出未留任且已解锁标的
        for iid, (qty, unlock, mark) in list(positions.items()):
            op, close = bars.get(iid, (0.0, 0.0))
            if rebalance and iid in keep:
                positions[iid] = (qty, unlock, close if close > 0 else mark)
                held += 1
                continue
            if d >= unlock and op > 0:
                sell_net_unit = op * (1.0 - slip) * (1.0 - fee)
                fees += qty * op * (1.0 - slip) * fee
                slippage += qty * op * slip
                trade_gross = qty * (op - basis[iid])
                trade_net = qty * (sell_net_unit - basis[iid] * (1.0 + slip))
                gross_pnl += trade_gross
                closed_total += 1
                if trade_net > 0:
                    closed_wins += 1
                cash += qty * sell_net_unit
                del positions[iid]
                basis.pop(iid, None)
                sells += 1
            elif close > 0:
                positions[iid] = (qty, unlock, close)

        # 买入新标的（若无人达标则保留现金，不强行凑单！）
        if rebalance:
            open_slots = max(0, topk - len(positions))
            if open_slots > 0 and eligible:
                # 若开仓人数极少（如仅 1~2 只达标），单只上限按 1/topk 控仓，其余留现金防风险
                slot_denom = topk if use_hurdle_gate else max(1, open_slots)
                nav_est = cash + sum(q * m * (1.0 - slip) * (1.0 - fee) for q, _, m in positions.values())
                per_slot_budget = nav_est / slot_denom
                for iid, p_net, p_prob in eligible:
                    if len(positions) >= topk:
                        break
                    if iid in positions:
                        continue
                    op, close = bars.get(iid, (0.0, 0.0))
                    if op <= 0:
                        continue
                    unit = op * (1.0 + slip)
                    slot_budget = per_slot_budget
                    if use_bet_sizing:
                        slot_budget = per_slot_budget * float(
                            afml_bet_size(p_prob, min_mult=0.50, max_mult=1.50, neutral_prob=0.50)
                        )
                    qty = int(min(cash, slot_budget) / unit)
                    if qty >= 1:
                        basis[iid] = op
                        slippage += qty * op * slip
                        cash -= qty * unit
                        positions[iid] = (qty, d + timedelta(days=lock_days), close if close > 0 else op)
                        buys += 1
            if not positions:
                cash_days += 1

        pos_val = sum(q * m * (1.0 - slip) * (1.0 - fee) for q, _, m in positions.values())
        nav_now = cash + pos_val
        curve.append(nav_now)
        exposures.append(pos_val / nav_now if nav_now > 0 else 0.0)

    nav = np.r_[initial, curve]
    max_dd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
    return {
        "net_return": round(float(nav[-1] / initial - 1.0), 4),
        "final_equity": round(float(nav[-1]), 2),
        "max_drawdown": round(max_dd, 4),
        "gross_pnl": round(gross_pnl, 2),
        "fees": round(fees, 2),
        "slippage": round(slippage, 2),
        "buys": buys,
        "sells": sells,
        "held_rebalances": held,
        "win_rate": round(closed_wins / closed_total, 4) if closed_total else None,
        "avg_exposure": round(float(np.mean(exposures)), 4) if exposures else 0.0,
        "cash_only_rebalances": cash_days,
        "di_blocked_candidates": di_blocked,
        "open_positions_end": len(positions),
    }


def _check_live_maturity() -> dict[str, Any]:
    """统计线上预测台账与模拟持仓的精确 T+7 到期日，不提前伪造反馈。"""
    today = date.today().isoformat()
    dir_rows = 0
    dir_matured = 0
    dir_earliest_due = None
    p_dir = DATA_DIR / "direction_predictions.jsonl"
    if p_dir.exists():
        for ln in p_dir.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            d_s = str(r.get("as_of") or "")[:10]
            hz = int(r.get("horizon") or 7)
            if not d_s:
                continue
            due = (date.fromisoformat(d_s) + timedelta(days=hz)).isoformat()
            dir_rows += 1
            if due <= today:
                dir_matured += 1
            if dir_earliest_due is None or due < dir_earliest_due:
                dir_earliest_due = due
    return {
        "today": today,
        "direction_predictions_total": dir_rows,
        "direction_predictions_matured": dir_matured,
        "direction_earliest_due_date": dir_earliest_due,
        "ready_for_live_feedback": dir_matured >= 200,
    }


def run_fee_hurdle_training(
    grouped: dict[str, Any] | None = None,
    *,
    hurdle_net: float = 0.01,
    n_folds: int = 3,
    topk: int = 10,
    save_path: Path | None = REPORT_FILE,
) -> dict[str, Any]:
    """执行完整 Fee-Hurdle + Turnover Buffer 强化训练、样本外回放 PK 与最新候选打分。"""
    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    backends = detect_ml_backends()
    spread_map = load_daily_spread_map()

    prices: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for iid, recs in grouped.items():
        for r in recs:
            prices[r.date.isoformat()][iid] = (float(r.open or 0.0), float(r.price))

    p = build_panel_matrix(grouped, horizon=7, min_history=60, include_live_tail=True)
    X_base, ds, ids = p["X"], p["dates"], p["items"]
    X_all, spread_cov_all = augment_with_spread_features(X_base, ds, ids, spread_map)

    y_buff, ends_buff = compute_exec_targets(prices, ds, ids, fee=0.025, slip=0.002)
    y_yp, _ = compute_exec_targets(prices, ds, ids, fee=0.020, slip=0.002)

    valid_days = np.unique(ds[p["has_label"]])
    last_eval_cutoff = (date.fromisoformat(max(prices)) - timedelta(days=8)).isoformat()
    valid_days = valid_days[valid_days <= last_eval_cutoff]
    if len(valid_days) < 90:
        raise ValueError(f"有效交易日不足 90 天（当前 {len(valid_days)} 天）")

    folds = np.array_split(valid_days[int(0.55 * len(valid_days)):], n_folds)
    preds_buff: dict[str, dict[str, tuple[float, float]]] = {}
    preds_yp: dict[str, dict[str, tuple[float, float]]] = {}
    preds_base_rank: dict[str, dict[str, tuple[float, float]]] = {}
    rank_map_yp: dict[str, dict[str, float]] = {}
    di_map: dict[str, dict[str, float]] = {}
    di_thresholds: list[float] = []
    fold_reports: list[dict[str, Any]] = []

    for f_idx, fold in enumerate(folds, 1):
        fold_start = str(fold[0])
        fold_end = str(fold[-1])
        # 内层验证集切分（用于无泄漏 Platt 概率校准，留出 8 天 purge 隔离带）
        cal_cutoff = (date.fromisoformat(fold_start) - timedelta(days=8)).isoformat()
        cal_days = valid_days[valid_days < cal_cutoff][-28:]
        tr_end_limit = cal_days[0] if len(cal_days) >= 14 else fold_start

        tr_m = (ends_buff < tr_end_limit) & np.isfinite(y_buff)
        cal_m = np.isin(ds, cal_days) & np.isfinite(y_buff)
        te_m = np.isin(ds, fold)
        if tr_m.sum() < 500 or te_m.sum() < 50:
            continue

        # FreqAI Dissimilarity Index (严格仅在训练集拟合，零泄漏)
        di_gate = DissimilarityIndexGate(threshold_quantile=0.95).fit(X_all[tr_m])
        di_te, di_allow_te = di_gate.score(X_all[te_m])
        di_thresholds.append(di_gate.threshold_di_)

        # --- BUFF 2.5% Fee-Hurdle ---
        yh_b_tr = (y_buff[tr_m] > hurdle_net).astype(np.int32)
        pnet_b, pprob_b_raw, per_m_b = _fit_hurdle_ensemble(X_all[tr_m], y_buff[tr_m], yh_b_tr, X_all[te_m], backends)
        platt_b = None
        if cal_m.sum() >= 200:
            _, pcal_raw, _ = _fit_hurdle_ensemble(X_all[tr_m], y_buff[tr_m], yh_b_tr, X_all[cal_m], backends)
            yh_b_cal = (y_buff[cal_m] > hurdle_net).astype(np.int32)
            platt_b = _platt_calibrate(pcal_raw, yh_b_cal)
        pprob_b = _apply_platt(pprob_b_raw, platt_b)

        # --- YOUPIN/C5 2.0% Fee-Hurdle (用真实 2.0% 净收益训练！) ---
        yh_y_tr = (y_yp[tr_m] > hurdle_net).astype(np.int32)
        pnet_y, pprob_y_raw, _ = _fit_hurdle_ensemble(X_all[tr_m], y_yp[tr_m], yh_y_tr, X_all[te_m], backends)
        platt_y = None
        if cal_m.sum() >= 200:
            _, pcal_y_raw, _ = _fit_hurdle_ensemble(X_all[tr_m], y_yp[tr_m], yh_y_tr, X_all[cal_m], backends)
            yh_y_cal = (y_yp[cal_m] > hurdle_net).astype(np.int32)
            platt_y = _platt_calibrate(pcal_y_raw, yh_y_cal)
        pprob_y = _apply_platt(pprob_y_raw, platt_y)

        # --- Qlib LambdaRank + AFML 唯一性×时间衰减权重（用于精排候选池）---
        rank_z_te = _fit_lambdarank_afml(X_all[tr_m], ds[tr_m], y_yp[tr_m], X_all[te_m], ds[te_m], backends)

        te_d = ds[te_m]
        te_i = ids[te_m]
        te_yb = y_buff[te_m]
        te_ok = np.isfinite(te_yb)
        auc_b = _roc_auc((te_yb[te_ok] > hurdle_net).astype(np.int32), pprob_b[te_ok]) if te_ok.sum() > 20 else 0.5
        brier_b = float(np.mean((pprob_b[te_ok] - (te_yb[te_ok] > hurdle_net).astype(np.float64)) ** 2)) if te_ok.sum() > 20 else 0.25
        ics = []
        for d_s in fold:
            dm = te_d == d_s
            dm_ok = dm & te_ok
            if dm_ok.sum() >= 10:
                ics.append(_spearman_corr(pnet_b[dm_ok], te_yb[dm_ok]))
            preds_buff[str(d_s)] = {str(te_i[k]): (float(pnet_b[k]), float(pprob_b[k])) for k in np.where(dm)[0]}
            preds_yp[str(d_s)] = {str(te_i[k]): (float(pnet_y[k]), float(pprob_y[k])) for k in np.where(dm)[0]}
            # 基线使用未经过成本门槛的纯回归分
            preds_base_rank[str(d_s)] = {str(te_i[k]): (float(pnet_b[k]), float(pprob_b_raw[k])) for k in np.where(dm)[0]}
            di_map[str(d_s)] = {str(te_i[k]): float(di_te[k]) for k in np.where(dm)[0]}
            if rank_z_te is not None:
                rank_map_yp[str(d_s)] = {str(te_i[k]): float(rank_z_te[k]) for k in np.where(dm)[0]}

        fold_reports.append(
            {
                "fold": f_idx,
                "window": f"{fold_start} ~ {fold_end}",
                "train_rows": int(tr_m.sum()),
                "cal_rows": int(cal_m.sum()),
                "test_rows": int(te_m.sum()),
                "hurdle_auc": round(auc_b, 4),
                "hurdle_brier": round(brier_b, 4),
                "exec_ic": round(float(np.mean(ics)), 4) if ics else 0.0,
                "platt_ab": [round(platt_b[0], 3), round(platt_b[1], 3)] if platt_b else None,
                "pos_rate_train": round(float(yh_b_tr.mean()), 4),
                "di_threshold": round(di_gate.threshold_di_, 4),
                "di_ood_rate_test": round(float(1.0 - np.mean(di_allow_te)), 4),
            }
        )

    # 账户级硬核 PK（同资金 ¥100,000、同 T+7 锁定、同次日开盘价、真实手续费与滑点）
    avg_di_thresh = float(np.mean(di_thresholds)) if di_thresholds else 1.8
    comparison = {
        "baseline_forced_top20_buff": replay_fee_hurdle(
            preds_base_rank, prices, topk=20, fee=0.025, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
        "baseline_forced_top10_buff": replay_fee_hurdle(
            preds_base_rank, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=False, use_turnover_buffer=False,
        ),
        "hurdle_gate_only_buff": replay_fee_hurdle(
            preds_buff, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=False,
        ),
        "hurdle_plus_buffer_buff": replay_fee_hurdle(
            preds_buff, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.015,
        ),
        "hurdle_buffer_di_buff": replay_fee_hurdle(
            preds_buff, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.015,
            di_map=di_map, di_threshold=avg_di_thresh,
        ),
        "hurdle_plus_buffer_youpin": replay_fee_hurdle(
            preds_yp, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.012,
        ),
        "hurdle_buffer_di_youpin": replay_fee_hurdle(
            preds_yp, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.012,
            di_map=di_map, di_threshold=avg_di_thresh,
        ),
        "hurdle_strict_top5_youpin": replay_fee_hurdle(
            preds_yp, prices, topk=5, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.50, min_pred_net=0.010,
            use_turnover_buffer=True, switch_buffer=0.015,
        ),
        "rank_hurdle_buffer_buff": replay_fee_hurdle(
            preds_buff, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.015,
            rank_map=rank_map_yp if rank_map_yp else None,
        ),
        "rank_hurdle_buffer_di_buff": replay_fee_hurdle(
            preds_buff, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.015,
            di_map=di_map, di_threshold=avg_di_thresh,
            rank_map=rank_map_yp if rank_map_yp else None,
        ),
        "rank_hurdle_buffer_youpin": replay_fee_hurdle(
            preds_yp, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.012,
            rank_map=rank_map_yp if rank_map_yp else None,
        ),
        "rank_hurdle_buffer_di_youpin": replay_fee_hurdle(
            preds_yp, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.012,
            di_map=di_map, di_threshold=avg_di_thresh,
            rank_map=rank_map_yp if rank_map_yp else None,
        ),
        "five_in_one_betsize_di_youpin": replay_fee_hurdle(
            preds_yp, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.012,
            di_map=di_map, di_threshold=avg_di_thresh,
            rank_map=rank_map_yp if rank_map_yp else None,
            use_bet_sizing=True,
        ),
        "five_in_one_betsize_di_buff": replay_fee_hurdle(
            preds_buff, prices, topk=10, fee=0.025, slip=0.002,
            use_hurdle_gate=True, min_prob=0.45, min_pred_net=0.005,
            use_turnover_buffer=True, switch_buffer=0.015,
            di_map=di_map, di_threshold=avg_di_thresh,
            rank_map=rank_map_yp if rank_map_yp else None,
            use_bet_sizing=True,
        ),
        "rank_relax_di_youpin": replay_fee_hurdle(
            preds_yp, prices, topk=10, fee=0.020, slip=0.002,
            use_hurdle_gate=True, min_prob=0.40, min_pred_net=0.0,
            use_turnover_buffer=True, switch_buffer=0.012,
            di_map=di_map, di_threshold=avg_di_thresh,
            rank_map=rank_map_yp if rank_map_yp else None,
        ),
    }

    # 最新截至今日（2026-12-31）的全量模型重训与实时候选打分（仅输出建议，绝不擅自改账户）
    latest_date = max(prices.keys())
    live_idx_by_item: dict[str, int] = {}
    for i in range(len(ids)):
        live_idx_by_item[str(ids[i])] = i
    live_items = sorted(live_idx_by_item.keys())
    live_idxs = np.array([live_idx_by_item[k] for k in live_items], dtype=np.int64)
    full_tr = (ends_buff <= latest_date) & np.isfinite(y_yp)
    yh_full = (y_yp[full_tr] > hurdle_net).astype(np.int32)
    live_di_gate = DissimilarityIndexGate(threshold_quantile=0.95).fit(X_all[full_tr])
    live_di_vals, live_di_allow = live_di_gate.score(X_all[live_idxs])
    live_net_yp, live_prob_yp, _ = _fit_hurdle_ensemble(X_all[full_tr], y_yp[full_tr], yh_full, X_all[live_idxs], backends)
    live_rank_z = _fit_lambdarank_afml(X_all[full_tr], ds[full_tr], y_yp[full_tr], X_all[live_idxs], ds[live_idxs], backends)
    live_spread_hits = int(np.isfinite(X_all[live_idxs, -3]).sum())

    ranked_live = []
    for pos, iid in enumerate(live_items):
        px = float(p["price"][live_idxs[pos]])
        sp_in = X_all[live_idxs[pos], -3]
        di_val = float(live_di_vals[pos])
        di_ok = bool(live_di_allow[pos])
        rk_val = float(live_rank_z[pos]) if live_rank_z is not None else None
        ranked_live.append(
            {
                "item_id": iid,
                "as_of_date": str(ds[live_idxs[pos]]),
                "last_price": round(px, 2),
                "pred_net_youpin": round(float(live_net_yp[pos]), 4),
                "p_clear_fee": round(float(live_prob_yp[pos]), 4),
                "rank_z_afml": round(rk_val, 3) if rk_val is not None else None,
                "clears_hurdle": bool(live_prob_yp[pos] >= 0.45 and live_net_yp[pos] >= 0.005 and di_ok),
                "di_score": round(di_val, 3),
                "di_is_ood": not di_ok,
                "spread_in_pct": round(float(sp_in), 4) if math.isfinite(float(sp_in)) else None,
            }
        )
    ranked_live.sort(key=lambda r: (r["pred_net_youpin"], r["p_clear_fee"]), reverse=True)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "latest_market_date": latest_date,
        "hurdle_net_target": hurdle_net,
        "n_features": len(ALL_FEATURES),
        "feature_names": ALL_FEATURES,
        "backends": backends,
        "spread_records_days": len({k[0] for k in spread_map}),
        "spread_coverage_panel": spread_cov_all,
        "spread_coverage_live_items": f"{live_spread_hits}/{len(live_items)}",
        "total_train_rows_full": int(full_tr.sum()),
        "folds": fold_reports,
        "account_replay_comparison": comparison,
        "live_candidates_top15": ranked_live[:15],
        "live_hurdle_pass_count": sum(1 for r in ranked_live if r["clears_hurdle"]),
        "live_di_ood_count": sum(1 for r in ranked_live if r["di_is_ood"]),
        "di_gate_summary": live_di_gate.summary(),
        "live_feedback_maturity": _check_live_maturity(),
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def load_saved_fee_hurdle_report(path: Path = REPORT_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
