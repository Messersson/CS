"""Qlib 增强因子 + 市场情绪 + TopkDropoutStrategy 端到端严格消融回测。

严格在同一 3 折 Purged Walk-Forward 切分、同一真实手续费/滑点/T+7 口径下对比：
  1. `baseline_48f`         ：精简 v4 纯量价（48 特征）
  2. `qlib_alpha158_83f`    ：+35 个 Microsoft Qlib Alpha158 因子（83 特征）
  3. `qlib_plus_sent_95f`   ：+35 Qlib Alpha158 + 12 因果市场/板块情绪（95 特征）

并用获胜 OOF 预测分实测 Microsoft Qlib `TopkDropoutStrategy`（`n_drop ∈ {1, 2, 3, 10}`）
在真实可成交池（`≥¥20`、`¥50–¥2,500`、悠悠 `2.0%` / BUFF `2.5%`）上的降换手提收益效果。
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import DATA_DIR
from .costs import sell_fee_only_model
from .data import MarketRecord
from .market_sentiment import (
    _atomic_write_json,
    _eval_rank_metrics,
    _fit_trimmed_v4_core,
    compute_daily_breadth_and_fear_greed,
)
from .multi_horizon_stack import _compute_forward_excess_for_horizon, align_horizon_targets
from .panel_ml import FEATURE_NAMES, build_panel_matrix, detect_ml_backends
from .qlib_alpha158_cs2 import QLIB_ALPHA158_CS2_NAMES, build_qlib_alpha158_matrix
from .qlib_cs2_adapter import run_qlib_topk_dropout_cs2

QLIB_BENCHMARK_FILE = DATA_DIR / "qlib_cs2_benchmark.json"


def _fg_risk_degree(fg_map: dict[str, dict[str, Any]], d: str) -> float:
    """Fear & Greed 动态仓位系数（Qlib `risk_degree` 接口）。"""
    sc = float(fg_map.get(d, {}).get("fear_greed_score", 50.0))
    if sc < 25.0:
        return 0.95
    if sc < 55.0:
        return 0.95
    if sc < 75.0:
        return 0.70
    return 0.45


def run_qlib_cs2_full_benchmark(
    grouped: dict[str, list[MarketRecord]],
    *,
    n_folds: int = 3,
    min_price: float = 20.0,
    save_report: Path | None = QLIB_BENCHMARK_FILE,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    panel = build_panel_matrix(grouped, horizon=7)
    dates = panel["dates"]
    items = panel["items"]
    prices = panel["price"]
    fwd7 = panel["fwd_ret"]
    tb = panel["y_tb"]
    valid = panel["has_label"]
    ds_str = np.asarray([str(d) for d in dates])

    X_base = panel["X"]
    X_a158 = build_qlib_alpha158_matrix(grouped, dates, items)
    fg = compute_daily_breadth_and_fear_greed(panel)
    X_sent = fg["matrix"]

    X_83 = np.hstack([X_base, X_a158]).astype(np.float32)
    X_95 = np.hstack([X_base, X_a158, X_sent]).astype(np.float32)

    uniq_dates = sorted(set(str(d) for d in ds_str[valid]))
    fold_len = max(20, len(uniq_dates) // (n_folds + 2))
    backends = detect_ml_backends()

    targets_by_hz: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for hz in (3, 5, 7):
        _, exc_h, end_h, val_h = align_horizon_targets(
            dates, items, _compute_forward_excess_for_horizon(grouped, horizon=hz)
        )
        targets_by_hz[hz] = (exc_h, end_h, val_h)

    sets = {
        "baseline_48f": X_base,
        "qlib_alpha158_83f": X_83,
        "qlib_plus_sent_95f": X_95,
    }
    oofs: dict[str, list[np.ndarray]] = {k: [] for k in sets}
    scores_by_date: dict[str, dict[str, dict[str, float]]] = {k: defaultdict(dict) for k in sets}
    oof_idx: list[np.ndarray] = []

    for fi in range(n_folds):
        test_start = uniq_dates[len(uniq_dates) - (n_folds - fi) * fold_len]
        test_end = uniq_dates[min(len(uniq_dates) - 1, len(uniq_dates) - (n_folds - fi - 1) * fold_len - 1)]
        te_mask = (ds_str >= test_start) & (ds_str <= test_end)
        tr_mask = ds_str < test_start
        if te_mask.sum() < 100 or tr_mask.sum() < 500:
            continue
        tr_idx = np.where(tr_mask)[0]
        te_idx = np.where(te_mask)[0]
        ds_tr = ds_str[tr_idx]
        ds_te = ds_str[te_idx]
        t_fold = {hz: (e[tr_idx], le[tr_idx], v[tr_idx]) for hz, (e, le, v) in targets_by_hz.items()}
        oof_idx.append(te_idx)

        for name, Xm in sets.items():
            pred = _fit_trimmed_v4_core(
                Xm[tr_idx], ds_tr, t_fold, Xm[te_idx], ds_te, test_start, backends=backends
            )["core_blend"]
            oofs[name].append(pred)
            for loc_i, glob_i in enumerate(te_idx):
                scores_by_date[name][str(dates[glob_i])][str(items[glob_i])] = float(pred[loc_i])

    idx_all = np.concatenate(oof_idx)
    ds_all = ds_str[idx_all]
    f7_all = fwd7[idx_all]
    tb_all = tb[idx_all]
    val_all = valid[idx_all]
    px_all = prices[idx_all]
    liq_mask = px_all >= min_price
    fee_buff = float(sell_fee_only_model("buff").fee_rate) + 0.002
    fee_youpin = float(sell_fee_only_model("youpin").fee_rate) + 0.002

    rank_metrics: dict[str, Any] = {"all_items": {}, "liquid_ge20": {}}
    for name in sets:
        pa = np.concatenate(oofs[name])
        rank_metrics["all_items"][name] = _eval_rank_metrics(pa, ds_all, f7_all, tb_all, val_all, fee_buff, fee_youpin)
        rank_metrics["liquid_ge20"][name] = _eval_rank_metrics(
            pa, ds_all, f7_all, tb_all, val_all, fee_buff, fee_youpin, liq_mask
        )

    # 选 liquid_ge20 Rank IC 最高的一组进入 Qlib TopkDropoutStrategy 对比矩阵
    best_name = max(sets.keys(), key=lambda k: rank_metrics["liquid_ge20"][k]["rank_ic"])
    best_sc = scores_by_date[best_name]
    fg_map = fg["daily_by_date"]
    risk_fn = lambda d: _fg_risk_degree(fg_map, d)

    strategies = {
        "best_model_used": best_name,
        # 对比换手率（n_drop=10 暴力全换 vs 3/2/1 低换手）
        "drop10_weekly_liq20_youpin": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="youpin", topk=10, n_drop=10, hold_thresh=7, rebalance_freq=7, min_price=min_price
        ),
        "drop3_weekly_liq20_youpin": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="youpin", topk=10, n_drop=3, hold_thresh=7, rebalance_freq=7, min_price=min_price
        ),
        "drop2_weekly_liq20_youpin": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="youpin", topk=10, n_drop=2, hold_thresh=7, rebalance_freq=7, min_price=min_price
        ),
        "drop1_weekly_liq20_youpin": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="youpin", topk=10, n_drop=1, hold_thresh=7, rebalance_freq=7, min_price=min_price
        ),
        "drop2_weekly_cap2_liq20_youpin": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="youpin", topk=10, n_drop=2, hold_thresh=7, rebalance_freq=7, min_price=min_price, category_cap=2
        ),
        "drop2_weekly_cap2_fg_liq20_youpin": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="youpin", topk=10, n_drop=2, hold_thresh=7, rebalance_freq=7, min_price=min_price, category_cap=2, risk_degree_fn=risk_fn
        ),
        "drop2_weekly_cap2_liq20_buff": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="buff", topk=10, n_drop=2, hold_thresh=7, rebalance_freq=7, min_price=min_price, category_cap=2
        ),
        "drop2_weekly_cap2_mid50_2500_youpin": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="youpin", topk=10, n_drop=2, hold_thresh=7, rebalance_freq=7, min_price=50.0, max_price=2500.0, category_cap=2
        ),
        "drop2_weekly_cap2_fg_mid50_2500_youpin": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="youpin", topk=10, n_drop=2, hold_thresh=7, rebalance_freq=7, min_price=50.0, max_price=2500.0, category_cap=2, risk_degree_fn=risk_fn
        ),
        # 也与纯 baseline_48f drop2 做同口径对比
        "baseline_drop2_weekly_cap2_liq20_youpin": run_qlib_topk_dropout_cs2(
            scores_by_date["baseline_48f"], grouped, platform="youpin", topk=10, n_drop=2, hold_thresh=7, rebalance_freq=7, min_price=min_price, category_cap=2
        ),
        "all_items_drop2_weekly_youpin": run_qlib_topk_dropout_cs2(
            best_sc, grouped, platform="youpin", topk=10, n_drop=2, hold_thresh=7, rebalance_freq=7, min_price=0.0
        ),
    }

    report = {
        "engine": "qlib_cs2_full_benchmark_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_folds": n_folds,
        "min_price": min_price,
        "feature_counts": {
            "baseline_48f": len(FEATURE_NAMES),
            "qlib_alpha158_added": len(QLIB_ALPHA158_CS2_NAMES),
            "qlib_alpha158_83f": X_83.shape[1],
            "qlib_plus_sent_95f": X_95.shape[1],
        },
        "rank_metrics": rank_metrics,
        "qlib_topk_dropout_replays": strategies,
    }
    if save_report is not None:
        _atomic_write_json(save_report, report)
    return report
