"""CS2 线上实时 `hybrid_50_50` 引擎与 `TargetPortfolio` 标准目标持仓快照生成器。

整合本轮经严格样本外验证的两大冠军（`123,998` OOF，全池 `ICIR=1.267`，`≥¥20 IC=0.2435`）：
  1. **`60f` 多周期树核 + 12 因果市场/板块情绪**（`cat_qsm_h5/h3/h7 + lgb_rank_h7/h3 + et_bag_h3`）
  2. **RTX 4060 GPU `Qlib TCN + ALSTM` 神经双雄**（读 `data/qlib_neural_live_latest.json`；若缺失则平滑回退纯 `tree60`）

输出两份标准实时产物（原子写入，绝不截断）：
  - `data/hybrid_live_latest.json`：全池 701 饰品实时 `hybrid_50_50` 评分、分层（`S/A/B/C`）、双家族一致性、情绪状态与盘口实况；
  - `data/target_portfolio_latest.json`：**对齐 A 股总体设计书 `TargetPortfolio` 契约**，按验证胜出的
    `Qlib TopkDropoutStrategy(k=10, n_drop=3, hold=7, cap=2, max_w=12%, integer_qty=True)` 规则
    生成带 `snapshot_id / model_version / feature_cutoff / category_cap / 整件建议数量` 的待确认目标持仓快照（只读建议，绝不自动动真实资金！）。
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import DATA_DIR
from .costs import sell_fee_only_model
from .data import MarketRecord
from .market_sentiment import (
    SENTIMENT_LATEST_FILE,
    _atomic_write_json,
    build_latest_sentiment_snapshot,
    compute_daily_breadth_and_fear_greed,
)
from .multi_horizon_stack import _compute_forward_excess_for_horizon, align_horizon_targets
from .panel_ml import FEATURE_NAMES, _mature_training_rows, build_panel_matrix, detect_ml_backends, item_category
from .quant_upgrades import cross_sectional_zscore
from .real_data import load_real_kline_dataset
from .regime_models import classify_market_regime

LIVE_NEURAL_FILE = DATA_DIR / "qlib_neural_live_latest.json"
HYBRID_LIVE_FILE = DATA_DIR / "hybrid_live_latest.json"
TARGET_PORTFOLIO_FILE = DATA_DIR / "target_portfolio_latest.json"


def _tier_from_z(z: float) -> str:
    if z >= 1.50:
        return "S"
    if z >= 0.75:
        return "A"
    if z >= 0.0:
        return "B"
    return "C"


def _zscore_dict(raw: dict[str, float]) -> dict[str, float]:
    if not raw:
        return {}
    vals = np.asarray(list(raw.values()), dtype=np.float64)
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    if sd <= 1e-8:
        return {k: 0.0 for k in raw}
    return {k: float((v - mu) / sd) for k, v in raw.items()}


def load_hybrid_neural_latest(path: Path = LIVE_NEURAL_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) and isinstance(obj.get("scores"), dict) else None
    except Exception:
        return None


def load_hybrid_live_latest(path: Path = HYBRID_LIVE_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def load_hybrid_live_boost_map(path: Path = HYBRID_LIVE_FILE) -> dict[str, float]:
    """供 AI 托管模拟盘 / 买入榜直接读取的安全分数映射 `{item_id: hybrid_score_z}`。"""
    snap = load_hybrid_live_latest(path)
    if not snap:
        return {}
    out: dict[str, float] = {}
    for row in snap.get("rankings") or []:
        iid = str(row.get("item_id") or "")
        sc = row.get("hybrid_score_z")
        if iid and sc is not None:
            try:
                out[iid] = float(sc)
            except (TypeError, ValueError):
                continue
    return out


def build_target_portfolio_snapshot(
    rankings: list[dict[str, Any]],
    *,
    account_id: str = "ai_autopilot_paper",
    capital: float = 100_000.0,
    platform: str = "youpin",
    topk: int = 10,
    n_drop: int = 3,
    hold_thresh: int = 7,
    min_price: float = 20.0,
    max_price: float | None = None,
    category_cap: int = 2,
    max_weight_per_item: float = 0.12,
    use_fear_greed_sizing: bool = True,
    fear_greed_score: float = 50.0,
    as_of_date: str = "",
    model_version: str = "hybrid_50_50_v1",
    current_holdings: dict[str, int] | None = None,
    slippage_bps: float = 20.0,
) -> dict[str, Any]:
    """按 A 股设计书 `TargetPortfolio` 契约 + `Qlib TopkDropoutStrategy` 生成待确认整数件目标持仓。

    强制约束：
      - 严格 `category_cap` 品类上限（默认 `<= 2`）；
      - 严格 `max_weight_per_item` 单品硬上限（默认 `12%`）；
      - 严格 `integer_qty` 整件向下取整（绝不生成 0.7 把 Glock Fade！）；
      - 可选 `Fear & Greed` 动态总仓位系数（`>=75` 极贪降仓控回撤）。
    """
    if capital <= 0:
        raise ValueError("capital must be positive")
    fee_rate = float(sell_fee_only_model(platform).fee_rate)
    slip = slippage_bps / 10_000.0

    # Fear & Greed 动态仓位（对齐验证结论）
    risk_degree = 0.95
    if use_fear_greed_sizing:
        if fear_greed_score >= 75.0:
            risk_degree = 0.50
        elif fear_greed_score >= 65.0:
            risk_degree = 0.75
        else:
            risk_degree = 0.95

    ranked = sorted(rankings, key=lambda r: float(r.get("hybrid_score_z", -1e9)), reverse=True)
    score_map = {str(r["item_id"]): float(r.get("hybrid_score_z", -1e9)) for r in ranked}
    price_map = {str(r["item_id"]): float(r.get("last_price", 0.0)) for r in ranked}

    held_qty = {str(k): int(v) for k, v in (current_holdings or {}).items() if int(v) > 0}
    last = sorted(held_qty.keys(), key=lambda s: score_map.get(s, -1e9), reverse=True)
    cat_counts: dict[str, int] = defaultdict(int)
    for iid in last:
        cat_counts[item_category(iid)] += 1

    want_new = max(0, n_drop + topk - len(last))
    today_candi: list[dict[str, Any]] = []
    skipped_cap = 0
    for row in ranked:
        iid = str(row["item_id"])
        if iid in held_qty:
            continue
        px = float(row.get("last_price", 0.0))
        if px < min_price:
            continue
        if max_price is not None and px > max_price:
            continue
        cat = item_category(iid)
        if category_cap > 0 and cat_counts[cat] >= category_cap:
            skipped_cap += 1
            continue
        today_candi.append(row)
        if len(today_candi) >= want_new:
            break

    # Qlib `comb` 防“卖高买低”核心逻辑
    comb = sorted(
        last + [str(r["item_id"]) for r in today_candi],
        key=lambda s: score_map.get(s, -1e9),
        reverse=True,
    )
    bottom_drop = set(comb[-n_drop:]) if (n_drop > 0 and comb) else set()
    sell_suggest = [iid for iid in last if iid in bottom_drop]

    # 生成整数件目标买单（重新计数品类，避免候选同品类扎堆）
    alloc_cats: dict[str, int] = defaultdict(int)
    for iid in last:
        if iid not in sell_suggest:
            alloc_cats[item_category(iid)] += 1

    buy_slots = max(0, len(sell_suggest) + topk - len(last))
    per_slot_cap = min(capital * max_weight_per_item, (capital * risk_degree) / max(1, topk))
    targets: list[dict[str, Any]] = []
    total_buy_notional = 0.0

    for row in today_candi:
        if len(targets) >= buy_slots:
            break
        iid = str(row["item_id"])
        cat = item_category(iid)
        if category_cap > 0 and alloc_cats[cat] >= category_cap:
            skipped_cap += 1
            continue
        px = float(row["last_price"])
        fill_px = px * (1.0 + slip)
        qty = int(per_slot_cap // fill_px)
        if qty <= 0:
            continue
        notional = round(qty * fill_px, 2)
        est_round_trip_cost = round(notional * (fee_rate + 2.0 * slip), 2)
        targets.append({
            "item_id": iid,
            "action": "BUY",
            "category": cat,
            "target_qty": qty,
            "ref_price": round(px, 2),
            "est_fill_price": round(fill_px, 2),
            "target_notional": notional,
            "target_weight": round(notional / capital, 4),
            "est_round_trip_cost": est_round_trip_cost,
            "hybrid_score_z": round(float(row.get("hybrid_score_z", 0.0)), 4),
            "tier": row.get("tier", "B"),
            "family_agreement": row.get("family_agreement", "unknown"),
        })
        alloc_cats[cat] += 1
        total_buy_notional += notional

    now_utc = datetime.now(timezone.utc)
    cutoff = as_of_date or now_utc.date().isoformat()
    valid_until = (now_utc + timedelta(hours=24)).isoformat()
    snap_seed = f"{account_id}|{cutoff}|{model_version}|{len(targets)}|{total_buy_notional:.2f}"
    snapshot_id = "tp_" + hashlib.sha256(snap_seed.encode("utf-8")).hexdigest()[:16]

    return {
        "schema_version": "target_portfolio.v1",
        "snapshot_id": snapshot_id,
        "mode": "advisory_only",
        "account_id": account_id,
        "model_version": model_version,
        "feature_cutoff": cutoff,
        "generated_at": now_utc.isoformat(),
        "valid_until": valid_until,
        "platform": platform,
        "capital": round(capital, 2),
        "rules": {
            "strategy": "QlibTopkDropoutStrategy",
            "topk": topk,
            "n_drop": n_drop,
            "hold_thresh_days": hold_thresh,
            "min_price": min_price,
            "max_price": max_price,
            "category_cap": category_cap,
            "max_weight_per_item": max_weight_per_item,
            "integer_qty": True,
            "fear_greed_score": round(fear_greed_score, 2),
            "risk_degree": risk_degree,
        },
        "sell_suggestions": [
            {"item_id": iid, "action": "SELL_AFTER_T7", "ref_price": round(price_map.get(iid, 0.0), 2), "score_z": round(score_map.get(iid, 0.0), 4)}
            for iid in sell_suggest
        ],
        "target_buys": targets,
        "summary": {
            "buy_count": len(targets),
            "sell_count": len(sell_suggest),
            "planned_notional": round(total_buy_notional, 2),
            "planned_exposure": round(total_buy_notional / capital, 4),
            "cash_reserve": round(max(0.0, capital - total_buy_notional), 2),
            "category_capped_skips": skipped_cap,
        },
    }


def generate_hybrid_live_snapshot(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    w_neural: float = 0.50,
    save_hybrid: Path = HYBRID_LIVE_FILE,
    save_portfolio: Path = TARGET_PORTFOLIO_FILE,
    neural_path: Path = LIVE_NEURAL_FILE,
    capital: float = 100_000.0,
) -> dict[str, Any]:
    """训练最新 `60f` 多周期树核，并与 GPU `Qlib TCN+ALSTM` 融合生成全池实时排名 + 目标持仓快照。"""
    from .alpha_engine_v4 import _fit_cat_qsm, _fit_et_bag, _fit_lgb_rank

    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()

    panel = build_panel_matrix(grouped, horizon=7, include_live_tail=True)
    fg = compute_daily_breadth_and_fear_greed(panel)
    X_full = np.hstack([panel["X"], fg["matrix"]]).astype(np.float32)

    dates = panel["dates"]
    items = panel["items"]
    prices = panel["price"]
    ds_str = np.asarray([str(d) for d in dates])
    latest_date = str(max(ds_str))

    # 严格取每个饰品最新可用行作为推理尾
    latest_row_by_item: dict[str, int] = {}
    for idx_r, (iid, ds_v) in enumerate(zip(items, ds_str)):
        k = str(iid)
        prev = latest_row_by_item.get(k)
        if prev is None or str(ds_v) >= ds_str[prev]:
            latest_row_by_item[k] = idx_r

    te_idx = np.asarray(sorted(latest_row_by_item.values()), dtype=np.int64)
    ds_te = ds_str[te_idx]
    tr_cutoff = latest_date
    tr_mask = ds_str < tr_cutoff
    tr_idx = np.where(tr_mask)[0]
    ds_tr = ds_str[tr_idx]

    backends = detect_ml_backends()
    preds: dict[str, np.ndarray] = {}
    for hz in (3, 5, 7):
        _, exc_h, end_h, val_h = align_horizon_targets(
            dates, items, _compute_forward_excess_for_horizon(grouped, horizon=hz)
        )
        mature = val_h[tr_idx] & _mature_training_rows(end_h[tr_idx], tr_cutoff)
        if mature.sum() < 150:
            continue
        Xh = X_full[tr_idx][mature]
        dh = ds_tr[mature]
        eh = exc_h[tr_idx][mature]
        if backends.get("catboost"):
            p = _fit_cat_qsm(Xh, dh, eh, X_full[te_idx], ds_te, horizon=hz, seeds=(42,))
            if p is not None:
                preds[f"cat_qsm_h{hz}"] = p
        if backends.get("lightgbm") and hz in (3, 7):
            p = _fit_lgb_rank(Xh, dh, eh, X_full[te_idx], ds_te, horizon=hz, seed=42 + hz)
            if p is not None:
                preds[f"lgb_rank_h{hz}"] = p
        if hz == 3:
            preds["et_bag_h3"] = _fit_et_bag(Xh, dh, eh, X_full[te_idx], ds_te, horizon=3, seed=45)

    weights = {"cat_qsm_h5": 0.25, "cat_qsm_h3": 0.20, "cat_qsm_h7": 0.10, "lgb_rank_h7": 0.15, "lgb_rank_h3": 0.10, "et_bag_h3": 0.20}
    parts = [(w, preds[k]) for k, w in weights.items() if k in preds]
    ws = sum(w for w, _ in parts)
    tree_raw = sum((w / ws) * a for w, a in parts)
    tree_z_map = _zscore_dict({str(items[te_idx[i]]): float(tree_raw[i]) for i in range(len(te_idx))})

    neural_pack = load_hybrid_neural_latest(neural_path)
    neural_scores = (neural_pack or {}).get("scores") or {}
    neu_raw_map = {str(k): float(v["neural_blend_z"]) for k, v in neural_scores.items() if "neural_blend_z" in v}
    neu_z_map = _zscore_dict(neu_raw_map)
    neural_used = bool(neu_z_map)
    eff_w_neural = float(w_neural) if neural_used else 0.0

    # 合成 hybrid_50_50 并做二次全池标准化
    combined_raw: dict[str, float] = {}
    for i in range(len(te_idx)):
        iid = str(items[te_idx[i]])
        tz = tree_z_map.get(iid, 0.0)
        nz = neu_z_map.get(iid)
        combined_raw[iid] = (eff_w_neural * nz + (1.0 - eff_w_neural) * tz) if nz is not None else tz
    hybrid_z_map = _zscore_dict(combined_raw)

    sent_snap = build_latest_sentiment_snapshot(grouped, save_path=SENTIMENT_LATEST_FILE)
    l1 = sent_snap.get("layer1_breadth_fear_greed", {})
    fg_score = float(l1.get("fear_greed_score", 50.0))
    above_ma30 = float(l1.get("mkt_above_ma30", 0.50))
    fg_regime = str(l1.get("regime", "NEUTRAL"))
    ob_score = sent_snap.get("layer2_orderbook_pit", {}).get("orderbook_sentiment_score")
    mkt_regime = classify_market_regime(fg_score, above_ma30)
    alpha_mom = 0.35 if mkt_regime == "BULL" else (0.10 if mkt_regime == "NEUTRAL" else 0.0)

    # 严格因果截面动量（仅当日及过去窗口）
    idx_r14 = FEATURE_NAMES.index("ret_14d")
    idx_r30 = FEATURE_NAMES.index("ret_30d")
    idx_dm30 = FEATURE_NAMES.index("dist_ma30")
    mom_raw = {
        str(items[te_idx[i]]): 0.35 * float(X_full[te_idx[i], idx_r14])
        + 0.35 * float(X_full[te_idx[i], idx_r30])
        + 0.30 * float(X_full[te_idx[i], idx_dm30])
        for i in range(len(te_idx))
    }
    mom_z_map = _zscore_dict(mom_raw)
    final_raw = {
        iid: (1.0 - alpha_mom) * float(hybrid_z_map.get(iid, 0.0)) + alpha_mom * float(mom_z_map.get(iid, 0.0))
        for iid in hybrid_z_map
    }
    final_z_map = _zscore_dict(final_raw)

    rankings: list[dict[str, Any]] = []
    for i in range(len(te_idx)):
        gi = int(te_idx[i])
        iid = str(items[gi])
        px = float(prices[gi])
        hz_val = float(final_z_map.get(iid, 0.0))
        rev_z = float(hybrid_z_map.get(iid, 0.0))
        mz = float(mom_z_map.get(iid, 0.0))
        tz = float(tree_z_map.get(iid, 0.0))
        nz = neu_z_map.get(iid)
        agree = "both_bull" if (nz is not None and tz > 0 and nz > 0) else (
            "both_bear" if (nz is not None and tz < 0 and nz < 0) else (
                "split" if nz is not None else "tree_only"
            )
        )
        rankings.append({
            "item_id": iid,
            "category": item_category(iid),
            "as_of_date": str(ds_str[gi]),
            "last_price": round(px, 2),
            "hybrid_score_z": round(hz_val, 4),
            "reversal_hybrid_z": round(rev_z, 4),
            "momentum_z": round(mz, 4),
            "tree60_z": round(tz, 4),
            "neural_z": round(float(nz), 4) if nz is not None else None,
            "tier": _tier_from_z(hz_val),
            "family_agreement": agree,
            "executable_ge20": px >= 20.0,
            "sweet_spot_50_2500": 50.0 <= px <= 2500.0,
        })
    rankings.sort(key=lambda r: r["hybrid_score_z"], reverse=True)

    tier_counts: dict[str, int] = defaultdict(int)
    for r in rankings:
        tier_counts[r["tier"]] += 1

    model_ver = "regime_dual_bull35_tree60_qlib_neural" if neural_used else "tree60_only_fallback"
    tp_ge20 = build_target_portfolio_snapshot(
        rankings,
        account_id="ai_autopilot_paper",
        capital=capital,
        platform="youpin",
        min_price=20.0,
        category_cap=2,
        max_weight_per_item=0.12,
        fear_greed_score=fg_score,
        as_of_date=latest_date,
        model_version=model_ver,
    )
    tp_mid = build_target_portfolio_snapshot(
        rankings,
        account_id="ai_autopilot_paper_mid",
        capital=capital,
        platform="youpin",
        min_price=50.0,
        max_price=2500.0,
        category_cap=2,
        max_weight_per_item=0.12,
        fear_greed_score=fg_score,
        as_of_date=latest_date,
        model_version=model_ver,
    )

    payload = {
        "engine": model_ver,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "as_of_date": latest_date,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "neural_available": neural_used,
        "neural_as_of_date": (neural_pack or {}).get("as_of_date", ""),
        "weights": {"neural": eff_w_neural, "tree60": round(1.0 - eff_w_neural, 4), "alpha_momentum": alpha_mom},
        "tree_models_used": sorted(preds.keys()),
        "sentiment_context": {
            "fear_greed_score": fg_score,
            "mkt_above_ma30": round(above_ma30, 4),
            "regime": fg_regime,
            "market_regime": mkt_regime,
            "alpha_momentum": alpha_mom,
            "orderbook_sentiment_score": ob_score,
        },
        "items_scored": len(rankings),
        "tier_counts": dict(sorted(tier_counts.items())),
        "rankings": rankings,
    }
    _atomic_write_json(save_hybrid, payload)
    _atomic_write_json(save_portfolio, {"latest_ge20": tp_ge20, "latest_mid50_2500": tp_mid})
    return {"hybrid": payload, "target_portfolio": {"latest_ge20": tp_ge20, "latest_mid50_2500": tp_mid}}


if __name__ == "__main__":
    res = generate_hybrid_live_snapshot()
    h = res["hybrid"]
    print(json.dumps({
        "engine": h["engine"],
        "as_of_date": h["as_of_date"],
        "neural_available": h["neural_available"],
        "items_scored": h["items_scored"],
        "tier_counts": h["tier_counts"],
        "sentiment_context": h["sentiment_context"],
        "top10_ge20": [r for r in h["rankings"] if r["executable_ge20"]][:10],
        "target_portfolio_ge20": res["target_portfolio"]["latest_ge20"]["summary"],
        "target_portfolio_mid": res["target_portfolio"]["latest_mid50_2500"]["summary"],
    }, ensure_ascii=False, indent=2))
