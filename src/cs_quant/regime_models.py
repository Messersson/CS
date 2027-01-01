"""分市场状态（Regime-Aware）评估器与双专家模型（牛市动量 × 熊市超跌反转）。

针对真实 14d 账本诊断出的两大痛点做彻底修复：
  1. **修复命中率评估盲区**：
     - 预测变化幅度 `|pred_ret| < neutral_eps`（如 `naive` = `0.00%`）严格标注为 **中性（NEUTRAL）**，
       绝不误算为「看跌」污染胜率；
     - 并行报告 **绝对涨跌命中率**、**同期市场上涨基准率** 与 **相对大盘超额胜率**
       （`sign(pred_excess) == sign(ret_i - mkt_ret)`），彻底揭露「盲买大盘 vs 真选品能力」。
  2. **双市场状态（Regime-Aware）专家切换实验**：
     - 使用严格因果的 `fear_greed_score` 与 `mkt_above_ma30` 将交易日划为 `BEAR` / `NEUTRAL` / `BULL`；
     - 在已缓存的 `123,998` 行严格 Purged OOF（`tree60_oof.npz` + `qlib_alstm_gpu_oof.npz`）上
       对比：
         a) `hybrid_50_50_reversal`（现有冠军：偏熊市超跌回归基因）
         b) `momentum_cs`（严格因果截面动量因子：`z(ret_14) + z(ret_30) + z(dist_ma30)`）
         c) `regime_dual_expert`（按当日市场状态平滑切换：熊市重反转，牛市混入动量）
     - 同时在 `Qlib TopkDropoutStrategy(k=10, n_drop=3, hold=7, cap=2, max_w=12%, integer_qty=True)`
       上实测全区间真实扣费净收益。
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import DATA_DIR
from .data import MarketRecord
from .market_sentiment import _atomic_write_json, compute_daily_breadth_and_fear_greed
from .panel_ml import FEATURE_NAMES, _spearman_corr, build_panel_matrix
from .qlib_cs2_adapter import run_qlib_topk_dropout_cs2
from .real_data import load_real_kline_dataset

TREE60_OOF_FILE = DATA_DIR / "tree60_oof.npz"
NEURAL_OOF_FILE = DATA_DIR / "qlib_alstm_gpu_oof.npz"
PAIRED_14D_FILE = DATA_DIR / "paired_14d_dataset.json"
REGIME_REPORT_FILE = DATA_DIR / "regime_evaluation_report.json"


def classify_market_regime(fear_greed_score: float, above_ma30: float) -> str:
    """严格因果三状态划分：仅依赖当日 `<= t` 市场恐慌贪婪分与 MA30 宽度。"""
    fg = float(fear_greed_score)
    ma = float(above_ma30)
    if fg >= 55.0 and ma >= 0.60:
        return "BULL"
    if fg < 45.0 or ma < 0.50:
        return "BEAR"
    return "NEUTRAL"


def evaluate_paired_curves_honest(
    paired_path: Path = PAIRED_14D_FILE,
    *,
    neutral_eps: float = 1e-6,
) -> dict[str, Any]:
    """重新以无失真口径评估 `paired_14d_dataset.json`（中性预测不计入看跌 + 标注同期大盘基准）。"""
    if not paired_path.exists():
        return {"available": False, "models": []}
    pp = json.loads(paired_path.read_text(encoding="utf-8"))
    rows = [c for c in (pp.get("paired_curves") or []) if c.get("is_matured")]

    # 同期唯一行情底色
    uniq_moves: dict[tuple[str, str, int], float] = {}
    for c in rows:
        p0 = float(c.get("anchor_price") or 0.0)
        mc = c.get("matched_curve") or []
        if p0 <= 0.0 or not mc:
            continue
        ac = mc[-1].get("actual") if mc[-1].get("actual") is not None else mc[-1].get("real")
        if ac is None:
            continue
        uniq_moves[(str(c["item_id"]), str(c["as_of_date"]), int(c["horizon"]))] = (float(ac) - p0) / p0
    mv_arr = np.asarray(list(uniq_moves.values()), dtype=np.float64)
    base_up = float(np.mean(mv_arr > neutral_eps)) if len(mv_arr) else 0.0
    base_dn = float(np.mean(mv_arr < -neutral_eps)) if len(mv_arr) else 0.0
    base_mean = float(np.mean(mv_arr)) if len(mv_arr) else 0.0

    stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"n_total": 0, "n_dir": 0, "n_neutral": 0, "hit": 0, "pred_up": 0, "pred_dn": 0, "tp": 0, "tn": 0, "sum_mape": 0.0, "sum_rw": 0.0, "n_mape": 0}
    )
    for c in rows:
        mid = str(c.get("model_id") or "unknown")
        st = stats[mid]
        if c.get("mape") is not None and c.get("rw_mape") is not None:
            st["sum_mape"] += float(c["mape"])
            st["sum_rw"] += float(c["rw_mape"])
            st["n_mape"] += 1
        p0 = float(c.get("anchor_price") or 0.0)
        mc = c.get("matched_curve") or []
        if p0 <= 0.0 or not mc:
            continue
        pr = mc[-1].get("predicted") if mc[-1].get("predicted") is not None else mc[-1].get("pred")
        ac = mc[-1].get("actual") if mc[-1].get("actual") is not None else mc[-1].get("real")
        if pr is None or ac is None:
            continue
        rp = (float(pr) - p0) / p0
        ra = (float(ac) - p0) / p0
        if abs(ra) <= neutral_eps:
            continue
        st["n_total"] += 1
        if abs(rp) <= neutral_eps:
            st["n_neutral"] += 1
            continue
        pu = rp > 0.0
        au = ra > 0.0
        st["n_dir"] += 1
        st["hit"] += int(pu == au)
        st["pred_up"] += int(pu)
        st["pred_dn"] += int(not pu)
        st["tp"] += int(pu and au)
        st["tn"] += int((not pu) and (not au))

    out_models = []
    for mid, st in sorted(stats.items(), key=lambda kv: -(kv[1]["hit"] / max(1, kv[1]["n_dir"]))):
        nd = int(st["n_dir"])
        nm = int(st["n_mape"])
        hit = (st["hit"] / nd) if nd else None
        out_models.append({
            "model_id": mid,
            "n_dir_calls": nd,
            "n_neutral_skipped": int(st["n_neutral"]),
            "abs_hit_rate": round(hit, 4) if hit is not None else None,
            "edge_vs_always_up": round(hit - base_up, 4) if (hit is not None and base_up >= base_dn) else None,
            "pred_up": int(st["pred_up"]),
            "pred_dn": int(st["pred_dn"]),
            "tp": int(st["tp"]),
            "tn": int(st["tn"]),
            "mape": round(st["sum_mape"] / nm, 4) if nm else None,
            "rw_mape": round(st["sum_rw"] / nm, 4) if nm else None,
        })

    return {
        "available": True,
        "window": f"{pp.get('window_start', '')}..{pp.get('window_end', '')}",
        "unique_real_moves": len(mv_arr),
        "market_base_up_rate": round(base_up, 4),
        "market_base_down_rate": round(base_dn, 4),
        "market_mean_return": round(base_mean, 4),
        "models": out_models,
    }


def _z_by_date(vals: np.ndarray, dates: np.ndarray) -> np.ndarray:
    out = np.zeros_like(vals, dtype=np.float64)
    for d in np.unique(dates):
        m = dates == d
        sv = float(np.std(vals[m]))
        out[m] = (vals[m] - float(np.mean(vals[m]))) / sv if sv > 1e-8 else 0.0
    return out


def _eval_by_regime(
    scores: np.ndarray,
    dates: np.ndarray,
    fwd7: np.ndarray,
    regimes: np.ndarray,
) -> dict[str, Any]:
    """按 ALL / BULL / NEUTRAL / BEAR 分状态报告 Rank IC、Top-20 绝对/超额胜率与毛收益。"""
    out: dict[str, Any] = {}
    for bucket in ("ALL", "BULL", "NEUTRAL", "BEAR"):
        bm = np.ones(len(dates), dtype=bool) if bucket == "ALL" else (regimes == bucket)
        ics, top_exc_hits, top_abs_hits, top_gross, top_exc_ret, bot_exc_hits, mkt_up = [], [], [], [], [], [], []
        n_days = 0
        for d in np.unique(dates[bm]):
            dm = bm & (dates == d)
            if dm.sum() < 40:
                continue
            n_days += 1
            sd = scores[dm]
            rd = fwd7[dm]
            mu = float(np.mean(rd))
            ics.append(_spearman_corr(sd, rd))
            mkt_up.append(float(np.mean(rd > 0.0)))
            ord_hi = np.argsort(-sd)[:20]
            ord_lo = np.argsort(sd)[:20]
            top_abs_hits.append(float(np.mean(rd[ord_hi] > 0.0)))
            top_exc_hits.append(float(np.mean(rd[ord_hi] > mu)))
            bot_exc_hits.append(float(np.mean(rd[ord_lo] < mu)))
            top_gross.append(float(np.mean(rd[ord_hi])))
            top_exc_ret.append(float(np.mean(rd[ord_hi] - mu)))
        out[bucket] = {
            "days": n_days,
            "rank_ic": round(float(np.mean(ics)), 4) if ics else 0.0,
            "icir": round(float(np.mean(ics)) / max(1e-6, float(np.std(ics))), 3) if len(ics) > 1 else 0.0,
            "mkt_base_up_rate": round(float(np.mean(mkt_up)), 4) if mkt_up else 0.0,
            "top20_abs_hit": round(float(np.mean(top_abs_hits)), 4) if top_abs_hits else 0.0,
            "top20_excess_hit_vs_mkt": round(float(np.mean(top_exc_hits)), 4) if top_exc_hits else 0.0,
            "bot20_excess_hit_vs_mkt": round(float(np.mean(bot_exc_hits)), 4) if bot_exc_hits else 0.0,
            "top20_gross_7d": round(float(np.mean(top_gross)), 4) if top_gross else 0.0,
            "top20_excess_7d": round(float(np.mean(top_exc_ret)), 4) if top_exc_ret else 0.0,
        }
    return out


def run_regime_dual_expert_ablation(
    grouped: dict[str, list[MarketRecord]] | None = None,
    *,
    save_report: Path | None = REGIME_REPORT_FILE,
) -> dict[str, Any]:
    """在已缓存的 123,998 行真实 Purged OOF 上秒级实测牛/震/熊双专家对比。"""
    t0 = time.perf_counter()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    tree = np.load(TREE60_OOF_FILE, allow_pickle=True)
    neu = np.load(NEURAL_OOF_FILE, allow_pickle=True)

    panel = build_panel_matrix(grouped, horizon=7)
    fg = compute_daily_breadth_and_fear_greed(panel)
    fg_map = fg["daily_by_date"]
    idx_r14 = FEATURE_NAMES.index("ret_14d")
    idx_r30 = FEATURE_NAMES.index("ret_30d")
    idx_dm30 = FEATURE_NAMES.index("dist_ma30")

    # 严格因果动量因子 lookup: (date, item_id) -> raw momentum score
    mom_raw_map: dict[tuple[str, str], float] = {}
    pX = panel["X"]
    for d, i, r14, r30, dm30 in zip(
        panel["dates"], panel["items"], pX[:, idx_r14], pX[:, idx_r30], pX[:, idx_dm30]
    ):
        mom_raw_map[(str(d), str(i))] = 0.35 * float(r14) + 0.35 * float(r30) + 0.30 * float(dm30)

    n_map = {(str(d), str(i)): float(v) for d, i, v in zip(neu["dates"], neu["items"], neu["pred_neural_blend"])}

    ds_l, it_l, px_l, f7_l, tr_l, ne_l, mo_l, reg_l, fg_l = [], [], [], [], [], [], [], [], []
    for d, i, px, f7, pt in zip(tree["dates"], tree["items"], tree["prices"], tree["fwd7"], tree["pred_tree60"]):
        ds_s = str(d)
        it_s = str(i)
        nv = n_map.get((ds_s, it_s))
        mv = mom_raw_map.get((ds_s, it_s))
        if nv is None or mv is None or not math.isfinite(float(pt)) or not math.isfinite(nv):
            continue
        info = fg_map.get(ds_s, {})
        fg_s = float(info.get("fear_greed_score", 50.0))
        ma30 = float(info.get("mkt_above_ma30", 0.50))
        ds_l.append(ds_s)
        it_l.append(it_s)
        px_l.append(float(px))
        f7_l.append(float(f7))
        tr_l.append(float(pt))
        ne_l.append(nv)
        mo_l.append(mv)
        reg_l.append(classify_market_regime(fg_s, ma30))
        fg_l.append(fg_s)

    ds_a = np.asarray(ds_l)
    it_a = np.asarray(it_l)
    px_a = np.asarray(px_l, dtype=np.float64)
    f7_a = np.asarray(f7_l, dtype=np.float64)
    reg_a = np.asarray(reg_l)
    fg_a = np.asarray(fg_l, dtype=np.float64)

    hyb = _z_by_date(0.50 * _z_by_date(np.asarray(ne_l), ds_a) + 0.50 * _z_by_date(np.asarray(tr_l), ds_a), ds_a)
    mom = _z_by_date(np.asarray(mo_l, dtype=np.float64), ds_a)

    # 双专家平滑切换：仅牛市逐步注入动量（alpha_bull ∈ [0, 0.35]），熊市 100% 保留超跌反转冠军
    alpha_bull = np.where(reg_a == "BULL", 0.35, np.where(reg_a == "NEUTRAL", 0.10, 0.0))
    dual_35 = _z_by_date((1.0 - alpha_bull) * hyb + alpha_bull * mom, ds_a)

    alpha_bull_50 = np.where(reg_a == "BULL", 0.50, np.where(reg_a == "NEUTRAL", 0.15, 0.0))
    dual_50 = _z_by_date((1.0 - alpha_bull_50) * hyb + alpha_bull_50 * mom, ds_a)

    models = {
        "hybrid_50_50": hyb,
        "pure_momentum": mom,
        "regime_dual_bull35": dual_35,
        "regime_dual_bull50": dual_50,
    }
    regime_stats = {k: _eval_by_regime(v, ds_a, f7_a, reg_a) for k, v in models.items()}

    # 真实整件回放（Qlib TopkDropout k=10, drop=3, T+7, cap=2, max_w=12%, integer_qty=True）
    replays: dict[str, Any] = {}
    for name, arr in models.items():
        sc_m: dict[str, dict[str, float]] = defaultdict(dict)
        for d, i, v in zip(ds_a, it_a, arr):
            sc_m[str(d)][str(i)] = float(v)
        replays[f"{name}_liq20_youpin"] = run_qlib_topk_dropout_cs2(
            sc_m, grouped, platform="youpin", topk=10, n_drop=3, hold_thresh=7, rebalance_freq=7,
            min_price=20.0, category_cap=2, max_weight_per_item=0.12, integer_qty=True,
        )
        replays[f"{name}_mid50_2500_youpin"] = run_qlib_topk_dropout_cs2(
            sc_m, grouped, platform="youpin", topk=10, n_drop=3, hold_thresh=7, rebalance_freq=7,
            min_price=50.0, max_price=2500.0, category_cap=2, max_weight_per_item=0.12, integer_qty=True,
        )

    report = {
        "engine": "regime_aware_evaluation_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "aligned_rows": int(len(ds_a)),
        "paired_14d_honest_live": evaluate_paired_curves_honest(),
        "regime_breakdown": regime_stats,
        "integer_qty_replays": replays,
    }
    if save_report is not None:
        _atomic_write_json(save_report, report)
    return report


if __name__ == "__main__":
    print(json.dumps(run_regime_dual_expert_ablation(), ensure_ascii=False, indent=2))
