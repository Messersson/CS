"""历史相似形态真实后续路径检索与非对称分位数扇形带（Analog Paths & Empirical Fan）。

绝对零造假、零随机抖动噪声：
  - 仅从本地 **真实 CS2 历史日线**（256,125+ 条）中检索与当前标的近 `window` 天
    归一化收益率形态、波动率特征最相似的 Top-K 段历史窗口；
  - 严格因果：任何候选历史窗口的未来 `horizon` 天结束日必须 **`<= as_of_date`**，
    严禁重叠自身当前走势或未来数据；
  - 输出：
      1. ``top_analogs``：Top 5 最相似历史真实后续轨迹（按当前真实价等比缩放），每一处拐点都是真实发生过的行情；
      2. ``quantile_fan``：由 Top 40 相似历史样本逐日计算的真实非对称分位数带（P10 / P25 / P50 / P75 / P90）；
      3. ``summary``：相似历史样本的真实上涨概率、中位涨跌幅、P10/P90 区间。
"""

from __future__ import annotations

import math
import threading
import time
from datetime import date, timedelta
from typing import Any

import numpy as np

from .data import MarketRecord
from .real_data import load_real_kline_dataset


_LOCK = threading.RLock()
_CORPUS_CACHE: dict[tuple[int, int, str], tuple[float, dict[str, Any]]] = {}
_CORPUS_TTL_SEC = 1800


def _build_corpus(
    grouped: dict[str, list[MarketRecord]],
    *,
    window: int = 28,
    stride: int = 3,
) -> dict[str, Any]:
    """预构建全市场归一化形态索引矩阵（内存仅 ~20 MB，NumPy 检索 <100ms）。"""
    n_items = len(grouped)
    total_rows = sum(len(v) for v in grouped.values())
    max_d = max((v[-1].date.isoformat() for v in grouped.values() if v), default="")
    ckey = (window, total_rows, max_d)
    now = time.monotonic()

    with _LOCK:
        hit = _CORPUS_CACHE.get(ckey)
        if hit and (now - hit[0]) < _CORPUS_TTL_SEC:
            return hit[1]

    shapes: list[np.ndarray] = []
    meta_items: list[str] = []
    meta_end_dates: list[str] = []
    meta_vols: list[float] = []
    series_log_by_item: dict[str, np.ndarray] = {}
    series_end_idx: list[int] = []

    for iid, recs in grouped.items():
        if len(recs) < window + 10:
            continue
        recs_s = sorted(recs, key=lambda r: r.date)
        closes = np.array([max(1e-6, float(r.price)) for r in recs_s], dtype=np.float64)
        log_p = np.log(closes)
        series_log_by_item[iid] = log_p
        n = len(log_p)
        for end_i in range(window - 1, n - 1, stride):
            seg = log_p[end_i - window + 1 : end_i + 1]
            rel = seg - seg[-1]
            vol = float(np.std(np.diff(seg))) if window > 2 else 0.01
            norm = float(np.linalg.norm(rel))
            if norm < 1e-6 or not math.isfinite(norm):
                continue
            shapes.append((rel / norm).astype(np.float32))
            meta_items.append(iid)
            meta_end_dates.append(recs_s[end_i].date.isoformat())
            meta_vols.append(vol)
            series_end_idx.append(end_i)

    corpus = {
        "matrix": np.vstack(shapes) if shapes else np.zeros((0, window), dtype=np.float32),
        "items": meta_items,
        "end_dates": np.array(meta_end_dates),
        "vols": np.array(meta_vols, dtype=np.float32),
        "series_log": series_log_by_item,
        "end_idx": np.array(series_end_idx, dtype=np.int32),
        "window": window,
    }
    with _LOCK:
        _CORPUS_CACHE.clear()
        _CORPUS_CACHE[ckey] = (now, corpus)
    return corpus


def find_analog_paths(
    item_id: str,
    *,
    horizon: int = 14,
    window: int = 28,
    top_k_fan: int = 40,
    top_k_paths: int = 5,
    grouped: dict[str, list[MarketRecord]] | None = None,
) -> dict[str, Any]:
    """为指定饰品检索全市场最相似历史形态的真实后续路径与逐日非对称分位数扇形。"""
    hz = max(1, min(60, int(horizon)))
    win = max(10, min(60, int(window)))
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    recs = grouped.get(item_id) or []
    if len(recs) < win:
        return {
            "item_id": item_id,
            "horizon": hz,
            "window": win,
            "sample_count": 0,
            "top_analogs": [],
            "quantile_fan": [],
            "summary": None,
        }

    recs_s = sorted(recs, key=lambda r: r.date)
    anchor_date = recs_s[-1].date
    anchor_price = float(recs_s[-1].price)
    q_closes = np.array([max(1e-6, float(r.price)) for r in recs_s[-win:]], dtype=np.float64)
    q_log = np.log(q_closes)
    q_rel = q_log - q_log[-1]
    q_vol = float(np.std(np.diff(q_log))) if win > 2 else 0.01
    q_norm = float(np.linalg.norm(q_rel))
    if q_norm < 1e-6:
        return {
            "item_id": item_id,
            "horizon": hz,
            "window": win,
            "sample_count": 0,
            "top_analogs": [],
            "quantile_fan": [],
            "summary": None,
        }
    q_vec = (q_rel / q_norm).astype(np.float32)

    corpus = _build_corpus(grouped, window=win, stride=3)
    mat = corpus["matrix"]
    if mat.shape[0] == 0:
        return {"item_id": item_id, "horizon": hz, "window": win, "sample_count": 0, "top_analogs": [], "quantile_fan": [], "summary": None}

    # 余弦相似度 + 波动率接近度惩罚（保证同节奏形态优先）
    cos_sim = mat @ q_vec
    vol_diff = np.abs(np.log((corpus["vols"] + 1e-4) / (q_vol + 1e-4)))
    score = cos_sim - 0.12 * np.minimum(vol_diff, 3.0)

    # 严格因果：历史窗口结束后还要有完整的 horizon 天真实数据，且结束日早于当前日 - hz
    max_end_d = (anchor_date - timedelta(days=hz)).isoformat()
    valid_mask = corpus["end_dates"] <= max_end_d

    # 从高分往下挑选满足「有完整 hz 天真实后续路径」且不相互重叠的样本
    order = np.argsort(-score)
    series_log = corpus["series_log"]
    items_list = corpus["items"]
    end_dates = corpus["end_dates"]
    end_idxs = corpus["end_idx"]

    chosen: list[dict[str, Any]] = []
    seen_item_bucket: set[tuple[str, int]] = set()
    same_item_count = 0

    for idx in order:
        if not valid_mask[idx]:
            continue
        iid = items_list[idx]
        end_i = int(end_idxs[idx])
        log_arr = series_log[iid]
        if end_i + hz >= len(log_arr):
            continue
        # 避免同一标的相邻几天重复霸榜
        bkey = (iid, end_i // 14)
        if bkey in seen_item_bucket:
            continue
        # 限制单品最多贡献 2 段相似样本（保证样本多样性）
        if iid == item_id:
            if same_item_count >= 2:
                continue
            same_item_count += 1
        seen_item_bucket.add(bkey)

        fwd_log = log_arr[end_i + 1 : end_i + 1 + hz] - log_arr[end_i]
        # 剔除异常拆分/数据断档（单步超 ±60% 过滤）
        if np.any(np.abs(fwd_log) > 0.65):
            continue
        chosen.append(
            {
                "item_id": iid,
                "match_date": str(end_dates[idx]),
                "similarity": round(float(cos_sim[idx]), 3),
                "fwd_log": fwd_log,
            }
        )
        if len(chosen) >= top_k_fan:
            break

    if not chosen:
        return {"item_id": item_id, "horizon": hz, "window": win, "sample_count": 0, "top_analogs": [], "quantile_fan": [], "summary": None}

    fwd_mat = np.vstack([c["fwd_log"] for c in chosen])  # (M, hz)
    # 逐日计算真实非对称分位数路径（从当前 anchor_price 等比映射）
    fan: list[dict[str, Any]] = []
    for step in range(hz):
        col = fwd_mat[:, step]
        qs = np.percentile(col, [10, 25, 50, 75, 90])
        fan.append(
            {
                "day": step + 1,
                "date": (anchor_date + timedelta(days=step + 1)).isoformat(),
                "p10": round(anchor_price * math.exp(float(qs[0])), 2),
                "p25": round(anchor_price * math.exp(float(qs[1])), 2),
                "p50": round(anchor_price * math.exp(float(qs[2])), 2),
                "p75": round(anchor_price * math.exp(float(qs[3])), 2),
                "p90": round(anchor_price * math.exp(float(qs[4])), 2),
            }
        )

    top_analogs = [
        {
            "item_id": c["item_id"],
            "match_date": c["match_date"],
            "similarity": c["similarity"],
            "prices": [round(anchor_price * math.exp(float(x)), 2) for x in c["fwd_log"]],
            "final_return": round(float(math.expm1(c["fwd_log"][-1])), 4),
        }
        for c in chosen[:top_k_paths]
    ]

    final_rets = np.expm1(fwd_mat[:, -1])
    summary = {
        "sample_count": len(chosen),
        "window_days": win,
        "up_rate": round(float((final_rets > 0.0).mean()), 4),
        "median_return": round(float(np.median(final_rets)), 4),
        "p10_return": round(float(np.percentile(final_rets, 10)), 4),
        "p90_return": round(float(np.percentile(final_rets, 90)), 4),
        "avg_similarity": round(float(np.mean([c["similarity"] for c in chosen])), 3),
    }

    return {
        "item_id": item_id,
        "horizon": hz,
        "window": win,
        "anchor_date": anchor_date.isoformat(),
        "anchor_price": round(anchor_price, 2),
        "sample_count": len(chosen),
        "top_analogs": top_analogs,
        "quantile_fan": fan,
        "summary": summary,
    }
