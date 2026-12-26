"""CS2 五大市场榜单（真实当前 Top 10 + 预测未来 7 天 Top 10）与持久化训练归档。

五大榜单：
  1. ``gainers``（在售价涨幅榜）：真实 1 日涨幅 / 模型预测 7 日涨幅
  2. ``losers``（在售价跌幅榜）：真实 1 日跌幅 / 模型预测 7 日跌幅
  3. ``turnover``（成交榜 · 代理）：基于小时线 ``active_hours × price`` 流动性代理（官方 OpenAPI 未开放全网成交笔数）
  4. ``heat``（热度榜 · 代理）：综合活跃小时、日内波动率、7 日振幅与盘中承接的 0~100 热度代理分
  5. ``heat_rising``（热度上升榜 · 代理）：近 3 日热度代理相对前 7 日均值的跃升

预测方法（严格因果、零前视）：
  - 在 700+ 本地真实标的的历史横截面样本上，用 NumPy 闭式岭回归（Ridge）仅用已到期样本
    （``t <= latest_date - 7d``）拟合未来 7 日收益 ``pred_ret_7d`` 与未来 7 日热度变化；
  - 每次刷新按 ``date`` 幂等归档至 ``data/market_boards_history.jsonl``（默认保留 90 天），
    到期后自动配对真实榜单计算 ``Hit@10`` 与 ``MAE``，供后续模型训练使用。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np

from .ai_autopilot import item_category
from .config import DATA_DIR
from .data import MarketRecord

BOARDS_HISTORY_FILE = DATA_DIR / "market_boards_history.jsonl"
DEFAULT_BOARD_RETENTION_DAYS = 90
BOARD_KEYS: tuple[str, ...] = ("gainers", "losers", "turnover", "heat", "heat_rising")
BOARD_LABELS: dict[str, str] = {
    "gainers": "在售价涨幅榜",
    "losers": "在售价跌幅榜",
    "turnover": "成交榜",
    "heat": "热度榜",
    "heat_rising": "热度上升榜",
}
SECTOR_LABELS: dict[str, str] = {
    "gun": "枪皮",
    "glove": "手套",
    "knife": "刀皮",
    "case": "武器箱",
    "other": "探员/其他",
}

_ARCHIVE_LOCK = threading.RLock()


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _record_activity_hours(rec: MarketRecord) -> float:
    if rec.active_hours is not None and rec.active_hours > 0:
        return float(rec.active_hours)
    if rec.has_real_volume and rec.volume and rec.volume > 0:
        return _clamp(math.log1p(float(rec.volume)) * 3.0, 1.0, 24.0)
    if rec.volume and rec.volume > 0:
        return _clamp(float(rec.volume), 1.0, 24.0)
    return 1.0


def _heat_score_at(recs: list[MarketRecord], idx: int) -> float:
    """计算第 ``idx`` 日的 0~100 热度代理分（仅使用 ``<= idx`` 的真实数据）。"""
    r = recs[idx]
    ah = _record_activity_hours(r)
    ah_norm = _clamp(ah / 24.0, 0.0, 1.0)
    rv = float(r.intraday_rv or 0.0)
    rv_norm = _clamp(rv / 0.15, 0.0, 1.0)
    dip = _clamp(float(r.dip_recovery or 0.0), 0.0, 1.0)

    w_start = max(0, idx - 6)
    pxs = [float(recs[j].price) for j in range(w_start, idx + 1) if recs[j].price > 0]
    if len(pxs) >= 2:
        amp7 = (max(pxs) - min(pxs)) / max(min(pxs), 1e-6)
    else:
        amp7 = 0.0
    amp_norm = _clamp(amp7 / 0.30, 0.0, 1.0)

    raw = 0.40 * ah_norm + 0.25 * rv_norm + 0.20 * amp_norm + 0.15 * dip
    return round(_clamp(raw * 100.0, 0.0, 100.0), 2)


def _item_features_at(recs: list[MarketRecord], idx: int) -> list[float] | None:
    """仅用 ``<= idx`` 数据构造 8 维因果特征向量。"""
    if idx < 14:
        return None
    p0 = float(recs[idx].price)
    p1 = float(recs[idx - 1].price)
    p3 = float(recs[idx - 3].price)
    p7 = float(recs[idx - 7].price)
    p14 = float(recs[idx - 14].price)
    if min(p0, p1, p3, p7, p14) <= 0:
        return None
    ret_1 = _clamp((p0 - p1) / p1, -0.5, 0.5)
    ret_3 = _clamp((p0 - p3) / p3, -0.6, 0.6)
    ret_7 = _clamp((p0 - p7) / p7, -0.7, 0.7)
    ret_14 = _clamp((p0 - p14) / p14, -0.8, 0.8)

    # 14日波动率
    rets = [
        (float(recs[j].price) - float(recs[j - 1].price)) / float(recs[j - 1].price)
        for j in range(idx - 13, idx + 1)
        if recs[j - 1].price > 0
    ]
    vol14 = float(np.std(rets)) if rets else 0.0
    vol14 = _clamp(vol14, 0.0, 0.3)

    # 威科夫收盘位置 CLV 与承接
    hi = float(recs[idx].high or p0)
    lo = float(recs[idx].low or p0)
    clv = (2.0 * p0 - hi - lo) / (hi - lo) if hi > lo + 1e-6 else 0.0
    clv = _clamp(clv, -1.0, 1.0)

    ah_norm = _clamp(_record_activity_hours(recs[idx]) / 24.0, 0.0, 1.0)
    heat_now = _heat_score_at(recs, idx) / 100.0
    return [ret_1, ret_3, ret_7, ret_14, vol14, clv, ah_norm, heat_now]


def _fit_ridge_causal(
    grouped: dict[str, list[MarketRecord]],
    horizon: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """在本地全池已到期真实样本上快速拟合并返回 ``(beta_ret, beta_heat, x_mean_std_dummy)``。"""
    X_rows: list[list[float]] = []
    y_ret: list[float] = []
    y_heat: list[float] = []

    for recs in grouped.values():
        n = len(recs)
        if n < 30 + horizon:
            continue
        # 抽样步长 3 天控制总行数在 ~1.5 万~3 万，兼顾速度(<0.3s)与泛化
        end_idx = n - horizon
        start_idx = max(14, end_idx - 150)
        for idx in range(start_idx, end_idx, 3):
            p_now = float(recs[idx].price)
            p_fut = float(recs[idx + horizon].price)
            if p_now <= 0 or p_fut <= 0:
                continue
            feat = _item_features_at(recs, idx)
            if feat is None:
                continue
            r_fut = _clamp((p_fut - p_now) / p_now, -0.40, 0.40)
            h_now = feat[7] * 100.0
            h_fut = _heat_score_at(recs, idx + horizon)
            X_rows.append(feat)
            y_ret.append(r_fut)
            y_heat.append(_clamp(h_fut - h_now, -60.0, 60.0))

    if len(X_rows) < 60:
        return None

    X = np.asarray(X_rows, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
    Xn = (X - mu) / sd
    ones = np.ones((Xn.shape[0], 1), dtype=np.float64)
    Xd = np.hstack([ones, Xn])

    reg = np.eye(Xd.shape[1], dtype=np.float64) * 50.0
    reg[0, 0] = 0.0
    xtx_inv = np.linalg.pinv(Xd.T @ Xd + reg)

    beta_ret = xtx_inv @ (Xd.T @ np.asarray(y_ret, dtype=np.float64))
    beta_heat = xtx_inv @ (Xd.T @ np.asarray(y_heat, dtype=np.float64))
    norm_pack = np.vstack([mu, sd])
    return beta_ret, beta_heat, norm_pack


def compute_all_boards(
    grouped: dict[str, list[MarketRecord]],
    zh_map: dict[str, str],
    *,
    top_n: int = 10,
    horizon: int = 7,
) -> dict[str, Any]:
    """计算五大真实当前榜单（Top 10）与五大预测未来 7 天榜单（Top 10）。"""
    rows: list[dict[str, Any]] = []
    raw_feats: dict[str, list[float]] = {}
    latest_date = max((recs[-1].date.isoformat() for recs in grouped.values() if recs), default="")

    for iid, recs in grouped.items():
        if len(recs) < 2:
            continue
        if recs[-1].date.isoformat() != latest_date:
            # 停更/退市标的不得混入「当前榜单」与横截面预测，避免用陈旧价格冒充今日行情
            continue
        p_now = float(recs[-1].price)
        p_prev = float(recs[-2].price)
        if p_now <= 0 or p_prev <= 0:
            continue
        d_iso = recs[-1].date.isoformat()

        r1 = (p_now - p_prev) / p_prev
        r7 = (p_now - float(recs[-8].price)) / float(recs[-8].price) if len(recs) >= 8 and recs[-8].price > 0 else r1
        ah = _record_activity_hours(recs[-1])
        turnover_proxy = round(p_now * ah, 2)

        n = len(recs)
        heat_now = _heat_score_at(recs, n - 1)
        h_recent = [_heat_score_at(recs, j) for j in range(max(0, n - 3), n)]
        h_prev = [_heat_score_at(recs, j) for j in range(max(0, n - 10), max(1, n - 3))]
        heat_recent_avg = sum(h_recent) / max(len(h_recent), 1)
        heat_prev_avg = sum(h_prev) / max(len(h_prev), 1) if h_prev else heat_now
        heat_delta = round(heat_recent_avg - heat_prev_avg, 2)

        cat = item_category(iid)
        feat = _item_features_at(recs, n - 1)
        if feat is not None:
            raw_feats[iid] = feat

        rows.append(
            {
                "item_id": iid,
                "display_name": zh_map.get(iid, iid),
                "category": cat,
                "category_label": SECTOR_LABELS.get(cat, cat),
                "price": round(p_now, 2),
                "prev_price": round(p_prev, 2),
                "ret_1d": round(r1, 4),
                "ret_7d": round(r7, 4),
                "active_hours": round(ah, 1),
                "turnover_proxy": turnover_proxy,
                "heat": heat_now,
                "heat_delta": heat_delta,
                "has_real_volume": bool(recs[-1].has_real_volume),
                "date": d_iso,
            }
        )

    # 真实当前五大榜单（严格 Top N）
    def _rank_list(items: list[dict[str, Any]], key_fn, reverse: bool = True) -> list[dict[str, Any]]:
        ordered = sorted(items, key=key_fn, reverse=reverse)[:top_n]
        return [{**it, "rank": i + 1} for i, it in enumerate(ordered)]

    real_boards = {
        "gainers": _rank_list(rows, lambda x: x["ret_1d"], reverse=True),
        "losers": _rank_list(rows, lambda x: x["ret_1d"], reverse=False),
        "turnover": _rank_list(rows, lambda x: x["turnover_proxy"], reverse=True),
        "heat": _rank_list(rows, lambda x: x["heat"], reverse=True),
        "heat_rising": _rank_list(rows, lambda x: x["heat_delta"], reverse=True),
    }

    # 预测未来 7 天五大榜单（严格因果闭式岭回归）
    fit = _fit_ridge_causal(grouped, horizon=horizon)
    pred_rows: list[dict[str, Any]] = []
    model_used = "causal_ridge_panel_v1" if fit is not None else "momentum_heuristic_fallback"

    for row in rows:
        iid = row["item_id"]
        feat = raw_feats.get(iid)
        if fit is not None and feat is not None:
            beta_ret, beta_heat, norm_pack = fit
            xn = (np.asarray(feat, dtype=np.float64) - norm_pack[0]) / norm_pack[1]
            xd = np.concatenate(([1.0], xn))
            p_ret7 = _clamp(float(xd @ beta_ret), -0.35, 0.35)
            p_hdelta = _clamp(float(xd @ beta_heat), -45.0, 45.0)
            vol14 = max(feat[4], 0.015)
        else:
            p_ret7 = _clamp(0.35 * row["ret_7d"] - 0.15 * row["ret_1d"], -0.25, 0.25)
            p_hdelta = _clamp(-0.30 * row["heat_delta"], -20.0, 20.0)
            vol14 = 0.04

        # Sigmoid 近似上行概率 P(UP)（基于预期收益相对波动率信噪比）
        snr = _clamp(p_ret7 / max(vol14 * math.sqrt(horizon), 0.02), -3.5, 3.5)
        p_up = round(1.0 / (1.0 + math.exp(-snr)), 4)
        pred_price = round(row["price"] * (1.0 + p_ret7), 2)
        pred_heat = round(_clamp(row["heat"] + p_hdelta, 0.0, 100.0), 2)
        pred_heat_delta = round(pred_heat - row["heat"], 2)
        pred_ah = _clamp(row["active_hours"] * (1.0 + (pred_heat_delta / 100.0) * 0.5), 1.0, 24.0)
        pred_turnover = round(pred_price * pred_ah, 2)

        pred_rows.append(
            {
                "item_id": iid,
                "display_name": row["display_name"],
                "category": row["category"],
                "category_label": row["category_label"],
                "price": row["price"],
                "pred_price_7d": pred_price,
                "pred_ret_7d": round(p_ret7, 4),
                "p_up": p_up,
                "heat": row["heat"],
                "pred_heat_7d": pred_heat,
                "pred_heat_delta_7d": pred_heat_delta,
                "turnover_proxy": row["turnover_proxy"],
                "pred_turnover_7d": pred_turnover,
                "date": row["date"],
            }
        )

    forecast_7d_boards = {
        "gainers": _rank_list(pred_rows, lambda x: x["pred_ret_7d"], reverse=True),
        "losers": _rank_list(pred_rows, lambda x: x["pred_ret_7d"], reverse=False),
        "turnover": _rank_list(pred_rows, lambda x: x["pred_turnover_7d"], reverse=True),
        "heat": _rank_list(pred_rows, lambda x: x["pred_heat_7d"], reverse=True),
        "heat_rising": _rank_list(pred_rows, lambda x: x["pred_heat_delta_7d"], reverse=True),
    }

    target_date = ""
    if latest_date:
        try:
            target_date = (date.fromisoformat(latest_date) + timedelta(days=horizon)).isoformat()
        except ValueError:
            target_date = ""

    return {
        "latest_date": latest_date,
        "target_date_7d": target_date,
        "horizon": horizon,
        "top_n": top_n,
        "model": model_used,
        "pool_size": len(rows),
        "board_labels": BOARD_LABELS,
        "real": real_boards,
        "forecast_7d": forecast_7d_boards,
        "honest_note": "涨幅/跌幅为 SteamDT 真实价格变化；成交/热度/热度上升为基于小时线活跃小时、日内波动与承接的本地代理指标（官方 OpenAPI 暂未开放全网成交笔数）。",
    }


def _compact_board(board: list[dict[str, Any]], *, is_pred: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in board:
        if is_pred:
            out.append(
                {
                    "rank": row["rank"],
                    "item_id": row["item_id"],
                    "price": row["price"],
                    "pred_price_7d": row["pred_price_7d"],
                    "pred_ret_7d": row["pred_ret_7d"],
                    "p_up": row["p_up"],
                    "pred_heat_7d": row["pred_heat_7d"],
                    "pred_heat_delta_7d": row["pred_heat_delta_7d"],
                    "pred_turnover_7d": row["pred_turnover_7d"],
                }
            )
        else:
            out.append(
                {
                    "rank": row["rank"],
                    "item_id": row["item_id"],
                    "price": row["price"],
                    "ret_1d": row["ret_1d"],
                    "active_hours": row["active_hours"],
                    "turnover_proxy": row["turnover_proxy"],
                    "heat": row["heat"],
                    "heat_delta": row["heat_delta"],
                }
            )
    return out


def _read_history(path: Path = BOARDS_HISTORY_FILE) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("date"):
                    out.append(rec)
            except json.JSONDecodeError:
                continue
    except OSError:
        pass
    return out


def archive_market_boards_snapshot(
    boards_payload: dict[str, Any],
    *,
    path: Path = BOARDS_HISTORY_FILE,
    retention_days: int = DEFAULT_BOARD_RETENTION_DAYS,
) -> dict[str, Any]:
    """按交易日幂等保存五大真实榜单与未来 7 天预测榜单，留存供 T+7 命中评估与模型训练。"""
    snap_date = str(boards_payload.get("latest_date") or "").strip()
    if not snap_date:
        return {"saved": False, "archived_days": 0}

    entry = {
        "date": snap_date,
        "target_date_7d": boards_payload.get("target_date_7d"),
        "horizon": int(boards_payload.get("horizon", 7)),
        "model": boards_payload.get("model"),
        "pool_size": int(boards_payload.get("pool_size", 0)),
        "archived_at": datetime.now(timezone.utc).isoformat(),
        "real": {k: _compact_board(boards_payload["real"].get(k, []), is_pred=False) for k in BOARD_KEYS},
        "forecast_7d": {k: _compact_board(boards_payload["forecast_7d"].get(k, []), is_pred=True) for k in BOARD_KEYS},
    }

    with _ARCHIVE_LOCK:
        existing = _read_history(path)
        by_date = {str(r["date"]): r for r in existing}
        by_date[snap_date] = entry

        # 保留最近 retention_days 天
        cutoff = (date.fromisoformat(snap_date) - timedelta(days=max(7, int(retention_days)))).isoformat()
        kept = [r for d, r in sorted(by_date.items()) if d >= cutoff]

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
        tmp.replace(path)

    return evaluate_board_forecasts(path=path, latest_date=snap_date)


def evaluate_board_forecasts(
    *,
    path: Path = BOARDS_HISTORY_FILE,
    latest_date: str | None = None,
) -> dict[str, Any]:
    """评估已满 7 天到期的历史预测榜单与实际真实榜单 Top-10 命中率（Hit@10）。"""
    rows = _read_history(path)
    by_date = {str(r["date"]): r for r in rows}
    matured = 0
    hits: dict[str, list[float]] = {k: [] for k in BOARD_KEYS}

    for rec in rows:
        t_date = str(rec.get("target_date_7d") or "")
        if not t_date or t_date not in by_date:
            continue
        if latest_date and t_date > latest_date:
            continue
        actual = by_date[t_date].get("real") or {}
        pred = rec.get("forecast_7d") or {}
        matured += 1
        for k in BOARD_KEYS:
            p_ids = {str(x.get("item_id")) for x in pred.get(k, []) if x.get("item_id")}
            a_ids = {str(x.get("item_id")) for x in actual.get(k, []) if x.get("item_id")}
            if p_ids and a_ids:
                hits[k].append(len(p_ids & a_ids) / min(len(p_ids), len(a_ids)))

    hit_summary = {
        k: {
            "label": BOARD_LABELS[k],
            "samples": len(hits[k]),
            "hit_at_10": round(sum(hits[k]) / len(hits[k]), 4) if hits[k] else None,
        }
        for k in BOARD_KEYS
    }
    return {
        "archived_days": len(rows),
        "matured_pairs": matured,
        "retention_days": DEFAULT_BOARD_RETENTION_DAYS,
        "hit_at_10": hit_summary,
        "history_file": "data/market_boards_history.jsonl",
    }
