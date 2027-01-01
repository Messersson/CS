"""CS2 三层市场情绪与事件引擎（借鉴 GitHub 金融情绪与恐慌贪婪架构）。

参考架构（仅借鉴方法论，全部按 CS2 真实数据与严格 PIT 时点口径自研）：
  1. **Fear & Greed 市场宽度与恐慌贪婪指数**（借鉴 `hackingthemarkets/sentiment-fear-and-greed`）：
     - 完全由本地历史日线横截面因果计算（严格只用 `<= t` 当日及过去窗口，零未来泄漏）；
     - 产出 12 个截面/板块情绪特征（`mkt_adv_ratio_1d/7d`、`mkt_above_ma14/30`、
       `mkt_crash_share_7d`、`mkt_surge_share_7d`、`mkt_breadth_osc`、`mkt_disp_7d`、
       `mkt_fear_greed` [0..1]、`mkt_fg_delta_5d`、`sec_adv_ratio_7d`、`sec_fg_diff`）
       与 0–100 恐慌贪婪分档（`EXTREME_FEAR / FEAR / NEUTRAL / GREED / EXTREME_GREED`）。
  2. **盘口资金情绪**（借鉴 `cs2-skins-market-hub` 买卖压力监控）：
     - 直接读取 `data/market.sqlite3` 中真实 `quotes_pit` / `quotes_latest`
       （`bidding_count / (bidding_count + sell_count)`、买卖价差、跨平台离散度与 BUFF/悠悠溢价）；
     - 严格标明真实覆盖天数与时间跨度，绝不回填虚构历史盘口。
  3. **事件与文本情绪契约 + 规则/FinGPT 适配层**（借鉴 `AI4Finance-Foundation/FinGPT`、
     `ProsusAI/finBERT` 及 A 股设计书 `NewsEvent` PIT 规范）：
     - 追加式 JSONL 事件账本（`first_seen_at`、`dedup_key`、修订不覆盖、无文本 ≠ 中性）；
     - 仅含日期无时刻的历史事件保守按 `D 日 23:59:59+08:00` 生效；
     - 内置零依赖中英双语 CS2 事件词典打标器 + 可选 FinGPT/Ollama 结构化打标提示词与解析器。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .collector.store import market_db_path
from .config import DATA_DIR
from .data import MarketRecord
from .panel_ml import (
    CAT_TO_ID,
    FEATURE_NAMES,
    _mature_training_rows,
    _safe_float,
    _spearman_corr,
    build_panel_matrix,
    detect_ml_backends,
    item_category,
)
from .multi_horizon_stack import _compute_forward_excess_for_horizon, align_horizon_targets
from .quant_upgrades import cross_sectional_zscore
from .costs import sell_fee_only_model

SENTIMENT_LATEST_FILE = DATA_DIR / "market_sentiment_latest.json"
SENTIMENT_EVENTS_FILE = DATA_DIR / "cs2_sentiment_events.jsonl"
SENTIMENT_ABLATION_FILE = DATA_DIR / "market_sentiment_ablation.json"
BROAD_INDEX_CACHE_FILE = DATA_DIR / "steamdt_broad_index.json"

SENTIMENT_FEATURE_NAMES: tuple[str, ...] = (
    "mkt_adv_ratio_1d",
    "mkt_adv_ratio_7d",
    "mkt_above_ma14",
    "mkt_above_ma30",
    "mkt_crash_share_7d",
    "mkt_surge_share_7d",
    "mkt_breadth_osc",
    "mkt_disp_7d",
    "mkt_fear_greed",
    "mkt_fg_delta_5d",
    "sec_adv_ratio_7d",
    "sec_fg_diff",
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        delete=False,
        suffix=".tmp",
    ) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def classify_fear_greed_regime(score_0_100: float) -> str:
    """将 0–100 恐慌贪婪指数映射为标准市场情绪状态。"""
    s = float(score_0_100)
    if s < 25.0:
        return "EXTREME_FEAR"
    if s < 45.0:
        return "FEAR"
    if s < 55.0:
        return "NEUTRAL"
    if s < 75.0:
        return "GREED"
    return "EXTREME_GREED"


def _causal_expanding_pct_rank(values: np.ndarray, *, window: int = 90, min_history: int = 10) -> np.ndarray:
    """严格因果滚动百分位排名：第 t 点只与 `[max(0, t-window+1) .. t]` 比较（零未来泄漏）。"""
    n = len(values)
    out = np.full(n, 0.5, dtype=np.float64)
    for t in range(n):
        v = values[t]
        if not math.isfinite(v):
            continue
        start = max(0, t - window + 1)
        hist = values[start : t + 1]
        hist = hist[np.isfinite(hist)]
        if len(hist) < min_history:
            out[t] = 0.5
        else:
            out[t] = float(np.mean(hist <= v))
    return out


def compute_daily_breadth_and_fear_greed(
    panel: dict[str, Any],
    *,
    fg_window: int = 90,
    min_history: int = 10,
) -> dict[str, Any]:
    """从 `build_panel_matrix` 面板严格因果计算全市场宽度、CS2 恐慌贪婪指数与板块情绪。

    返回：
      - `dates`: 升序交易日列表
      - `daily`: 每日市场宽度与 Fear & Greed 指标列表
      - `daily_by_date`: `{date: dict}`
      - `sector_adv_7d`: `{(date, cat_id): float}`
      - `matrix`: `(N, 12)` 与 `panel['X']` 行对齐的情绪特征矩阵
      - `feature_names`: `SENTIMENT_FEATURE_NAMES`
    """
    X = panel["X"]
    dates = panel["dates"]
    cats = panel["cats"]
    idx_ret1 = FEATURE_NAMES.index("ret_1d")
    idx_ret7 = FEATURE_NAMES.index("ret_7d")
    idx_dma14 = FEATURE_NAMES.index("dist_ma14")
    idx_dma30 = FEATURE_NAMES.index("dist_ma30")
    idx_vol14 = FEATURE_NAMES.index("vol_14d")

    date_to_rows: dict[str, list[int]] = defaultdict(list)
    for row_i, d in enumerate(dates):
        date_to_rows[str(d)].append(row_i)

    sorted_dates = sorted(date_to_rows.keys())
    n_days = len(sorted_dates)

    adv_1d = np.full(n_days, 0.5, dtype=np.float64)
    adv_7d = np.full(n_days, 0.5, dtype=np.float64)
    above_ma14 = np.full(n_days, 0.5, dtype=np.float64)
    above_ma30 = np.full(n_days, 0.5, dtype=np.float64)
    crash_7d = np.zeros(n_days, dtype=np.float64)
    surge_7d = np.zeros(n_days, dtype=np.float64)
    disp_7d = np.zeros(n_days, dtype=np.float64)
    mkt_ret_7d = np.zeros(n_days, dtype=np.float64)
    mkt_vol_14d = np.zeros(n_days, dtype=np.float64)
    breadth_count = np.zeros(n_days, dtype=np.int32)
    sector_adv_7d: dict[tuple[str, int], float] = {}

    for ti, d in enumerate(sorted_dates):
        idxs = np.asarray(date_to_rows[d], dtype=np.int64)
        breadth_count[ti] = len(idxs)
        r1 = X[idxs, idx_ret1]
        r7 = X[idxs, idx_ret7]
        dm14 = X[idxs, idx_dma14]
        dm30 = X[idxs, idx_dma30]
        v14 = X[idxs, idx_vol14]

        adv_1d[ti] = float(np.mean(r1 > 0.0))
        adv_7d[ti] = float(np.mean(r7 > 0.0))
        above_ma14[ti] = float(np.mean(dm14 > 0.0))
        above_ma30[ti] = float(np.mean(dm30 > 0.0))
        crash_7d[ti] = float(np.mean(r7 < -0.08))
        surge_7d[ti] = float(np.mean(r7 > 0.08))
        disp_7d[ti] = float(np.std(r7)) if len(r7) > 1 else 0.0
        mkt_ret_7d[ti] = float(np.mean(r7))
        mkt_vol_14d[ti] = float(np.mean(v14))

        d_cats = cats[idxs]
        for cid in np.unique(d_cats):
            cm = d_cats == cid
            if np.sum(cm) >= 3:
                sector_adv_7d[(d, int(cid))] = float(np.mean(r7[cm] > 0.0))
            else:
                sector_adv_7d[(d, int(cid))] = adv_7d[ti]

    # 因果 7d 与 30d 宽度移动均值差（类 McClellan 震荡指标）
    adv_7d_ma7 = np.zeros(n_days, dtype=np.float64)
    adv_7d_ma30 = np.zeros(n_days, dtype=np.float64)
    for t in range(n_days):
        adv_7d_ma7[t] = float(np.mean(adv_7d[max(0, t - 6) : t + 1]))
        adv_7d_ma30[t] = float(np.mean(adv_7d[max(0, t - 29) : t + 1]))
    breadth_osc = adv_7d_ma7 - adv_7d_ma30

    # 5 维度等权因果 Fear & Greed Index ∈ [0, 1]（严格无未来信息）
    p_mom = _causal_expanding_pct_rank(mkt_ret_7d, window=fg_window, min_history=min_history)
    p_breadth = _causal_expanding_pct_rank(adv_7d, window=fg_window, min_history=min_history)
    p_trend = _causal_expanding_pct_rank(above_ma30, window=fg_window, min_history=min_history)
    p_low_panic = _causal_expanding_pct_rank(-crash_7d, window=fg_window, min_history=min_history)
    p_low_vol = _causal_expanding_pct_rank(-mkt_vol_14d, window=fg_window, min_history=min_history)

    fg_01 = np.clip(0.25 * p_mom + 0.25 * p_breadth + 0.20 * p_trend + 0.15 * p_low_panic + 0.15 * p_low_vol, 0.0, 1.0)
    fg_delta_5d = np.zeros(n_days, dtype=np.float64)
    for t in range(n_days):
        prev = fg_01[max(0, t - 5)]
        fg_delta_5d[t] = float(fg_01[t] - prev)

    daily: list[dict[str, Any]] = []
    daily_by_date: dict[str, dict[str, Any]] = {}
    for ti, d in enumerate(sorted_dates):
        score_100 = round(float(fg_01[ti] * 100.0), 2)
        rec = {
            "date": d,
            "items_count": int(breadth_count[ti]),
            "fear_greed_score": score_100,
            "regime": classify_fear_greed_regime(score_100),
            "fg_delta_5d": round(float(fg_delta_5d[ti] * 100.0), 2),
            "mkt_adv_ratio_1d": round(float(adv_1d[ti]), 4),
            "mkt_adv_ratio_7d": round(float(adv_7d[ti]), 4),
            "mkt_above_ma14": round(float(above_ma14[ti]), 4),
            "mkt_above_ma30": round(float(above_ma30[ti]), 4),
            "mkt_crash_share_7d": round(float(crash_7d[ti]), 4),
            "mkt_surge_share_7d": round(float(surge_7d[ti]), 4),
            "mkt_breadth_osc": round(float(breadth_osc[ti]), 4),
            "mkt_disp_7d": round(float(disp_7d[ti]), 4),
            "mkt_ret_7d": round(float(mkt_ret_7d[ti]), 4),
            "mkt_vol_14d": round(float(mkt_vol_14d[ti]), 4),
            "components": {
                "momentum": round(float(p_mom[ti] * 100.0), 1),
                "breadth": round(float(p_breadth[ti] * 100.0), 1),
                "trend_ma30": round(float(p_trend[ti] * 100.0), 1),
                "low_panic": round(float(p_low_panic[ti] * 100.0), 1),
                "low_volatility": round(float(p_low_vol[ti] * 100.0), 1),
            },
        }
        daily.append(rec)
        daily_by_date[d] = rec

    # 行对齐特征矩阵 (N, 12)
    n_rows = X.shape[0]
    S = np.zeros((n_rows, len(SENTIMENT_FEATURE_NAMES)), dtype=np.float32)
    for row_i, d in enumerate(dates):
        ds = str(d)
        cid = int(cats[row_i])
        rec = daily_by_date[ds]
        s_adv = sector_adv_7d.get((ds, cid), rec["mkt_adv_ratio_7d"])
        S[row_i, 0] = rec["mkt_adv_ratio_1d"]
        S[row_i, 1] = rec["mkt_adv_ratio_7d"]
        S[row_i, 2] = rec["mkt_above_ma14"]
        S[row_i, 3] = rec["mkt_above_ma30"]
        S[row_i, 4] = rec["mkt_crash_share_7d"]
        S[row_i, 5] = rec["mkt_surge_share_7d"]
        S[row_i, 6] = rec["mkt_breadth_osc"]
        S[row_i, 7] = rec["mkt_disp_7d"]
        S[row_i, 8] = rec["fear_greed_score"] / 100.0
        S[row_i, 9] = rec["fg_delta_5d"] / 100.0
        S[row_i, 10] = s_adv
        S[row_i, 11] = s_adv - rec["mkt_adv_ratio_7d"]

    return {
        "dates": sorted_dates,
        "daily": daily,
        "daily_by_date": daily_by_date,
        "sector_adv_7d": sector_adv_7d,
        "matrix": S,
        "feature_names": SENTIMENT_FEATURE_NAMES,
    }


def compute_orderbook_sentiment(
    db_path: Path | None = None,
    *,
    as_of_iso: str | None = None,
) -> dict[str, Any]:
    """从 SQLite `quotes_pit` 读取真实盘口情绪（严格 PIT，不回填历史）。"""
    path = db_path if db_path is not None else market_db_path()
    if not path.exists():
        return {"available": False, "reason": "db_missing", "rows": 0}

    try:
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        if as_of_iso:
            rows = conn.execute(
                """
                SELECT item_id, platform, captured_at, sell_price, sell_count, bidding_price, bidding_count
                FROM quotes_pit
                WHERE captured_at <= ?
                """,
                (as_of_iso,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT item_id, platform, captured_at, sell_price, sell_count, bidding_price, bidding_count
                FROM quotes_pit
                """
            ).fetchall()
        conn.close()
    except sqlite3.Error as exc:
        return {"available": False, "reason": f"sqlite_error:{exc}", "rows": 0}

    if not rows:
        return {"available": False, "reason": "empty_quotes_pit", "rows": 0}

    # 按 (item_id, platform) 取 as_of 前最新一条
    latest_pair: dict[tuple[str, str], dict[str, Any]] = {}
    dates_seen: set[str] = set()
    items_seen: set[str] = set()
    for r in rows:
        cap = str(r["captured_at"] or "")
        if len(cap) >= 10:
            dates_seen.add(cap[:10])
        iid = str(r["item_id"])
        plat = str(r["platform"]).upper()
        items_seen.add(iid)
        key = (iid, plat)
        prev = latest_pair.get(key)
        if prev is None or cap >= prev["captured_at"]:
            latest_pair[key] = {
                "item_id": iid,
                "platform": plat,
                "captured_at": cap,
                "sell_price": _safe_float(r["sell_price"], 0.0),
                "sell_count": max(0, int(r["sell_count"] or 0)),
                "bidding_price": _safe_float(r["bidding_price"], 0.0),
                "bidding_count": max(0, int(r["bidding_count"] or 0)),
            }

    pressures: list[float] = []
    spreads: list[float] = []
    by_item: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in latest_pair.values():
        sc, bc = rec["sell_count"], rec["bidding_count"]
        if sc + bc > 0:
            pressures.append(bc / (sc + bc))
        sp, bp = rec["sell_price"], rec["bidding_price"]
        if sp > 0 and bp > 0 and bp <= sp * 1.05:
            spreads.append((sp - bp) / sp)
        by_item[rec["item_id"]][rec["platform"]] = rec

    buff_youpin_premiums: list[float] = []
    cross_disps: list[float] = []
    for iid, pm in by_item.items():
        s_prices = [v["sell_price"] for v in pm.values() if v["sell_price"] > 0]
        if len(s_prices) >= 2:
            med = float(np.median(s_prices))
            if med > 0:
                cross_disps.append((max(s_prices) - min(s_prices)) / med)
        b = pm.get("BUFF", {}).get("sell_price", 0.0)
        y = pm.get("YOUPIN", {}).get("sell_price", 0.0)
        if b > 0 and y > 0:
            buff_youpin_premiums.append((b - y) / y)

    distinct_days = len(dates_seen)
    avg_pressure = float(np.mean(pressures)) if pressures else None
    return {
        "available": True,
        "rows": len(rows),
        "latest_pairs": len(latest_pair),
        "items_covered": len(items_seen),
        "distinct_days": distinct_days,
        "captured_date_min": min(dates_seen) if dates_seen else "",
        "captured_date_max": max(dates_seen) if dates_seen else "",
        "avg_bid_ask_pressure": round(avg_pressure, 4) if avg_pressure is not None else None,
        "orderbook_sentiment_score": round(avg_pressure * 100.0, 1) if avg_pressure is not None else None,
        "avg_spread_pct": round(float(np.mean(spreads)), 4) if spreads else None,
        "avg_cross_platform_disp": round(float(np.mean(cross_disps)), 4) if cross_disps else None,
        "avg_buff_vs_youpin_premium": round(float(np.mean(buff_youpin_premiums)), 4) if buff_youpin_premiums else None,
        "backtest_ready": distinct_days >= 30,
        "note": (
            "盘口情绪历史已达可回测阈值（≥30 天）。"
            if distinct_days >= 30
            else f"当前仅积累 {distinct_days} 天真实 PIT 盘口，仅用于实时辅助观察，严禁回填历史。"
        ),
    }


# ---------------------------------------------------------------------------
# 第 3 层：NewsEvent PIT 账本 + 中英双语 CS2 事件词典 + FinGPT/Ollama 适配
# ---------------------------------------------------------------------------

_CS2_EVENT_RULES: list[tuple[str, float, tuple[str, ...]]] = [
    ("BAN_WAVE", -0.75, ("vac ban", "ban wave", "trade ban", "封号", "封禁潮", "红锁")),
    ("TRADE_POLICY", -0.60, ("trade lock", "trade hold", "7 day", "7天", "交易冷却", "限制交易", "更新交易规则")),
    ("CASE_DROP_CHANGE", 0.55, ("discontinued", "removed from drop", "rare drop", "移出掉落", "绝版", "停掉", "停产")),
    ("STICKER_SALE", -0.35, ("sticker sale", "75% off", "印花打折", "胶囊打折", "二折", "打折促销")),
    ("MAJOR_ESPORTS", 0.25, ("major", "cologne", "katowice", "iem", "blast", "大赛", "锦标赛")),
    ("VALVE_UPDATE", 0.0, ("release notes", "patch notes", "update", "更新日志", "补丁", "官方更新")),
]

_BULLISH_TERMS: tuple[str, ...] = (
    "surge", "breakout", "all-time high", "discontinued", "rare drop", "buff", "new animation",
    "暴涨", "拉盘", "起飞", "抄底", "接盘强", "绝版", "稀缺", "供不应求", "大涨", "回暖", "利好",
)
_BEARISH_TERMS: tuple[str, ...] = (
    "crash", "dump", "panic", "sell-off", "ban wave", "nerf", "oversupply", "discount", "sale",
    "暴跌", "砸盘", "崩盘", "恐慌", "抛售", "腰斩", "红锁", "利空", "打折", "滞销", "踩踏",
)


def _conservative_first_seen_iso(raw_ts: str | None) -> str:
    """若仅给日期无时刻，保守按当日 `23:59:59+08:00` 生效（与 A 股设计书口径一致）。"""
    text = str(raw_ts or "").strip()
    if not text:
        return datetime.now(timezone.utc).isoformat()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return f"{text}T23:59:59+08:00"
    return text


def _parse_iso_dt(text: str) -> datetime | None:
    s = str(text or "").strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def make_event_dedup_key(source: str, title_or_text: str, published_at: str) -> str:
    norm = re.sub(r"\s+", " ", f"{source}|{str(published_at)[:10]}|{title_or_text.strip().lower()}")
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def score_cs2_event_text(text: str) -> dict[str, Any]:
    """规则/词典 CS2 事件打标器（零外部依赖；空白文本返回 None，不伪装中性）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return {
            "event_type": "EMPTY",
            "sentiment_score": None,
            "label": "missing",
            "matched_terms": [],
            "labeler_version": "cs2-lexicon-v1",
        }
    low = cleaned.lower()
    event_type = "OTHER"
    base_score = 0.0
    matched: list[str] = []

    for etype, prior, kws in _CS2_EVENT_RULES:
        hits = [k for k in kws if k in low]
        if hits:
            event_type = etype
            base_score = prior
            matched.extend(hits)
            break

    bull_hits = [k for k in _BULLISH_TERMS if k in low]
    bear_hits = [k for k in _BEARISH_TERMS if k in low]
    matched.extend(bull_hits)
    matched.extend(bear_hits)
    term_score = (len(bull_hits) - len(bear_hits)) / max(1.0, math.sqrt(len(bull_hits) + len(bear_hits) + 1.0))

    raw = 0.55 * base_score + 0.45 * term_score if base_score != 0.0 else term_score
    score = max(-1.0, min(1.0, round(raw, 4)))
    if score >= 0.15:
        label = "bullish"
    elif score <= -0.15:
        label = "bearish"
    else:
        label = "neutral"

    return {
        "event_type": event_type,
        "sentiment_score": score,
        "label": label,
        "matched_terms": sorted(set(matched)),
        "labeler_version": "cs2-lexicon-v1",
    }


def append_sentiment_event(
    *,
    source: str,
    text: str,
    published_at: str,
    first_seen_at: str | None = None,
    entities: list[str] | None = None,
    events_path: Path = SENTIMENT_EVENTS_FILE,
    label_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """追加一条严格 PIT 去重的 CS2 情绪事件（绝不覆盖历史事件）。"""
    dedup_key = make_event_dedup_key(source, text, published_at)
    existing_keys: set[str] = set()
    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                existing_keys.add(str(json.loads(s).get("dedup_key", "")))
            except json.JSONDecodeError:
                continue
    if dedup_key in existing_keys:
        return {"status": "duplicate", "dedup_key": dedup_key}

    scored = label_override if label_override is not None else score_cs2_event_text(text)
    record = {
        "dedup_key": dedup_key,
        "source": str(source).strip() or "unknown",
        "published_at": _conservative_first_seen_iso(published_at),
        "first_seen_at": _conservative_first_seen_iso(first_seen_at or published_at),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "text_summary": str(text or "").strip()[:500],
        "entities": list(entities or []),
        "event_type": scored.get("event_type", "OTHER"),
        "sentiment_score": scored.get("sentiment_score"),
        "label": scored.get("label", "missing"),
        "matched_terms": list(scored.get("matched_terms") or []),
        "labeler_version": str(scored.get("labeler_version") or "cs2-lexicon-v1"),
    }
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"status": "appended", "record": record}


def query_events_as_of(
    as_of_iso: str,
    *,
    events_path: Path = SENTIMENT_EVENTS_FILE,
) -> list[dict[str, Any]]:
    """严格 PIT 查询：仅返回 `first_seen_at <= as_of_iso` 的事件（杜绝公告穿越）。"""
    cutoff = _parse_iso_dt(as_of_iso)
    if cutoff is None or not events_path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        seen_dt = _parse_iso_dt(str(obj.get("first_seen_at") or ""))
        if seen_dt is not None and seen_dt <= cutoff:
            out.append(obj)
    return out


def build_fingpt_sentiment_prompt(text: str, entities: list[str] | None = None) -> str:
    """生成 FinGPT / Ollama 兼容的结构化 CS2 市场情绪打标提示词。"""
    ent = ", ".join(entities or []) or "CS2 全市场"
    return (
        "你是 CS2 饰品市场量化研究助手。请仅基于下面文本判断它对相关饰品价格的短期（7日）供需情绪影响，"
        "严格输出单行 JSON，禁止编造价格或给出下单指令。\n"
        f"关注标的：{ent}\n"
        f"文本：{text.strip()[:800]}\n"
        '输出格式：{"event_type":"VALVE_UPDATE|CASE_DROP_CHANGE|MAJOR_ESPORTS|STICKER_SALE|TRADE_POLICY|BAN_WAVE|OTHER",'
        '"sentiment_score": -1.0到1.0之间的浮点数, "label":"bullish|bearish|neutral", "reason":"一句话依据"}'
    )


def parse_llm_sentiment_json(raw: str, *, labeler_version: str = "fingpt-llm-v1") -> dict[str, Any] | None:
    """稳健解析大模型返回的 JSON 情绪结果；失败返回 None。"""
    text = str(raw or "").strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        score = max(-1.0, min(1.0, float(obj["sentiment_score"])))
        label = str(obj.get("label") or ("bullish" if score >= 0.15 else ("bearish" if score <= -0.15 else "neutral"))).lower()
        if label not in ("bullish", "bearish", "neutral"):
            label = "neutral"
        return {
            "event_type": str(obj.get("event_type") or "OTHER"),
            "sentiment_score": round(score, 4),
            "label": label,
            "reason": str(obj.get("reason") or "")[:200],
            "labeler_version": labeler_version,
        }
    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _summarize_events_store(events_path: Path = SENTIMENT_EVENTS_FILE) -> dict[str, Any]:
    if not events_path.exists():
        return {"available": False, "rows": 0, "note": "尚未采集真实事件，仅已就绪 PIT 账本与双语词典/LLM 打标器。"}
    rows = []
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rows.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    if not rows:
        return {"available": False, "rows": 0, "note": "事件账本为空。"}
    scores = [float(r["sentiment_score"]) for r in rows if r.get("sentiment_score") is not None]
    return {
        "available": True,
        "rows": len(rows),
        "scored_rows": len(scores),
        "avg_sentiment_score": round(float(np.mean(scores)), 4) if scores else None,
        "note": "仅基于 first_seen_at <= as_of 的真实事件。",
    }


# ---------------------------------------------------------------------------
# 消融实验：纯量价基线 vs +12 因果市场/板块情绪特征 + 组合约束（品类上限 + FG 仓位过滤）
# ---------------------------------------------------------------------------

def _fit_trimmed_v4_core(
    X_tr: np.ndarray,
    ds_tr: np.ndarray,
    targets_by_hz: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    X_te: np.ndarray,
    ds_te: np.ndarray,
    test_start_date: str,
    *,
    backends: dict[str, str | None],
) -> dict[str, np.ndarray]:
    """精简强化版 v4 核心（已剔除表现落后的 huber_h7），保留 5 强：cat_qsm_h5/h3 + et_bag_h3 + lgb_rank_h7/h3。"""
    from .alpha_engine_v4 import _fit_cat_qsm, _fit_et_bag, _fit_lgb_rank

    preds: dict[str, np.ndarray] = {}
    for hz in (3, 5, 7):
        if hz not in targets_by_hz:
            continue
        exc_h, end_h, val_h = targets_by_hz[hz]
        mature = val_h & _mature_training_rows(end_h, test_start_date)
        if mature.sum() < 150:
            continue
        Xh, dh, eh = X_tr[mature], ds_tr[mature], exc_h[mature]
        if backends.get("catboost"):
            p = _fit_cat_qsm(Xh, dh, eh, X_te, ds_te, horizon=hz, seeds=(42,))
            if p is not None:
                preds[f"cat_qsm_h{hz}"] = p
        if backends.get("lightgbm") and hz in (3, 7):
            p = _fit_lgb_rank(Xh, dh, eh, X_te, ds_te, horizon=hz, seed=42 + hz)
            if p is not None:
                preds[f"lgb_rank_h{hz}"] = p
        if hz == 3:
            preds["et_bag_h3"] = _fit_et_bag(Xh, dh, eh, X_te, ds_te, horizon=3, seed=45)

    weights = {
        "cat_qsm_h5": 0.25,
        "cat_qsm_h3": 0.20,
        "cat_qsm_h7": 0.10,
        "lgb_rank_h7": 0.15,
        "lgb_rank_h3": 0.10,
        "et_bag_h3": 0.20,
    }
    parts = [(w, preds[k]) for k, w in weights.items() if k in preds]
    ws = sum(w for w, _ in parts)
    return {
        **preds,
        "core_blend": cross_sectional_zscore(sum((w / ws) * a for w, a in parts), ds_te),
    }


def _simulate_policy_replay(
    scores_by_date: dict[str, dict[str, float]],
    grouped: dict[str, list[MarketRecord]],
    fg_by_date: dict[str, dict[str, Any]],
    *,
    platform: str = "youpin",
    initial_capital: float = 100_000.0,
    top_k: int = 10,
    hold_days: int = 7,
    slippage_bps: float = 20.0,
    min_price: float = 20.0,
    max_price: float | None = None,
    category_cap: int | None = None,
    fg_regime_sizing: bool = False,
    skip_extreme_greed: bool = False,
    rebalance_stride_days: int = 7,
) -> dict[str, Any]:
    """严格因果 T+7 账户回放（含三元归因：毛利 / 手续费 / 滑点 / 品类上限拦截 / FG 仓位缩放）。"""
    fee_model = sell_fee_only_model(platform)
    sell_fee = float(fee_model.fee_rate)
    slip = slippage_bps / 10_000.0

    price_open: dict[str, dict[str, float]] = {}
    price_close: dict[str, dict[str, float]] = {}
    for iid, recs in grouped.items():
        for r in recs:
            ds = r.date.isoformat() if hasattr(r.date, "isoformat") else str(r.date)
            op = r.open if (r.open is not None and r.open > 0) else r.price
            price_open.setdefault(ds, {})[iid] = float(op)
            price_close.setdefault(ds, {})[iid] = float(r.price)

    sig_dates = sorted(scores_by_date.keys())
    all_dates = sorted(price_close.keys())
    if not sig_dates:
        return {"net_return": 0.0, "buys": 0}
    date_idx = {d: i for i, d in enumerate(all_dates)}
    start_i = date_idx.get(sig_dates[0], 0)
    sim_dates = all_dates[start_i:]

    cash = initial_capital
    lots: list[dict[str, Any]] = []
    equity_curve: list[float] = []
    buys = 0
    sells = 0
    wins = 0
    gross_pnl = 0.0
    total_fees = 0.0
    total_slip = 0.0
    cat_skipped = 0
    exposure_sum = 0.0
    next_reb_idx = 0

    for step_i, d in enumerate(sim_dates):
        # 1. 到期卖出（严格 >= hold_days，使用当日开盘价）
        kept: list[dict[str, Any]] = []
        for lot in lots:
            if step_i >= lot["unlock_step"]:
                px = price_open.get(d, {}).get(lot["item_id"], lot["last_px"])
                fill_px = px * (1.0 - slip)
                gross_val = lot["qty"] * fill_px
                fee = gross_val * sell_fee
                cash += gross_val - fee
                g = lot["qty"] * (px - lot["ref_buy_px"])
                gross_pnl += g
                total_fees += fee
                total_slip += lot["qty"] * (lot["buy_slip"] + px * slip)
                pnl = (gross_val - fee) - lot["cost"]
                if pnl > 0:
                    wins += 1
                sells += 1
            else:
                kept.append(lot)
        lots = kept

        # 2. 按 stride 调仓（用前一日信号在今日开盘价执行，零前视）
        if step_i >= next_reb_idx and step_i > 0:
            prev_d = sim_dates[step_i - 1]
            sc_map = scores_by_date.get(prev_d)
            if sc_map:
                next_reb_idx = step_i + rebalance_stride_days
                fg_info = fg_by_date.get(prev_d, {})
                fg_score = float(fg_info.get("fear_greed_score", 50.0))
                fg_delta = float(fg_info.get("fg_delta_5d", 0.0))

                # A 股设计书风格：情绪作为仓位状态过滤（Regime Sizing）
                scale = 1.0
                if skip_extreme_greed and fg_score >= 78.0:
                    scale = 0.0
                elif fg_regime_sizing:
                    if fg_score < 25.0:
                        scale = 1.0 if fg_delta >= -5.0 else 0.75
                    elif fg_score < 55.0:
                        scale = 1.0
                    elif fg_score < 75.0:
                        scale = 0.75
                    else:
                        scale = 0.45

                if scale > 0.0 and len(lots) < top_k:
                    slots = top_k - len(lots)
                    cat_counts: dict[str, int] = defaultdict(int)
                    held_ids = set()
                    for lot in lots:
                        cat_counts[item_category(lot["item_id"])] += 1
                        held_ids.add(lot["item_id"])

                    ranked = sorted(sc_map.items(), key=lambda kv: kv[1], reverse=True)
                    picks: list[tuple[str, float]] = []
                    for iid, sc in ranked:
                        if iid in held_ids:
                            continue
                        px = price_open.get(d, {}).get(iid)
                        if px is None or px < min_price:
                            continue
                        if max_price is not None and px > max_price:
                            continue
                        cat = item_category(iid)
                        if category_cap is not None and cat_counts[cat] >= category_cap:
                            cat_skipped += 1
                            continue
                        picks.append((iid, px))
                        cat_counts[cat] += 1
                        if len(picks) >= slots:
                            break

                    if picks:
                        equity_now = cash + sum(l["qty"] * price_close.get(d, {}).get(l["item_id"], l["last_px"]) for l in lots)
                        target_budget = min(cash, equity_now * scale)
                        per_slot = target_budget / max(1, len(picks))
                        for iid, px in picks:
                            fill_px = px * (1.0 + slip)
                            qty = per_slot / fill_px
                            cost = qty * fill_px
                            if cost <= cash + 1e-6:
                                cash = max(0.0, cash - cost)
                                lots.append({
                                    "item_id": iid,
                                    "qty": qty,
                                    "cost": cost,
                                    "ref_buy_px": px,
                                    "buy_slip": px * slip,
                                    "last_px": px,
                                    "unlock_step": step_i + hold_days,
                                })
                                buys += 1

        # 3. 收盘盯市
        pos_val = 0.0
        for lot in lots:
            cpx = price_close.get(d, {}).get(lot["item_id"], lot["last_px"])
            lot["last_px"] = cpx
            pos_val += lot["qty"] * cpx
        eq = cash + pos_val
        equity_curve.append(eq)
        exposure_sum += (pos_val / eq) if eq > 0 else 0.0

    # 期末平仓估值（按扣除卖出费与滑点后净值结算，保证可比）
    for lot in lots:
        px = lot["last_px"]
        fill_px = px * (1.0 - slip)
        gross_val = lot["qty"] * fill_px
        fee = gross_val * sell_fee
        cash += gross_val - fee
        gross_pnl += lot["qty"] * (px - lot["ref_buy_px"])
        total_fees += fee
        total_slip += lot["qty"] * (lot["buy_slip"] + px * slip)
        if (gross_val - fee) > lot["cost"]:
            wins += 1
        sells += 1
    lots = []
    if equity_curve:
        equity_curve[-1] = cash

    arr = np.asarray(equity_curve, dtype=np.float64)
    peaks = np.maximum.accumulate(arr)
    max_dd = float(np.min((arr - peaks) / np.maximum(1e-9, peaks))) if len(arr) else 0.0
    net_ret = (cash - initial_capital) / initial_capital
    return {
        "net_return": round(net_ret, 4),
        "final_equity": round(cash, 2),
        "max_drawdown": round(max_dd, 4),
        "gross_pnl": round(gross_pnl, 2),
        "fees": round(total_fees, 2),
        "slippage": round(total_slip, 2),
        "fee_drag_pct_of_capital": round((total_fees + total_slip) / initial_capital, 4),
        "buys": buys,
        "sells": sells,
        "win_rate": round(wins / sells, 4) if sells else 0.0,
        "avg_exposure": round(exposure_sum / max(1, len(sim_dates)), 4),
        "category_capped_skips": cat_skipped,
    }


def _eval_rank_metrics(
    preds: np.ndarray,
    ds: np.ndarray,
    fwd7: np.ndarray,
    tb: np.ndarray,
    valid: np.ndarray,
    fee_buff: float,
    fee_youpin: float,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    m = valid if mask is None else (valid & mask)
    ics: list[float] = []
    top_gross: list[float] = []
    tb_wins: list[float] = []
    for d in np.unique(ds[m]):
        dm = m & (ds == d)
        if dm.sum() < 30:
            continue
        ic = _spearman_corr(preds[dm], fwd7[dm])
        if math.isfinite(ic):
            ics.append(ic)
        order = np.argsort(-preds[dm])[:20]
        r_top = fwd7[dm][order]
        tb_top = tb[dm][order]
        top_gross.append(float(np.mean(r_top)))
        tb_wins.append(float(np.mean(tb_top > 0)))
    mean_ic = float(np.mean(ics)) if ics else 0.0
    std_ic = float(np.std(ics)) if len(ics) > 1 else 1e-9
    g = float(np.mean(top_gross)) if top_gross else 0.0
    return {
        "rank_ic": round(mean_ic, 4),
        "icir": round(mean_ic / max(1e-6, std_ic), 3),
        "top20_gross": round(g, 4),
        "top20_net_buff": round(g - fee_buff, 4),
        "top20_net_youpin": round(g - fee_youpin, 4),
        "tb_win_rate": round(float(np.mean(tb_wins)) if tb_wins else 0.0, 4),
    }


def build_latest_sentiment_snapshot(
    grouped: dict[str, list[MarketRecord]],
    *,
    save_path: Path = SENTIMENT_LATEST_FILE,
) -> dict[str, Any]:
    """生成并落盘当前最新 CS2 三层情绪快照（宽度/恐慌贪婪 + 盘口 + 事件账本）。"""
    panel = build_panel_matrix(grouped, horizon=7, include_live_tail=True)
    fg = compute_daily_breadth_and_fear_greed(panel)
    latest_daily = fg["daily"][-1] if fg["daily"] else {}
    latest_date = latest_daily.get("date", "")

    id_to_cat = {v: k for k, v in CAT_TO_ID.items()}
    sector_snapshot: dict[str, float] = {}
    for (d, cid), val in fg["sector_adv_7d"].items():
        if d == latest_date:
            sector_snapshot[id_to_cat.get(cid, str(cid))] = round(val * 100.0, 1)

    broad_idx = None
    if BROAD_INDEX_CACHE_FILE.exists():
        try:
            broad_idx = json.loads(BROAD_INDEX_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            broad_idx = None

    snapshot = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "as_of_date": latest_date,
        "references": [
            "hackingthemarkets/sentiment-fear-and-greed",
            "cs2-skins-market-hub",
            "AI4Finance-Foundation/FinGPT",
            "ProsusAI/finBERT",
        ],
        "layer1_breadth_fear_greed": {
            **latest_daily,
            "sector_adv_ratio_7d_pct": dict(sorted(sector_snapshot.items())),
            "recent_7d_curve": [
                {
                    "date": r["date"],
                    "fear_greed_score": r["fear_greed_score"],
                    "regime": r["regime"],
                    "mkt_adv_ratio_7d": r["mkt_adv_ratio_7d"],
                }
                for r in fg["daily"][-7:]
            ],
            "broad_index_present": broad_idx is not None,
        },
        "layer2_orderbook_pit": compute_orderbook_sentiment(),
        "layer3_events_pit": _summarize_events_store(),
    }
    if save_path is not None:
        _atomic_write_json(save_path, snapshot)
    return snapshot


def run_sentiment_ablation_benchmark(
    grouped: dict[str, list[MarketRecord]],
    *,
    n_folds: int = 3,
    min_price: float = 20.0,
    save_report: Path | None = SENTIMENT_ABLATION_FILE,
    save_snapshot: Path | None = SENTIMENT_LATEST_FILE,
) -> dict[str, Any]:
    """严格同切分消融实验：精简 v4 纯量价 (48f) vs +12 因果市场/板块情绪 (60f) + 组合约束。"""
    import time

    t0 = time.perf_counter()
    panel = build_panel_matrix(grouped, horizon=7)
    fg = compute_daily_breadth_and_fear_greed(panel)
    X_base = panel["X"]
    X_plus = np.hstack([X_base, fg["matrix"]]).astype(np.float32)

    dates = panel["dates"]
    items = panel["items"]
    prices = panel["price"]
    fwd7 = panel["fwd_ret"]
    tb = panel["y_tb"]
    valid = panel["has_label"]
    ds_str = np.asarray([str(d) for d in dates])

    uniq_dates = sorted(set(str(d) for d in ds_str[valid]))
    fold_len = max(20, len(uniq_dates) // (n_folds + 2))
    backends = detect_ml_backends()

    targets_by_hz: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for hz in (3, 5, 7):
        _, exc_h, end_h, val_h = align_horizon_targets(
            dates, items, _compute_forward_excess_for_horizon(grouped, horizon=hz)
        )
        targets_by_hz[hz] = (exc_h, end_h, val_h)

    oof_base: list[np.ndarray] = []
    oof_plus: list[np.ndarray] = []
    oof_idx: list[np.ndarray] = []
    scores_base_by_date: dict[str, dict[str, float]] = defaultdict(dict)
    scores_plus_by_date: dict[str, dict[str, float]] = defaultdict(dict)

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

        pb = _fit_trimmed_v4_core(X_base[tr_idx], ds_tr, t_fold, X_base[te_idx], ds_te, test_start, backends=backends)
        pp = _fit_trimmed_v4_core(X_plus[tr_idx], ds_tr, t_fold, X_plus[te_idx], ds_te, test_start, backends=backends)

        oof_base.append(pb["core_blend"])
        oof_plus.append(pp["core_blend"])
        oof_idx.append(te_idx)

        for loc_i, glob_i in enumerate(te_idx):
            ds_s = str(dates[glob_i])
            iid = str(items[glob_i])
            scores_base_by_date[ds_s][iid] = float(pb["core_blend"][loc_i])
            scores_plus_by_date[ds_s][iid] = float(pp["core_blend"][loc_i])

    idx_all = np.concatenate(oof_idx)
    p_base = np.concatenate(oof_base)
    p_plus = np.concatenate(oof_plus)
    ds_all = np.asarray([str(d) for d in dates[idx_all]])
    f7_all = fwd7[idx_all]
    tb_all = tb[idx_all]
    val_all = valid[idx_all]
    px_all = prices[idx_all]
    liq_mask = px_all >= min_price
    fee_buff = float(sell_fee_only_model("buff").fee_rate) + 0.002
    fee_youpin = float(sell_fee_only_model("youpin").fee_rate) + 0.002

    ablation_metrics = {
        "all_items": {
            "baseline_48f": _eval_rank_metrics(p_base, ds_all, f7_all, tb_all, val_all, fee_buff, fee_youpin),
            "plus_sentiment_60f": _eval_rank_metrics(p_plus, ds_all, f7_all, tb_all, val_all, fee_buff, fee_youpin),
        },
        "liquid_ge20": {
            "baseline_48f": _eval_rank_metrics(p_base, ds_all, f7_all, tb_all, val_all, fee_buff, fee_youpin, liq_mask),
            "plus_sentiment_60f": _eval_rank_metrics(p_plus, ds_all, f7_all, tb_all, val_all, fee_buff, fee_youpin, liq_mask),
        },
    }

    fg_map = fg["daily_by_date"]
    replays = {
        "base_liq20_youpin_forced": _simulate_policy_replay(
            scores_base_by_date, grouped, fg_map, platform="youpin", min_price=min_price, rebalance_stride_days=7,
        ),
        "plus_liq20_youpin_forced": _simulate_policy_replay(
            scores_plus_by_date, grouped, fg_map, platform="youpin", min_price=min_price, rebalance_stride_days=7,
        ),
        "base_liq20_youpin_cap2": _simulate_policy_replay(
            scores_base_by_date, grouped, fg_map, platform="youpin", min_price=min_price, category_cap=2, rebalance_stride_days=7,
        ),
        "plus_liq20_youpin_cap2_fg": _simulate_policy_replay(
            scores_plus_by_date, grouped, fg_map, platform="youpin", min_price=min_price, category_cap=2, fg_regime_sizing=True, rebalance_stride_days=7,
        ),
        "plus_liq20_youpin_cap2_biweekly": _simulate_policy_replay(
            scores_plus_by_date, grouped, fg_map, platform="youpin", min_price=min_price, category_cap=2, hold_days=14, rebalance_stride_days=14,
        ),
        "plus_liq20_buff_cap2_biweekly": _simulate_policy_replay(
            scores_plus_by_date, grouped, fg_map, platform="buff", min_price=min_price, category_cap=2, hold_days=14, rebalance_stride_days=14,
        ),
        "base_mid50_2500_youpin_cap2_biweekly": _simulate_policy_replay(
            scores_base_by_date, grouped, fg_map, platform="youpin", min_price=50.0, max_price=2500.0, category_cap=2, hold_days=14, rebalance_stride_days=14,
        ),
        "plus_mid50_2500_youpin_cap2_biweekly": _simulate_policy_replay(
            scores_plus_by_date, grouped, fg_map, platform="youpin", min_price=50.0, max_price=2500.0, category_cap=2, hold_days=14, rebalance_stride_days=14,
        ),
        "plus_mid50_2500_youpin_cap2_fg_biweekly": _simulate_policy_replay(
            scores_plus_by_date, grouped, fg_map, platform="youpin", min_price=50.0, max_price=2500.0, category_cap=2, fg_regime_sizing=True, hold_days=14, rebalance_stride_days=14,
        ),
    }

    report = {
        "engine": "market_sentiment_ablation_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_folds": n_folds,
        "min_price": min_price,
        "base_features": len(FEATURE_NAMES),
        "sentiment_features_added": list(SENTIMENT_FEATURE_NAMES),
        "total_features_plus": X_plus.shape[1],
        "rank_metrics": ablation_metrics,
        "account_replays": replays,
        "live_sentiment": build_latest_sentiment_snapshot(grouped, save_path=save_snapshot) if save_snapshot else None,
    }
    if save_report is not None:
        _atomic_write_json(save_report, report)
    return report
