"""CS2 大盘实时指数（官方 SteamDT OpenAPI）+ 本地真实池板块轮动与涨跌幅榜。

数据来源 100% 官方合规与本地真实 K 线：
  - 大盘指数与 24 小时分时曲线：``GET /open/cs2/broad/v1/index``（官方开放平台接口，带缓存与落盘兜底）；
  - 一级品类板块涨跌幅与真实涨/跌幅榜：基于本地已同步的 700+ 真实 SteamDT 标的实时计算（zero-scraping）。
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ai_autopilot import item_category
from .config import DATA_DIR
from .real_data import get_chinese_name_map, load_real_kline_dataset
from .steamdt_openapi import _request_json, openapi_configured

BROAD_INDEX_CACHE_FILE = DATA_DIR / "steamdt_broad_index.json"
BROAD_INDEX_TTL_SECONDS = 10 * 60

_CACHE_LOCK = __import__("threading").RLock()
_INDEX_MEM: tuple[float, dict[str, Any]] | None = None
_OVERVIEW_MEM: tuple[float, dict[str, Any]] | None = None

SECTOR_LABELS: dict[str, str] = {
    "gun": "枪皮",
    "glove": "手套",
    "knife": "刀皮",
    "case": "武器箱",
    "other": "探员/其他",
}


def _save_index_disk(payload: dict[str, Any], path: Path = BROAD_INDEX_CACHE_FILE) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _load_index_disk(path: Path = BROAD_INDEX_CACHE_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _normalize_broad_index(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    val = raw.get("broadMarketIndex")
    if val is None:
        return None
    try:
        val_f = float(val)
        diff_f = float(raw.get("diffYesterday") or 0.0)
        ratio_f = float(raw.get("diffYesterdayRatio") or 0.0)
        ts = int(raw.get("updateTime") or 0)
    except (TypeError, ValueError):
        return None

    pts_out: list[list[float]] = []
    for pair in raw.get("historyMarketIndexList") or []:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            try:
                pts_out.append([int(pair[0]), round(float(pair[1]), 2)])
            except (TypeError, ValueError):
                continue

    updated_iso = (
        datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        if ts > 0
        else datetime.now(timezone.utc).isoformat()
    )
    return {
        "value": round(val_f, 2),
        "diff": round(diff_f, 2),
        "diff_pct": round(ratio_f, 2),  # API 已为百分比数值，如 3.8595 表示 +3.86%
        "update_time": ts,
        "updated_at": updated_iso,
        "points": pts_out,
        "source": "steamdt_openapi",
    }


def fetch_broad_market_index(*, refresh: bool = False) -> dict[str, Any] | None:
    """获取 SteamDT 官方大盘实时指数与 24h 分时序列（10 分钟缓存 + 本地落盘兜底）。"""
    global _INDEX_MEM
    now = time.monotonic()
    with _CACHE_LOCK:
        if not refresh and _INDEX_MEM is not None and (now - _INDEX_MEM[0]) < BROAD_INDEX_TTL_SECONDS:
            return _INDEX_MEM[1]

    if openapi_configured():
        try:
            raw = _request_json("/open/cs2/broad/v1/index")
            norm = _normalize_broad_index(raw)
            if norm is not None:
                _save_index_disk(norm)
                with _CACHE_LOCK:
                    _INDEX_MEM = (time.monotonic(), norm)
                return norm
        except Exception:
            pass

    disk = _load_index_disk()
    if disk is not None:
        with _CACHE_LOCK:
            _INDEX_MEM = (time.monotonic(), disk)
        return disk
    return None


def get_market_overview(*, refresh: bool = False, top_n: int = 8) -> dict[str, Any]:
    """返回完整市场大盘概览：官方实时大盘指数 + 本地真实池板块轮动 + 真实涨/跌幅榜。"""
    global _OVERVIEW_MEM
    now = time.monotonic()
    with _CACHE_LOCK:
        if not refresh and _OVERVIEW_MEM is not None and (now - _OVERVIEW_MEM[0]) < 120.0:
            return _OVERVIEW_MEM[1]

    idx = fetch_broad_market_index(refresh=refresh)
    grouped, _ = load_real_kline_dataset()
    zh_map = get_chinese_name_map(list(grouped.keys())) if grouped else {}

    sector_1d: dict[str, list[float]] = {}
    sector_7d: dict[str, list[float]] = {}
    movers: list[dict[str, Any]] = []
    latest_date = ""

    for iid, recs in grouped.items():
        if len(recs) < 2:
            continue
        p_now = float(recs[-1].price)
        p_prev = float(recs[-2].price)
        if p_now <= 0 or p_prev <= 0:
            continue
        r1 = (p_now - p_prev) / p_prev
        r7 = (p_now - float(recs[-8].price)) / float(recs[-8].price) if len(recs) >= 8 and recs[-8].price > 0 else r1
        d_iso = recs[-1].date.isoformat()
        if d_iso > latest_date:
            latest_date = d_iso
        cat = item_category(iid)
        sector_1d.setdefault(cat, []).append(r1)
        sector_7d.setdefault(cat, []).append(r7)
        movers.append(
            {
                "item_id": iid,
                "display_name": zh_map.get(iid, iid),
                "category": cat,
                "category_label": SECTOR_LABELS.get(cat, cat),
                "price": round(p_now, 2),
                "prev_price": round(p_prev, 2),
                "ret_1d": round(r1, 4),
                "ret_7d": round(r7, 4),
                "date": d_iso,
            }
        )

    sectors: list[dict[str, Any]] = []
    for cat in ("gun", "glove", "knife", "case", "other"):
        rs1 = sector_1d.get(cat) or []
        rs7 = sector_7d.get(cat) or []
        if not rs1:
            continue
        sectors.append(
            {
                "category": cat,
                "label": SECTOR_LABELS.get(cat, cat),
                "count": len(rs1),
                "avg_ret_1d": round(statistics.fmean(rs1), 4),
                "avg_ret_7d": round(statistics.fmean(rs7), 4) if rs7 else 0.0,
                "up_ratio_1d": round(sum(1 for v in rs1 if v > 0) / len(rs1), 4),
            }
        )
    sectors.sort(key=lambda s: s["avg_ret_1d"], reverse=True)

    gainers = sorted(movers, key=lambda m: m["ret_1d"], reverse=True)[:top_n]
    losers = sorted(movers, key=lambda m: m["ret_1d"])[:top_n]

    payload: dict[str, Any] = {
        "index": idx,
        "pool_size": len(movers),
        "latest_date": latest_date,
        "sectors": sectors,
        "top_gainers": gainers,
        "top_losers": losers,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with _CACHE_LOCK:
        _OVERVIEW_MEM = (time.monotonic(), payload)
    return payload
