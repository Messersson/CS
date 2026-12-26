"""CS2 多平台实时智能比价引擎（基于 SteamDT 官方 `/open/cs2/v1/price/*` 接口）。

核心能力：
  1. 实时拉取各主流平台（BUFF / 悠悠有品 / C5 / HaloSkins / CSFloat / Steam 等）的真实在售价与在售量；
  2. **智能选买**：按真实在售价最低（且有在售库存）选择最优买入平台（买入 0% 手续费）；
  3. **智能选卖**：同时计算两个真实口径——
     - **场内滚存最优卖出平台**：`max(sellPrice × (1 - sell_fee_rate))`（不计一次性提现费）；
     - **提现到手最优卖出平台**：`max(sellPrice × (1 - sell_fee_rate) × (1 - withdraw_fee_rate))`；
  4. **诚实标注**：Steam 余额不可直接提现至银行卡/支付宝，仅作市场参考与买入锚点，不作为提现卖出目标；
     且 CS2 存在 T+7 冷却期，当前价差不代表无风险套利。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import DATA_DIR
from .steamdt_openapi import _request_json, openapi_configured

QUOTES_DISK_CACHE = DATA_DIR / "steamdt_platform_quotes.json"
PLATFORM_QUOTES_HISTORY_FILE = DATA_DIR / "platform_quotes_history.jsonl"
DEFAULT_SPREAD_RETENTION_DAYS = 90
_HIST_LOCK = threading.RLock()

#: 各平台真实费率表（买入 0%；卖出交易费；提现至银行卡/支付宝费率）。
PLATFORM_FEE_SCHEDULE: dict[str, dict[str, Any]] = {
    "BUFF": {
        "key": "buff",
        "label": "网易 BUFF",
        "buy_fee": 0.0,
        "sell_fee": 0.025,
        "withdraw_fee": 0.01,
        "cashable": True,
        "note": "国内流动性最强",
    },
    "YOUPIN": {
        "key": "youpin",
        "label": "悠悠有品",
        "buy_fee": 0.0,
        "sell_fee": 0.020,
        "withdraw_fee": 0.01,
        "cashable": True,
        "note": "低卖出费率",
    },
    "C5": {
        "key": "c5",
        "label": "C5GAME",
        "buy_fee": 0.0,
        "sell_fee": 0.020,
        "withdraw_fee": 0.01,
        "cashable": True,
        "note": "低卖出费率",
    },
    "HALOSKINS": {
        "key": "haloskins",
        "label": "HaloSkins",
        "buy_fee": 0.0,
        "sell_fee": 0.020,
        "withdraw_fee": 0.015,
        "cashable": True,
        "note": "支持低价淘货",
    },
    "CSFLOAT": {
        "key": "csfloat",
        "label": "CSFloat",
        "buy_fee": 0.0,
        "sell_fee": 0.020,
        "withdraw_fee": 0.025,
        "cashable": True,
        "note": "海外低费率",
    },
    "SKINPORT": {
        "key": "skinport",
        "label": "Skinport",
        "buy_fee": 0.0,
        "sell_fee": 0.080,
        "withdraw_fee": 0.0,
        "cashable": True,
        "note": "海外高卖出费",
    },
    "DMARKET": {
        "key": "dmarket",
        "label": "DMarket",
        "buy_fee": 0.0,
        "sell_fee": 0.050,
        "withdraw_fee": 0.025,
        "cashable": True,
        "note": "海外平台",
    },
    "WAXPEER": {
        "key": "waxpeer",
        "label": "Waxpeer",
        "buy_fee": 0.0,
        "sell_fee": 0.060,
        "withdraw_fee": 0.020,
        "cashable": True,
        "note": "海外 P2P",
    },
    "STEAM": {
        "key": "steam",
        "label": "Steam 社区",
        "buy_fee": 0.0,
        "sell_fee": 0.1304,
        "withdraw_fee": 0.0,
        "cashable": False,
        "note": "余额不可直接提现（仅参考）",
    },
}

_QUOTE_TTL_SECONDS = 10 * 60
_LOCK = threading.RLock()
_QUOTE_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_DISK_LOADED = False
_PIT_QUOTES_CACHE: dict[str, Any] = {"sig": None, "rows": {}}


def _market_db_file() -> Path:
    override = os.environ.get("CS_QUANT_MARKET_DB")
    return Path(override) if override else (DATA_DIR / "market.sqlite3")


def _load_pit_quotes() -> dict[str, list[dict[str, Any]]]:
    """从 SQLite PIT 库的 quotes_latest 读最新多平台报价（只读打开；无库/表缺失返回空）。

    旧 JSON 缓存继续作为兜底；只要 PIT 库存在，同一标的同时出现时以 PIT 为准
    （PIT 是 collector 增量维护的最新状态，且带 captured_at/tier 审计信息）。
    """
    path = _market_db_file()
    try:
        st = path.stat()
    except OSError:
        return {}
    try:
        wal_st = path.with_name(path.name + "-wal").stat()
        wal_sig = (int(wal_st.st_mtime_ns), int(wal_st.st_size))
    except OSError:
        wal_sig = (0, 0)
    sig = (str(path), int(st.st_mtime_ns), int(st.st_size), wal_sig)
    if _PIT_QUOTES_CACHE.get("sig") == sig:
        cached = _PIT_QUOTES_CACHE.get("rows") or {}
        return cached
    rows: dict[str, list[dict[str, Any]]] = {}
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        for r in conn.execute(
            """SELECT item_id, platform, sell_price, sell_count, bidding_price, bidding_count,
                      provider_update_ts, captured_at, tier, last_seen_at
               FROM quotes_latest"""
        ):
            rows.setdefault(str(r[0]), []).append(
                {
                    "platform": str(r[1]),
                    "sell_price": float(r[2] or 0.0),
                    "sell_count": int(r[3] or 0),
                    "bidding_price": float(r[4] or 0.0),
                    "bidding_count": int(r[5] or 0),
                    "update_time": int(r[6] or 0),
                    "captured_at": r[7],
                    "tier": r[8],
                    "last_seen_at": r[9],
                }
            )
    except sqlite3.Error:
        rows = {}
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
    _PIT_QUOTES_CACHE["sig"] = sig
    _PIT_QUOTES_CACHE["rows"] = rows
    return rows


def _ensure_disk_loaded() -> None:
    global _DISK_LOADED
    with _LOCK:
        if _DISK_LOADED:
            return
        _DISK_LOADED = True
        if not QUOTES_DISK_CACHE.exists():
            return
        try:
            data = json.loads(QUOTES_DISK_CACHE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                now = time.monotonic()
                # 从磁盘载入的报价按过期但可用处理（优先触发刷新，限流时兜底）
                for iid, rows in data.items():
                    if isinstance(rows, list) and rows:
                        _QUOTE_CACHE.setdefault(str(iid), (now - _QUOTE_TTL_SECONDS + 30.0, rows))
        except Exception:
            pass


def _save_disk_cache() -> None:
    try:
        QUOTES_DISK_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            payload = {iid: rows for iid, (_, rows) in _QUOTE_CACHE.items() if rows}
        tmp = QUOTES_DISK_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(QUOTES_DISK_CACHE)
    except OSError:
        pass


def _normalize_raw_quotes(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        plat = str(r.get("platform") or "").strip().upper()
        if not plat or plat not in PLATFORM_FEE_SCHEDULE:
            continue
        try:
            sell_px = float(r.get("sellPrice") or 0.0)
            sell_cnt = int(r.get("sellCount") or 0)
            bid_px = float(r.get("biddingPrice") or 0.0)
            bid_cnt = int(r.get("biddingCount") or 0)
            ts = int(r.get("updateTime") or 0)
        except (TypeError, ValueError):
            continue
        if sell_px <= 0 and bid_px <= 0:
            continue
        out.append(
            {
                "platform": plat,
                "sell_price": round(sell_px, 2),
                "sell_count": sell_cnt,
                "bidding_price": round(bid_px, 2),
                "bidding_count": bid_cnt,
                "update_time": ts,
            }
        )
    return out


def _slot_30m_now() -> str:
    now = datetime.now(timezone.utc)
    m = 0 if now.minute < 30 else 30
    return now.replace(minute=m, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%MZ")


def _append_spread_history(
    items_quotes: dict[str, list[dict[str, Any]]],
    *,
    path: Path = PLATFORM_QUOTES_HISTORY_FILE,
    retention_days: int = DEFAULT_SPREAD_RETENTION_DAYS,
) -> int:
    """将新鲜拉取的多平台真实报价按 30 分钟槽位幂等归档至 JSONL（保留 90 天供价差模型训练）。"""
    if not items_quotes:
        return 0
    slot = _slot_30m_now()
    today_iso = date.today().isoformat()
    new_records: list[dict[str, Any]] = []
    for iid, raw_q in items_quotes.items():
        if not raw_q:
            continue
        cmp = analyze_platform_quotes(iid, raw_q)
        if not cmp.get("available"):
            continue
        bb = cmp["best_buy"]
        bi = cmp["best_sell_in_platform"]
        bo = cmp["best_sell_cash_out"]
        new_records.append(
            {
                "date": today_iso,
                "slot_30m": slot,
                "item_id": iid,
                "best_buy_plat": bb["platform"],
                "best_buy_px": bb["sell_price"],
                "best_sell_in_plat": bi["platform"],
                "best_sell_in_net": bi["in_platform_net_sell"],
                "best_sell_out_plat": bo["platform"],
                "best_sell_out_net": bo["cash_out_net_sell"],
                "spread_in_pct": cmp["spread_in_platform_pct"],
                "spread_out_pct": cmp["spread_cash_out_pct"],
                "vs_buff_save_out": cmp["vs_buff_save_cash_out"],
                "platform_count": len(cmp["platforms"]),
            }
        )
    if not new_records:
        return 0

    cutoff = (date.today() - timedelta(days=max(7, int(retention_days)))).isoformat()
    with _HIST_LOCK:
        existing_keys: set[tuple[str, str]] = set()
        kept_lines: list[str] = []
        if path.exists():
            try:
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if str(obj.get("date") or "") >= cutoff:
                            kept_lines.append(s)
                            existing_keys.add((str(obj.get("slot_30m") or ""), str(obj.get("item_id") or "")))
                    except json.JSONDecodeError:
                        continue
            except OSError:
                pass
        added = 0
        for rec in new_records:
            k = (rec["slot_30m"], rec["item_id"])
            if k in existing_keys:
                continue
            existing_keys.add(k)
            kept_lines.append(json.dumps(rec, ensure_ascii=False))
            added += 1
        if added > 0:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
                tmp.replace(path)
            except OSError:
                return 0
    return added


def get_platform_quotes_history_summary(*, path: Path = PLATFORM_QUOTES_HISTORY_FILE) -> dict[str, Any]:
    if not path.exists():
        return {
            "snapshots": 0,
            "unique_items": 0,
            "date_min": "",
            "date_max": "",
            "avg_spread_out_pct": 0.0,
            "size_kb": 0.0,
            "retention_days": DEFAULT_SPREAD_RETENTION_DAYS,
        }
    items: set[str] = set()
    spreads: list[float] = []
    d_min = ""
    d_max = ""
    cnt = 0
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                cnt += 1
                iid = str(obj.get("item_id") or "")
                if iid:
                    items.add(iid)
                dv = str(obj.get("date") or "")
                if dv:
                    if not d_min or dv < d_min:
                        d_min = dv
                    if not d_max or dv > d_max:
                        d_max = dv
                if obj.get("spread_out_pct") is not None:
                    spreads.append(float(obj["spread_out_pct"]))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    except OSError:
        pass
    return {
        "snapshots": cnt,
        "unique_items": len(items),
        "date_min": d_min,
        "date_max": d_max,
        "avg_spread_out_pct": round(sum(spreads) / len(spreads), 4) if spreads else 0.0,
        "size_kb": round(path.stat().st_size / 1024.0, 1),
        "retention_days": DEFAULT_SPREAD_RETENTION_DAYS,
    }


def get_cached_platform_quotes(item_ids: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """返回多平台报价快照（PIT 库 quotes_latest 优先，内存/磁盘 JSON 缓存兜底；不发起网络请求）。"""
    _ensure_disk_loaded()
    pit = _load_pit_quotes()
    with _LOCK:
        if item_ids is None:
            out: dict[str, list[dict[str, Any]]] = {
                iid: list(rows) for iid, (_, rows) in _QUOTE_CACHE.items() if rows
            }
            for iid, rows in pit.items():
                if rows:
                    out[iid] = list(rows)
            return out
        merged: dict[str, list[dict[str, Any]]] = {}
        for raw_id in item_ids:
            iid = str(raw_id or "").strip()
            if iid in pit and pit[iid]:
                merged[iid] = list(pit[iid])
                continue
            entry = _QUOTE_CACHE.get(iid)
            if entry and entry[1]:
                merged[iid] = list(entry[1])
        return merged


def fetch_item_platform_quotes(item_id: str, *, refresh: bool = False) -> list[dict[str, Any]]:
    """拉取单个饰品的 SteamDT 官方实时多平台报价（10 分钟内存+磁盘缓存，限流时自动兜底并归档历史价差）。"""
    iid = str(item_id or "").strip()
    if not iid:
        return []
    _ensure_disk_loaded()
    now = time.monotonic()
    with _LOCK:
        cached = _QUOTE_CACHE.get(iid)
        if not refresh and cached is not None and (now - cached[0]) < _QUOTE_TTL_SECONDS:
            return cached[1]
    if not openapi_configured():
        return cached[1] if cached is not None else []
    try:
        raw = _request_json(f"/open/cs2/v1/price/single?marketHashName={quote(iid)}")
        norm = _normalize_raw_quotes(raw)
        if norm:
            with _LOCK:
                _QUOTE_CACHE[iid] = (time.monotonic(), norm)
            _save_disk_cache()
            _append_spread_history({iid: norm})
            return norm
    except Exception:
        pass
    return cached[1] if cached is not None else []


def fetch_batch_platform_quotes(
    item_ids: list[str],
    *,
    refresh: bool = False,
    chunk_size: int = 50,
) -> dict[str, list[dict[str, Any]]]:
    """批量拉取多饰品实时多平台报价（每批 50 品，带内存+磁盘缓存兜底）。"""
    _ensure_disk_loaded()
    out: dict[str, list[dict[str, Any]]] = {}
    need: list[str] = []
    now = time.monotonic()
    seen: set[str] = set()
    for raw_id in item_ids:
        iid = str(raw_id or "").strip()
        if not iid or iid in seen:
            continue
        seen.add(iid)
        with _LOCK:
            cached = _QUOTE_CACHE.get(iid)
            if not refresh and cached is not None and (now - cached[0]) < _QUOTE_TTL_SECONDS:
                out[iid] = cached[1]
                continue
        need.append(iid)

    updated = False
    if need and openapi_configured():
        for i in range(0, len(need), max(1, min(100, chunk_size))):
            chunk = need[i : i + max(1, min(100, chunk_size))]
            try:
                raw = _request_json(
                    "/open/cs2/v1/price/batch",
                    method="POST",
                    payload={"marketHashNames": chunk},
                )
                if isinstance(raw, list):
                    ts_now = time.monotonic()
                    with _LOCK:
                        for row in raw:
                            if not isinstance(row, dict):
                                continue
                            name = str(row.get("marketHashName") or "").strip()
                            if not name:
                                continue
                            norm = _normalize_raw_quotes(row.get("dataList") or [])
                            if norm:
                                _QUOTE_CACHE[name] = (ts_now, norm)
                                out[name] = norm
                                updated = True
            except Exception:
                continue
    if updated:
        _save_disk_cache()
        _append_spread_history({k: v for k, v in out.items() if v})

    for iid in need:
        if iid not in out:
            with _LOCK:
                c = _QUOTE_CACHE.get(iid)
            out[iid] = c[1] if c is not None else []
    return out


def analyze_platform_quotes(
    item_id: str,
    raw_quotes: list[dict[str, Any]],
    *,
    expected_return: float = 0.0,
    prefer_cashable_buy: bool = True,
) -> dict[str, Any]:
    """对多平台真实报价进行精确比价：综合买入价、卖出交易费与提现手续费。"""
    platforms: list[dict[str, Any]] = []
    for q in raw_quotes:
        pcode = str(q.get("platform") or "").upper()
        meta = PLATFORM_FEE_SCHEDULE.get(pcode)
        if not meta:
            continue
        sell_px = float(q.get("sell_price") or 0.0)
        sell_cnt = int(q.get("sell_count") or 0)
        if sell_px <= 0 or sell_cnt <= 0:
            continue
        sell_fee = float(meta["sell_fee"])
        w_fee = float(meta["withdraw_fee"])
        in_plat_net = sell_px * (1.0 - sell_fee)
        cash_out_net = in_plat_net * (1.0 - w_fee)
        ts = int(q.get("update_time") or 0)
        platforms.append(
            {
                "platform": pcode,
                "key": meta["key"],
                "label": meta["label"],
                "sell_price": round(sell_px, 2),
                "sell_count": sell_cnt,
                "bidding_price": round(float(q.get("bidding_price") or 0.0), 2),
                "bidding_count": int(q.get("bidding_count") or 0),
                "buy_fee_rate": 0.0,
                "sell_fee_rate": sell_fee,
                "withdraw_fee_rate": w_fee,
                "cashable": bool(meta["cashable"]),
                "sell_fee_amount": round(sell_px * sell_fee, 2),
                "withdraw_fee_amount": round(in_plat_net * w_fee, 2),
                "in_platform_net_sell": round(in_plat_net, 2),
                "cash_out_net_sell": round(cash_out_net, 2),
                "updated_at": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts > 0 else "",
                "note": meta["note"],
            }
        )

    if not platforms:
        return {
            "item_id": item_id,
            "available": False,
            "platforms": [],
            "best_buy": None,
            "best_sell_in_platform": None,
            "best_sell_cash_out": None,
            "message": "暂无有效多平台实时在售报价",
        }

    cashable = [p for p in platforms if p["cashable"]]
    buy_pool = cashable if (prefer_cashable_buy and cashable) else platforms
    sell_pool = cashable if cashable else platforms

    best_buy = min(buy_pool, key=lambda p: p["sell_price"])
    best_sell_in = max(sell_pool, key=lambda p: p["in_platform_net_sell"])
    best_sell_out = max(sell_pool, key=lambda p: p["cash_out_net_sell"])

    buy_px = float(best_buy["sell_price"])
    buff_row = next((p for p in platforms if p["platform"] == "BUFF"), None)

    # 当下价格不变（T+7 后维持原价）时的跨平台净差额
    now_in_pnl = best_sell_in["in_platform_net_sell"] - buy_px
    now_out_pnl = best_sell_out["cash_out_net_sell"] - buy_px
    now_in_pct = now_in_pnl / buy_px if buy_px > 0 else 0.0
    now_out_pct = now_out_pnl / buy_px if buy_px > 0 else 0.0

    # 若叠加模型预测涨幅 expected_return
    exp_r = float(expected_return or 0.0)
    fwd_in_sell_net = best_sell_in["in_platform_net_sell"] * (1.0 + exp_r)
    fwd_out_sell_net = best_sell_out["cash_out_net_sell"] * (1.0 + exp_r)
    fwd_in_ret = (fwd_in_sell_net / buy_px - 1.0) if buy_px > 0 else 0.0
    fwd_out_ret = (fwd_out_sell_net / buy_px - 1.0) if buy_px > 0 else 0.0

    # 与“直接在 BUFF 买、直接在 BUFF 卖”对比节省
    buff_save_in = 0.0
    buff_save_out = 0.0
    if buff_row:
        buff_save_in = (best_sell_in["in_platform_net_sell"] - buy_px) - (
            buff_row["in_platform_net_sell"] - buff_row["sell_price"]
        )
        buff_save_out = (best_sell_out["cash_out_net_sell"] - buy_px) - (
            buff_row["cash_out_net_sell"] - buff_row["sell_price"]
        )

    for p in platforms:
        p["is_best_buy"] = p["platform"] == best_buy["platform"]
        p["is_best_sell_in"] = p["platform"] == best_sell_in["platform"]
        p["is_best_sell_out"] = p["platform"] == best_sell_out["platform"]
        p["spread_vs_best_buy_pct"] = round((p["sell_price"] - buy_px) / buy_px, 4) if buy_px > 0 else 0.0

    platforms.sort(key=lambda p: (not p["cashable"], p["sell_price"]))
    return {
        "item_id": item_id,
        "available": True,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "best_buy": best_buy,
        "best_sell_in_platform": best_sell_in,
        "best_sell_cash_out": best_sell_out,
        "spread_in_platform_pnl": round(now_in_pnl, 2),
        "spread_in_platform_pct": round(now_in_pct, 4),
        "spread_cash_out_pnl": round(now_out_pnl, 2),
        "spread_cash_out_pct": round(now_out_pct, 4),
        "expected_return_input": round(exp_r, 4),
        "fwd_in_platform_return": round(fwd_in_ret, 4),
        "fwd_cash_out_return": round(fwd_out_ret, 4),
        "vs_buff_save_in_platform": round(buff_save_in, 2),
        "vs_buff_save_cash_out": round(buff_save_out, 2),
        "platforms": platforms,
        "note": "CS2 购入后存在 T+7 冷却期，当前跨平台价差仅反映当下挂单成本优势，不代表无风险即时套利。",
    }


def compare_item_platforms(
    item_id: str,
    *,
    expected_return: float = 0.0,
    refresh: bool = False,
) -> dict[str, Any]:
    quotes = fetch_item_platform_quotes(item_id, refresh=refresh)
    return analyze_platform_quotes(item_id, quotes, expected_return=expected_return)
