"""采集任务编排：预算器 + 数据源 + PIT 存储。

第一版只提供「可选任务函数」与 CLI 一次性执行，不启动常驻调度线程；
后续可把 ``collect_*`` 接入定时调度（A 层 5 分钟 / B 层 30 分钟 / C 层 24 小时）。
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable

from . import sources
from .budget import ApiBudget
from .store import (
    insert_daily_bars,
    insert_hourly_bars,
    mark_delisted,
    record_catalog,
    record_quotes,
    touch_coverage,
)

#: SteamDT 日线以 UTC+8 零点对齐
STEAMDT_TZ = timezone(timedelta(hours=8))


def _utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)


def _iso(now: datetime) -> str:
    return now.astimezone(timezone.utc).isoformat()


def _steamdt_date(now: datetime) -> str:
    return now.astimezone(STEAMDT_TZ).date().isoformat()


def collect_catalog(
    conn,
    *,
    budget: ApiBudget,
    source: Callable[[], list[dict[str, Any]]] = sources.fetch_catalog,
    now: datetime | None = None,
) -> dict[str, Any]:
    """拉取全量基础目录并写入当日快照（官方限额 1 次/日）。"""
    moment = _utc(now)
    decision = budget.acquire("base", now=moment)
    if not decision.allowed:
        return {"task": "catalog", "status": "budget_denied", "retry_after": round(decision.retry_after, 1)}
    items = list(source() or [])
    if not items:
        return {"task": "catalog", "status": "empty_response"}
    ts = _iso(moment)
    snap = _steamdt_date(moment)
    written = record_catalog(conn, items, snapshot_date=snap, fetched_at=ts, source="steamdt_openapi")
    delisted = mark_delisted(conn, snapshot_date=snap, delisted_at=ts)
    return {"task": "catalog", "status": "ok", "items": written, "delisted": delisted, "snapshot_date": snap}


def collect_daily(
    conn,
    *,
    budget: ApiBudget,
    items: Iterable[str] | None = None,
    source: Callable[[str], list[dict[str, Any]]] = sources.fetch_daily_kline,
    limit: int = 50,
    tier: str = "C",
    now: datetime | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """按标的拉取日线并写入 PIT 表；预算不足时等待或停止。"""
    if items is None:
        targets = [str(r[0]) for r in conn.execute("SELECT item_id FROM items WHERE status='active' ORDER BY item_id")]
    else:
        targets = [str(i) for i in items]
    targets = targets[: max(0, int(limit))]
    ok = 0
    rows = 0
    failed = 0
    stopped_reason = ""
    for item_id in targets:
        moment = _utc(now) if now is not None else datetime.now(timezone.utc)
        decision = budget.acquire("kline", now=moment)
        if not decision.allowed:
            if now is not None or decision.reason == "per_day_limit":
                stopped_reason = decision.reason or "budget_denied"
                break
            wait = min(max(0.05, decision.retry_after), 60.0)
            sleep_fn(wait)
            decision = budget.acquire("kline", now=datetime.now(timezone.utc))
            if not decision.allowed:
                stopped_reason = decision.reason or "budget_denied"
                break
            moment = datetime.now(timezone.utc)
        try:
            bars = source(item_id)
            written = insert_daily_bars(
                conn,
                item_id,
                bars or [],
                fetched_at=_iso(moment),
                final_before_date=_steamdt_date(moment),
                source="steamdt_openapi",
            )
            touch_coverage(conn, item_id, "daily", ok=True, tier=tier, when=_iso(moment))
            ok += 1
            rows += written
        except Exception as exc:  # 单个标的失败不阻断整批
            failed += 1
            touch_coverage(conn, item_id, "daily", ok=False, tier=tier, error=str(exc), when=_iso(moment))
    return {
        "task": "daily",
        "status": "ok" if not stopped_reason else "partial",
        "attempted": ok + failed,
        "items_ok": ok,
        "rows_inserted": rows,
        "failed": failed,
        "stopped_reason": stopped_reason,
    }


def collect_hourly(
    conn,
    *,
    budget: ApiBudget,
    items: Iterable[str] | None = None,
    source: Callable[[str], list[dict[str, Any]]] = sources.fetch_hourly_kline,
    limit: int = 20,
    tier: str = "B",
    now: datetime | None = None,
) -> dict[str, Any]:
    if items is None:
        targets = [str(r[0]) for r in conn.execute("SELECT item_id FROM items WHERE status='active' ORDER BY item_id")]
    else:
        targets = [str(i) for i in items]
    targets = targets[: max(0, int(limit))]
    ok = 0
    bars = 0
    failed = 0
    stopped_reason = ""
    for item_id in targets:
        moment = _utc(now) if now is not None else datetime.now(timezone.utc)
        decision = budget.acquire("kline", now=moment)
        if not decision.allowed:
            stopped_reason = decision.reason or "budget_denied"
            break
        try:
            rows = source(item_id)
            written = insert_hourly_bars(
                conn, item_id, rows or [], fetched_at=_iso(moment), source="steamdt_openapi"
            )
            touch_coverage(conn, item_id, "hourly", ok=True, tier=tier, when=_iso(moment))
            ok += 1
            bars += written
        except Exception as exc:
            failed += 1
            touch_coverage(conn, item_id, "hourly", ok=False, tier=tier, error=str(exc), when=_iso(moment))
    return {
        "task": "hourly",
        "status": "ok" if not stopped_reason else "partial",
        "attempted": ok + failed,
        "items_ok": ok,
        "bars_inserted": bars,
        "failed": failed,
        "stopped_reason": stopped_reason,
    }


def collect_quotes(
    conn,
    *,
    budget: ApiBudget,
    items: Iterable[str],
    mode: str = "batch",
    tier: str = "C",
    batch_size: int = 100,
    now: datetime | None = None,
    fetch_single: Callable[[str], list[dict[str, Any]]] = sources.fetch_quotes_single,
    fetch_batch: Callable[[list[str]], dict[str, list[dict[str, Any]]]] = sources.fetch_quotes_batch,
) -> dict[str, Any]:
    """采集多平台报价并写入 PIT 表（仅变化追加）。"""
    targets = [str(i) for i in items if str(i).strip()]
    items_ok = 0
    changed = 0
    failed = 0
    stopped_reason = ""
    if mode == "single":
        for item_id in targets:
            moment = _utc(now) if now is not None else datetime.now(timezone.utc)
            decision = budget.acquire("price_single", now=moment)
            if not decision.allowed:
                stopped_reason = decision.reason or "budget_denied"
                break
            try:
                rows = fetch_single(item_id)
                changed += record_quotes(
                    conn,
                    item_id,
                    rows or [],
                    captured_at=_iso(moment),
                    endpoint="price/single",
                    tier=tier,
                )
                touch_coverage(conn, item_id, "quotes", ok=True, tier=tier, when=_iso(moment))
                items_ok += 1
            except Exception as exc:
                failed += 1
                touch_coverage(conn, item_id, "quotes", ok=False, tier=tier, error=str(exc), when=_iso(moment))
    else:
        size = max(1, min(100, int(batch_size)))
        for start in range(0, len(targets), size):
            chunk = targets[start : start + size]
            moment = _utc(now) if now is not None else datetime.now(timezone.utc)
            decision = budget.acquire("price_batch", now=moment)
            if not decision.allowed:
                stopped_reason = decision.reason or "budget_denied"
                break
            try:
                payload = fetch_batch(chunk) or {}
                ts = _iso(moment)
                for item_id in chunk:
                    rows = payload.get(item_id) or []
                    if not rows:
                        continue
                    changed += record_quotes(
                        conn, item_id, rows, captured_at=ts, endpoint="price/batch", tier=tier
                    )
                    touch_coverage(conn, item_id, "quotes", ok=True, tier=tier, when=ts)
                    items_ok += 1
            except Exception:
                failed += len(chunk)
    return {
        "task": "quotes",
        "mode": mode,
        "status": "ok" if not stopped_reason else "partial",
        "items_requested": len(targets),
        "items_ok": items_ok,
        "quotes_changed": changed,
        "failed": failed,
        "stopped_reason": stopped_reason,
    }
