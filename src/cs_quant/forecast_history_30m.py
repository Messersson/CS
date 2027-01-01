"""每 30 分钟全系统滚动重预测与历史预测轨迹档案库。

核心用途：
  1. **保留前 30 分钟预测曲线**：每到新的 30 分钟时间槽（如 22:00 / 22:30 / 23:00），
     对「在仓标的 + 近期查看标的 + 高流动性基准标的」重新运行预测，并将每一次预测曲线
     **追加**持久化至 ``data/forecast_30m_history.jsonl``（绝不覆盖前一次曲线）；
  2. **供图表叠加对比**：``get_30m_forecast_history()`` 返回某个饰品最近 N 条 30 分钟历史预测轨迹，
     前端在主图上以渐隐虚线直接保留并对比「前 30 分钟 vs 当前最新」的预测漂移与真实走势；
  3. **供后续模型训练**：滚动保留最近 14 天（2 周）完整 30m 预测档案，可与真实行情逐时/逐日配对。
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import DATA_DIR
from .security import STATE_LOCK

HISTORY_30M_FILE = DATA_DIR / "forecast_30m_history.jsonl"
WATCHED_ITEMS_FILE = DATA_DIR / "watched_items.json"
DEFAULT_30M_RETENTION_DAYS = 30

DEFAULT_BENCHMARK_WATCH: tuple[str, ...] = (
    "AK-47 | Redline (Field-Tested)",
    "AK-47 | Fire Serpent (Field-Tested)",
    "AWP | Asiimov (Field-Tested)",
    "M4A1-S | Printstream (Minimal Wear)",
    "M4A4 | The Emperor (Field-Tested)",
    "★ Butterfly Knife | Fade (Factory New)",
    "★ Karambit | Doppler (Factory New)",
    "★ Stiletto Knife | Tiger Tooth (Factory New)",
    "Dreams & Nightmares Case",
    "Kilowatt Case",
)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def slot_30m_key(dt: datetime | None = None) -> str:
    """将时间向下归整为 30 分钟时间槽，如 ``2026-12-25T14:30Z``。"""
    t = (dt or _now_utc()).astimezone(timezone.utc)
    minute = 0 if t.minute < 30 else 30
    return t.replace(minute=minute, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%MZ")


def touch_watched_item(item_id: str, *, max_items: int = 40, path: Path = WATCHED_ITEMS_FILE) -> None:
    """记录用户在总览查看过的饰品，确保后台每 30 分钟自动为其重预测并保留历史曲线。"""
    iid = str(item_id or "").strip()
    if not iid:
        return
    with STATE_LOCK:
        items: list[str] = []
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    items = [str(x) for x in raw if x]
            except (OSError, json.JSONDecodeError):
                items = []
        if iid in items:
            items.remove(iid)
        items.insert(0, iid)
        items = items[: max(1, int(max_items))]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)


def list_watched_items(path: Path = WATCHED_ITEMS_FILE) -> list[str]:
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [str(x) for x in raw if x]
    except (OSError, json.JSONDecodeError):
        pass
    return []


def _load_all_rows(path: Path = HISTORY_30M_FILE) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("item_id") and obj.get("points"):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def record_30m_forecast_snapshot(
    *,
    item_id: str,
    model_id: str,
    as_of_date: str,
    last_price: float,
    points: list[dict[str, Any]],
    horizon: int | None = None,
    recorded_at: datetime | None = None,
    path: Path = HISTORY_30M_FILE,
) -> bool:
    """将当前 30 分钟槽的预测曲线追加存档（同一槽同标同模型同周期去重）。"""
    iid = str(item_id or "").strip()
    if not iid or not points or last_price <= 0:
        return False
    now = recorded_at or _now_utc()
    slot = slot_30m_key(now)
    h = int(horizon or len(points))
    compact_pts = [
        {
            "step": int(pt.get("step") or (idx + 1)),
            "date": str(pt.get("date") or "")[:10],
            "price": round(float(pt["price"]), 2),
        }
        for idx, pt in enumerate(points)
        if pt.get("price") is not None and float(pt["price"]) > 0
    ]
    if not compact_pts:
        return False

    rec = {
        "slot_30m": slot,
        "recorded_at": now.isoformat(),
        "item_id": iid,
        "model_id": str(model_id or "best"),
        "as_of_date": str(as_of_date or "")[:10],
        "last_price": round(float(last_price), 2),
        "horizon": h,
        "points": compact_pts,
    }

    with STATE_LOCK:
        # 仅检查尾部若干行判断是否当前 30m 槽已写过，兼顾高性能与严格去重
        existing_keys: set[tuple[str, str, str, int]] = set()
        if path.exists():
            try:
                lines = path.read_text(encoding="utf-8").splitlines()[-2000:]
                for line in lines:
                    try:
                        o = json.loads(line)
                        existing_keys.add((str(o.get("slot_30m")), str(o.get("item_id")), str(o.get("model_id")), int(o.get("horizon") or 0)))
                    except (json.JSONDecodeError, ValueError):
                        continue
            except OSError:
                pass
        key = (slot, iid, rec["model_id"], h)
        if key in existing_keys:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return True


def get_30m_forecast_history(
    item_id: str,
    *,
    limit: int = 8,
    horizon: int | None = None,
    exclude_current_slot: bool = False,
    path: Path = HISTORY_30M_FILE,
) -> list[dict[str, Any]]:
    """读取某个饰品保留的最近 N 条 30 分钟历史预测曲线（按时间从旧到新返回）。"""
    iid = str(item_id or "").strip()
    if not iid:
        return []
    cur_slot = slot_30m_key()
    with STATE_LOCK:
        rows = _load_all_rows(path)
    matched = [
        r
        for r in rows
        if r.get("item_id") == iid
        and (horizon is None or int(r.get("horizon") or 0) == int(horizon))
        and (not exclude_current_slot or r.get("slot_30m") != cur_slot)
    ]
    matched.sort(key=lambda r: str(r.get("recorded_at") or ""))
    return matched[-max(1, min(int(limit), 48)) :]


def prune_30m_history(
    *,
    retention_days: int = 14,
    path: Path = HISTORY_30M_FILE,
) -> dict[str, Any]:
    """保留最近 14 天内的 30 分钟预测历史档案，防止文件无限膨胀。"""
    cutoff_iso = (_now_utc() - timedelta(days=max(1, int(retention_days)))).isoformat()
    with STATE_LOCK:
        if not path.exists():
            return {"kept": 0, "pruned": 0}
        rows = _load_all_rows(path)
        kept = [r for r in rows if str(r.get("recorded_at") or "") >= cutoff_iso]
        pruned = len(rows) - len(kept)
        if pruned > 0:
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                for r in kept:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp.replace(path)
    return {"kept": len(kept), "pruned": pruned, "retention_days": int(retention_days)}


def run_30m_system_reforecast(
    *,
    extra_items: list[str] | None = None,
    horizon: int = 14,
    max_items: int = 35,
    path: Path = HISTORY_30M_FILE,
) -> dict[str, Any]:
    """每 30 分钟为在仓标的 + 近期查看标的 + 核心基准标的自动重跑预测并保留曲线档案。"""
    from .models import create_model
    from .real_data import load_real_kline_dataset

    grouped, _ = load_real_kline_dataset()
    if not grouped:
        return {"recorded": 0, "skipped": 0, "total_targets": 0}

    ordered: list[str] = []
    seen: set[str] = set()
    for src in (extra_items or [], list_watched_items(), list(DEFAULT_BENCHMARK_WATCH)):
        for iid in src:
            if iid and iid not in seen and iid in grouped and len(grouped[iid]) >= 40:
                seen.add(iid)
                ordered.append(iid)
                if len(ordered) >= max_items:
                    break
        if len(ordered) >= max_items:
            break

    now = _now_utc()
    recorded = 0
    skipped = 0
    for iid in ordered:
        recs = grouped[iid]
        as_of_iso = recs[-1].date.isoformat()
        last_px = float(recs[-1].price)
        try:
            model = create_model("wyckoff_panel").fit(recs)
            pts = [pt.__dict__ for pt in model.to_points(model.predict(horizon))]
            ok = record_30m_forecast_snapshot(
                item_id=iid,
                model_id="wyckoff_panel",
                as_of_date=as_of_iso,
                last_price=last_px,
                points=pts,
                horizon=horizon,
                recorded_at=now,
                path=path,
            )
            if ok:
                recorded += 1
            else:
                skipped += 1
        except Exception:
            skipped += 1

    prune_stats = prune_30m_history(retention_days=DEFAULT_30M_RETENTION_DAYS, path=path)
    return {
        "slot_30m": slot_30m_key(now),
        "recorded": recorded,
        "skipped": skipped,
        "total_targets": len(ordered),
        "archive_kept": prune_stats["kept"],
        "archive_pruned": prune_stats["pruned"],
    }


def get_30m_history_summary(*, path: Path = HISTORY_30M_FILE) -> dict[str, Any]:
    """返回 30 分钟重预测历史轨迹的统计摘要（无虚构数据）。"""
    rows = _load_all_rows(path)
    items = {str(r.get("item_id")) for r in rows if r.get("item_id")}
    slots = {str(r.get("slot_30m")) for r in rows if r.get("slot_30m")}
    dates = sorted({str(r.get("recorded_at") or "")[:10] for r in rows if len(str(r.get("recorded_at") or "")) >= 10})
    return {
        "total_curves": len(rows),
        "unique_items": len(items),
        "slot_count": len(slots),
        "date_min": dates[0] if dates else "",
        "date_max": dates[-1] if dates else "",
        "size_kb": round(path.stat().st_size / 1024.0, 1) if path.exists() else 0.0,
        "retention_days": DEFAULT_30M_RETENTION_DAYS,
    }
