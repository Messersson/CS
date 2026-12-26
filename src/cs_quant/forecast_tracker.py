"""预测记录账本、2 周（14 天）滚动数据保留机制与真实走势误差追踪器。

核心职责：
  1. **2 周（14 天）双端滚动保留**：
     - 预测数据账本 `data/forecast_ledger.jsonl`：默认仅保留最近 14 天内的预测曲线，
       每次新写入或同步时自动淘汰超过 14 天的陈旧预测；
     - 真实行情保留库 `data/real_market_14d.jsonl`：同步保留最近 14 天的真实日线 OHLC、
       24 小时日内微观结构指标（TWAP、下探修复、活跃小时数）与盘口快照；
     - 配对改进数据集 `data/paired_14d_dataset.json`：把 14 天窗口内的「预测价格曲线」与
       「真实价格走势」逐日对齐打包，直接供后期递归模型优化与再训练使用。
  2. **多维误差统计**：点位精度（`1 - MAPE`）、随机漫步超额（`Edge vs RW`）、
     方向命中率、有符号偏差、90% 置信区间真实覆盖率、Winkler 评分与 T+1..T+H 衰减曲线。
  3. **同源隔离**：`real` / `synthetic` / `local` 分桶独立，严禁合成数据污染实盘参数。
"""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timedelta, timezone
from math import log, sqrt
from pathlib import Path
from statistics import mean, pstdev, stdev
from typing import Any

from .config import DATA_DIR, DEFAULT_DATA_FILE
from .data import MarketRecord, group_by_item, load_market_data
from .metrics import one_sided_p_value, spearman_ic, winkler_interval_score
from .real_data import load_real_kline_dataset

#: 默认保留周期：14 天（2 周）。
DEFAULT_RETENTION_DAYS = 14

DEFAULT_LEDGER_FILE = DATA_DIR / "forecast_ledger.jsonl"
REAL_RETENTION_FILE = DATA_DIR / "real_market_14d.jsonl"
PAIRED_RETENTION_FILE = DATA_DIR / "paired_14d_dataset.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_date(value: str | date | None) -> date | None:
    if isinstance(value, date):
        return value
    if not value:
        return None
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _source_bucket(data_source: str, is_synthetic: bool = False) -> str:
    if is_synthetic:
        return "synthetic"
    ds = str(data_source or "").lower()
    if "steamdt" in ds or "real" in ds:
        return "real"
    return "local"


def prune_forecast_ledger(
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    *,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    reference_date: date | str | None = None,
) -> dict[str, Any]:
    """按滚动窗口（默认 14 天 = 2 周）清理过期预测记录，原子覆写账本文件。"""
    if not ledger_path.exists():
        ref = _parse_date(reference_date) or date.today()
        cutoff = ref - timedelta(days=max(1, int(retention_days)))
        return {
            "retention_days": int(retention_days),
            "window_start": cutoff.isoformat(),
            "window_end": ref.isoformat(),
            "kept": 0,
            "pruned": 0,
        }

    rows: list[dict[str, Any]] = []
    dates_found: list[date] = []
    with ledger_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append(row)
            d = _parse_date(row.get("as_of_date"))
            if d is not None:
                dates_found.append(d)

    ref = _parse_date(reference_date) or (max(dates_found) if dates_found else date.today())
    days = max(1, int(retention_days))
    cutoff = ref - timedelta(days=days)

    kept_rows: list[dict[str, Any]] = []
    pruned = 0
    for row in rows:
        d = _parse_date(row.get("as_of_date"))
        if d is None or d >= cutoff:
            kept_rows.append(row)
        else:
            pruned += 1

    if pruned > 0:
        tmp = ledger_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as out:
            for row in kept_rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(ledger_path)

    return {
        "retention_days": days,
        "window_start": cutoff.isoformat(),
        "window_end": ref.isoformat(),
        "kept": len(kept_rows),
        "pruned": pruned,
    }


def sync_real_market_retention(
    *,
    real_retention_path: Path = REAL_RETENTION_FILE,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    reference_date: date | str | None = None,
    data_file: Path | str = DEFAULT_DATA_FILE,
    prefer_real: bool = True,
) -> dict[str, Any]:
    """将最近 14 天（2 周）的真实行情走势同步并滚动保留在 `real_market_14d.jsonl`。"""
    grouped: dict[str, list[MarketRecord]] = {}
    if prefer_real:
        grouped, _ = load_real_kline_dataset()
    if not grouped and Path(data_file).exists():
        grouped = group_by_item(load_market_data(data_file))

    existing: dict[tuple[str, str], dict[str, Any]] = {}
    existing_dates: list[date] = []
    if real_retention_path.exists():
        with real_retention_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                iid = str(row.get("item_id") or "")
                dt_str = str(row.get("date") or "")[:10]
                d = _parse_date(dt_str)
                if iid and d is not None:
                    existing[(iid, dt_str)] = row
                    existing_dates.append(d)

    source_dates = [r.date for recs in grouped.values() for r in recs]
    all_known_dates = source_dates + existing_dates
    ref = _parse_date(reference_date) or (max(all_known_dates) if all_known_dates else date.today())
    days = max(1, int(retention_days))
    cutoff = ref - timedelta(days=days)

    for iid, recs in grouped.items():
        for r in recs:
            if cutoff <= r.date <= ref and r.price > 0:
                dt_str = r.date.isoformat()
                existing[(iid, dt_str)] = {
                    "item_id": iid,
                    "date": dt_str,
                    "price": round(float(r.price), 4),
                    "open": round(float(r.open if r.open is not None else r.price), 4),
                    "high": round(float(r.high if r.high is not None else r.price), 4),
                    "low": round(float(r.low if r.low is not None else r.price), 4),
                    "volume": round(float(r.volume), 4),
                    "supply": round(float(r.supply), 4),
                    "has_real_volume": bool(r.has_real_volume),
                    "has_real_supply": bool(r.has_real_supply),
                    "twap": round(float(r.twap), 4) if r.twap is not None else None,
                    "active_hours": int(r.active_hours) if r.active_hours is not None else None,
                    "intraday_rv": round(float(r.intraday_rv), 6) if r.intraday_rv is not None else None,
                    "intraday_jump": round(float(r.intraday_jump), 4) if r.intraday_jump is not None else None,
                    "dip_recovery": round(float(r.dip_recovery), 4) if r.dip_recovery is not None else None,
                    "source": str(r.source),
                }

    kept: list[dict[str, Any]] = []
    pruned = 0
    for (iid, dt_str), row in sorted(existing.items()):
        d = _parse_date(dt_str)
        if d is not None and cutoff <= d <= ref:
            kept.append(row)
        else:
            pruned += 1

    real_retention_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = real_retention_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for row in kept:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(real_retention_path)

    unique_items = len({r["item_id"] for r in kept})
    return {
        "retention_days": days,
        "window_start": cutoff.isoformat(),
        "window_end": ref.isoformat(),
        "items": unique_items,
        "kept_bars": len(kept),
        "pruned_bars": pruned,
        "file": str(real_retention_path),
    }


def sync_two_week_retention(
    *,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    real_retention_path: Path = REAL_RETENTION_FILE,
    paired_path: Path = PAIRED_RETENTION_FILE,
    reference_date: date | str | None = None,
    data_file: Path | str = DEFAULT_DATA_FILE,
    prefer_real: bool = True,
) -> dict[str, Any]:
    """同步执行「预测数据 14 天滚动清理 + 真实行情 14 天滚动保留 + 配对数据集落盘」。"""
    real_info = sync_real_market_retention(
        real_retention_path=real_retention_path,
        retention_days=retention_days,
        reference_date=reference_date,
        data_file=data_file,
        prefer_real=prefer_real,
    )
    ref = _parse_date(reference_date) or _parse_date(real_info["window_end"])
    ledger_info = prune_forecast_ledger(
        ledger_path=ledger_path,
        retention_days=retention_days,
        reference_date=ref,
    )

    # 读取保留窗口内的真实价格索引并构造配对改进数据集
    actual_index = load_actual_price_index(
        data_file=data_file,
        prefer_real=prefer_real,
        real_retention_path=real_retention_path,
    )
    entries = load_ledger(ledger_path)
    paired_curves: list[dict[str, Any]] = []
    matured_count = 0
    matched_points = 0
    for entry in entries:
        ev = evaluate_ledger_entry(entry, actual_index)
        if ev["summary"]["is_matured"]:
            matured_count += 1
            matched_points += len(ev["matched"])
        paired_curves.append(
            {
                "forecast_id": entry.get("forecast_id"),
                "item_id": entry.get("item_id"),
                "as_of_date": entry.get("as_of_date"),
                "anchor_price": entry.get("anchor_price"),
                "horizon": entry.get("horizon"),
                "model_id": entry.get("model_id"),
                "source_bucket": entry.get("source_bucket"),
                "is_matured": ev["summary"]["is_matured"],
                "is_complete": ev["summary"]["is_complete"],
                "mape": ev["summary"].get("mape"),
                "rw_mape": ev["summary"].get("rw_mape"),
                "edge_vs_rw": ev["summary"].get("edge_vs_rw"),
                "matched_curve": ev["matched"],
                "pending_points": [
                    pt
                    for pt in (entry.get("points") or [])
                    if str(pt.get("date") or "")[:10] not in actual_index.get(str(entry.get("item_id") or ""), {})
                ],
            }
        )

    dataset = {
        "updated_at": _now_iso(),
        "retention_days": int(retention_days),
        "window_start": real_info["window_start"],
        "window_end": real_info["window_end"],
        "real_items_count": real_info["items"],
        "real_bars_kept": real_info["kept_bars"],
        "forecast_curves_kept": ledger_info["kept"],
        "forecast_curves_pruned": ledger_info["pruned"],
        "matured_curves_count": matured_count,
        "pending_curves_count": max(0, ledger_info["kept"] - matured_count),
        "matched_points_count": matched_points,
        "paired_curves": paired_curves,
    }
    paired_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = paired_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(paired_path)

    return {
        "retention_days": int(retention_days),
        "window_start": real_info["window_start"],
        "window_end": real_info["window_end"],
        "real_market": real_info,
        "forecast_ledger": ledger_info,
        "matured_curves_count": matured_count,
        "pending_curves_count": dataset["pending_curves_count"],
        "matched_points_count": matched_points,
        "paired_file": str(paired_path),
    }


def retention_status(
    *,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    real_retention_path: Path = REAL_RETENTION_FILE,
    paired_path: Path = PAIRED_RETENTION_FILE,
    retention_days: int = DEFAULT_RETENTION_DAYS,
) -> dict[str, Any]:
    """查询当前 2 周（14 天）预测与真实数据保留库的状态摘要。"""
    entries = load_ledger(ledger_path)
    f_dates = sorted(
        {str(r.get("as_of_date") or "")[:10] for r in entries if r.get("as_of_date")}
    )
    real_count = 0
    r_dates: list[str] = []
    r_items: set[str] = set()
    if real_retention_path.exists():
        with real_retention_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                real_count += 1
                if row.get("date"):
                    r_dates.append(str(row["date"])[:10])
                if row.get("item_id"):
                    r_items.add(str(row["item_id"]))
    r_dates_sorted = sorted(set(r_dates))
    return {
        "retention_days": int(retention_days),
        "forecast_curves_kept": len(entries),
        "forecast_window": [f_dates[0], f_dates[-1]] if f_dates else [None, None],
        "real_bars_kept": real_count,
        "real_items_kept": len(r_items),
        "real_window": [r_dates_sorted[0], r_dates_sorted[-1]] if r_dates_sorted else [None, None],
        "paired_dataset_exists": paired_path.exists(),
        "files": {
            "forecast_ledger": str(ledger_path),
            "real_market_14d": str(real_retention_path),
            "paired_14d_dataset": str(paired_path),
        },
    }


def record_forecast_run(
    payload: dict[str, Any],
    *,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    dedupe_same_day: bool = True,
    retention_days: int | None = DEFAULT_RETENTION_DAYS,
    origin: str | None = None,
) -> int:
    """将一次预测的全部模型曲线追加写入 JSONL 账本，并自动执行 14 天滚动保留清理。

    ``origin`` 区分「实时前瞻预测（live）」与「批量回填/历史重放（backfill）」：
    - 实时预测是真正的前瞻证据，可用于闭环优化；
    - 回填预测仅用于展示误差，不得驱动生产参数更新；两者同键也不互相去重。
    """
    item_id = str(payload.get("item_id") or "").strip()
    as_of_date = str(payload.get("as_of_price_date") or "")[:10]
    anchor_price = float(payload.get("last_price") or 0.0)
    horizon = int(payload.get("horizon") or 0)
    models = payload.get("models") or []
    if not item_id or not as_of_date or anchor_price <= 0 or not models:
        return 0
    origin_val = str(origin or payload.get("forecast_origin") or "live").strip().lower() or "live"

    provenance = payload.get("data_provenance") or {}
    bucket = _source_bucket(
        str(payload.get("data_source") or provenance.get("source") or ""),
        bool(provenance.get("is_synthetic", False)),
    )
    sigma_daily = float(payload.get("annualized_volatility") or 0.0) / sqrt(365.0)
    if sigma_daily <= 1e-6:
        sigma_daily = 0.02

    existing_keys: set[tuple[str, str, int, str, str, str]] = set()
    if dedupe_same_day and ledger_path.exists():
        with ledger_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                existing_keys.add(
                    (
                        str(row.get("item_id") or ""),
                        str(row.get("as_of_date") or ""),
                        int(row.get("horizon") or 0),
                        str(row.get("model_id") or ""),
                        str(row.get("source_bucket") or ""),
                        str(row.get("origin") or "legacy"),
                    )
                )

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    batch_id = uuid.uuid4().hex[:10]
    created_at = _now_iso()

    with ledger_path.open("a", encoding="utf-8") as fh:
        for model in models:
            model_id = str(model.get("model_id") or "").strip()
            points = model.get("forecast") or []
            if not model_id or not points:
                continue
            key = (item_id, as_of_date, horizon, model_id, bucket, origin_val)
            if dedupe_same_day and key in existing_keys:
                continue
            clean_points = [
                {
                    "date": str(pt["date"])[:10],
                    "price": round(float(pt["price"]), 4),
                    "lower": round(float(pt.get("lower", pt["price"])), 4),
                    "upper": round(float(pt.get("upper", pt["price"])), 4),
                }
                for pt in points
                if pt.get("date") and float(pt.get("price") or 0.0) > 0
            ]
            if not clean_points:
                continue
            entry = {
                "forecast_id": f"{batch_id}-{model_id}",
                "created_at": created_at,
                "item_id": item_id,
                "as_of_date": as_of_date,
                "anchor_price": round(anchor_price, 4),
                "horizon": horizon,
                "model_id": model_id,
                "model_name": str(model.get("name") or model_id),
                "source_bucket": bucket,
                "origin": origin_val,
                "data_source": str(payload.get("data_source") or ""),
                "sigma_daily": round(sigma_daily, 6),
                "interval_k": round(float(model.get("interval_k") or 2.2), 4),
                "shrink": round(float(model.get("shrink") or 0.0), 4),
                "predicted_action": str((model.get("signal") or {}).get("action") or "HOLD"),
                "points": clean_points,
            }
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            existing_keys.add(key)
            written += 1

    if written > 0 and retention_days is not None and retention_days > 0:
        prune_forecast_ledger(ledger_path, retention_days=retention_days)
    return written


def load_ledger(
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    *,
    source_bucket: str | None = None,
    item_id: str | None = None,
    model_id: str | None = None,
    origin: str | None = None,
) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with ledger_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if source_bucket and row.get("source_bucket") != source_bucket:
                continue
            if item_id and row.get("item_id") != item_id:
                continue
            if model_id and row.get("model_id") != model_id:
                continue
            if origin and str(row.get("origin") or "legacy") != origin:
                continue
            rows.append(row)
    return rows


def load_actual_price_index(
    *,
    data_file: Path | str = DEFAULT_DATA_FILE,
    prefer_real: bool = True,
    real_retention_path: Path = REAL_RETENTION_FILE,
) -> dict[str, dict[str, float]]:
    """构造 `{item_id: {YYYY-MM-DD: actual_price}}` 真值索引（含 14 天真实行情保留库）。"""
    index: dict[str, dict[str, float]] = {}

    csv_path = Path(data_file)
    if csv_path.exists():
        grouped_csv = group_by_item(load_market_data(csv_path))
        for item_id, records in grouped_csv.items():
            target = index.setdefault(item_id, {})
            for rec in records:
                if rec.price > 0:
                    target[rec.date.isoformat()] = float(rec.price)

    if prefer_real:
        grouped_real, _ = load_real_kline_dataset()
        for item_id, records in grouped_real.items():
            target = index.setdefault(item_id, {})
            for rec in records:
                if rec.price > 0:
                    target[rec.date.isoformat()] = float(rec.price)
        if real_retention_path.exists():
            with real_retention_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    iid = str(row.get("item_id") or "")
                    dt_str = str(row.get("date") or "")[:10]
                    p = float(row.get("price") or 0.0)
                    if iid and dt_str and p > 0:
                        index.setdefault(iid, {})[dt_str] = p

    return index


def evaluate_ledger_entry(
    entry: dict[str, Any],
    actual_index: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """将单条预测曲线与真实未来价格逐日对齐并计算误差明细。"""
    item_id = str(entry.get("item_id") or "")
    prices_by_date = actual_index.get(item_id, {})
    anchor = float(entry.get("anchor_price") or 0.0)
    sigma_daily = max(float(entry.get("sigma_daily") or 0.02), 1e-4)

    matched: list[dict[str, Any]] = []
    for step, pt in enumerate(entry.get("points") or [], start=1):
        d = str(pt.get("date") or "")[:10]
        actual = prices_by_date.get(d)
        if actual is None or actual <= 0:
            continue
        pred = float(pt["price"])
        lower = float(pt.get("lower", pred))
        upper = float(pt.get("upper", pred))
        if pred <= 0:
            continue

        abs_err = abs(actual - pred)
        pct_err = (pred - actual) / actual
        ape = abs_err / actual
        rw_ape = abs(actual - anchor) / actual if anchor > 0 else 0.0
        log_err = log(actual / pred)
        norm_resid = abs(log_err) / (sigma_daily * sqrt(max(step, 1)))
        covered = lower <= actual <= upper
        winkler = winkler_interval_score(actual, lower, upper, alpha=0.10) / max(actual, 1e-6)

        pred_dir = 1 if pred > anchor * 1.0005 else (-1 if pred < anchor * 0.9995 else 0)
        act_dir = 1 if actual > anchor * 1.0005 else (-1 if actual < anchor * 0.9995 else 0)
        dir_hit = 0.5 if (pred_dir == 0 or act_dir == 0) else (1.0 if pred_dir == act_dir else 0.0)

        matched.append(
            {
                "step": step,
                "date": d,
                "predicted": round(pred, 4),
                "actual": round(actual, 4),
                "rw_price": round(anchor, 4),
                "lower": round(lower, 4),
                "upper": round(upper, 4),
                "abs_error": round(abs_err, 4),
                "pct_error": round(pct_err, 5),
                "ape": round(ape, 5),
                "rw_ape": round(rw_ape, 5),
                "edge": round(rw_ape - ape, 5),
                "norm_abs_residual": round(norm_resid, 4),
                "covered": covered,
                "winkler_rel": round(winkler, 5),
                "direction_hit": dir_hit,
            }
        )

    is_matured = len(matched) > 0
    is_complete = len(matched) >= len(entry.get("points") or []) and is_matured
    summary: dict[str, Any] = {
        "matched_points": len(matched),
        "total_points": len(entry.get("points") or []),
        "is_matured": is_matured,
        "is_complete": is_complete,
    }
    if matched:
        model_mape = mean(p["ape"] for p in matched)
        rw_mape = mean(p["rw_ape"] for p in matched)
        curve_ic = (
            spearman_ic([p["predicted"] for p in matched], [p["actual"] for p in matched])
            if len(matched) >= 3
            else 0.0
        )
        summary.update(
            {
                "mape": round(model_mape, 5),
                "rw_mape": round(rw_mape, 5),
                "edge_vs_rw": round((rw_mape - model_mape) / rw_mape if rw_mape > 1e-9 else 0.0, 5),
                "diff_vs_rw": round(rw_mape - model_mape, 6),
                "mae": round(mean(p["abs_error"] for p in matched), 4),
                "rmse": round(sqrt(mean(p["abs_error"] ** 2 for p in matched)), 4),
                "bias": round(mean(p["pct_error"] for p in matched), 5),
                "coverage_rate": round(mean(1.0 if p["covered"] else 0.0 for p in matched), 4),
                "winkler_rel": round(mean(p["winkler_rel"] for p in matched), 5),
                "direction_hit": round(mean(p["direction_hit"] for p in matched), 4),
                "curve_ic": round(curve_ic, 4),
                "win_vs_rw": 1.0 if model_mape < rw_mape else 0.0,
                "final_error": matched[-1]["ape"],
            }
        )
    return {
        "entry": entry,
        "matched": matched,
        "summary": summary,
    }


def summarize_tracking(
    *,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    actual_index: dict[str, dict[str, float]] | None = None,
    data_file: Path | str = DEFAULT_DATA_FILE,
    source_bucket: str | None = None,
    real_retention_path: Path = REAL_RETENTION_FILE,
    paired_path: Path = PAIRED_RETENTION_FILE,
    origin: str | None = None,
) -> dict[str, Any]:
    """汇总 2 周保留窗口内预测记录的真实误差统计、排行榜与分步长曲线。

    ``origin="live"`` 可只统计实时前瞻预测（排除批量回填/旧版无标记记录）。
    """
    entries = load_ledger(ledger_path, source_bucket=source_bucket, origin=origin)
    if actual_index is None:
        actual_index = load_actual_price_index(
            data_file=data_file, real_retention_path=real_retention_path
        )

    per_model: dict[str, list[dict[str, Any]]] = {}
    per_model_dates: dict[str, list[str]] = {}
    per_step: dict[int, list[dict[str, Any]]] = {}
    model_names: dict[str, str] = {}
    model_resids: dict[str, list[float]] = {}
    matured_forecasts = 0
    complete_forecasts = 0
    total_matched_points = 0
    items_seen: set[str] = set()
    buckets_seen: set[str] = set()

    for entry in entries:
        items_seen.add(str(entry.get("item_id") or ""))
        buckets_seen.add(str(entry.get("source_bucket") or "local"))
        ev = evaluate_ledger_entry(entry, actual_index)
        if not ev["summary"]["is_matured"]:
            continue
        matured_forecasts += 1
        if ev["summary"]["is_complete"]:
            complete_forecasts += 1
        mid = str(entry["model_id"])
        model_names[mid] = str(entry.get("model_name") or mid)
        per_model.setdefault(mid, []).append(ev["summary"])
        per_model_dates.setdefault(mid, []).append(str(entry.get("as_of_date") or ""))
        total_matched_points += len(ev["matched"])
        for pt in ev["matched"]:
            per_step.setdefault(int(pt["step"]), []).append(pt)
            model_resids.setdefault(mid, []).append(float(pt["norm_abs_residual"]))

    leaderboard: list[dict[str, Any]] = []
    for mid, rows in per_model.items():
        mapes = [r["mape"] for r in rows]
        rw_mapes = [r["rw_mape"] for r in rows]
        diffs = [r["diff_vs_rw"] for r in rows]
        avg_m = mean(mapes)
        avg_rw = mean(rw_mapes)
        edge = (avg_rw - avg_m) / avg_rw if avg_rw > 1e-9 else 0.0
        sd = pstdev(diffs) if len(diffs) > 1 else 0.0
        t_stat_naive = mean(diffs) / (sd / sqrt(len(diffs))) if sd > 1e-12 else 0.0
        # 按 as_of_date 聚类：同一信号日的横截面多标的、相邻切点高度重叠，
        # 直接按预测条数算 t 会把有效样本高估数倍；这里用「每个信号日的均值」作为独立观测。
        dates_for_model = per_model_dates.get(mid) or [""] * len(rows)
        by_date: dict[str, list[float]] = {}
        for d_key, diff_v in zip(dates_for_model, diffs):
            by_date.setdefault(str(d_key), []).append(float(diff_v))
        cluster_means = [mean(v) for v in by_date.values()]
        k_clusters = len(cluster_means)
        if k_clusters >= 2:
            sd_c = stdev(cluster_means)
            if sd_c > 1e-12:
                t_stat = mean(cluster_means) / (sd_c / sqrt(k_clusters))
            else:
                cm_mean = mean(cluster_means)
                t_stat = 6.0 if cm_mean > 0 else (-6.0 if cm_mean < 0 else 0.0)
        else:
            t_stat = 0.0
        p_val = one_sided_p_value(t_stat, df=max(1, k_clusters - 1)) if k_clusters > 1 else 1.0
        leaderboard.append(
            {
                "model_id": mid,
                "model_name": model_names.get(mid, mid),
                "matured_forecasts": len(rows),
                "independent_dates": k_clusters,
                "matched_points": sum(r["matched_points"] for r in rows),
                "mape": round(avg_m, 4),
                "accuracy": round(1.0 - avg_m, 4),
                "rw_mape": round(avg_rw, 4),
                "edge_vs_rw": round(edge, 4),
                "edge_t_stat": round(t_stat, 3),
                "edge_t_stat_naive": round(t_stat_naive, 3),
                "edge_p_value": round(p_val, 4),
                "bias": round(mean(r["bias"] for r in rows), 4),
                "win_rate_vs_rw": round(mean(r["win_vs_rw"] for r in rows), 4),
                "coverage_rate": round(mean(r["coverage_rate"] for r in rows), 4),
                "winkler_rel": round(mean(r["winkler_rel"] for r in rows), 4),
                "direction_hit": round(mean(r["direction_hit"] for r in rows), 4),
                "curve_ic": round(mean(r["curve_ic"] for r in rows), 4),
                "sample_residuals": len(model_resids.get(mid, [])),
            }
        )

    leaderboard.sort(key=lambda r: (-(r["edge_vs_rw"]), r["mape"]))

    step_curve: list[dict[str, Any]] = []
    for step in sorted(per_step):
        pts = per_step[step]
        avg_ape = mean(p["ape"] for p in pts)
        avg_rw_ape = mean(p["rw_ape"] for p in pts)
        step_curve.append(
            {
                "step": step,
                "samples": len(pts),
                "mape": round(avg_ape, 4),
                "accuracy": round(1.0 - avg_ape, 4),
                "rw_mape": round(avg_rw_ape, 4),
                "edge_vs_rw": round(
                    (avg_rw_ape - avg_ape) / max(avg_rw_ape, 1e-9),
                    4,
                ),
                "bias": round(mean(p["pct_error"] for p in pts), 4),
                "coverage_rate": round(mean(1.0 if p["covered"] else 0.0 for p in pts), 4),
            }
        )

    overall_mape = mean(r["mape"] for rows in per_model.values() for r in rows) if per_model else 0.0
    overall_rw = mean(r["rw_mape"] for rows in per_model.values() for r in rows) if per_model else 0.0
    overall_cov = mean(r["coverage_rate"] for rows in per_model.values() for r in rows) if per_model else 0.0
    ret = retention_status(
        ledger_path=ledger_path,
        real_retention_path=real_retention_path,
        paired_path=paired_path,
    )

    return {
        "total_logged": len(entries),
        "matured_forecasts": matured_forecasts,
        "complete_forecasts": complete_forecasts,
        "pending_forecasts": max(0, len(entries) - matured_forecasts),
        "total_matched_points": total_matched_points,
        "unique_items": len(items_seen),
        "source_buckets": sorted(buckets_seen),
        "overall_mape": round(overall_mape, 4),
        "overall_accuracy": round(1.0 - overall_mape, 4) if per_model else 0.0,
        "overall_rw_mape": round(overall_rw, 4),
        "overall_edge_vs_rw": round((overall_rw - overall_mape) / overall_rw if overall_rw > 1e-9 else 0.0, 4),
        "overall_coverage_rate": round(overall_cov, 4),
        "origin_filter": origin or "all",
        "retention": ret,
        "leaderboard": leaderboard,
        "step_curve": step_curve,
        "_normalized_residuals_by_model": model_resids,
    }


def list_comparisons(
    *,
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    actual_index: dict[str, dict[str, float]] | None = None,
    data_file: Path | str = DEFAULT_DATA_FILE,
    item_id: str | None = None,
    model_id: str | None = None,
    source_bucket: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    entries = load_ledger(
        ledger_path,
        source_bucket=source_bucket,
        item_id=item_id,
        model_id=model_id,
    )
    if actual_index is None:
        actual_index = load_actual_price_index(data_file=data_file)

    results: list[dict[str, Any]] = []
    for entry in reversed(entries):
        ev = evaluate_ledger_entry(entry, actual_index)
        if not ev["summary"]["is_matured"]:
            continue
        results.append(
            {
                "forecast_id": entry.get("forecast_id"),
                "item_id": entry.get("item_id"),
                "as_of_date": entry.get("as_of_date"),
                "anchor_price": entry.get("anchor_price"),
                "horizon": entry.get("horizon"),
                "model_id": entry.get("model_id"),
                "model_name": entry.get("model_name"),
                "source_bucket": entry.get("source_bucket"),
                "summary": ev["summary"],
                "curve": ev["matched"],
            }
        )
        if len(results) >= limit:
            break
    return results
