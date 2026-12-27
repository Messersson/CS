"""多 AI 大模型联合投研委员会（AI Committee）。

职责：
  1. **统一设置与持久化**：管理模拟托管、实盘账本的「多 AI 联合意见」开关、协同模式
     （``advisory`` 仅附带建议 / ``vote_gate`` 联合投票把关 / ``supplement`` 联合把关 + AI 补充选品）、
     默认模型池与月度训练自动生效开关。
  2. **批量预测与 6 小时磁盘缓存**：供「买入榜」与「选品雷达」按需预测 Top N 标的，
     避免重复扣费与重复等待。
  3. **决策复核与独立留痕归档**：追加写入 ``data/ai_committee_opinions.jsonl``，
     完整保存多模型各自意见、共识曲线与本地模型信号，供后续胜率对比与月度 AI 训练使用。
  4. **绝对安全原则**：没有配置 AI 或接口超时/失败时，优雅降级返回空结果，绝不阻塞本地量化交易。
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .config import DATA_DIR, DEFAULT_DATA_FILE
from .gpt_forecast import gpt_forecast_item_multi
from .llm_providers import get_llm_runtimes_by_ids


SETTINGS_FILE = DATA_DIR / "ai_committee_settings.json"
CACHE_FILE = DATA_DIR / "ai_committee_cache.json"
OPINIONS_ARCHIVE_FILE = DATA_DIR / "ai_committee_opinions.jsonl"

CACHE_TTL_SECONDS = 6 * 3600
VALID_MODES = ("advisory", "vote_gate", "supplement")

_LOCK = threading.RLock()
_MEM_CACHE: dict[str, dict[str, Any]] | None = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_settings() -> dict[str, Any]:
    return {
        "autopilot_enabled": False,
        "autopilot_mode": "advisory",
        "realdesk_enabled": False,
        "realdesk_mode": "advisory",
        "profile_ids": [],
        "monthly_auto_enabled": True,
        "monthly_auto_apply": False,
        "updated_at": _now_iso(),
    }


def get_committee_settings(path: Path = SETTINGS_FILE) -> dict[str, Any]:
    with _LOCK:
        base = _default_settings()
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    base.update(raw)
            except Exception:
                pass
        if base.get("autopilot_mode") not in VALID_MODES:
            base["autopilot_mode"] = "advisory"
        if base.get("realdesk_mode") not in VALID_MODES:
            base["realdesk_mode"] = "advisory"
        if not isinstance(base.get("profile_ids"), list):
            base["profile_ids"] = []
        return base


def save_committee_settings(
    updates: dict[str, Any],
    path: Path = SETTINGS_FILE,
) -> dict[str, Any]:
    with _LOCK:
        cur = get_committee_settings(path)
        for key in (
            "autopilot_enabled",
            "realdesk_enabled",
            "monthly_auto_enabled",
            "monthly_auto_apply",
        ):
            if key in updates:
                cur[key] = bool(updates[key])
        for mkey in ("autopilot_mode", "realdesk_mode"):
            if mkey in updates and str(updates[mkey]) in VALID_MODES:
                cur[mkey] = str(updates[mkey])
        if "profile_ids" in updates and isinstance(updates["profile_ids"], list):
            cur["profile_ids"] = [str(x).strip() for x in updates["profile_ids"] if str(x).strip()]
        cur["updated_at"] = _now_iso()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
        return cur


def _load_cache(cache_path: Path = CACHE_FILE) -> dict[str, dict[str, Any]]:
    global _MEM_CACHE
    with _LOCK:
        if cache_path == CACHE_FILE and _MEM_CACHE is not None:
            return _MEM_CACHE
        data: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    data = raw
            except Exception:
                data = {}
        if cache_path == CACHE_FILE:
            _MEM_CACHE = data
        return data


def _save_cache(data: dict[str, dict[str, Any]], cache_path: Path = CACHE_FILE) -> None:
    with _LOCK:
        # 只保留最近 400 条，防止磁盘缓存无限膨胀
        if len(data) > 400:
            items = sorted(data.items(), key=lambda kv: float(kv[1].get("ts") or 0.0), reverse=True)[:400]
            data = dict(items)
            if cache_path == CACHE_FILE:
                global _MEM_CACHE
                _MEM_CACHE = data
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass


def _cache_key(
    item_id: str,
    horizon: int,
    platform: str,
    profile_ids: list[str],
    as_of: str,
) -> str:
    pids = ",".join(sorted(set(str(x).strip() for x in profile_ids if str(x).strip()))) or "active"
    return f"{item_id}|{int(horizon)}|{str(platform).lower()}|{pids}|{as_of}"


def append_opinion_record(record: dict[str, Any], path: Path = OPINIONS_ARCHIVE_FILE) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _compact_opinion(payload: dict[str, Any]) -> dict[str, Any]:
    primary = payload.get("consensus") or payload.get("gpt_forecast") or {}
    models = payload.get("gpt_forecasts") or ([primary] if primary else [])
    votes: dict[str, int] = {"BUY": 0, "HOLD": 0, "SELL": 0}
    slim_models = []
    for m in models:
        act = str(m.get("action") or "HOLD").upper()
        votes[act] = votes.get(act, 0) + 1
        slim_models.append(
            {
                "profile_id": m.get("profile_id"),
                "label": m.get("label") or m.get("provider_name"),
                "model": m.get("model"),
                "action": act,
                "target_price": m.get("target_price"),
                "expected_return": m.get("expected_return"),
                "net_return_sell_fee_only": m.get("net_return_sell_fee_only"),
                "confidence": m.get("confidence"),
                "smart_money_attitude": m.get("smart_money_attitude"),
                "summary": m.get("summary"),
                "buy_advice": m.get("buy_advice"),
            }
        )
    curve = primary.get("forecast_curve") or []
    return {
        "item_id": payload.get("item_id"),
        "horizon": payload.get("horizon"),
        "last_price": payload.get("last_price"),
        "action": str(primary.get("action") or "HOLD").upper(),
        "target_price": primary.get("target_price"),
        "expected_return": primary.get("expected_return"),
        "net_return_sell_fee_only": primary.get("net_return_sell_fee_only"),
        "confidence": primary.get("confidence"),
        "smart_money_attitude": primary.get("smart_money_attitude"),
        "summary": primary.get("summary"),
        "buy_advice": primary.get("buy_advice"),
        "forecast_curve": curve,
        "model_count": len(slim_models),
        "votes": votes,
        "models": slim_models,
        "failed_models": payload.get("failed_models") or [],
        "generated_at": payload.get("generated_at") or _now_iso(),
    }


def predict_items_committee(
    item_ids: list[str],
    *,
    horizon: int = 14,
    platform: str = "buff",
    profile_ids: list[str] | None = None,
    source: str = "batch",
    data_file: Path | str = DEFAULT_DATA_FILE,
    max_workers: int = 3,
    use_cache: bool = True,
    max_items: int = 20,
    cache_path: Path = CACHE_FILE,
    opinions_path: Path = OPINIONS_ARCHIVE_FILE,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """批量调用多 AI 预测一组饰品走势（带 6h 磁盘缓存与落盘归档）。"""
    clean_ids = list(dict.fromkeys(str(x).strip() for x in item_ids if str(x).strip()))[: max(1, int(max_items))]
    if not clean_ids:
        return {"items": {}, "count": 0, "cached_count": 0, "failed": [], "generated_at": _now_iso()}

    settings = get_committee_settings()
    eff_pids = list(profile_ids) if profile_ids else list(settings.get("profile_ids") or [])
    runtimes = get_llm_runtimes_by_ids(eff_pids)
    if not runtimes:
        return {
            "items": {},
            "count": 0,
            "cached_count": 0,
            "failed": [],
            "error": "尚未配置 AI 模型服务商，请先在「系统 ▾ → AI 模型」添加至少一个模型",
            "generated_at": _now_iso(),
        }
    active_pids = [str(r.get("profile_id") or r.get("provider")) for r in runtimes]
    as_of = as_of_date or date.today().isoformat()
    cache = _load_cache(cache_path)
    now_ts = time.time()

    results: dict[str, dict[str, Any]] = {}
    todo: list[str] = []
    cached_count = 0
    for iid in clean_ids:
        ck = _cache_key(iid, horizon, platform, active_pids, as_of)
        hit = cache.get(ck) if use_cache else None
        if hit and (now_ts - float(hit.get("ts") or 0.0)) < CACHE_TTL_SECONDS and isinstance(hit.get("data"), dict):
            results[iid] = {**hit["data"], "cached": True}
            cached_count += 1
        else:
            todo.append(iid)

    failed: list[dict[str, str]] = []

    def _run_one(iid: str) -> tuple[str, dict[str, Any] | None, str | None]:
        try:
            raw = gpt_forecast_item_multi(
                iid,
                data_file=data_file,
                horizon=horizon,
                use_live=True,
                profile_ids=active_pids,
                platform=platform,
            )
            return iid, _compact_opinion(raw), None
        except Exception as exc:
            return iid, None, str(exc)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, min(len(todo), max_workers))) as ex:
            futs = [ex.submit(_run_one, iid) for iid in todo]
            for fut in as_completed(futs):
                iid, op, err = fut.result()
                if op is not None:
                    results[iid] = {**op, "cached": False}
                    ck = _cache_key(iid, horizon, platform, active_pids, as_of)
                    cache[ck] = {"ts": now_ts, "data": op}
                    append_opinion_record(
                        {
                            "timestamp": _now_iso(),
                            "as_of_date": as_of,
                            "source": source,
                            "profile_ids": active_pids,
                            **{k: op.get(k) for k in ("item_id", "horizon", "last_price", "action", "target_price", "expected_return", "net_return_sell_fee_only", "confidence", "smart_money_attitude", "votes", "model_count", "models")},
                        },
                        path=opinions_path,
                    )
                else:
                    failed.append({"item_id": iid, "error": err or "调用失败"})
        _save_cache(cache, cache_path)

    return {
        "items": results,
        "count": len(results),
        "cached_count": cached_count,
        "failed": failed,
        "profile_ids": active_pids,
        "generated_at": _now_iso(),
    }


def evaluate_committee_for_decision(
    item_ids: list[str],
    *,
    mode: str = "advisory",
    horizon: int = 7,
    platform: str = "buff",
    profile_ids: list[str] | None = None,
    source: str = "autopilot_sim",
    extra_candidates: list[str] | None = None,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """为托管决策或实盘建议单生成多 AI 联合意见（可投票把关 + 补充提名）。"""
    eff_mode = mode if mode in VALID_MODES else "advisory"
    targets = list(dict.fromkeys(str(x).strip() for x in item_ids if str(x).strip()))[:6]
    extras: list[str] = []
    if eff_mode == "supplement" and extra_candidates:
        tset = set(targets)
        extras = [str(x).strip() for x in extra_candidates if str(x).strip() and str(x).strip() not in tset][:4]

    all_ids = targets + extras
    if not all_ids:
        return {"enabled": False, "mode": eff_mode, "opinions": {}, "vetoed_items": [], "nominated_items": []}

    batch = predict_items_committee(
        all_ids,
        horizon=horizon,
        platform=platform,
        profile_ids=profile_ids,
        source=source,
        max_items=10,
        as_of_date=as_of_date,
    )
    opinions = batch.get("items") or {}
    if not opinions:
        return {
            "enabled": False,
            "mode": eff_mode,
            "error": batch.get("error"),
            "opinions": {},
            "vetoed_items": [],
            "nominated_items": [],
        }

    vetoed: list[str] = []
    if eff_mode in ("vote_gate", "supplement"):
        for iid in targets:
            op = opinions.get(iid)
            if not op:
                continue
            votes = op.get("votes") or {}
            total = max(1, int(op.get("model_count") or sum(votes.values()) or 1))
            sell_votes = int(votes.get("SELL") or 0)
            if sell_votes * 2 >= total:
                vetoed.append(iid)

    nominated: list[dict[str, Any]] = []
    if eff_mode == "supplement":
        for iid in extras:
            op = opinions.get(iid)
            if not op:
                continue
            if str(op.get("action") or "").upper() == "BUY" and float(op.get("net_return_sell_fee_only") or 0.0) > 0:
                nominated.append(
                    {
                        "item_id": iid,
                        "action": op.get("action"),
                        "target_price": op.get("target_price"),
                        "expected_return": op.get("expected_return"),
                        "net_return_sell_fee_only": op.get("net_return_sell_fee_only"),
                        "smart_money_attitude": op.get("smart_money_attitude"),
                        "summary": op.get("summary"),
                    }
                )
        nominated = nominated[:2]

    return {
        "enabled": True,
        "mode": eff_mode,
        "profile_ids": batch.get("profile_ids") or [],
        "opinions": opinions,
        "cached_count": batch.get("cached_count", 0),
        "failed": batch.get("failed") or [],
        "vetoed_items": vetoed,
        "nominated_items": nominated,
        "generated_at": _now_iso(),
    }


def summarize_committee_status(
    *,
    opinions_path: Path = OPINIONS_ARCHIVE_FILE,
    cache_path: Path = CACHE_FILE,
    grouped: dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    """返回多 AI 委员会设置、归档记录数量与已到期意见真实命中率 PK 统计。"""
    settings = get_committee_settings()
    cache = _load_cache(cache_path)
    total_records = 0
    by_source: dict[str, int] = {}
    all_rows: list[dict[str, Any]] = []
    if opinions_path.exists():
        try:
            for line in opinions_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                total_records += 1
                src = str(rec.get("source") or "unknown")
                by_source[src] = by_source.get(src, 0) + 1
                all_rows.append(rec)
        except Exception:
            pass

    # 对照到期后的真实收盘价计算多 AI 意见真实命中率
    matured = 0
    hits = 0
    rets: list[float] = []
    buy_hits = 0
    buy_cnt = 0
    if all_rows:
        if grouped is None:
            try:
                from .real_data import load_real_kline_dataset

                grouped, _ = load_real_kline_dataset()
            except Exception:
                grouped = {}
        today = date.today()
        for rec in all_rows:
            iid = str(rec.get("item_id") or "")
            d_str = str(rec.get("as_of_date") or "")[:10]
            hz = int(rec.get("horizon") or 7)
            entry_px = float(rec.get("last_price") or 0.0)
            act = str(rec.get("action") or "HOLD").upper()
            if not iid or not d_str or entry_px <= 0 or iid not in grouped:
                continue
            try:
                as_of_d = date.fromisoformat(d_str)
            except ValueError:
                continue
            if (today - as_of_d).days < hz:
                continue
            target_d = as_of_d.toordinal() + hz
            future_rec = next((r for r in grouped[iid] if r.date.toordinal() >= target_d), None)
            if not future_rec or future_rec.price <= 0:
                continue
            real_ret = (float(future_rec.price) - entry_px) / entry_px
            matured += 1
            rets.append(real_ret)
            if (act == "BUY" and real_ret > 0) or (act == "SELL" and real_ret < 0) or (act == "HOLD" and abs(real_ret) <= 0.03):
                hits += 1
            if act == "BUY":
                buy_cnt += 1
                if real_ret > 0:
                    buy_hits += 1

    return {
        "settings": settings,
        "cache_entries": len(cache),
        "total_opinions": total_records,
        "by_source": by_source,
        "accuracy_pk": {
            "matured_count": matured,
            "hit_rate": round(hits / matured, 4) if matured else None,
            "avg_real_return": round(sum(rets) / len(rets), 4) if rets else None,
            "buy_count": buy_cnt,
            "buy_hit_rate": round(buy_hits / buy_cnt, 4) if buy_cnt else None,
        },
        "recent": list(reversed(all_rows[-12:])),
        "generated_at": _now_iso(),
    }
