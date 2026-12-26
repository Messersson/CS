from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from http.client import IncompleteRead
from math import log, pi, sqrt
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import DATA_DIR
from .data import MarketRecord, split_item_id
from .secret_store import read_steamdt_api_key_internal, read_steamdt_api_keys_internal


OPENAPI_BASE_URL = "https://open.steamdt.com"
BASE_INFO_CACHE_FILE = DATA_DIR / "steamdt_base_items.json"
KLINE_CACHE_DIR = DATA_DIR / "steamdt_kline"
HOURLY_CACHE_DIR = DATA_DIR / "steamdt_hourly"
API_KEY_FILE = DATA_DIR / "steamdt_api_key.txt"
BASE_INFO_CACHE_TTL_SECONDS = 23 * 60 * 60
KLINE_CACHE_TTL_SECONDS = 30 * 60
#: SteamDT 为国内时区时间戳（日线零点对应 UTC+8 00:00 = UTC 16:00）。
STEAMDT_TZ = timezone(timedelta(hours=8))


class SteamDTOpenAPIError(RuntimeError):
    """Raised when the SteamDT OpenAPI cannot return usable data."""


def steamdt_api_key() -> str | None:
    return read_steamdt_api_key_internal()


def openapi_configured() -> bool:
    return bool(steamdt_api_key())


def _openapi_base_url() -> str:
    return os.environ.get("STEAMDT_OPENAPI_BASE_URL", OPENAPI_BASE_URL).rstrip("/")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    number = _safe_float(value)
    return int(number) if number is not None else None


def _extract_data(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    success = payload.get("success")
    code = payload.get("code")
    err_code = payload.get("errorCode")
    if success is False or (code not in {None, 0, "0", 200, "200"} and "data" in payload):
        message = payload.get("errorMsg") or payload.get("message") or payload.get("msg") or err_code or code
        prefix = f"[{err_code}] " if err_code not in {None, ""} else ""
        raise SteamDTOpenAPIError(f"SteamDT OpenAPI {prefix}{message}")
    return payload.get("data", payload)


def _request_json(path: str, *, method: str = "GET", payload: dict[str, Any] | None = None) -> Any:
    keys = read_steamdt_api_keys_internal()
    if not keys:
        raise SteamDTOpenAPIError("Missing STEAMDT_API_KEY")

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    last_exc: Exception | None = None

    # 仅在主密钥鉴权失效（HTTP 401/403）时自动切换至备用密钥；不对 429 限流进行轮询绕过
    for key_idx, (_slot, api_key) in enumerate(keys):
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "cs-skin-quant/0.1",
        }
        if payload is not None:
            headers["Content-Type"] = "application/json"

        auth_failed = False
        text = ""
        for attempt in range(3):
            request = Request(
                f"{_openapi_base_url()}{path}",
                data=body,
                method=method,
                headers={**headers, "Connection": "close"},
            )
            try:
                with urlopen(request, timeout=25) as response:
                    text = response.read().decode("utf-8", errors="replace")
                last_exc = None
                break
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                last_exc = SteamDTOpenAPIError(f"SteamDT OpenAPI HTTP {exc.code}: {detail}")
                if exc.code in {401, 403}:
                    auth_failed = True
                    break
                if exc.code == 404:
                    raise last_exc from exc
            except (URLError, IncompleteRead, TimeoutError, OSError) as exc:
                last_exc = SteamDTOpenAPIError(f"SteamDT OpenAPI request failed: {exc}")
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))

        if last_exc is None:
            try:
                return _extract_data(json.loads(text))
            except json.JSONDecodeError as exc:
                raise SteamDTOpenAPIError("SteamDT OpenAPI returned invalid JSON") from exc

        if auth_failed and key_idx + 1 < len(keys):
            continue
        raise last_exc

    raise last_exc or SteamDTOpenAPIError("SteamDT OpenAPI request failed")


def _cache_is_fresh(path: Path, ttl_seconds: int) -> bool:
    if not path.exists():
        return False
    age = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
    return age <= ttl_seconds


def _read_cache(path: Path, key: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = payload.get(key) if isinstance(payload, dict) else payload
    return rows if isinstance(rows, list) else []


def _write_cache(path: Path, key: str, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"fetched_at": _now_iso(), key: rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _normalize_platforms(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    platforms: list[dict[str, str]] = []
    for row in value:
        if not isinstance(row, dict):
            continue
        platform = str(row.get("platform") or row.get("name") or row.get("platformName") or "")
        item_id = str(row.get("itemId") or row.get("platformItemId") or row.get("id") or "")
        if platform or item_id:
            platforms.append({"platform": platform, "item_id": item_id})
    return platforms


def _normalize_base_item(row: dict[str, Any]) -> dict[str, Any] | None:
    market_hash_name = str(
        row.get("marketHashName")
        or row.get("market_hash_name")
        or row.get("market_hashname")
        or row.get("hashName")
        or row.get("name")
        or ""
    ).strip()
    if not market_hash_name:
        return None

    parsed = split_item_id(market_hash_name)
    platforms = _normalize_platforms(row.get("platformList") or row.get("platforms"))
    return {
        "item_id": market_hash_name,
        "market_hash_name": market_hash_name,
        "steamdt_item_id": str(row.get("itemId") or row.get("id") or "") or None,
        "display_name": str(row.get("name") or market_hash_name),
        "weapon": str(row.get("weapon") or parsed["weapon"]),
        "finish": str(row.get("finish") or parsed["finish"]),
        "wear": str(row.get("wear") or parsed["wear"]),
        "rarity": str(
            row.get("rarityName")
            or row.get("rarity")
            or row.get("qualityName")
            or row.get("quality")
            or "Unknown"
        ),
        "latest_price": _safe_float(
            row.get("lowestPrice") or row.get("sellPrice") or row.get("price")
        ),
        "latest_volume": _safe_float(row.get("volume") or row.get("transactionCount")) or 0.0,
        "change_7d": _safe_float(row.get("diff7Day") or row.get("change_7d")) or 0.0,
        "history_points": _safe_int(row.get("historyPoints")) or 0,
        "last_date": row.get("updateTime") or row.get("updatedAt") or None,
        "source": "steamdt_openapi",
        "platform_count": len(platforms),
        "platforms": platforms,
    }


def _normalize_base_items(rows: Any) -> list[dict[str, Any]]:
    if isinstance(rows, dict):
        for key in ("list", "items", "records", "rows"):
            if isinstance(rows.get(key), list):
                rows = rows[key]
                break
    if not isinstance(rows, list):
        raise SteamDTOpenAPIError("SteamDT base info response is not a list")

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = _normalize_base_item(row)
        if item is None:
            continue
        key = str(item["item_id"])
        if key in seen:
            continue
        seen.add(key)
        items.append(item)
    return sorted(items, key=lambda item: str(item["item_id"]))


def load_base_items(
    *,
    refresh: bool = False,
    allow_cache_fallback: bool = True,
    cache_path: Path = BASE_INFO_CACHE_FILE,
) -> list[dict[str, Any]]:
    if not refresh and _cache_is_fresh(cache_path, BASE_INFO_CACHE_TTL_SECONDS):
        cached = _read_cache(cache_path, "items")
        if cached:
            return cached

    if not openapi_configured():
        cached = _read_cache(cache_path, "items") if allow_cache_fallback else []
        if cached:
            return cached
        raise SteamDTOpenAPIError("Missing STEAMDT_API_KEY")

    try:
        items = _normalize_base_items(_request_json("/open/cs2/v1/base"))
        _write_cache(cache_path, "items", items)
        return items
    except SteamDTOpenAPIError:
        if allow_cache_fallback:
            cached = _read_cache(cache_path, "items")
            if cached:
                return cached
        raise


def merge_catalog_with_local_history(
    steamdt_items: list[dict[str, Any]],
    local_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    local_by_id = {str(item.get("item_id")): item for item in local_items}
    merged: list[dict[str, Any]] = []
    for item in steamdt_items:
        row = dict(item)
        local = local_by_id.get(str(row["item_id"]))
        if local:
            row.update(
                {
                    "latest_price": local.get("latest_price"),
                    "latest_volume": local.get("latest_volume"),
                    "change_7d": local.get("change_7d"),
                    "history_points": local.get("history_points"),
                    "last_date": local.get("last_date"),
                    "local_history": True,
                }
            )
        else:
            row["local_history"] = False
        merged.append(row)
    return sorted(merged, key=lambda item: str(item["item_id"]))


def _kline_cache_path(market_hash_name: str, platform: str, special_style: str | None, kline_type: int) -> Path:
    digest = hashlib.sha1(
        f"{market_hash_name}|{platform}|{special_style or ''}|{kline_type}".encode("utf-8")
    ).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", market_hash_name).strip("_")[:64] or "item"
    return KLINE_CACHE_DIR / f"{slug}_{kline_type}_{platform}_{digest}.json"


def load_item_kline(
    market_hash_name: str,
    *,
    platform: str = "ALL",
    special_style: str | None = None,
    kline_type: int = 2,
    refresh: bool = False,
    allow_cache_fallback: bool = True,
) -> list[dict[str, Any]]:
    """读取 SteamDT 日线级 K 线（默认 ``kline_type=2`` = 365 天真实日 OHLC；``type=1`` 为 90 天小时线）。"""
    cache_path = _kline_cache_path(market_hash_name, platform, special_style, kline_type)
    if not refresh and _cache_is_fresh(cache_path, KLINE_CACHE_TTL_SECONDS):
        cached = _read_cache(cache_path, "kline")
        if cached:
            return cached

    if not openapi_configured():
        cached = _read_cache(cache_path, "kline") if allow_cache_fallback else []
        if cached:
            return cached
        raise SteamDTOpenAPIError("Missing STEAMDT_API_KEY")

    payload: dict[str, Any] = {
        "marketHashName": market_hash_name,
        "platform": platform,
        "type": kline_type,
    }
    if special_style:
        payload["specialStyle"] = special_style

    try:
        rows = _request_json("/open/cs2/item/v1/kline", method="POST", payload=payload)
        normalized = _normalize_kline_rows(rows)
        _write_cache(cache_path, "kline", normalized)
        return normalized
    except SteamDTOpenAPIError:
        if allow_cache_fallback:
            cached = _read_cache(cache_path, "kline")
            if cached:
                return cached
        raise


def _hourly_cache_path(market_hash_name: str, platform: str = "ALL") -> Path:
    digest = hashlib.sha1(f"{market_hash_name}|{platform}|hourly".encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", market_hash_name).strip("_")[:64] or "item"
    return HOURLY_CACHE_DIR / f"{slug}_1h_{platform}_{digest}.json"


def load_item_hourly_kline(
    market_hash_name: str,
    *,
    platform: str = "ALL",
    refresh: bool = False,
    allow_cache_fallback: bool = True,
) -> list[dict[str, Any]]:
    """读取 SteamDT 原始 1 小时级高频 K 线（2,160 根小时柱，完整保留不按日覆盖）。"""
    cache_path = _hourly_cache_path(market_hash_name, platform)
    if not refresh and _cache_is_fresh(cache_path, KLINE_CACHE_TTL_SECONDS):
        cached = _read_cache(cache_path, "bars")
        if cached:
            return cached

    if not openapi_configured():
        cached = _read_cache(cache_path, "bars") if allow_cache_fallback else []
        if cached:
            return cached
        raise SteamDTOpenAPIError("Missing STEAMDT_API_KEY")

    payload: dict[str, Any] = {
        "marketHashName": market_hash_name,
        "platform": platform,
        "type": 1,
    }
    try:
        rows = _request_json("/open/cs2/item/v1/kline", method="POST", payload=payload)
        bars: list[dict[str, Any]] = []
        if isinstance(rows, list):
            for raw in rows:
                parsed = _parse_kline_row(raw)
                if parsed is not None:
                    ts = _safe_int(raw[0]) if isinstance(raw, list) and raw else None
                    if ts is not None:
                        parsed["ts"] = ts
                    bars.append(parsed)
        bars.sort(key=lambda r: (r.get("ts") or 0, str(r["date"])))
        _write_cache(cache_path, "bars", bars)
        return bars
    except SteamDTOpenAPIError:
        if allow_cache_fallback:
            cached = _read_cache(cache_path, "bars")
            if cached:
                return cached
        raise


def aggregate_hourly_microstructure(hourly_bars: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    """从每日 24 根小时 K 线中提炼日内主力微观结构特征：

      - ``open/high/low/close``：真实全天开高低收（修复旧版只取最后 1 小时的缺陷）；
      - ``twap``：24 小时时间加权均价（Close > TWAP 表示尾盘或全天持续承接托盘）；
      - ``active_hours``：有实际价格跳动或振幅的小时数（无成交量字段时的真实活跃度代理）；
      - ``intraday_rv``：小时级已实现波动率；
      - ``intraday_jump``：跳跃占比 ``max(0, RV - BPV) / RV``（捕捉大单扫货/砸盘脉冲）；
      - ``dip_recovery``：小时级下探后的次小时修复率（正值高 = 下方有主力限价买墙托盘吸筹）。
    """
    by_day: dict[str, list[dict[str, Any]]] = {}
    for b in sorted(hourly_bars, key=lambda r: (r.get("ts") or 0, str(r.get("date") or ""))):
        d = str(b.get("date") or "")[:10]
        if d and _safe_float(b.get("close")):
            by_day.setdefault(d, []).append(b)

    out: dict[str, dict[str, float | int]] = {}
    prev_close: float | None = None
    for d in sorted(by_day):
        bars = by_day[d]
        closes = [float(b["close"]) for b in bars]
        opens = [float(b.get("open") or b["close"]) for b in bars]
        highs = [float(b.get("high") or b["close"]) for b in bars]
        lows = [float(b.get("low") or b["close"]) for b in bars]

        h_rets: list[float] = []
        active = 0
        last_p = prev_close if prev_close and prev_close > 0 else opens[0]
        for o, h, l, c in zip(opens, highs, lows, closes):
            if h > l * 1.0001 or abs(c - last_p) > last_p * 1e-4:
                active += 1
            if last_p > 0 and c > 0:
                h_rets.append(log(c / last_p))
            last_p = c
        prev_close = closes[-1]

        rv = sum(r * r for r in h_rets)
        # Barndorff-Nielsen & Shephard Bipower Variation (无跳跃连续波动分量)
        if len(h_rets) >= 3:
            bpv = (pi / 2.0) * sum(abs(h_rets[i]) * abs(h_rets[i - 1]) for i in range(1, len(h_rets)))
        else:
            bpv = rv
        jump_ratio = max(0.0, rv - bpv) / rv if rv > 1e-10 else 0.0

        # 下探修复弹性：统计每根下跌小时柱之后 1~2 小时的反弹比例（托盘吸筹特征）
        recoveries: list[float] = []
        for i in range(len(h_rets) - 1):
            if h_rets[i] < -0.002:
                rebound = h_rets[i + 1] / abs(h_rets[i])
                recoveries.append(max(-1.5, min(1.5, rebound)))
        dip_rec = sum(recoveries) / len(recoveries) if recoveries else 0.0

        out[d] = {
            "open": opens[0],
            "high": max(highs),
            "low": min(lows),
            "close": closes[-1],
            "twap": sum(closes) / len(closes),
            "active_hours": active,
            "intraday_rv": sqrt(rv),
            "intraday_jump": min(1.0, jump_ratio),
            "dip_recovery": dip_rec,
            "bar_count": len(bars),
        }
    return out


def _timestamp_to_date(value: Any) -> str | None:
    timestamp = _safe_float(value)
    if timestamp is None:
        return None
    if timestamp > 10_000_000_000:
        timestamp /= 1000
    try:
        return datetime.fromtimestamp(timestamp, tz=STEAMDT_TZ).date().isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def _valid_ohlc(open_price: float, high: float, low: float, close: float) -> bool:
    return high >= max(open_price, low, close) and low <= min(open_price, high, close)


def _parse_kline_row(row: Any) -> dict[str, Any] | None:
    if isinstance(row, dict):
        date_text = (
            row.get("date")
            or row.get("time")
            or row.get("timestamp")
            or row.get("updateTime")
            or row.get("update_time")
        )
        if not isinstance(date_text, str):
            date_text = _timestamp_to_date(date_text)
        close = _safe_float(row.get("close") or row.get("closePrice") or row.get("price"))
        open_price = _safe_float(row.get("open") or row.get("openPrice")) or close
        high = _safe_float(row.get("high") or row.get("highPrice")) or close
        low = _safe_float(row.get("low") or row.get("lowPrice")) or close
        if date_text and close and close > 0:
            return {
                "date": date_text[:10],
                "open": open_price or close,
                "high": high or close,
                "low": low or close,
                "close": close,
            }
        return None

    if not isinstance(row, list) or len(row) < 5:
        return None

    date_text = _timestamp_to_date(row[0])
    values = [_safe_float(value) for value in row[1:5]]
    if date_text is None or any(value is None for value in values):
        return None
    open_price, second, third, fourth = [float(value) for value in values if value is not None]

    # SteamDT docs and common OHLC feeds disagree on array order in some wrappers.
    # Prefer whichever order forms a valid OHLC tuple.
    candidates = [
        (open_price, third, fourth, second),  # [time, open, close, high, low]
        (open_price, second, third, fourth),  # [time, open, high, low, close]
    ]
    for open_value, high, low, close in candidates:
        if close > 0 and _valid_ohlc(open_value, high, low, close):
            return {
                "date": date_text,
                "open": open_value,
                "high": high,
                "low": low,
                "close": close,
            }

    positive = [value for value in (open_price, second, third, fourth) if value > 0]
    if not positive:
        return None
    close = positive[-1]
    return {
        "date": date_text,
        "open": open_price if open_price > 0 else close,
        "high": max(positive),
        "low": min(positive),
        "close": close,
    }


def _normalize_kline_rows(rows: Any) -> list[dict[str, Any]]:
    if isinstance(rows, dict):
        for key in ("list", "items", "records", "rows", "kline"):
            if isinstance(rows.get(key), list):
                rows = rows[key]
                break
    if not isinstance(rows, list):
        raise SteamDTOpenAPIError("SteamDT kline response is not a list")

    by_date: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        parsed = _parse_kline_row(row)
        if parsed is not None:
            by_date.setdefault(str(parsed["date"]), []).append(parsed)
    merged: list[dict[str, Any]] = []
    for key in sorted(by_date):
        day_rows = by_date[key]
        if len(day_rows) == 1:
            merged.append(day_rows[0])
        else:
            # 同一天多根日内/小时 K 线时，必须聚合成真实全天 Open/High/Low/Close，
            # 绝不能用最后一根小时线直接覆盖全天！
            merged.append(
                {
                    "date": key,
                    "open": float(day_rows[0]["open"]),
                    "high": max(float(r["high"]) for r in day_rows),
                    "low": min(float(r["low"]) for r in day_rows),
                    "close": float(day_rows[-1]["close"]),
                }
            )
    return merged


def records_from_kline(
    market_hash_name: str,
    rows: list[dict[str, Any]],
    *,
    rarity: str = "Unknown",
    hourly_micro: dict[str, dict[str, float | int]] | None = None,
) -> list[MarketRecord]:
    records: list[MarketRecord] = []
    for row in rows:
        close = _safe_float(row.get("close"))
        if close is None or close <= 0:
            continue
        date_text = str(row.get("date") or "")[:10]
        try:
            from datetime import datetime as _datetime

            record_date = _datetime.strptime(date_text, "%Y-%m-%d").date()
        except ValueError:
            continue

        micro = (hourly_micro or {}).get(date_text) or {}
        open_price = _safe_float(micro.get("open")) or _safe_float(row.get("open")) or close
        high_price = max(
            close,
            open_price,
            _safe_float(micro.get("high")) or 0.0,
            _safe_float(row.get("high")) or close,
        )
        raw_lows = [
            v
            for v in (close, open_price, _safe_float(micro.get("low")), _safe_float(row.get("low")))
            if v is not None and v > 0
        ]
        low_price = min(raw_lows) if raw_lows else close

        active_h = _safe_int(micro.get("active_hours"))
        records.append(
            MarketRecord(
                item_id=market_hash_name,
                date=record_date,
                price=close,
                volume=float(active_h) if active_h is not None else 0.0,
                supply=0.0,
                rarity=rarity,
                sentiment=0.0,
                steam_index=100.0,
                open=open_price,
                high=high_price,
                low=low_price,
                has_real_volume=False,
                has_real_supply=False,
                source="steamdt_openapi",
                twap=_safe_float(micro.get("twap")) or _safe_float(row.get("twap")),
                active_hours=active_h if active_h is not None else _safe_int(row.get("active_hours")),
                intraday_rv=_safe_float(micro.get("intraday_rv")) or _safe_float(row.get("intraday_rv")),
                intraday_jump=_safe_float(micro.get("intraday_jump")) or _safe_float(row.get("intraday_jump")),
                dip_recovery=_safe_float(micro.get("dip_recovery")) or _safe_float(row.get("dip_recovery")),
            )
        )
    return records


def load_market_records_for_item(
    market_hash_name: str,
    *,
    rarity: str = "Unknown",
    refresh: bool = False,
) -> list[MarketRecord]:
    daily_rows = load_item_kline(market_hash_name, kline_type=2, refresh=refresh)
    hourly_micro: dict[str, dict[str, float | int]] = {}
    try:
        hourly_bars = load_item_hourly_kline(
            market_hash_name, refresh=refresh, allow_cache_fallback=True
        )
        if hourly_bars:
            hourly_micro = aggregate_hourly_microstructure(hourly_bars)
    except SteamDTOpenAPIError:
        pass
    return records_from_kline(
        market_hash_name,
        daily_rows,
        rarity=rarity,
        hourly_micro=hourly_micro,
    )
