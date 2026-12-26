"""SteamDT OpenAPI 采集源封装（唯一批量数据源）。

测试时可按函数注入 fake source；生产环境直接使用官方接口（带缓存兜底）。
"""

from __future__ import annotations

from typing import Any, Iterable
from urllib.parse import quote

from .. import steamdt_openapi as api
from ..platform_compare import _normalize_raw_quotes


def fetch_catalog() -> list[dict[str, Any]]:
    return api.load_base_items(refresh=True)


def fetch_daily_kline(item_id: str) -> list[dict[str, Any]]:
    return api.load_item_kline(item_id, platform="ALL", kline_type=2, refresh=True)


def fetch_hourly_kline(item_id: str) -> list[dict[str, Any]]:
    return api.load_item_hourly_kline(item_id, platform="ALL", refresh=True)


def fetch_quotes_single(item_id: str) -> list[dict[str, Any]]:
    raw = api._request_json(f"/open/cs2/v1/price/single?marketHashName={quote(str(item_id))}")
    return _normalize_raw_quotes(raw)


def fetch_quotes_batch(item_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    names = [str(i) for i in item_ids if str(i).strip()]
    if not names:
        return {}
    raw = api._request_json(
        "/open/cs2/v1/price/batch",
        method="POST",
        payload={"marketHashNames": names},
    )
    out: dict[str, list[dict[str, Any]]] = {}
    if isinstance(raw, list):
        for row in raw:
            if not isinstance(row, dict):
                continue
            name = str(row.get("marketHashName") or "").strip()
            if name:
                out[name] = _normalize_raw_quotes(row.get("dataList") or [])
    return out
