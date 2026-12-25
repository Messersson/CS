from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .config import DATA_DIR


STEAMDT_BASE_URL = "https://www.steamdt.com"
SNAPSHOT_FILE = DATA_DIR / "steamdt_snapshots.jsonl"


@dataclass(frozen=True)
class PlatformQuote:
    platform: str
    platform_name: str
    price: float | None
    bidding_price: float | None = None
    bidding_count: int | None = None
    sell_count: int | None = None
    update_time: int | None = None
    link: str | None = None


@dataclass(frozen=True)
class SteamDTItemSnapshot:
    source: str
    fetched_at: str
    item_id: str
    item_name: str
    market_hash_name: str
    steamdt_item_id: str | None
    lowest_price: float | None
    survive_num: int | None
    holders_num: int | None
    turnover_rate: float | None
    transaction_count_3d: int | None
    diff_1d: float | None
    diff_7d: float | None
    diff_30d: float | None
    diff_6m: float | None
    cash_ratio: float | None
    update_time: int | None
    quotes: list[PlatformQuote]
    analysis_tags: list[str]
    url: str


def steamdt_url(market_hash_name: str) -> str:
    return f"{STEAMDT_BASE_URL}/cs2/{quote(market_hash_name, safe='')}"


def fetch_steamdt_html(market_hash_name: str, timeout: int = 12) -> str:
    url = steamdt_url(market_hash_name)
    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    with urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def _extract_nuxt_payload(html: str) -> list[Any]:
    match = re.search(
        r'<script type="application/json" data-nuxt-data="nuxt-app"[^>]*>(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError("SteamDT Nuxt payload not found")
    text = unescape(match.group(1))
    return json.loads(text)


def _decode_nuxt_payload(table: list[Any]) -> Any:
    cache: dict[int, Any] = {}

    def decode_ref(index: int) -> Any:
        if index in cache:
            return cache[index]
        raw = table[index]
        if isinstance(raw, dict):
            decoded: dict[str, Any] = {}
            cache[index] = decoded
            decoded.update({key: decode_value(value) for key, value in raw.items()})
            return decoded
        if isinstance(raw, list):
            placeholder: list[Any] = []
            cache[index] = placeholder
            decoded = decode_list(raw)
            cache[index] = decoded
            return decoded
        return raw

    def decode_value(value: Any) -> Any:
        if isinstance(value, int) and 0 <= value < len(table):
            return decode_ref(value)
        if isinstance(value, dict):
            return {key: decode_value(child) for key, child in value.items()}
        if isinstance(value, list):
            return decode_list(value)
        return value

    def decode_list(value: list[Any]) -> Any:
        if value and isinstance(value[0], str):
            tag = value[0]
            if tag in {"ShallowReactive", "Reactive", "Ref"}:
                return decode_value(value[1]) if len(value) > 1 else None
            if tag == "EmptyRef":
                return None
            if tag == "Set":
                return [decode_value(child) for child in value[1:]]
        return [decode_value(child) for child in value]

    return decode_ref(0)


def _walk(value: Any, seen: set[int] | None = None):
    seen = seen or set()
    if isinstance(value, (dict, list)):
        marker = id(value)
        if marker in seen:
            return
        seen.add(marker)
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk(child, seen)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child, seen)


def _safe_float(value: Any) -> float | None:
    if value is None or value is False:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    if value is None or value is False:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _clean_tag(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return re.sub(r"<[^>]+>", "", unescape(value)).strip() or None


def _find_detail(payload: list[Any], market_hash_name: str) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for node in _walk(payload):
        if not isinstance(node, dict):
            continue
        if node.get("marketHashName") == market_hash_name and "sellingPriceList" in node:
            candidates.append(node)
        elif node.get("marketHashName") == market_hash_name and "lowestPrice" in node:
            candidates.append(node)
    if candidates:
        return max(candidates, key=lambda row: len(row))
    for node in _walk(payload):
        if isinstance(node, dict) and "sellingPriceList" in node and "marketHashName" in node:
            return node
    raise ValueError("SteamDT item detail block not found")


def _quotes_from_rows(raw_quotes: Any) -> list[PlatformQuote]:
    quotes: list[PlatformQuote] = []
    if not isinstance(raw_quotes, list):
        return quotes
    for row in raw_quotes:
        if not isinstance(row, dict):
            continue
        quotes.append(
            PlatformQuote(
                platform=str(row.get("platform") or ""),
                platform_name=str(row.get("platformName") or row.get("platform") or ""),
                price=_safe_float(row.get("price")),
                bidding_price=_safe_float(row.get("biddingPrice")),
                bidding_count=_safe_int(row.get("biddingCount")),
                sell_count=_safe_int(row.get("sellCount")),
                update_time=_safe_int(row.get("updateTime")),
                link=row.get("link") if isinstance(row.get("link"), str) else None,
            )
        )
    return quotes


def _platform_quotes(detail: dict[str, Any]) -> list[PlatformQuote]:
    return _quotes_from_rows(detail.get("platformPriceList") or detail.get("sellingPriceList") or [])


def _find_orderbook_quotes(payload: Any) -> list[PlatformQuote]:
    best_rows: list[dict[str, Any]] = []
    best_score = 0
    for node in _walk(payload):
        if not isinstance(node, list):
            continue
        rows = [row for row in node if isinstance(row, dict)]
        if len(rows) < 2:
            continue
        platform_rows = [row for row in rows if "platform" in row and "platformName" in row]
        if len(platform_rows) < 2:
            continue
        score = sum(
            int("biddingPrice" in row) + int("biddingCount" in row) + int("sellCount" in row)
            for row in platform_rows
        )
        if score > best_score:
            best_score = score
            best_rows = platform_rows
    return _quotes_from_rows(best_rows)


def _merge_quotes(left: list[PlatformQuote], right: list[PlatformQuote]) -> list[PlatformQuote]:
    merged: dict[str, PlatformQuote] = {quote.platform: quote for quote in left if quote.platform}
    for quote in right:
        key = quote.platform
        if not key:
            continue
        current = merged.get(key)
        if current is None:
            merged[key] = quote
            continue
        merged[key] = PlatformQuote(
            platform=key,
            platform_name=quote.platform_name or current.platform_name,
            price=quote.price if quote.price is not None else current.price,
            bidding_price=quote.bidding_price
            if quote.bidding_price is not None
            else current.bidding_price,
            bidding_count=quote.bidding_count
            if quote.bidding_count is not None
            else current.bidding_count,
            sell_count=quote.sell_count if quote.sell_count is not None else current.sell_count,
            update_time=quote.update_time if quote.update_time is not None else current.update_time,
            link=quote.link or current.link,
        )
    return list(merged.values())


def parse_steamdt_snapshot(html: str, requested_market_hash_name: str) -> SteamDTItemSnapshot:
    payload = _decode_nuxt_payload(_extract_nuxt_payload(html))
    detail = _find_detail(payload, requested_market_hash_name)
    tags: list[str] = []
    for tag in detail.get("analysisTags") or []:
        if isinstance(tag, dict):
            cleaned = _clean_tag(tag.get("desc")) or _clean_tag(tag.get("key"))
            if cleaned:
                tags.append(cleaned)

    market_hash_name = str(detail.get("marketHashName") or requested_market_hash_name)
    quotes = _merge_quotes(_platform_quotes(detail), _find_orderbook_quotes(payload))
    return SteamDTItemSnapshot(
        source="steamdt",
        fetched_at=datetime.now(timezone.utc).isoformat(),
        item_id=market_hash_name,
        item_name=str(detail.get("name") or market_hash_name),
        market_hash_name=market_hash_name,
        steamdt_item_id=str(detail.get("itemId") or detail.get("id") or "") or None,
        lowest_price=_safe_float(detail.get("lowestPrice") or detail.get("sellPrice")),
        survive_num=_safe_int(detail.get("surviveNum")),
        holders_num=_safe_int(detail.get("holdersNum")),
        turnover_rate=_safe_float(detail.get("turnoverRate")),
        transaction_count_3d=_safe_int(detail.get("transactionCount")),
        diff_1d=_safe_float(detail.get("diff1Day")),
        diff_7d=_safe_float(detail.get("diff7Day")),
        diff_30d=_safe_float(detail.get("diff30Day")),
        diff_6m=_safe_float(detail.get("diff6Month")),
        cash_ratio=_safe_float(detail.get("cashRatio")),
        update_time=_safe_int(detail.get("updateTime")),
        quotes=quotes,
        analysis_tags=tags,
        url=steamdt_url(market_hash_name),
    )


def snapshot_to_json(snapshot: SteamDTItemSnapshot) -> dict[str, Any]:
    payload = asdict(snapshot)
    payload["quotes"] = [asdict(quote_row) for quote_row in snapshot.quotes]
    return payload


def append_snapshot(snapshot: SteamDTItemSnapshot, path: Path = SNAPSHOT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(snapshot_to_json(snapshot), ensure_ascii=False) + "\n")


def load_latest_snapshot(
    market_hash_name: str, path: Path = SNAPSHOT_FILE
) -> SteamDTItemSnapshot | None:
    if not path.exists():
        return None
    latest: dict[str, Any] | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("market_hash_name") == market_hash_name or row.get("item_id") == market_hash_name:
                latest = row
    if latest is None:
        return None
    return SteamDTItemSnapshot(
        source=str(latest.get("source") or "steamdt"),
        fetched_at=str(latest.get("fetched_at") or ""),
        item_id=str(latest.get("item_id") or market_hash_name),
        item_name=str(latest.get("item_name") or market_hash_name),
        market_hash_name=str(latest.get("market_hash_name") or market_hash_name),
        steamdt_item_id=latest.get("steamdt_item_id"),
        lowest_price=_safe_float(latest.get("lowest_price")),
        survive_num=_safe_int(latest.get("survive_num")),
        holders_num=_safe_int(latest.get("holders_num")),
        turnover_rate=_safe_float(latest.get("turnover_rate")),
        transaction_count_3d=_safe_int(latest.get("transaction_count_3d")),
        diff_1d=_safe_float(latest.get("diff_1d")),
        diff_7d=_safe_float(latest.get("diff_7d")),
        diff_30d=_safe_float(latest.get("diff_30d")),
        diff_6m=_safe_float(latest.get("diff_6m")),
        cash_ratio=_safe_float(latest.get("cash_ratio")),
        update_time=_safe_int(latest.get("update_time")),
        quotes=[
            PlatformQuote(
                platform=str(row.get("platform") or ""),
                platform_name=str(row.get("platform_name") or ""),
                price=_safe_float(row.get("price")),
                bidding_price=_safe_float(row.get("bidding_price")),
                bidding_count=_safe_int(row.get("bidding_count")),
                sell_count=_safe_int(row.get("sell_count")),
                update_time=_safe_int(row.get("update_time")),
                link=row.get("link"),
            )
            for row in latest.get("quotes", [])
            if isinstance(row, dict)
        ],
        analysis_tags=list(latest.get("analysis_tags") or []),
        url=str(latest.get("url") or steamdt_url(market_hash_name)),
    )


def fetch_snapshot(
    market_hash_name: str,
    *,
    cache_on_success: bool = True,
    allow_cache_fallback: bool = True,
) -> SteamDTItemSnapshot:
    try:
        html = fetch_steamdt_html(market_hash_name)
        snapshot = parse_steamdt_snapshot(html, market_hash_name)
        if cache_on_success:
            append_snapshot(snapshot)
        return snapshot
    except (URLError, TimeoutError, ValueError, json.JSONDecodeError):
        if allow_cache_fallback:
            cached = load_latest_snapshot(market_hash_name)
            if cached is not None:
                return cached
        raise
