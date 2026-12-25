from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class MarketRecord:
    item_id: str
    date: date
    price: float
    volume: float
    supply: float
    rarity: str
    sentiment: float
    steam_index: float
    #: 可选真实 OHLC 字段（向后兼容 CSV 无 OHLC 场景）。
    open: float | None = None
    high: float | None = None
    low: float | None = None
    #: 数据诚实度标记：明确区分真实观测量与占位符/合成数据，
    #: 避免下游模型把假成交量当作真实信号。
    has_real_volume: bool = True
    has_real_supply: bool = True
    source: str = "csv"
    #: 小时级/日内曲线微观结构特征（由 24 小时高频曲线聚合，无成交量字段时用于捕捉主力托盘/扫货/派发）：
    twap: float | None = None
    active_hours: int | None = None
    intraday_rv: float | None = None
    intraday_jump: float | None = None
    dip_recovery: float | None = None


def parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def split_item_id(item_id: str) -> dict[str, str]:
    wear = ""
    base_name = item_id
    if item_id.endswith(")") and " (" in item_id:
        base_name, wear = item_id.rsplit(" (", 1)
        wear = wear[:-1]
    if " | " in base_name:
        weapon, finish = base_name.split(" | ", 1)
    else:
        weapon, finish = base_name, ""
    return {"weapon": weapon, "finish": finish, "wear": wear}


def load_market_data(path: Path | str) -> list[MarketRecord]:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Market data file not found: {data_path}")

    records: list[MarketRecord] = []
    with data_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            records.append(
                MarketRecord(
                    item_id=row["item_id"],
                    date=parse_date(row["date"]),
                    price=float(row["price"]),
                    volume=float(row["volume"]),
                    supply=float(row["supply"]),
                    rarity=row.get("rarity", "Unknown"),
                    sentiment=float(row.get("sentiment", 0.0)),
                    steam_index=float(row.get("steam_index", 100.0)),
                )
            )
    records.sort(key=lambda record: (record.item_id, record.date))
    return records


def save_market_data(path: Path | str, records: Iterable[MarketRecord]) -> None:
    data_path = Path(path)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "item_id",
        "date",
        "price",
        "volume",
        "supply",
        "rarity",
        "sentiment",
        "steam_index",
    ]
    with data_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "item_id": record.item_id,
                    "date": record.date.isoformat(),
                    "price": f"{record.price:.4f}",
                    "volume": f"{record.volume:.2f}",
                    "supply": f"{record.supply:.2f}",
                    "rarity": record.rarity,
                    "sentiment": f"{record.sentiment:.4f}",
                    "steam_index": f"{record.steam_index:.4f}",
                }
            )


def group_by_item(records: Iterable[MarketRecord]) -> dict[str, list[MarketRecord]]:
    grouped: dict[str, list[MarketRecord]] = {}
    for record in records:
        grouped.setdefault(record.item_id, []).append(record)
    for item_records in grouped.values():
        item_records.sort(key=lambda record: record.date)
    return grouped


def list_items(records: Iterable[MarketRecord]) -> list[dict[str, object]]:
    grouped = group_by_item(records)
    items: list[dict[str, object]] = []
    for item_id, item_records in grouped.items():
        latest = item_records[-1]
        previous = item_records[-8] if len(item_records) >= 8 else item_records[0]
        change_7d = (latest.price - previous.price) / previous.price if previous.price else 0.0
        items.append(
            {
                "item_id": item_id,
                **split_item_id(item_id),
                "rarity": latest.rarity,
                "latest_price": round(latest.price, 2),
                "latest_volume": round(latest.volume, 2),
                "change_7d": round(change_7d, 4),
                "history_points": len(item_records),
                "last_date": latest.date.isoformat(),
            }
        )
    return sorted(items, key=lambda item: str(item["item_id"]))
