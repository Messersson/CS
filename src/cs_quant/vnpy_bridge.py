from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any

from .config import DEFAULT_DATA_FILE, ROOT_DIR
from .data import MarketRecord, group_by_item, load_market_data, split_item_id
from .market_report import MarketFlowReport, build_market_flow_report
from .pipeline import forecast_item


VNPY_SOURCE_DIR = ROOT_DIR / "external_projects" / "vnpy"
if VNPY_SOURCE_DIR.exists() and str(VNPY_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(VNPY_SOURCE_DIR))

try:
    from vnpy.event import Event, EventEngine  # type: ignore  # noqa: E402
    from vnpy.trader.constant import Exchange, Interval, Product  # type: ignore  # noqa: E402
    from vnpy.trader.object import BarData, ContractData, TickData  # type: ignore  # noqa: E402
except ImportError:
    from enum import Enum

    class Exchange(Enum):
        LOCAL = "LOCAL"

    class Interval(Enum):
        DAILY = "d"

    class Product(Enum):
        SPOT = "SPOT"

    class Event:
        def __init__(self, type: str, data: Any = None) -> None:
            self.type = type
            self.data = data

    class EventEngine:
        def __init__(self, interval: int = 60) -> None:
            self.interval = interval
            self._handlers: dict[str, list[Any]] = {}

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def register(self, event_type: str, handler: Any) -> None:
            self._handlers.setdefault(event_type, []).append(handler)

        def put(self, event: Event) -> None:
            for handler in self._handlers.get(event.type, ()):
                handler(event)

    @dataclass
    class ContractData:
        gateway_name: str
        symbol: str
        exchange: Exchange
        name: str
        product: Product
        size: int = 1
        pricetick: float = 0.01
        min_volume: int = 1
        history_data: bool = True
        extra: dict[str, Any] | None = None

        @property
        def vt_symbol(self) -> str:
            return f"{self.symbol}.{self.exchange.value}"

    @dataclass
    class BarData:
        gateway_name: str
        symbol: str
        exchange: Exchange
        datetime: datetime
        interval: Interval
        volume: float = 0.0
        turnover: float = 0.0
        open_interest: float = 0.0
        open_price: float = 0.0
        high_price: float = 0.0
        low_price: float = 0.0
        close_price: float = 0.0
        extra: dict[str, Any] | None = None

        @property
        def vt_symbol(self) -> str:
            return f"{self.symbol}.{self.exchange.value}"

    @dataclass
    class TickData:
        gateway_name: str
        symbol: str
        exchange: Exchange
        datetime: datetime
        name: str = ""
        volume: float = 0.0
        turnover: float = 0.0
        open_interest: float = 0.0
        last_price: float = 0.0
        last_volume: float = 0.0
        open_price: float = 0.0
        high_price: float = 0.0
        low_price: float = 0.0
        pre_close: float = 0.0
        bid_price_1: float = 0.0
        ask_price_1: float = 0.0
        bid_volume_1: int = 0
        ask_volume_1: int = 0
        extra: dict[str, Any] | None = None

        @property
        def vt_symbol(self) -> str:
            return f"{self.symbol}.{self.exchange.value}"


EVENT_SKIN_CONTRACT = "eSkinContract"
EVENT_SKIN_BAR = "eSkinBar"
EVENT_SKIN_TICK = "eSkinTick"
EVENT_SKIN_FORECAST = "eSkinForecast"
EVENT_SKIN_PLAN = "eSkinPlan"
EVENT_SKIN_MARKET_REPORT = "eSkinMarketReport"
EVENT_SKIN_LOG = "eSkinLog"

SKIN_EXCHANGE = Exchange.LOCAL
SKIN_GATEWAY_NAME = "CS_SKIN"


@dataclass(frozen=True)
class SkinEngineSnapshot:
    engine_name: str
    gateway_name: str
    contract_count: int
    bar_count: int
    tick_count: int
    forecast_count: int
    plan_count: int
    report_count: int
    recent_events: list[dict[str, Any]]


class SkinVnpyBridge:
    def __init__(
        self,
        data_file: Path | str = DEFAULT_DATA_FILE,
        event_engine: EventEngine | None = None,
    ) -> None:
        self.data_file = Path(data_file)
        self.event_engine = event_engine or EventEngine(interval=60)
        self.owns_event_engine = event_engine is None
        self.contracts: dict[str, ContractData] = {}
        self.bars: dict[str, list[BarData]] = {}
        self.ticks: dict[str, TickData] = {}
        self.forecasts: dict[str, dict[str, Any]] = {}
        self.trade_plans: dict[str, dict[str, Any]] = {}
        self.market_reports: list[dict[str, Any]] = []
        self.recent_events: list[dict[str, Any]] = []
        self._registered = False

    def start(self) -> None:
        if self.owns_event_engine:
            self.event_engine.start()

    def stop(self) -> None:
        if self.owns_event_engine:
            self.event_engine.stop()

    def register_recorder(self) -> None:
        if self._registered:
            return
        for event_type in [
            EVENT_SKIN_CONTRACT,
            EVENT_SKIN_BAR,
            EVENT_SKIN_TICK,
            EVENT_SKIN_FORECAST,
            EVENT_SKIN_PLAN,
            EVENT_SKIN_MARKET_REPORT,
            EVENT_SKIN_LOG,
        ]:
            self.event_engine.register(event_type, self._record_event)
        self._registered = True

    def _put(self, event_type: str, data: Any) -> None:
        self.event_engine.put(Event(event_type, data))
        self._record_event(Event(event_type, data))

    def _record_event(self, event: Event) -> None:
        data = event.data
        item_id = getattr(data, "name", None) or getattr(data, "symbol", None)
        if isinstance(data, dict):
            item_id = data.get("item_id") or data.get("message") or item_id
        self.recent_events.append(
            {
                "type": event.type,
                "item_id": item_id,
                "time": datetime.now().isoformat(timespec="seconds"),
            }
        )
        self.recent_events = self.recent_events[-80:]

    def load_history(self) -> dict[str, list[MarketRecord]]:
        return group_by_item(load_market_data(self.data_file))

    def publish_contracts(self, item_ids: list[str] | None = None) -> list[ContractData]:
        grouped = self.load_history()
        selected = item_ids or list(grouped)
        contracts: list[ContractData] = []
        for item_id in selected:
            records = grouped.get(item_id)
            if not records:
                continue
            parsed = split_item_id(item_id)
            contract = ContractData(
                gateway_name=SKIN_GATEWAY_NAME,
                symbol=item_id,
                exchange=SKIN_EXCHANGE,
                name=item_id,
                product=Product.SPOT,
                size=1,
                pricetick=0.01,
                min_volume=1,
                history_data=True,
            )
            contract.extra = {
                "weapon": parsed["weapon"],
                "finish": parsed["finish"],
                "wear": parsed["wear"],
                "rarity": records[-1].rarity,
            }
            self.contracts[item_id] = contract
            contracts.append(contract)
            self._put(EVENT_SKIN_CONTRACT, contract)
        return contracts

    def publish_history_bars(
        self,
        item_id: str,
        *,
        limit: int = 180,
    ) -> list[BarData]:
        grouped = self.load_history()
        if item_id not in grouped:
            raise KeyError(f"Unknown item_id: {item_id}")
        records = grouped[item_id][-limit:]
        bars: list[BarData] = []
        previous_close = records[0].price if records else 0.0
        for record in records:
            close_price = record.price
            high_price = max(previous_close, close_price) * 1.002
            low_price = min(previous_close, close_price) * 0.998
            bar = BarData(
                gateway_name=SKIN_GATEWAY_NAME,
                symbol=record.item_id,
                exchange=SKIN_EXCHANGE,
                datetime=datetime.combine(record.date, time(hour=23, minute=59)),
                interval=Interval.DAILY,
                volume=record.volume,
                turnover=record.volume * record.price,
                open_interest=record.supply,
                open_price=previous_close,
                high_price=high_price,
                low_price=low_price,
                close_price=close_price,
            )
            bar.extra = {
                "rarity": record.rarity,
                "sentiment": record.sentiment,
                "steam_index": record.steam_index,
            }
            bars.append(bar)
            self._put(EVENT_SKIN_BAR, bar)
            previous_close = close_price
        self.bars[item_id] = bars
        if bars:
            self.ticks[item_id] = self.bar_to_tick(bars[-1])
            self._put(EVENT_SKIN_TICK, self.ticks[item_id])
        return bars

    def bar_to_tick(self, bar: BarData) -> TickData:
        tick = TickData(
            gateway_name=bar.gateway_name,
            symbol=bar.symbol,
            exchange=bar.exchange,
            datetime=bar.datetime,
            name=bar.symbol,
            volume=bar.volume,
            turnover=bar.turnover,
            open_interest=bar.open_interest,
            last_price=bar.close_price,
            last_volume=bar.volume,
            open_price=bar.open_price,
            high_price=bar.high_price,
            low_price=bar.low_price,
            pre_close=bar.open_price,
            bid_price_1=round(bar.close_price * 0.995, 2),
            ask_price_1=round(bar.close_price * 1.005, 2),
            bid_volume_1=max(int(bar.volume * 0.35), 1),
            ask_volume_1=max(int(bar.volume * 0.28), 1),
        )
        tick.extra = dict(bar.extra or {})
        return tick

    def run_strategy_forecast(
        self,
        item_id: str,
        *,
        horizon: int = 14,
        models: list[str] | None = None,
        use_live: bool = False,
    ) -> dict[str, Any]:
        payload = forecast_item(
            item_id,
            self.data_file,
            horizon=horizon,
            selected_models=models,
            use_live=use_live,
        )
        self.forecasts[item_id] = payload
        if payload.get("trade_plan"):
            self.trade_plans[item_id] = payload["trade_plan"]
            self._put(EVENT_SKIN_PLAN, {"item_id": item_id, "trade_plan": payload["trade_plan"]})
        self._put(EVENT_SKIN_FORECAST, payload)
        return payload

    def publish_market_report(self, *, limit: int = 12) -> dict[str, Any]:
        report: MarketFlowReport = build_market_flow_report(self.data_file, limit=limit)
        payload = report.to_json()
        self.market_reports.append(payload)
        self.market_reports = self.market_reports[-20:]
        self._put(EVENT_SKIN_MARKET_REPORT, payload)
        return payload

    def replay(
        self,
        item_id: str,
        *,
        limit: int = 180,
        horizon: int = 14,
        models: list[str] | None = None,
        use_live: bool = False,
    ) -> dict[str, Any]:
        if item_id not in self.contracts:
            self.publish_contracts([item_id])
        bars = self.publish_history_bars(item_id, limit=limit)
        forecast = self.run_strategy_forecast(
            item_id,
            horizon=horizon,
            models=models,
            use_live=use_live,
        )
        return {
            "item_id": item_id,
            "contract": contract_to_json(self.contracts[item_id]),
            "bars": [bar_to_json(bar) for bar in bars],
            "tick": tick_to_json(self.ticks[item_id]) if item_id in self.ticks else None,
            "forecast": forecast,
            "snapshot": self.snapshot().recent_events,
        }

    def snapshot(self) -> SkinEngineSnapshot:
        return SkinEngineSnapshot(
            engine_name="SkinVnpyBridge",
            gateway_name=SKIN_GATEWAY_NAME,
            contract_count=len(self.contracts),
            bar_count=sum(len(rows) for rows in self.bars.values()),
            tick_count=len(self.ticks),
            forecast_count=len(self.forecasts),
            plan_count=len(self.trade_plans),
            report_count=len(self.market_reports),
            recent_events=list(self.recent_events),
        )


def contract_to_json(contract: ContractData) -> dict[str, Any]:
    return {
        "symbol": contract.symbol,
        "vt_symbol": contract.vt_symbol,
        "exchange": contract.exchange.value,
        "name": contract.name,
        "product": contract.product.value,
        "size": contract.size,
        "pricetick": contract.pricetick,
        "gateway_name": contract.gateway_name,
        "extra": contract.extra or {},
    }


def bar_to_json(bar: BarData) -> dict[str, Any]:
    return {
        "symbol": bar.symbol,
        "vt_symbol": bar.vt_symbol,
        "exchange": bar.exchange.value,
        "datetime": bar.datetime.isoformat(),
        "interval": bar.interval.value if bar.interval else None,
        "volume": bar.volume,
        "turnover": bar.turnover,
        "open_interest": bar.open_interest,
        "open_price": round(bar.open_price, 4),
        "high_price": round(bar.high_price, 4),
        "low_price": round(bar.low_price, 4),
        "close_price": round(bar.close_price, 4),
        "gateway_name": bar.gateway_name,
        "extra": bar.extra or {},
    }


def tick_to_json(tick: TickData) -> dict[str, Any]:
    return {
        "symbol": tick.symbol,
        "vt_symbol": tick.vt_symbol,
        "exchange": tick.exchange.value,
        "datetime": tick.datetime.isoformat(),
        "name": tick.name,
        "last_price": round(tick.last_price, 4),
        "volume": tick.volume,
        "turnover": tick.turnover,
        "open_interest": tick.open_interest,
        "bid_price_1": tick.bid_price_1,
        "ask_price_1": tick.ask_price_1,
        "bid_volume_1": tick.bid_volume_1,
        "ask_volume_1": tick.ask_volume_1,
        "gateway_name": tick.gateway_name,
        "extra": tick.extra or {},
    }


def snapshot_to_json(snapshot: SkinEngineSnapshot) -> dict[str, Any]:
    return asdict(snapshot)


def run_vnpy_replay(
    item_id: str,
    *,
    data_file: Path | str = DEFAULT_DATA_FILE,
    limit: int = 180,
    horizon: int = 14,
    models: list[str] | None = None,
    use_live: bool = False,
) -> dict[str, Any]:
    bridge = SkinVnpyBridge(data_file=data_file)
    bridge.register_recorder()
    return bridge.replay(
        item_id,
        limit=limit,
        horizon=horizon,
        models=models,
        use_live=use_live,
    )


def build_vnpy_status(data_file: Path | str = DEFAULT_DATA_FILE) -> dict[str, Any]:
    bridge = SkinVnpyBridge(data_file=data_file)
    bridge.publish_contracts()
    return snapshot_to_json(bridge.snapshot())


def run_vnpy_market_report(
    *,
    data_file: Path | str = DEFAULT_DATA_FILE,
    limit: int = 12,
) -> dict[str, Any]:
    bridge = SkinVnpyBridge(data_file=data_file)
    bridge.register_recorder()
    report = bridge.publish_market_report(limit=limit)
    return {
        "report": report,
        "vnpy": snapshot_to_json(bridge.snapshot()),
    }
