from __future__ import annotations

from enum import Enum


class TradeAction(str, Enum):
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"


class PlanStatus(str, Enum):
    READY = "READY"
    WATCH = "WATCH"
    REDUCE = "REDUCE"
    BLOCKED = "BLOCKED"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class OrderIntent(str, Enum):
    LIMIT_BUY = "LIMIT_BUY"
    LIMIT_SELL = "LIMIT_SELL"
    OBSERVE = "OBSERVE"
