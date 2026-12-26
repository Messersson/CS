"""SteamDT OpenAPI 令牌桶与每日预算（持久化在 SQLite，重启不丢）。

官方限额（doc.steamdt.com/6369437m0，2026-12-26）：
  - /open/cs2/item/v1/kline          120 次/分
  - /open/cs2/v1/price/single         60 次/分
  - /open/cs2/v1/price/batch           1 次/分
  - /open/cs2/v1/base                  1 次/日
  - /open/cs2/v1/wear              36,000 次/时

默认只使用约 70% 额度，留出重试、手动刷新与突发余量。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

DEFAULT_LIMITS: dict[str, dict[str, float]] = {
    "kline": {"per_minute": 84, "per_day": 120_000},
    "price_single": {"per_minute": 42, "per_day": 60_000},
    "price_batch": {"per_minute": 1, "per_day": 1_000},
    "base": {"per_minute": 1, "per_day": 1},
    "wear": {"per_minute": 420, "per_day": 600_000},
}


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    retry_after: float = 0.0
    reason: str = ""


def _utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


class ApiBudget:
    """按「分钟窗口 + 自然日窗口」两级计数的持久化令牌桶。

    ``acquire`` 通过 ``BEGIN IMMEDIATE`` 在同一事务内读改写两个窗口计数，
    多进程同时采集也不会超发（SQLite WAL + busy_timeout）。
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        limits: dict[str, dict[str, float]] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.conn = conn
        merged = {k: dict(v) for k, v in DEFAULT_LIMITS.items()}
        for endpoint, spec in (limits or {}).items():
            merged.setdefault(endpoint, {}).update(spec)
        self.limits = merged
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def _keys(now: datetime) -> tuple[str, str]:
        return now.strftime("%Y-%m-%dT%H:%M"), now.strftime("%Y-%m-%d")

    def acquire(self, endpoint: str, *, cost: float = 1.0, now: datetime | None = None) -> BudgetDecision:
        spec = self.limits.get(endpoint)
        if not spec:
            return BudgetDecision(True)
        moment = _utc(now or self.clock())
        minute_key, day_key = self._keys(moment)
        per_minute = float(spec.get("per_minute", 0) or 0)
        per_day = float(spec.get("per_day", 0) or 0)
        if per_minute <= 0 or cost > per_minute:
            return BudgetDecision(False, 60.0, "per_minute_limit")

        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            m_row = cur.execute(
                "SELECT used FROM api_budget WHERE endpoint=? AND window_kind='minute' AND window_start=?",
                (endpoint, minute_key),
            ).fetchone()
            m_used = float(m_row[0]) if m_row else 0.0
            d_row = cur.execute(
                "SELECT used FROM api_budget WHERE endpoint=? AND window_kind='day' AND window_start=?",
                (endpoint, day_key),
            ).fetchone()
            d_used = float(d_row[0]) if d_row else 0.0
            if m_used + cost > per_minute + 1e-9:
                cur.execute("ROLLBACK")
                return BudgetDecision(
                    False,
                    60.0 - moment.second - moment.microsecond / 1e6,
                    "per_minute_limit",
                )
            if per_day > 0 and d_used + cost > per_day + 1e-9:
                cur.execute("ROLLBACK")
                midnight = moment.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() + 86400
                return BudgetDecision(False, max(1.0, midnight - moment.timestamp()), "per_day_limit")
            cur.execute(
                """INSERT INTO api_budget (endpoint, window_kind, window_start, used)
                   VALUES (?, 'minute', ?, ?)
                   ON CONFLICT(endpoint, window_kind, window_start) DO UPDATE SET used=used+excluded.used""",
                (endpoint, minute_key, cost),
            )
            cur.execute(
                """INSERT INTO api_budget (endpoint, window_kind, window_start, used)
                   VALUES (?, 'day', ?, ?)
                   ON CONFLICT(endpoint, window_kind, window_start) DO UPDATE SET used=used+excluded.used""",
                (endpoint, day_key, cost),
            )
            cur.execute("COMMIT")
        except Exception:
            cur.execute("ROLLBACK")
            raise
        return BudgetDecision(True)

    def usage(self, endpoint: str, *, now: datetime | None = None) -> dict[str, Any]:
        moment = _utc(now or self.clock())
        minute_key, day_key = self._keys(moment)
        spec = self.limits.get(endpoint, {})
        rows = {
            (r["window_kind"], r["window_start"]): float(r["used"])
            for r in self.conn.execute(
                "SELECT window_kind, window_start, used FROM api_budget WHERE endpoint=?", (endpoint,)
            ).fetchall()
        }
        return {
            "endpoint": endpoint,
            "per_minute_limit": spec.get("per_minute"),
            "used_minute": rows.get(("minute", minute_key), 0.0),
            "per_day_limit": spec.get("per_day"),
            "used_day": rows.get(("day", day_key), 0.0),
        }

    def usage_all(self, *, now: datetime | None = None) -> list[dict[str, Any]]:
        return [self.usage(ep, now=now) for ep in sorted(self.limits)]
