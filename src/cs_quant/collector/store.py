"""SQLite PIT 主库：行情数据只追加、不覆盖，支持按 as_of 回放。

与旧版"每个标的一个 JSON 文件、刷新直接覆盖"的缓存不同，这里保留：
  - 目录每日快照与下架状态（避免幸存者偏差）；
  - 日线修订历史（``is_final`` 区分盘中未完成 bar）；
  - 报价变更历史（``quotes_pit`` 仅当价格/数量变化时追加，``quotes_latest`` 物化最新值）；
  - 采集预算窗口（``api_budget``）。

数据库使用标准库 sqlite3（WAL 模式），不引入新依赖。
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..config import DATA_DIR

DEFAULT_DB_PATH = DATA_DIR / "market.sqlite3"


def market_db_path() -> Path:
    """当前生效的 PIT 数据库路径（可用环境变量 ``CS_QUANT_MARKET_DB`` 覆盖，便于测试/多环境）。"""
    override = os.environ.get("CS_QUANT_MARKET_DB")
    return Path(override) if override else DEFAULT_DB_PATH


SCHEMA = """
CREATE TABLE IF NOT EXISTS catalog_snapshot (
  snapshot_date TEXT NOT NULL,
  item_id TEXT NOT NULL,
  market_hash_name TEXT,
  platform_count INTEGER DEFAULT 0,
  platforms_json TEXT,
  source TEXT,
  fetched_at TEXT NOT NULL,
  PRIMARY KEY (snapshot_date, item_id)
);

CREATE TABLE IF NOT EXISTS items (
  item_id TEXT PRIMARY KEY,
  market_hash_name TEXT,
  first_seen TEXT NOT NULL,
  last_seen TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active',
  delisted_at TEXT
);

CREATE TABLE IF NOT EXISTS kline_daily (
  item_id TEXT NOT NULL,
  trade_date TEXT NOT NULL,
  open REAL,
  high REAL,
  low REAL,
  close REAL,
  is_final INTEGER NOT NULL DEFAULT 0,
  fetched_at TEXT NOT NULL,
  source TEXT,
  PRIMARY KEY (item_id, trade_date, fetched_at)
);
CREATE INDEX IF NOT EXISTS idx_kline_daily_item_date ON kline_daily(item_id, trade_date);

CREATE TABLE IF NOT EXISTS kline_hourly (
  item_id TEXT NOT NULL,
  bar_ts INTEGER NOT NULL,
  bar_date TEXT,
  open REAL,
  high REAL,
  low REAL,
  close REAL,
  fetched_at TEXT NOT NULL,
  source TEXT,
  PRIMARY KEY (item_id, bar_ts)
);

CREATE TABLE IF NOT EXISTS quotes_pit (
  item_id TEXT NOT NULL,
  platform TEXT NOT NULL,
  captured_at TEXT NOT NULL,
  provider_update_ts INTEGER,
  sell_price REAL,
  sell_count INTEGER,
  bidding_price REAL,
  bidding_count INTEGER,
  endpoint TEXT,
  PRIMARY KEY (item_id, platform, captured_at)
);
CREATE INDEX IF NOT EXISTS idx_quotes_pit_item_time ON quotes_pit(item_id, captured_at);

CREATE TABLE IF NOT EXISTS quotes_latest (
  item_id TEXT NOT NULL,
  platform TEXT NOT NULL,
  sell_price REAL,
  sell_count INTEGER,
  bidding_price REAL,
  bidding_count INTEGER,
  provider_update_ts INTEGER,
  captured_at TEXT,
  last_seen_at TEXT,
  endpoint TEXT,
  tier TEXT DEFAULT 'C',
  PRIMARY KEY (item_id, platform)
);

CREATE TABLE IF NOT EXISTS coverage (
  item_id TEXT NOT NULL,
  data_type TEXT NOT NULL,
  tier TEXT DEFAULT 'C',
  last_success_at TEXT,
  last_error TEXT,
  PRIMARY KEY (item_id, data_type)
);

CREATE TABLE IF NOT EXISTS api_budget (
  endpoint TEXT NOT NULL,
  window_kind TEXT NOT NULL,
  window_start TEXT NOT NULL,
  used REAL NOT NULL DEFAULT 0,
  PRIMARY KEY (endpoint, window_kind, window_start)
);

CREATE TABLE IF NOT EXISTS collector_runs (
  run_id INTEGER PRIMARY KEY AUTOINCREMENT,
  started_at TEXT,
  finished_at TEXT,
  task TEXT,
  status TEXT,
  detail TEXT
);

CREATE TABLE IF NOT EXISTS instrument_tiers (
  item_id TEXT PRIMARY KEY,
  tier TEXT NOT NULL,
  score REAL NOT NULL DEFAULT 0,
  reason TEXT,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS collector_state (
  key TEXT PRIMARY KEY,
  value TEXT,
  updated_at TEXT
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """打开（并初始化）PIT 数据库；WAL 允许 API 进程只读并发访问。"""
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=30000")
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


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


# ==================== 目录与下架跟踪 ====================


def record_catalog(
    conn: sqlite3.Connection,
    items: Iterable[dict[str, Any]],
    *,
    snapshot_date: str,
    fetched_at: str | None = None,
    source: str = "steamdt_openapi",
) -> int:
    """写入某日目录快照，并 upsert items（新出现标记 active，last_seen 更新）。"""
    ts = fetched_at or now_iso()
    count = 0
    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    try:
        for row in items:
            iid = str(row.get("item_id") or row.get("market_hash_name") or "").strip()
            if not iid:
                continue
            name = str(row.get("market_hash_name") or row.get("item_id") or iid)
            platforms = row.get("platforms") or []
            pcount = row.get("platform_count")
            if pcount is None:
                pcount = len(platforms) if isinstance(platforms, list) else 0
            cur.execute(
                """INSERT INTO catalog_snapshot
                   (snapshot_date, item_id, market_hash_name, platform_count, platforms_json, source, fetched_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(snapshot_date, item_id) DO UPDATE SET
                     market_hash_name=excluded.market_hash_name,
                     platform_count=excluded.platform_count,
                     platforms_json=excluded.platforms_json,
                     source=excluded.source,
                     fetched_at=excluded.fetched_at""",
                (
                    snapshot_date,
                    iid,
                    name,
                    int(pcount or 0),
                    json.dumps(platforms, ensure_ascii=False) if platforms else None,
                    source,
                    ts,
                ),
            )
            cur.execute(
                """INSERT INTO items (item_id, market_hash_name, first_seen, last_seen, status, delisted_at)
                   VALUES (?, ?, ?, ?, 'active', NULL)
                   ON CONFLICT(item_id) DO UPDATE SET
                     market_hash_name=excluded.market_hash_name,
                     last_seen=excluded.last_seen,
                     status='active',
                     delisted_at=NULL""",
                # last_seen 记录「最后出现的目录快照日期」，与 mark_delisted 的 snapshot_date 同口径
                (iid, name, ts, snapshot_date),
            )
            count += 1
        cur.execute("COMMIT")
    except Exception:
        cur.execute("ROLLBACK")
        raise
    return count


def mark_delisted(conn: sqlite3.Connection, *, snapshot_date: str, delisted_at: str | None = None) -> int:
    """在完整目录快照写入后，把当日未出现的 active 标的标记为下架（不删除历史）。"""
    ts = delisted_at or now_iso()
    cur = conn.execute(
        """UPDATE items SET status='delisted', delisted_at=?
           WHERE status='active' AND last_seen != ?""",
        (ts, snapshot_date),
    )
    return int(cur.rowcount or 0)


# ==================== 日线（含修订与终值标记） ====================


def insert_daily_bars(
    conn: sqlite3.Connection,
    item_id: str,
    bars: Iterable[dict[str, Any]],
    *,
    fetched_at: str | None = None,
    final_before_date: str | None = None,
    source: str = "steamdt_openapi",
) -> int:
    """追加日线；与最新修订完全一致的行跳过，变化/修订另起一行保留 PIT 历史。

    ``final_before_date``：严格早于该日期的 bar 视为终值（``is_final=1``），
    当日或之后视为盘中未完成 bar（``is_final=0``），避免污染训练与回测。
    """
    ts = fetched_at or now_iso()
    cutoff = final_before_date or date.today().isoformat()
    iid = str(item_id)
    existing: dict[str, sqlite3.Row] = {}
    for row in conn.execute(
        """SELECT trade_date, open, high, low, close, is_final
           FROM kline_daily WHERE item_id=? ORDER BY trade_date, fetched_at""",
        (iid,),
    ):
        existing[str(row["trade_date"])] = row

    inserted = 0
    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    try:
        for bar in bars:
            trade_date = str(bar.get("date") or bar.get("trade_date") or "")[:10]
            close = _safe_float(bar.get("close"))
            if not trade_date or close is None or close <= 0:
                continue
            op = _safe_float(bar.get("open"))
            hi = _safe_float(bar.get("high"))
            lo = _safe_float(bar.get("low"))
            op = close if op is None or op <= 0 else op
            hi = max(close, op, hi if hi is not None and hi > 0 else close)
            lo = min(close, op, lo if lo is not None and lo > 0 else close)
            is_final = 1 if trade_date < cutoff else 0
            prev = existing.get(trade_date)
            if prev is not None:
                same = (
                    abs(float(prev["open"]) - op) < 1e-9
                    and abs(float(prev["high"]) - hi) < 1e-9
                    and abs(float(prev["low"]) - lo) < 1e-9
                    and abs(float(prev["close"]) - close) < 1e-9
                    and int(prev["is_final"]) == is_final
                )
                if same:
                    continue
            cur.execute(
                """INSERT INTO kline_daily
                   (item_id, trade_date, open, high, low, close, is_final, fetched_at, source)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(item_id, trade_date, fetched_at) DO UPDATE SET
                     open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close,
                     is_final=excluded.is_final, source=excluded.source""",
                (iid, trade_date, op, hi, lo, close, is_final, ts, source),
            )
            existing[trade_date] = {
                "open": op,
                "high": hi,
                "low": lo,
                "close": close,
                "is_final": is_final,
            }
            inserted += 1
        cur.execute("COMMIT")
    except Exception:
        cur.execute("ROLLBACK")
        raise
    return inserted


def latest_daily_bars(
    conn: sqlite3.Connection,
    item_id: str,
    *,
    final_only: bool = True,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """按 trade_date 取每条 bar 的最新修订（可选仅终值）。"""
    rows = conn.execute(
        """WITH ranked AS (
             SELECT *, ROW_NUMBER() OVER (PARTITION BY trade_date ORDER BY fetched_at DESC) AS rn
             FROM kline_daily WHERE item_id=?
           )
           SELECT trade_date, open, high, low, close, is_final, fetched_at, source
           FROM ranked WHERE rn=1 AND (? = 0 OR is_final = 1)
           ORDER BY trade_date""",
        (item_id, 1 if final_only else 0),
    ).fetchall()
    out = [
        {
            "date": r["trade_date"],
            "open": r["open"],
            "high": r["high"],
            "low": r["low"],
            "close": r["close"],
            "is_final": bool(r["is_final"]),
            "fetched_at": r["fetched_at"],
            "source": r["source"],
        }
        for r in rows
    ]
    if limit is not None and len(out) > limit:
        out = out[-limit:]
    return out


def all_latest_daily_rows(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """一次性读取全部标的的日线最新修订（含未完成 bar），供 PIT 读模型叠加到旧数据集。"""
    rows = conn.execute(
        """WITH ranked AS (
             SELECT *, ROW_NUMBER() OVER (PARTITION BY item_id, trade_date ORDER BY fetched_at DESC) AS rn
             FROM kline_daily
           )
           SELECT item_id, trade_date, open, high, low, close, is_final, fetched_at
           FROM ranked WHERE rn=1 ORDER BY item_id, trade_date"""
    ).fetchall()
    return [
        {
            "item_id": r["item_id"],
            "date": r["trade_date"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "is_final": bool(r["is_final"]),
            "fetched_at": r["fetched_at"],
        }
        for r in rows
    ]


def insert_hourly_bars(
    conn: sqlite3.Connection,
    item_id: str,
    bars: Iterable[dict[str, Any]],
    *,
    fetched_at: str | None = None,
    source: str = "steamdt_openapi",
) -> int:
    """追加小时线（bar 不可变，重复 bar_ts 直接忽略）。"""
    ts = fetched_at or now_iso()
    iid = str(item_id)
    inserted = 0
    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    try:
        for bar in bars:
            close = _safe_float(bar.get("close"))
            if close is None or close <= 0:
                continue
            raw_ts = bar.get("ts")
            if raw_ts is None:
                raw_date = str(bar.get("date") or "")[:10]
                if not raw_date:
                    continue
                raw_ts = int(datetime.strptime(raw_date, "%Y-%m-%d").timestamp())
            try:
                bar_ts = int(raw_ts)
            except (TypeError, ValueError):
                continue
            if bar_ts > 10_000_000_000:
                bar_ts = bar_ts // 1000
            op = _safe_float(bar.get("open")) or close
            hi = max(close, op, _safe_float(bar.get("high")) or close)
            lo = min(close, op, _safe_float(bar.get("low")) or close)
            cur.execute(
                """INSERT OR IGNORE INTO kline_hourly
                   (item_id, bar_ts, bar_date, open, high, low, close, fetched_at, source)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (iid, bar_ts, str(bar.get("date") or "")[:10] or None, op, hi, lo, close, ts, source),
            )
            inserted += int(cur.rowcount or 0)
        cur.execute("COMMIT")
    except Exception:
        cur.execute("ROLLBACK")
        raise
    return inserted


# ==================== 跨平台报价（仅变化追加） ====================


def _norm_quote_row(row: dict[str, Any]) -> dict[str, Any] | None:
    platform = str(row.get("platform") or "").strip().upper()
    if not platform:
        return None
    return {
        "platform": platform,
        "sell_price": _safe_float(row.get("sell_price") if "sell_price" in row else row.get("sellPrice")),
        "sell_count": _safe_int(row.get("sell_count") if "sell_count" in row else row.get("sellCount")),
        "bidding_price": _safe_float(
            row.get("bidding_price") if "bidding_price" in row else row.get("biddingPrice")
        ),
        "bidding_count": _safe_int(
            row.get("bidding_count") if "bidding_count" in row else row.get("biddingCount")
        ),
        "provider_update_ts": _safe_int(
            row.get("provider_update_ts") if "provider_update_ts" in row else row.get("updateTime", row.get("update_time"))
        ),
    }


def record_quotes(
    conn: sqlite3.Connection,
    item_id: str,
    quotes: Iterable[dict[str, Any]],
    *,
    captured_at: str | None = None,
    endpoint: str = "price/single",
    tier: str = "C",
) -> int:
    """记录一次多平台报价快照：仅价格/数量变化时追加 quotes_pit，并更新 quotes_latest。

    返回实际写入 quotes_pit 的变化行数（未变化不写历史，避免存储爆炸）。
    """
    ts = captured_at or now_iso()
    iid = str(item_id)
    latest: dict[str, sqlite3.Row] = {}
    for row in conn.execute("SELECT * FROM quotes_latest WHERE item_id=?", (iid,)):
        latest[str(row["platform"])] = row

    changed = 0
    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    try:
        for raw in quotes:
            q = _norm_quote_row(raw)
            if q is None:
                continue
            platform = q["platform"]
            has_value = any(
                q[k] is not None for k in ("sell_price", "bidding_price", "sell_count", "bidding_count")
            )
            if not has_value:
                continue
            prev = latest.get(platform)

            def _diff(key: str) -> bool:
                if prev is None:
                    return True
                a, b = prev[key], q[key]
                if a is None or b is None:
                    return a is not b and not (a is None and b is None)
                if isinstance(a, float) or isinstance(b, float):
                    return abs(float(a) - float(b)) > 1e-9
                return int(a) != int(b)

            is_changed = prev is None or any(
                _diff(k) for k in ("sell_price", "sell_count", "bidding_price", "bidding_count")
            )
            if is_changed:
                cur.execute(
                    """INSERT INTO quotes_pit
                       (item_id, platform, captured_at, provider_update_ts, sell_price, sell_count,
                        bidding_price, bidding_count, endpoint)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(item_id, platform, captured_at) DO UPDATE SET
                         provider_update_ts=excluded.provider_update_ts,
                         sell_price=excluded.sell_price, sell_count=excluded.sell_count,
                         bidding_price=excluded.bidding_price, bidding_count=excluded.bidding_count,
                         endpoint=excluded.endpoint""",
                    (
                        iid,
                        platform,
                        ts,
                        q["provider_update_ts"],
                        q["sell_price"],
                        q["sell_count"],
                        q["bidding_price"],
                        q["bidding_count"],
                        endpoint,
                    ),
                )
                changed += 1
            cur.execute(
                """INSERT INTO quotes_latest
                   (item_id, platform, sell_price, sell_count, bidding_price, bidding_count,
                    provider_update_ts, captured_at, last_seen_at, endpoint, tier)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(item_id, platform) DO UPDATE SET
                     sell_price=excluded.sell_price, sell_count=excluded.sell_count,
                     bidding_price=excluded.bidding_price, bidding_count=excluded.bidding_count,
                     provider_update_ts=excluded.provider_update_ts,
                     captured_at=excluded.captured_at, last_seen_at=excluded.last_seen_at,
                     endpoint=excluded.endpoint, tier=excluded.tier""",
                (
                    iid,
                    platform,
                    q["sell_price"],
                    q["sell_count"],
                    q["bidding_price"],
                    q["bidding_count"],
                    q["provider_update_ts"],
                    ts,
                    ts,
                    endpoint,
                    tier,
                ),
            )
        cur.execute("COMMIT")
    except Exception:
        cur.execute("ROLLBACK")
        raise
    return changed


def latest_quotes(conn: sqlite3.Connection, item_ids: Iterable[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """按旧接口形状返回最新多平台报价（供读模型/套利引擎接入）。"""
    out: dict[str, list[dict[str, Any]]] = {}
    if item_ids is None:
        rows = conn.execute("SELECT * FROM quotes_latest").fetchall()
    else:
        ids = [str(i) for i in item_ids]
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        rows = conn.execute(f"SELECT * FROM quotes_latest WHERE item_id IN ({marks})", ids).fetchall()
    for r in rows:
        out.setdefault(str(r["item_id"]), []).append(
            {
                "platform": r["platform"],
                "sell_price": float(r["sell_price"] or 0.0),
                "sell_count": int(r["sell_count"] or 0),
                "bidding_price": float(r["bidding_price"] or 0.0),
                "bidding_count": int(r["bidding_count"] or 0),
                "update_time": int(r["provider_update_ts"] or 0),
                "captured_at": r["captured_at"],
                "tier": r["tier"],
            }
        )
    return out


def quotes_as_of(conn: sqlite3.Connection, item_id: str, as_of: str) -> dict[str, dict[str, Any]]:
    """PIT 查询：任意 as_of 时点每个平台最新的已知报价（含之后未变化的延续值）。"""
    rows = conn.execute(
        """WITH ranked AS (
             SELECT *, ROW_NUMBER() OVER (PARTITION BY platform ORDER BY captured_at DESC) AS rn
             FROM quotes_pit WHERE item_id=? AND captured_at <= ?
           )
           SELECT * FROM ranked WHERE rn=1""",
        (str(item_id), as_of),
    ).fetchall()
    return {str(r["platform"]): dict(r) for r in rows}


# ==================== 覆盖率与异常 ====================


def touch_coverage(
    conn: sqlite3.Connection,
    item_id: str,
    data_type: str,
    *,
    ok: bool,
    tier: str = "C",
    error: str | None = None,
    when: str | None = None,
) -> None:
    ts = when or now_iso()
    conn.execute(
        """INSERT INTO coverage (item_id, data_type, tier, last_success_at, last_error)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(item_id, data_type) DO UPDATE SET
             tier=excluded.tier,
             last_success_at=CASE WHEN excluded.last_error IS NULL THEN excluded.last_success_at
                                  ELSE COALESCE(coverage.last_success_at, excluded.last_success_at) END,
             last_error=excluded.last_error""",
        (str(item_id), data_type, tier, ts if ok else None, None if ok else (error or "error")[:300]),
    )


def status(conn: sqlite3.Connection) -> dict[str, Any]:
    """采集库总览：各表覆盖量、最新日期与预算使用情况。"""
    def _one(sql: str, params: tuple[Any, ...] = ()) -> Any:
        row = conn.execute(sql, params).fetchone()
        return row[0] if row is not None else None

    today = date.today().isoformat()
    return {
        "catalog_items": int(_one("SELECT COUNT(*) FROM items") or 0),
        "catalog_active": int(_one("SELECT COUNT(*) FROM items WHERE status='active'") or 0),
        "catalog_delisted": int(_one("SELECT COUNT(*) FROM items WHERE status='delisted'") or 0),
        "catalog_snapshot_dates": int(_one("SELECT COUNT(DISTINCT snapshot_date) FROM catalog_snapshot") or 0),
        "daily_items": int(_one("SELECT COUNT(DISTINCT item_id) FROM kline_daily") or 0),
        "daily_rows": int(_one("SELECT COUNT(*) FROM kline_daily") or 0),
        "daily_latest_date": _one("SELECT MAX(trade_date) FROM kline_daily"),
        "hourly_items": int(_one("SELECT COUNT(DISTINCT item_id) FROM kline_hourly") or 0),
        "hourly_bars": int(_one("SELECT COUNT(*) FROM kline_hourly") or 0),
        "quote_items": int(_one("SELECT COUNT(DISTINCT item_id) FROM quotes_latest") or 0),
        "quote_rows": int(_one("SELECT COUNT(*) FROM quotes_latest") or 0),
        "quote_pit_rows": int(_one("SELECT COUNT(*) FROM quotes_pit") or 0),
        "quote_latest_captured_at": _one("SELECT MAX(captured_at) FROM quotes_latest"),
        "budget_today": [
            dict(r)
            for r in conn.execute(
                """SELECT endpoint, window_kind, window_start, used FROM api_budget
                   WHERE window_start LIKE ? ORDER BY endpoint, window_kind""",
                (f"{today}%",),
            ).fetchall()
        ],
    }


# ==================== 旧缓存迁移 ====================


def _slug_of(item_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", item_id).strip("_")[:64] or "item"


def _mtime_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def migrate_legacy_caches(conn: sqlite3.Connection, *, data_dir: Path | str = DATA_DIR) -> dict[str, int]:
    """把现有 JSON/JSONL 缓存迁入 PIT 表（幂等：重复运行不会产生重复行）。"""
    base_dir = Path(data_dir)
    today = date.today().isoformat()
    counts = {
        "catalog": 0,
        "daily_items": 0,
        "daily_rows": 0,
        "hourly_items": 0,
        "hourly_rows": 0,
        "quote_items": 0,
        "quote_rows": 0,
    }

    # 1) 目录
    base_path = base_dir / "steamdt_base_items.json"
    slug_map: dict[str, str] = {}
    if base_path.exists():
        try:
            payload = json.loads(base_path.read_text(encoding="utf-8"))
            items = payload.get("items") if isinstance(payload, dict) else payload
            items = items if isinstance(items, list) else []
            for row in items:
                name = str(row.get("market_hash_name") or row.get("item_id") or "").strip()
                if name:
                    slug_map[_slug_of(name)] = name
            counts["catalog"] = record_catalog(
                conn,
                items,
                snapshot_date=date.fromtimestamp(base_path.stat().st_mtime).isoformat(),
                fetched_at=_mtime_iso(base_path),
                source="legacy_cache",
            )
        except (OSError, json.JSONDecodeError):
            pass

    # 2) 日线（仅 type=2、platform=ALL 的缓存）
    kline_dir = base_dir / "steamdt_kline"
    if kline_dir.exists():
        for file_path in sorted(kline_dir.glob("*.json")):
            parts = file_path.stem.split("_")
            if len(parts) < 4 or parts[-3] != "2":
                continue
            slug = "_".join(parts[:-3])
            item_id = slug_map.get(slug)
            if not item_id:
                continue
            try:
                payload = json.loads(file_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            rows = payload.get("kline") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                continue
            fetched_at = str(payload.get("fetched_at") or _mtime_iso(file_path)) if isinstance(payload, dict) else _mtime_iso(file_path)
            written = insert_daily_bars(
                conn,
                item_id,
                rows,
                fetched_at=fetched_at,
                final_before_date=today,
                source="legacy_steamdt_kline",
            )
            counts["daily_items"] += 1
            counts["daily_rows"] += written

    # 3) 小时线
    hourly_dir = base_dir / "steamdt_hourly"
    if hourly_dir.exists():
        for file_path in sorted(hourly_dir.glob("*.json")):
            parts = file_path.stem.split("_")
            if len(parts) < 4 or parts[-3] != "1h":
                continue
            slug = "_".join(parts[:-3])
            item_id = slug_map.get(slug)
            if not item_id:
                continue
            try:
                payload = json.loads(file_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            bars = payload.get("bars") if isinstance(payload, dict) else payload
            if not isinstance(bars, list):
                continue
            fetched_at = str(payload.get("fetched_at") or _mtime_iso(file_path)) if isinstance(payload, dict) else _mtime_iso(file_path)
            written = insert_hourly_bars(
                conn, item_id, bars, fetched_at=fetched_at, source="legacy_steamdt_hourly"
            )
            counts["hourly_items"] += 1
            counts["hourly_rows"] += written

    # 4) 多平台报价缓存
    quotes_path = base_dir / "steamdt_platform_quotes.json"
    if quotes_path.exists():
        try:
            payload = json.loads(quotes_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict):
            captured_at = _mtime_iso(quotes_path)
            for item_id, rows in payload.items():
                if not isinstance(rows, list) or not rows:
                    continue
                written = record_quotes(
                    conn,
                    str(item_id),
                    rows,
                    captured_at=captured_at,
                    endpoint="legacy_cache",
                    tier="legacy",
                )
                counts["quote_items"] += 1
                counts["quote_rows"] += written

    return counts


def sync_daily_bars_from_cache(
    conn: sqlite3.Connection | None = None,
    *,
    data_dir: Path | None = None,
    final_before_date: str | None = None,
    source: str = "steamdt_kline_sync",
) -> dict[str, int]:
    """将 ``data/steamdt_kline/*_2_ALL_*.json`` 增量同步写入 ``kline_daily``（只追加变化行，幂等）。"""
    base_dir = data_dir if data_dir is not None else DATA_DIR
    kline_dir = base_dir / "steamdt_kline"
    if not kline_dir.exists():
        return {"items": 0, "rows_inserted": 0}

    own_conn = conn is None
    if own_conn:
        conn = connect(market_db_path())
    assert conn is not None

    slug_map: dict[str, str] = {}
    base_path = base_dir / "steamdt_base_items.json"
    if base_path.exists():
        try:
            items = json.loads(base_path.read_text(encoding="utf-8"))
            if isinstance(items, dict):
                items = items.get("items") or items.get("data") or []
            for row in items:
                if not isinstance(row, dict):
                    continue
                name = str(row.get("market_hash_name") or row.get("item_id") or "").strip()
                if name:
                    slug_map[_slug_of(name)] = name
        except (OSError, json.JSONDecodeError):
            pass

    cutoff = final_before_date or date.today().isoformat()
    synced_items = 0
    rows_inserted = 0
    try:
        for file_path in sorted(kline_dir.glob("*_2_ALL_*.json")):
            parts = file_path.stem.split("_")
            if len(parts) < 4 or parts[-3] != "2":
                continue
            try:
                payload = json.loads(file_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                item_id = str(payload.get("market_hash_name") or payload.get("item_id") or "").strip()
                rows = payload.get("kline")
                fetched_at = str(payload.get("fetched_at") or _mtime_iso(file_path))
            else:
                item_id = ""
                rows = payload
                fetched_at = _mtime_iso(file_path)
            if not item_id:
                slug = "_".join(parts[:-3])
                item_id = slug_map.get(slug, "")
            if not item_id or not isinstance(rows, list) or not rows:
                continue
            rows_inserted += insert_daily_bars(
                conn,
                item_id,
                rows,
                fetched_at=fetched_at,
                final_before_date=cutoff,
                source=source,
            )
            synced_items += 1
    finally:
        if own_conn:
            conn.close()
    return {"items": synced_items, "rows_inserted": rows_inserted}
