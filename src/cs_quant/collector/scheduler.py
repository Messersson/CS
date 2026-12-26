"""分层采集调度器：A 核心 / B 活跃 / C 全量，带游标轮转与预算约束。

调度策略（与 `docs/全量实时数据采集方案_2026-12-26.md` 推荐档一致）：
  - 目录：每个 SteamDT 交易日（UTC+8）拉取 1 次（官方限额 1 次/日）；
  - A 层（≤200）：单标的报价（60 次/分限额内按 70% 计），游标轮转，约 5 分钟扫一轮；
  - B 层（≤1000）+ C 层（其余）：批量报价（1 次/分），每次 100 个，游标轮转；
  - 日线：只补「缺少昨日终值 bar」的 active 标的，按 A→B→C 优先级排队，
    每轮受 `daily_per_cycle` 与 K 线令牌桶约束（首次全量回填可把该值调大）。

``run_cycle`` 只执行一轮（适合 cron/测试）；``serve`` 内部循环调用并 sleep。
本模块不自动随 API 服务启动，需显式 `python -m cs_quant.collector serve`。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from . import runner, sources
from .budget import ApiBudget

STEAMDT_TZ = timezone(timedelta(hours=8))


@dataclass
class TierConfig:
    tier_a_limit: int = 200
    tier_b_limit: int = 1000
    a_quotes_per_cycle: int = 20
    batch_size: int = 100
    daily_per_cycle: int = 20


def _utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)


def _steamdt_date(moment: datetime) -> str:
    return moment.astimezone(STEAMDT_TZ).date().isoformat()


def _get_state(conn, key: str, default: str = "") -> str:
    row = conn.execute("SELECT value FROM collector_state WHERE key=?", (key,)).fetchone()
    return str(row[0]) if row and row[0] is not None else default


def _set_state(conn, key: str, value: str) -> None:
    conn.execute(
        """INSERT INTO collector_state (key, value, updated_at) VALUES (?, ?, ?)
           ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
        (key, value, datetime.now(timezone.utc).isoformat()),
    )


def assign_tiers(
    conn,
    *,
    hot_items: Iterable[str] | None = None,
    config: TierConfig | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """重建 A/B/C 分层：人工热名单优先，其次报价活跃度、日线覆盖深度。"""
    cfg = config or TierConfig()
    moment = _utc(now)
    ts = moment.isoformat()
    hot = [str(i) for i in (hot_items or []) if str(i).strip()]
    hot_set = set(hot)

    activity: dict[str, tuple[float, str]] = {}
    for r in conn.execute(
        """SELECT item_id, SUM(COALESCE(sell_count,0)+COALESCE(bidding_count,0)) AS act,
                  MAX(COALESCE(captured_at,'')) AS last_at
           FROM quotes_latest GROUP BY item_id"""
    ).fetchall():
        activity[str(r["item_id"])] = (float(r["act"] or 0.0), str(r["last_at"] or ""))

    kline_counts = {
        str(r[0]): int(r[1])
        for r in conn.execute(
            "SELECT item_id, COUNT(DISTINCT trade_date) FROM kline_daily GROUP BY item_id"
        ).fetchall()
    }
    active_items = [str(r[0]) for r in conn.execute("SELECT item_id FROM items WHERE status='active'").fetchall()]
    universe = list(dict.fromkeys(hot + active_items + list(activity) + list(kline_counts)))

    def _score(iid: str) -> tuple[int, float, int, str]:
        act, last_at = activity.get(iid, (0.0, ""))
        return (1 if iid in hot_set else 0, act, kline_counts.get(iid, 0), last_at)

    ranked = sorted(universe, key=lambda iid: (_score(iid), iid), reverse=True)
    a_cut = max(0, int(cfg.tier_a_limit))
    b_cut = a_cut + max(0, int(cfg.tier_b_limit))
    tiers: list[tuple[str, str, float, str, str]] = []
    for idx, iid in enumerate(ranked):
        tier = "A" if idx < a_cut else ("B" if idx < b_cut else "C")
        act, _ = activity.get(iid, (0.0, ""))
        reason = "hot" if iid in hot_set else ("quotes_activity" if iid in activity else "catalog")
        tiers.append((iid, tier, act, reason, ts))

    cur = conn.cursor()
    cur.execute("BEGIN IMMEDIATE")
    try:
        cur.execute("DELETE FROM instrument_tiers")
        cur.executemany(
            "INSERT INTO instrument_tiers (item_id, tier, score, reason, updated_at) VALUES (?, ?, ?, ?, ?)",
            tiers,
        )
        cur.execute("COMMIT")
    except Exception:
        cur.execute("ROLLBACK")
        raise

    counts = {"A": 0, "B": 0, "C": 0}
    for _, tier, *_ in tiers:
        counts[tier] += 1
    return {"counts": counts, "updated_at": ts, "hot": len(hot_set)}


def tier_items(conn, tier: str) -> list[str]:
    return [
        str(r[0])
        for r in conn.execute(
            "SELECT item_id FROM instrument_tiers WHERE tier=? ORDER BY score DESC, item_id",
            (str(tier).upper(),),
        ).fetchall()
    ]


def tier_summary(conn) -> dict[str, int]:
    rows = conn.execute("SELECT tier, COUNT(*) FROM instrument_tiers GROUP BY tier").fetchall()
    out = {"A": 0, "B": 0, "C": 0}
    for r in rows:
        out[str(r[0])] = int(r[1])
    return out


def _daily_targets(conn, *, limit: int, now: datetime) -> list[str]:
    """选出缺少「昨日终值 bar」的 active 标的，按 A→B→C 优先级排序。"""
    target_date = (datetime.fromisoformat(_steamdt_date(now)) - timedelta(days=1)).date().isoformat()
    rows = conn.execute(
        """SELECT i.item_id
           FROM items i
           LEFT JOIN (
             SELECT item_id, MAX(trade_date) AS md FROM kline_daily WHERE is_final=1 GROUP BY item_id
           ) k ON k.item_id = i.item_id
           LEFT JOIN instrument_tiers t ON t.item_id = i.item_id
           WHERE i.status='active' AND (k.md IS NULL OR k.md < ?)
           ORDER BY CASE COALESCE(t.tier,'C') WHEN 'A' THEN 0 WHEN 'B' THEN 1 ELSE 2 END,
                    COALESCE(t.score, 0) DESC, i.item_id
           LIMIT ?""",
        (target_date, max(0, int(limit))),
    ).fetchall()
    return [str(r[0]) for r in rows]


def run_cycle(
    conn,
    *,
    budget: ApiBudget,
    config: TierConfig | None = None,
    now: datetime | None = None,
    include_catalog: bool = True,
    include_daily: bool = True,
    include_quotes: bool = True,
    hot_items: Iterable[str] | None = None,
    fetch_catalog: Callable[[], list[dict[str, Any]]] = sources.fetch_catalog,
    fetch_daily: Callable[[str], list[dict[str, Any]]] = sources.fetch_daily_kline,
    fetch_quotes_single: Callable[[str], list[dict[str, Any]]] = sources.fetch_quotes_single,
    fetch_quotes_batch: Callable[[list[str]], dict[str, list[dict[str, Any]]]] = sources.fetch_quotes_batch,
) -> dict[str, Any]:
    """执行一轮分层采集：目录（按日）→ A 层单标的报价 → B/C 批量报价 → 日线补缺。"""
    cfg = config or TierConfig()
    moment = _utc(now)
    report: dict[str, Any] = {"as_of": moment.isoformat()}

    # 1) 目录：每个 SteamDT 交易日一次（先拉目录，分层才能看到最新标的池）
    if include_catalog:
        today = _steamdt_date(moment)
        last_snap = conn.execute("SELECT MAX(snapshot_date) FROM catalog_snapshot").fetchone()[0]
        if last_snap != today:
            report["catalog"] = runner.collect_catalog(
                conn, budget=budget, source=fetch_catalog, now=moment
            )
        else:
            report["catalog"] = {"task": "catalog", "status": "skipped_fresh", "snapshot_date": last_snap}

    if int(conn.execute("SELECT COUNT(*) FROM instrument_tiers").fetchone()[0]) == 0:
        report["tiers_assigned"] = assign_tiers(conn, hot_items=hot_items, config=cfg, now=moment)
    report["tier_summary"] = tier_summary(conn)

    # 2) A 层单标的报价（游标轮转）
    if include_quotes:
        a_items = tier_items(conn, "A")
        if a_items:
            cursor = int(_get_state(conn, "quotes_a_cursor", "0") or 0) % len(a_items)
            take = max(1, int(cfg.a_quotes_per_cycle))
            chunk = [a_items[(cursor + i) % len(a_items)] for i in range(min(take, len(a_items)))]
            res = runner.collect_quotes(
                conn,
                budget=budget,
                items=chunk,
                mode="single",
                tier="A",
                now=moment,
                fetch_single=fetch_quotes_single,
                fetch_batch=fetch_quotes_batch,
            )
            advanced = len(chunk) if res.get("status") == "ok" else int(res.get("items_ok") or 0)
            if advanced:
                _set_state(conn, "quotes_a_cursor", str((cursor + advanced) % len(a_items)))
            report["quotes_a"] = res

        # 3) B 层优先、C 层其次的批量报价（游标轮转；受 1 次/分 + 日预算约束）
        b_items = tier_items(conn, "B")
        c_items = tier_items(conn, "C")
        pool = b_items + c_items
        if pool:
            b_set = set(b_items)
            cursor = int(_get_state(conn, "quotes_batch_cursor", "0") or 0) % len(pool)
            size = max(1, min(100, int(cfg.batch_size)))
            chunk = [pool[(cursor + i) % len(pool)] for i in range(min(size, len(pool)))]
            tier = "B" if any(i in b_set for i in chunk) else "C"
            res = runner.collect_quotes(
                conn,
                budget=budget,
                items=chunk,
                mode="batch",
                tier=tier,
                batch_size=len(chunk),
                now=moment,
                fetch_single=fetch_quotes_single,
                fetch_batch=fetch_quotes_batch,
            )
            if res.get("status") == "ok":
                _set_state(conn, "quotes_batch_cursor", str((cursor + len(chunk)) % len(pool)))
            report["quotes_batch"] = res

    # 4) 日线补缺（按 A→B→C 优先级，每轮限量）
    if include_daily:
        targets = _daily_targets(conn, limit=cfg.daily_per_cycle, now=moment)
        if targets:
            report["daily"] = runner.collect_daily(
                conn,
                budget=budget,
                items=targets,
                limit=len(targets),
                tier="C",
                now=moment,
                source=fetch_daily,
            )
        else:
            report["daily"] = {"task": "daily", "status": "up_to_date", "attempted": 0, "items_ok": 0}

    return report


def acquire_process_lock(path: "str | os.PathLike[str]") -> Any:
    """跨平台非阻塞独占锁（Windows: msvcrt.locking；POSIX: fcntl.flock）。

    用于确保同一数据库只有一个 ``serve`` 采集进程，避免两个进程各自按预算表计数、
    合计超发官方接口限额。已有进程持锁时抛 ``RuntimeError``。
    """
    import os

    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    try:
        fh.seek(0)
        if fh.read(1) == b"":
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise RuntimeError(
            f"已有采集进程持有锁 {lock_path}；请先停止旧进程，或改用不同 --db"
        ) from exc
    try:
        fh.seek(0, os.SEEK_END)
        fh.write(f"\npid={os.getpid()} at={datetime.now(timezone.utc).isoformat()}\n".encode("utf-8"))
        fh.flush()
    except OSError:
        pass
    return fh


def release_process_lock(handle: Any) -> None:
    """释放 ``acquire_process_lock`` 返回的句柄（进程退出时由操作系统兜底释放）。"""
    import os

    if handle is None:
        return
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        try:
            handle.close()
        except OSError:
            pass


def serve(
    conn,
    *,
    budget: ApiBudget,
    config: TierConfig | None = None,
    interval_seconds: float = 30.0,
    max_cycles: int | None = None,
    hot_items_fn: Callable[[], list[str]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    stop_event: Any = None,
    lock_path: "str | os.PathLike[str] | None" = None,
) -> list[dict[str, Any]]:
    """常驻循环：每 `interval_seconds` 执行一轮 run_cycle；可被 stop_event 中断。

    传入 ``lock_path`` 时先获取独占进程锁，退出时释放；拿不到锁直接抛 RuntimeError，
    不会静默并发运行。
    """
    from pathlib import Path

    lock_handle = acquire_process_lock(lock_path) if lock_path else None
    reports: list[dict[str, Any]] = []
    cycle = 0
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            hot = hot_items_fn() if hot_items_fn else None
            try:
                report = run_cycle(conn, budget=budget, config=config, hot_items=hot)
            except Exception as exc:  # 单轮异常不终止常驻进程
                report = {"status": "error", "error": str(exc)[:300]}
            reports.append(report)
            cycle += 1
            if max_cycles is not None and cycle >= max_cycles:
                break
            sleep_fn(max(0.1, float(interval_seconds)))
    finally:
        release_process_lock(lock_handle)
    return reports
