"""采集器命令行入口：``python -m cs_quant.collector <command>``。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..config import DATA_DIR
from . import runner, scheduler
from .budget import ApiBudget
from .store import DEFAULT_DB_PATH, connect, migrate_legacy_caches, status


def _print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _items_arg(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def _hot_items(extra: list[str] | None = None) -> list[str]:
    """热名单 = 命令行显式标的 + AI 托管在仓/挂单 + 真实账户持仓/待处理指令。"""
    seen: list[str] = []

    def _add(iid: Any) -> None:
        text = str(iid or "").strip()
        if text and text not in seen:
            seen.append(text)

    for iid in extra or []:
        _add(iid)
    try:
        acc = json.loads((DATA_DIR / "ai_autopilot_account.json").read_text(encoding="utf-8"))
        for lot in acc.get("open_lots") or []:
            _add(lot.get("item_id"))
        for order in acc.get("pending_buys") or []:
            _add(order.get("item_id"))
        for order in acc.get("pending_sells") or []:
            _add(order.get("item_id"))
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    try:
        desk = json.loads((DATA_DIR / "real_accounts.json").read_text(encoding="utf-8"))
        for lot in desk.get("holdings") or []:
            _add(lot.get("item_id"))
        for ticket in desk.get("tickets") or []:
            if ticket.get("status") == "PENDING":
                _add(ticket.get("item_id"))
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return seen


def _add_scheduler_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--hot", default="", help="逗号分隔的热名单（会与托管/真实账户持仓合并）")
    p.add_argument("--tier-a", type=int, default=scheduler.TierConfig.tier_a_limit)
    p.add_argument("--tier-b", type=int, default=scheduler.TierConfig.tier_b_limit)
    p.add_argument("--a-quotes", type=int, default=scheduler.TierConfig.a_quotes_per_cycle)
    p.add_argument("--daily-limit", type=int, default=scheduler.TierConfig.daily_per_cycle)
    p.add_argument("--batch-size", type=int, default=scheduler.TierConfig.batch_size)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cs_quant.collector", description="SteamDT 全量采集（第一版）")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite PIT 数据库路径")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="初始化数据库（建表）")
    p_migrate = sub.add_parser("migrate", help="把现有 JSON 缓存迁入 PIT 表（幂等）")
    p_migrate.add_argument("--data-dir", default=str(DATA_DIR))
    sub.add_parser("status", help="查看覆盖率与预算使用")

    p_cat = sub.add_parser("collect-catalog", help="拉取基础目录（官方限额 1 次/日）")
    p_cat.set_defaults(group="catalog")

    p_daily = sub.add_parser("collect-daily", help="拉取日线（默认按库内 active 标的顺序）")
    p_daily.add_argument("--limit", type=int, default=50)
    p_daily.add_argument("--items", default="")
    p_daily.add_argument("--tier", default="C")

    p_hourly = sub.add_parser("collect-hourly", help="拉取小时线（只建议核心/活跃池）")
    p_hourly.add_argument("--limit", type=int, default=20)
    p_hourly.add_argument("--items", default="")
    p_hourly.add_argument("--tier", default="B")

    p_quotes = sub.add_parser("collect-quotes", help="拉取多平台报价")
    p_quotes.add_argument("--items", required=True, help="逗号分隔的标的名称")
    p_quotes.add_argument("--mode", choices=["batch", "single"], default="batch")
    p_quotes.add_argument("--tier", default="C")

    p_tiers = sub.add_parser("assign-tiers", help="重建 A/B/C 分层（热名单 + 报价活跃度 + 日线覆盖）")
    p_tiers.add_argument("--hot", default="")
    p_tiers.add_argument("--tier-a", type=int, default=scheduler.TierConfig.tier_a_limit)
    p_tiers.add_argument("--tier-b", type=int, default=scheduler.TierConfig.tier_b_limit)

    p_run = sub.add_parser("run-once", help="执行一轮分层采集（适合 cron / 手动）")
    _add_scheduler_args(p_run)
    p_run.add_argument("--skip-catalog", action="store_true")
    p_run.add_argument("--skip-daily", action="store_true")
    p_run.add_argument("--skip-quotes", action="store_true")

    p_serve = sub.add_parser("serve", help="常驻循环采集（独立进程；先在终端手动运行）")
    _add_scheduler_args(p_serve)
    p_serve.add_argument("--interval", type=float, default=30.0)
    p_serve.add_argument("--max-cycles", type=int, default=0)
    p_serve.add_argument("--no-lock", action="store_true", help="禁用进程锁（仅调试用；可能并发超发限额）")

    args = parser.parse_args(argv)
    conn = connect(Path(args.db))

    if args.command == "init":
        _print({"status": "ok", "db": str(args.db)})
        return 0
    if args.command == "migrate":
        counts = migrate_legacy_caches(conn, data_dir=args.data_dir)
        _print({"status": "ok", "migrated": counts})
        return 0
    if args.command == "status":
        _print(status(conn))
        return 0

    budget = ApiBudget(conn)
    if args.command == "assign-tiers":
        res = scheduler.assign_tiers(
            conn,
            hot_items=_hot_items(_items_arg(args.hot)),
            config=scheduler.TierConfig(tier_a_limit=args.tier_a, tier_b_limit=args.tier_b),
        )
        _print(res)
        return 0
    if args.command in {"run-once", "serve"}:
        cfg = scheduler.TierConfig(
            tier_a_limit=args.tier_a,
            tier_b_limit=args.tier_b,
            a_quotes_per_cycle=args.a_quotes,
            daily_per_cycle=args.daily_limit,
            batch_size=args.batch_size,
        )
        hot = _hot_items(_items_arg(args.hot))
        if args.command == "run-once":
            report = scheduler.run_cycle(
                conn,
                budget=budget,
                config=cfg,
                include_catalog=not args.skip_catalog,
                include_daily=not args.skip_daily,
                include_quotes=not args.skip_quotes,
                hot_items=hot,
            )
            _print(report)
            return 0
        lock_path = None if args.no_lock else Path(args.db).with_name(Path(args.db).name + ".serve.lock")
        try:
            reports = scheduler.serve(
                conn,
                budget=budget,
                config=cfg,
                interval_seconds=args.interval,
                max_cycles=(args.max_cycles or None),
                hot_items_fn=lambda: _hot_items(_items_arg(args.hot)),
                lock_path=lock_path,
            )
        except RuntimeError as exc:
            _print({"status": "error", "error": str(exc)})
            return 1
        _print({"cycles": len(reports), "last": reports[-1] if reports else None})
        return 0

    if args.command == "collect-catalog":
        result = runner.collect_catalog(conn, budget=budget)
    elif args.command == "collect-daily":
        result = runner.collect_daily(
            conn, budget=budget, items=_items_arg(args.items), limit=args.limit, tier=args.tier
        )
    elif args.command == "collect-hourly":
        result = runner.collect_hourly(
            conn, budget=budget, items=_items_arg(args.items), limit=args.limit, tier=args.tier
        )
    elif args.command == "collect-quotes":
        result = runner.collect_quotes(
            conn, budget=budget, items=_items_arg(args.items) or [], mode=args.mode, tier=args.tier
        )
    else:  # pragma: no cover
        parser.error("unknown command")
        return 2
    _print(result)
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
