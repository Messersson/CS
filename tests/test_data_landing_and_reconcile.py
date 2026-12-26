from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from cs_quant.collector.budget import ApiBudget
from cs_quant.collector.scheduler import TierConfig, assign_tiers, run_cycle, tier_items, tier_summary
from cs_quant.collector.store import connect, record_catalog, record_quotes
from cs_quant.data import MarketRecord
from cs_quant.execution_reconcile import (
    parse_broker_fills_csv,
    reconcile_csv_template,
    reconcile_real_account,
)


def _quote_row(price: float = 100.0) -> dict:
    return {
        "platform": "BUFF",
        "sell_price": price,
        "sell_count": 3,
        "bidding_price": price - 5,
        "bidding_count": 2,
        "update_time": 1800000000,
    }


def test_assign_tiers_prioritizes_hot_then_activity(tmp_path: Path) -> None:
    conn = connect(tmp_path / "market.sqlite3")
    now = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    items = [{"item_id": f"Item_{c}", "market_hash_name": f"Item_{c}", "platforms": []} for c in "ABCDE"]
    record_catalog(conn, items, snapshot_date="2026-12-25", fetched_at=now.isoformat())
    record_quotes(conn, "Item_C", [_quote_row()], captured_at="2026-12-26T09:00:00+00:00", tier="C")
    record_quotes(conn, "Item_D", [_quote_row(120.0)], captured_at="2026-12-26T09:00:00+00:00", tier="C")

    res = assign_tiers(conn, hot_items=["Item_E"], config=TierConfig(tier_a_limit=1, tier_b_limit=2), now=now)
    assert res["counts"] == {"A": 1, "B": 2, "C": 2}
    assert tier_items(conn, "A") == ["Item_E"]  # 热名单优先
    b_items = tier_items(conn, "B")
    assert len(b_items) == 2 and b_items[0] in {"Item_C", "Item_D"}
    assert tier_summary(conn) == {"A": 1, "B": 2, "C": 2}


def test_scheduler_run_cycle_respects_budget_and_rotates_cursor(tmp_path: Path) -> None:
    conn = connect(tmp_path / "market.sqlite3")
    budget = ApiBudget(conn)
    now = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    items = [
        {"item_id": f"Item_{c}", "market_hash_name": f"Item_{c}", "platforms": [{"platform": "BUFF"}]}
        for c in "ABCDE"
    ]

    def fake_daily(iid: str) -> list[dict]:
        return [{"date": "2026-12-25", "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5}]

    cfg = TierConfig(tier_a_limit=1, tier_b_limit=2, a_quotes_per_cycle=1, batch_size=2, daily_per_cycle=2)
    r1 = run_cycle(
        conn,
        budget=budget,
        config=cfg,
        now=now,
        hot_items=["Item_E"],
        fetch_catalog=lambda: items,
        fetch_daily=fake_daily,
        fetch_quotes_single=lambda iid: [_quote_row()],
        fetch_quotes_batch=lambda names: {n: [_quote_row()] for n in names},
    )
    assert r1["catalog"]["status"] == "ok" and r1["catalog"]["items"] == 5
    assert r1["quotes_a"]["status"] == "ok" and r1["quotes_a"]["items_ok"] == 1
    assert r1["quotes_batch"]["status"] == "ok" and r1["quotes_batch"]["items_ok"] == 2
    assert r1["daily"]["status"] == "ok" and r1["daily"]["items_ok"] == 2
    assert conn.execute("SELECT COUNT(*) FROM quotes_latest").fetchone()[0] == 3  # 1 个 A + 2 个批量
    # A 层游标轮转：第二根 A 标的只取了 Item_E 这一只，因此 A 层仅 1 只；先验证游标停留在 0%1=0
    assert conn.execute("SELECT COUNT(*) FROM instrument_tiers").fetchone()[0] == 5

    # 同一分钟第二轮：batch 1 次/分被预算拒绝；single 仍可再取；日线继续补剩余 3 只中的 2 只
    r2 = run_cycle(
        conn,
        budget=budget,
        config=cfg,
        now=now,
        hot_items=["Item_E"],
        fetch_catalog=lambda: items,
        fetch_daily=fake_daily,
        fetch_quotes_single=lambda iid: [_quote_row()],
        fetch_quotes_batch=lambda names: {n: [_quote_row()] for n in names},
    )
    assert r2["catalog"]["status"] == "skipped_fresh"
    assert r2["quotes_batch"]["status"] == "partial"
    assert r2["quotes_batch"]["stopped_reason"] == "per_minute_limit"
    assert r2["daily"]["items_ok"] == 2
    # 日线终值：12-25 bar 相对 12-26 为终值
    final_rows = conn.execute("SELECT COUNT(*) FROM kline_daily WHERE is_final=1").fetchone()[0]
    assert final_rows == 4

    # 下一分钟 batch 放行，且游标继续轮转
    r3 = run_cycle(
        conn,
        budget=budget,
        config=cfg,
        now=now + timedelta(minutes=1),
        hot_items=["Item_E"],
        fetch_catalog=lambda: items,
        fetch_daily=fake_daily,
        fetch_quotes_single=lambda iid: [_quote_row()],
        fetch_quotes_batch=lambda names: {n: [_quote_row()] for n in names},
    )
    assert r3["quotes_batch"]["status"] == "ok"
    assert r3["daily"]["items_ok"] == 1  # 最后 1 只补齐


def test_platform_compare_reads_pit_quotes_first(tmp_path: Path, monkeypatch) -> None:
    import cs_quant.platform_compare as pc

    db_path = tmp_path / "market.sqlite3"
    conn = connect(db_path)
    record_quotes(
        conn,
        "PIT | Test Item",
        [_quote_row(111.0)],
        captured_at="2026-12-26T10:00:00+00:00",
        endpoint="price/single",
        tier="A",
    )
    monkeypatch.setenv("CS_QUANT_MARKET_DB", str(db_path))
    monkeypatch.setattr(pc, "_QUOTE_CACHE", {})
    monkeypatch.setattr(pc, "_DISK_LOADED", True)

    got = pc.get_cached_platform_quotes(["PIT | Test Item"])
    assert got["PIT | Test Item"][0]["sell_price"] == 111.0
    assert got["PIT | Test Item"][0]["tier"] == "A"

    # 更新 PIT 报价（文件 mtime/size 变化）→ 读取缓存应失效并返回新值
    record_quotes(
        conn,
        "PIT | Test Item",
        [_quote_row(123.0)],
        captured_at="2026-12-26T10:05:00+00:00",
        endpoint="price/single",
        tier="A",
    )
    got2 = pc.get_cached_platform_quotes(["PIT | Test Item"])
    assert got2["PIT | Test Item"][0]["sell_price"] == 123.0
    # 不在 PIT 也不在 JSON 缓存 → 空
    assert pc.get_cached_platform_quotes(["Unknown | Item"]) == {}


def test_real_data_overlays_pit_daily(tmp_path: Path, monkeypatch) -> None:
    from cs_quant.real_data import _load_pit_daily_records, load_real_kline_dataset

    db_path = tmp_path / "market.sqlite3"
    conn = connect(db_path)
    item_id = "PIT | New Skin (Field-Tested)"
    from cs_quant.collector.store import insert_daily_bars

    insert_daily_bars(
        conn,
        item_id,
        [
            {"date": "2026-12-24", "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.5},
            {"date": "2026-12-25", "open": 10.5, "high": 12.0, "low": 10.2, "close": 11.8},
        ],
        fetched_at="2026-12-26T01:00:00+00:00",
        final_before_date="2026-12-26",
    )
    monkeypatch.setenv("CS_QUANT_MARKET_DB", str(db_path))
    pit = _load_pit_daily_records()
    assert item_id in pit and len(pit[item_id]) == 2 and pit[item_id][-1].price == 11.8

    empty_dir = tmp_path / "empty_kline"
    empty_dir.mkdir()
    grouped, summaries = load_real_kline_dataset(
        kline_dir=empty_dir,
        hourly_dir=tmp_path / "empty_hourly",
        snapshot_file=tmp_path / "empty_snapshots.jsonl",
    )
    assert item_id in grouped
    assert [r.price for r in grouped[item_id]] == [10.5, 11.8]
    assert grouped[item_id][0].source == "market_sqlite_pit"
    s = next(x for x in summaries if x.item_id == item_id)
    assert s.rows == 2 and s.file_name == "market.sqlite3"
    assert s.last_date == "2026-12-25" and s.last_close == 11.8


def _account_fixture() -> dict:
    return {
        "fills": [
            {
                "date": "2026-12-20", "action": "BUY", "platform": "BUFF",
                "item_id": "AK-47 | Redline (Field-Tested)", "qty": 2, "price": 100.0, "fee": 0.0, "note": "x",
            },
            {
                "date": "2026-12-21", "action": "BUY", "platform": "C5",
                "item_id": "★ Karambit | Doppler (Factory New)", "qty": 1, "price": 500.0, "fee": 0.0, "note": "y",
            },
        ],
        "holdings": [
            {
                "lot_id": "l1", "platform": "BUFF", "item_id": "AK-47 | Redline (Field-Tested)",
                "qty": 2, "buy_price": 100.0, "buy_date": "2026-12-20",
            },
            {
                "lot_id": "l2", "platform": "C5", "item_id": "★ Karambit | Doppler (Factory New)",
                "qty": 1, "buy_price": 500.0, "buy_date": "2026-12-21",
            },
        ],
    }


def test_reconcile_csv_clean_and_duplicate_unmatched() -> None:
    header = reconcile_csv_template().strip()
    assert header == "date,platform,action,item_id,qty,price,fee,order_id"
    acc = _account_fixture()

    clean_csv = "\n".join(
        [
            header,
            "2026-12-20,BUFF,BUY,AK-47 | Redline (Field-Tested),2,100.0,0,",
            "2026-12-21,C5,BUY,★ Karambit | Doppler (Factory New),1,500.0,0,",
        ]
    )
    rows, errors = parse_broker_fills_csv(clean_csv)
    assert len(rows) == 2 and not errors
    rep = reconcile_real_account(acc, clean_csv)
    assert rep["ok"] is True
    assert rep["summary"]["matched"] == 2
    assert rep["summary"]["unmatched_broker"] == 0
    assert rep["summary"]["holding_issues"] == 0

    messy_csv = "\n".join(
        [
            header,
            "2026-12-20,BUFF,BUY,AK-47 | Redline (Field-Tested),2,100.5,0,",  # 价格差 0.5%，在容差内
            "2026-12-21,C5,BUY,★ Karambit | Doppler (Factory New),1,500.0,0,",
            "2026-12-20,BUFF,BUY,AK-47 | Redline (Field-Tested),2,100.5,0,",  # 重复行
            "2026-12-22,YOUPIN,BUY,AK-47 | Redline (Field-Tested),1,90.0,0,",  # 平台未入账
        ]
    )
    rep2 = reconcile_real_account(acc, messy_csv)
    assert rep2["ok"] is False
    assert rep2["summary"]["matched"] == 2
    assert rep2["summary"]["duplicates"] == 1
    assert rep2["summary"]["unmatched_broker"] == 1
    assert rep2["summary"]["price_or_fee_mismatches"] == 0
    assert rep2["matched"][0]["price_diff"] == 0.5


def test_reconcile_flags_price_mismatch_missing_and_orphan_holding() -> None:
    header = reconcile_csv_template().strip()
    acc = _account_fixture()
    acc["fills"].append(
        {
            "date": "2026-12-22", "action": "SELL", "platform": "BUFF",
            "item_id": "AK-47 | Redline (Field-Tested)", "qty": 1, "price": 110.0, "fee": 2.75,
        }
    )
    acc["holdings"].append(
        {"lot_id": "orphan", "platform": "YOUPIN", "item_id": "Glock-18 | Water Elemental (Field-Tested)", "qty": 1, "buy_price": 50.0, "buy_date": "2026-12-19"}
    )
    csv_text = "\n".join(
        [
            header,
            "2026-12-20,BUFF,BUY,AK-47 | Redline (Field-Tested),2,120.0,0,",  # 价格差 20% → mismatch
            "2026-12-21,C5,BUY,★ Karambit | Doppler (Factory New),1,500.0,0,",
        ]
    )
    rep = reconcile_real_account(acc, csv_text)
    assert rep["ok"] is False
    assert rep["summary"]["price_or_fee_mismatches"] == 1
    assert rep["summary"]["missing_in_broker"] == 1  # 账户里的 SELL 成交未在平台账单出现
    assert rep["summary"]["holding_issues"] == 1  # orphan 持仓无对应 BUY fill
    assert rep["mismatches"][0]["price_diff"] == 20.0  # 平台价 120 − 账户价 100

    # 表头缺列/空内容 → 解析错误且 ok=False
    assert parse_broker_fills_csv("")[1][0]["error"] == "empty_csv"
    bad = reconcile_real_account(acc, "date,platform,action\n2026-12-20,BUFF,BUY\n")
    assert bad["ok"] is False and bad["parse_errors"][0]["error"].startswith("missing_columns")
