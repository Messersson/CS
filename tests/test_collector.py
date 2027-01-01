from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from cs_quant.collector.budget import ApiBudget
from cs_quant.collector.runner import collect_catalog, collect_daily, collect_quotes
from cs_quant.collector.store import (
    connect,
    insert_daily_bars,
    insert_hourly_bars,
    latest_daily_bars,
    latest_quotes,
    migrate_legacy_caches,
    quotes_as_of,
    record_quotes,
    status,
    sync_daily_bars_from_cache,
)


def test_budget_enforces_minute_and_day_limits_and_persists(tmp_path: Path) -> None:
    conn = connect(tmp_path / "market.sqlite3")
    limits = {
        "kline": {"per_minute": 2, "per_day": 5},
        "price_batch": {"per_minute": 1, "per_day": 10},
    }
    budget = ApiBudget(conn, limits=limits)
    t0 = datetime(2026, 12, 26, 10, 0, 0, tzinfo=timezone.utc)

    assert budget.acquire("kline", now=t0).allowed
    assert budget.acquire("kline", now=t0).allowed
    denied = budget.acquire("kline", now=t0)
    assert not denied.allowed and denied.reason == "per_minute_limit"
    assert denied.retry_after > 0

    # 下一分钟恢复
    t1 = t0 + timedelta(minutes=1)
    assert budget.acquire("kline", now=t1).allowed
    assert budget.acquire("kline", now=t1).allowed
    assert not budget.acquire("kline", now=t1).allowed

    # 再下一分钟：第 5 次（达到日限额 5）
    t2 = t0 + timedelta(minutes=2)
    assert budget.acquire("kline", now=t2).allowed
    day_denied = budget.acquire("kline", now=t2)
    assert not day_denied.allowed and day_denied.reason == "per_day_limit"

    # 新建实例（模拟进程重启）后预算状态仍在
    budget2 = ApiBudget(conn, limits=limits)
    assert not budget2.acquire("kline", now=t2).allowed
    usage = budget2.usage("kline", now=t2)
    assert usage["used_day"] == 5
    assert usage["per_day_limit"] == 5

    # 批量报价 1 次/分：同一分钟第二次被拒，下一分钟放行
    assert budget.acquire("price_batch", now=t0).allowed
    assert not budget.acquire("price_batch", now=t0).allowed
    assert budget.acquire("price_batch", now=t1).allowed


def test_daily_store_is_append_only_with_final_flag(tmp_path: Path) -> None:
    conn = connect(tmp_path / "market.sqlite3")
    d1 = (date.today() - timedelta(days=2)).isoformat()
    d2 = (date.today() - timedelta(days=1)).isoformat()
    today = date.today().isoformat()
    bars = [
        {"date": d1, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5},
        {"date": d2, "open": 10.5, "high": 12.0, "low": 10.0, "close": 11.5},
        {"date": today, "open": 11.5, "high": 12.0, "low": 11.0, "close": 11.8},
    ]
    assert insert_daily_bars(conn, "A", bars, fetched_at="2026-12-26T10:00:00+00:00", final_before_date=today) == 3
    # 完全相同的数据重复写入 → 0 行（幂等去重）
    assert insert_daily_bars(conn, "A", bars, fetched_at="2026-12-26T10:05:00+00:00", final_before_date=today) == 0

    # 修订 d2 收盘价 → 另存一行，总行数 +1，最新视图取到新值
    revised = dict(bars[1], close=11.9)
    assert insert_daily_bars(conn, "A", [revised], fetched_at="2026-12-26T10:10:00+00:00", final_before_date=today) == 1
    total_rows = conn.execute("SELECT COUNT(*) FROM kline_daily WHERE item_id='A'").fetchone()[0]
    assert total_rows == 4
    latest = latest_daily_bars(conn, "A", final_only=True)
    assert [r["date"] for r in latest] == [d1, d2]
    assert latest[-1]["close"] == 11.9
    # 当日 bar 仍为未完成（is_final=0），不进入终值视图
    all_latest = latest_daily_bars(conn, "A", final_only=False)
    assert all_latest[-1]["date"] == today and all_latest[-1]["is_final"] is False


def test_quotes_store_appends_only_changes_and_supports_as_of(tmp_path: Path) -> None:
    conn = connect(tmp_path / "market.sqlite3")
    q1 = [{"platform": "BUFF", "sell_price": 100.0, "sell_count": 10, "bidding_price": 95.0, "bidding_count": 5, "update_time": 1000}]
    assert record_quotes(conn, "A", q1, captured_at="2026-12-26T10:00:00+00:00", endpoint="price/single", tier="A") == 1
    # 未变化 → 不写历史
    assert record_quotes(conn, "A", q1, captured_at="2026-12-26T10:05:00+00:00", endpoint="price/single", tier="A") == 0
    assert conn.execute("SELECT COUNT(*) FROM quotes_pit").fetchone()[0] == 1

    q2 = [dict(q1[0], sell_price=120.0, sell_count=8, update_time=1300)]
    assert record_quotes(conn, "A", q2, captured_at="2026-12-26T10:50:00+00:00", endpoint="price/single", tier="A") == 1
    assert conn.execute("SELECT COUNT(*) FROM quotes_pit").fetchone()[0] == 2

    old = quotes_as_of(conn, "A", "2026-12-26T10:30:00+00:00")
    new = quotes_as_of(conn, "A", "2026-12-26T11:00:00+00:00")
    assert old["BUFF"]["sell_price"] == 100.0
    assert new["BUFF"]["sell_price"] == 120.0

    latest = latest_quotes(conn, ["A"])
    assert latest["A"][0]["sell_price"] == 120.0
    assert latest["A"][0]["tier"] == "A"


def test_hourly_store_dedupes_bars(tmp_path: Path) -> None:
    conn = connect(tmp_path / "market.sqlite3")
    bars = [
        {"date": "2026-12-25", "ts": 1798243200, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5},
        {"date": "2026-12-25", "ts": 1798246800, "open": 10.5, "high": 11.5, "low": 10.0, "close": 11.0},
    ]
    assert insert_hourly_bars(conn, "A", bars, fetched_at="2026-12-26T10:00:00+00:00") == 2
    assert insert_hourly_bars(conn, "A", bars, fetched_at="2026-12-26T11:00:00+00:00") == 0
    assert conn.execute("SELECT COUNT(*) FROM kline_hourly WHERE item_id='A'").fetchone()[0] == 2


def _write_legacy_cache(data_dir: Path) -> str:
    name = "AK-47 | Test (Field-Tested)"
    slug = "AK-47_Test_Field-Tested"
    (data_dir / "steamdt_kline").mkdir(parents=True, exist_ok=True)
    (data_dir / "steamdt_hourly").mkdir(parents=True, exist_ok=True)
    today = date.today()
    d1 = (today - timedelta(days=2)).isoformat()
    d2 = (today - timedelta(days=1)).isoformat()
    base = {
        "items": [
            {
                "item_id": name,
                "market_hash_name": name,
                "platforms": [{"platform": "BUFF", "item_id": "1"}],
                "platform_count": 1,
            },
            {"item_id": "Other | Skin", "market_hash_name": "Other | Skin", "platforms": [], "platform_count": 0},
        ]
    }
    (data_dir / "steamdt_base_items.json").write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    (data_dir / "steamdt_kline" / f"{slug}_2_ALL_abcdef123456.json").write_text(
        json.dumps(
            {
                "fetched_at": "2026-12-25T00:00:00+00:00",
                "kline": [
                    {"date": d1, "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.5},
                    {"date": d2, "open": 10.5, "high": 12.0, "low": 10.0, "close": 11.5},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "steamdt_hourly" / f"{slug}_1h_ALL_abcdef123456.json").write_text(
        json.dumps(
            {
                "fetched_at": "2026-12-25T00:00:00+00:00",
                "bars": [
                    {"date": d2, "ts": 1798243200, "open": 10.5, "high": 11.0, "low": 10.2, "close": 10.8},
                    {"date": d2, "ts": 1798246800, "open": 10.8, "high": 11.8, "low": 10.6, "close": 11.5},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (data_dir / "steamdt_platform_quotes.json").write_text(
        json.dumps(
            {
                name: [
                    {
                        "platform": "BUFF",
                        "sell_price": 100.0,
                        "sell_count": 10,
                        "bidding_price": 95.0,
                        "bidding_count": 5,
                        "update_time": 1798258524,
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return name


def test_migrate_legacy_caches_is_idempotent(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    name = _write_legacy_cache(data_dir)
    conn = connect(tmp_path / "market.sqlite3")

    first = migrate_legacy_caches(conn, data_dir=data_dir)
    assert first["catalog"] == 2
    assert first["daily_items"] == 1 and first["daily_rows"] == 2
    assert first["hourly_items"] == 1 and first["hourly_rows"] == 2
    assert first["quote_items"] == 1 and first["quote_rows"] == 1

    # 幂等：重复迁移不新增行
    second = migrate_legacy_caches(conn, data_dir=data_dir)
    assert second["daily_rows"] == 0
    assert second["hourly_rows"] == 0
    assert second["quote_rows"] == 0
    assert conn.execute("SELECT COUNT(*) FROM kline_daily").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM quotes_pit").fetchone()[0] == 1

    st = status(conn)
    assert st["catalog_items"] == 2
    assert st["daily_items"] == 1
    assert st["daily_latest_date"] == (date.today() - timedelta(days=1)).isoformat()
    assert st["hourly_bars"] == 2
    assert st["quote_items"] == 1
    assert st["quote_latest_captured_at"] is not None
    quotes = latest_quotes(conn, [name])
    assert quotes[name][0]["sell_price"] == 100.0


def test_runner_collects_catalog_daily_and_quotes_with_fake_sources(tmp_path: Path) -> None:
    conn = connect(tmp_path / "market.sqlite3")
    budget = ApiBudget(conn)
    t0 = datetime(2026, 12, 26, 10, 0, 0, tzinfo=timezone.utc)
    today = date.today().isoformat()

    items = [
        {"item_id": "A", "market_hash_name": "A", "platforms": [{"platform": "BUFF"}]},
        {"item_id": "B", "market_hash_name": "B", "platforms": [{"platform": "C5"}]},
    ]
    cat = collect_catalog(conn, budget=budget, source=lambda: items, now=t0)
    assert cat["status"] == "ok" and cat["items"] == 2
    # 官方限额 1 次/日：第二次被预算拒绝
    cat2 = collect_catalog(conn, budget=budget, source=lambda: items, now=t0 + timedelta(hours=1))
    assert cat2["status"] == "budget_denied"

    def fake_daily(iid: str) -> list[dict]:
        return [{"date": today, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5}]

    daily = collect_daily(conn, budget=budget, items=["A", "B"], source=fake_daily, now=t0)
    assert daily["status"] == "ok" and daily["items_ok"] == 2 and daily["rows_inserted"] == 2
    # 当日 bar 非终值
    assert latest_daily_bars(conn, "A", final_only=True) == []

    def fake_batch(names: list[str]) -> dict[str, list[dict]]:
        return {
            n: [
                {"platform": "BUFF", "sell_price": 100.0 + idx, "sell_count": 5, "bidding_price": 95.0, "bidding_count": 2, "update_time": 1000}
            ]
            for idx, n in enumerate(names)
        }

    q = collect_quotes(
        conn, budget=budget, items=["A", "B"], mode="batch", tier="A", now=t0, fetch_batch=fake_batch
    )
    assert q["status"] == "ok" and q["items_ok"] == 2 and q["quotes_changed"] == 2
    # 同一分钟第二次 batch 被预算拒绝（1 次/分）
    q_again = collect_quotes(
        conn, budget=budget, items=["A", "B"], mode="batch", tier="A", now=t0, fetch_batch=fake_batch
    )
    assert q_again["status"] == "partial" and q_again["stopped_reason"] == "per_minute_limit"
    # 下一分钟同价不重复追加历史
    q_next = collect_quotes(
        conn,
        budget=budget,
        items=["A", "B"],
        mode="batch",
        tier="A",
        now=t0 + timedelta(minutes=1),
        fetch_batch=fake_batch,
    )
    assert q_next["status"] == "ok" and q_next["quotes_changed"] == 0
    assert conn.execute("SELECT COUNT(*) FROM quotes_pit").fetchone()[0] == 2
    assert latest_quotes(conn, ["A"])["A"][0]["tier"] == "A"


def test_sync_daily_bars_from_cache_is_idempotent(tmp_path: Path) -> None:
    kdir = tmp_path / "steamdt_kline"
    kdir.mkdir()
    sample = {
        "market_hash_name": "AK-47 | Redline (Field-Tested)",
        "fetched_at": "2027-01-01T04:00:00+00:00",
        "kline": [
            {"date": "2026-12-31", "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0},
            {"date": "2027-01-01", "open": 101.0, "high": 103.0, "low": 100.5, "close": 102.5},
        ],
    }
    (kdir / "AK-47_Redline_Field-Tested_2_ALL_abc123.json").write_text(
        json.dumps(sample), encoding="utf-8"
    )
    conn = connect(tmp_path / "market.sqlite3")
    r1 = sync_daily_bars_from_cache(conn, data_dir=tmp_path, final_before_date="2027-01-01")
    assert r1 == {"items": 1, "rows_inserted": 2}
    bars = latest_daily_bars(conn, "AK-47 | Redline (Field-Tested)", final_only=False)
    assert [b["date"] for b in bars] == ["2026-12-31", "2027-01-01"]
    assert bars[0]["is_final"] is True and bars[1]["is_final"] is False

    r2 = sync_daily_bars_from_cache(conn, data_dir=tmp_path, final_before_date="2027-01-01")
    assert r2 == {"items": 1, "rows_inserted": 0}
    conn.close()
