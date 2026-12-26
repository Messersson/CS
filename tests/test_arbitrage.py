"""跨平台套利路线与 T+7 保本跌幅引擎测试（参考 SkinPan 的计算口径）。"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from cs_quant.arbitrage import (
    build_item_arbitrage,
    fee_schedule,
    liquidity_grade,
    protection_risk,
    screen_arbitrage,
)
from cs_quant.data import MarketRecord


def _recs(prices: list[float], *, active_hours: float = 8.0) -> list[MarketRecord]:
    start = date(2026, 1, 1)
    return [
        MarketRecord(
            item_id="X",
            date=start + timedelta(days=i),
            price=float(p),
            volume=active_hours,
            supply=0.0,
            rarity="Classified",
            sentiment=0.0,
            steam_index=100.0,
            open=float(p),
            high=float(p),
            low=float(p),
            active_hours=active_hours,
        )
        for i, p in enumerate(prices)
    ]


def _q(platform: str, sell: float, cnt: int, bid: float = 0.0, bidcnt: int = 0, ts: int = 1_700_000_000) -> dict:
    return {
        "platform": platform,
        "sell_price": sell,
        "sell_count": cnt,
        "bidding_price": bid,
        "bidding_count": bidcnt,
        "update_time": ts,
    }


def test_single_item_route_math_matches_skinpan_example() -> None:
    # 买入 HALOSKINS 100 → 卖出 C5 110（卖 2% 费，提现 1%）；BUFF 120 为更贵挂单；STEAM 不可提现
    quotes = [
        _q("HALOSKINS", 100.0, 200),
        _q("C5", 110.0, 150, bid=104.0, bidcnt=20),
        _q("BUFF", 120.0, 300, bid=110.0, bidcnt=50),
        _q("STEAM", 130.0, 100),
    ]
    res = build_item_arbitrage("X", quotes, records=None, now_ts=1_700_000_600)
    assert res["available"] is True
    assert res["platform_count"] == 4
    best = res["best_route"]
    assert best is not None
    # 最优路线未必是 HALO→C5（HALO→BUFF 120*0.975=117 更高），所以逐条按平台对查找
    by_pair = {(r["buy_platform"], r["sell_platform"]): r for r in res["routes"]}
    r = by_pair[("HALOSKINS", "C5")]
    assert r["buy_price"] == 100.0 and r["sell_price"] == 110.0
    assert r["profit"] == pytest.approx(7.80, abs=0.01)          # 110*0.98 - 100
    assert r["roi"] == pytest.approx(0.078, abs=0.0005)
    assert r["breakeven_sell_price"] == pytest.approx(102.04, abs=0.01)  # 100 / 0.98
    assert r["breakeven_drop"] == pytest.approx(0.0724, abs=0.0005)     # 1 - 102.04/110 ≈ 7.23%
    assert r["cash_out_profit"] == pytest.approx(6.72, abs=0.01)        # 107.8 * 0.99 - 100
    assert r["cash_out_roi"] == pytest.approx(0.0672, abs=0.0005)
    assert r["instant_profit"] == pytest.approx(1.92, abs=0.01)         # 104*0.98 - 100
    assert r["buy_sell_count"] == 200 and r["sell_sell_count"] == 150
    assert r["quote_age_minutes"] == pytest.approx(10.0, abs=0.1)
    assert r["stale"] is False

    # Steam 余额不可提现（cashable=False）：不得作为买入或卖出平台出现在路线中
    for route in res["routes"]:
        assert route["buy_platform"] != "STEAM"
        assert route["sell_platform"] != "STEAM"
    # 平台列表按在售价升序，STEAM 永远排最后
    assert [p["platform"] for p in res["platforms"]][0] == "HALOSKINS"
    assert res["platforms"][-1]["platform"] == "STEAM"

    # 全是亏损报价 → 没有任何正利润路线，但仍给出最接近的一条
    loss_quotes = [_q("BUFF", 100.0, 100), _q("C5", 100.5, 100)]
    loss = build_item_arbitrage("Y", loss_quotes, records=None, now_ts=1_700_000_600)
    assert loss["positive_route_count"] == 0
    assert loss["best_route"] is None
    assert loss["closest_route"] is not None and loss["closest_route"]["profit"] < 0

    # 单平台无法组成路线
    solo = build_item_arbitrage("Z", [_q("BUFF", 100.0, 100)], records=None)
    assert solo["available"] is True and solo["routes"] == [] and solo["best_route"] is None


def test_fee_override_changes_profit() -> None:
    quotes = [_q("HALOSKINS", 100.0, 200), _q("C5", 110.0, 150)]
    base = build_item_arbitrage("X", quotes, records=None)["best_route"]
    custom = build_item_arbitrage(
        "X", quotes, records=None, fees={"C5": {"sell_fee": 0.05}}
    )["best_route"]
    assert custom["sell_fee_rate"] == pytest.approx(0.05)
    assert custom["profit"] == pytest.approx(110.0 * 0.95 - 100.0, abs=0.01)
    assert custom["profit"] < base["profit"]


def test_protection_risk_counts_historical_t7_breaches() -> None:
    # 价格从 100 跌到 90 并维持：凡在 100 附近买入的，未来 7 日最低价都是 90 → 10% 跌幅
    prices = [100.0] * 20 + [90.0] * 10
    recs = _recs(prices)
    risk_high = protection_risk(recs, 0.08, lock_days=7, lookback_days=90)
    assert risk_high["available"] is True
    assert risk_high["samples"] == 23
    # 只有「买入后 7 天窗口内确实跌到 90」的交易日才算跌破：t=13..19 共 7 天
    assert risk_high["max_drop"] == pytest.approx(0.10, abs=1e-6)
    assert risk_high["breach_days"] == 7
    assert risk_high["breach_ratio"] == pytest.approx(7 / 23, abs=0.001)
    assert risk_high["verdict"] == "高危"

    # 保本跌幅比历史最差 7 日跌幅还宽 → 从未跌破 → 安全
    risk_safe = protection_risk(recs, 0.12, lock_days=7, lookback_days=90)
    assert risk_safe["breach_days"] == 0
    assert risk_safe["verdict"] == "安全"

    # 历史太短 → 明确不可用，不硬编结论
    short = protection_risk(_recs([100.0] * 6), 0.05)
    assert short["available"] is False


def test_liquidity_grade_high_vs_low() -> None:
    recs = _recs([100.0] * 10, active_hours=12.0)
    high = liquidity_grade(recs, buy_sell_count=500, sell_sell_count=400, bid_count_total=100)
    assert high["grade"] == "高" and high["score"] >= 80
    low = liquidity_grade(_recs([100.0] * 10, active_hours=1.0), buy_sell_count=2, sell_sell_count=2, bid_count_total=0)
    assert low["grade"] == "低" and low["score"] < 20
    # 无小时线数据时不崩溃，标记 activity_known=False
    no_activity = liquidity_grade([], buy_sell_count=10, sell_sell_count=20, bid_count_total=5)
    assert no_activity["activity_known"] is False and no_activity["grade"] in {"高", "中", "低"}


def test_screen_arbitrage_filters_sorting_and_summary() -> None:
    ts = 1_700_000_000
    quotes_by_item = {
        "Item A": [_q("HALOSKINS", 100.0, 400, ts=ts), _q("C5", 110.0, 300, bidcnt=50, ts=ts), _q("BUFF", 120.0, 300, bidcnt=80, ts=ts)],
        "Item B": [_q("BUFF", 50.0, 30, ts=ts), _q("YOUPIN", 60.0, 30, ts=ts)],
        "Item C": [_q("BUFF", 100.0, 20, ts=ts), _q("C5", 100.5, 20, ts=ts)],
        "Item D": [],
    }
    grouped = {
        "Item A": _recs([100.0 + i * 0.2 for i in range(60)], active_hours=18.0),
        "Item B": _recs([50.0 + i * 0.1 for i in range(60)], active_hours=2.0),
        "Item C": _recs([100.0 + i * 0.05 for i in range(60)], active_hours=2.0),
    }
    res = screen_arbitrage(quotes_by_item, grouped, limit=50, now_ts=ts + 120)
    assert res["items_scanned"] == 3           # Item D 无报价不计
    assert res["items_with_quotes"] == 3
    assert res["items_with_positive"] == 2     # Item C 没有正利润路线
    assert res["route_count"] >= 3
    assert res["routes"][0]["profit"] >= res["routes"][-1]["profit"]
    assert sum(res["liquidity_counts"].values()) == res["route_count"]
    # 每条路线都带 T+7 风险与流动性，且报价时效如实标注
    for r in res["routes"]:
        assert r["t7_risk"] is not None and r["t7_risk"]["available"] is True
        assert r["liquidity_grade"] in {"高", "中", "低"}
        assert r["quote_age_minutes"] == pytest.approx(2.0, abs=0.1)

    only_high = screen_arbitrage(quotes_by_item, grouped, liquidity=["高"], now_ts=ts + 120)
    assert only_high["route_count"] >= 1
    assert all(r["liquidity_grade"] == "高" for r in only_high["routes"])

    only_buff = screen_arbitrage(quotes_by_item, grouped, buy_platforms=["BUFF"], now_ts=ts + 120)
    assert only_buff["route_count"] >= 1
    assert all(r["buy_platform"] == "BUFF" for r in only_buff["routes"])

    high_roi = screen_arbitrage(quotes_by_item, grouped, min_roi=0.10, now_ts=ts + 120)
    assert all(r["roi"] >= 0.10 for r in high_roi["routes"])
    # 只保留原始利润为正的路线（负利润/零利润不进入结果）
    assert all(r["profit"] > 0 for r in screen_arbitrage(quotes_by_item, grouped, min_roi=-1.0, now_ts=ts + 120)["routes"])

    by_roi = screen_arbitrage(quotes_by_item, grouped, sort_by="roi", now_ts=ts + 120)
    rois = [r["roi"] for r in by_roi["routes"]]
    assert rois == sorted(rois, reverse=True)
    limited = screen_arbitrage(quotes_by_item, grouped, limit=2, now_ts=ts + 120)
    assert len(limited["routes"]) == 2 and limited["route_count"] >= 2

    # 时效过滤：报价已过期 200 分钟，max_age=30 应全部剔除
    stale = screen_arbitrage(quotes_by_item, grouped, max_age_minutes=30, now_ts=ts + 200 * 60)
    assert stale["route_count"] == 0


def test_fee_schedule_exposes_all_marketplaces() -> None:
    sched = fee_schedule()
    codes = {row["platform"] for row in sched}
    assert {"BUFF", "YOUPIN", "C5", "HALOSKINS", "CSFLOAT", "SKINPORT", "DMARKET", "WAXPEER", "STEAM"} <= codes
    steam = next(r for r in sched if r["platform"] == "STEAM")
    assert steam["cashable"] is False
