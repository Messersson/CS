"""Unit tests for the 3-layer CS2 Market Sentiment Engine (zero lookahead & PIT)."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from cs_quant.data import MarketRecord
from cs_quant.market_sentiment import (
    SENTIMENT_FEATURE_NAMES,
    append_sentiment_event,
    build_fingpt_sentiment_prompt,
    classify_fear_greed_regime,
    compute_daily_breadth_and_fear_greed,
    compute_orderbook_sentiment,
    parse_llm_sentiment_json,
    query_events_as_of,
    score_cs2_event_text,
)
from cs_quant.panel_ml import build_panel_matrix


def _make_synthetic_grouped(n_days: int = 80, spike_last_day: bool = False) -> dict[str, list[MarketRecord]]:
    rng = np.random.default_rng(7)
    start = date(2026, 1, 1)
    grouped: dict[str, list[MarketRecord]] = {}
    items = [f"AK-47 | Skin {i} (Field-Tested)" for i in range(12)] + [
        f"★ Bayonet | Knife {i} (Factory New)" for i in range(6)
    ]
    for idx, iid in enumerate(items):
        px = 100.0 + idx * 10.0
        recs: list[MarketRecord] = []
        for t in range(n_days):
            d = start + timedelta(days=t)
            ret = float(rng.normal(0.001, 0.02))
            if spike_last_day and t == n_days - 1:
                ret = 0.40  # huge perturbation on final day only
            px = max(5.0, px * (1.0 + ret))
            recs.append(
                MarketRecord(
                    item_id=iid,
                    date=d,
                    price=round(px, 2),
                    open=round(px * 0.995, 2),
                    high=round(px * 1.01, 2),
                    low=round(px * 0.99, 2),
                    volume=100.0,
                    supply=1000.0,
                    rarity="covert",
                    sentiment=0.0,
                    steam_index=100.0,
                )
            )
        grouped[iid] = recs
    return grouped


def test_fear_greed_is_strictly_causal_no_lookahead() -> None:
    p1 = build_panel_matrix(_make_synthetic_grouped(80, spike_last_day=False), horizon=7, include_live_tail=True)
    p2 = build_panel_matrix(_make_synthetic_grouped(80, spike_last_day=True), horizon=7, include_live_tail=True)

    fg1 = compute_daily_breadth_and_fear_greed(p1)
    fg2 = compute_daily_breadth_and_fear_greed(p2)

    assert len(SENTIMENT_FEATURE_NAMES) == 12
    assert fg1["matrix"].shape[1] == 12
    assert fg1["dates"][-1] == fg2["dates"][-1]

    # Every day strictly before the last perturbed day MUST be bit-identical
    for d in fg1["dates"][:-1]:
        r1 = fg1["daily_by_date"][d]
        r2 = fg2["daily_by_date"][d]
        assert r1["fear_greed_score"] == r2["fear_greed_score"]
        assert r1["mkt_adv_ratio_7d"] == r2["mkt_adv_ratio_7d"]
        assert r1["mkt_above_ma30"] == r2["mkt_above_ma30"]

    # Range check & regime mapping
    for r in fg1["daily"]:
        assert 0.0 <= r["fear_greed_score"] <= 100.0
        assert r["regime"] == classify_fear_greed_regime(r["fear_greed_score"])

    # Final day MUST respond to huge upside spike
    assert fg2["daily"][-1]["mkt_adv_ratio_1d"] > fg1["daily"][-1]["mkt_adv_ratio_1d"]


def test_orderbook_sentiment_pit_filtering(tmp_path: Path) -> None:
    db = tmp_path / "market.sqlite3"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE quotes_pit (
          item_id TEXT, platform TEXT, captured_at TEXT,
          sell_price REAL, sell_count INTEGER, bidding_price REAL, bidding_count INTEGER
        )
        """
    )
    conn.executemany(
        "INSERT INTO quotes_pit VALUES (?,?,?,?,?,?,?)",
        [
            ("AK-47 | Redline (Field-Tested)", "BUFF", "2026-12-20T10:00:00+00:00", 102.0, 20, 95.0, 30),
            ("AK-47 | Redline (Field-Tested)", "YOUPIN", "2026-12-20T10:00:00+00:00", 100.0, 25, 96.0, 25),
            ("AK-47 | Redline (Field-Tested)", "BUFF", "2026-12-25T10:00:00+00:00", 120.0, 80, 90.0, 10),
        ],
    )
    conn.commit()
    conn.close()

    early = compute_orderbook_sentiment(db, as_of_iso="2026-12-21T00:00:00+00:00")
    assert early["available"] is True
    assert early["distinct_days"] == 1
    assert early["backtest_ready"] is False
    # BUFF pressure = 30/50 = 0.60, YOUPIN = 25/50 = 0.50 -> avg = 0.55
    assert abs(early["avg_bid_ask_pressure"] - 0.55) < 1e-4
    # BUFF vs YOUPIN = (102-100)/100 = 0.02
    assert abs(early["avg_buff_vs_youpin_premium"] - 0.02) < 1e-4

    late = compute_orderbook_sentiment(db, as_of_iso="2026-12-30T00:00:00+00:00")
    assert late["distinct_days"] == 2
    assert late["avg_bid_ask_pressure"] < early["avg_bid_ask_pressure"]


def test_events_lexicon_dedup_pit_and_fingpt_parser(tmp_path: Path) -> None:
    # Missing text != neutral
    empty = score_cs2_event_text("   ")
    assert empty["sentiment_score"] is None
    assert empty["label"] == "missing"

    bull = score_cs2_event_text("Valve announced the case is discontinued and removed from drop pool, huge surge!")
    assert bull["event_type"] == "CASE_DROP_CHANGE"
    assert bull["sentiment_score"] > 0.2
    assert bull["label"] == "bullish"

    bear = score_cs2_event_text("突发：大面积红锁封禁潮引发市场暴跌恐慌抛售")
    assert bear["event_type"] == "BAN_WAVE"
    assert bear["sentiment_score"] < -0.3
    assert bear["label"] == "bearish"

    ev_file = tmp_path / "events.jsonl"
    r1 = append_sentiment_event(source="steam", text="Case discontinued rare drop", published_at="2026-12-20", events_path=ev_file)
    r2 = append_sentiment_event(source="steam", text="Case discontinued rare drop", published_at="2026-12-20", events_path=ev_file)
    assert r1["status"] == "appended"
    assert r2["status"] == "duplicate"

    # Date-only event is conservatively visible at 23:59:59+08:00 (no intraday lookahead)
    assert len(query_events_as_of("2026-12-20T12:00:00+08:00", events_path=ev_file)) == 0
    assert len(query_events_as_of("2026-12-21T00:00:00+08:00", events_path=ev_file)) == 1

    prompt = build_fingpt_sentiment_prompt("印花胶囊二折促销", ["Paris Sticker"])
    assert "sentiment_score" in prompt
    parsed = parse_llm_sentiment_json('```json\n{"event_type":"STICKER_SALE","sentiment_score":-0.4,"label":"bearish","reason":"供给增加"}\n```')
    assert parsed is not None
    assert parsed["event_type"] == "STICKER_SALE"
    assert parsed["sentiment_score"] == -0.4
    assert parse_llm_sentiment_json("not json") is None
