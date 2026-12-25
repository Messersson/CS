from __future__ import annotations

from cs_quant import market_overview


def test_normalize_broad_index() -> None:
    raw = {
        "broadMarketIndex": 767.21,
        "updateTime": 1798209310,
        "diffYesterday": 28.51,
        "diffYesterdayRatio": 3.8595,
        "historyMarketIndexList": [[1798120800, 736.93], [1798207200, 767.21]],
    }
    norm = market_overview._normalize_broad_index(raw)
    assert norm is not None
    assert norm["value"] == 767.21
    assert norm["diff"] == 28.51
    assert norm["diff_pct"] == 3.86
    assert len(norm["points"]) == 2


def test_get_market_overview_shapes(monkeypatch) -> None:
    monkeypatch.setattr(market_overview, "fetch_broad_market_index", lambda refresh=False: {"value": 767.21, "diff": 28.51, "diff_pct": 3.86, "points": []})
    market_overview._OVERVIEW_MEM = None
    ov = market_overview.get_market_overview(refresh=True, top_n=5)
    assert ov["index"]["value"] == 767.21
    assert isinstance(ov["sectors"], list)
    assert isinstance(ov["top_gainers"], list)
    assert isinstance(ov["top_losers"], list)
    assert ov["pool_size"] >= 0
