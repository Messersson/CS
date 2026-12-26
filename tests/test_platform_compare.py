from __future__ import annotations

from cs_quant.platform_compare import _normalize_raw_quotes, analyze_platform_quotes


def test_analyze_platform_quotes_picks_best_buy_and_excludes_steam_for_cashout() -> None:
    raw = [
        {"platform": "BUFF", "sellPrice": 172.9, "sellCount": 500, "biddingPrice": 169.0, "biddingCount": 100, "updateTime": 1798258220},
        {"platform": "YOUPIN", "sellPrice": 174.0, "sellCount": 800, "biddingPrice": 170.0, "biddingCount": 50, "updateTime": 1798258548},
        {"platform": "C5", "sellPrice": 175.54, "sellCount": 300, "biddingPrice": 171.0, "biddingCount": 30, "updateTime": 1798258524},
        {"platform": "HALOSKINS", "sellPrice": 170.9, "sellCount": 200, "biddingPrice": 0.0, "biddingCount": 0, "updateTime": 1798257950},
        {"platform": "STEAM", "sellPrice": 196.37, "sellCount": 1200, "biddingPrice": 0.0, "biddingCount": 0, "updateTime": 1798257795},
        {"platform": "CSFLOAT", "sellPrice": 150.0, "sellCount": 0, "biddingPrice": 0.0, "biddingCount": 0, "updateTime": 1798257795},  # zero stock ignored
    ]
    res = analyze_platform_quotes("AK-47 | Redline (Field-Tested)", _normalize_raw_quotes(raw), expected_return=0.05)
    assert res["available"] is True
    assert res["best_buy"]["platform"] == "HALOSKINS"
    assert res["best_buy"]["sell_price"] == 170.9
    # C5 175.54 * (1-0.02) = 172.03 > YOUPIN 174 * 0.98 = 170.52 > BUFF 172.9 * 0.975 = 168.58 (STEAM excluded)
    assert res["best_sell_in_platform"]["platform"] == "C5"
    assert res["best_sell_cash_out"]["platform"] == "C5"
    assert res["best_sell_cash_out"]["cash_out_net_sell"] == round(175.54 * 0.98 * 0.99, 2)
    assert res["vs_buff_save_in_platform"] > 0
    assert res["vs_buff_save_cash_out"] > 0
