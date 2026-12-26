from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from cs_quant.real_desk import (
    add_manual_holding,
    cancel_ticket,
    clear_c5_api_key,
    confirm_ticket_execution,
    load_real_accounts,
    save_c5_api_key,
    save_real_accounts,
    save_webhook_config,
    update_platform_balances,
)


def test_c5_and_webhook_encrypted_write_only(tmp_path: Path) -> None:
    mk = tmp_path / ".master.key"
    c5_enc = tmp_path / "c5.enc"
    wh_enc = tmp_path / "wh.enc"

    st_c5 = save_c5_api_key("c5_test_app_key_998877", "c5_secret_1122", enc_file=c5_enc, master_key_file=mk)
    assert st_c5["configured"] is True
    assert st_c5["encrypted"] is True
    assert st_c5["viewable"] is False
    assert "c5_test_app_key_998877" not in str(st_c5)
    assert "c5_test_app_key_998877" not in c5_enc.read_text(encoding="utf-8")

    st_wh = save_webhook_config("https://open.feishu.cn/open-apis/bot/v2/hook/secret1234", "feishu", enc_file=wh_enc, master_key_file=mk)
    assert st_wh["configured"] is True
    assert st_wh["viewable"] is False
    assert "secret1234" not in wh_enc.read_text(encoding="utf-8")

    st_clr = clear_c5_api_key(enc_file=c5_enc, master_key_file=mk)
    assert st_clr["configured"] is False


def test_real_desk_balances_ticket_confirm_and_t7_lock(tmp_path: Path) -> None:
    ledger = tmp_path / "real_accounts.json"
    update_platform_balances({"BUFF": 2000.0, "YOUPIN": 1500.0, "C5": 1000.0}, path=ledger)

    acc = load_real_accounts(ledger)
    acc["tickets"].append(
        {
            "ticket_id": "t_buy_1",
            "action": "BUY",
            "lot_id": "",
            "item_id": "AK-47 | Redline (Field-Tested)",
            "display_name": "AK-47 | 红线 (久经沙场)",
            "platform": "YOUPIN",
            "platform_label": "悠悠有品",
            "suggested_price": 170.0,
            "qty": 2,
            "status": "PENDING",
        }
    )
    save_real_accounts(acc, ledger)

    # Confirm BUY (0% fee, T+7 lock)
    snap = confirm_ticket_execution("t_buy_1", 172.0, path=ledger)
    assert snap["balances"]["YOUPIN"] == 1500.0 - 344.0
    assert len(snap["holdings"]) == 1
    lot = snap["holdings"][0]
    assert lot["unlocked"] is False
    assert lot["days_to_unlock"] == 7

    # Try selling inside T+7 -> blocked
    acc2 = load_real_accounts(ledger)
    acc2["tickets"].append(
        {
            "ticket_id": "t_sell_1",
            "action": "SELL",
            "lot_id": lot["lot_id"],
            "item_id": lot["item_id"],
            "platform": "YOUPIN",
            "suggested_price": 200.0,
            "qty": 2,
            "status": "PENDING",
        }
    )
    save_real_accounts(acc2, ledger)
    with pytest.raises(ValueError, match="T\\+7"):
        confirm_ticket_execution("t_sell_1", 200.0, path=ledger)

    # Cancel pending ticket works
    snap_c = cancel_ticket("t_sell_1", path=ledger)
    assert snap_c["summary"]["pending_ticket_count"] == 0

    # Manual unlocked holding can sell with exact 2.0% YOUPIN fee
    old_day = (date.today() - timedelta(days=10)).isoformat()
    add_manual_holding(platform="YOUPIN", item_id="M4A4 | Asiimov", qty=1, buy_price=100.0, buy_date=old_day, path=ledger)
    acc3 = load_real_accounts(ledger)
    old_lot = [l for l in acc3["holdings"] if l["item_id"] == "M4A4 | Asiimov"][0]
    acc3["tickets"].append(
        {
            "ticket_id": "t_sell_ok",
            "action": "SELL",
            "lot_id": old_lot["lot_id"],
            "item_id": "M4A4 | Asiimov",
            "platform": "YOUPIN",
            "suggested_price": 150.0,
            "qty": 1,
            "status": "PENDING",
        }
    )
    save_real_accounts(acc3, ledger)
    bal_before = acc3["balances"]["YOUPIN"]
    snap_s = confirm_ticket_execution("t_sell_ok", 150.0, path=ledger)
    # 150 * (1 - 0.02) = 147.0 -> pnl = +47.0
    assert snap_s["balances"]["YOUPIN"] == round(bal_before + 147.0, 2)
    assert snap_s["summary"]["realized_pnl"] == 47.0
    assert snap_s["summary"]["total_fees_paid"] == 3.0


def test_real_desk_manual_sell_delete_export_and_links(tmp_path: Path) -> None:
    from cs_quant.real_desk import delete_holding_manual, export_real_fills_csv, platform_search_url, sell_holding_manual

    ledger = tmp_path / "real_accounts2.json"
    update_platform_balances({"BUFF": 1000.0}, path=ledger)
    old_day = (date.today() - timedelta(days=9)).isoformat()
    add_manual_holding(platform="BUFF", item_id="AWP | Asiimov (Field-Tested)", qty=1, buy_price=500.0, buy_date=old_day, path=ledger)
    lot_id = load_real_accounts(ledger)["holdings"][0]["lot_id"]

    # Sell unlocked BUFF lot -> 600 * (1 - 0.025) = 585.0 -> pnl = +85.0
    snap = sell_holding_manual(lot_id, 600.0, path=ledger)
    assert snap["balances"]["BUFF"] == 1585.0
    assert snap["summary"]["realized_pnl"] == 85.0
    assert snap["summary"]["total_fees_paid"] == 15.0
    assert len(snap["fills"]) == 1

    csv_text = export_real_fills_csv(path=ledger)
    assert "AWP | Asiimov (Field-Tested)" in csv_text
    assert "15.0" in csv_text

    # Delete typo holding without altering cash
    add_manual_holding(platform="C5", item_id="Typo Skin", qty=1, buy_price=10.0, path=ledger)
    typo_id = load_real_accounts(ledger)["holdings"][0]["lot_id"]
    snap_d = delete_holding_manual(typo_id, path=ledger)
    assert snap_d["holdings"] == []
    assert snap_d["balances"]["BUFF"] == 1585.0

    assert "buff.163.com" in platform_search_url("BUFF", "AK-47 | Redline")
    assert "youpin898.com" in platform_search_url("YOUPIN", "AK-47 | Redline")
    assert "c5game.com" in platform_search_url("C5", "AK-47 | Redline")


def test_c5_readonly_balance_sync_gzip_and_sanitization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip
    import json
    import cs_quant.real_desk as rd

    mk = tmp_path / ".mk.key"
    c5_enc = tmp_path / "c5.enc"
    ledger = tmp_path / "real_accounts.json"
    secret_ak = "c5_live_secret_key_889900"
    save_c5_api_key(secret_ak, enc_file=c5_enc, master_key_file=mk)

    class _FakeResp:
        status = 200
        headers = {"Content-Encoding": "gzip"}

        def __init__(self, obj: dict) -> None:
            self._raw = gzip.compress(json.dumps(obj).encode("utf-8"))

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(rd, "urlopen", lambda req, timeout=10: _FakeResp({"success": True, "data": {"balance": "2680.55"}}))
    res = rd.fetch_c5_balance_readonly(enc_file=c5_enc, master_key_file=mk)
    assert res["ok"] is True
    assert res["balance"] == 2680.55
    assert secret_ak not in str(res)

    sync_res = rd.sync_c5_balance_to_ledger(path=ledger, enc_file=c5_enc, master_key_file=mk)
    assert sync_res["ok"] is True
    assert sync_res["desk"]["balances"]["C5"] == 2680.55
    assert sync_res["desk"]["summary"]["total_deposited"] == 2680.55
    assert sync_res["desk"]["summary"]["in_platform_net_pnl"] == 0.0

    # Ensure secret key is scrubbed if upstream error echoes app-key
    monkeypatch.setattr(
        rd,
        "urlopen",
        lambda req, timeout=10: _FakeResp({"success": False, "errorMsg": f"invalid token app-key={secret_ak}"}),
    )
    err_res = rd.fetch_c5_balance_readonly(enc_file=c5_enc, master_key_file=mk)
    assert err_res["ok"] is False
    assert secret_ak not in err_res["error"]


def test_wallet_transfer_conservation_and_redeposit(tmp_path: Path) -> None:
    from cs_quant.real_desk import transfer_real_wallet

    ledger = tmp_path / "wallet_accounts.json"
    # 1) External deposit ¥5,000 into YOUPIN (0% fee)
    s1 = transfer_real_wallet(direction="deposit", platform="YOUPIN", amount=5000.0, path=ledger)
    assert s1["balances"]["YOUPIN"] == 5000.0
    assert s1["wallet"]["total_deposited"] == 5000.0
    assert s1["summary"]["in_platform_net_pnl"] == 0.0

    # 2) Withdraw ¥2,000 from YOUPIN to external wallet (1.0% fee = ¥20.00)
    s2 = transfer_real_wallet(direction="withdraw", platform="YOUPIN", amount=2000.0, path=ledger)
    assert s2["balances"]["YOUPIN"] == 3000.0
    assert s2["wallet"]["wallet_balance"] == 1980.0
    assert s2["wallet"]["total_withdraw_fees_paid"] == 20.0
    assert s2["summary"]["total_with_wallet_equity"] == 4980.0
    assert s2["summary"]["in_platform_net_pnl"] == -20.0

    # 3) Re-deposit ¥1,000 from external wallet into C5 (must NOT double-count total_deposited!)
    s3 = transfer_real_wallet(direction="deposit", platform="C5", amount=1000.0, path=ledger)
    assert s3["balances"]["C5"] == 1000.0
    assert s3["wallet"]["wallet_balance"] == 980.0
    assert s3["wallet"]["total_deposited"] == 5000.0
    assert s3["summary"]["total_with_wallet_equity"] == 4980.0
    assert s3["summary"]["in_platform_net_pnl"] == -20.0


def test_per_platform_budget_5tier_tickets_and_cross_platform_sell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cs_quant.ai_autopilot as ap
    import cs_quant.real_desk as rd
    from cs_quant.data import MarketRecord

    ledger = tmp_path / "ticket_accounts.json"
    # BUFF has ¥0, YOUPIN has ¥360, C5 has ¥60
    update_platform_balances({"BUFF": 0.0, "YOUPIN": 360.0, "C5": 60.0}, path=ledger)

    # Unlocked holding originally bought on BUFF @ ¥100 10 days ago
    old_day = (date.today() - timedelta(days=10)).isoformat()
    add_manual_holding(platform="BUFF", item_id="AK-47 | Slate (Field-Tested)", qty=1, buy_price=100.0, buy_date=old_day, path=ledger)

    d0 = date.today() - timedelta(days=2)
    def _mk_rec(iid: str, px: float, vol: int) -> MarketRecord:
        return MarketRecord(iid, d0, px, vol, 500, "Classified", 0.6, 100.0)

    grouped = {
        "AK-47 | Slate (Field-Tested)": [_mk_rec("AK-47 | Slate (Field-Tested)", 125.0, 30)],
        "Clutch Case": [_mk_rec("Clutch Case", 15.0, 100)],
        "AK-47 | Redline (Field-Tested)": [_mk_rec("AK-47 | Redline (Field-Tested)", 160.0, 50)],
    }

    fake_quotes = {
        "AK-47 | Slate (Field-Tested)": {
            "prices": {"BUFF": 126.0, "YOUPIN": 127.0, "C5": 132.0},
            "best_buy_platform": "BUFF",
            "best_buy_price": 126.0,
            "best_sell_in_platform": "C5",
            "best_sell_in_price": 132.0,
            "best_sell_in_net": round(132.0 * 0.98, 2),
            "best_sell_out_platform": "C5",
            "best_sell_out_price": 132.0,
            "best_sell_out_net": round(132.0 * 0.98 * 0.99, 2),
        },
        "Clutch Case": {
            "prices": {"BUFF": 14.0, "YOUPIN": 15.5, "C5": 15.0},
            "best_buy_platform": "BUFF",
            "best_buy_price": 14.0,
            "best_sell_in_platform": "YOUPIN",
            "best_sell_in_price": 15.5,
            "best_sell_in_net": round(15.5 * 0.98, 2),
            "best_sell_out_platform": "YOUPIN",
            "best_sell_out_price": 15.5,
            "best_sell_out_net": round(15.5 * 0.98 * 0.99, 2),
        },
        "AK-47 | Redline (Field-Tested)": {
            "prices": {"BUFF": 150.0, "YOUPIN": 160.0, "C5": 162.0},
            "best_buy_platform": "BUFF",
            "best_buy_price": 150.0,
            "best_sell_in_platform": "C5",
            "best_sell_in_price": 162.0,
            "best_sell_in_net": round(162.0 * 0.98, 2),
            "best_sell_out_platform": "C5",
            "best_sell_out_price": 162.0,
            "best_sell_out_net": round(162.0 * 0.98 * 0.99, 2),
        },
    }
    monkeypatch.setattr(rd, "_three_platform_quote_book", lambda ids, fb, fetch_live=False: {k: fake_quotes[k] for k in ids if k in fake_quotes})
    monkeypatch.setattr(ap, "_prepare_panel_data", lambda g: {"dates": [d0]})
    monkeypatch.setattr(ap, "_fit_engines_as_of", lambda panel, as_of, h, eng: {})
    monkeypatch.setattr(
        ap,
        "_score_universe",
        lambda bundle, panel, as_of: {
            "Clutch Case": {
                "p_up": 0.72, "p_lr": 0.70, "p_hgb": 0.73, "p_et": 0.73,
                "edge": 0.14, "exp_ret": 0.08, "vol": 0.03, "driver": "箱子吸筹", "features": [0.1] * 17,
            },
            "AK-47 | Redline (Field-Tested)": {
                "p_up": 0.75, "p_lr": 0.74, "p_hgb": 0.76, "p_et": 0.75,
                "edge": 0.16, "exp_ret": 0.09, "vol": 0.025, "driver": "威科夫承接", "features": [0.2] * 17,
            },
        },
    )

    snap = rd.generate_real_tickets(grouped=grouped, path=ledger)
    pts = snap["pending_tickets"]
    # 1) Cross-platform SELL ticket: bought on BUFF @100, routed to C5 @132
    sell_ts = [t for t in pts if t["action"] == "SELL"]
    assert len(sell_ts) == 1
    assert sell_ts[0]["platform"] == "C5"
    assert sell_ts[0]["origin_platform"] == "BUFF"

    # 2) BUY tickets respect BUFF == ¥0 balance (never assign BUFF!) and cover both sub50 and t100_300 tiers
    buy_ts = [t for t in pts if t["action"] == "BUY"]
    assert len(buy_ts) == 2
    assert all(t["platform"] != "BUFF" for t in buy_ts)
    tiers = {t["price_tier"] for t in buy_ts}
    assert tiers == {"sub50", "t100_300"}
    redline_t = next(t for t in buy_ts if t["item_id"] == "AK-47 | Redline (Field-Tested)")
    assert redline_t["platform"] == "YOUPIN"
    assert "网易 BUFF 现价更低" in redline_t["cross_hint"]
    assert len(redline_t["entry_features"]) == 17


def test_csv_import_and_17d_feedback_to_auto_optimizer(tmp_path: Path) -> None:
    from cs_quant.auto_optimizer import compute_direction_weights_from_journal
    from cs_quant.real_desk import clear_pending_tickets, import_holdings_csv, sell_holding_manual
    from cs_quant.trade_journal import append_journal_entries

    ledger = tmp_path / "csv_accounts.json"
    jpath = tmp_path / "journal.jsonl"
    old_day = (date.today() - timedelta(days=12)).isoformat()
    csv_raw = (
        "平台,饰品,数量,买入价,买入日,备注\n"
        f"悠悠有品,AK-47 | Redline (Field-Tested),2,150.00,{old_day},底仓\n"
        f"C5GAME,Clutch Case,10,12.50,{old_day},箱子\n"
    )
    snap = import_holdings_csv(csv_raw, path=ledger)
    assert snap["imported_count"] == 2
    assert len(snap["holdings"]) == 2
    assert snap["summary"]["total_deposited"] == 2 * 150.0 + 10 * 12.5

    # Attach 17-dim entry_analysis to first holding and sell cross-platform on C5 into temp journal
    acc = load_real_accounts(ledger)
    acc["holdings"][0]["entry_analysis"] = {"p_lr": 0.48, "p_hgb": 0.82, "p_et": 0.78, "p_up": 0.69}
    acc["holdings"][0]["entry_features"] = [0.15] * 17
    acc["tickets"].append({"ticket_id": "tmp1", "action": "BUY", "item_id": "X", "platform": "C5", "suggested_price": 10, "qty": 1, "status": "PENDING"})
    save_real_accounts(acc, ledger)
    assert clear_pending_tickets(path=ledger)["summary"]["pending_ticket_count"] == 0

    lot_id = acc["holdings"][0]["lot_id"]
    snap_sold = sell_holding_manual(lot_id, 185.0, actual_platform="C5", path=ledger, journal_path=jpath)
    assert snap_sold["balances"]["C5"] == round(185.0 * 2 * 0.98, 2)

    # Seed additional live_autopilot + real_desk_live + sim_replay samples (sim_replay must be ignored)
    extra = []
    for i in range(11):
        extra.append(
            {
                "account_mode": "real_desk_live" if i % 2 == 0 else "live_autopilot",
                "action": "SELL",
                "item_id": f"Item_{i}",
                "exec_date": f"2026-12-{(i % 20) + 1:02d}",
                "hold_days": 8,
                "label_win": 1,
                "net_return": 0.06,
                "entry_analysis": {"p_lr": 0.51, "p_hgb": 0.84, "p_et": 0.79},
            }
        )
    extra.append(
        {
            "account_mode": "sim_replay",
            "action": "SELL",
            "item_id": "Ignored_Sim",
            "exec_date": "2026-12-25",
            "hold_days": 10,
            "label_win": 0,
            "net_return": -0.2,
            "entry_analysis": {"p_lr": 0.9, "p_hgb": 0.9, "p_et": 0.9},
        }
    )
    append_journal_entries(extra, journal_path=jpath)

    fb = compute_direction_weights_from_journal(journal_path=jpath, min_samples=10)
    assert fb["sample_count"] == 12  # 1 real sell + 11 extra (sim_replay excluded!)
    assert fb["real_desk_samples"] == 7
    assert fb["autopilot_samples"] == 5
    assert fb["status"] in {"accepted", "kept_previous_no_gain"}
