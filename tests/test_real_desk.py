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
