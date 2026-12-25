from __future__ import annotations

import threading
from pathlib import Path

from cs_quant.paper_trading import place_paper_order, reset_account
from cs_quant.security import check_write_access


def test_cross_site_origin_rejected(monkeypatch) -> None:
    monkeypatch.delenv("CS_QUANT_API_TOKEN", raising=False)
    ok, status, _ = check_write_access({"Origin": "https://evil.example", "Host": "127.0.0.1:8765"})
    assert (ok, status) == (False, 403)
    ok, status, _ = check_write_access({"Origin": "http://127.0.0.1:8765", "Host": "127.0.0.1:8765"})
    assert ok is True
    # 无 Origin（curl / 脚本）在未设置 Token 时放行
    assert check_write_access({"Host": "127.0.0.1:8765"})[0] is True


def test_token_required_when_configured(monkeypatch) -> None:
    monkeypatch.setenv("CS_QUANT_API_TOKEN", "s3cret")
    assert check_write_access({"Host": "h"})[1] == 401
    assert check_write_access({"Host": "h", "X-API-Token": "bad"})[1] == 401
    assert check_write_access({"Host": "h", "X-API-Token": "s3cret"})[0] is True
    assert check_write_access({"Host": "h", "Authorization": "Bearer s3cret"})[0] is True


def test_concurrent_paper_orders_do_not_lose_updates(tmp_path: Path) -> None:
    from datetime import date

    ledger = tmp_path / "paper.json"
    reset_account(initial_capital=1_000_000.0, platform="buff", max_single_position=1.0, ledger_path=ledger)

    def _buy(i: int) -> None:
        place_paper_order(
            item_id=f"Item_{i}",
            side="BUY",
            price=100.0,
            qty=1.0,
            order_date=date(2026, 12, 25),
            ledger_path=ledger,
        )

    threads = [threading.Thread(target=_buy, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    import json

    acc = json.loads(ledger.read_text(encoding="utf-8"))
    assert len(acc["positions"]) == 12
    assert len(acc["orders"]) == 12
