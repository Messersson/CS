from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from cs_quant.forecast_history_30m import (
    get_30m_forecast_history,
    prune_30m_history,
    record_30m_forecast_snapshot,
    slot_30m_key,
)


def test_slot_30m_key_rounds_down() -> None:
    dt1 = datetime(2026, 12, 25, 14, 17, 55, tzinfo=timezone.utc)
    dt2 = datetime(2026, 12, 25, 14, 49, 10, tzinfo=timezone.utc)
    assert slot_30m_key(dt1) == "2026-12-25T14:00Z"
    assert slot_30m_key(dt2) == "2026-12-25T14:30Z"


def test_record_dedup_history_and_prune(tmp_path: Path) -> None:
    hfile = tmp_path / "h30m.jsonl"
    pts = [{"step": 1, "date": "2026-12-26", "price": 101.0}, {"step": 2, "date": "2026-12-27", "price": 102.5}]
    t_old = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    now_aligned = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    slot_start = now_aligned.replace(minute=0 if now_aligned.minute < 30 else 30)
    t1 = slot_start - timedelta(minutes=60)
    t2 = slot_start - timedelta(minutes=30)

    assert record_30m_forecast_snapshot(
        item_id="AK-47 | Redline (Field-Tested)", model_id="direct_ridge",
        as_of_date="2026-11-01", last_price=100.0, points=pts, horizon=14, recorded_at=t_old, path=hfile
    ) is True
    assert record_30m_forecast_snapshot(
        item_id="AK-47 | Redline (Field-Tested)", model_id="direct_ridge",
        as_of_date="2026-12-25", last_price=100.0, points=pts, horizon=14, recorded_at=t1, path=hfile
    ) is True
    # Duplicate in same 30m slot is skipped
    assert record_30m_forecast_snapshot(
        item_id="AK-47 | Redline (Field-Tested)", model_id="direct_ridge",
        as_of_date="2026-12-25", last_price=100.0, points=pts, horizon=14, recorded_at=t1 + timedelta(minutes=5), path=hfile
    ) is False
    # Next 30m slot is preserved alongside previous curve
    assert record_30m_forecast_snapshot(
        item_id="AK-47 | Redline (Field-Tested)", model_id="direct_ridge",
        as_of_date="2026-12-25", last_price=100.8, points=pts, horizon=14, recorded_at=t2, path=hfile
    ) is True

    hist = get_30m_forecast_history("AK-47 | Redline (Field-Tested)", limit=10, horizon=14, path=hfile)
    assert len(hist) == 3
    assert hist[-1]["last_price"] == 100.8

    pruned = prune_30m_history(retention_days=14, path=hfile)
    assert pruned["pruned"] == 1
    assert pruned["kept"] == 2
