"""统一量化模型训练数据留存清单（Inventory & Manifest）。

将项目全部 6 类持续积累的真实训练数据源汇总到一份轻量健康清单
（``data/training_manifest.json``），供：
  - 每 30 分钟 ``auto_sync.py`` 自动刷新检查；
  - 每 2 周 ``auto_optimizer.py`` 递归自优化记录训练样本来源与到期情况；
  - ``GET /api/tracker/retention`` 实时展示各数据源规模、时间跨度与保留策略。

严禁虚构或填充样本数；全部计数直接统计本地真实文件。
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .config import DATA_DIR
from .forecast_history_30m import HISTORY_30M_FILE, get_30m_history_summary
from .market_boards import BOARDS_HISTORY_FILE, evaluate_board_forecasts
from .platform_compare import PLATFORM_QUOTES_HISTORY_FILE, get_platform_quotes_history_summary

MANIFEST_FILE = DATA_DIR / "training_manifest.json"
TRADE_JOURNAL_FILE = DATA_DIR / "ai_trade_journal.jsonl"
FORECAST_LEDGER_FILE = DATA_DIR / "forecast_ledger.jsonl"
REAL_14D_FILE = DATA_DIR / "real_market_14d.jsonl"
PAIRED_14D_FILE = DATA_DIR / "paired_14d_dataset.json"
SNAPSHOTS_FILE = DATA_DIR / "steamdt_snapshots.jsonl"
DIRECTION_PREDS_FILE = DATA_DIR / "direction_predictions.jsonl"
MODEL_EXPERIMENTS_FILE = DATA_DIR / "model_experiments.jsonl"
CALIBRATION_STATE_FILE = DATA_DIR / "calibration_state.json"
MARKET_DB_FILE = DATA_DIR / "market.sqlite3"


def _jsonl_stats(path: Path, date_field: str = "date") -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "rows": 0, "size_kb": 0.0, "date_min": "", "date_max": ""}
    rows = 0
    d_min = ""
    d_max = ""
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            rows += 1
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    dv = str(obj.get(date_field) or obj.get("exec_date") or obj.get("forecast_date") or obj.get("captured_at") or "")[:10]
                    if len(dv) == 10:
                        if not d_min or dv < d_min:
                            d_min = dv
                        if not d_max or dv > d_max:
                            d_max = dv
            except json.JSONDecodeError:
                continue
    except OSError:
        pass
    return {
        "exists": True,
        "rows": rows,
        "size_kb": round(path.stat().st_size / 1024.0, 1),
        "date_min": d_min,
        "date_max": d_max,
    }


def build_training_data_inventory(*, save_manifest: bool = False) -> dict[str, Any]:
    """统计并汇总全部 6 类用于自动模型训练升级的真实数据留存状态。"""
    real_14d = _jsonl_stats(REAL_14D_FILE, "date")
    ledger = _jsonl_stats(FORECAST_LEDGER_FILE, "forecast_date")
    journal = _jsonl_stats(TRADE_JOURNAL_FILE, "exec_date")
    snaps = _jsonl_stats(SNAPSHOTS_FILE, "captured_at")
    dir_preds = _jsonl_stats(DIRECTION_PREDS_FILE, "as_of")
    exps = _jsonl_stats(MODEL_EXPERIMENTS_FILE, "as_of")
    cal_kb = round(CALIBRATION_STATE_FILE.stat().st_size / 1024.0, 1) if CALIBRATION_STATE_FILE.exists() else 0.0
    cal_active = 0
    if CALIBRATION_STATE_FILE.exists():
        try:
            cal_obj = json.loads(CALIBRATION_STATE_FILE.read_text(encoding="utf-8"))
            cal_active = len((cal_obj.get("active") or {}) if isinstance(cal_obj, dict) else {})
        except (OSError, json.JSONDecodeError):
            cal_active = 0
    db_kb = round(MARKET_DB_FILE.stat().st_size / 1024.0, 1) if MARKET_DB_FILE.exists() else 0.0
    db_rows = 0
    if MARKET_DB_FILE.exists():
        import sqlite3

        try:
            conn = sqlite3.connect(f"file:{MARKET_DB_FILE}?mode=ro", uri=True, timeout=1.5)
            try:
                db_rows = int(conn.execute("SELECT COUNT(*) FROM kline_daily").fetchone()[0])
            finally:
                conn.close()
        except sqlite3.Error:
            db_rows = 0
    paired_kb = round(PAIRED_14D_FILE.stat().st_size / 1024.0, 1) if PAIRED_14D_FILE.exists() else 0.0

    h30m = get_30m_history_summary(path=HISTORY_30M_FILE)
    boards = evaluate_board_forecasts(path=BOARDS_HISTORY_FILE)
    spreads = get_platform_quotes_history_summary(path=PLATFORM_QUOTES_HISTORY_FILE)

    sources = [
        {
            "key": "real_market_14d",
            "label": "真实行情滚动库",
            "file": "data/real_market_14d.jsonl",
            "rows": real_14d["rows"],
            "size_kb": real_14d["size_kb"],
            "date_min": real_14d["date_min"],
            "date_max": real_14d["date_max"],
            "retention": "滚动 14 天+（配对库 " + f"{paired_kb:.0f} KB" + "）",
            "fed_to_optimizer": True,
        },
        {
            "key": "forecast_ledger",
            "label": "主预测台账（误差闭环）",
            "file": "data/forecast_ledger.jsonl",
            "rows": ledger["rows"],
            "size_kb": ledger["size_kb"],
            "date_min": ledger["date_min"],
            "date_max": ledger["date_max"],
            "retention": "滚动 ≥14 天",
            "fed_to_optimizer": True,
        },
        {
            "key": "forecast_30m",
            "label": "每 30 分钟重预测曲线",
            "file": "data/forecast_30m_history.jsonl",
            "rows": h30m["total_curves"],
            "size_kb": h30m["size_kb"],
            "date_min": h30m["date_min"],
            "date_max": h30m["date_max"],
            "retention": f"滚动 {h30m['retention_days']} 天（{h30m['slot_count']} 槽位）",
            "fed_to_optimizer": True,
        },
        {
            "key": "market_boards",
            "label": "五大榜单真实 vs 预测7天",
            "file": "data/market_boards_history.jsonl",
            "rows": boards["archived_days"],
            "size_kb": round(BOARDS_HISTORY_FILE.stat().st_size / 1024.0, 1) if BOARDS_HISTORY_FILE.exists() else 0.0,
            "date_min": "",
            "date_max": "",
            "retention": f"滚动 {boards['retention_days']} 天（到期 {boards['matured_pairs']} 组）",
            "fed_to_optimizer": True,
        },
        {
            "key": "platform_spreads",
            "label": "多平台实时价差时序",
            "file": "data/platform_quotes_history.jsonl",
            "rows": spreads["snapshots"],
            "size_kb": spreads["size_kb"],
            "date_min": spreads["date_min"],
            "date_max": spreads["date_max"],
            "retention": f"滚动 {spreads['retention_days']} 天（{spreads['unique_items']} 品）",
            "fed_to_optimizer": True,
        },
        {
            "key": "ai_trade_journal",
            "label": "AI 托管交易与 17 维特征",
            "file": "data/ai_trade_journal.jsonl",
            "rows": journal["rows"],
            "size_kb": journal["size_kb"],
            "date_min": journal["date_min"],
            "date_max": journal["date_max"],
            "retention": "永久保留（不自动删除）",
            "fed_to_optimizer": True,
        },
        {
            "key": "steamdt_snapshots",
            "label": "SteamDT 盘中快照",
            "file": "data/steamdt_snapshots.jsonl",
            "rows": snaps["rows"],
            "size_kb": snaps["size_kb"],
            "date_min": snaps["date_min"],
            "date_max": snaps["date_max"],
            "retention": "持续追加",
            "fed_to_optimizer": True,
        },
        {
            "key": "direction_predictions",
            "label": "在线方向概率台账（监控）",
            "file": "data/direction_predictions.jsonl",
            "rows": dir_preds["rows"],
            "size_kb": dir_preds["size_kb"],
            "date_min": dir_preds["date_min"],
            "date_max": dir_preds["date_max"],
            "retention": "滚动 180 天",
            "fed_to_optimizer": True,
        },
        {
            "key": "model_experiments",
            "label": "模型拟合与校准实验日志",
            "file": "data/model_experiments.jsonl",
            "rows": exps["rows"],
            "size_kb": exps["size_kb"],
            "date_min": exps["date_min"],
            "date_max": exps["date_max"],
            "retention": "持续追加",
            "fed_to_optimizer": True,
        },
        {
            "key": "calibration_state",
            "label": "校准器版本状态（冠军门控）",
            "file": "data/calibration_state.json",
            "rows": cal_active,
            "size_kb": cal_kb,
            "date_min": "",
            "date_max": "",
            "retention": "保留最近 50 版",
            "fed_to_optimizer": True,
        },
        {
            "key": "pit_market_db",
            "label": "SQLite PIT 时序主库",
            "file": "data/market.sqlite3",
            "rows": db_rows,
            "size_kb": db_kb,
            "date_min": "",
            "date_max": "",
            "retention": "永久追加（WAL）",
            "fed_to_optimizer": True,
        },
    ]

    total_kb = round(sum(float(s["size_kb"]) for s in sources) + paired_kb, 1)
    manifest = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_size_kb": total_kb,
        "source_count": len(sources),
        "sources": sources,
        "boards_tracking": boards,
        "history_30m_summary": h30m,
        "platform_spreads_summary": spreads,
    }
    if save_manifest:
        try:
            MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = MANIFEST_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(MANIFEST_FILE)
        except OSError:
            pass
    return manifest
