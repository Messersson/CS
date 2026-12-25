"""AI 真实交易训练数据档案（Permanent Trade & Decision Journal）。

按真实市场行情永久记录每一笔 AI 买入/卖出的：
  - 信号日与真实成交日、饰品名称与品类、原始市场价格与实际成交价、OHLC 盘口快照；
  - 决策当时的 **完整买入分析与原因**（概率拆分 `p_lr/p_hgb/p_et`、期望收益、波动率、
    资金权重、盈亏平衡涨幅、主要驱动因子）；
  - 决策当时的 **17 维黄金特征向量**（严格无前视，供后期模型重训直接使用）；
  - 平仓卖出时的 **真实市场盈亏、净收益率、扣提现费结果、胜负标签**（每条 SELL 记录
    均自带入场时的 `entry_features` 与 `entry_analysis`，构成完整自包含 `(X, y)` 训练样本！）。

仅记录真实 SteamDT 市场数据；合成单测数据绝不污染训练档案。
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from .config import DATA_DIR
from .direction_model import FEATURE_NAMES_DIR


DEFAULT_JOURNAL_FILE = DATA_DIR / "ai_trade_journal.jsonl"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dedupe_key(rec: dict[str, Any]) -> str:
    return "|".join(
        [
            str(rec.get("account_mode", "")),
            str(rec.get("engine", "")),
            str(rec.get("action", "")),
            str(rec.get("signal_date", "")),
            str(rec.get("exec_date", "")),
            str(rec.get("item_id", "")),
            str(rec.get("qty", "")),
            str(rec.get("exit_reason", "")),
        ]
    )


def _load_all_raw(journal_path: Path = DEFAULT_JOURNAL_FILE) -> list[dict[str, Any]]:
    if not journal_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with journal_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return rows


def append_journal_entries(
    entries: list[dict[str, Any]],
    *,
    journal_path: Path = DEFAULT_JOURNAL_FILE,
) -> dict[str, int]:
    """幂等追加真实交易记录至 JSONL 档案，避免同一次演练重复膨胀。"""
    if not entries:
        return {"appended": 0, "skipped_duplicates": 0}
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    existing_keys = {_dedupe_key(r) for r in _load_all_raw(journal_path)}
    appended = 0
    skipped = 0
    with journal_path.open("a", encoding="utf-8") as fh:
        for raw in entries:
            rec = dict(raw)
            rec.setdefault("event_id", uuid.uuid4().hex[:12])
            rec.setdefault("recorded_at", _now_iso())
            rec.setdefault("schema_version", "1.0")
            rec.setdefault("feature_names", list(FEATURE_NAMES_DIR))
            k = _dedupe_key(rec)
            if k in existing_keys:
                skipped += 1
                continue
            existing_keys.add(k)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            appended += 1
    return {"appended": appended, "skipped_duplicates": skipped}


def load_trade_journal(
    *,
    action: str | None = None,
    account_mode: str | None = None,
    item_id: str | None = None,
    limit: int = 120,
    journal_path: Path = DEFAULT_JOURNAL_FILE,
) -> list[dict[str, Any]]:
    rows = _load_all_raw(journal_path)
    out: list[dict[str, Any]] = []
    act_u = (action or "").strip().upper()
    mode_l = (account_mode or "").strip().lower()
    item_q = (item_id or "").strip().lower()
    for r in rows:
        if act_u and str(r.get("action", "")).upper() != act_u:
            continue
        if mode_l and str(r.get("account_mode", "")).lower() != mode_l:
            continue
        if item_q and item_q not in str(r.get("item_id", "")).lower():
            continue
        out.append(r)
    out.sort(key=lambda r: (str(r.get("exec_date", "")), str(r.get("recorded_at", ""))), reverse=True)
    return out[: max(1, min(limit, 2000))]


def trade_journal_stats(journal_path: Path = DEFAULT_JOURNAL_FILE) -> dict[str, Any]:
    rows = _load_all_raw(journal_path)
    buys = [r for r in rows if r.get("action") == "BUY"]
    sells = [r for r in rows if r.get("action") == "SELL"]
    paired = [r for r in sells if r.get("entry_features") and r.get("net_return") is not None]
    items = sorted({str(r.get("item_id", "")) for r in rows if r.get("item_id")})
    dates = sorted(str(r.get("exec_date", "")) for r in rows if r.get("exec_date"))
    wins = [r for r in sells if float(r.get("net_pnl", 0.0)) > 0]
    net_rets = [float(r["net_return"]) for r in sells if r.get("net_return") is not None]
    size_bytes = journal_path.stat().st_size if journal_path.exists() else 0
    return {
        "file_path": str(journal_path.name),
        "file_size_kb": round(size_bytes / 1024.0, 1),
        "total_records": len(rows),
        "buy_records": len(buys),
        "sell_records": len(sells),
        "training_ready_samples": len(paired),
        "distinct_items": len(items),
        "date_start": dates[0] if dates else None,
        "date_end": dates[-1] if dates else None,
        "sell_win_rate": round(len(wins) / len(sells), 4) if sells else None,
        "avg_sell_net_return": round(mean(net_rets), 4) if net_rets else None,
    }


def export_trade_journal_csv(
    *,
    action: str | None = None,
    account_mode: str | None = None,
    journal_path: Path = DEFAULT_JOURNAL_FILE,
) -> str:
    """导出展平后的训练集 CSV（含 17 维黄金特征列 + 真实成交结果标签）。"""
    rows = load_trade_journal(action=action, account_mode=account_mode, limit=2000, journal_path=journal_path)
    base_cols = [
        "event_id",
        "recorded_at",
        "account_mode",
        "engine",
        "platform",
        "action",
        "lot_id",
        "item_id",
        "item_segment",
        "signal_date",
        "exec_date",
        "exec_price_basis",
        "raw_market_price",
        "exec_price",
        "qty",
        "notional",
        "trade_fee",
        "slippage_fee",
        "unlock_date",
        "p_up",
        "p_lr",
        "p_hgb",
        "p_et",
        "edge",
        "exp_ret",
        "vol_30d",
        "confidence_threshold",
        "portfolio_weight_pct",
        "buy_reason",
        "driver",
        "entry_date",
        "entry_raw_price",
        "hold_days",
        "exit_reason",
        "gross_return",
        "net_pnl",
        "net_return",
        "label_win",
    ]
    feat_cols = [f"feat_{name}" for name in FEATURE_NAMES_DIR]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(base_cols + feat_cols)
    for r in reversed(rows):
        analysis = r.get("buy_analysis") or r.get("entry_analysis") or {}
        feats = r.get("features") or r.get("entry_features") or []
        line = [
            r.get("event_id", ""),
            r.get("recorded_at", ""),
            r.get("account_mode", ""),
            r.get("engine", ""),
            r.get("platform", ""),
            r.get("action", ""),
            r.get("lot_id", ""),
            r.get("item_id", ""),
            r.get("item_segment", ""),
            r.get("signal_date", ""),
            r.get("exec_date", ""),
            r.get("exec_price_basis", ""),
            r.get("raw_market_price", ""),
            r.get("exec_price", ""),
            r.get("qty", ""),
            r.get("notional", ""),
            r.get("trade_fee", ""),
            r.get("slippage_fee", ""),
            r.get("unlock_date", ""),
            analysis.get("p_up", r.get("p_up", "")),
            analysis.get("p_lr", ""),
            analysis.get("p_hgb", ""),
            analysis.get("p_et", ""),
            analysis.get("edge", ""),
            analysis.get("exp_ret", ""),
            analysis.get("vol_30d", ""),
            analysis.get("confidence_threshold", ""),
            analysis.get("portfolio_weight_pct", ""),
            r.get("buy_reason", ""),
            analysis.get("driver", ""),
            r.get("entry_date", ""),
            r.get("entry_raw_price", ""),
            r.get("hold_days", ""),
            r.get("exit_reason", ""),
            r.get("gross_return", ""),
            r.get("net_pnl", ""),
            r.get("net_return", ""),
            r.get("label_win", ""),
        ]
        feat_vals = [feats[i] if i < len(feats) else "" for i in range(len(FEATURE_NAMES_DIR))]
        writer.writerow(line + feat_vals)
    return buf.getvalue()


def export_trade_journal_jsonl(
    *,
    action: str | None = None,
    account_mode: str | None = None,
    journal_path: Path = DEFAULT_JOURNAL_FILE,
) -> str:
    rows = load_trade_journal(action=action, account_mode=account_mode, limit=2000, journal_path=journal_path)
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in reversed(rows)) + ("\n" if rows else "")
