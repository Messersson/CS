"""只读 HTTP 路由处理器：统一暴露 `hybrid_50_50` 排名、3 层市场情绪与 `TargetPortfolio` 快照。

全部从本地原子 JSON 快照读取（毫秒级响应、零重训阻塞、绝不触发真实下单）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import DATA_DIR
from .hybrid_live import (
    HYBRID_LIVE_FILE,
    TARGET_PORTFOLIO_FILE,
    load_hybrid_live_latest,
)
from .market_sentiment import SENTIMENT_LATEST_FILE

UPSTREAM_SENTIMENT_FILE = DATA_DIR / "upstream_sentiment_latest.json"
HYBRID_BENCHMARK_FILE = DATA_DIR / "ultimate_hybrid_benchmark.json"
REGIME_REPORT_FILE = DATA_DIR / "regime_evaluation_report.json"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def get_hybrid_latest_payload(*, top_n: int = 50, min_price: float = 0.0, max_price: float | None = None) -> dict[str, Any]:
    snap = load_hybrid_live_latest(HYBRID_LIVE_FILE)
    if not snap:
        return {"available": False, "reason": "hybrid_live_snapshot_missing"}
    rows = snap.get("rankings") or []
    filtered = []
    for r in rows:
        px = float(r.get("last_price", 0.0))
        if px < min_price:
            continue
        if max_price is not None and px > max_price:
            continue
        filtered.append(r)
        if len(filtered) >= max(1, min(701, int(top_n))):
            break
    return {
        "available": True,
        "engine": snap.get("engine"),
        "as_of_date": snap.get("as_of_date"),
        "generated_at": snap.get("generated_at"),
        "neural_available": snap.get("neural_available"),
        "neural_as_of_date": snap.get("neural_as_of_date"),
        "weights": snap.get("weights"),
        "sentiment_context": snap.get("sentiment_context"),
        "items_scored": snap.get("items_scored"),
        "tier_counts": snap.get("tier_counts"),
        "rankings": filtered,
        "benchmark_summary": (_read_json(HYBRID_BENCHMARK_FILE) or {}).get("best_mix_by_liq_ic"),
    }


def get_sentiment_latest_payload() -> dict[str, Any]:
    l3 = _read_json(SENTIMENT_LATEST_FILE)
    cnn7 = _read_json(UPSTREAM_SENTIMENT_FILE)
    reg = _read_json(REGIME_REPORT_FILE)
    regime_summary = None
    if reg:
        rb = reg.get("regime_breakdown", {}).get("regime_dual_bull35") or {}
        regime_summary = {
            "model": "regime_dual_bull35",
            "aligned_rows": reg.get("aligned_rows"),
            "ALL": rb.get("ALL"),
            "BULL": rb.get("BULL"),
            "NEUTRAL": rb.get("NEUTRAL"),
            "BEAR": rb.get("BEAR"),
            "paired_14d_honest_live": reg.get("paired_14d_honest_live"),
        }
    return {
        "available": bool(l3 or cnn7 or regime_summary),
        "three_layer": l3,
        "cnn7_upstream": cnn7,
        "regime_report": regime_summary,
    }


def get_target_portfolio_latest_payload() -> dict[str, Any]:
    tp = _read_json(TARGET_PORTFOLIO_FILE)
    if not tp:
        return {"available": False, "reason": "target_portfolio_missing"}
    return {"available": True, **tp}
