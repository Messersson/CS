"""模型治理：实时方向预测台账、在线校准监控、冠军-挑战者对比与训练实验记录。

为什么需要这个模块：
  - 离线 holdout 上的 Brier / ECE 只能说明「训练那一刻」校准器是否有效；上线后市场状态
    会漂移（例如从 bear 切到 bull），必须用**真实到期结果**持续监控模型输出的概率是否
    仍然可信，这就是模型治理 / calibration monitoring。
  - 顶级量化系统会同时跑「冠军模型（生产）」与「挑战者（原始分、子模型、气候基准）」，
    用同一批到期样本做配对比较（Brier 差 + 配对 t 检验），只有挑战者在统计上显著更优
    且样本足够时才触发重新校准/晋级，而不是凭感觉频繁调参。
  - 每次实盘拟合/校准都写入实验记录（JSONL），便于回溯「某天用的哪版权重、哪版校准、
    样本量多少、holdout 指标如何」。

本模块只读写 JSONL 文件，不发起网络请求，也不改动任何交易账户。
"""

from __future__ import annotations

import json
import math
import os
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Mapping, Sequence

from .config import DATA_DIR
from .probability_calibration import brier_score, expected_calibration_error

DEFAULT_DIRECTION_LEDGER = DATA_DIR / "direction_predictions.jsonl"
DEFAULT_EXPERIMENT_LOG = DATA_DIR / "model_experiments.jsonl"
DEFAULT_RETENTION_DAYS = 180
DEFAULT_WINDOW_DAYS = 90
#: 冠军-挑战者对比与晋级建议所需的最小到期样本量（横截面同日样本高度相关，门槛按行数粗设）。
CHAMPION_CHALLENGER_MIN_N = 200
PROMOTION_P_VALUE = 0.05
_EXPERIMENT_KEEP = 500

#: 生产概率列（冠军）与挑战者列。
_PROB_COLUMNS: tuple[tuple[str, str], ...] = (
    ("champion", "p_up"),
    ("raw", "p_up_raw"),
    ("lr", "p_lr"),
    ("hgb", "p_hgb"),
    ("et", "p_et"),
)
_MODEL_LABELS: dict[str, str] = {
    "champion": "生产概率（校准后）",
    "raw": "原始集成分（未校准）",
    "lr": "逻辑回归子模型",
    "hgb": "梯度提升树子模型",
    "et": "极端随机树子模型",
    "climatology": "气候基准（历史上涨率）",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_date(value: Any) -> date | None:
    if isinstance(value, date):
        return value
    text = str(value or "").strip()[:10]
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _to_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _atomic_write_lines(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{uuid.uuid4().hex[:6]}")
    with tmp.open("w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line.rstrip("\n") + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 1) 实时方向预测台账
# ---------------------------------------------------------------------------


def load_direction_predictions(
    path: Path = DEFAULT_DIRECTION_LEDGER,
    *,
    since: date | None = None,
    until: date | None = None,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            d = _parse_iso_date(row.get("as_of"))
            if d is None:
                continue
            if since is not None and d < since:
                continue
            if until is not None and d > until:
                continue
            out.append(row)
    return out


def record_direction_predictions(
    rows: Sequence[Mapping[str, Any]],
    *,
    as_of_date: str | date,
    horizon: int,
    engine: str,
    path: Path = DEFAULT_DIRECTION_LEDGER,
    source: str = "live_autopilot",
    retention_days: int = DEFAULT_RETENTION_DAYS,
) -> int:
    """把某交易日打分的全部标的（全横截面，而非仅 TopN）写入实时预测台账。

    去重键：``(as_of, item_id, horizon, engine, source)``，同一天重复 step 不会重复记账；
    校准监控必须记录全横截面，否则只记录被选中的 TopN 会引入选择偏差。
    返回本次新增写入的行数。
    """
    as_of = _parse_iso_date(as_of_date)
    if as_of is None or not rows:
        return 0
    as_of_iso = as_of.isoformat()
    h = int(horizon)
    eng = str(engine or "").strip() or "unknown"
    src = str(source or "live").strip() or "live"

    existing: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                key = (
                    f"{row.get('as_of')}|{row.get('item_id')}|{row.get('horizon')}|"
                    f"{row.get('engine')}|{row.get('source')}"
                )
                existing[key] = row

    added = 0
    for raw in rows:
        if not isinstance(raw, Mapping):
            continue
        iid = str(raw.get("item_id") or "").strip()
        if not iid:
            continue
        key = f"{as_of_iso}|{iid}|{h}|{eng}|{src}"
        if key in existing:
            continue
        p_up = _to_float(raw.get("p_up"))
        if p_up is None:
            continue
        rec: dict[str, Any] = {
            "as_of": as_of_iso,
            "prediction_id": key,
            "model_version": raw.get('model_version'),
            "maturity_date": (as_of + timedelta(days=h)).isoformat(),
            "item_id": iid,
            "horizon": h,
            "engine": eng,
            "source": src,
            "p_up": round(p_up, 5),
            "p_up_raw": round(_to_float(raw.get("p_up_raw")) or p_up, 5),
            "p_lr": _to_float(raw.get("p_lr")),
            "p_hgb": _to_float(raw.get("p_hgb")),
            "p_et": _to_float(raw.get("p_et")),
            "edge": _to_float(raw.get("edge")),
            "exp_ret": _to_float(raw.get("exp_ret")),
            "method": str(raw.get("calibration_method") or "none"),
            "regime": str(raw.get("regime") or "unknown"),
            "breadth_regime": str(raw.get("breadth_regime") or "unknown"),
            "anchor": _to_float(raw.get("anchor_price")),
            "created_at": _now_iso(),
        }
        existing[key] = rec
        added += 1

    if added == 0 and not existing:
        return 0
    if added == 0:
        return 0

    cutoff = as_of - timedelta(days=max(1, int(retention_days)))
    kept: list[dict[str, Any]] = []
    for row in existing.values():
        d = _parse_iso_date(row.get("as_of"))
        if d is not None and d >= cutoff:
            kept.append(row)
    kept.sort(key=lambda r: (str(r.get("as_of")), str(r.get("item_id"))))
    _atomic_write_lines(path, [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in kept])
    return added


# ---------------------------------------------------------------------------
# 2) 在线校准监控 + 冠军/挑战者对比
# ---------------------------------------------------------------------------


def _build_actual_lookup(
    grouped: Mapping[str, Sequence[Any]] | None,
    actual_index: Mapping[str, Mapping[Any, float]] | None,
) -> dict[str, dict[date, float]]:
    lookup: dict[str, dict[date, float]] = {}
    if actual_index:
        for iid, series in actual_index.items():
            inner: dict[date, float] = {}
            for k, v in (series or {}).items():
                d = _parse_iso_date(k)
                px = _to_float(v)
                if d is not None and px is not None and px > 0:
                    inner[d] = px
            if inner:
                lookup[str(iid)] = inner
    if grouped:
        for iid, recs in grouped.items():
            if iid in lookup:
                continue
            inner = {}
            for r in recs or []:
                d = _parse_iso_date(getattr(r, "date", None))
                px = _to_float(getattr(r, "price", None))
                if d is not None and px is not None and px > 0:
                    inner[d] = px
            if inner:
                lookup[str(iid)] = inner
    return lookup


def _resolve_outcome(
    series: Mapping[date, float] | None,
    *,
    as_of: date,
    horizon: int,
    anchor_hint: float | None,
    grace_days: int = 7,
) -> tuple[float | None, float | None, date | None]:
    """返回 (anchor_price, actual_price, actual_date)；尚未到期/缺数据返回 None。"""
    if not series:
        return None, None, None
    dates = sorted(series)
    anchor = None
    if anchor_hint is not None and anchor_hint > 0:
        anchor = float(anchor_hint)
    else:
        past = [d for d in dates if d <= as_of]
        if past:
            anchor = float(series[past[-1]])
    if anchor is None or anchor <= 0:
        return None, None, None
    target = as_of + timedelta(days=max(1, int(horizon)))
    limit = target + timedelta(days=max(0, int(grace_days)))
    future = [d for d in dates if target <= d <= limit]
    if not future:
        return anchor, None, None
    actual_date = future[0]
    return anchor, float(series[actual_date]), actual_date


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _calibration_slope(probs: Sequence[float], labels: Sequence[int]) -> float | None:
    """拟合 ``y ~ a·logit(p) + b`` 的斜率 a：1 表示校准良好，<1 过度自信，>1 信心不足。"""
    n = len(probs)
    if n < 20 or len(set(labels)) < 2:
        return None
    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        ps = np.clip(np.asarray(probs, dtype=float), 0.01, 0.99)
        x = np.log(ps / (1.0 - ps)).reshape(-1, 1)
        y = np.asarray(labels, dtype=int)
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(x, y)
        return round(float(lr.coef_[0][0]), 4)
    except Exception:
        return None


def _prob_metrics(probs: Sequence[float], labels: Sequence[int]) -> dict[str, Any]:
    n = min(len(probs), len(labels))
    if n == 0:
        return {"n": 0}
    ps = [max(0.0, min(1.0, float(p))) for p in probs[:n]]
    ys = [1 if float(y) >= 0.5 else 0 for y in labels[:n]]
    mean_pred = mean(ps)
    mean_actual = mean(ys)
    brier = brier_score(ps, ys)
    ece = expected_calibration_error(ps, ys)
    base = mean_actual * (1.0 - mean_actual)
    bss = (1.0 - brier / base) if base > 1e-12 else None
    acc = mean(1.0 if ((p >= 0.5) == (y == 1)) else 0.0 for p, y in zip(ps, ys))
    return {
        "n": n,
        "brier": round(brier, 6),
        "ece": round(ece, 6),
        "mean_pred": round(mean_pred, 4),
        "mean_actual": round(mean_actual, 4),
        "gap": round(mean_pred - mean_actual, 4),
        "brier_skill_score": round(bss, 4) if bss is not None else None,
        "accuracy_at_50": round(acc, 4),
        "slope": _calibration_slope(ps, ys),
        "base_rate_brier": round(base, 6),
    }


def _reliability_bins(probs: Sequence[float], labels: Sequence[int], *, bins: int = 10) -> list[dict[str, Any]]:
    width = 1.0 / max(1, bins)
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(max(1, bins))]
    for p, y in zip(probs, labels):
        idx = min(len(buckets) - 1, max(0, int(max(0.0, min(0.999999, float(p))) / width)))
        buckets[idx].append((float(p), 1 if float(y) >= 0.5 else 0))
    out: list[dict[str, Any]] = []
    for i, bucket in enumerate(buckets):
        lo, hi = i * width, (i + 1) * width
        if not bucket:
            out.append(
                {
                    "bin_lo": round(lo, 2),
                    "bin_hi": round(hi, 2),
                    "count": 0,
                    "mean_pred": None,
                    "mean_actual": None,
                    "gap": None,
                }
            )
            continue
        mp = mean(p for p, _ in bucket)
        my = mean(y for _, y in bucket)
        out.append(
            {
                "bin_lo": round(lo, 2),
                "bin_hi": round(hi, 2),
                "count": len(bucket),
                "mean_pred": round(mp, 4),
                "mean_actual": round(my, 4),
                "gap": round(mp - my, 4),
            }
        )
    return out


def _paired_compare(champion: Sequence[float], challenger: Sequence[float], labels: Sequence[int]) -> dict[str, Any]:
    """配对比较两个概率序列的 Brier 分数（delta>0 表示冠军更好）。"""
    n = min(len(champion), len(challenger), len(labels))
    if n < 2:
        return {"n": n, "delta_brier": None, "t_stat": None, "p_value": None}
    diffs = []
    for i in range(n):
        y = 1.0 if float(labels[i]) >= 0.5 else 0.0
        c_loss = (float(champion[i]) - y) ** 2
        a_loss = (float(challenger[i]) - y) ** 2
        diffs.append(a_loss - c_loss)  # >0 → 冠军误差更小
    m = mean(diffs)
    sd = pstdev(diffs) if n > 1 else 0.0
    if sd <= 1e-12:
        t_stat = 0.0 if abs(m) <= 1e-12 else math.copysign(99.0, m)
        p_val = 1.0 if abs(m) <= 1e-12 else 0.0
    else:
        t_stat = m / (sd / math.sqrt(n))
        p_val = 2.0 * (1.0 - _normal_cdf(abs(t_stat)))
    return {
        "n": n,
        "delta_brier": round(m, 6),
        "t_stat": round(t_stat, 3),
        "p_value": round(max(0.0, min(1.0, p_val)), 6),
        "champion_lower_loss": bool(m > 0),
    }


def evaluate_direction_monitor(
    *,
    grouped: Mapping[str, Sequence[Any]] | None = None,
    actual_index: Mapping[str, Mapping[Any, float]] | None = None,
    path: Path = DEFAULT_DIRECTION_LEDGER,
    window_days: int = DEFAULT_WINDOW_DAYS,
    now: date | None = None,
    min_samples: int = 30,
    bins: int = 10,
) -> dict[str, Any]:
    """用真实到期结果评估实时方向预测台账：Brier / ECE / 分箱可靠性 / 冠军-挑战者。

    真实结果定义：``outcome = 1[实际收盘(as_of + horizon) > 锚定收盘(as_of)]``，
    与训练标签（7 日后收盘价高于当日）一致；找不到到期价格的记录计入 ``pending``。
    """
    rows = load_direction_predictions(path)
    if not rows:
        return {
            "ready": False,
            "reason": "no_predictions_recorded",
            "records_total": 0,
            "evaluated": 0,
            "pending": 0,
            "min_samples": int(min_samples),
            "window_days": int(window_days),
            "notes": ["尚无实时方向预测台账（data/direction_predictions.jsonl）；执行一次实盘 AI 调仓后自动开始记录。"],
        }
    latest = max(_parse_iso_date(r.get("as_of")) or date.min for r in rows)
    anchor_now = now or latest
    since = anchor_now - timedelta(days=max(1, int(window_days)))
    window_rows = [r for r in rows if (_parse_iso_date(r.get("as_of")) or date.min) >= since]
    lookup = _build_actual_lookup(grouped, actual_index)

    evaluated: list[dict[str, Any]] = []
    pending = 0
    missing_series = 0
    for row in window_rows:
        as_of = _parse_iso_date(row.get("as_of"))
        iid = str(row.get("item_id") or "")
        if as_of is None or not iid:
            continue
        horizon = int(row.get("horizon") or 7)
        series = lookup.get(iid)
        if not series:
            missing_series += 1
            pending += 1
            continue
        anchor, actual, actual_date = _resolve_outcome(
            series, as_of=as_of, horizon=horizon, anchor_hint=_to_float(row.get("anchor"))
        )
        if actual is None or anchor is None or actual_date is None:
            pending += 1
            continue
        p_up = _to_float(row.get("p_up"))
        if p_up is None:
            continue
        evaluated.append(
            {
                "as_of": as_of,
                "horizon": horizon,
                "item_id": iid,
                "y": 1 if actual > anchor else 0,
                "p_up": p_up,
                "p_up_raw": _to_float(row.get("p_up_raw")) or p_up,
                "p_lr": _to_float(row.get("p_lr")),
                "p_hgb": _to_float(row.get("p_hgb")),
                "p_et": _to_float(row.get("p_et")),
                "regime": str(row.get("regime") or "unknown"),
                "breadth": str(row.get("breadth_regime") or "unknown"),
                "method": str(row.get("method") or "none"),
                "actual_date": actual_date,
            }
        )

    evaluated.sort(key=lambda r: (r["as_of"], r["item_id"]))
    labels = [r["y"] for r in evaluated]
    n_eval = len(evaluated)

    if n_eval == 0:
        return {
            "ready": False,
            "reason": "no_matured_predictions",
            "records_total": len(rows),
            "window_rows": len(window_rows),
            "evaluated": 0,
            "pending": pending,
            "missing_series": missing_series,
            "min_samples": int(min_samples),
            "window_days": int(window_days),
            "as_of_min": min(str(r.get("as_of")) for r in window_rows) if window_rows else None,
            "as_of_max": max(str(r.get("as_of")) for r in window_rows) if window_rows else None,
            "notes": [
                "窗口内预测尚未到期（需等 as_of+horizon 出现真实日线收盘价），或标的缺少行情序列。"
            ],
        }

    # 各列指标（champion / raw / 子模型），按实际有值的样本计算，并用扩展历史上涨率构造气候基准
    models: list[dict[str, Any]] = []
    col_series: dict[str, list[float | None]] = {}
    for key, col in _PROB_COLUMNS:
        vals: list[float | None] = [_to_float(r.get(col)) for r in evaluated]
        col_series[key] = vals
        present = [i for i, v in enumerate(vals) if v is not None]
        if not present:
            continue
        m = _prob_metrics([float(vals[i]) for i in present], [labels[i] for i in present])
        models.append(
            {
                "key": key,
                "label": _MODEL_LABELS.get(key, key),
                **m,
            }
        )

    # 气候基准：按日期排序，使用「此前已到期样本」的累计上涨率（无前视）
    clim: list[float] = []
    seen_up = 0
    seen_n = 0
    for r in evaluated:
        prior = (seen_up / seen_n) if seen_n >= 20 else 0.5
        clim.append(prior)
        seen_up += int(r["y"])
        seen_n += 1
    col_series["climatology"] = clim
    models.append(
        {
            "key": "climatology",
            "label": _MODEL_LABELS["climatology"],
            **_prob_metrics(clim, labels),
        }
    )

    champion = [float(r["p_up"]) for r in evaluated]
    metrics_by_key = {m["key"]: m for m in models}
    comparisons: list[dict[str, Any]] = []
    for key in ("raw", "lr", "hgb", "et", "climatology"):
        if key not in col_series or key == "champion":
            continue
        vals = col_series[key]
        idxs = [i for i in range(n_eval) if vals[i] is not None]
        if not idxs:
            continue
        cmp_res = _paired_compare(
            [champion[i] for i in idxs],
            [float(vals[i]) for i in idxs],  # type: ignore[arg-type]
            [labels[i] for i in idxs],
        )
        verdict = "insufficient_samples"
        if cmp_res["n"] >= int(min_samples):
            if cmp_res["delta_brier"] is None:
                verdict = "insufficient_samples"
            elif cmp_res["p_value"] is not None and cmp_res["p_value"] < PROMOTION_P_VALUE:
                verdict = "champion_better" if cmp_res["delta_brier"] > 0 else "challenger_better"
            else:
                verdict = "tie"
        comparisons.append(
            {
                "challenger": key,
                "challenger_label": _MODEL_LABELS.get(key, key),
                "challenger_brier": metrics_by_key.get(key, {}).get("brier"),
                "delta_brier": cmp_res["delta_brier"],
                "t_stat": cmp_res["t_stat"],
                "p_value": cmp_res["p_value"],
                "verdict": verdict,
            }
        )

    promotion: dict[str, Any] = {"action": "keep_champion", "reason": "insufficient_samples"}
    if n_eval >= CHAMPION_CHALLENGER_MIN_N:
        better = [
            c
            for c in comparisons
            if c["verdict"] == "challenger_better"
            and c["p_value"] is not None
            and c["p_value"] < PROMOTION_P_VALUE
            and c["delta_brier"] is not None
        ]
        if better:
            best = min(better, key=lambda c: float(c["delta_brier"] or 0.0))
            promotion = {
                "action": "review_recalibration",
                "challenger": best["challenger"],
                "reason": (
                    f"挑战者「{best['challenger_label']}」在 {n_eval} 条到期样本上 Brier 显著优于生产概率"
                    f"（delta={best['delta_brier']:+.4f}, p={best['p_value']}），建议复核校准器或切换冠军"
                ),
            }
        else:
            promotion = {
                "action": "keep_champion",
                "reason": f"{n_eval} 条到期样本上无挑战者显著优于生产概率（α={PROMOTION_P_VALUE}）",
            }

    # 分市场状态表现
    by_regime: dict[str, Any] = {}
    for reg in sorted({r["regime"] for r in evaluated}):
        idx = [i for i, r in enumerate(evaluated) if r["regime"] == reg]
        by_regime[reg] = {
            "n": len(idx),
            **_prob_metrics([evaluated[i]["p_up"] for i in idx], [evaluated[i]["y"] for i in idx]),
            "raw_brier": _prob_metrics(
                [evaluated[i]["p_up_raw"] for i in idx], [evaluated[i]["y"] for i in idx]
            ).get("brier"),
        }

    # 按市场广度状态表现
    by_breadth: dict[str, Any] = {}
    for bstate in sorted({r["breadth"] for r in evaluated}):
        idx = [i for i, r in enumerate(evaluated) if r["breadth"] == bstate]
        by_breadth[bstate] = {
            "n": len(idx),
            **_prob_metrics([evaluated[i]["p_up"] for i in idx], [evaluated[i]["y"] for i in idx]),
            "raw_brier": _prob_metrics(
                [evaluated[i]["p_up_raw"] for i in idx], [evaluated[i]["y"] for i in idx]
            ).get("brier"),
        }

    # 按周监控校准漂移
    weekly: dict[str, dict[str, Any]] = {}
    for i, r in enumerate(evaluated):
        as_of = r["as_of"]
        week_start = (as_of - timedelta(days=as_of.weekday())).isoformat()
        bucket = weekly.setdefault(week_start, {"week_start": week_start, "_champ": [], "_raw": [], "_y": []})
        bucket["_champ"].append(r["p_up"])
        bucket["_raw"].append(r["p_up_raw"])
        bucket["_y"].append(r["y"])
    drift: list[dict[str, Any]] = []
    for wk in sorted(weekly):
        b = weekly[wk]
        m_champ = _prob_metrics(b["_champ"], b["_y"])
        m_raw = _prob_metrics(b["_raw"], b["_y"])
        drift.append(
            {
                "week_start": wk,
                "n": m_champ.get("n", 0),
                "brier_champion": m_champ.get("brier"),
                "brier_raw": m_raw.get("brier"),
                "ece_champion": m_champ.get("ece"),
                "mean_pred": m_champ.get("mean_pred"),
                "mean_actual": m_champ.get("mean_actual"),
            }
        )

    champ_m = metrics_by_key.get("champion") or {}
    raw_m = metrics_by_key.get("raw") or {}
    horizons = sorted({int(r["horizon"]) for r in evaluated})
    methods: dict[str, int] = {}
    for r in evaluated:
        methods[r["method"]] = methods.get(r["method"], 0) + 1

    notes: list[str] = []
    if n_eval < int(min_samples):
        notes.append(
            f"已到期样本仅 {n_eval} 条（<{int(min_samples)}），以下指标只作监控参考，不构成统计结论。"
        )
    if champ_m.get("gap") is not None and abs(float(champ_m["gap"])) > 0.05:
        direction = "高估" if float(champ_m["gap"]) > 0 else "低估"
        notes.append(f"生产概率平均{direction}上涨频率 {abs(float(champ_m['gap'])) * 100:.1f} 个百分点。")
    if len(set(labels)) < 2:
        notes.append("窗口内到期结果全部同向（全涨或全跌），Brier/ECE 退化，需更长样本。")
    if missing_series:
        notes.append(f"{missing_series} 条预测缺少对应标的行情序列（可能已下架或未加载），计入 pending。")

    return {
        "ready": n_eval >= int(min_samples),
        "records_total": len(rows),
        "window_rows": len(window_rows),
        "evaluated": n_eval,
        "pending": pending,
        "missing_series": missing_series,
        "items": len({r["item_id"] for r in evaluated}),
        "dates": len({r["as_of"] for r in evaluated}),
        "horizons": horizons,
        "window_days": int(window_days),
        "min_samples": int(min_samples),
        "as_of_min": min(r["as_of"] for r in evaluated).isoformat(),
        "as_of_max": max(r["as_of"] for r in evaluated).isoformat(),
        "actual_date_min": min(r["actual_date"] for r in evaluated).isoformat(),
        "actual_date_max": max(r["actual_date"] for r in evaluated).isoformat(),
        "champion_methods": methods,
        "brier_champion": champ_m.get("brier"),
        "brier_raw": raw_m.get("brier"),
        "ece_champion": champ_m.get("ece"),
        "ece_raw": raw_m.get("ece"),
        "mean_pred": champ_m.get("mean_pred"),
        "mean_actual": champ_m.get("mean_actual"),
        "calibration_gap": champ_m.get("gap"),
        "calibration_slope": champ_m.get("slope"),
        "brier_skill_score": champ_m.get("brier_skill_score"),
        "models": models,
        "champion_challenger": comparisons,
        "promotion": promotion,
        "by_regime": by_regime,
        "by_breadth": by_breadth,
        "reliability": _reliability_bins(champion, labels, bins=bins) if champion else [],
        "weekly_drift": drift,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# 3) 训练 / 校准实验记录
# ---------------------------------------------------------------------------


def list_experiments(
    path: Path = DEFAULT_EXPERIMENT_LOG,
    *,
    kind: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            if kind and row.get("kind") != kind:
                continue
            out.append(row)
    out.reverse()
    return out[: max(1, int(limit))]


def record_experiment(
    kind: str,
    payload: Mapping[str, Any],
    *,
    path: Path = DEFAULT_EXPERIMENT_LOG,
    dedupe_key: str | None = None,
    keep: int = _EXPERIMENT_KEEP,
) -> dict[str, Any]:
    """追加一条实验记录（模型拟合/校准/参数变更）；``dedupe_key`` 相同则视为重复不再追加。"""
    if dedupe_key:
        for row in list_experiments(path, kind=kind, limit=keep):
            if str(row.get("dedupe_key") or "") == str(dedupe_key):
                return {**row, "duplicate": True}
    entry: dict[str, Any] = {
        "run_id": uuid.uuid4().hex[:12],
        "kind": str(kind),
        "created_at": _now_iso(),
        **{str(k): v for k, v in payload.items()},
    }
    if dedupe_key:
        entry["dedupe_key"] = str(dedupe_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    # 控制文件规模：超过 keep 的 2 倍时只保留最近 keep 条
    if keep > 0:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) > keep * 2:
                _atomic_write_lines(path, [ln for ln in lines[-keep:] if ln.strip()])
        except OSError:
            pass
    return entry
