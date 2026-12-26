"""校准器版本化与跨重训「冠军 / 挑战者」门控（模型治理）。

问题：每次 `_fit_engines_as_of` 都会重新拟合校准器并在当次 OOF holdout 上择优。
但不同重训日的择优结果会来回切换（例如 11-23/12-21 选 `platt_decay`，12-26 选
`platt_regime`），既没有版本记录，也无法判断「新校准器是否真的比线上正在用的那个更好」。

做法：
  - 把线上生效的校准器（冠军）连同版本、训练样本量、holdout 指标持久化到
    ``data/calibration_state.json``，并保留历史（最近 50 条）；
  - 每次实盘重训产生新候选后，在**同一批滚动样本外 holdout** 上同时评估
    「已持久化的冠军」与「新候选」的 Brier：
      - 新候选显著更好（brier 更低超过 ``PROMOTE_MIN_IMPROVEMENT``）→ 晋级为新版本；
      - 否则保留旧冠军（记录 `kept_persisted`，不因单次噪声来回切换）；
      - 新候选为恒等映射（`method="none"`）且旧冠军在新 holdout 上已差于原始分时，
        降级为恒等映射（`demoted_to_identity`），宁可不用校准也不继续用有害校准；
  - 仅在真实实盘路径（或测试显式传入 ``state_path``）启用，回测/研究不会污染线上状态。

本模块只读写一个 JSON 文件，纯函数式判定便于单测。
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import DATA_DIR
from .probability_calibration import (
    apply_calibration,
    brier_score,
    calibration_summary,
    date_purged_split,
    expected_calibration_error,
)

DEFAULT_CALIBRATION_STATE = DATA_DIR / "calibration_state.json"
STATE_SCHEMA_VERSION = 1
#: 新候选至少要在这个幅度的 holdout Brier 上优于旧冠军才晋级（避免噪声切换）。
PROMOTE_MIN_IMPROVEMENT = 1e-4
#: 旧冠军在新 holdout 上比原始分还差超过该幅度（且新候选为 none）→ 降级为恒等映射。
DEMOTE_TOLERANCE = 1e-4
#: 少于该验证样本数时不做冠军对比，直接晋级新候选。
MIN_HOLDOUT_ROWS = 50
MAX_HISTORY = 50


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slot_key(engine: str, horizon: int) -> str:
    return f"{str(engine or 'unknown').strip().lower()}:{int(horizon)}"


def load_calibration_state(path: Path = DEFAULT_CALIBRATION_STATE) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": STATE_SCHEMA_VERSION, "updated_at": None, "active": {}, "history": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema_version": STATE_SCHEMA_VERSION, "updated_at": None, "active": {}, "history": []}
    if not isinstance(data, dict):
        return {"schema_version": STATE_SCHEMA_VERSION, "updated_at": None, "active": {}, "history": []}
    data.setdefault("schema_version", STATE_SCHEMA_VERSION)
    data.setdefault("active", {})
    data.setdefault("history", [])
    return data


def save_calibration_state(state: dict[str, Any], path: Path = DEFAULT_CALIBRATION_STATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = _now_iso()
    tmp = path.with_name(path.name + f".tmp-{uuid.uuid4().hex[:6]}")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _eval_on_holdout(
    calibrator: dict[str, Any] | None,
    scores: Sequence[float],
    labels: Sequence[int],
    states: Sequence[Mapping[str, str]],
) -> tuple[list[float], float, float]:
    preds = [apply_calibration(float(scores[i]), calibrator, regime=states[i]) for i in range(len(scores))]
    return preds, brier_score(preds, labels), expected_calibration_error(preds, labels)


def resolve_active_calibrator(
    state_path: Path,
    *,
    engine: str,
    horizon: int,
    new_calibrator: dict[str, Any],
    scores: Sequence[float],
    labels: Sequence[int],
    dates: Sequence[Any],
    label_end_dates: Sequence[Any] | None,
    states: Sequence[Mapping[str, str]],
    min_improvement: float = PROMOTE_MIN_IMPROVEMENT,
    min_holdout_rows: int = MIN_HOLDOUT_ROWS,
) -> dict[str, Any]:
    """在 OOF holdout 上比较持久化冠军与新候选，决定晋级 / 保留 / 降级并落盘。"""
    n = min(len(scores), len(labels), len(dates), len(states))
    scores = list(scores[:n])
    labels = [1 if float(y) >= 0.5 else 0 for y in labels[:n]]
    dates = list(dates[:n])
    ends = list(label_end_dates)[:n] if label_end_dates is not None and len(label_end_dates) >= n else None
    states = [dict(states[i]) for i in range(n)]

    state = load_calibration_state(state_path)
    key = _slot_key(engine, horizon)
    prev = state.get("active", {}).get(key) if isinstance(state.get("active"), dict) else None
    prev_version = int(prev.get("version", 0)) if isinstance(prev, dict) else 0
    prev_cal = prev.get("calibrator") if isinstance(prev, dict) and isinstance(prev.get("calibrator"), dict) else None

    fit_idx, eval_idx, split_method, purged = date_purged_split(
        n, dates, ends, fit_fraction=0.6, min_fit_samples=30, min_eval_samples=20
    )
    holdout: dict[str, Any] = {
        "split_method": split_method,
        "purged_eval_rows": purged,
        "n": len(eval_idx),
    }
    decision = "promoted"
    reason = ""
    chosen = new_calibrator

    if len(eval_idx) >= int(min_holdout_rows) and prev_cal is not None:
        ev_scores = [scores[i] for i in eval_idx]
        ev_labels = [labels[i] for i in eval_idx]
        ev_states = [states[i] for i in eval_idx]
        # 新候选传回的产物是「全量重拟合」版本（见过 holdout 标签，直接评估会偏乐观）；
        # 这里改用 select_calibrator 附带的 fit-only holdout_candidate 做公平对比。
        cand_art = (
            new_calibrator.get("holdout_candidate")
            if isinstance(new_calibrator.get("holdout_candidate"), dict)
            else new_calibrator
        )
        _, raw_brier, raw_ece = _eval_on_holdout(None, ev_scores, ev_labels, ev_states)
        _, cand_brier, cand_ece = _eval_on_holdout(cand_art, ev_scores, ev_labels, ev_states)
        _, champ_brier, champ_ece = _eval_on_holdout(prev_cal, ev_scores, ev_labels, ev_states)
        holdout.update(
            {
                "brier_raw": round(raw_brier, 6),
                "raw_ece": round(raw_ece, 6),
                "brier_candidate": round(cand_brier, 6),
                "candidate_ece": round(cand_ece, 6),
                "brier_champion": round(champ_brier, 6),
                "champion_ece": round(champ_ece, 6),
                "champion_version": prev_version,
            }
        )
        new_is_identity = str(new_calibrator.get("method") or "none") == "none"
        if new_is_identity and champ_brier > raw_brier + DEMOTE_TOLERANCE:
            decision = "demoted_to_identity"
            reason = (
                f"旧冠军 v{prev_version} 在新 holdout 上 Brier {champ_brier:.4f} 差于原始分 {raw_brier:.4f}，"
                "且本轮无更优校准候选，降级为恒等映射"
            )
            chosen = new_calibrator
        elif (not new_is_identity) and cand_brier < champ_brier - float(min_improvement):
            decision = "promoted"
            reason = (
                f"新候选 holdout Brier {cand_brier:.4f} 优于旧冠军 v{prev_version} {champ_brier:.4f}"
            )
            chosen = new_calibrator
        else:
            decision = "kept_persisted"
            reason = (
                f"新候选 holdout Brier {cand_brier:.4f} 未优于旧冠军 v{prev_version} {champ_brier:.4f}"
                f"（原始分 {raw_brier:.4f}），保留线上版本"
            )
            chosen = prev_cal
    elif prev_cal is not None:
        reason = f"新 OOF holdout 仅 {len(eval_idx)} 条（<{int(min_holdout_rows)}），无法对比，直接晋级新候选"
        holdout.update(
            {
                "brier_raw": round(brier_score([scores[i] for i in eval_idx], [labels[i] for i in eval_idx]), 6)
                if eval_idx
                else None,
                "brier_candidate": None,
                "brier_champion": None,
            }
        )
    else:
        reason = "首次建立线上校准器版本"
        holdout.update({"brier_candidate": None, "brier_champion": None})
        if eval_idx:
            ev_scores = [scores[i] for i in eval_idx]
            ev_labels = [labels[i] for i in eval_idx]
            ev_states = [states[i] for i in eval_idx]
            cand_art = (
                new_calibrator.get("holdout_candidate")
                if isinstance(new_calibrator.get("holdout_candidate"), dict)
                else new_calibrator
            )
            _, raw_b, raw_e = _eval_on_holdout(None, ev_scores, ev_labels, ev_states)
            _, cand_b, cand_e = _eval_on_holdout(cand_art, ev_scores, ev_labels, ev_states)
            holdout.update(
                {
                    "brier_raw": round(raw_b, 6),
                    "raw_ece": round(raw_e, 6),
                    "brier_candidate": round(cand_b, 6),
                    "candidate_ece": round(cand_e, 6),
                }
            )

    # 版本号：新版本 = 旧版本 + 1（即使保留也递增记录一次快照，便于审计当前决策）
    new_version = prev_version + 1
    now = _now_iso()
    summary = calibration_summary(chosen)
    active_entry = {
        "version": new_version,
        "engine": str(engine),
        "horizon": int(horizon),
        "updated_at": now,
        "decision": decision,
        "reason": reason,
        "calibrator": chosen,
        "summary": summary,
        "holdout": holdout,
        "prev_version": prev_version or None,
        "candidate": {
            "method": new_calibrator.get("method"),
            "selected_candidate": new_calibrator.get("selected_candidate"),
            "state_key": new_calibrator.get("state_key"),
            "brier_cal": new_calibrator.get("brier_cal"),
            "brier_raw": new_calibrator.get("brier_raw"),
        },
    }
    state.setdefault("active", {})[key] = active_entry
    history = list(state.get("history") or [])
    history.append(
        {
            "version": new_version,
            "slot": key,
            "engine": str(engine),
            "horizon": int(horizon),
            "created_at": now,
            "decision": decision,
            "reason": reason,
            "method": summary.get("method"),
            "state_key": summary.get("state_key"),
            "selected_candidate": new_calibrator.get("selected_candidate"),
            "brier_raw": holdout.get("brier_raw", new_calibrator.get("brier_raw")),
            "brier_chosen": holdout.get("brier_champion")
            if decision == "kept_persisted"
            else holdout.get("brier_candidate", new_calibrator.get("brier_cal")),
            "holdout_n": holdout.get("n"),
            "prev_version": prev_version or None,
        }
    )
    state["history"] = history[-MAX_HISTORY:]
    save_calibration_state(state, state_path)
    return {
        "calibrator": chosen,
        "version": new_version,
        "decision": decision,
        "reason": reason,
        "holdout": holdout,
        "previous_version": prev_version or None,
    }


def summarize_calibration_state(
    path: Path = DEFAULT_CALIBRATION_STATE,
    *,
    history_limit: int = 20,
) -> dict[str, Any]:
    """供 API/前端展示：各槽位当前生效校准器摘要 + 最近版本历史（不含完整参数）。"""
    state = load_calibration_state(path)
    active: list[dict[str, Any]] = []
    for slot, entry in (state.get("active") or {}).items():
        if not isinstance(entry, dict):
            continue
        active.append(
            {
                "slot": slot,
                "engine": entry.get("engine"),
                "horizon": entry.get("horizon"),
                "version": entry.get("version"),
                "updated_at": entry.get("updated_at"),
                "decision": entry.get("decision"),
                "reason": entry.get("reason"),
                "summary": entry.get("summary") or calibration_summary(entry.get("calibrator")),
                "holdout": entry.get("holdout") or {},
            }
        )
    active.sort(key=lambda x: str(x.get("slot")))
    hist = list(reversed(state.get("history") or []))[: max(1, int(history_limit))]
    return {
        "updated_at": state.get("updated_at"),
        "active": active,
        "history": hist,
        "history_count": len(state.get("history") or []),
    }
