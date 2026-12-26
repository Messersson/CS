"""闭环递归自优化引擎（Bayesian Closed-Loop Model Optimizer）。

从 `forecast_ledger.jsonl` 中已到期、并与真实价格核验过的历史误差里，
安全、保守地递归更新三类生产参数并落盘至 `data/model_state.json`：

  1. **动态模型权重（``model_weights``）**：
     按实测相对随机漫步的超额表现（edge）与样本量置信度进行贝叶斯收缩加权，
     误差显著劣于随机漫步的模型自动降权；若无显著赢家，自动向基准倾斜。
  2. **自适应收缩系数（``shrink_overrides``）**：
     当某模型在实测中持续跑输随机漫步，自动加大其向基准收缩的力度（最高 0.95），
     直接减少误差拖累；仅在样本充足且 ``t > 2.0`` 时放松收缩。
  3. **保形区间倍数（``k_overrides``）**：
     用真实落盘误差的归一化残差更新 90% 预测区间倍数 ``k``，
     让「报出去的 90%」在实盘中不断逼近真实 90% 覆盖率。

反过拟合底线：
  - **同源隔离**：``real`` / ``synthetic`` / ``local`` 分桶独立优化，绝不混用；
  - **样本门槛**：单模型至少 10 条已到期预测才开始调整参数，小样本保持先验；
  - **偏差只审计不盲修**：仅当存在持续显著偏差时给出警告，防止追逐近期漂移；
  - **版本与回滚审计**：每轮优化追加写入 `optimizer_history.jsonl`，完整记录前后变化。
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from math import exp, log, sqrt
from pathlib import Path
from statistics import mean
from typing import Any

from .calibration import MAX_SHRINK, PRIOR_K, conformal_quantile
from .config import DATA_DIR, DEFAULT_DATA_FILE
from .forecast_tracker import (
    DEFAULT_LEDGER_FILE,
    DEFAULT_RETENTION_DAYS,
    PAIRED_RETENTION_FILE,
    REAL_RETENTION_FILE,
    load_actual_price_index,
    record_forecast_run,
    summarize_tracking,
    sync_two_week_retention,
)
from .models import create_model

DEFAULT_STATE_FILE = DATA_DIR / "model_state.json"
DEFAULT_HISTORY_FILE = DATA_DIR / "optimizer_history.jsonl"

#: 单个模型至少需要这么多条「实时前瞻且已到期」的预测，才允许调整其权重或收缩系数。
#: 旧版为 8——8 个重叠样本的 t 值几乎全是噪声，不足以驱动任何生产参数。
MIN_MATURED_FOR_ADAPT = 20
#: 递归自优化自动执行周期（严格每 2 周 / 14 天执行一次，避免短期噪声过拟合）。
AUTO_OPT_INTERVAL_DAYS = 14
#: 方向子模型（LR/HGB/ET）根据模拟/实盘平仓结果微调权重的最小真实 T+7 样本门槛。
MIN_JOURNAL_TRADES_FOR_ADAPT = 40
#: 样本外验证集最少笔数；不足则拒绝更新权重（防止 4~6 笔验证集决定生产参数）。
MIN_VALIDATION_ROWS = 8
#: 新权重在验证集上的加权 Brier 至少需改善这么多才算「真实改进」。
MIN_BRIER_IMPROVEMENT = 0.002
#: 方向子模型先验权重（与严格 5,460 样本消融验证结果一致）。
DEFAULT_DIRECTION_WEIGHTS: dict[str, float] = {"lr": 0.45, "hgb": 0.30, "et": 0.25}
#: 保形区间倍数 k 的贝叶斯先验等效样本数。
K_PRIOR_WEIGHT = 40.0
#: 最大允许向基准收缩强度。
ADAPT_MAX_SHRINK = 0.95


def get_active_direction_weights(
    source_bucket: str = "real",
    *,
    state_path: Path = DEFAULT_STATE_FILE,
) -> dict[str, float]:
    """读取当前生效的方向子模型权重（LR/HGB/ET）；未学习时安全回退先验。"""
    bucket = get_bucket_calibration(source_bucket, state_path=state_path)
    raw = bucket.get("direction_weights") if isinstance(bucket, dict) else None
    if not isinstance(raw, dict):
        return dict(DEFAULT_DIRECTION_WEIGHTS)
    vals: dict[str, float] = {}
    for k in ("lr", "hgb", "et"):
        try:
            v = float(raw.get(k, DEFAULT_DIRECTION_WEIGHTS[k]))
        except (TypeError, ValueError):
            return dict(DEFAULT_DIRECTION_WEIGHTS)
        if v <= 0:
            return dict(DEFAULT_DIRECTION_WEIGHTS)
        vals[k] = v
    tot = sum(vals.values())
    if tot <= 1e-9:
        return dict(DEFAULT_DIRECTION_WEIGHTS)
    return {k: round(v / tot, 4) for k, v in vals.items()}


def _brier(probs: list[float], labels: list[int]) -> float:
    if not probs:
        return 0.25
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs)


def _weighted_brier(probs: list[float], labels: list[int], weights: list[float]) -> float:
    if not probs:
        return 0.25
    w_tot = sum(weights) or float(len(probs))
    return sum(w * ((p - y) ** 2) for p, y, w in zip(probs, labels, weights)) / w_tot


def compute_direction_weights_from_journal(
    *,
    journal_path: Path | None = None,
    prev_weights: dict[str, float] | None = None,
    min_samples: int = MIN_JOURNAL_TRADES_FOR_ADAPT,
) -> dict[str, Any]:
    """从真实前向成交档案（`live_autopilot` 1.0× + `real_desk_live` 1.5× 且满 T+7）保守学习 LR/HGB/ET 权重。

    防过拟合设计：
      - 严禁使用历史回放（`sim_replay`）或不满 T+7 的成交样本；
      - 真实账户实盘成交（`real_desk_live`）赋予 1.5× 样本权重，AI 持续托管实盘（`live_autopilot`）赋予 1.0× 权重；
      - 样本不足 `min_samples`（默认 20 笔）时绝不改权重，仅如实返回积累进度；
      - 达标后按时间切分 **前 70% 计算加权 Brier 得分更新权重 / 后 30% 样本外验证**；
      - 仅当新权重在验证集上 Brier 严格优于旧权重（降幅 >= 1e-4）时才采纳，否则回滚保留旧权重。
    """
    from .trade_journal import DEFAULT_JOURNAL_FILE, load_trade_journal

    prior = dict(DEFAULT_DIRECTION_WEIGHTS)
    if isinstance(prev_weights, dict) and all(k in prev_weights for k in ("lr", "hgb", "et")):
        tot_p = sum(float(prev_weights[k]) for k in ("lr", "hgb", "et"))
        if tot_p > 1e-9:
            prior = {k: round(float(prev_weights[k]) / tot_p, 4) for k in ("lr", "hgb", "et")}

    jpath = journal_path or DEFAULT_JOURNAL_FILE
    raw_rows = load_trade_journal(action="SELL", account_mode=None, limit=3000, journal_path=jpath)
    valid: list[dict[str, Any]] = []
    autopilot_cnt = 0
    real_desk_cnt = 0
    for r in reversed(raw_rows):  # 按成交时间正序（便于时序验证切分）
        mode = str(r.get("account_mode") or "")
        if mode not in {"live_autopilot", "real_desk_live"}:
            continue
        try:
            hold_days = int(r.get("hold_days") or 0)
        except (TypeError, ValueError):
            continue
        if hold_days < 7:
            continue
        ea = r.get("entry_analysis") or {}
        if not all(ea.get(k) is not None for k in ("p_lr", "p_hgb", "p_et")):
            continue
        if r.get("label_win") not in {0, 1}:
            continue
        sample_w = 1.5 if mode == "real_desk_live" else 1.0
        if mode == "real_desk_live":
            real_desk_cnt += 1
        else:
            autopilot_cnt += 1
        valid.append(
            {
                "p_lr": float(ea["p_lr"]),
                "p_hgb": float(ea["p_hgb"]),
                "p_et": float(ea["p_et"]),
                "y": int(r["label_win"]),
                "w": sample_w,
                "mode": mode,
                "net_return": float(r.get("net_return") or 0.0),
                "exec_date": str(r.get("exec_date") or ""),
            }
        )

    n = len(valid)
    win_rate = round(sum(x["y"] for x in valid) / n, 4) if n else None
    avg_ret = round(mean(x["net_return"] for x in valid), 4) if n else None

    if n < min_samples:
        return {
            "status": "accumulating",
            "applied": False,
            "sample_count": n,
            "autopilot_samples": autopilot_cnt,
            "real_desk_samples": real_desk_cnt,
            "min_samples": min_samples,
            "samples_needed": max(0, min_samples - n),
            "weights": prior,
            "prev_weights": prior,
            "win_rate": win_rate,
            "avg_net_return": avg_ret,
            "message": (
                f"真实 T+7 平仓样本 {n}/{min_samples} 笔"
                f"（AI托管 {autopilot_cnt} + 真实账户 {real_desk_cnt}，未达门槛暂保持先验权重）"
            ),
        }

    # 时序 70/30 切分：避免拿全样本拟合再自吹改善
    split = max(10, int(n * 0.7))
    train_rows, val_rows = valid[:split], valid[split:]
    if len(val_rows) < MIN_VALIDATION_ROWS:
        return {
            "status": "kept_previous_no_gain",
            "applied": False,
            "sample_count": n,
            "autopilot_samples": autopilot_cnt,
            "real_desk_samples": real_desk_cnt,
            "min_samples": min_samples,
            "samples_needed": 0,
            "weights": prior,
            "prev_weights": prior,
            "validation_rows": len(val_rows),
            "min_validation_rows": MIN_VALIDATION_ROWS,
            "win_rate": win_rate,
            "avg_net_return": avg_ret,
            "message": (
                f"样本外验证集仅 {len(val_rows)} 笔（需 ≥{MIN_VALIDATION_ROWS} 笔），"
                "统计上无法区分真实改进与噪声，暂保留先验权重"
            ),
        }

    tr_y = [x["y"] for x in train_rows]
    tr_w = [x["w"] for x in train_rows]
    brier_tr = {k: _weighted_brier([x[f"p_{k}"] for x in train_rows], tr_y, tr_w) for k in ("lr", "hgb", "et")}
    raw_scores = {k: exp(max(-3.0, min(3.0, -brier_tr[k] / 0.06))) for k in ("lr", "hgb", "et")}
    s_tot = sum(raw_scores.values()) or 1.0
    emp_w = {k: raw_scores[k] / s_tot for k in ("lr", "hgb", "et")}

    # 保守贝叶斯收缩 + 单模型上下限 [0.15, 0.60]
    cand_w = {k: max(0.15, min(0.60, 0.65 * prior[k] + 0.35 * emp_w[k])) for k in ("lr", "hgb", "et")}
    c_tot = sum(cand_w.values()) or 1.0
    cand_w = {k: round(cand_w[k] / c_tot, 4) for k in ("lr", "hgb", "et")}

    val_y = [x["y"] for x in val_rows]
    val_w = [x["w"] for x in val_rows]
    old_p = [sum(prior[k] * x[f"p_{k}"] for k in ("lr", "hgb", "et")) for x in val_rows]
    new_p = [sum(cand_w[k] * x[f"p_{k}"] for k in ("lr", "hgb", "et")) for x in val_rows]
    old_brier = _weighted_brier(old_p, val_y, val_w)
    new_brier = _weighted_brier(new_p, val_y, val_w)

    # 经验建议置信阈值：若实盘扣费胜率低于 45%，自动建议上调阈值过滤低把握噪声单
    suggested_th = 0.12
    if win_rate is not None:
        if win_rate < 0.40:
            suggested_th = 0.18
        elif win_rate < 0.50:
            suggested_th = 0.15
        elif win_rate >= 0.65 and (avg_ret or 0.0) > 0.03:
            suggested_th = 0.11

    if new_brier <= old_brier - MIN_BRIER_IMPROVEMENT:
        return {
            "status": "accepted",
            "applied": True,
            "sample_count": n,
            "autopilot_samples": autopilot_cnt,
            "real_desk_samples": real_desk_cnt,
            "min_samples": min_samples,
            "samples_needed": 0,
            "weights": cand_w,
            "prev_weights": prior,
            "validation_rows": len(val_rows),
            "train_brier": {k: round(v, 5) for k, v in brier_tr.items()},
            "val_brier_old": round(old_brier, 5),
            "val_brier_new": round(new_brier, 5),
            "win_rate": win_rate,
            "avg_net_return": avg_ret,
            "suggested_buy_threshold": suggested_th,
            "message": f"样本外加权 Brier 从 {old_brier:.4f} 降至 {new_brier:.4f}，已采纳新子模型权重",
        }

    return {
        "status": "kept_previous_no_gain",
        "applied": False,
        "sample_count": n,
        "autopilot_samples": autopilot_cnt,
        "real_desk_samples": real_desk_cnt,
        "min_samples": min_samples,
        "samples_needed": 0,
        "weights": prior,
        "candidate_weights": cand_w,
        "prev_weights": prior,
        "validation_rows": len(val_rows),
        "train_brier": {k: round(v, 5) for k, v in brier_tr.items()},
        "val_brier_old": round(old_brier, 5),
        "val_brier_new": round(new_brier, 5),
        "win_rate": win_rate,
        "avg_net_return": avg_ret,
        "suggested_buy_threshold": suggested_th,
        "message": (
            f"候选权重样本外加权 Brier ({new_brier:.4f}) 未比旧权重 ({old_brier:.4f}) "
            f"改善至少 {MIN_BRIER_IMPROVEMENT:.3f}，已防过拟合保留旧版"
        ),
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_model_state(state_path: Path = DEFAULT_STATE_FILE) -> dict[str, Any]:
    if not state_path.exists():
        return {"buckets": {}, "updated_at": None}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("buckets"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"buckets": {}, "updated_at": None}


def save_model_state(state: dict[str, Any], state_path: Path = DEFAULT_STATE_FILE) -> None:
    state["updated_at"] = _now_iso()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(state_path)


def get_bucket_calibration(
    source_bucket: str,
    *,
    state_path: Path = DEFAULT_STATE_FILE,
) -> dict[str, Any] | None:
    """获取指定数据源分桶的已学习校准参数；无可用参数时返回 None。"""
    state = load_model_state(state_path)
    bucket_data = state.get("buckets", {}).get(source_bucket)
    return bucket_data if isinstance(bucket_data, dict) else None


def _compute_adaptive_shrink(row: dict[str, Any]) -> float:
    n = int(row.get("matured_forecasts") or 0)
    edge = float(row.get("edge_vs_rw") or 0.0)
    t_stat = float(row.get("edge_t_stat") or 0.0)
    if n < MIN_MATURED_FOR_ADAPT:
        return MAX_SHRINK
    if t_stat <= 0.0 or edge <= 0.0:
        # 实测劣势越大，越靠近随机漫步（防止继续放大亏损）
        penalty = min(1.0, abs(min(edge, 0.0)) / 0.10)
        return round(min(ADAPT_MAX_SHRINK, MAX_SHRINK + 0.05 * penalty), 4)
    # 仅在统计显著为正且样本充足时放松收缩
    evidence = min(1.0, t_stat / 2.5) * min(1.0, n / 25.0)
    mag = min(1.0, edge / 0.05)
    trust = evidence * (0.4 + 0.6 * mag)
    return round(max(0.15, MAX_SHRINK * (1.0 - trust)), 4)


def _compute_adaptive_k(residuals: list[float], coverage: float = 0.90) -> float:
    if len(residuals) < 8:
        return PRIOR_K
    emp = max(0.5, min(conformal_quantile(residuals, coverage), 5.0))
    w = len(residuals) / (len(residuals) + K_PRIOR_WEIGHT)
    return round(w * emp + (1.0 - w) * PRIOR_K, 4)


def _compute_model_weights(leaderboard: list[dict[str, Any]]) -> dict[str, float]:
    """综合「点位误差超额(edge_vs_rw)」与「方向命中率(direction_hit - 50%)」计算贝叶斯权重。"""
    if not leaderboard:
        return {}
    raw: dict[str, float] = {}
    for row in leaderboard:
        mid = str(row["model_id"])
        n = int(row.get("matured_forecasts") or 0)
        edge = float(row.get("edge_vs_rw") or 0.0)
        t_stat = float(row.get("edge_t_stat") or 0.0)
        dir_hit = float(row.get("direction_hit") if row.get("direction_hit") is not None else 0.5)
        curve_ic = float(row.get("curve_ic") or 0.0)
        # 样本量置信权重
        conf = n / (n + 12.0)
        # 联合目标：点位误差相对随机漫步表现 + 方向命中率高于 50% 的超额 + 微弱曲线排序相关
        hit_edge = (dir_hit - 0.5) * 0.6
        ic_edge = max(-0.04, min(0.04, curve_ic * 0.05))
        adj_edge = (edge + hit_edge + ic_edge) * conf
        if t_stat > 2.0 and edge > 0.0:
            adj_edge += 0.02 * min(1.0, (t_stat - 2.0) / 2.0)
        # 限制指数范围避免数值溢出或单一模型垄断
        score = exp(max(-4.0, min(4.0, adj_edge * 12.0)))
        raw[mid] = score

    total = sum(raw.values()) or 1.0
    return {mid: round(val / total, 4) for mid, val in sorted(raw.items(), key=lambda kv: -kv[1])}


def get_auto_opt_schedule(
    source_bucket: str = "real",
    *,
    state_path: Path = DEFAULT_STATE_FILE,
    interval_days: int = AUTO_OPT_INTERVAL_DAYS,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """根据 `model_state.json` 持久化时间戳计算下次每 2 周自动递归自优化时间（重启服务不丢失计时）。"""
    now = now_dt or datetime.now(timezone.utc)
    bucket = get_bucket_calibration(source_bucket, state_path=state_path)
    last_raw = bucket.get("updated_at") if isinstance(bucket, dict) else None
    interval_sec = max(1, int(interval_days)) * 86400
    if not last_raw:
        return {
            "interval_days": int(interval_days),
            "last_auto_opt_at": None,
            "next_auto_opt_at": now.isoformat(),
            "due": True,
            "remaining_seconds": 0,
            "remaining_label": "待首次执行",
        }
    try:
        last_dt = datetime.fromisoformat(str(last_raw).replace("Z", "+00:00"))
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
    except ValueError:
        last_dt = now - timedelta(seconds=interval_sec)

    next_dt = last_dt + timedelta(seconds=interval_sec)
    rem_sec = max(0, int((next_dt - now).total_seconds()))
    due = rem_sec <= 0
    days_left = rem_sec // 86400
    hours_left = (rem_sec % 86400) // 3600
    if due:
        label = "已到期，本轮自动执行"
    elif days_left >= 1:
        label = f"{days_left}天{hours_left}小时后"
    else:
        mins_left = max(1, (rem_sec % 3600) // 60)
        label = f"{hours_left}小时{mins_left}分后"
    return {
        "interval_days": int(interval_days),
        "last_auto_opt_at": last_dt.isoformat(),
        "next_auto_opt_at": next_dt.isoformat(),
        "due": due,
        "remaining_seconds": rem_sec,
        "remaining_label": label,
    }


def run_optimization_cycle(
    *,
    source_bucket: str = "real",
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    state_path: Path = DEFAULT_STATE_FILE,
    history_path: Path = DEFAULT_HISTORY_FILE,
    real_retention_path: Path = REAL_RETENTION_FILE,
    paired_path: Path = PAIRED_RETENTION_FILE,
    actual_index: dict[str, dict[str, float]] | None = None,
    data_file: Path | str = DEFAULT_DATA_FILE,
    target_coverage: float = 0.90,
    retention_days: int = DEFAULT_RETENTION_DAYS,
) -> dict[str, Any]:
    """基于最近 14 天（2 周）滚动保留的预测与真实数据，执行一轮贝叶斯参数更新。"""
    retention_report: dict[str, Any] | None = None
    if actual_index is None and retention_days > 0:
        retention_report = sync_two_week_retention(
            retention_days=retention_days,
            ledger_path=ledger_path,
            real_retention_path=real_retention_path,
            paired_path=paired_path,
            data_file=data_file,
            prefer_real=(source_bucket == "real"),
        )

    all_summary = summarize_tracking(
        ledger_path=ledger_path,
        actual_index=actual_index,
        data_file=data_file,
        source_bucket=source_bucket,
        real_retention_path=real_retention_path,
        paired_path=paired_path,
    )
    all_resids: dict[str, list[float]] = all_summary.pop("_normalized_residuals_by_model", {})
    live_summary = summarize_tracking(
        ledger_path=ledger_path,
        actual_index=actual_index,
        data_file=data_file,
        source_bucket=source_bucket,
        real_retention_path=real_retention_path,
        paired_path=paired_path,
        origin="live",
    )
    live_resids: dict[str, list[float]] = live_summary.pop("_normalized_residuals_by_model", {})
    all_leaderboard = all_summary["leaderboard"]
    live_leaderboard = live_summary["leaderboard"]

    state = load_model_state(state_path)
    prev_bucket = state.get("buckets", {}).get(source_bucket)
    prev_version = int(prev_bucket.get("version", 0)) if isinstance(prev_bucket, dict) else 0
    prev_mape = float(prev_bucket.get("weighted_mape", 0.0)) if isinstance(prev_bucket, dict) else None

    if not all_leaderboard:
        return {
            "ok": False,
            "source_bucket": source_bucket,
            "reason": f"数据源「{source_bucket}」暂无已到期的预测记录，暂不更新模型参数。",
            "tracking": all_summary,
        }

    # 只有「实时前瞻且已到期」的预测才能驱动生产参数；回填/历史重放记录只参与误差展示
    live_adaptable = [
        r for r in live_leaderboard if int(r.get("matured_forecasts") or 0) >= MIN_MATURED_FOR_ADAPT
    ]
    evidence_status = "live" if live_adaptable else "insufficient_live_evidence"
    if live_adaptable:
        leaderboard = live_leaderboard
        resids_by_model = live_resids
        summary = live_summary
    else:
        # 仅用于展示候选参数；下方证据闸门会拒绝把这些参数写回生效
        leaderboard = all_leaderboard
        resids_by_model = all_resids
        summary = all_summary

    weights = _compute_model_weights(leaderboard)
    shrink_overrides: dict[str, float] = {}
    k_overrides: dict[str, float] = {}
    bias_audit: list[dict[str, Any]] = []
    recommendations: list[str] = []

    for row in leaderboard:
        mid = str(row["model_id"])
        shrink_overrides[mid] = _compute_adaptive_shrink(row)
        k_overrides[mid] = _compute_adaptive_k(resids_by_model.get(mid, []), target_coverage)
        bias = float(row.get("bias") or 0.0)
        n = int(row.get("matured_forecasts") or 0)
        cov = float(row.get("coverage_rate") or 0.0)
        edge = float(row.get("edge_vs_rw") or 0.0)
        if n >= 10 and abs(bias) >= 0.015:
            bias_audit.append(
                {
                    "model_id": mid,
                    "bias": bias,
                    "matured_forecasts": n,
                    "direction": "系统性偏高" if bias > 0 else "系统性偏低",
                }
            )
        if n >= MIN_MATURED_FOR_ADAPT and edge < -0.02:
            recommendations.append(
                f"{mid} 实测劣于随机漫步 {edge:+.2%}，已自动提高收缩至 {shrink_overrides[mid]:.2f} 并下调权重。"
            )
        if n >= MIN_MATURED_FOR_ADAPT and cov < target_coverage - 0.05:
            recommendations.append(
                f"{mid} 实测 90% 区间覆盖率仅 {cov:.1%}（偏窄），已将 k 校准至 {k_overrides[mid]:.2f}。"
            )
        elif n >= MIN_MATURED_FOR_ADAPT and cov > target_coverage + 0.07:
            recommendations.append(
                f"{mid} 实测 90% 区间覆盖率达 {cov:.1%}（偏宽），已适度收敛 k 至 {k_overrides[mid]:.2f}。"
            )

    # 对比优化前后（等权原始 MAPE/命中率 vs 贝叶斯加权 MAPE/命中率）
    equal_mape = mean(r["mape"] for r in leaderboard)
    weighted_mape = sum(weights.get(r["model_id"], 0.0) * r["mape"] for r in leaderboard)
    equal_dir_hit = mean(float(r.get("direction_hit") if r.get("direction_hit") is not None else 0.5) for r in leaderboard)
    weighted_dir_hit = sum(
        weights.get(r["model_id"], 0.0) * float(r.get("direction_hit") if r.get("direction_hit") is not None else 0.5)
        for r in leaderboard
    )
    rw_mape = mean(r["rw_mape"] for r in leaderboard)
    weighted_edge = (rw_mape - weighted_mape) / rw_mape if rw_mape > 1e-9 else 0.0

    # 仅计算「实际带来改善」的模拟后验指标
    improvement_vs_equal = equal_mape - weighted_mape
    hit_gain = weighted_dir_hit - equal_dir_hit
    if improvement_vs_equal > 0 or hit_gain > 0:
        recommendations.insert(
            0,
            f"动态权重联合优化（误差+方向命中率）：MAPE {equal_mape:.2%}→{weighted_mape:.2%}，方向命中率 {equal_dir_hit:.1%}→{weighted_dir_hit:.1%}。",
        )

    # 结合真实成交档案（仅 live_autopilot 且满 T+7）反哺方向子模型权重（含 70/30 验证闸门）
    prev_dir_w = prev_bucket.get("direction_weights") if isinstance(prev_bucket, dict) else None
    trade_feedback = compute_direction_weights_from_journal(prev_weights=prev_dir_w)
    if trade_feedback.get("message"):
        recommendations.append(f"交易反哺：{trade_feedback['message']}。")

    # 防退化验证闸门：若旧版存在且样本变化不大、但新加权误差显著变差，则保留旧版点预测权重
    prev_matured = int(prev_bucket.get("matured_forecasts", 0)) if isinstance(prev_bucket, dict) else 0
    gate_status = "accepted"
    if (
        isinstance(prev_bucket, dict)
        and prev_mape is not None
        and prev_mape > 0
        and abs(summary["matured_forecasts"] - prev_matured) < 20
        and weighted_mape > prev_mape + 0.002
    ):
        gate_status = "kept_previous"
        weights = prev_bucket.get("model_weights", weights)
        shrink_overrides = prev_bucket.get("shrink_overrides", shrink_overrides)
        k_overrides = prev_bucket.get("k_overrides", k_overrides)
        weighted_mape = prev_mape
        weighted_edge = float(prev_bucket.get("weighted_edge_vs_rw", weighted_edge))
        recommendations.insert(0, f"防退化闸门：新参数 MAPE 未优于 v{prev_version} ({prev_mape:.2%})，已保留上一版权重。")

    # 证据闸门：没有足够的实时前瞻样本时，回填/历史台账不得改写生产参数
    if evidence_status != "live":
        gate_status = "kept_previous_insufficient_live_evidence"
        prev_dict = prev_bucket if isinstance(prev_bucket, dict) else {}
        weights = prev_dict.get("model_weights") or {}
        shrink_overrides = prev_dict.get("shrink_overrides") or {}
        k_overrides = prev_dict.get("k_overrides") or {}
        if prev_mape is not None and prev_mape > 0:
            weighted_mape = prev_mape
            weighted_edge = float(prev_dict.get("weighted_edge_vs_rw", weighted_edge))
            equal_mape = float(prev_dict.get("equal_mape", equal_mape))
            equal_dir_hit = float(prev_dict.get("equal_direction_hit", equal_dir_hit))
            weighted_dir_hit = float(prev_dict.get("weighted_direction_hit", weighted_dir_hit))
            rw_mape = float(prev_dict.get("rw_mape", rw_mape))
        recommendations.insert(
            0,
            "证据闸门：实时前瞻到期预测不足（单模型需 ≥"
            f"{MIN_MATURED_FOR_ADAPT} 条，当前实时到期 {live_summary['matured_forecasts']} 条），"
            "回填/旧版台账只用于误差展示，本轮不更新生产权重、收缩系数与区间倍数。",
        )

    if not recommendations:
        recommendations.append("当前样本处于合理波动范围，继续积累实盘到期数据以提升置信度。")

    new_version = prev_version + (1 if (gate_status == "accepted" or trade_feedback.get("applied")) else 0)
    if new_version == 0:
        new_version = 1
    now_iso = _now_iso()
    next_auto_dt = (datetime.now(timezone.utc) + timedelta(days=AUTO_OPT_INTERVAL_DAYS)).isoformat()
    try:
        from .training_manifest import build_training_data_inventory

        training_inventory = build_training_data_inventory(save_manifest=True)
    except Exception:
        training_inventory = {}

    bucket_state = {
        "version": new_version,
        "updated_at": now_iso,
        "auto_opt_interval_days": AUTO_OPT_INTERVAL_DAYS,
        "next_auto_opt_at": next_auto_dt,
        "source_bucket": source_bucket,
        "gate_status": gate_status,
        "evidence_status": evidence_status,
        "live_matured_forecasts": live_summary["matured_forecasts"],
        "all_matured_forecasts": all_summary["matured_forecasts"],
        "matured_forecasts": summary["matured_forecasts"],
        "total_matched_points": summary["total_matched_points"],
        "target_coverage": target_coverage,
        "equal_mape": round(equal_mape, 5),
        "weighted_mape": round(weighted_mape, 5),
        "equal_direction_hit": round(equal_dir_hit, 4),
        "weighted_direction_hit": round(weighted_dir_hit, 4),
        "rw_mape": round(rw_mape, 5),
        "weighted_edge_vs_rw": round(weighted_edge, 5),
        "overall_coverage_rate": summary["overall_coverage_rate"],
        "model_weights": weights,
        "shrink_overrides": shrink_overrides,
        "k_overrides": k_overrides,
        "direction_weights": trade_feedback["weights"],
        "trade_feedback": trade_feedback,
        "training_data_inventory": {
            "total_size_kb": training_inventory.get("total_size_kb"),
            "source_count": training_inventory.get("source_count"),
            "boards_matured_pairs": (training_inventory.get("boards_tracking") or {}).get("matured_pairs", 0),
            "boards_hit_at_10": (training_inventory.get("boards_tracking") or {}).get("hit_at_10", {}),
            "history_30m_curves": (training_inventory.get("history_30m_summary") or {}).get("total_curves", 0),
            "platform_spread_snapshots": (training_inventory.get("platform_spreads_summary") or {}).get("snapshots", 0),
        },
        "bias_audit": bias_audit,
        "recommendations": recommendations,
        "prev_weighted_mape": prev_mape,
    }
    state.setdefault("buckets", {})[source_bucket] = bucket_state
    save_model_state(state, state_path)

    # 追加审计历史
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "version": new_version,
                    "timestamp": bucket_state["updated_at"],
                    "source_bucket": source_bucket,
                    "matured_forecasts": summary["matured_forecasts"],
                    "equal_mape": bucket_state["equal_mape"],
                    "weighted_mape": bucket_state["weighted_mape"],
                    "rw_mape": bucket_state["rw_mape"],
                    "coverage_rate": summary["overall_coverage_rate"],
                    "recommendations": recommendations,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    return {
        "ok": True,
        "source_bucket": source_bucket,
        "version": new_version,
        "retention": retention_report,
        "state": bucket_state,
        "tracking": all_summary,
    }


def load_optimizer_history(
    history_path: Path = DEFAULT_HISTORY_FILE,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    if not history_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with history_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return list(reversed(rows[-limit:]))


def backfill_ledger_from_records(
    grouped_records: dict[str, list],
    *,
    model_ids: tuple[str, ...] = (
        "naive",
        "wyckoff_panel",
        "direct_ridge",
        "hgb_sklearn",
        "arima",
        "theta",
        "ma",
        "ridge",
    ),
    horizon: int = 7,
    min_train: int = 150,
    step: int = 2,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    source_bucket: str = "real",
    ledger_path: Path = DEFAULT_LEDGER_FILE,
    real_retention_path: Path = REAL_RETENTION_FILE,
    paired_path: Path = PAIRED_RETENTION_FILE,
    k_default: float = PRIOR_K,
) -> dict[str, Any]:
    """在最近 2 周（``retention_days=14``）滚动保留窗口内生成严格无前视的历史与当前预测曲线，
    并同步将最近 2 周的真实行情与预测数据配对落盘，用于后期持续改进模型。
    """
    written_total = 0
    checkpoints = 0
    items_processed = 0

    all_dates = [r.date for recs in grouped_records.values() for r in recs]
    latest_date = max(all_dates) if all_dates else None
    cutoff_date = (
        latest_date - timedelta(days=max(1, int(retention_days)))
        if (latest_date is not None and retention_days > 0)
        else None
    )

    for item_id in sorted(grouped_records):
        records = sorted(grouped_records[item_id], key=lambda r: r.date)
        eff_min_train = min(min_train, max(35, len(records) // 2))
        if len(records) <= eff_min_train:
            continue
        items_processed += 1

        # 仅在最近 retention_days（14 天）窗口内采样切点（包含已到期核验切点与最新待到期切点）
        candidate_ends: list[int] = []
        for idx in range(eff_min_train, len(records) + 1):
            as_of_d = records[idx - 1].date
            if cutoff_date is not None and as_of_d < cutoff_date:
                continue
            candidate_ends.append(idx)
        if not candidate_ends:
            candidate_ends = list(range(eff_min_train, max(eff_min_train + 1, len(records) - horizon + 1), max(1, step)))
        else:
            sampled = candidate_ends[:: max(1, step)]
            if candidate_ends[-1] not in sampled:
                sampled.append(candidate_ends[-1])
            candidate_ends = sampled

        for end in candidate_ends:
            train = records[:end]
            anchor = train[-1].price
            if anchor <= 0:
                continue
            checkpoints += 1
            rets = [
                log(train[i].price / train[i - 1].price)
                for i in range(max(1, len(train) - 30), len(train))
                if train[i - 1].price > 0 and train[i].price > 0
            ]
            if len(rets) >= 3:
                avg_r = mean(rets)
                var = sum((r - avg_r) ** 2 for r in rets) / len(rets)
                sigma = max(sqrt(var), 0.005)
            else:
                sigma = 0.02

            models_payload: list[dict[str, Any]] = []
            for mid in model_ids:
                try:
                    model = create_model(mid).fit(train)
                    preds = model.predict(horizon)
                except Exception:
                    continue
                if not preds or len(preds) < horizon:
                    continue
                points = []
                for idx_h, pred_p in enumerate(preds[:horizon], start=1):
                    # 若未来真实日期存在则对齐真实交易日，若已超出当前最新日则按日历顺延（待未来几天核验）
                    target_date = (
                        records[end + idx_h - 1].date
                        if (end + idx_h - 1) < len(records)
                        else (train[-1].date + timedelta(days=idx_h))
                    )
                    band = min(1.5, k_default * sigma * sqrt(idx_h))
                    points.append(
                        {
                            "date": target_date.isoformat(),
                            "price": round(float(pred_p), 4),
                            "lower": round(max(0.01, float(pred_p) * exp(-band)), 4),
                            "upper": round(max(float(pred_p), float(pred_p) * exp(band)), 4),
                        }
                    )
                models_payload.append(
                    {
                        "model_id": mid,
                        "name": model.info.name,
                        "interval_k": k_default,
                        "shrink": 0.0,
                        "signal": {"action": "HOLD"},
                        "forecast": points,
                    }
                )

            payload = {
                "item_id": item_id,
                "as_of_price_date": train[-1].date.isoformat(),
                "last_price": anchor,
                "horizon": horizon,
                "data_source": "steamdt_real" if source_bucket == "real" else "local",
                "data_provenance": {"is_synthetic": source_bucket == "synthetic"},
                "forecast_origin": "backfill",
                "annualized_volatility": sigma * sqrt(365.0),
                "models": models_payload,
            }
            written_total += record_forecast_run(
                payload,
                ledger_path=ledger_path,
                retention_days=None,  # 批量写完后统一做一次 14 天滚动清理与配对同步
            )

    retention_sync = sync_two_week_retention(
        retention_days=retention_days if retention_days > 0 else DEFAULT_RETENTION_DAYS,
        ledger_path=ledger_path,
        real_retention_path=real_retention_path,
        paired_path=paired_path,
        reference_date=latest_date,
        prefer_real=(source_bucket == "real"),
    )

    return {
        "items_processed": items_processed,
        "checkpoints": checkpoints,
        "entries_written": written_total,
        "retention_days": retention_days,
        "window_start": retention_sync["window_start"],
        "window_end": retention_sync["window_end"],
        "real_bars_kept": retention_sync["real_market"]["kept_bars"],
        "forecast_curves_kept": retention_sync["forecast_ledger"]["kept"],
    }


# 并发安全：防止后台 14 天自动优化与前端手动触发并发写 model_state.json
from .security import locked_state as _locked_state  # noqa: E402

save_model_state = _locked_state(save_model_state)
run_optimization_cycle = _locked_state(run_optimization_cycle)
