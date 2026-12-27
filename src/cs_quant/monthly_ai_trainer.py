"""月度多 AI 协助训练与策略进化引擎（Monthly AI Meta-Trainer）。

定位：
  - 底层：保留 ``auto_optimizer.py`` 每 14 天纯数学贝叶斯权重更新（稳健低方差）。
  - 高层：每 30 天（每月 1 次）由已配置的多 AI 大模型对过去 30 天真实数据做联合诊断：
      * 本地模型误差与命中率（``auto_optimizer`` / ``model_state.json``）
      * AI 模拟托管盈亏归因与 T+7 执行统计（``ai_autopilot_account.json``）
      * 多 AI 委员会历史意见分布（``ai_committee_opinions.jsonl``）
      * 实盘账本摘要（如存在）
    输出**严格白名单内的数值调参提案**（严禁改代码）：
      * ``direction_weights``: ``lr`` / ``hgb`` / ``et``（归一化且单月步长 ``<= ±0.15``）
      * ``buy_threshold`` / ``take_profit_pct`` / ``stop_loss_pct`` / ``consensus_blend_alpha``
  - **硬性样本外回测体检闸门**：
      提案必须与现网基线在真实历史面板上跑严格因果回测（T+7 + 真实卖出费），
      仅当 ``net_return >= base_return`` 且 ``max_drawdown <= base_drawdown + 0.01``
      才标记为 ``passed_gate = True``！
  - **完整版本留痕与一键回滚**：支持手动应用提案与一键恢复上一版权重。
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .ai_autopilot import (
    AutopilotConfig,
    DEFAULT_AUTOPILOT_FILE,
    load_autopilot_account,
    run_autopilot_simulation,
)
from .ai_committee import get_committee_settings, summarize_committee_status
from .auto_optimizer import (
    DEFAULT_DIRECTION_WEIGHTS,
    DEFAULT_STATE_FILE,
    get_active_direction_weights,
    load_model_state,
    save_model_state,
)
from .config import DATA_DIR
from .llm_providers import call_chat_completions, get_llm_runtimes_by_ids
from .real_data import load_real_kline_dataset


MONTHLY_TRAIN_INTERVAL_DAYS = 30
DEFAULT_HISTORY_FILE = DATA_DIR / "monthly_ai_training_history.jsonl"
DEFAULT_TRAIN_STATE_FILE = DATA_DIR / "monthly_ai_training_state.json"

_LOCK = threading.RLock()

# 严格参数安全白名单与单月最大步长
_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "buy_threshold": (0.01, 0.12),
    "take_profit_pct": (0.04, 0.35),
    "stop_loss_pct": (0.04, 0.25),
    "consensus_blend_alpha": (0.0, 0.40),
}
_MAX_WEIGHT_STEP = 0.15


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _normalize_dir_weights(raw: dict[str, Any] | None, prev: dict[str, float]) -> dict[str, float]:
    keys = ("lr", "hgb", "et")
    if not isinstance(raw, dict):
        return dict(prev)
    proposed: dict[str, float] = {}
    for k in keys:
        try:
            v = float(raw.get(k, prev[k]))
        except (TypeError, ValueError):
            v = prev[k]
        # 限制单月最大变动幅度 ±0.15，且单项区间 [0.10, 0.70]
        v = _clamp(v, prev[k] - _MAX_WEIGHT_STEP, prev[k] + _MAX_WEIGHT_STEP)
        v = _clamp(v, 0.10, 0.70)
        proposed[k] = v
    # 投影到带界单纯形：{0.10 <= w_k <= 0.70, sum = 1.0}
    tot = sum(proposed.values()) or 1.0
    vals = {k: proposed[k] / tot for k in keys}
    for _ in range(10):
        excess = 0.0
        free_hi = []
        free_lo = []
        for k in keys:
            if vals[k] > 0.70:
                excess += vals[k] - 0.70
                vals[k] = 0.70
            elif vals[k] < 0.10:
                excess -= 0.10 - vals[k]
                vals[k] = 0.10
            else:
                free_hi.append(k)
                free_lo.append(k)
        if abs(excess) < 1e-9:
            break
        targets = free_hi if excess > 0 else free_lo
        if not targets:
            break
        share = excess / len(targets)
        for k in targets:
            vals[k] = _clamp(vals[k] + share, 0.10, 0.70)
    norm = {k: round(vals[k], 4) for k in keys}
    diff = round(1.0 - sum(norm.values()), 4)
    adj_key = max(keys, key=lambda k: min(norm[k] - 0.10, 0.70 - norm[k]))
    norm[adj_key] = round(_clamp(norm[adj_key] + diff, 0.10, 0.70), 4)
    return norm


def _parse_json_obj(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if not m:
            return {}
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}


def _load_train_state(path: Path = DEFAULT_TRAIN_STATE_FILE) -> dict[str, Any]:
    with _LOCK:
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
            except Exception:
                pass
        return {"last_run_at": None, "last_applied_run_id": None, "previous_weights_backup": None}


def _save_train_state(st: dict[str, Any], path: Path = DEFAULT_TRAIN_STATE_FILE) -> None:
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_history(path: Path = DEFAULT_HISTORY_FILE, limit: int = 20) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    except Exception:
        return []
    return list(reversed(rows[-limit:]))


def _append_history(entry: dict[str, Any], path: Path = DEFAULT_HISTORY_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _build_diagnostic_digest(
    *,
    state_path: Path = DEFAULT_STATE_FILE,
    autopilot_path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """提炼近 30 天精炼量化诊断摘要（只喂聚合统计，不喂原始大文件）。"""
    opt_state = load_model_state(state_path)
    cur_weights = get_active_direction_weights(state_path=state_path)
    ap_acc = load_autopilot_account(autopilot_path)
    ap_cfg = ap_acc.get("config") or {}
    closed = (ap_acc.get("closed_trades") or [])[-40:]
    wins = sum(1 for t in closed if float(t.get("net_pnl") or 0.0) > 0)
    tot_realized = sum(float(t.get("net_pnl") or 0.0) for t in closed)
    committee_st = summarize_committee_status()
    # 拼入 real_desk 实盘账本摘要（若存在）
    realdesk_digest: dict[str, Any] = {}
    try:
        from .real_desk import load_real_accounts

        racc = load_real_accounts()
        fills = (racc.get("fills") or [])[-30:]
        realdesk_digest = {
            "open_lots": len(racc.get("lots") or []),
            "recent_fills": len(fills),
            "total_cash": round(sum(float(v.get("cash") or 0.0) for v in (racc.get("platforms") or {}).values()), 2),
        }
    except Exception:
        realdesk_digest = {}
    # 拼入最近 5 条 optimizer_history.jsonl 历史调参记录
    opt_hist_recent: list[dict[str, Any]] = []
    try:
        from .auto_optimizer import DEFAULT_HISTORY_FILE as OPT_HIST_FILE

        if OPT_HIST_FILE.exists():
            lines = [ln.strip() for ln in OPT_HIST_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for ln in lines[-5:]:
                obj = json.loads(ln)
                opt_hist_recent.append({"version": obj.get("version"), "timestamp": obj.get("timestamp"), "reason": obj.get("reason")})
    except Exception:
        opt_hist_recent = []
    return {
        "as_of_date": date.today().isoformat(),
        "current_direction_weights": cur_weights,
        "current_strategy_params": {
            "buy_threshold": float(ap_cfg.get("buy_threshold") or 0.03),
            "take_profit_pct": float(ap_cfg.get("take_profit_pct") or 0.12),
            "stop_loss_pct": float(ap_cfg.get("stop_loss_pct") or 0.08),
            "consensus_blend_alpha": 0.15,
        },
        "optimizer_version": opt_state.get("version"),
        "optimizer_updated_at": opt_state.get("updated_at"),
        "optimizer_history_recent": opt_hist_recent,
        "autopilot_summary": {
            "open_lots": len(ap_acc.get("open_lots") or []),
            "closed_trades_recent": len(closed),
            "win_rate_recent": round(wins / len(closed), 4) if closed else None,
            "realized_pnl_recent": round(tot_realized, 2),
            "cash": round(float(ap_acc.get("cash") or 0.0), 2),
            "t7_lock_blocks": int(ap_acc.get("t7_lock_blocks") or 0),
        },
        "real_desk_summary": realdesk_digest,
        "ai_committee_opinions_count": committee_st.get("total_opinions", 0),
        "ai_committee_by_source": committee_st.get("by_source", {}),
        "ai_committee_accuracy_pk": committee_st.get("accuracy_pk", {}),
    }


def _evaluate_params_backtest(
    grouped: dict[str, Any],
    *,
    buy_threshold: float,
    take_profit_pct: float,
    stop_loss_pct: float,
    lookback_days: int = 60,
) -> dict[str, float]:
    """在真实历史面板上跑严格因果 T+7 策略回测，返回净收益 / 最大回撤 / 胜率 / 笔数。"""
    cfg = AutopilotConfig(
        initial_capital=10_000.0,
        platform="buff",
        engine="wyckoff_panel",
        horizon=7,
        lookback_days=lookback_days,
        rebalance_every=3,
        refit_every=15,
        max_positions=6,
        buy_threshold=buy_threshold,
        take_profit_pct=take_profit_pct,
        stop_loss_pct=stop_loss_pct,
    )
    res = run_autopilot_simulation(cfg, grouped=grouped)
    s = res.get("summary") or {}
    return {
        "total_return": round(float(s.get("total_return") or 0.0), 4),
        "max_drawdown": round(float(s.get("max_drawdown") or 0.0), 4),
        "win_rate": round(float(s.get("win_rate") or 0.0), 4),
        "trade_count": int(s.get("closed_trades") or 0),
        "sharpe": round(float(s.get("sharpe") or 0.0), 3),
    }


def run_monthly_ai_training(
    *,
    profile_ids: list[str] | None = None,
    auto_apply: bool | None = None,
    trigger_source: str = "manual",
    grouped: dict[str, Any] | None = None,
    state_path: Path = DEFAULT_STATE_FILE,
    history_path: Path = DEFAULT_HISTORY_FILE,
    train_state_path: Path = DEFAULT_TRAIN_STATE_FILE,
) -> dict[str, Any]:
    """执行一轮多 AI 协助月度训练提案与样本外回测体检。"""
    settings = get_committee_settings()
    eff_pids = list(profile_ids) if profile_ids else list(settings.get("profile_ids") or [])
    runtimes = get_llm_runtimes_by_ids(eff_pids)
    if not runtimes:
        raise RuntimeError("尚未配置 AI 模型服务商，请先在「系统 ▾ → AI 模型」添加至少一个模型")

    eff_auto_apply = bool(settings.get("monthly_auto_apply")) if auto_apply is None else bool(auto_apply)
    digest = _build_diagnostic_digest(state_path=state_path)
    prev_weights = dict(digest["current_direction_weights"])
    base_params = dict(digest["current_strategy_params"])

    sys_prompt = (
        "你是量化交易系统首席策略研究员。请基于过去 30 天的本地模型权重、模拟账户成交归因与误差摘要，"
        "给出下一月度的**保守参数微调提案**。只能调整以下白名单数值参数，严禁编造数据。\n"
        "必须严格只返回一个 JSON 对象：\n"
        '{"diagnosis":"2-4句诊断过去一个月的问题与机会",'
        '"direction_weights":{"lr":0.45,"hgb":0.30,"et":0.25},'
        '"buy_threshold":0.03,'
        '"take_profit_pct":0.12,'
        '"stop_loss_pct":0.08,'
        '"consensus_blend_alpha":0.15,'
        '"rationale":"简明解释为何如此微调（每项权重单月变化不超过 ±0.15）"}'
    )
    user_prompt = "最近 30 天量化系统聚合诊断摘要如下：\n" + json.dumps(digest, ensure_ascii=False)

    proposals: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []

    def _ask_one(rt: dict[str, str]) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
        try:
            content, _ = call_chat_completions(
                base_url=rt["base_url"],
                api_key=rt["api_key"],
                model=rt["model"],
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                timeout=60,
                temperature=0.2,
                max_tokens=900,
                json_mode=True,
            )
            obj = _parse_json_obj(content)
            norm_w = _normalize_dir_weights(obj.get("direction_weights"), prev_weights)
            params: dict[str, float] = {}
            for k, (lo, hi) in _PARAM_BOUNDS.items():
                try:
                    raw_v = float(obj.get(k, base_params[k]))
                except (TypeError, ValueError):
                    raw_v = base_params[k]
                params[k] = round(_clamp(raw_v, lo, hi), 4)
            return {
                "profile_id": rt.get("profile_id"),
                "label": rt.get("label") or rt.get("provider_name"),
                "model": rt.get("model"),
                "direction_weights": norm_w,
                "params": params,
                "diagnosis": str(obj.get("diagnosis") or ""),
                "rationale": str(obj.get("rationale") or ""),
            }, None
        except Exception as exc:
            return None, {"label": str(rt.get("label") or rt.get("provider_name")), "model": str(rt.get("model") or ""), "error": str(exc)}

    with ThreadPoolExecutor(max_workers=max(1, min(len(runtimes), 4))) as ex:
        futs = [ex.submit(_ask_one, rt) for rt in runtimes]
        for fut in as_completed(futs):
            prop, err = fut.result()
            if prop is not None:
                proposals.append(prop)
            elif err is not None:
                failed.append(err)

    if not proposals:
        msg = "；".join(f"{f['label']}({f['model']}): {f['error']}" for f in failed) or "全部 AI 模型提案失败"
        raise RuntimeError(msg)

    # 计算多模型平均提案
    avg_w_raw = {
        k: sum(p["direction_weights"][k] for p in proposals) / len(proposals)
        for k in ("lr", "hgb", "et")
    }
    consensus_weights = _normalize_dir_weights(avg_w_raw, prev_weights)
    consensus_params = {
        k: round(sum(p["params"][k] for p in proposals) / len(proposals), 4)
        for k in _PARAM_BOUNDS
    }

    # 硬性样本外回测体检闸门（如果本地有真实数据）
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    base_bt = None
    cand_bt = None
    passed_gate = False
    gate_reason = "本地真实标的不足，跳过回测闸门（仅保存建议报告）"
    if len(grouped) >= 12:
        try:
            base_bt = _evaluate_params_backtest(
                grouped,
                buy_threshold=base_params["buy_threshold"],
                take_profit_pct=base_params["take_profit_pct"],
                stop_loss_pct=base_params["stop_loss_pct"],
            )
            cand_bt = _evaluate_params_backtest(
                grouped,
                buy_threshold=consensus_params["buy_threshold"],
                take_profit_pct=consensus_params["take_profit_pct"],
                stop_loss_pct=consensus_params["stop_loss_pct"],
            )
            ret_ok = cand_bt["total_return"] >= base_bt["total_return"]
            dd_ok = cand_bt["max_drawdown"] <= base_bt["max_drawdown"] + 0.01
            passed_gate = bool(ret_ok and dd_ok)
            gate_reason = (
                f"通过闸门：净收益 {base_bt['total_return']*100:+.2f}% → {cand_bt['total_return']*100:+.2f}%，"
                f"回撤 {base_bt['max_drawdown']*100:.2f}% → {cand_bt['max_drawdown']*100:.2f}%"
                if passed_gate
                else f"未通过闸门（不自动上线）：净收益 {base_bt['total_return']*100:+.2f}% → {cand_bt['total_return']*100:+.2f}%，"
                     f"回撤 {base_bt['max_drawdown']*100:.2f}% → {cand_bt['max_drawdown']*100:.2f}%"
            )
        except Exception as exc:
            gate_reason = f"回测校验异常（不自动上线）：{exc}"

    run_id = datetime.now(timezone.utc).strftime("mt_%Y%m%d_%H%M%S")
    record = {
        "run_id": run_id,
        "timestamp": _now_iso(),
        "date": date.today().isoformat(),
        "trigger_source": trigger_source,
        "prev_direction_weights": prev_weights,
        "consensus_direction_weights": consensus_weights,
        "base_params": base_params,
        "consensus_params": consensus_params,
        "proposals": proposals,
        "failed_models": failed,
        "baseline_backtest": base_bt,
        "candidate_backtest": cand_bt,
        "passed_gate": passed_gate,
        "gate_reason": gate_reason,
        "applied": False,
        "digest": digest,
    }

    st = _load_train_state(train_state_path)
    st["last_run_at"] = _now_iso()
    st["last_run_date"] = date.today().isoformat()
    _append_history(record, history_path)
    _save_train_state(st, train_state_path)

    if eff_auto_apply and passed_gate:
        apply_monthly_proposal(
            run_id,
            state_path=state_path,
            history_path=history_path,
            train_state_path=train_state_path,
        )
        record["applied"] = True

    # 可选：若已配置 Webhook，自动推送月度诊断与回测结果
    try:
        from .real_desk import get_webhook_status, send_webhook_alert

        if get_webhook_status().get("configured"):
            send_webhook_alert(
                f"月度多 AI 策略训练报告 ({record['date']})",
                f"触发：{trigger_source}\n{gate_reason}\n"
                f"权重：{prev_weights} → {consensus_weights}\n"
                f"已自动应用：{'是' if record['applied'] else '否'}",
            )
    except Exception:
        pass

    return record


def apply_monthly_proposal(
    run_id: str,
    *,
    state_path: Path = DEFAULT_STATE_FILE,
    history_path: Path = DEFAULT_HISTORY_FILE,
    train_state_path: Path = DEFAULT_TRAIN_STATE_FILE,
    autopilot_path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """应用指定月度 AI 提案的 direction_weights 与白名单策略阈值，并保留完整备份供一键回滚。"""
    history = _load_history(history_path, limit=50)
    target = next((r for r in history if r.get("run_id") == run_id), None)
    if not target:
        raise ValueError(f"未找到月度训练记录：{run_id}")

    opt_state = load_model_state(state_path)
    prev_backup = get_active_direction_weights(state_path=state_path)
    new_weights = target.get("consensus_direction_weights") or DEFAULT_DIRECTION_WEIGHTS

    # 同步写入 model_state.json 的 buckets.real 分桶（direction_model 实时读取该位置）
    bucket = opt_state.setdefault("buckets", {}).setdefault("real", {})
    bucket["direction_weights"] = dict(new_weights)
    bucket["monthly_run_id"] = run_id
    bucket["monthly_applied_at"] = _now_iso()
    opt_state["updated_at"] = _now_iso()
    save_model_state(opt_state, state_path)

    # 同步更新模拟托管账户的白名单策略阈值（保留备份供回滚）
    prev_ap_params: dict[str, Any] = {}
    cand_params = target.get("consensus_params") or {}
    if autopilot_path.exists() and isinstance(cand_params, dict):
        try:
            ap_acc = load_autopilot_account(autopilot_path)
            cfg_d = ap_acc.setdefault("config", {})
            for pk in ("buy_threshold", "take_profit_pct", "stop_loss_pct"):
                if pk in cand_params:
                    prev_ap_params[pk] = cfg_d.get(pk)
                    lo, hi = _PARAM_BOUNDS[pk]
                    cfg_d[pk] = round(_clamp(float(cand_params[pk]), lo, hi), 4)
            from .ai_autopilot import save_autopilot_account

            save_autopilot_account(ap_acc, autopilot_path)
        except Exception:
            prev_ap_params = {}

    st = _load_train_state(train_state_path)
    st["previous_weights_backup"] = prev_backup
    st["previous_autopilot_params_backup"] = prev_ap_params
    st["last_applied_run_id"] = run_id
    st["last_applied_at"] = _now_iso()
    _save_train_state(st, train_state_path)
    return {
        "ok": True,
        "run_id": run_id,
        "applied_weights": new_weights,
        "applied_params": cand_params,
        "backup_weights": prev_backup,
        "backup_params": prev_ap_params,
    }


def rollback_monthly_proposal(
    *,
    state_path: Path = DEFAULT_STATE_FILE,
    train_state_path: Path = DEFAULT_TRAIN_STATE_FILE,
    autopilot_path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """一键回滚到上一次月度 AI 调参前的方向权重与策略阈值。"""
    st = _load_train_state(train_state_path)
    backup = st.get("previous_weights_backup")
    if not isinstance(backup, dict):
        raise ValueError("暂无可回滚的月度 AI 调参备份")
    opt_state = load_model_state(state_path)
    bucket = opt_state.setdefault("buckets", {}).setdefault("real", {})
    bucket["direction_weights"] = dict(backup)
    bucket["rolled_back_at"] = _now_iso()
    opt_state["updated_at"] = _now_iso()
    save_model_state(opt_state, state_path)

    prev_params = st.get("previous_autopilot_params_backup")
    if isinstance(prev_params, dict) and prev_params and autopilot_path.exists():
        try:
            ap_acc = load_autopilot_account(autopilot_path)
            cfg_d = ap_acc.setdefault("config", {})
            for pk, pv in prev_params.items():
                if pv is not None:
                    cfg_d[pk] = pv
            from .ai_autopilot import save_autopilot_account

            save_autopilot_account(ap_acc, autopilot_path)
        except Exception:
            pass

    st["last_applied_run_id"] = None
    st["previous_weights_backup"] = None
    st["previous_autopilot_params_backup"] = None
    _save_train_state(st, train_state_path)
    return {"ok": True, "restored_weights": backup, "restored_params": prev_params}


def get_monthly_training_status(
    *,
    history_path: Path = DEFAULT_HISTORY_FILE,
    train_state_path: Path = DEFAULT_TRAIN_STATE_FILE,
    state_path: Path = DEFAULT_STATE_FILE,
) -> dict[str, Any]:
    st = _load_train_state(train_state_path)
    settings = get_committee_settings()
    last_date_str = st.get("last_run_date")
    days_since = None
    days_until_next = 0
    if last_date_str:
        try:
            d = date.fromisoformat(str(last_date_str)[:10])
            days_since = (date.today() - d).days
            days_until_next = max(0, MONTHLY_TRAIN_INTERVAL_DAYS - days_since)
        except ValueError:
            pass
    return {
        "interval_days": MONTHLY_TRAIN_INTERVAL_DAYS,
        "monthly_auto_enabled": bool(settings.get("monthly_auto_enabled", True)),
        "monthly_auto_apply": bool(settings.get("monthly_auto_apply", False)),
        "last_run_at": st.get("last_run_at"),
        "last_run_date": last_date_str,
        "days_since_last": days_since,
        "days_until_next": days_until_next,
        "last_applied_run_id": st.get("last_applied_run_id"),
        "can_rollback": isinstance(st.get("previous_weights_backup"), dict),
        "active_direction_weights": get_active_direction_weights(state_path=state_path),
        "history": _load_history(history_path, limit=12),
    }


def maybe_run_monthly_ai_training() -> dict[str, Any] | None:
    """供 auto_sync.py 每月自动调用一次；未满 30 天或未配置 AI 时静默跳过。"""
    settings = get_committee_settings()
    if not settings.get("monthly_auto_enabled", True):
        return None
    st = _load_train_state()
    last_date_str = st.get("last_run_date")
    if last_date_str:
        try:
            if (date.today() - date.fromisoformat(str(last_date_str)[:10])).days < MONTHLY_TRAIN_INTERVAL_DAYS:
                return None
        except ValueError:
            pass
    if not get_llm_runtimes_by_ids(settings.get("profile_ids") or []):
        return None
    try:
        return run_monthly_ai_training(trigger_source="monthly_auto")
    except Exception:
        return None
