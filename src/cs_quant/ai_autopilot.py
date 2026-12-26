"""AI 托管自动交易引擎（Autonomous Multi-Item Simulated Portfolio）。

使用已训练的量化模型在真实 CS2 饰品市场（SteamDT 30 品 × 365 天日线 OHLC）上，
自主完成选品、置信度门控、资金分配、T+7 锁定管理、止盈止损及真实行情盈亏核算。

严格纪律（与实盘一致，绝无前视偏差或作弊）：
  - **严格因果性（Zero Lookahead）**：决策日 ``t`` 仅可见 ``<= t`` 的历史行情与
    目标日 ``<= t`` 的训练标签（strict purge），在 ``t+1`` 真实价格成交；
  - **精确往返成本**：复用 ``CostModel`` 精确乘法费率（手续费 + 提现费 + 价差 + 滑点）；
  - **强制 T+7 交易冷却期**：每个买入批次独立记录 ``unlock_date``，未到期严禁卖出；
  - **真实资金与整件下单**：遵守最小现金缓冲、单标的最大仓位、最大并发持仓数与整件取整；
  - **双模式支持**：
      1. ``run_autopilot_simulation``：近 N 天真实历史走势因果自动演练；
      2. 持久化托管账户（``data/ai_autopilot_account.json``）：支持从近 N 天初始化、
         每日执行 AI 自动调仓、按最新真实行情盯市结算并长期跟踪盈利。
"""

from __future__ import annotations

import json
import math
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .config import DATA_DIR
from .costs import DEFAULT_TRADE_LOCK_DAYS, CostModel, get_cost_preset
from .curve_microstructure import get_real_panel_context
from .data import MarketRecord
from .direction_model import _build_segment_daily, _item_segment, _precompute_item_features
from .real_data import load_real_kline_dataset
from .trade_journal import append_journal_entries


DEFAULT_AUTOPILOT_FILE = DATA_DIR / "ai_autopilot_account.json"

#: 各平台默认提现手续费率（场内卖出滚存不扣提现费，仅在余额提现到账时扣除）
DEFAULT_WITHDRAW_RATES: dict[str, float] = {
    "buff": 0.01,
    "buff_withdraw": 0.01,
    "auto_best": 0.0,
    "youpin": 0.01,
    "csfloat": 0.025,
    "c5": 0.01,
    "steam": 0.0,
    "otc_low": 0.0,
}

PLATFORM_NOTES: dict[str, str] = {
    "auto_best": "自动择优低费率（买入 0% · 卖出 2.0%）",
    "buff": "场内 2.5% · 提现 1.0%",
    "buff_withdraw": "场内 2.5% · 提现 1.0%",
    "youpin": "场内 2.0% · 提现 1.0%",
    "csfloat": "场内 2.0% · 提现 2.5% (Stripe/汇兑)",
    "c5": "场内 2.0% · 提现 1.0%",
    "steam": "买家付15%(实收86.96%) · 不可直接提现",
    "otc_low": "低成本自有渠道假设",
}

PLATFORM_DISPLAY_NAMES: dict[str, str] = {
    "auto_best": "自动择优低费率 (2.0%)",
    "buff": "网易 BUFF",
    "buff_withdraw": "网易 BUFF (含提现)",
    "youpin": "悠悠有品",
    "csfloat": "CSFloat",
    "c5": "C5GAME",
    "steam": "Steam 社区市场",
    "otc_low": "自有渠道",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_date(value: str | date | None) -> date:
    if isinstance(value, date):
        return value
    if value:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    return date.today()


def item_category(item_id: str) -> str:
    """将饰品归入清晰交易品类：gun / glove / knife / case / other。"""
    s = str(item_id)
    if "Gloves" in s or "Hand Wraps" in s:
        return "glove"
    if "★" in s:
        return "knife"
    if "Case" in s:
        return "case"
    if any(
        k in s
        for k in (
            "AK-47", "AWP", "M4A", "USP-S", "Glock-18", "Desert Eagle",
            "FAMAS", "Galil", "AUG", "SG 553", "SSG 08", "MAC-10",
            "MP9", "MP7", "UMP-45", "P90", "P250", "Five-SeveN", "Tec-9", "CZ75-Auto",
        )
    ):
        return "gun"
    return "other"


def item_matches_focus(item_id: str, price: float, focus: str) -> bool:
    """按用户偏好的品类与价位档位过滤候选池。"""
    f = (focus or "all").strip().lower()
    if f in {"", "all"}:
        return True
    cat = item_category(item_id)
    if f == "gun_glove_core":
        return cat in {"gun", "glove"} and price < 10_000.0
    if f == "gun":
        return cat == "gun"
    if f == "glove":
        return cat == "glove"
    if f == "knife":
        return cat == "knife"
    if f == "case":
        return cat == "case"
    if f == "tier_1000":
        return cat in {"gun", "glove"} and 1_000.0 <= price < 10_000.0
    if f == "tier_100":
        return cat in {"gun", "glove"} and 100.0 <= price < 1_000.0
    if f == "tier_10":
        return cat in {"gun", "glove"} and price < 100.0
    return True


@dataclass
class AutopilotConfig:
    initial_capital: float = 100_000.0
    platform: str = "buff"
    cost_mode: str = "fee_only"  # fee_only（买入0费/卖出仅平台费）| conservative（含双边价差与滑点）
    fee_rate: float | None = None
    withdraw_fee_rate: float | None = None
    engine: str = "blend"  # direction_stack | wyckoff_panel | blend
    focus: str = "all"  # all（枪皮/手套/刀皮/武器箱全部）| gun_glove_core | tier_1000 | tier_100 | tier_10 | gun | glove | knife | case
    horizon: int = 7
    lookback_days: int = 90
    rebalance_every: int = 7
    refit_every: int = 14
    max_positions: int = 5
    max_single_weight: float = 0.20
    cash_reserve: float = 0.10
    buy_threshold: float = 0.12
    stop_loss: float = 0.10
    take_profit: float = 0.15
    max_hold_days: int = 28
    max_drawdown_limit: float = 0.15
    sizing_mode: str = "inverse_vol"  # inverse_vol | equal | max_return
    min_order_notional: float = 100.0
    diversify_tiers: bool = True

    def normalized(self) -> "AutopilotConfig":
        engine = str(self.engine or "direction_stack").strip().lower()
        if engine not in {"direction_stack", "wyckoff_panel", "blend"}:
            engine = "direction_stack"
        sizing = str(self.sizing_mode or "inverse_vol").strip().lower()
        if sizing not in {"inverse_vol", "equal", "max_return"}:
            sizing = "inverse_vol"
        focus = str(self.focus or "all").strip().lower()
        if focus not in {"all", "gun_glove_core", "tier_1000", "tier_100", "tier_10", "gun", "glove", "knife", "case"}:
            focus = "all"
        cost_mode = str(self.cost_mode or "fee_only").strip().lower()
        if cost_mode not in {"fee_only", "conservative"}:
            cost_mode = "fee_only"
        horizon = max(3, min(30, int(self.horizon)))
        raw_plat = str(self.platform or "buff").strip().lower()
        if raw_plat == "auto_best":
            base_cm = CostModel(
                platform="auto_best",
                fee_rate=0.02,
                withdraw_fee_rate=0.0,
                half_spread=0.0,
                slippage=0.0,
                trade_lock_days=7,
            )
        else:
            base_cm = get_cost_preset(raw_plat)
        eff_fee = (
            max(0.0, min(0.30, float(self.fee_rate)))
            if self.fee_rate is not None
            else base_cm.fee_rate
        )
        eff_withdraw = (
            max(0.0, min(0.20, float(self.withdraw_fee_rate)))
            if self.withdraw_fee_rate is not None
            else DEFAULT_WITHDRAW_RATES.get(base_cm.platform, base_cm.withdraw_fee_rate)
        )
        max_hold = max(base_cm.trade_lock_days + 1, min(90, int(self.max_hold_days)))
        return AutopilotConfig(
            initial_capital=max(100.0, float(self.initial_capital)),
            platform=base_cm.platform,
            cost_mode=cost_mode,
            fee_rate=round(eff_fee, 5),
            withdraw_fee_rate=round(eff_withdraw, 5),
            engine=engine,
            focus=focus,
            horizon=horizon,
            lookback_days=max(14, min(260, int(self.lookback_days))),
            rebalance_every=max(1, min(14, int(self.rebalance_every))),
            refit_every=max(5, min(45, int(self.refit_every))),
            max_positions=max(1, min(50, int(self.max_positions))),
            max_single_weight=max(0.05, min(1.0, float(self.max_single_weight))),
            cash_reserve=max(0.0, min(0.60, float(self.cash_reserve))),
            buy_threshold=max(0.01, min(0.30, float(self.buy_threshold))),
            stop_loss=max(0.02, min(0.40, float(self.stop_loss))),
            take_profit=max(0.03, min(0.60, float(self.take_profit))),
            max_hold_days=max_hold,
            max_drawdown_limit=max(0.05, min(0.60, float(self.max_drawdown_limit))),
            sizing_mode=sizing,
            min_order_notional=max(10.0, float(self.min_order_notional)),
            diversify_tiers=bool(self.diversify_tiers),
        )


def _resolve_cost_models(cfg: AutopilotConfig) -> tuple[CostModel, CostModel, float]:
    """返回 (场内交易成本模型[无提现费], 含提现全成本模型, 提现费率)。

    默认 `cost_mode="fee_only"`（真实挂单口径）：
      - 买入 0% 手续费、0% 价差滑点；
      - 卖出仅扣平台交易手续费（不重复扣提现费）；
      - 提现手续费仅在资金离开平台时扣除一次。
    """
    raw_plat = str(cfg.platform or "buff").strip().lower()
    if raw_plat == "auto_best":
        # 自动择优主流低费率平台（买入 0% / 卖出最低 2.0% 悠悠有品口径）
        base = CostModel(
            platform="auto_best",
            fee_rate=0.02,
            withdraw_fee_rate=0.0,
            half_spread=0.0,
            slippage=0.0,
            trade_lock_days=7,
        )
    else:
        base = get_cost_preset(raw_plat)
    eff_fee = cfg.fee_rate if cfg.fee_rate is not None else base.fee_rate
    eff_withdraw = (
        cfg.withdraw_fee_rate
        if cfg.withdraw_fee_rate is not None
        else DEFAULT_WITHDRAW_RATES.get(base.platform, base.withdraw_fee_rate)
    )
    use_slip = str(getattr(cfg, "cost_mode", "fee_only") or "fee_only").lower() == "conservative"
    h_spread = base.half_spread if use_slip else 0.0
    slip = base.slippage if use_slip else 0.0
    trading_cm = CostModel(
        platform=base.platform,
        fee_rate=eff_fee,
        withdraw_fee_rate=0.0,
        half_spread=h_spread,
        slippage=slip,
        capital_rate_annual=base.capital_rate_annual,
        trade_lock_days=base.trade_lock_days,
    )
    full_cm = CostModel(
        platform=base.platform,
        fee_rate=eff_fee,
        withdraw_fee_rate=eff_withdraw,
        half_spread=h_spread,
        slippage=slip,
        capital_rate_annual=base.capital_rate_annual,
        trade_lock_days=base.trade_lock_days,
    )
    return trading_cm, full_cm, eff_withdraw


# 价格档位分层（用于多档位分散建仓，避免资金集中在单一价格区间）
PRICE_TIER_ORDER: tuple[str, ...] = ("sub50", "t50_100", "t100_300", "t300_1000", "t1000_plus")
PRICE_TIER_LABELS: dict[str, str] = {
    "sub50": "超低价<¥50",
    "t50_100": "几十元¥50-99",
    "t100_300": "百元低¥100-299",
    "t300_1000": "百元高¥300-999",
    "t1000_plus": "千元档≥¥1000",
}


def _price_tier_bucket(price: float) -> str:
    p = float(price)
    if p < 50.0:
        return "sub50"
    if p < 100.0:
        return "t50_100"
    if p < 300.0:
        return "t100_300"
    if p < 1000.0:
        return "t300_1000"
    return "t1000_plus"


def _plan_diversified_buys(
    candidates: list[tuple[str, dict[str, Any]]],
    close_map: dict[str, float],
    held_tier_counts: dict[str, int],
    cfg: AutopilotConfig,
    cm: CostModel,
    equity: float,
    investable_cash: float,
    slots_free: int,
) -> list[tuple[str, dict[str, Any], float, str, int]]:
    """在保证预期净收益的前提下，跨价格档位分散并最大化资金利用率与购入件数。

    返回列表元素为: ``(item_id, score_dict, target_budget, price_tier, planned_qty)``。
    """
    if slots_free <= 0 or investable_cash < cfg.min_order_notional or not candidates:
        return []

    cap_amt = max(cfg.min_order_notional, equity * cfg.max_single_weight)

    scored: list[dict[str, Any]] = []
    for iid, sc in candidates:
        raw_px = float(close_map.get(iid, 0.0))
        if raw_px <= 0:
            continue
        exec_px = raw_px * cm.buy_cost_multiplier
        if exec_px > min(cap_amt, investable_cash) + 1e-9:
            continue
        net_ret = cm.net_return(float(sc["exp_ret"]), cfg.horizon)
        edge = float(sc["edge"])
        vol = max(float(sc["vol"]), 0.01)
        if cfg.sizing_mode == "max_return":
            rank_score = max(0.0, net_ret) * max(0.05, edge)
        else:
            rank_score = max(0.01, edge) / vol
        scored.append(
            {
                "iid": iid,
                "sc": sc,
                "raw_px": raw_px,
                "exec_px": exec_px,
                "net_ret": net_ret,
                "edge": edge,
                "vol": vol,
                "rank_score": rank_score,
                "tier": _price_tier_bucket(raw_px),
            }
        )

    if not scored:
        return []

    # max_return 优先只挑扣费预期净收益为正的标的（不为了凑档位而买负期望标的）
    if cfg.sizing_mode == "max_return":
        pos_scored = [x for x in scored if x["net_ret"] > 0]
        if pos_scored:
            scored = pos_scored

    scored.sort(key=lambda x: (x["rank_score"], x["edge"]), reverse=True)

    if not cfg.diversify_tiers:
        chosen = scored[:slots_free]
        if cfg.sizing_mode == "max_return":
            out_legacy: list[tuple[str, dict[str, Any], float, str, int]] = []
            rem = investable_cash
            for x in chosen:
                if rem < cfg.min_order_notional:
                    break
                t_amt = min(cap_amt, rem)
                qty = math.floor(t_amt / x["exec_px"])
                if qty < 1 or qty * x["exec_px"] < cfg.min_order_notional:
                    continue
                out_legacy.append((x["iid"], x["sc"], round(qty * x["exec_px"], 2), x["tier"], qty))
                rem -= qty * x["exec_px"]
            return out_legacy
        rws = [1.0 if cfg.sizing_mode == "equal" else max(0.01, x["edge"]) / x["vol"] for x in chosen]
        w_sum = sum(rws) or 1.0
        out_leg2: list[tuple[str, dict[str, Any], float, str, int]] = []
        rem = investable_cash
        for x, rw in zip(chosen, rws):
            t_amt = min(cap_amt, investable_cash * (rw / w_sum), rem)
            qty = math.floor(t_amt / x["exec_px"])
            if qty < 1 or qty * x["exec_px"] < cfg.min_order_notional:
                continue
            out_leg2.append((x["iid"], x["sc"], round(qty * x["exec_px"], 2), x["tier"], qty))
            rem -= qty * x["exec_px"]
        return out_leg2

    # ---- 分层择优 + 零头资金回收（保证收益同时多档位分散、尽可能多购入） ----
    tier_counts: dict[str, int] = dict(held_tier_counts)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    # Pass 1: 优先覆盖当前尚未持有的价格档位，每档取预期收益最高且买得起的一只
    by_tier: dict[str, list[dict[str, Any]]] = {}
    for x in scored:
        by_tier.setdefault(x["tier"], []).append(x)

    uncovered_tiers = [t for t in PRICE_TIER_ORDER if t in by_tier and tier_counts.get(t, 0) == 0]
    uncovered_tiers.sort(key=lambda t: (by_tier[t][0]["rank_score"], by_tier[t][0]["edge"]), reverse=True)
    for t in uncovered_tiers:
        if len(selected) >= slots_free:
            break
        pick = by_tier[t][0]
        selected.append(pick)
        selected_ids.add(pick["iid"])
        tier_counts[t] = tier_counts.get(t, 0) + 1

    # Pass 2: 剩余槽位继续选高收益标的，对已占用档位施加柔和惩罚以促进跨档分散
    while len(selected) < slots_free:
        best_x = None
        best_adj = -1.0
        for x in scored:
            if x["iid"] in selected_ids:
                continue
            adj = x["rank_score"] * (0.85 ** tier_counts.get(x["tier"], 0))
            if adj > best_adj:
                best_adj = adj
                best_x = x
        if best_x is None:
            break
        selected.append(best_x)
        selected_ids.add(best_x["iid"])
        tier_counts[best_x["tier"]] = tier_counts.get(best_x["tier"], 0) + 1

    # 分配阶段 A：先保证每个入选标的至少拿到满足最小下单额的起步份数（避免低价档被权重抹掉）
    qty_map: dict[str, int] = {x["iid"]: 0 for x in selected}
    rem_cash = investable_cash
    by_id: dict[str, dict[str, Any]] = {x["iid"]: x for x in selected}
    tier_spent: dict[str, float] = {}

    for x in selected:
        min_qty = max(1, math.ceil(cfg.min_order_notional / x["exec_px"]))
        init_cost = min_qty * x["exec_px"]
        if init_cost <= min(cap_amt, rem_cash) + 1e-9:
            qty_map[x["iid"]] = min_qty
            rem_cash -= init_cost
            tier_spent[x["tier"]] = tier_spent.get(x["tier"], 0.0) + init_cost

    # 分配阶段 B：将剩余可用现金按「收益 × 档位均衡系数」逐件加仓，尽可能多购入并充分利用资金
    while rem_cash > 1e-6:
        best_add = None
        best_val = -1.0
        for x in selected:
            iid = x["iid"]
            next_qty = qty_map[iid] + 1
            if x["exec_px"] > rem_cash + 1e-9:
                continue
            if next_qty * x["exec_px"] > cap_amt + 1e-9:
                continue
            if cfg.sizing_mode == "equal":
                val = 1.0 / (qty_map[iid] + 1.0)
            elif cfg.sizing_mode == "max_return":
                # 收益最大化同时兼顾分散：略微抑制单一已重仓档位
                t_share = tier_spent.get(x["tier"], 0.0) / max(investable_cash, 1.0)
                val = max(x["rank_score"], 1e-6) * (0.65 + 0.35 * max(0.0, 1.0 - t_share * 2.0)) / ((qty_map[iid] + 1.0) ** 0.35)
            else:
                val = max(x["rank_score"], 1e-6) / ((qty_map[iid] + 1.0) ** 0.65)
            if val > best_val:
                best_val = val
                best_add = x
        if best_add is None:
            break
        iid = best_add["iid"]
        qty_map[iid] += 1
        rem_cash -= best_add["exec_px"]
        tier_spent[best_add["tier"]] = tier_spent.get(best_add["tier"], 0.0) + best_add["exec_px"]

    # 分配阶段 C：若仍有未使用的槽位与零头现金，回收资金再挑买得起的次优高分低价标的
    active_count = sum(1 for q in qty_map.values() if q > 0)
    if rem_cash >= cfg.min_order_notional and active_count < slots_free:
        for x in scored:
            if active_count >= slots_free or rem_cash < cfg.min_order_notional:
                break
            iid = x["iid"]
            if qty_map.get(iid, 0) > 0:
                continue
            min_qty = max(1, math.ceil(cfg.min_order_notional / x["exec_px"]))
            cost = min_qty * x["exec_px"]
            if cost <= min(cap_amt, rem_cash) + 1e-9:
                selected.append(x)
                by_id[iid] = x
                qty_map[iid] = min_qty
                rem_cash -= cost
                active_count += 1

    # 清理未达最小下单额或数量为 0 的条目
    out: list[tuple[str, dict[str, Any], float, str, int]] = []
    seen_out: set[str] = set()
    for x in selected:
        iid = x["iid"]
        if iid in seen_out:
            continue
        q = qty_map.get(iid, 0)
        if q < 1:
            continue
        cost = round(q * x["exec_px"], 2)
        if cost < cfg.min_order_notional:
            continue
        seen_out.add(iid)
        out.append((iid, x["sc"], cost, x["tier"], q))
    return out


def _cash_out_value(cash: float, market_value: float, trading_cm: CostModel, withdraw_rate: float) -> tuple[float, float, float, float]:
    """计算若当日全部平仓并提现到账的：(到手净值, 预计卖出滑点, 预计卖出交易费, 提现手续费)。"""
    liq_slip = market_value * trading_cm.side_slippage
    after_slip = market_value - liq_slip
    liq_trade_fee = after_slip * trading_cm.fee_rate
    in_platform_liq = cash + after_slip - liq_trade_fee
    withdraw_fee = max(0.0, in_platform_liq * withdraw_rate)
    cash_out_eq = in_platform_liq - withdraw_fee
    return cash_out_eq, liq_slip, liq_trade_fee, withdraw_fee


def _compute_platform_comparison(
    initial_capital: float,
    cash_in_platform: float,
    closed_trades: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
    source_cm: CostModel,
) -> list[dict[str, Any]]:
    """以同一套 AI 成交记录，横向对比各平台交易费+滑点+提现费后的真实到手盈亏。"""
    # 反推出若无平台费与滑点的原始现金变动，再用各平台精确费率重新核算
    rows: list[dict[str, Any]] = []
    # 使用原始成交金额精确重放
    base_platforms = ("buff", "youpin", "csfloat", "c5", "steam", "otc_low")
    use_slip = source_cm.side_slippage > 0
    for pkey in base_platforms:
        pcm = get_cost_preset(pkey)
        if not use_slip:
            pcm = CostModel(
                platform=pcm.platform,
                fee_rate=pcm.fee_rate,
                withdraw_fee_rate=pcm.withdraw_fee_rate,
                half_spread=0.0,
                slippage=0.0,
                capital_rate_annual=pcm.capital_rate_annual,
                trade_lock_days=pcm.trade_lock_days,
            )
        pw = DEFAULT_WITHDRAW_RATES.get(pkey, pcm.withdraw_fee_rate)
        sim_cash = initial_capital
        trade_fees = 0.0
        slip_fees = 0.0
        for tr in closed_trades:
            qty = float(tr["qty"])
            buy_px = float(tr["entry_price"])
            sell_px = float(tr["exit_price"])
            b_slip = qty * buy_px * pcm.side_slippage
            sim_cash -= qty * buy_px + b_slip
            slip_fees += b_slip
            s_gross = qty * sell_px
            s_slip = s_gross * pcm.side_slippage
            s_after_slip = s_gross - s_slip
            s_fee = s_after_slip * pcm.fee_rate
            sim_cash += s_after_slip - s_fee
            slip_fees += s_slip
            trade_fees += s_fee
        open_mv = 0.0
        for pos in open_positions:
            qty = float(pos["qty"])
            buy_px = float(pos["entry_raw_price"])
            mark_px = float(pos["mark_price"])
            b_slip = qty * buy_px * pcm.side_slippage
            sim_cash -= qty * buy_px + b_slip
            slip_fees += b_slip
            open_mv += qty * mark_px

        liq_slip = open_mv * pcm.side_slippage
        liq_after = open_mv - liq_slip
        liq_trade_fee = liq_after * pcm.fee_rate
        in_plat = sim_cash + liq_after - liq_trade_fee
        w_fee = max(0.0, in_plat * pw)
        out_eq = in_plat - w_fee
        out_pnl = out_eq - initial_capital
        all_in_fees = trade_fees + slip_fees + liq_slip + liq_trade_fee + w_fee
        full_cm = CostModel(
            platform=pkey,
            fee_rate=pcm.fee_rate,
            withdraw_fee_rate=pw,
            half_spread=pcm.half_spread,
            slippage=pcm.slippage,
        )
        trade_only_cm = CostModel(
            platform=pkey,
            fee_rate=pcm.fee_rate,
            withdraw_fee_rate=0.0,
            half_spread=pcm.half_spread,
            slippage=pcm.slippage,
        )
        rows.append(
            {
                "platform": pkey,
                "label": PLATFORM_DISPLAY_NAMES.get(pkey, pkey),
                "is_current": (pkey == source_cm.platform) or (source_cm.platform == "buff_withdraw" and pkey == "buff"),
                "fee_rate": round(pcm.fee_rate, 4),
                "withdraw_fee_rate": round(pw, 4),
                "round_trip_trade": round(trade_only_cm.round_trip_rate, 4),
                "round_trip_cash_out": round(full_cm.round_trip_rate, 4),
                "trade_fees": round(trade_fees + liq_trade_fee, 2),
                "slippage_fees": round(slip_fees + liq_slip, 2),
                "withdraw_fee": round(w_fee, 2),
                "all_in_fees": round(all_in_fees, 2),
                "cash_out_equity": round(out_eq, 2),
                "cash_out_pnl": round(out_pnl, 2),
                "cash_out_return": round(out_pnl / initial_capital, 4) if initial_capital > 0 else 0.0,
                "note": PLATFORM_NOTES.get(pkey, ""),
            }
        )
    return rows


def _exec_bar_price(rec: MarketRecord) -> float:
    """使用真实次日开盘价成交（若开盘价缺失或无效则回退真实收盘价）。"""
    if rec.open is not None and rec.open > 0:
        return float(rec.open)
    return float(rec.price)


_PANEL_DATA_CACHE: dict[tuple[int, int, str], tuple[float, dict[str, Any]]] = {}


def _prepare_panel_data(
    grouped: dict[str, list[MarketRecord]],
) -> dict[str, Any]:
    """多线程 + 内存缓存 + 向量化预计算所有标的每日 17 维黄金特征与 30 日波动率。"""
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor

    items = sorted(k for k, v in grouped.items() if len(v) >= 60)
    if not items:
        return {
            "items": [],
            "dates": [],
            "feat_rows_by_item": {},
            "feat_by_date_item": defaultdict(dict),
            "vol_by_date_item": defaultdict(dict),
            "rec_by_date_item": defaultdict(dict),
            "close_by_date_item": defaultdict(dict),
        }
    total_rows = sum(len(grouped[iid]) for iid in items)
    max_d = max((grouped[iid][-1].date.isoformat() for iid in items if grouped[iid]), default="")
    ckey = (len(items), total_rows, max_d)
    now = time.monotonic()
    hit = _PANEL_DATA_CACHE.get(ckey)
    if hit is not None and (now - hit[0]) < 300.0:
        return hit[1]

    sub_grouped = {iid: sorted(grouped[iid], key=lambda r: r.date) for iid in items}

    ctx = get_real_panel_context()
    mkt_daily = ctx.get("mkt_daily") or {}
    bell_daily = ctx.get("bell_daily") or {}
    all_dates = sorted({r.date for recs in sub_grouped.values() for r in recs})
    overlap = sum(1 for d in all_dates if d in mkt_daily)
    if not mkt_daily or overlap < max(10, len(all_dates) // 2):
        # 兜底：若面板缓存为空或日期不重合（例如单测传入合成数据），本地计算市场等权收益
        price_at = {iid: {r.date: r.price for r in recs} for iid, recs in sub_grouped.items()}
        mkt_daily = {}
        for i in range(1, len(all_dates)):
            d0, d1 = all_dates[i - 1], all_dates[i]
            rs = [
                math.log(price_at[iid][d1] / price_at[iid][d0])
                for iid in items
                if d0 in price_at[iid] and d1 in price_at[iid] and price_at[iid][d0] > 0
            ]
            mkt_daily[d1] = mean(rs) if rs else 0.0
        bell_daily = dict(mkt_daily)

    seg_maps = _build_segment_daily(sub_grouped)

    def _compute_one(iid: str) -> tuple[str, list[MarketRecord], list[tuple[date, float, list[float]]], list[tuple[date, float]]]:
        import numpy as np

        recs = sub_grouped[iid]
        seg_d = seg_maps.get(_item_segment(iid), mkt_daily)
        rows = _precompute_item_features(recs, mkt_daily, bell_daily, seg_d)
        n = len(recs)
        vols: list[tuple[date, float]] = []
        if n > 20:
            prices = np.fromiter((float(r.price) for r in recs), dtype=float, count=n)
            lrs = np.zeros(n, dtype=float)
            lrs[1:] = np.log(np.maximum(prices[1:], 1e-9) / np.maximum(prices[:-1], 1e-9))
            cs1 = np.empty(n + 1, dtype=float)
            cs2 = np.empty(n + 1, dtype=float)
            cs1[0] = 0.0
            cs2[0] = 0.0
            np.cumsum(lrs, out=cs1[1:])
            np.cumsum(lrs * lrs, out=cs2[1:])
            idx = np.arange(20, n)
            lo = np.maximum(1, idx - 29)
            cnt = (idx - lo + 1).astype(float)
            s1 = cs1[idx + 1] - cs1[lo]
            s2 = cs2[idx + 1] - cs2[lo]
            var = np.maximum(0.0, (s2 - (s1 * s1) / cnt) / np.maximum(cnt - 1.0, 1.0))
            v_arr = np.clip(np.sqrt(var), 0.006, 0.15).tolist()
            vols = [(recs[20 + k].date, float(v_arr[k])) for k in range(len(v_arr))]
        return iid, recs, rows, vols

    results = [_compute_one(iid) for iid in items]

    feat_rows_by_item: dict[str, list[tuple[date, float, list[float]]]] = {}
    feat_by_date_item: dict[date, dict[str, list[float]]] = defaultdict(dict)
    vol_by_date_item: dict[date, dict[str, float]] = defaultdict(dict)
    rec_by_date_item: dict[date, dict[str, MarketRecord]] = defaultdict(dict)
    close_by_date_item: dict[date, dict[str, float]] = defaultdict(dict)
    all_dates_set: set[date] = set()

    for iid, recs, rows, vols in results:
        for r in recs:
            rec_by_date_item[r.date][iid] = r
            close_by_date_item[r.date][iid] = float(r.price)
            all_dates_set.add(r.date)
        feat_rows_by_item[iid] = rows
        for d, _, fv in rows:
            feat_by_date_item[d][iid] = fv
        for d, v in vols:
            vol_by_date_item[d][iid] = v

    panel_out = {
        "items": items,
        "dates": sorted(all_dates_set),
        "feat_rows_by_item": feat_rows_by_item,
        "feat_by_date_item": feat_by_date_item,
        "vol_by_date_item": vol_by_date_item,
        "rec_by_date_item": rec_by_date_item,
        "close_by_date_item": close_by_date_item,
    }
    if len(_PANEL_DATA_CACHE) > 4:
        _PANEL_DATA_CACHE.clear()
    _PANEL_DATA_CACHE[ckey] = (time.monotonic(), panel_out)
    return panel_out


def _fit_engines_as_of(
    panel: dict[str, Any],
    as_of: date,
    horizon: int,
    engine: str,
) -> dict[str, Any] | None:
    """多线程并发严格因果训练：仅使用目标日 ``d_end <= as_of`` 的历史样本。"""
    import os
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np

    fit_h = 3 if horizon <= 4 else (7 if horizon <= 10 else 14)
    x_tr: list[list[float]] = []
    y_cls: list[int] = []
    y_reg: list[float] = []

    for rows_i in panel["feat_rows_by_item"].values():
        limit = len(rows_i) - fit_h
        for idx in range(0, limit, 2):
            d_end, p1, _ = rows_i[idx + fit_h]
            if d_end > as_of:
                break
            _, p0, f_vec = rows_i[idx]
            if p0 <= 0 or p1 <= 0:
                continue
            ret = math.log(p1 / p0)
            x_tr.append(f_vec)
            y_cls.append(1 if p1 > p0 else 0)
            y_reg.append(max(-0.35, min(0.35, ret)))

    if len(x_tr) < 150 or len(set(y_cls)) < 2:
        return None

    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(x_tr, dtype=float)
    y_c = np.asarray(y_cls, dtype=int)
    y_r = np.asarray(y_reg, dtype=float)
    scaler = StandardScaler().fit(X)
    Xs = np.clip(scaler.transform(X), -4.0, 4.0)

    bundle: dict[str, Any] = {
        "as_of": as_of.isoformat(),
        "horizon_anchor": fit_h,
        "train_samples": len(x_tr),
        "scaler": scaler,
        "engine": engine,
    }

    et_jobs = min(8, max(2, (os.cpu_count() or 4) // 2))
    tasks: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        if engine in {"direction_stack", "blend"}:
            tasks["lr"] = pool.submit(
                lambda: LogisticRegression(C=0.05, class_weight="balanced", max_iter=500).fit(Xs, y_c)
            )
            tasks["hgb"] = pool.submit(
                lambda: HistGradientBoostingClassifier(
                    max_iter=60,
                    max_depth=3,
                    learning_rate=0.05,
                    min_samples_leaf=max(30, len(X) // 80),
                    l2_regularization=10.0,
                    class_weight="balanced",
                    random_state=42,
                ).fit(X, y_c)
            )
            tasks["et"] = pool.submit(
                lambda: ExtraTreesClassifier(
                    n_estimators=70,
                    max_depth=6,
                    min_samples_leaf=max(20, len(X) // 100),
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=et_jobs,
                ).fit(X, y_c)
            )
        if engine in {"wyckoff_panel", "blend"}:
            tasks["ridge"] = pool.submit(lambda: Ridge(alpha=120.0).fit(Xs, y_r))
        for key, fut in tasks.items():
            bundle[key] = fut.result()

    return bundle


def _score_universe(
    bundle: dict[str, Any] | None,
    panel: dict[str, Any],
    as_of: date,
) -> dict[str, dict[str, float | str]]:
    """批量为当日所有可交易饰品打分，输出概率、期望收益及综合交易分。"""
    if bundle is None:
        return {}
    import numpy as np

    feat_map = panel["feat_by_date_item"].get(as_of) or {}
    if not feat_map:
        return {}
    items = sorted(feat_map)
    X = np.asarray([feat_map[iid] for iid in items], dtype=float)
    Xs = np.clip(bundle["scaler"].transform(X), -4.0, 4.0)
    engine = bundle["engine"]

    p_up = np.full(len(items), 0.5)
    p_lr_arr = np.full(len(items), 0.5)
    p_hgb_arr = np.full(len(items), 0.5)
    p_et_arr = np.full(len(items), 0.5)
    exp_ret = np.zeros(len(items))

    if "lr" in bundle:
        from .auto_optimizer import get_active_direction_weights

        dw = get_active_direction_weights("real")
        p_lr_arr = bundle["lr"].predict_proba(Xs)[:, 1]
        p_hgb_arr = bundle["hgb"].predict_proba(X)[:, 1]
        p_et_arr = bundle["et"].predict_proba(X)[:, 1]
        p_up = dw["lr"] * p_lr_arr + dw["hgb"] * p_hgb_arr + dw["et"] * p_et_arr
    if "ridge" in bundle:
        exp_ret = bundle["ridge"].predict(Xs)

    out: dict[str, dict[str, Any]] = {}
    vol_map = panel["vol_by_date_item"].get(as_of) or {}
    for i, iid in enumerate(items):
        p = float(p_up[i])
        er = float(exp_ret[i])
        fv = feat_map[iid]
        vol = float(vol_map.get(iid, 0.025))
        if engine == "direction_stack":
            edge = p - 0.5
        elif engine == "wyckoff_panel":
            # 期望对数收益映射到概率空间便于统一阈值展示
            edge = max(-0.35, min(0.35, er * 2.5))
            p = max(0.05, min(0.95, 0.5 + edge))
        else:  # blend: 方向与收益期望同向时加分，反向时压制
            e_dir = p - 0.5
            e_reg = max(-0.30, min(0.30, er * 2.5))
            if e_dir * e_reg > 0:
                edge = 0.65 * e_dir + 0.35 * e_reg
            else:
                edge = 0.0

        # 可解释主驱动
        if fv[2] > 0.35:
            drv = f"滞后板块补涨 z={fv[2]:+.2f}"
        elif fv[10] > 0.06:
            drv = f"威科夫强承接 CLV={fv[10]:+.2f}"
        elif fv[10] < -0.06:
            drv = f"威科夫抛压偏重 CLV={fv[10]:+.2f}"
        elif fv[11] > 0.25:
            drv = "下影线托底明显"
        else:
            drv = "曲线均值/周期共振"

        out[iid] = {
            "p_up": round(p, 4),
            "p_lr": round(float(p_lr_arr[i]), 4),
            "p_hgb": round(float(p_hgb_arr[i]), 4),
            "p_et": round(float(p_et_arr[i]), 4),
            "edge": round(edge, 4),
            "exp_ret": round(er, 4),
            "vol": round(vol, 4),
            "driver": drv,
            "features": [round(float(x), 5) for x in fv],
        }
    return out


def _bar_snapshot(rec: MarketRecord | None) -> dict[str, Any]:
    if rec is None:
        return {}
    op = float(rec.open) if (rec.open is not None and rec.open > 0) else float(rec.price)
    hi = float(rec.high) if (rec.high is not None and rec.high > 0) else max(op, float(rec.price))
    lo = float(rec.low) if (rec.low is not None and rec.low > 0) else min(op, float(rec.price))
    cl = float(rec.price)
    return {
        "open": round(op, 2),
        "high": round(hi, 2),
        "low": round(lo, 2),
        "close": round(cl, 2),
        "intraday_range_pct": round((hi - lo) / max(cl, 1e-6), 4),
        "active_hours": rec.active_hours,
        "twap": round(float(rec.twap), 2) if rec.twap is not None else None,
        "source": rec.source,
    }


def _make_buy_journal_entry(
    *,
    account_mode: str,
    cfg: AutopilotConfig,
    trading_cm: CostModel,
    full_cm: CostModel,
    lot: dict[str, Any],
    signal_date: str,
    exec_date: str,
    exec_price_basis: str,
    rec: MarketRecord | None,
    analysis: dict[str, Any],
    features: list[float],
) -> dict[str, Any]:
    return {
        "account_mode": account_mode,
        "engine": cfg.engine,
        "platform": trading_cm.platform,
        "trade_lock_days": trading_cm.trade_lock_days,
        "action": "BUY",
        "lot_id": lot["lot_id"],
        "item_id": lot["item_id"],
        "item_segment": _item_segment(str(lot["item_id"])),
        "signal_date": signal_date,
        "exec_date": exec_date,
        "exec_price_basis": exec_price_basis,
        "raw_market_price": lot["entry_raw_price"],
        "exec_price": lot["entry_exec_price"],
        "qty": lot["qty"],
        "notional": lot["cost_basis"],
        "trade_fee": 0.0,
        "slippage_fee": lot["entry_fees"],
        "unlock_date": lot["unlock_date"],
        "p_up": lot.get("entry_prob"),
        "buy_reason": lot.get("entry_reason", ""),
        "buy_analysis": analysis,
        "features": features,
        "market_snapshot": _bar_snapshot(rec),
        "breakeven_move": round(full_cm.breakeven_move(cfg.horizon), 4),
    }


def _make_sell_journal_entry(
    *,
    account_mode: str,
    cfg: AutopilotConfig,
    trading_cm: CostModel,
    lot: dict[str, Any],
    trade: dict[str, Any],
    exec_date: str,
    exec_price_basis: str,
    rec: MarketRecord | None,
) -> dict[str, Any]:
    entry_px = float(trade["entry_price"])
    exit_px = float(trade["exit_price"])
    gross_ret = (exit_px / entry_px - 1.0) if entry_px > 0 else 0.0
    return {
        "account_mode": account_mode,
        "engine": cfg.engine,
        "platform": trading_cm.platform,
        "trade_lock_days": trading_cm.trade_lock_days,
        "action": "SELL",
        "lot_id": lot["lot_id"],
        "item_id": trade["item_id"],
        "item_segment": _item_segment(str(trade["item_id"])),
        "signal_date": str(lot.get("signal_date") or lot.get("entry_date")),
        "exec_date": exec_date,
        "exec_price_basis": exec_price_basis,
        "raw_market_price": trade["exit_price"],
        "exec_price": round(float(trade["proceeds"]) / max(float(trade["qty"]), 1e-6), 2),
        "qty": trade["qty"],
        "notional": trade["proceeds"],
        "trade_fee": trade.get("trade_fee", 0.0),
        "slippage_fee": trade.get("slippage_fee", 0.0),
        "entry_date": trade["entry_date"],
        "entry_raw_price": trade["entry_price"],
        "hold_days": trade["hold_days"],
        "exit_reason": trade["exit_reason"],
        "gross_return": round(gross_ret, 4),
        "net_pnl": trade["net_pnl"],
        "net_return": trade["net_return"],
        "label_win": 1 if float(trade["net_pnl"]) > 0 else 0,
        "p_up": lot.get("entry_prob"),
        "buy_reason": lot.get("entry_reason", ""),
        "entry_analysis": lot.get("entry_analysis") or {},
        "entry_features": lot.get("entry_features") or [],
        "market_snapshot": _bar_snapshot(rec),
    }


def _compute_attribution(
    closed_trades: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}

    def _slot(iid: str) -> dict[str, Any]:
        if iid not in stats:
            stats[iid] = {
                "item_id": iid,
                "trades": 0,
                "wins": 0,
                "realized_pnl": 0.0,
                "unrealized_pnl": 0.0,
                "fees": 0.0,
                "notional": 0.0,
            }
        return stats[iid]

    for tr in closed_trades:
        s = _slot(str(tr["item_id"]))
        s["trades"] += 1
        pnl = float(tr["net_pnl"])
        if pnl > 0:
            s["wins"] += 1
        s["realized_pnl"] += pnl
        s["fees"] += float(tr["fees"])
        s["notional"] += float(tr["entry_cost"])

    for pos in open_positions:
        s = _slot(str(pos["item_id"]))
        s["unrealized_pnl"] += float(pos["unrealized_pnl"])
        s["fees"] += float(pos.get("entry_fees", 0.0))
        s["notional"] += float(pos["cost_basis"])

    rows = []
    for s in stats.values():
        tot = s["realized_pnl"] + s["unrealized_pnl"]
        rows.append(
            {
                "item_id": s["item_id"],
                "trades": s["trades"],
                "wins": s["wins"],
                "win_rate": round(s["wins"] / s["trades"], 4) if s["trades"] > 0 else None,
                "realized_pnl": round(s["realized_pnl"], 2),
                "unrealized_pnl": round(s["unrealized_pnl"], 2),
                "total_pnl": round(tot, 2),
                "fees": round(s["fees"], 2),
                "return_pct": round(tot / s["notional"], 4) if s["notional"] > 0 else 0.0,
            }
        )
    rows.sort(key=lambda r: float(r["total_pnl"]), reverse=True)
    return rows


def _compute_metrics(
    *,
    cfg: AutopilotConfig,
    cm: CostModel,
    equity_curve: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
    buy_count: int,
    sell_count: int,
    total_fees: float,
    realized_pnl: float,
    t7_lock_blocks: int,
    total_traded_notional: float,
    kill_switch_triggered: bool,
    kill_switch_reason: str | None,
    universe_size: int,
    data_source: str,
) -> dict[str, Any]:
    initial = cfg.initial_capital
    if not equity_curve:
        return {"initial_capital": initial, "final_equity": initial, "net_pnl": 0.0, "total_return": 0.0}

    final_eq = float(equity_curve[-1]["equity"])
    bench_final = float(equity_curve[-1]["benchmark_equity"])
    net_pnl = final_eq - initial
    total_ret = net_pnl / initial if initial > 0 else 0.0
    bench_ret = (bench_final - initial) / initial if initial > 0 else 0.0
    unrealized_pnl = sum(float(p["unrealized_pnl"]) for p in open_positions)
    max_dd = max(float(p["drawdown"]) for p in equity_curve)
    avg_exposure = mean(float(p.get("exposure", 0.0)) for p in equity_curve)

    daily_rets = []
    for i in range(1, len(equity_curve)):
        prev_eq = float(equity_curve[i - 1]["equity"])
        cur_eq = float(equity_curve[i]["equity"])
        if prev_eq > 0:
            daily_rets.append((cur_eq - prev_eq) / prev_eq)

    days = max(1, len(equity_curve) - 1)
    cagr = (final_eq / initial) ** (365.0 / days) - 1.0 if initial > 0 and final_eq > 0 else -1.0

    sharpe = 0.0
    sortino = 0.0
    if len(daily_rets) >= 2:
        mu = mean(daily_rets)
        sd = stdev(daily_rets)
        rf_daily = 0.02 / 365.0
        if sd > 1e-9:
            sharpe = ((mu - rf_daily) / sd) * math.sqrt(365.0)
        downside = [min(0.0, r - rf_daily) for r in daily_rets]
        dd_dev = math.sqrt(sum(d * d for d in downside) / len(downside))
        if dd_dev > 1e-9:
            sortino = ((mu - rf_daily) / dd_dev) * math.sqrt(365.0)

    wins = [t for t in closed_trades if float(t["net_pnl"]) > 0]
    losses = [t for t in closed_trades if float(t["net_pnl"]) <= 0]
    gross_win = sum(float(t["net_pnl"]) for t in wins)
    gross_loss = abs(sum(float(t["net_pnl"]) for t in losses))
    win_rate = len(wins) / len(closed_trades) if closed_trades else None
    profit_factor = (gross_win / gross_loss) if gross_loss > 1e-6 else (99.0 if gross_win > 0 else 0.0)
    avg_hold = mean(float(t["hold_days"]) for t in closed_trades) if closed_trades else 0.0
    avg_eq = mean(float(p["equity"]) for p in equity_curve) or initial
    turnover = total_traded_notional / avg_eq if avg_eq > 0 else 0.0

    return {
        "initial_capital": round(initial, 2),
        "final_equity": round(final_eq, 2),
        "cash": round(float(equity_curve[-1]["cash"]), 2),
        "market_value": round(float(equity_curve[-1]["market_value"]), 2),
        "net_pnl": round(net_pnl, 2),
        "total_return": round(total_ret, 4),
        "benchmark_equity": round(bench_final, 2),
        "benchmark_return": round(bench_ret, 4),
        "excess_return": round(total_ret - bench_ret, 4),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(max_dd, 4),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(unrealized_pnl, 2),
        "total_fees_paid": round(total_fees, 2),
        "fee_drag_pct": round(total_fees / initial, 4) if initial > 0 else 0.0,
        "closed_trades": len(closed_trades),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate": round(win_rate, 4) if win_rate is not None else None,
        "profit_factor": round(min(profit_factor, 99.0), 3),
        "avg_hold_days": round(avg_hold, 1),
        "avg_exposure": round(avg_exposure, 4),
        "turnover": round(turnover, 2),
        "buy_count": buy_count,
        "sell_count": sell_count,
        "open_positions_count": len(open_positions),
        "t7_lock_blocks": t7_lock_blocks,
        "kill_switch_triggered": kill_switch_triggered,
        "kill_switch_reason": kill_switch_reason,
        "window_start": equity_curve[0]["date"],
        "window_end": equity_curve[-1]["date"],
        "trading_days": len(equity_curve),
        "universe_size": universe_size,
        "data_source": data_source,
        "platform": cm.platform,
        "round_trip_cost": round(cm.round_trip_rate, 4),
        "trade_lock_days": cm.trade_lock_days,
        "profitable": net_pnl > 0,
        "beats_benchmark": total_ret > bench_ret,
    }


def _attach_fee_and_cashout(
    summary: dict[str, Any],
    cfg: AutopilotConfig,
    trading_cm: CostModel,
    full_cm: CostModel,
    withdraw_rate: float,
    equity_curve: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
    wallet: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """在账户汇总上精确拆分平台交易费、滑点费、持仓变现费及提现手续费，并计算真实落袋净值。"""
    initial = float(summary.get("initial_capital", cfg.initial_capital))
    cash = float(summary.get("cash", initial))
    mv = float(summary.get("market_value", 0.0))

    # 逐日补充真实提现到手净值曲线（若全部卖出并提现到卡）
    for pt in equity_curve:
        c_out, _, _, _ = _cash_out_value(float(pt["cash"]), float(pt["market_value"]), trading_cm, withdraw_rate)
        b_out, _, _, _ = _cash_out_value(0.0, float(pt["benchmark_equity"]), trading_cm, withdraw_rate)
        pt["cash_out_equity"] = round(c_out, 2)
        pt["benchmark_cash_out_equity"] = round(b_out, 2)

    cash_out_eq, liq_slip, liq_trade_fee, withdraw_fee = _cash_out_value(cash, mv, trading_cm, withdraw_rate)
    bench_final_mv = float(equity_curve[-1]["benchmark_equity"]) if equity_curve else initial
    bench_out_eq, _, _, bench_w_fee = _cash_out_value(0.0, bench_final_mv, trading_cm, withdraw_rate)

    # 已成交交易手续费精确拆解（交易手续费 vs 价差滑点）
    realized_trade_fees = 0.0
    realized_slippage_fees = 0.0
    for tr in closed_trades:
        if "trade_fee" in tr and "slippage_fee" in tr:
            realized_trade_fees += float(tr["trade_fee"])
            realized_slippage_fees += float(tr["slippage_fee"])
        else:
            qty = float(tr["qty"])
            b_slip = qty * float(tr["entry_price"]) * trading_cm.side_slippage
            s_gross = qty * float(tr["exit_price"])
            s_slip = s_gross * trading_cm.side_slippage
            s_fee = max(0.0, s_gross - s_slip) * trading_cm.fee_rate
            realized_slippage_fees += b_slip + s_slip
            realized_trade_fees += s_fee

    open_entry_slip = sum(float(p.get("entry_fees", 0.0)) for p in open_positions)
    all_in_fees = realized_trade_fees + realized_slippage_fees + open_entry_slip + liq_slip + liq_trade_fee + withdraw_fee
    cash_out_pnl = cash_out_eq - initial
    cash_out_ret = cash_out_pnl / initial if initial > 0 else 0.0
    bench_out_ret = (bench_out_eq - initial) / initial if initial > 0 else 0.0

    # 外部钱包协同口径：已提现至钱包的资金不重复计提现费，也不误计为亏损
    wallet_bal = float((wallet or {}).get("wallet_balance", 0.0))
    total_dep = float((wallet or {}).get("total_deposited", initial)) or initial
    paid_w_fees = float((wallet or {}).get("total_withdraw_fees_paid", 0.0))
    total_with_wallet_eq = cash + mv + wallet_bal
    in_plat_wallet_pnl = total_with_wallet_eq - total_dep
    in_plat_wallet_ret = in_plat_wallet_pnl / total_dep if total_dep > 0 else 0.0
    cash_out_with_wallet_eq = cash_out_eq + wallet_bal
    cash_out_with_wallet_pnl = cash_out_with_wallet_eq - total_dep
    cash_out_with_wallet_ret = cash_out_with_wallet_pnl / total_dep if total_dep > 0 else 0.0

    summary.update(
        {
            "fee_rate": round(trading_cm.fee_rate, 4),
            "withdraw_fee_rate": round(withdraw_rate, 4),
            "side_slippage_rate": round(trading_cm.side_slippage, 4),
            "round_trip_trade_cost": round(trading_cm.round_trip_rate, 4),
            "round_trip_cash_out_cost": round(full_cm.round_trip_rate, 4),
            "realized_trade_fees": round(realized_trade_fees, 2),
            "realized_slippage_fees": round(realized_slippage_fees, 2),
            "open_entry_slippage": round(open_entry_slip, 2),
            "liquidation_trade_fee": round(liq_trade_fee, 2),
            "liquidation_slippage": round(liq_slip, 2),
            "withdraw_fee": round(withdraw_fee, 2),
            "all_in_fees": round(all_in_fees, 2),
            "all_in_fee_drag_pct": round(all_in_fees / initial, 4) if initial > 0 else 0.0,
            "cash_out_equity": round(cash_out_eq, 2),
            "cash_out_pnl": round(cash_out_pnl, 2),
            "cash_out_return": round(cash_out_ret, 4),
            "wallet_balance": round(wallet_bal, 2),
            "total_deposited": round(total_dep, 2),
            "total_withdraw_fees_paid": round(paid_w_fees, 2),
            "total_with_wallet_equity": round(total_with_wallet_eq, 2),
            "in_platform_with_wallet_pnl": round(in_plat_wallet_pnl, 2),
            "in_platform_with_wallet_return": round(in_plat_wallet_ret, 4),
            "cash_out_with_wallet_equity": round(cash_out_with_wallet_eq, 2),
            "cash_out_with_wallet_pnl": round(cash_out_with_wallet_pnl, 2),
            "cash_out_with_wallet_return": round(cash_out_with_wallet_ret, 4),
            "benchmark_cash_out_equity": round(bench_out_eq, 2),
            "benchmark_cash_out_return": round(bench_out_ret, 4),
            "cash_out_excess_return": round(cash_out_ret - bench_out_ret, 4),
            "benchmark_withdraw_fee": round(bench_w_fee, 2),
            "cash_out_profitable": cash_out_with_wallet_pnl > 0,
            "cash_out_beats_benchmark": cash_out_with_wallet_ret > bench_out_ret,
            "platform_note": PLATFORM_NOTES.get(trading_cm.platform, ""),
        }
    )

    fee_breakdown = {
        "platform": trading_cm.platform,
        "platform_label": PLATFORM_DISPLAY_NAMES.get(trading_cm.platform, trading_cm.platform),
        "fee_rate": round(trading_cm.fee_rate, 4),
        "withdraw_fee_rate": round(withdraw_rate, 4),
        "side_slippage_rate": round(trading_cm.side_slippage, 4),
        "round_trip_trade_cost": round(trading_cm.round_trip_rate, 4),
        "round_trip_cash_out_cost": round(full_cm.round_trip_rate, 4),
        "realized_trade_fees": round(realized_trade_fees, 2),
        "realized_slippage_fees": round(realized_slippage_fees, 2),
        "open_entry_slippage": round(open_entry_slip, 2),
        "liquidation_trade_fee": round(liq_trade_fee, 2),
        "liquidation_slippage": round(liq_slip, 2),
        "withdraw_fee": round(withdraw_fee, 2),
        "all_in_fees": round(all_in_fees, 2),
        "note": PLATFORM_NOTES.get(trading_cm.platform, ""),
        "steam_cashout_warning": trading_cm.platform == "steam",
    }

    plat_compare = _compute_platform_comparison(initial, cash, closed_trades, open_positions, trading_cm)
    return summary, fee_breakdown, plat_compare


def _enrich_open_lots(
    lots: list[dict[str, Any]],
    close_map: dict[str, float],
    as_of: date,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for lot in lots:
        iid = str(lot["item_id"])
        mark = float(close_map.get(iid, lot.get("last_price", lot["entry_raw_price"])))
        qty = float(lot["qty"])
        cost_basis = float(lot["cost_basis"])
        mv = qty * mark
        upnl = mv - cost_basis
        unlock = _parse_date(lot["unlock_date"])
        days_left = max(0, (unlock - as_of).days)
        out.append(
            {
                **lot,
                "mark_price": round(mark, 2),
                "market_value": round(mv, 2),
                "unrealized_pnl": round(upnl, 2),
                "unrealized_return": round(upnl / cost_basis, 4) if cost_basis > 0 else 0.0,
                "days_to_unlock": days_left,
                "is_locked": days_left > 0,
            }
        )
    out.sort(key=lambda r: float(r["market_value"]), reverse=True)
    return out


def _execute_sell_lot(
    lot: dict[str, Any],
    sell_date: date,
    raw_price: float,
    cm: CostModel,
    exit_reason: str,
) -> tuple[float, float, dict[str, Any]]:
    qty = float(lot["qty"])
    entry_d = _parse_date(lot["entry_date"])
    unlock_d = _parse_date(lot["unlock_date"])
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(cm.trade_lock_days))
    if sell_date < unlock_d or (sell_date - entry_d).days < lock_days:
        raise ValueError(
            f"{lot['item_id']} 仍处于 T+{lock_days} 交易冷却期（买入 {entry_d.isoformat()}，"
            f"解锁 {unlock_d.isoformat()}），禁止卖出"
        )
    gross_proceeds = qty * raw_price
    sell_slip = gross_proceeds * cm.side_slippage
    after_slip = gross_proceeds - sell_slip
    trade_fee = after_slip * cm.fee_rate
    net_proceeds = after_slip - trade_fee
    sell_fees = gross_proceeds - net_proceeds
    entry_cost = float(lot["cost_basis"])
    entry_fees = float(lot.get("entry_fees", 0.0))
    net_pnl = net_proceeds - entry_cost
    hold_days = (sell_date - _parse_date(lot["entry_date"])).days
    trade = {
        "trade_id": uuid.uuid4().hex[:8],
        "item_id": lot["item_id"],
        "entry_date": lot["entry_date"],
        "exit_date": sell_date.isoformat(),
        "unlock_date": lot["unlock_date"],
        "hold_days": hold_days,
        "qty": round(qty, 4),
        "entry_price": round(float(lot["entry_raw_price"]), 2),
        "exit_price": round(raw_price, 2),
        "entry_cost": round(entry_cost, 2),
        "proceeds": round(net_proceeds, 2),
        "gross_pnl": round(qty * (raw_price - float(lot["entry_raw_price"])), 2),
        "trade_fee": round(trade_fee, 2),
        "slippage_fee": round(entry_fees + sell_slip, 2),
        "fees": round(entry_fees + sell_fees, 2),
        "net_pnl": round(net_pnl, 2),
        "net_return": round(net_pnl / entry_cost, 4) if entry_cost > 0 else 0.0,
        "entry_prob": lot.get("entry_prob"),
        "entry_reason": lot.get("entry_reason", ""),
        "exit_reason": exit_reason,
    }
    return net_proceeds, sell_fees, trade


def _run_simulation_core(
    grouped: dict[str, list[MarketRecord]],
    cfg: AutopilotConfig,
    *,
    data_source: str = "steamdt_real_kline_365d",
    record_journal: bool = False,
) -> dict[str, Any]:
    cfg = cfg.normalized()
    cm, full_cm, withdraw_rate = _resolve_cost_models(cfg)
    panel = _prepare_panel_data(grouped)
    all_dates: list[date] = panel["dates"]
    items: list[str] = panel["items"]
    if len(all_dates) < 90 or not items:
        raise ValueError("可用真实历史数据不足（至少需要 90 天及有效标的）")

    sim_days = min(cfg.lookback_days, len(all_dates) - 65)
    if sim_days < 7:
        sim_days = max(7, len(all_dates) // 3)
    start_idx = len(all_dates) - sim_days
    sim_dates = all_dates[start_idx:]

    # 基准：等权买入持有（扣除开仓成本，期末估值按收盘价，保证公平对比）
    start_closes = panel["close_by_date_item"].get(sim_dates[0], {})
    bench_items = [iid for iid in items if start_closes.get(iid, 0.0) > 0]
    bench_shares: dict[str, float] = {}
    if bench_items:
        alloc_each = cfg.initial_capital / len(bench_items)
        for iid in bench_items:
            ep = start_closes[iid] * cm.buy_cost_multiplier
            bench_shares[iid] = alloc_each / ep

    cash = cfg.initial_capital
    peak_equity = cfg.initial_capital
    realized_pnl = 0.0
    total_fees = 0.0
    total_traded = 0.0
    buy_count = 0
    sell_count = 0
    t7_lock_blocks = 0
    kill_switch_triggered = False
    kill_switch_reason: str | None = None

    open_lots: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    decision_log: list[dict[str, Any]] = []
    journal_entries: list[dict[str, Any]] = []

    pending_buys: list[dict[str, Any]] = []
    pending_sells: list[tuple[str, str]] = []  # (lot_id, reason)

    bundle: dict[str, Any] | None = None
    last_fit_idx = -999
    last_scores: dict[str, dict[str, float | str]] = {}

    for day_i, d in enumerate(sim_dates):
        rec_map = panel["rec_by_date_item"].get(d, {})
        close_map = panel["close_by_date_item"].get(d, {})

        # 1) 在当日真实价格（开盘/收盘）执行昨日挂出的调仓指令（零前视）
        executed_sells_today: list[str] = []
        executed_buys_today: list[str] = []

        if pending_sells:
            sell_ids = {lid: rsn for lid, rsn in pending_sells}
            pending_sells = []
            remaining: list[dict[str, Any]] = []
            for lot in open_lots:
                lid = lot["lot_id"]
                if lid not in sell_ids:
                    remaining.append(lot)
                    continue
                if d < _parse_date(lot["unlock_date"]):
                    t7_lock_blocks += 1
                    remaining.append(lot)
                    continue
                rec = rec_map.get(lot["item_id"])
                if rec is None:
                    remaining.append(lot)
                    continue
                raw_px = _exec_bar_price(rec)
                net_proc, s_fee, trade = _execute_sell_lot(lot, d, raw_px, cm, sell_ids[lid])
                cash += net_proc
                total_fees += s_fee
                total_traded += net_proc
                realized_pnl += float(trade["net_pnl"])
                sell_count += 1
                closed_trades.append(trade)
                executed_sells_today.append(f"{lot['item_id']}({sell_ids[lid]} {trade['net_return']*100:+.1f}%)")
                if record_journal:
                    journal_entries.append(
                        _make_sell_journal_entry(
                            account_mode="sim_replay",
                            cfg=cfg,
                            trading_cm=cm,
                            lot=lot,
                            trade=trade,
                            exec_date=d.isoformat(),
                            exec_price_basis="next_day_open_or_close",
                            rec=rec,
                        )
                    )
            open_lots = remaining

        if pending_buys and not kill_switch_triggered:
            for order in pending_buys:
                iid = order["item_id"]
                rec = rec_map.get(iid)
                if rec is None:
                    continue
                raw_px = _exec_bar_price(rec)
                exec_px = raw_px * cm.buy_cost_multiplier
                if exec_px <= 0:
                    continue
                budget = min(float(order["budget"]), cash)
                qty = math.floor(budget / exec_px)
                if qty < 1 or qty * exec_px < cfg.min_order_notional:
                    continue
                cost_basis = qty * exec_px
                b_fee = qty * (exec_px - raw_px)
                cash -= cost_basis
                total_fees += b_fee
                total_traded += cost_basis
                buy_count += 1
                unlock = d + timedelta(days=cm.trade_lock_days)
                new_lot = {
                    "lot_id": uuid.uuid4().hex[:8],
                    "item_id": iid,
                    "signal_date": order.get("signal_date", d.isoformat()),
                    "entry_date": d.isoformat(),
                    "unlock_date": unlock.isoformat(),
                    "qty": qty,
                    "entry_raw_price": round(raw_px, 2),
                    "entry_exec_price": round(exec_px, 2),
                    "cost_basis": round(cost_basis, 2),
                    "entry_fees": round(b_fee, 2),
                    "last_price": round(float(rec.price), 2),
                    "entry_prob": order.get("p_up"),
                    "entry_reason": order.get("reason", ""),
                    "entry_analysis": order.get("analysis") or {},
                    "entry_features": order.get("features") or [],
                }
                open_lots.append(new_lot)
                executed_buys_today.append(f"{iid}×{qty}@{raw_px:.0f}")
                if record_journal:
                    journal_entries.append(
                        _make_buy_journal_entry(
                            account_mode="sim_replay",
                            cfg=cfg,
                            trading_cm=cm,
                            full_cm=full_cm,
                            lot=new_lot,
                            signal_date=str(order.get("signal_date", d.isoformat())),
                            exec_date=d.isoformat(),
                            exec_price_basis="next_day_open_or_close",
                            rec=rec,
                            analysis=order.get("analysis") or {},
                            features=order.get("features") or [],
                        )
                    )
            pending_buys = []
        else:
            pending_buys = []

        # 2) 按当日真实收盘价盯市结算
        mv = 0.0
        for lot in open_lots:
            px = float(close_map.get(lot["item_id"], lot["last_price"]))
            lot["last_price"] = px
            mv += float(lot["qty"]) * px
        equity = cash + mv
        peak_equity = max(peak_equity, equity)
        dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
        exposure = mv / equity if equity > 0 else 0.0

        # 基准净值
        bench_eq = 0.0
        for iid, sh in bench_shares.items():
            px = float(close_map.get(iid, start_closes.get(iid, 0.0)))
            bench_eq += sh * px
        if bench_eq <= 0:
            bench_eq = cfg.initial_capital

        equity_curve.append(
            {
                "date": d.isoformat(),
                "equity": round(equity, 2),
                "cash": round(cash, 2),
                "market_value": round(mv, 2),
                "benchmark_equity": round(bench_eq, 2),
                "drawdown": round(dd, 4),
                "exposure": round(exposure, 4),
                "open_count": len(open_lots),
            }
        )

        # 3) 最大回撤熔断检查（Kill Switch）
        if not kill_switch_triggered and dd >= cfg.max_drawdown_limit:
            kill_switch_triggered = True
            kill_switch_reason = f"回撤 {dd*100:.2f}% 触及熔断线 {cfg.max_drawdown_limit*100:.0f}%，停止开新仓并计划清仓已解锁持仓"
            for lot in open_lots:
                if d >= _parse_date(lot["unlock_date"]):
                    pending_sells.append((lot["lot_id"], "KILL_SWITCH"))
                else:
                    t7_lock_blocks += 1

        # 跳过最后一天挂单（无次日真实成交价）
        if day_i >= len(sim_dates) - 1:
            if executed_buys_today or executed_sells_today:
                decision_log.append(
                    {
                        "date": d.isoformat(),
                        "equity": round(equity, 2),
                        "cash": round(cash, 2),
                        "exposure": round(exposure, 4),
                        "buys": executed_buys_today,
                        "sells": executed_sells_today,
                        "top_signals": [],
                        "note": "窗口收官日盯市结算",
                    }
                )
            continue

        # 4) 每日风控出场检测（止盈 / 止损 / 最长持有）
        queued_sell_ids = {lid for lid, _ in pending_sells}
        for lot in open_lots:
            lid = lot["lot_id"]
            if lid in queued_sell_ids:
                continue
            px = float(close_map.get(lot["item_id"], lot["last_price"]))
            ret = (px * cm.sell_keep_ratio * float(lot["qty"]) - float(lot["cost_basis"])) / max(
                float(lot["cost_basis"]), 1e-6
            )
            hold = (d - _parse_date(lot["entry_date"])).days
            reason = None
            if ret <= -cfg.stop_loss:
                reason = "STOP_LOSS"
            elif ret >= cfg.take_profit:
                reason = "TAKE_PROFIT"
            elif hold >= cfg.max_hold_days:
                reason = "MAX_HOLD"
            if reason:
                if d >= _parse_date(lot["unlock_date"]):
                    pending_sells.append((lid, reason))
                    queued_sell_ids.add(lid)
                else:
                    t7_lock_blocks += 1

        # 5) 定期重训并由模型决定次日自动买入/反转卖出
        is_rebalance_day = (day_i % cfg.rebalance_every == 0)
        top_signals_note: list[str] = []
        note = ""
        if is_rebalance_day and not kill_switch_triggered:
            if bundle is None or (day_i - last_fit_idx) >= cfg.refit_every:
                bundle = _fit_engines_as_of(panel, d, cfg.horizon, cfg.engine)
                last_fit_idx = day_i
            scores = _score_universe(bundle, panel, d)
            last_scores = scores

            # 模型强看空时清仓已解锁持仓
            for lot in open_lots:
                lid = lot["lot_id"]
                if lid in queued_sell_ids:
                    continue
                sc = scores.get(lot["item_id"])
                if sc and float(sc["edge"]) <= -cfg.buy_threshold:
                    if d >= _parse_date(lot["unlock_date"]):
                        pending_sells.append((lid, "MODEL_SELL"))
                        queued_sell_ids.add(lid)
                    else:
                        t7_lock_blocks += 1

            # 筛选高置信买入候选（不在当前持仓中）
            held_items = {lot["item_id"] for lot in open_lots if lot["lot_id"] not in queued_sell_ids}
            slots_free = max(0, cfg.max_positions - len(held_items))
            investable_cash = max(0.0, cash - equity * cfg.cash_reserve)
            candidates = [
                (iid, sc)
                for iid, sc in scores.items()
                if iid not in held_items
                and float(sc["edge"]) >= cfg.buy_threshold
                and item_matches_focus(iid, float(close_map.get(iid, 0.0)), cfg.focus)
            ]
            for iid, sc in sorted(
                candidates,
                key=lambda kv: (
                    max(0.0, cm.net_return(float(kv[1]["exp_ret"]), cfg.horizon)) * max(0.05, float(kv[1]["edge"]))
                    if cfg.sizing_mode == "max_return"
                    else float(kv[1]["edge"]) / max(float(kv[1]["vol"]), 0.01)
                ),
                reverse=True,
            )[:4]:
                top_signals_note.append(f"{iid} (P={float(sc['p_up'])*100:.0f}%, {sc['driver']})")

            held_tier_counts: dict[str, int] = {}
            for lot in open_lots:
                if lot["lot_id"] not in queued_sell_ids:
                    t = _price_tier_bucket(float(lot.get("last_price", lot["entry_raw_price"])))
                    held_tier_counts[t] = held_tier_counts.get(t, 0) + 1

            planned_buys = _plan_diversified_buys(
                candidates,
                close_map,
                held_tier_counts,
                cfg,
                cm,
                equity,
                investable_cash,
                slots_free,
            )
            if planned_buys:
                tiers_hit = sorted({t for _, _, _, t, _ in planned_buys})
                for iid, sc, target, p_tier, p_qty in planned_buys:
                    pending_buys.append(
                        {
                            "item_id": iid,
                            "signal_date": d.isoformat(),
                            "budget": target,
                            "p_up": sc["p_up"],
                            "reason": f"{'[最大收益] ' if cfg.sizing_mode == 'max_return' else ''}[{PRICE_TIER_LABELS.get(p_tier, p_tier)}] P(UP)={float(sc['p_up'])*100:.1f}% · {sc['driver']}",
                            "analysis": {
                                "p_up": sc["p_up"],
                                "p_lr": sc.get("p_lr"),
                                "p_hgb": sc.get("p_hgb"),
                                "p_et": sc.get("p_et"),
                                "edge": sc["edge"],
                                "exp_ret": sc["exp_ret"],
                                "vol_30d": sc["vol"],
                                "driver": sc["driver"],
                                "confidence_threshold": cfg.buy_threshold,
                                "sizing_mode": cfg.sizing_mode,
                                "price_tier": p_tier,
                                "price_tier_label": PRICE_TIER_LABELS.get(p_tier, p_tier),
                                "diversify_tiers": cfg.diversify_tiers,
                                "planned_qty": p_qty,
                                "platform": cm.platform,
                                "target_budget": round(target, 2),
                                "portfolio_weight_pct": round(target / max(equity, 1e-6), 4),
                                "cash_before": round(cash, 2),
                                "equity_before": round(equity, 2),
                                "open_positions_before": len(open_lots),
                                "fee_rate": cm.fee_rate,
                                "withdraw_fee_rate": withdraw_rate,
                            },
                            "features": sc.get("features") or [],
                        }
                    )
                note = f"模型筛出 {len(candidates)} 个高置信信号，计划分配 {len(pending_buys)} 笔买入（覆盖 {len(tiers_hit)} 个价位档）"
            elif not candidates:
                note = f"无标的达到置信阈值（≥{cfg.buy_threshold*100:.0f}%），保持观望保护资金"
            elif slots_free == 0:
                note = f"已达最大持仓上限（{cfg.max_positions}），暂不新开仓"
            else:
                note = "预留现金缓冲后可用资金不足，保持观望"

            decision_log.append(
                {
                    "date": d.isoformat(),
                    "equity": round(equity, 2),
                    "cash": round(cash, 2),
                    "exposure": round(exposure, 4),
                    "buys": executed_buys_today,
                    "sells": executed_sells_today,
                    "top_signals": top_signals_note,
                    "note": note,
                }
            )
        elif executed_buys_today or executed_sells_today:
            decision_log.append(
                {
                    "date": d.isoformat(),
                    "equity": round(equity, 2),
                    "cash": round(cash, 2),
                    "exposure": round(exposure, 4),
                    "buys": executed_buys_today,
                    "sells": executed_sells_today,
                    "top_signals": [],
                    "note": kill_switch_reason if kill_switch_triggered else "风控止盈止损执行",
                }
            )

    last_date = sim_dates[-1]
    last_closes = panel["close_by_date_item"].get(last_date, {})
    open_out = _enrich_open_lots(open_lots, last_closes, last_date)
    summary = _compute_metrics(
        cfg=cfg,
        cm=cm,
        equity_curve=equity_curve,
        closed_trades=closed_trades,
        open_positions=open_out,
        buy_count=buy_count,
        sell_count=sell_count,
        total_fees=total_fees,
        realized_pnl=realized_pnl,
        t7_lock_blocks=t7_lock_blocks,
        total_traded_notional=total_traded,
        kill_switch_triggered=kill_switch_triggered,
        kill_switch_reason=kill_switch_reason,
        universe_size=len(items),
        data_source=data_source,
    )
    summary, fee_breakdown, platform_comparison = _attach_fee_and_cashout(
        summary, cfg, cm, full_cm, withdraw_rate, equity_curve, closed_trades, open_out
    )
    attribution = _compute_attribution(closed_trades, open_out)

    # 最新待观察信号榜（供前端直观展示当前模型最看好的标的）
    top_watchlist = []
    if last_scores:
        ranked = sorted(last_scores.items(), key=lambda kv: float(kv[1]["edge"]), reverse=True)[:10]
        for iid, sc in ranked:
            top_watchlist.append(
                {
                    "item_id": iid,
                    "last_price": round(float(last_closes.get(iid, 0.0)), 2),
                    **sc,
                }
            )

    journal_sync = {"appended": 0, "skipped_duplicates": 0}
    if record_journal and data_source == "steamdt_real_kline_365d" and journal_entries:
        journal_sync = append_journal_entries(journal_entries)

    return {
        "config": asdict(cfg),
        "summary": summary,
        "fee_breakdown": fee_breakdown,
        "platform_comparison": platform_comparison,
        "equity_curve": equity_curve,
        "item_attribution": attribution,
        "open_positions": open_out,
        "trades": list(reversed(closed_trades[-200:])),
        "decision_log": list(reversed(decision_log[-60:])),
        "top_watchlist": top_watchlist,
        "journal_sync": journal_sync,
        "_raw_state": {
            "cash": round(cash, 2),
            "peak_equity": round(peak_equity, 2),
            "realized_pnl": round(realized_pnl, 2),
            "total_fees_paid": round(total_fees, 2),
            "total_traded_notional": round(total_traded, 2),
            "buy_count": buy_count,
            "sell_count": sell_count,
            "t7_lock_blocks": t7_lock_blocks,
            "kill_switch_triggered": kill_switch_triggered,
            "kill_switch_reason": kill_switch_reason,
            "bench_shares": bench_shares,
            "start_closes": {k: float(v) for k, v in start_closes.items()},
            "open_lots": open_lots,
            "closed_trades": closed_trades,
            "equity_curve": equity_curve,
            "decision_log": decision_log,
            "last_date": last_date.isoformat(),
        },
    }


def run_autopilot_simulation(
    cfg: AutopilotConfig | dict[str, Any] | None = None,
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    record_journal: bool = False,
) -> dict[str, Any]:
    """在真实 SteamDT 数据上执行因果 AI 历史回测演练（仅研究参考，默认不写入实盘交易档案）。"""
    c = cfg if isinstance(cfg, AutopilotConfig) else AutopilotConfig(**(cfg or {}))
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
        source = "steamdt_real_kline_365d"
    else:
        source = "custom_dataset"
    result = _run_simulation_core(
        grouped,
        c,
        data_source=source,
        record_journal=bool(record_journal and source == "steamdt_real_kline_365d"),
    )
    result.pop("_raw_state", None)
    return result


# ===========================================================================
# Persistent Autonomous Account (持续托管账户)
# ===========================================================================

def _new_empty_account(cfg: AutopilotConfig, today: date | None = None) -> dict[str, Any]:
    cfg = cfg.normalized()
    d = today or date.today()
    return {
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "mode": "live_autopilot",
        "started_at_date": d.isoformat(),
        "last_step_date": None,
        "config": asdict(cfg),
        "cash": round(cfg.initial_capital, 2),
        "peak_equity": round(cfg.initial_capital, 2),
        "realized_pnl": 0.0,
        "total_fees_paid": 0.0,
        "total_traded_notional": 0.0,
        "buy_count": 0,
        "sell_count": 0,
        "t7_lock_blocks": 0,
        "kill_switch_triggered": False,
        "kill_switch_reason": None,
        "bench_shares": {},
        "start_closes": {},
        "open_lots": [],
        "closed_trades": [],
        "equity_curve": [
            {
                "date": d.isoformat(),
                "equity": round(cfg.initial_capital, 2),
                "cash": round(cfg.initial_capital, 2),
                "market_value": 0.0,
                "benchmark_equity": round(cfg.initial_capital, 2),
                "drawdown": 0.0,
                "exposure": 0.0,
                "open_count": 0,
            }
        ],
        "decision_log": [],
        "last_date": d.isoformat(),
    }


def save_autopilot_account(account: dict[str, Any], path: Path = DEFAULT_AUTOPILOT_FILE) -> None:
    account["updated_at"] = _now_iso()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(account, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _live_lock_days(account: dict[str, Any]) -> int:
    """实盘托管账户强制执行的交易冷却天数（绝不低于市场 T+7 规则）。"""
    try:
        cfg = AutopilotConfig(**(account.get("config") or {})).normalized()
        preset = get_cost_preset(cfg.platform).trade_lock_days
    except Exception:
        preset = DEFAULT_TRADE_LOCK_DAYS
    return max(DEFAULT_TRADE_LOCK_DAYS, int(preset))


def _live_account_is_honest(account: dict[str, Any]) -> bool:
    """审计实盘托管账户是否满足「从当前日起算、无回溯建仓、无 T+7 内卖出」。

    任何回溯日期建仓/平仓、缺失起始日、或持有不足 T+7 的成交，都视为受污染的
    上帝视角账户，加载时将自动清零重建，绝不对外展示虚增的盈利。
    """
    started_raw = account.get("started_at_date")
    if not started_raw:
        return False
    try:
        started = _parse_date(started_raw)
    except ValueError:
        return False
    lock = _live_lock_days(account)
    for lot in account.get("open_lots", []) or []:
        try:
            entry = _parse_date(lot.get("entry_date"))
            unlock = _parse_date(lot.get("unlock_date"))
        except (ValueError, KeyError):
            return False
        if entry < started or unlock < entry + timedelta(days=lock):
            return False
    for tr in account.get("closed_trades", []) or []:
        try:
            entry = _parse_date(tr.get("entry_date"))
            exit_d = _parse_date(tr.get("exit_date"))
        except (ValueError, KeyError):
            return False
        if entry < started or exit_d < started:
            return False
        if exit_d < entry + timedelta(days=lock):
            return False
        if tr.get("hold_days") is not None and int(tr["hold_days"]) < lock:
            return False
    curve = account.get("equity_curve") or []
    if not curve:
        return False
    for pt in curve:
        try:
            if _parse_date(pt.get("date")) < started:
                return False
        except ValueError:
            return False
    return True


def load_autopilot_account(path: Path = DEFAULT_AUTOPILOT_FILE) -> dict[str, Any]:
    if not path.exists():
        acc = _new_empty_account(AutopilotConfig())
        save_autopilot_account(acc, path)
        return acc
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "cash" in data and "config" in data:
            if not _live_account_is_honest(data):
                # 旧版/被污染的托管账户：清零后严格从当前日重新起算
                cfg = AutopilotConfig(**(data.get("config") or {}))
                acc = _new_empty_account(cfg, date.today())
                save_autopilot_account(acc, path)
                return acc
            return data
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    acc = _new_empty_account(AutopilotConfig())
    save_autopilot_account(acc, path)
    return acc


def reset_autopilot_account(
    cfg: AutopilotConfig | dict[str, Any] | None = None,
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
    seed_days: int = 0,
) -> dict[str, Any]:
    """重置持久化托管账户：严格从今日 (date.today()) 以 100% 现金起算。

    禁止任何形式的 ``seed_days`` 回溯初始化——历史回测只在「历史真实演练」中展示，
    永远不得伪装成托管账户已经发生的持仓或盈利。
    """
    if int(seed_days or 0) > 0:
        raise ValueError("托管账户禁止回溯历史日期初始化，必须严格从当前日以纯现金起算")
    c = (cfg if isinstance(cfg, AutopilotConfig) else AutopilotConfig(**(cfg or {}))).normalized()
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    today = date.today()
    _, start_closes = _latest_real_closes(grouped)
    acc = _new_empty_account(c, today)
    cm = get_cost_preset(c.platform)
    if start_closes:
        alloc_each = c.initial_capital / len(start_closes)
        acc["bench_shares"] = {
            iid: alloc_each / (px * cm.buy_cost_multiplier) for iid, px in start_closes.items() if px > 0
        }
        acc["start_closes"] = start_closes
    save_autopilot_account(acc, path)
    return build_autopilot_snapshot(acc, grouped=grouped)


def _latest_real_closes(grouped: dict[str, list[MarketRecord]]) -> tuple[date, dict[str, float]]:
    """返回 (真实行情最新交易日, 仅含该交易日有报价的标的收盘价)。

    最新交易日停更/缺报价的标的不会混入，避免拿陈旧价格冒充当前真实市价成交。
    """
    dated: list[tuple[date, str, float]] = []
    for iid, recs in grouped.items():
        if not recs:
            continue
        last = recs[-1]
        if last.price is not None and float(last.price) > 0:
            dated.append((last.date, iid, float(last.price)))
    if not dated:
        return date.today(), {}
    as_of = max(d for d, _, _ in dated)
    closes = {iid: px for d, iid, px in dated if d == as_of}
    return as_of, closes


def build_autopilot_snapshot(
    account: dict[str, Any],
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
) -> dict[str, Any]:
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    as_of, close_map = _latest_real_closes(grouped)
    cfg = AutopilotConfig(**account.get("config", {})).normalized()
    cm, full_cm, withdraw_rate = _resolve_cost_models(cfg)
    display_day = max(as_of, date.today())
    open_out = _enrich_open_lots(account.get("open_lots", []), close_map, display_day)
    eq_curve = list(account.get("equity_curve", []))
    closed = list(account.get("closed_trades", []))

    summary = _compute_metrics(
        cfg=cfg,
        cm=cm,
        equity_curve=eq_curve,
        closed_trades=closed,
        open_positions=open_out,
        buy_count=int(account.get("buy_count", 0)),
        sell_count=int(account.get("sell_count", 0)),
        total_fees=float(account.get("total_fees_paid", 0.0)),
        realized_pnl=float(account.get("realized_pnl", 0.0)),
        t7_lock_blocks=int(account.get("t7_lock_blocks", 0)),
        total_traded_notional=float(account.get("total_traded_notional", 0.0)),
        kill_switch_triggered=bool(account.get("kill_switch_triggered", False)),
        kill_switch_reason=account.get("kill_switch_reason"),
        universe_size=len(grouped),
        data_source="steamdt_real_kline_365d",
    )
    wallet = _wallet_summary(account, cfg, withdraw_rate)
    summary, fee_breakdown, platform_comparison = _attach_fee_and_cashout(
        summary, cfg, cm, full_cm, withdraw_rate, eq_curve, closed, open_out, wallet=wallet
    )
    return {
        "mode": "live_autopilot",
        "config": asdict(cfg),
        "summary": summary,
        "wallet": wallet,
        "fee_breakdown": fee_breakdown,
        "platform_comparison": platform_comparison,
        "equity_curve": eq_curve[-260:],
        "item_attribution": _compute_attribution(closed, open_out),
        "open_positions": open_out,
        "trades": list(reversed(closed[-200:])),
        "decision_log": list(reversed(account.get("decision_log", [])[-60:])),
        "updated_at": account.get("updated_at"),
    }


def _update_equity_point(
    account: dict[str, Any],
    as_of: date,
    close_map: dict[str, float],
) -> tuple[float, float, float]:
    mv = 0.0
    for lot in account.get("open_lots", []):
        px = float(close_map.get(lot["item_id"], lot.get("last_price", lot["entry_raw_price"])))
        lot["last_price"] = px
        mv += float(lot["qty"]) * px
    cash = float(account["cash"])
    equity = cash + mv
    peak = max(float(account.get("peak_equity", equity)), equity)
    account["peak_equity"] = round(peak, 2)
    dd = (peak - equity) / peak if peak > 0 else 0.0
    exposure = mv / equity if equity > 0 else 0.0

    bench_shares = account.get("bench_shares") or {}
    start_closes = account.get("start_closes") or {}
    bench_eq = sum(
        float(sh) * float(close_map.get(iid, start_closes.get(iid, 0.0)))
        for iid, sh in bench_shares.items()
    )
    if bench_eq <= 0:
        bench_eq = float(account["config"]["initial_capital"])

    pt = {
        "date": as_of.isoformat(),
        "equity": round(equity, 2),
        "cash": round(cash, 2),
        "market_value": round(mv, 2),
        "benchmark_equity": round(bench_eq, 2),
        "drawdown": round(dd, 4),
        "exposure": round(exposure, 4),
        "open_count": len(account.get("open_lots", [])),
    }
    curve = account.setdefault("equity_curve", [])
    if curve and curve[-1]["date"] == pt["date"]:
        curve[-1] = pt
    else:
        curve.append(pt)
    account["last_date"] = as_of.isoformat()
    return equity, dd, exposure


def mark_autopilot_live(
    *,
    execute_exits: bool = True,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """按最新真实市场价格盯市重估托管账户（可选自动执行已解锁止盈止损）。

    严格规则：
      - 成交日一律取真实系统日期 ``today``，绝不使用数据里的历史日期回填；
      - 估值/成交价只取最新交易日的真实市场收盘价（``close_map``）；
      - T+7 冷却期未满的批次即使触发止盈止损也绝不卖出。
    """
    account = load_autopilot_account(path)
    is_real_data = grouped is None
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    today = date.today()
    _, close_map = _latest_real_closes(grouped)
    cfg = AutopilotConfig(**account["config"]).normalized()
    cm, _, withdraw_rate = _resolve_cost_models(cfg)
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(cm.trade_lock_days))

    sells_today: list[str] = []
    journal_entries: list[dict[str, Any]] = []
    if execute_exits:
        # auto_best 模式下提前批量拉取在仓解锁候选的多平台真实报价，卖出选净到手最高平台
        sell_cmp_map: dict[str, dict[str, Any]] = {}
        if is_real_data and cfg.platform == "auto_best" and account.get("open_lots"):
            try:
                from .platform_compare import analyze_platform_quotes, fetch_batch_platform_quotes

                lot_ids = sorted({str(l["item_id"]) for l in account.get("open_lots", []) if l.get("item_id")})
                raw_batch = fetch_batch_platform_quotes(lot_ids, refresh=False)
                for iid in lot_ids:
                    cmp = analyze_platform_quotes(iid, raw_batch.get(iid, []))
                    if cmp.get("available") and cmp.get("best_sell_in_platform"):
                        sell_cmp_map[iid] = cmp
            except Exception:
                sell_cmp_map = {}

        remaining: list[dict[str, Any]] = []
        for lot in account.get("open_lots", []):
            sell_cmp = sell_cmp_map.get(str(lot["item_id"]))
            best_sell_in = sell_cmp["best_sell_in_platform"] if sell_cmp else None
            px = (
                float(best_sell_in["sell_price"])
                if best_sell_in
                else float(close_map.get(lot["item_id"], lot.get("last_price", lot["entry_raw_price"])))
            )
            eff_sell_cm = (
                CostModel(
                    platform=str(best_sell_in["key"]),
                    fee_rate=float(best_sell_in["sell_fee_rate"]),
                    withdraw_fee_rate=0.0,
                    half_spread=0.0,
                    slippage=0.0,
                    trade_lock_days=lock_days,
                )
                if best_sell_in
                else cm
            )
            ret = (px * eff_sell_cm.sell_keep_ratio * float(lot["qty"]) - float(lot["cost_basis"])) / max(
                float(lot["cost_basis"]), 1e-6
            )
            hold = (today - _parse_date(lot["entry_date"])).days
            reason = None
            if account.get("kill_switch_triggered"):
                reason = "KILL_SWITCH"
            elif ret <= -cfg.stop_loss:
                reason = "STOP_LOSS"
            elif ret >= cfg.take_profit:
                reason = "TAKE_PROFIT"
            elif hold >= cfg.max_hold_days:
                reason = "MAX_HOLD"
            if reason:
                if today >= _parse_date(lot["unlock_date"]) and hold >= lock_days:
                    net_proc, s_fee, trade = _execute_sell_lot(lot, today, px, eff_sell_cm, reason)
                    if best_sell_in:
                        trade["sell_platform"] = best_sell_in["platform"]
                        trade["sell_platform_label"] = best_sell_in["label"]
                        trade["sell_fee_rate"] = best_sell_in["sell_fee_rate"]
                    account["cash"] = round(float(account["cash"]) + net_proc, 2)
                    account["total_fees_paid"] = round(float(account["total_fees_paid"]) + s_fee, 2)
                    account["total_traded_notional"] = round(float(account["total_traded_notional"]) + net_proc, 2)
                    account["realized_pnl"] = round(float(account["realized_pnl"]) + float(trade["net_pnl"]), 2)
                    account["sell_count"] = int(account.get("sell_count", 0)) + 1
                    account.setdefault("closed_trades", []).append(trade)
                    plat_tag = f" [{best_sell_in['label']}卖]" if best_sell_in else ""
                    sells_today.append(f"{lot['item_id']}({reason} {trade['net_return']*100:+.1f}%){plat_tag}")
                    if is_real_data:
                        rec_last = grouped.get(lot["item_id"], [None])[-1]
                        journal_entries.append(
                            _make_sell_journal_entry(
                                account_mode="live_autopilot",
                                cfg=cfg,
                                trading_cm=eff_sell_cm,
                                lot=lot,
                                trade=trade,
                                exec_date=today.isoformat(),
                                exec_price_basis="steamdt_platform_best_sell" if best_sell_in else "latest_real_close",
                                rec=rec_last,
                            )
                        )
                    continue
                account["t7_lock_blocks"] = int(account.get("t7_lock_blocks", 0)) + 1
            remaining.append(lot)
        account["open_lots"] = remaining

    equity, dd, exposure = _update_equity_point(account, today, close_map)
    if not account.get("kill_switch_triggered") and dd >= cfg.max_drawdown_limit:
        account["kill_switch_triggered"] = True
        account["kill_switch_reason"] = f"回撤 {dd*100:.2f}% 触及熔断线 {cfg.max_drawdown_limit*100:.0f}%"

    if sells_today:
        account.setdefault("decision_log", []).append(
            {
                "date": today.isoformat(),
                "equity": round(equity, 2),
                "cash": round(float(account["cash"]), 2),
                "exposure": round(exposure, 4),
                "buys": [],
                "sells": sells_today,
                "top_signals": [],
                "note": "盯市自动触发风控出场",
            }
        )

    if is_real_data and journal_entries:
        append_journal_entries(journal_entries)

    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account, grouped=grouped)


def step_autopilot_live(
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """用最新真实行情重训/打分并执行一轮 AI 自动买卖调仓。

    严格规则：
      - 交易日期一律用真实系统日期 ``today``（signal_date 记录对应真实行情日）；
      - 买入/卖出价一律为最新交易日的真实市场收盘价（``close_map``），不接受外部报价；
      - T+7 冷却期未满的批次绝不卖出；同一交易日不重复开新仓。
    """
    account = load_autopilot_account(path)
    is_real_data = grouped is None
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    today = date.today()
    data_as_of, close_map = _latest_real_closes(grouped)
    as_of = min(data_as_of, today)
    cfg = AutopilotConfig(**account["config"]).normalized()
    cm, full_cm, withdraw_rate = _resolve_cost_models(cfg)
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(cm.trade_lock_days))

    panel = _prepare_panel_data(grouped)
    bundle = _fit_engines_as_of(panel, as_of, cfg.horizon, cfg.engine)
    scores = _score_universe(bundle, panel, as_of)

    buys_today: list[str] = []
    sells_today: list[str] = []
    journal_entries: list[dict[str, Any]] = []

    # 1) 出场检查（SL/TP/MAX_HOLD/MODEL_SELL/KILL_SWITCH）
    remaining: list[dict[str, Any]] = []
    for lot in account.get("open_lots", []):
        px = float(close_map.get(lot["item_id"], lot.get("last_price", lot["entry_raw_price"])))
        ret = (px * cm.sell_keep_ratio * float(lot["qty"]) - float(lot["cost_basis"])) / max(
            float(lot["cost_basis"]), 1e-6
        )
        hold = (today - _parse_date(lot["entry_date"])).days
        sc = scores.get(lot["item_id"])
        reason = None
        if account.get("kill_switch_triggered"):
            reason = "KILL_SWITCH"
        elif ret <= -cfg.stop_loss:
            reason = "STOP_LOSS"
        elif ret >= cfg.take_profit:
            reason = "TAKE_PROFIT"
        elif hold >= cfg.max_hold_days:
            reason = "MAX_HOLD"
        elif sc and float(sc["edge"]) <= -cfg.buy_threshold:
            reason = "MODEL_SELL"

        if reason:
            if today >= _parse_date(lot["unlock_date"]) and hold >= lock_days:
                net_proc, s_fee, trade = _execute_sell_lot(lot, today, px, cm, reason)
                account["cash"] = round(float(account["cash"]) + net_proc, 2)
                account["total_fees_paid"] = round(float(account["total_fees_paid"]) + s_fee, 2)
                account["total_traded_notional"] = round(float(account["total_traded_notional"]) + net_proc, 2)
                account["realized_pnl"] = round(float(account["realized_pnl"]) + float(trade["net_pnl"]), 2)
                account["sell_count"] = int(account.get("sell_count", 0)) + 1
                account.setdefault("closed_trades", []).append(trade)
                sells_today.append(f"{lot['item_id']}({reason} {trade['net_return']*100:+.1f}%)")
                if is_real_data:
                    rec_last = grouped.get(lot["item_id"], [None])[-1]
                    journal_entries.append(
                        _make_sell_journal_entry(
                            account_mode="live_autopilot",
                            cfg=cfg,
                            trading_cm=cm,
                            lot=lot,
                            trade=trade,
                            exec_date=today.isoformat(),
                            exec_price_basis="latest_real_close",
                            rec=rec_last,
                        )
                    )
                continue
            account["t7_lock_blocks"] = int(account.get("t7_lock_blocks", 0)) + 1
        remaining.append(lot)
    account["open_lots"] = remaining

    equity, dd, exposure = _update_equity_point(account, today, close_map)
    if not account.get("kill_switch_triggered") and dd >= cfg.max_drawdown_limit:
        account["kill_switch_triggered"] = True
        account["kill_switch_reason"] = f"回撤 {dd*100:.2f}% 触及熔断线 {cfg.max_drawdown_limit*100:.0f}%"

    # 2) 自动买入高置信新标的
    top_signals_note: list[str] = []
    note = ""
    already_stepped = str(account.get("last_step_date") or "") == today.isoformat()
    if account.get("kill_switch_triggered"):
        note = str(account.get("kill_switch_reason") or "已触发熔断，暂停新开仓")
    elif already_stepped:
        note = "今日已完成 AI 调仓，同一交易日内不重复开新仓"
    else:
        held_items = {lot["item_id"] for lot in account["open_lots"]}
        slots_free = max(0, cfg.max_positions - len(held_items))
        cash = float(account["cash"])
        investable_cash = max(0.0, cash - equity * cfg.cash_reserve)
        candidates = [
            (iid, sc)
            for iid, sc in scores.items()
            if iid not in held_items
            and float(sc["edge"]) >= cfg.buy_threshold
            and close_map.get(iid, 0.0) > 0
            and item_matches_focus(iid, float(close_map.get(iid, 0.0)), cfg.focus)
        ]
        for iid, sc in sorted(
            candidates,
            key=lambda kv: (
                max(0.0, cm.net_return(float(kv[1]["exp_ret"]), cfg.horizon)) * max(0.05, float(kv[1]["edge"]))
                if cfg.sizing_mode == "max_return"
                else float(kv[1]["edge"]) / max(float(kv[1]["vol"]), 0.01)
            ),
            reverse=True,
        )[:4]:
            top_signals_note.append(f"{iid} (P={float(sc['p_up'])*100:.0f}%, {sc['driver']})")

        held_tier_counts: dict[str, int] = {}
        for lot in account["open_lots"]:
            t = _price_tier_bucket(float(lot.get("last_price", lot["entry_raw_price"])))
            held_tier_counts[t] = held_tier_counts.get(t, 0) + 1

        # 多平台实时智能比价（仅在 auto_best 且真实行情模式下调用官方 batch 接口，限流自动回退本地缓存）
        plat_cmp_map: dict[str, dict[str, Any]] = {}
        buy_close_map = dict(close_map)
        if is_real_data and cfg.platform == "auto_best" and candidates:
            try:
                from .platform_compare import analyze_platform_quotes, fetch_batch_platform_quotes

                top_cands = sorted(
                    candidates,
                    key=lambda kv: max(0.0, float(kv[1]["exp_ret"])) * max(0.05, float(kv[1]["edge"])),
                    reverse=True,
                )[:40]
                raw_batch = fetch_batch_platform_quotes([iid for iid, _ in top_cands])
                for iid, sc in top_cands:
                    cmp = analyze_platform_quotes(
                        iid,
                        raw_batch.get(iid, []),
                        expected_return=float(sc.get("exp_ret") or 0.0),
                    )
                    if cmp.get("available") and cmp.get("best_buy"):
                        plat_cmp_map[iid] = cmp
                        buy_close_map[iid] = float(cmp["best_buy"]["sell_price"])
            except Exception:
                plat_cmp_map = {}
                buy_close_map = dict(close_map)

        plan_targets = _plan_diversified_buys(
            candidates,
            buy_close_map,
            held_tier_counts,
            cfg,
            cm,
            equity,
            investable_cash,
            slots_free,
        )
        if plan_targets:
            tiers_hit: set[str] = set()
            total_units = 0
            for iid, sc, planned_target, p_tier, planned_qty in plan_targets:
                cmp = plat_cmp_map.get(iid)
                buy_plat_label = (cmp["best_buy"]["label"] if cmp else cfg.platform.upper())
                buy_plat_code = (cmp["best_buy"]["platform"] if cmp else cfg.platform.upper())
                sell_in_plat = (cmp["best_sell_in_platform"] if cmp else None)
                sell_out_plat = (cmp["best_sell_cash_out"] if cmp else None)
                raw_px = float(buy_close_map[iid])
                exec_px = raw_px * cm.buy_cost_multiplier
                cash_before = float(account["cash"])
                target = min(planned_target, cash_before)
                qty = min(planned_qty, math.floor(cash_before / exec_px)) if exec_px > 0 else 0
                if qty < 1 or qty * exec_px < cfg.min_order_notional:
                    continue
                tiers_hit.add(p_tier)
                total_units += qty
                cost_basis = qty * exec_px
                b_fee = qty * (exec_px - raw_px)
                account["cash"] = round(cash_before - cost_basis, 2)
                account["total_fees_paid"] = round(float(account["total_fees_paid"]) + b_fee, 2)
                account["total_traded_notional"] = round(float(account["total_traded_notional"]) + cost_basis, 2)
                account["buy_count"] = int(account.get("buy_count", 0)) + 1
                unlock = today + timedelta(days=lock_days)
                analysis = {
                    "p_up": sc["p_up"],
                    "p_lr": sc.get("p_lr"),
                    "p_hgb": sc.get("p_hgb"),
                    "p_et": sc.get("p_et"),
                    "edge": sc["edge"],
                    "exp_ret": sc["exp_ret"],
                    "vol_30d": sc["vol"],
                    "driver": sc["driver"],
                    "confidence_threshold": cfg.buy_threshold,
                    "sizing_mode": cfg.sizing_mode,
                    "price_tier": p_tier,
                    "price_tier_label": PRICE_TIER_LABELS.get(p_tier, p_tier),
                    "diversify_tiers": cfg.diversify_tiers,
                    "buy_platform": buy_plat_code,
                    "buy_platform_label": buy_plat_label,
                    "best_sell_platform": sell_in_plat["platform"] if sell_in_plat else None,
                    "best_sell_cash_out_platform": sell_out_plat["platform"] if sell_out_plat else None,
                    "est_sell_fee_rate": sell_in_plat["sell_fee_rate"] if sell_in_plat else cm.fee_rate,
                    "est_withdraw_fee_rate": sell_out_plat["withdraw_fee_rate"] if sell_out_plat else withdraw_rate,
                    "vs_buff_save_cash_out": cmp["vs_buff_save_cash_out"] if cmp else None,
                    "target_budget": round(target, 2),
                    "portfolio_weight_pct": round(cost_basis / max(equity, 1e-6), 4),
                    "cash_before": round(cash_before, 2),
                    "equity_before": round(equity, 2),
                    "open_positions_before": len(account["open_lots"]),
                    "fee_rate": cm.fee_rate,
                    "withdraw_fee_rate": withdraw_rate,
                }
                new_lot = {
                    "lot_id": uuid.uuid4().hex[:8],
                    "item_id": iid,
                    "signal_date": as_of.isoformat(),
                    "quote_date": as_of.isoformat(),
                    "entry_date": today.isoformat(),
                    "unlock_date": unlock.isoformat(),
                    "price_source": f"steamdt_platform_{buy_plat_code.lower()}" if cmp else "steamdt_real_kline_latest_close",
                    "buy_platform": buy_plat_code,
                    "best_sell_platform": sell_out_plat["platform"] if sell_out_plat else None,
                    "qty": qty,
                    "entry_raw_price": round(raw_px, 2),
                    "entry_exec_price": round(exec_px, 2),
                    "cost_basis": round(cost_basis, 2),
                    "entry_fees": round(b_fee, 2),
                    "last_price": round(raw_px, 2),
                    "entry_prob": sc["p_up"],
                    "price_tier": p_tier,
                    "price_tier_label": PRICE_TIER_LABELS.get(p_tier, p_tier),
                    "entry_reason": f"[{PRICE_TIER_LABELS.get(p_tier, p_tier)} · {buy_plat_label}买] P(UP)={float(sc['p_up'])*100:.1f}% · {sc['driver']}",
                    "entry_analysis": analysis,
                    "entry_features": sc.get("features") or [],
                }
                account["open_lots"].append(new_lot)
                route_tag = f" [{buy_plat_code}→{sell_out_plat['platform']}]" if (cmp and sell_out_plat) else ""
                buys_today.append(f"{iid}×{qty}@{raw_px:.0f}{route_tag}")
                if is_real_data:
                    rec_last = grouped.get(iid, [None])[-1]
                    journal_entries.append(
                        _make_buy_journal_entry(
                            account_mode="live_autopilot",
                            cfg=cfg,
                            trading_cm=cm,
                            full_cm=full_cm,
                            lot=new_lot,
                            signal_date=as_of.isoformat(),
                            exec_date=today.isoformat(),
                            exec_price_basis="latest_real_close",
                            rec=rec_last,
                            analysis=analysis,
                            features=sc.get("features") or [],
                        )
                    )
            account["last_step_date"] = today.isoformat()
            note = f"执行完成：买入 {len(buys_today)} 笔（共 {total_units} 件，覆盖 {len(tiers_hit)} 个价位档），卖出 {len(sells_today)} 笔（候选 {len(candidates)}）"
        elif not candidates:
            note = f"当前无标的达到置信阈值（≥{cfg.buy_threshold*100:.0f}%），继续空仓/持有观望"
        elif slots_free == 0:
            note = f"已达最大持仓上限（{cfg.max_positions}），未新开仓"
        else:
            note = "可用资金（扣缓冲后）不足以开新仓"
        if not note.startswith("执行完成"):
            account["last_step_date"] = today.isoformat()

    if is_real_data and journal_entries:
        append_journal_entries(journal_entries)

    equity, dd, exposure = _update_equity_point(account, today, close_map)
    account.setdefault("decision_log", []).append(
        {
            "date": today.isoformat(),
            "quote_date": as_of.isoformat(),
            "equity": round(equity, 2),
            "cash": round(float(account["cash"]), 2),
            "exposure": round(exposure, 4),
            "buys": buys_today,
            "sells": sells_today,
            "top_signals": top_signals_note,
            "note": note,
        }
    )

    save_autopilot_account(account, path)
    snap = build_autopilot_snapshot(account, grouped=grouped)
    snap["top_watchlist"] = [
        {"item_id": iid, "last_price": round(float(close_map.get(iid, 0.0)), 2), **sc}
        for iid, sc in sorted(scores.items(), key=lambda kv: float(kv[1]["edge"]), reverse=True)[:10]
    ]
    return snap


# 外部钱包 ⇄ 平台账户资金划转（充入 0% 费，提现按当前平台提现费率实扣一次）
def _ensure_wallet_fields(account: dict[str, Any]) -> None:
    init_cap = float((account.get("config") or {}).get("initial_capital") or 0.0)
    account.setdefault("wallet_balance", 0.0)
    account.setdefault("total_deposited", round(init_cap, 2))
    account.setdefault("total_withdrawn_gross", 0.0)
    account.setdefault("total_withdrawn_net", 0.0)
    account.setdefault("total_withdraw_fees_paid", 0.0)
    account.setdefault("wallet_ledger", [])


def _wallet_summary(account: dict[str, Any], cfg: AutopilotConfig, withdraw_rate: float) -> dict[str, Any]:
    _ensure_wallet_fields(account)
    cash = float(account.get("cash") or 0.0)
    w_bal = float(account.get("wallet_balance") or 0.0)
    tot_dep = float(account.get("total_deposited") or 0.0)
    tot_w_gross = float(account.get("total_withdrawn_gross") or 0.0)
    tot_w_net = float(account.get("total_withdrawn_net") or 0.0)
    tot_w_fee = float(account.get("total_withdraw_fees_paid") or 0.0)
    return {
        "wallet_balance": round(w_bal, 2),
        "available_cash": round(cash, 2),
        "withdraw_fee_rate": round(withdraw_rate, 4),
        "total_deposited": round(tot_dep, 2),
        "total_withdrawn_gross": round(tot_w_gross, 2),
        "total_withdrawn_net": round(tot_w_net, 2),
        "total_withdraw_fees_paid": round(tot_w_fee, 2),
        "net_contributed": round(tot_dep - tot_w_gross, 2),
        "combined_assets_hint": round(w_bal + cash, 2),
        "ledger": list(reversed((account.get("wallet_ledger") or [])[-30:])),
    }


def deposit_to_autopilot(
    amount: float,
    *,
    note: str = "",
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """从外部钱包充值进入托管账户（0% 手续费，增加平台可用现金）。"""
    amt = round(float(amount), 2)
    if amt <= 0:
        raise ValueError("充值金额必须大于 0")
    account = load_autopilot_account(path)
    _ensure_wallet_fields(account)
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    as_of, close_map = _latest_real_closes(grouped)
    account["cash"] = round(float(account["cash"]) + amt, 2)
    account["total_deposited"] = round(float(account["total_deposited"]) + amt, 2)
    # 若尚未建仓或按外部钱包追加本金，同步提升本金基数便于客观核算收益率
    account.setdefault("config", {})["initial_capital"] = round(
        float(account["config"].get("initial_capital") or 0.0) + amt, 2
    )
    account.setdefault("wallet_ledger", []).append(
        {
            "id": uuid.uuid4().hex[:8],
            "timestamp": _now_iso(),
            "date": date.today().isoformat(),
            "type": "DEPOSIT",
            "amount": amt,
            "fee": 0.0,
            "net_amount": amt,
            "account_cash_after": account["cash"],
            "wallet_balance_after": round(float(account["wallet_balance"]), 2),
            "note": note.strip() or "从钱包充入平台账户（0% 手续费）",
        }
    )
    _update_equity_point(account, max(as_of, date.today()), close_map)
    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account, grouped=grouped)


def withdraw_from_autopilot(
    amount: float,
    *,
    note: str = "",
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """从托管账户可用现金提现至外部钱包（按当前平台提现费率实扣一次手续费）。"""
    amt = round(float(amount), 2)
    if amt <= 0:
        raise ValueError("提现金额必须大于 0")
    account = load_autopilot_account(path)
    _ensure_wallet_fields(account)
    cash = float(account["cash"])
    if amt > cash + 1e-6:
        raise ValueError(
            f"可用现金不足（申请 ¥{amt:.2f}，当前可用现金 ¥{cash:.2f}；仓库饰品需先卖出成交后才可提现）"
        )
    amt = min(amt, cash)
    cfg = AutopilotConfig(**account.get("config", {})).normalized()
    _, _, withdraw_rate = _resolve_cost_models(cfg)
    w_fee = round(amt * withdraw_rate, 2)
    net_to_wallet = round(amt - w_fee, 2)

    account["cash"] = round(max(0.0, cash - amt), 2)
    account["wallet_balance"] = round(float(account["wallet_balance"]) + net_to_wallet, 2)
    account["total_withdrawn_gross"] = round(float(account["total_withdrawn_gross"]) + amt, 2)
    account["total_withdrawn_net"] = round(float(account["total_withdrawn_net"]) + net_to_wallet, 2)
    account["total_withdraw_fees_paid"] = round(float(account["total_withdraw_fees_paid"]) + w_fee, 2)
    account.setdefault("wallet_ledger", []).append(
        {
            "id": uuid.uuid4().hex[:8],
            "timestamp": _now_iso(),
            "date": date.today().isoformat(),
            "type": "WITHDRAW",
            "amount": round(amt, 2),
            "fee": w_fee,
            "fee_rate": round(withdraw_rate, 4),
            "net_amount": net_to_wallet,
            "account_cash_after": account["cash"],
            "wallet_balance_after": account["wallet_balance"],
            "note": note.strip() or f"提现至外部钱包（实扣 {withdraw_rate * 100:.2f}% 提现费 ¥{w_fee:.2f}）",
        }
    )
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    as_of, close_map = _latest_real_closes(grouped)
    _update_equity_point(account, max(as_of, date.today()), close_map)
    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account, grouped=grouped)


# 并发安全：托管账户为「读-改-写」JSON，统一进程内重入锁，避免手动调仓/盯市/重置并发覆盖
from .security import locked_state as _locked_state  # noqa: E402

step_autopilot_live = _locked_state(step_autopilot_live)
mark_autopilot_live = _locked_state(mark_autopilot_live)
reset_autopilot_account = _locked_state(reset_autopilot_account)
deposit_to_autopilot = _locked_state(deposit_to_autopilot)
withdraw_from_autopilot = _locked_state(withdraw_from_autopilot)
