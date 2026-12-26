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
from .portfolio_risk import drawdown_throttle, returns_map_for_items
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
    cost_stress_check: bool = True
    # 组合级风控（v1.21.0）
    max_category_weight: float = 0.35  # 同一品类市值占净值上限（枪/刀/手套/箱子/其他）
    max_pair_correlation: float = 0.95  # 新候选与持仓/已选标的 60 日收益相关性上限
    dd_throttle_start: float = 0.50  # 回撤达到 max_drawdown_limit 的该比例后开始线性节流
    # 容量/流动性约束（v1.23.0）
    capacity_check: bool = True  # 实盘挂单前用平台最新挂单深度限仓（无报价时不约束）
    max_liquidity_participation: float = 0.15  # 单笔最多吃掉可见挂单深度的比例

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
            cost_stress_check=bool(self.cost_stress_check),
            max_category_weight=max(0.10, min(1.0, float(self.max_category_weight))),
            max_pair_correlation=max(0.30, min(1.0, float(self.max_pair_correlation))),
            dd_throttle_start=max(0.10, min(1.0, float(self.dd_throttle_start))),
            capacity_check=bool(self.capacity_check),
            max_liquidity_participation=max(0.01, min(0.50, float(self.max_liquidity_participation))),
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


def _stress_cost_model(cfg: AutopilotConfig, cm: CostModel) -> CostModel:
    """候选买入的成本压力测试模型：在当前交易费率上叠加双边半价差 + 滑点。

    默认 ``fee_only`` 口径假设挂单零滑点；新开仓候选还必须在该保守口径下
    ``net_ret > 0`` 才允许下单，避免把「费率刚好覆盖」的弱信号放进组合。
    """
    raw_plat = str(cfg.platform or "buff").strip().lower()
    if raw_plat == "auto_best":
        base = CostModel(
            platform="auto_best",
            fee_rate=0.02,
            withdraw_fee_rate=0.0,
            half_spread=0.008,
            slippage=0.004,
            trade_lock_days=7,
        )
    else:
        base = get_cost_preset(raw_plat)
    return CostModel(
        platform=cm.platform,
        fee_rate=cm.fee_rate,
        withdraw_fee_rate=0.0,
        half_spread=base.half_spread,
        slippage=base.slippage,
        capital_rate_annual=base.capital_rate_annual,
        trade_lock_days=base.trade_lock_days,
    )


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


def _held_category_values(
    lots: list[dict[str, Any]],
    close_map: dict[str, float],
    *,
    skip_lot_ids: set[str] | None = None,
) -> dict[str, float]:
    """把现有持仓按品类汇总为市值（currency），用于组合级品类集中度上限。"""
    skip = skip_lot_ids or set()
    out: dict[str, float] = {}
    for lot in lots:
        if str(lot.get("lot_id")) in skip:
            continue
        iid = str(lot.get("item_id") or "")
        px = float(close_map.get(iid, lot.get("last_price", lot.get("entry_raw_price", 0.0))) or 0.0)
        value = px * float(lot.get("qty", 0) or 0)
        cat = item_category(iid)
        out[cat] = out.get(cat, 0.0) + value
    return out


def _plan_diversified_buys(
    candidates: list[tuple[str, dict[str, Any]]],
    close_map: dict[str, float],
    held_tier_counts: dict[str, int],
    cfg: AutopilotConfig,
    cm: CostModel,
    equity: float,
    investable_cash: float,
    slots_free: int,
    stress_cm: CostModel | None = None,
    risk_scale: float = 1.0,
    held_category_values: dict[str, float] | None = None,
    corr_returns: dict[str, dict[Any, float]] | None = None,
    held_corr_items: list[str] | None = None,
    capacity_map: dict[str, dict[str, Any]] | None = None,
) -> list[tuple[str, dict[str, Any], float, str, int]]:
    """在保证扣成本后预期净收益为正的前提下，跨价格档位分散并最大化资金利用率。

    ``stress_cm`` 可选：传入保守成本模型（叠加半价差+滑点）时，候选还必须在
    该口径下净收益为正——默认 ``fee_only`` 的零滑点假设不能作为唯一依据。

    组合级风控（均向后兼容，不传即不生效）：
      - ``risk_scale``：回撤节流系数（见 ``portfolio_risk.drawdown_throttle``），
        同时缩放可投资金与单仓上限；
      - ``held_category_values``：现有持仓按品类的市值（currency），同一品类
        买入后市值不得超过 ``equity × cfg.max_category_weight``；
      - ``corr_returns`` / ``held_corr_items``：候选与现有持仓（以及本次已选
        标的）的 60 日收益相关性超过 ``cfg.max_pair_correlation`` 时拒绝。
      - ``capacity_map``：每标的挂单深度容量（见 ``capacity.capacity_from_quotes``），
        容量不足最小下单额时剔除，分配阶段将件数截断到 ``max_qty``；未出现在
        该字典中的标的视为「无深度数据」，不施加约束。

    返回列表元素为: ``(item_id, score_dict, target_budget, price_tier, planned_qty)``。
    """
    scale = max(0.0, min(1.0, float(risk_scale)))
    if scale <= 1e-9:
        return []
    if slots_free <= 0 or investable_cash < cfg.min_order_notional or not candidates:
        return []

    from .portfolio_risk import correlation_from_dated

    investable_cash = investable_cash * scale
    if investable_cash < cfg.min_order_notional:
        return []
    cap_amt = max(cfg.min_order_notional, equity * cfg.max_single_weight * scale)
    max_cat_amt = max(cfg.min_order_notional, equity * float(cfg.max_category_weight))
    cat_spent: dict[str, float] = {str(k): float(v) for k, v in (held_category_values or {}).items()}
    corr_map = corr_returns or {}
    held_corr_ids = [str(x) for x in (held_corr_items or [])]
    max_corr = float(cfg.max_pair_correlation)
    cap_lookup = capacity_map or {}

    scored: list[dict[str, Any]] = []
    for iid, sc in candidates:
        raw_px = float(close_map.get(iid, 0.0))
        if raw_px <= 0:
            continue
        exec_px = raw_px * cm.buy_cost_multiplier
        if exec_px > min(cap_amt, investable_cash) + 1e-9:
            continue
        net_ret = cm.net_return(float(sc["exp_ret"]), cfg.horizon)
        if net_ret <= 0:
            # 硬门槛：任何仓位模式下，扣当前成本后预期为负的标的一律不买
            continue
        net_ret_stress = (stress_cm or cm).net_return(float(sc["exp_ret"]), cfg.horizon)
        if stress_cm is not None and net_ret_stress <= 0:
            # 成本压力测试：按「半价差+滑点」保守口径仍须为正
            continue
        # 容量约束：挂单深度不足时剔除，避免「买得进、T+7 卖不掉」
        max_qty: int | None = None
        cap = cap_lookup.get(iid)
        if cap is not None and cap.get("checked", True):
            if not cap.get("available", False):
                continue
            max_qty = int(cap.get("max_qty") or 0)
            if max_qty < 1:
                continue
            min_lots = max(1, math.ceil(cfg.min_order_notional / exec_px))
            if min_lots > max_qty:
                continue
        edge = float(sc["edge"])
        vol = max(float(sc["vol"]), 0.01)
        if cfg.sizing_mode == "max_return":
            rank_score = max(0.0, net_ret) * max(0.05, edge)
        else:
            rank_score = max(0.01, edge) / vol
        cat = item_category(iid)
        if cat_spent.get(cat, 0.0) >= max_cat_amt - 1e-9:
            continue
        cand_rets = corr_map.get(iid)
        if cand_rets and held_corr_ids:
            blocked = False
            for hid in held_corr_ids:
                other = corr_map.get(hid)
                if other and correlation_from_dated(cand_rets, other) > max_corr:
                    blocked = True
                    break
            if blocked:
                continue
        scored.append(
            {
                "iid": iid,
                "sc": sc,
                "raw_px": raw_px,
                "exec_px": exec_px,
                "net_ret": net_ret,
                "net_ret_stress": net_ret_stress,
                "edge": edge,
                "vol": vol,
                "rank_score": rank_score,
                "tier": _price_tier_bucket(raw_px),
                "cat": cat,
                "max_qty": max_qty,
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

    def _corr_conflict(x: dict[str, Any], others: list[dict[str, Any]]) -> bool:
        if not corr_map:
            return False
        xr = corr_map.get(x["iid"])
        if not xr:
            return False
        for other in others:
            orr = corr_map.get(other["iid"])
            if orr and correlation_from_dated(xr, orr) > max_corr:
                return True
        return False

    def _cap_qty(x: dict[str, Any], qty: int) -> int:
        """按挂单深度容量截断件数；无容量数据时不限制。"""
        mq = x.get("max_qty")
        q = int(qty)
        if mq is None:
            return q
        return max(0, min(q, int(mq)))

    def _cat_room(x: dict[str, Any]) -> float:
        cat = str(x.get("cat") or item_category(x["iid"]))
        return max(0.0, max_cat_amt - cat_spent.get(cat, 0.0))

    if not cfg.diversify_tiers:
        chosen: list[dict[str, Any]] = []
        for x in scored:
            if len(chosen) >= slots_free:
                break
            if _corr_conflict(x, chosen):
                continue
            chosen.append(x)
        if cfg.sizing_mode == "max_return":
            out_legacy: list[tuple[str, dict[str, Any], float, str, int]] = []
            rem = investable_cash
            for x in chosen:
                if rem < cfg.min_order_notional:
                    break
                t_amt = min(cap_amt, rem, _cat_room(x))
                qty = _cap_qty(x, math.floor(t_amt / x["exec_px"]))
                if qty < 1 or qty * x["exec_px"] < cfg.min_order_notional:
                    continue
                cost = qty * x["exec_px"]
                out_legacy.append((x["iid"], x["sc"], round(cost, 2), x["tier"], qty))
                rem -= cost
                cat = str(x["cat"])
                cat_spent[cat] = cat_spent.get(cat, 0.0) + cost
            return out_legacy
        rws = [1.0 if cfg.sizing_mode == "equal" else max(0.01, x["edge"]) / x["vol"] for x in chosen]
        w_sum = sum(rws) or 1.0
        out_leg2: list[tuple[str, dict[str, Any], float, str, int]] = []
        rem = investable_cash
        for x, rw in zip(chosen, rws):
            t_amt = min(cap_amt, investable_cash * (rw / w_sum), rem, _cat_room(x))
            qty = _cap_qty(x, math.floor(t_amt / x["exec_px"]))
            if qty < 1 or qty * x["exec_px"] < cfg.min_order_notional:
                continue
            cost = qty * x["exec_px"]
            out_leg2.append((x["iid"], x["sc"], round(cost, 2), x["tier"], qty))
            rem -= cost
            cat = str(x["cat"])
            cat_spent[cat] = cat_spent.get(cat, 0.0) + cost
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
        pick = None
        for x in by_tier[t]:
            if _corr_conflict(x, selected):
                continue
            pick = x
            break
        if pick is None:
            continue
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
            if _corr_conflict(x, selected):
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
        if init_cost <= min(cap_amt, rem_cash, _cat_room(x)) + 1e-9:
            qty_map[x["iid"]] = min_qty
            rem_cash -= init_cost
            tier_spent[x["tier"]] = tier_spent.get(x["tier"], 0.0) + init_cost
            cat = str(x["cat"])
            cat_spent[cat] = cat_spent.get(cat, 0.0) + init_cost

    # 分配阶段 B：将剩余可用现金按「收益 × 档位均衡系数」逐件加仓，尽可能多购入并充分利用资金
    while rem_cash > 1e-6:
        best_add = None
        best_val = -1.0
        for x in selected:
            iid = x["iid"]
            next_qty = qty_map[iid] + 1
            if x.get("max_qty") is not None and next_qty > int(x["max_qty"]):
                continue  # 已达挂单深度容量上限
            if x["exec_px"] > rem_cash + 1e-9:
                continue
            if next_qty * x["exec_px"] > cap_amt + 1e-9:
                continue
            if x["exec_px"] > _cat_room(x) + 1e-9:
                continue  # 品类集中度已到上限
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
        cat = str(best_add["cat"])
        cat_spent[cat] = cat_spent.get(cat, 0.0) + best_add["exec_px"]

    # 分配阶段 C：若仍有未使用的槽位与零头现金，回收资金再挑买得起的次优高分低价标的
    active_count = sum(1 for q in qty_map.values() if q > 0)
    if rem_cash >= cfg.min_order_notional and active_count < slots_free:
        for x in scored:
            if active_count >= slots_free or rem_cash < cfg.min_order_notional:
                break
            iid = x["iid"]
            if qty_map.get(iid, 0) > 0:
                continue
            if _corr_conflict(x, selected):
                continue
            min_qty = max(1, math.ceil(cfg.min_order_notional / x["exec_px"]))
            if x.get("max_qty") is not None and min_qty > int(x["max_qty"]):
                continue  # 容量不足以满足最小下单额
            cost = min_qty * x["exec_px"]
            if cost <= min(cap_amt, rem_cash, _cat_room(x)) + 1e-9:
                selected.append(x)
                by_id[iid] = x
                qty_map[iid] = min_qty
                rem_cash -= cost
                active_count += 1
                cat = str(x["cat"])
                cat_spent[cat] = cat_spent.get(cat, 0.0) + cost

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
    """使用执行日（信号日之后一根 bar）的真实收盘价成交。

    历史实现取 ``rec.open`` 并宣称「次日开盘价成交」，但 SteamDT 日线的
    ``open`` 几乎恒等于前一日收盘（实测 99%+，小时线日开盘同理），而信号又是
    用前一日收盘算的——结果等价于按信号当日收盘价成交（同 bar 成交、零延迟）。
    这里改为取执行日收盘价，保证「t 日收盘出信号 → t+1 日收盘成交」至少滞后一根 bar。
    """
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
            "mkt_daily": {},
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
        "mkt_daily": mkt_daily,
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
    *,
    calibration_state_path: Path | None = None,
) -> dict[str, Any] | None:
    """严格因果训练：仅使用目标日 ``d_end <= as_of`` 的历史样本。

    v1.23.0 起校准证据改用「滚动时间外样本（walk-forward OOF）」：
      - 基础集成模型按扩展窗口多折训练：每折只用该折起始日之前已结束的标签，
        验证折做 purge（验证样本起始日 >= 训练集最后标签结束日），避免同 bar 泄漏；
      - 收集各折样本外原始概率（覆盖约 5~6 个月、跨越 bull/side/bear 多种市场状态），
        用于拟合 Platt / 时间衰减 Platt / 按状态分层 Platt，并在最后一段按日期分组
        且 purge 的 holdout 上比较 Brier，只有确实改善才启用（否则 method="none"）；
      - 最终生产模型用全部截至 ``as_of`` 的样本重训（校准证据来自折外预测，
        不再占用最后 20% 样本做单一留出）。
    小样本面板（<400 条）自动退回旧的 80/20 留出切分 + 单折校准。

    v1.24.0：
      - 新增市场广度状态 ``breadth``（近 5 日上涨标的占比 weak/mid/strong），作为
        ``state_variants={"breadth": ...}`` 候选参与择优（真实数据 holdout Brier
        0.2192，优于趋势分层的 0.2311 与原始分 0.2539）；
      - 传入 ``calibration_state_path`` 时，通过 ``calibration_registry`` 把本次候选与
        已持久化的线上校准器在同一 OOF holdout 上做冠军/挑战者比较，仅当显著更优才晋级。
    """
    import os
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    fit_h = 3 if horizon <= 4 else (7 if horizon <= 10 else 14)
    dated: list[tuple[date, date, list[float], int, float]] = []

    for rows_i in panel["feat_rows_by_item"].values():
        limit = len(rows_i) - fit_h
        # 采样步长 = 预测视界：同一标的相邻标签不再共享未来窗口（消除重叠样本导致的伪独立）
        for idx in range(0, limit, fit_h):
            d_start, p0, f_vec = rows_i[idx]
            d_end, p1, _ = rows_i[idx + fit_h]
            if d_end > as_of:
                break
            if p0 <= 0 or p1 <= 0:
                continue
            ret = math.log(p1 / p0)
            dated.append((d_start, d_end, f_vec, 1 if p1 > p0 else 0, max(-0.35, min(0.35, ret))))

    if len(dated) < 150 or len({row[3] for row in dated}) < 2:
        return None

    dated.sort(key=lambda row: row[1])
    et_jobs = min(8, max(2, (os.cpu_count() or 4) // 2))

    def _fit_classifiers(rows: list[tuple[date, date, list[float], int, float]]) -> dict[str, Any]:
        X_fold = np.asarray([r[2] for r in rows], dtype=float)
        y_fold = np.asarray([r[3] for r in rows], dtype=int)
        sc_fold = StandardScaler().fit(X_fold)
        Xs_fold = np.clip(sc_fold.transform(X_fold), -4.0, 4.0)
        return {
            "scaler": sc_fold,
            "lr": LogisticRegression(C=0.05, class_weight="balanced", max_iter=500).fit(Xs_fold, y_fold),
            "hgb": HistGradientBoostingClassifier(
                max_iter=60,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=max(30, len(X_fold) // 80),
                l2_regularization=10.0,
                class_weight="balanced",
                random_state=42,
            ).fit(X_fold, y_fold),
            "et": ExtraTreesClassifier(
                n_estimators=70,
                max_depth=6,
                min_samples_leaf=max(20, len(X_fold) // 100),
                class_weight="balanced",
                random_state=42,
                n_jobs=et_jobs,
            ).fit(X_fold, y_fold),
        }

    def _raw_probs(
        art: dict[str, Any],
        rows: list[tuple[date, date, list[float], int, float]],
        dw: dict[str, float],
    ) -> "np.ndarray":
        X_pred = np.asarray([r[2] for r in rows], dtype=float)
        Xs_pred = np.clip(art["scaler"].transform(X_pred), -4.0, 4.0)
        return (
            float(dw["lr"]) * art["lr"].predict_proba(Xs_pred)[:, 1]
            + float(dw["hgb"]) * art["hgb"].predict_proba(X_pred)[:, 1]
            + float(dw["et"]) * art["et"].predict_proba(X_pred)[:, 1]
        )

    from .auto_optimizer import get_active_direction_weights
    from .probability_calibration import (
        classify_breadth,
        compute_market_breadth,
        compute_market_regimes,
        identity_calibration,
        select_calibrator,
    )

    regimes_by_date = compute_market_regimes(panel.get("mkt_daily") or {})
    breadth_values = compute_market_breadth(
        panel.get("close_by_date_item") or {}, panel.get("dates") or []
    )
    breadth_states = {d: classify_breadth(v) for d, v in breadth_values.items()}
    dw = get_active_direction_weights("real")

    # ---- 1) 滚动时间外样本（walk-forward OOF），仅方向类引擎 ----
    oof_rows: list[tuple[date, date, float, int]] = []
    oof_folds = 0
    oof_failed_folds = 0
    if engine in {"direction_stack", "blend"} and len(dated) >= 400:
        unique_end_dates = sorted({row[1] for row in dated})
        n_dates = len(unique_end_dates)
        if n_dates >= 12:
            rows_per_date: dict[date, int] = {}
            for row in dated:
                rows_per_date[row[1]] = rows_per_date.get(row[1], 0) + 1
            target_train = max(300, int(len(dated) * 0.35))
            cum = 0
            start_date_idx: int | None = None
            for di, day in enumerate(unique_end_dates):
                cum += rows_per_date.get(day, 0)
                if cum >= target_train and di + 2 < n_dates:
                    start_date_idx = di + 1
                    break
            if start_date_idx is not None:
                block = max(2, int(round(n_dates * 0.09)))
                cut = start_date_idx
                while cut < n_dates:
                    block_end = min(n_dates, cut + block)
                    block_start = unique_end_dates[cut]
                    block_stop = unique_end_dates[block_end] if block_end < n_dates else None
                    fold_train = [row for row in dated if row[1] < block_start]
                    if len(fold_train) >= 300 and len({row[3] for row in fold_train}) >= 2:
                        # purge：验证样本起始日必须 >= 训练集最后标签结束日
                        last_train_end = fold_train[-1][1]
                        fold_eval = [
                            row
                            for row in dated
                            if row[1] >= block_start
                            and (block_stop is None or row[1] < block_stop)
                            and row[0] >= last_train_end
                        ]
                        if len(fold_eval) >= 30:
                            try:
                                art = _fit_classifiers(fold_train)
                                probs = _raw_probs(art, fold_eval, dw)
                                oof_rows.extend(
                                    (row[0], row[1], float(p), row[3]) for row, p in zip(fold_eval, probs)
                                )
                                oof_folds += 1
                            except Exception:
                                oof_failed_folds += 1
                    cut = block_end

    calibration_source = "none"
    holdout_cal_rows: list[tuple[date, date, list[float], int, float]] = []
    purge_boundary: date | None = None
    if oof_folds >= 2 and len(oof_rows) >= 300:
        calibration_source = "walk_forward_oof"
        train_rows = dated  # 最终生产模型使用全部截至 as_of 的样本
    else:
        if engine in {"direction_stack", "blend"} and len(dated) >= 300:
            split = int(len(dated) * 0.8)
            boundary = dated[split - 1][1]
            purged_cal = [row for row in dated[split:] if row[0] >= boundary]
            if len(purged_cal) >= 60:
                train_rows = dated[:split]
                holdout_cal_rows = purged_cal
                purge_boundary = boundary
            else:
                train_rows = dated
        else:
            train_rows = dated
        calibration_source = "holdout_split" if holdout_cal_rows else "none"

    # ---- 2) 最终生产模型（全部截至 as_of 的样本） ----
    X = np.asarray([row[2] for row in train_rows], dtype=float)
    y_c = np.asarray([row[3] for row in train_rows], dtype=int)
    scaler = StandardScaler().fit(X)
    Xs = np.clip(scaler.transform(X), -4.0, 4.0)

    X_all = np.asarray([row[2] for row in dated], dtype=float)
    y_r_all = np.asarray([row[4] for row in dated], dtype=float)
    Xs_all = np.clip(scaler.transform(X_all), -4.0, 4.0)

    if calibration_source == "walk_forward_oof":
        cal_sample_count = len(oof_rows)
        cal_min_start = min(r[0] for r in oof_rows).isoformat()
        cal_max_end = max(r[1] for r in oof_rows).isoformat()
    elif holdout_cal_rows:
        cal_sample_count = len(holdout_cal_rows)
        cal_min_start = min(row[0] for row in holdout_cal_rows).isoformat()
        cal_max_end = max(row[1] for row in holdout_cal_rows).isoformat()
    else:
        cal_sample_count = 0
        cal_min_start = None
        cal_max_end = None

    bundle: dict[str, Any] = {
        "as_of": as_of.isoformat(),
        "horizon_anchor": fit_h,
        "train_samples": len(train_rows),
        "total_samples": len(dated),
        "calibration_samples": cal_sample_count,
        "calibration_source": calibration_source,
        "oof_folds": oof_folds if calibration_source == "walk_forward_oof" else 0,
        "oof_failed_folds": oof_failed_folds,
        "label_stride": fit_h,
        "calibration_purged": bool(cal_sample_count),
        "purge_boundary": purge_boundary.isoformat() if purge_boundary else None,
        "calibration_min_start": cal_min_start,
        "calibration_max_end": cal_max_end,
        "market_regimes": regimes_by_date,
        "market_breadth": breadth_states,
        "market_breadth_values": breadth_values,
        "scaler": scaler,
        "engine": engine,
    }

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
            tasks["ridge"] = pool.submit(lambda: Ridge(alpha=120.0).fit(Xs_all, y_r_all))
        for key, fut in tasks.items():
            bundle[key] = fut.result()

    # ---- 3) 概率校准（状态分层：趋势/广度 + 时间衰减，仅当 OOF holdout Brier 改善才启用） ----
    calibrator: dict[str, Any] = identity_calibration("insufficient_samples")
    regime_counts: dict[str, int] = {}
    if calibration_source == "walk_forward_oof":
        try:
            cal_scores = [r[2] for r in oof_rows]
            cal_labels = [r[3] for r in oof_rows]
            cal_dates = [r[0] for r in oof_rows]
            cal_ends = [r[1] for r in oof_rows]
            cal_regimes = [regimes_by_date.get(r[0], "unknown") for r in oof_rows]
            cal_breadth = [breadth_states.get(r[0], "unknown") for r in oof_rows]
            regime_counts = {reg: cal_regimes.count(reg) for reg in sorted(set(cal_regimes))}
            calibrator = select_calibrator(
                cal_scores,
                cal_labels,
                dates=cal_dates,
                regimes=cal_regimes,
                state_variants={"breadth": cal_breadth},
                label_end_dates=cal_ends,
            )
            if calibration_state_path is not None:
                try:
                    from .calibration_registry import resolve_active_calibrator

                    oof_states = [
                        {
                            "trend": regimes_by_date.get(r[0], "unknown"),
                            "breadth": breadth_states.get(r[0], "unknown"),
                        }
                        for r in oof_rows
                    ]
                    resolved = resolve_active_calibrator(
                        calibration_state_path,
                        engine=engine,
                        horizon=horizon,
                        new_calibrator=calibrator,
                        scores=cal_scores,
                        labels=cal_labels,
                        dates=cal_dates,
                        label_end_dates=cal_ends,
                        states=oof_states,
                    )
                    bundle["calibration_candidate"] = {
                        "method": calibrator.get("method"),
                        "selected_candidate": calibrator.get("selected_candidate"),
                        "state_key": calibrator.get("state_key"),
                        "brier_cal": calibrator.get("brier_cal"),
                        "brier_raw": calibrator.get("brier_raw"),
                    }
                    calibrator = resolved["calibrator"]
                    bundle["calibration_version"] = resolved["version"]
                    bundle["calibration_decision"] = resolved["decision"]
                    bundle["calibration_decision_reason"] = resolved.get("reason")
                    bundle["calibration_holdout"] = resolved.get("holdout")
                except Exception:
                    bundle["calibration_decision"] = "registry_error"
        except Exception:
            calibrator = identity_calibration("calibration_failed")
    elif holdout_cal_rows and "lr" in bundle:
        try:
            p_cal = _raw_probs(
                {"scaler": scaler, "lr": bundle["lr"], "hgb": bundle["hgb"], "et": bundle["et"]},
                holdout_cal_rows,
                dw,
            )
            cal_dates = [row[0] for row in holdout_cal_rows]
            cal_regimes = [regimes_by_date.get(row[0], "unknown") for row in holdout_cal_rows]
            cal_breadth = [breadth_states.get(row[0], "unknown") for row in holdout_cal_rows]
            regime_counts = {reg: cal_regimes.count(reg) for reg in sorted(set(cal_regimes))}
            calibrator = select_calibrator(
                p_cal.tolist(),
                [row[3] for row in holdout_cal_rows],
                dates=cal_dates,
                regimes=cal_regimes,
                state_variants={"breadth": cal_breadth},
                label_end_dates=[row[1] for row in holdout_cal_rows],
            )
        except Exception:
            calibrator = identity_calibration("calibration_failed")
    bundle["regime_counts"] = regime_counts
    bundle["calibrator"] = calibrator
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

    p_up_raw_arr = np.full(len(items), 0.5)
    p_up = np.full(len(items), 0.5)
    p_lr_arr = np.full(len(items), 0.5)
    p_hgb_arr = np.full(len(items), 0.5)
    p_et_arr = np.full(len(items), 0.5)
    exp_ret = np.zeros(len(items))

    regime = str((bundle.get("market_regimes") or {}).get(as_of, "unknown"))
    breadth_label = str((bundle.get("market_breadth") or {}).get(as_of, "unknown"))
    breadth_value = (bundle.get("market_breadth_values") or {}).get(as_of)
    cal_state = {"trend": regime, "breadth": breadth_label}
    if "lr" in bundle:
        from .auto_optimizer import get_active_direction_weights

        dw = get_active_direction_weights("real")
        p_lr_arr = bundle["lr"].predict_proba(Xs)[:, 1]
        p_hgb_arr = bundle["hgb"].predict_proba(X)[:, 1]
        p_et_arr = bundle["et"].predict_proba(X)[:, 1]
        p_up_raw_arr = dw["lr"] * p_lr_arr + dw["hgb"] * p_hgb_arr + dw["et"] * p_et_arr
        calibrator = bundle.get("calibrator") or {}
        if calibrator.get("method") in {"platt", "isotonic"}:
            from .probability_calibration import apply_calibration

            p_up = np.asarray(
                [apply_calibration(float(x), calibrator, regime=cal_state) for x in p_up_raw_arr],
                dtype=float,
            )
        else:
            p_up = p_up_raw_arr
    if "ridge" in bundle:
        exp_ret = bundle["ridge"].predict(Xs)

    _cal = bundle.get("calibrator") or {}
    cal_method = str(_cal.get("method") or "none")
    if cal_method in {"platt", "isotonic"} and _cal.get("stratified"):
        state_key = str(_cal.get("state_key") or "trend")
        cal_method = f"{cal_method}_{'breadth' if state_key == 'breadth' else 'regime'}"
    out: dict[str, dict[str, Any]] = {}
    vol_map = panel["vol_by_date_item"].get(as_of) or {}
    for i, iid in enumerate(items):
        p_raw = float(p_up_raw_arr[i])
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
            p_raw = p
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
            "p_up_raw": round(p_raw, 4),
            "calibration_method": cal_method,
            "regime": regime,
            "breadth_regime": breadth_label,
            "breadth": round(float(breadth_value), 4) if breadth_value is not None else None,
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
    n_trials: int = 1,
) -> dict[str, Any]:
    initial = cfg.initial_capital
    if not equity_curve:
        return {"initial_capital": initial, "final_equity": initial, "net_pnl": 0.0, "total_return": 0.0}

    final_eq = float(equity_curve[-1]["equity"])
    bench_final = float(equity_curve[-1]["benchmark_equity"])
    external_flows = sum(float(p.get("flow", 0.0) or 0.0) for p in equity_curve)
    net_pnl = final_eq - initial - external_flows
    unrealized_pnl = sum(float(p["unrealized_pnl"]) for p in open_positions)
    avg_exposure = mean(float(p.get("exposure", 0.0)) for p in equity_curve)

    # 时间加权收益率（TWR）：剔除入金/出金对收益的分母影响；无资金流时与旧口径完全一致。
    twr_index = 1.0
    bench_index = 1.0
    twr_series: list[float] = []
    daily_rets: list[float] = []
    prev_eq = initial
    prev_bench = initial
    for i, p in enumerate(equity_curve):
        eq = float(p["equity"])
        bench_eq = float(p.get("benchmark_equity", initial))
        flow = float(p.get("flow", 0.0) or 0.0)
        if i == 0 and abs(flow) < 1e-9 and abs(eq - prev_eq) < 1e-6:
            twr_series.append(1.0)
            prev_bench = bench_eq
            continue
        if prev_eq > 0:
            r = (eq - flow) / prev_eq - 1.0
            daily_rets.append(r)
            twr_index *= 1.0 + r
        if prev_bench > 0:
            bench_index *= 1.0 + ((bench_eq - flow) / prev_bench - 1.0)
        twr_series.append(twr_index)
        prev_eq = eq
        prev_bench = bench_eq

    if abs(external_flows) > 1e-9:
        total_ret = twr_index - 1.0
        bench_ret = bench_index - 1.0
        peak_twr = 0.0
        max_dd = 0.0
        for idx in twr_series:
            peak_twr = max(peak_twr, idx)
            if peak_twr > 0:
                max_dd = max(max_dd, (peak_twr - idx) / peak_twr)
    else:
        total_ret = net_pnl / initial if initial > 0 else 0.0
        bench_ret = (bench_final - initial) / initial if initial > 0 else 0.0
        max_dd = max(float(p.get("drawdown", 0.0)) for p in equity_curve)

    days = max(1, len(equity_curve) - 1)
    growth_base = 1.0 + total_ret
    cagr = growth_base ** (365.0 / days) - 1.0 if initial > 0 and growth_base > 0 else -1.0

    # 统计稳健性：PSR / DSR / 移动块自助法 95% 置信区间 / 最小 Track Record 长度
    from .backtest_stats import sharpe_significance_summary

    sig_stats = sharpe_significance_summary(daily_rets, n_trials=max(1, int(n_trials)))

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
        "net_external_flows": round(external_flows, 2),
        "capital_contributed": round(initial + external_flows, 2),
        "total_return": round(total_ret, 4),
        "twr_index": round(twr_series[-1] if twr_series else 1.0, 6),
        "benchmark_equity": round(bench_final, 2),
        "benchmark_return": round(bench_ret, 4),
        "excess_return": round(total_ret - bench_ret, 4),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 3),
        "sharpe_psr": sig_stats.get("sharpe_psr"),
        "sharpe_dsr": sig_stats.get("sharpe_dsr"),
        "dsr_trials": sig_stats.get("dsr_trials"),
        "sharpe_ci_low": sig_stats.get("sharpe_ci_low"),
        "sharpe_ci_high": sig_stats.get("sharpe_ci_high"),
        "min_track_record_days": sig_stats.get("min_track_record_days"),
        "return_skew": sig_stats.get("return_skew"),
        "return_kurtosis": sig_stats.get("return_kurtosis"),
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
    external_flows = sum(float(pt.get("flow", 0.0) or 0.0) for pt in equity_curve)
    capital_base = initial + external_flows  # 含外部净入金的投入本金；无资金流时等于 initial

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
    cash_out_pnl = cash_out_eq - capital_base
    cash_out_ret = cash_out_pnl / capital_base if capital_base > 0 else 0.0
    bench_out_ret = (bench_out_eq - capital_base) / capital_base if capital_base > 0 else 0.0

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
            "all_in_fee_drag_pct": round(all_in_fees / capital_base, 4) if capital_base > 0 else 0.0,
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

    plat_compare = _compute_platform_comparison(capital_base, cash, closed_trades, open_positions, trading_cm)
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
    n_trials: int = 1,
) -> dict[str, Any]:
    cfg = cfg.normalized()
    cm, full_cm, withdraw_rate = _resolve_cost_models(cfg)
    stress_cm = _stress_cost_model(cfg, cm) if cfg.cost_stress_check else None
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

        # 1) 在下一根 bar 的真实收盘价执行昨日挂出的调仓指令（execution 滞后一根 bar，避免同 bar 成交）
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
                            exec_price_basis="next_bar_close",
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
                            exec_price_basis="next_bar_close",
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

            # 筛选高置信买入候选（不在当前持仓中）：先过置信阈值，再过成本硬门槛
            held_items = {lot["item_id"] for lot in open_lots if lot["lot_id"] not in queued_sell_ids}
            slots_free = max(0, cfg.max_positions - len(held_items))
            investable_cash = max(0.0, cash - equity * cfg.cash_reserve)
            threshold_candidates = [
                (iid, sc)
                for iid, sc in scores.items()
                if iid not in held_items
                and float(sc["edge"]) >= cfg.buy_threshold
                and item_matches_focus(iid, float(close_map.get(iid, 0.0)), cfg.focus)
            ]
            candidates = [
                (iid, sc)
                for iid, sc in threshold_candidates
                if cm.net_return(float(sc["exp_ret"]), cfg.horizon) > 0
                and (stress_cm is None or stress_cm.net_return(float(sc["exp_ret"]), cfg.horizon) > 0)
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

            held_category_values = _held_category_values(open_lots, close_map, skip_lot_ids=queued_sell_ids)
            held_corr_items = [
                str(lot["item_id"]) for lot in open_lots if lot["lot_id"] not in queued_sell_ids
            ]
            corr_ids = [iid for iid, _ in candidates] + held_corr_items
            corr_returns = (
                returns_map_for_items(grouped, corr_ids, as_of=d)
                if cfg.max_pair_correlation < 1.0 and corr_ids
                else {}
            )
            risk_scale = drawdown_throttle(dd, cfg.max_drawdown_limit, start_ratio=cfg.dd_throttle_start)
            planned_buys = _plan_diversified_buys(
                candidates,
                close_map,
                held_tier_counts,
                cfg,
                cm,
                equity,
                investable_cash,
                slots_free,
                stress_cm=stress_cm,
                risk_scale=risk_scale,
                held_category_values=held_category_values,
                corr_returns=corr_returns,
                held_corr_items=held_corr_items,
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
                                "risk_scale": round(risk_scale, 3),
                                "dd_throttle_start": cfg.dd_throttle_start,
                                "max_category_weight": cfg.max_category_weight,
                            },
                            "features": sc.get("features") or [],
                        }
                    )
                note = f"模型筛出 {len(candidates)} 个高置信信号，计划分配 {len(pending_buys)} 笔买入（覆盖 {len(tiers_hit)} 个价位档）"
            elif not candidates:
                if threshold_candidates:
                    note = (
                        f"{len(threshold_candidates)} 个标的达到置信阈值（≥{cfg.buy_threshold*100:.0f}%），"
                        "但扣成本（含保守价差+滑点口径）后预期净收益不为正，保持观望"
                    )
                else:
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
        n_trials=n_trials,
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
    n_trials: int = 1,
) -> dict[str, Any]:
    """在真实 SteamDT 数据上执行因果 AI 历史回测演练（仅研究参考，默认不写入实盘交易档案）。

    ``n_trials``：为得到当前策略配置大致尝试过的参数/模型组合数，用于 Deflated Sharpe
    的多重检验惩罚；只做单次回测时保持默认 1（此时 DSR 退化为 PSR）。
    """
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
        n_trials=n_trials,
    )
    result.pop("_raw_state", None)
    return result


# ===========================================================================
# Persistent Autonomous Account (持续托管账户)
# ===========================================================================

HOURLY_DECISION_ARCHIVE_FILE = DATA_DIR / "ai_hourly_decisions.jsonl"
DECISION_LOG_KEEP_COUNT = 168  # 保留最近 7 天 × 24 小时滚动记录；全量归档至 ai_hourly_decisions.jsonl


def _current_hour_slot(now_dt: datetime | None = None) -> str:
    dt = now_dt or datetime.now()
    return dt.strftime("%Y-%m-%d %H:00")


def _append_hourly_decision_archive(entry: dict[str, Any], path: Path = HOURLY_DECISION_ARCHIVE_FILE) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:
        pass


def _new_empty_account(cfg: AutopilotConfig, today: date | None = None) -> dict[str, Any]:
    cfg = cfg.normalized()
    d = today or date.today()
    return {
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "mode": "live_autopilot",
        "started_at_date": d.isoformat(),
        "last_step_date": None,
        "last_hourly_decision_slot": None,
        "last_hourly_decision_at": None,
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
        "pending_buys": [],
        "pending_sells": [],
        "daily_flows": {},
        "closed_trades": [],
        "equity_curve": [
            {
                "date": d.isoformat(),
                "equity": round(cfg.initial_capital, 2),
                "cash": round(cfg.initial_capital, 2),
                "market_value": 0.0,
                "benchmark_equity": round(cfg.initial_capital, 2),
                "drawdown": 0.0,
                "twr_drawdown": 0.0,
                "twr_index": 1.0,
                "flow": 0.0,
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
            data.setdefault("pending_buys", [])
            data.setdefault("pending_sells", [])
            data.setdefault("daily_flows", {})
            return data
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    acc = _new_empty_account(AutopilotConfig())
    save_autopilot_account(acc, path)
    return acc


def update_autopilot_config(
    overrides: dict[str, Any],
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """原地更新已有持续托管账户的策略配置（保留现金、持仓、成交历史与 T+7 锁定，绝不篡改 initial_capital）。"""
    acc = load_autopilot_account(path)
    cur = dict(acc.get("config") or {})
    allowed_keys = {
        "platform", "cost_mode", "fee_rate", "withdraw_fee_rate", "engine", "focus",
        "horizon", "lookback_days", "rebalance_every", "refit_every", "max_positions",
        "max_single_weight", "cash_reserve", "buy_threshold", "stop_loss", "take_profit",
        "max_hold_days", "max_drawdown_limit", "sizing_mode", "diversify_tiers",
        "cost_stress_check", "max_category_weight", "max_pair_correlation",
        "dd_throttle_start", "capacity_check", "max_liquidity_participation",
    }
    for k, v in (overrides or {}).items():
        if k in allowed_keys and v is not None:
            cur[k] = v
    cur["initial_capital"] = float((acc.get("config") or {}).get("initial_capital", 100_000.0))
    acc["config"] = asdict(AutopilotConfig(**cur).normalized())
    save_autopilot_account(acc, path)
    return build_autopilot_snapshot(acc, grouped=grouped)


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
        "pending_buys": list(account.get("pending_buys") or []),
        "pending_sells": [
            {
                **order,
                "mark_price": round(
                    float(close_map.get(order.get("item_id"), order.get("ref_price", 0.0)) or 0.0), 2
                ),
            }
            for order in (account.get("pending_sells") or [])
        ],
        "trades": list(reversed(closed[-200:])),
        "decision_log": list(reversed(account.get("decision_log", [])[-DECISION_LOG_KEEP_COUNT:])),
        "last_hourly_decision_slot": account.get("last_hourly_decision_slot"),
        "last_hourly_decision_at": account.get("last_hourly_decision_at"),
        "auto_step": {
            "enabled": bool((account.get("auto_step") or {}).get("enabled", True) is not False),
            "last_bar": (account.get("auto_step") or {}).get("last_bar"),
            "last_run_at": (account.get("auto_step") or {}).get("last_run_at"),
            "last_run_date": (account.get("auto_step") or {}).get("last_run_date"),
        },
        "updated_at": account.get("updated_at"),
    }


def _daily_flows(account: dict[str, Any]) -> dict[str, float]:
    flows = account.get("daily_flows")
    if not isinstance(flows, dict):
        flows = {}
        account["daily_flows"] = flows
    return flows


def _adjust_bench_for_flow(
    account: dict[str, Any],
    amount: float,
    close_map: dict[str, float],
    cm: CostModel,
) -> None:
    """让等权基准同步跟随外部资金流：入金按当前价增持，出金等比例减持。"""
    shares = account.get("bench_shares") or {}
    if not shares or abs(amount) < 1e-9:
        return
    start_closes = account.get("start_closes") or {}
    if amount > 0:
        names = [iid for iid in shares if float(close_map.get(iid, 0.0) or 0.0) > 0]
        if not names:
            names = list(shares)
        if not names:
            return
        alloc = amount / len(names)
        for iid in names:
            px = float(close_map.get(iid, start_closes.get(iid, 0.0)) or 0.0)
            if px <= 0:
                continue
            shares[iid] = float(shares.get(iid, 0.0)) + alloc / (px * cm.buy_cost_multiplier)
    else:
        bench_val = sum(
            float(sh) * float(close_map.get(iid, start_closes.get(iid, 0.0)) or 0.0)
            for iid, sh in shares.items()
        )
        if bench_val <= 0:
            return
        factor = max(0.0, 1.0 + float(amount) / bench_val)
        for iid in list(shares):
            shares[iid] = float(shares[iid]) * factor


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
    equity_dd = (peak - equity) / peak if peak > 0 else 0.0
    exposure = mv / equity if equity > 0 else 0.0

    bench_shares = account.get("bench_shares") or {}
    start_closes = account.get("start_closes") or {}
    bench_eq = sum(
        float(sh) * float(close_map.get(iid, start_closes.get(iid, 0.0)))
        for iid, sh in bench_shares.items()
    )
    flows = _daily_flows(account)
    has_flows = any(abs(float(v)) > 1e-9 for v in flows.values())
    initial_cap = float(account["config"]["initial_capital"])
    if bench_eq <= 0:
        bench_eq = max(0.0, initial_cap + sum(float(v) for v in flows.values()))

    date_iso = as_of.isoformat()
    flow_today = float(flows.get(date_iso, 0.0) or 0.0)
    curve = account.setdefault("equity_curve", [])
    prev_pt = None
    for p in reversed(curve):
        if p.get("date") != date_iso:
            prev_pt = p
            break
    prev_eq = float(prev_pt["equity"]) if prev_pt else initial_cap
    prev_twr = float(prev_pt.get("twr_index", 1.0)) if prev_pt else 1.0
    twr_index = prev_twr
    if prev_eq > 0:
        r = (equity - flow_today) / prev_eq - 1.0
        if not (prev_pt is None and abs(flow_today) < 1e-9 and abs(equity - prev_eq) < 1e-6):
            twr_index = prev_twr * (1.0 + r)
    prior_twr = [float(q.get("twr_index", 1.0)) for q in curve if q.get("date") != date_iso]
    peak_twr = max(prior_twr + [twr_index]) if prior_twr else 1.0
    twr_dd = (peak_twr - twr_index) / peak_twr if peak_twr > 0 else 0.0
    dd = twr_dd if has_flows else equity_dd

    pt = {
        "date": date_iso,
        "equity": round(equity, 2),
        "cash": round(cash, 2),
        "market_value": round(mv, 2),
        "benchmark_equity": round(bench_eq, 2),
        "drawdown": round(dd, 4),
        "twr_index": round(twr_index, 6),
        "twr_drawdown": round(twr_dd, 4),
        "flow": round(flow_today, 2),
        "exposure": round(exposure, 4),
        "open_count": len(account.get("open_lots", [])),
    }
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
    """按最新真实市场价格盯市重估托管账户（触发风控信号时只挂卖单，次日成交）。

    严格规则：
      - 成交日一律取真实系统日期 ``today``，绝不使用数据里的历史日期回填；
      - 估值/成交价只取最新交易日的真实市场收盘价（``close_map``）；
      - 卖出信号在 t 日收盘生成，必须等出现更新的一根真实日线（``as_of > signal_date``）
        才按该日收盘价成交；信号日当天绝不成交，避免与买入侧不对称的同 bar 偏差；
      - T+7 冷却期未满的批次即使触发止盈止损也绝不挂卖/卖出。
    """
    account = load_autopilot_account(path)
    is_real_data = grouped is None
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    today = date.today()
    as_of, close_map = _latest_real_closes(grouped)
    cfg = AutopilotConfig(**account["config"]).normalized()
    cm, _, withdraw_rate = _resolve_cost_models(cfg)
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(cm.trade_lock_days))

    sells_today: list[str] = []
    queued_sells: list[str] = []
    journal_entries: list[dict[str, Any]] = []

    equity, dd, exposure = _update_equity_point(account, today, close_map)
    if not account.get("kill_switch_triggered") and dd >= cfg.max_drawdown_limit:
        account["kill_switch_triggered"] = True
        account["kill_switch_reason"] = f"回撤 {dd*100:.2f}% 触及熔断线 {cfg.max_drawdown_limit*100:.0f}%"

    # 1) 执行此前交易日挂出的卖单（等出现更新的一根真实日线才成交）
    if execute_exits:
        sells_today.extend(
            _execute_pending_sells_live(
                account,
                cfg=cfg,
                cm=cm,
                close_map=close_map,
                as_of=as_of,
                today=today,
                lock_days=lock_days,
                is_real_data=is_real_data,
                grouped=grouped,
                journal_entries=journal_entries,
            )
        )

    # 2) 盯市触发新的风控出场信号：只挂单，不按信号当日收盘价立即成交
    if execute_exits:
        pending_lot_ids = {str(o.get("lot_id")) for o in (account.get("pending_sells") or [])}
        for lot in account.get("open_lots", []):
            lid = str(lot.get("lot_id") or "")
            if lid in pending_lot_ids:
                continue
            px = float(close_map.get(lot["item_id"], lot.get("last_price", lot["entry_raw_price"])))
            ret = (px * cm.sell_keep_ratio * float(lot["qty"]) - float(lot["cost_basis"])) / max(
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
            if not reason:
                continue
            if today >= _parse_date(lot["unlock_date"]) and hold >= lock_days:
                if _queue_sell_order(account, lot, reason=reason, as_of=as_of, ref_price=px, est_net_return=ret):
                    queued_sells.append(f"{lot['item_id']}({reason} 待下一交易日成交)")
            else:
                account["t7_lock_blocks"] = int(account.get("t7_lock_blocks", 0)) + 1

    if account.get("kill_switch_triggered"):
        account["pending_buys"] = []

    if sells_today:
        equity, dd, exposure = _update_equity_point(account, today, close_map)

    if sells_today or queued_sells:
        if sells_today and queued_sells:
            note = "盯市风控：执行此前挂出的卖单，并挂出新的卖单等待下一交易日收盘成交"
        elif sells_today:
            note = "盯市风控：执行此前挂出的卖单（信号日→次日收盘成交）"
        else:
            note = "盯市风控：已挂出卖单，等待下一交易日收盘成交"
        account.setdefault("decision_log", []).append(
            {
                "date": today.isoformat(),
                "quote_date": as_of.isoformat(),
                "equity": round(equity, 2),
                "cash": round(float(account["cash"]), 2),
                "exposure": round(exposure, 4),
                "buys": [],
                "sells": sells_today,
                "queued_sells": queued_sells,
                "pending_sell_count": len(account.get("pending_sells") or []),
                "top_signals": [],
                "note": note,
            }
        )

    if is_real_data and journal_entries:
        append_journal_entries(journal_entries)

    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account, grouped=grouped)


def _queue_sell_order(
    account: dict[str, Any],
    lot: dict[str, Any],
    *,
    reason: str,
    as_of: date,
    ref_price: float,
    est_net_return: float | None = None,
) -> bool:
    """为单个持仓批次挂出待成交卖单；同一批次不重复挂单。"""
    pending = account.setdefault("pending_sells", [])
    lid = str(lot.get("lot_id") or "")
    if any(str(o.get("lot_id")) == lid for o in pending):
        return False
    pending.append(
        {
            "order_id": uuid.uuid4().hex[:8],
            "action": "SELL",
            "lot_id": lid,
            "item_id": lot["item_id"],
            "signal_date": as_of.isoformat(),
            "created_at": _now_iso(),
            "reason": reason,
            "ref_price": round(float(ref_price), 2),
            "qty": int(lot.get("qty", 0)),
            "entry_date": lot.get("entry_date"),
            "unlock_date": lot.get("unlock_date"),
            "est_net_return": round(float(est_net_return), 4) if est_net_return is not None else None,
        }
    )
    return True


def _execute_pending_sells_live(
    account: dict[str, Any],
    *,
    cfg: AutopilotConfig,
    cm: CostModel,
    close_map: dict[str, float],
    as_of: date,
    today: date,
    lock_days: int,
    is_real_data: bool,
    grouped: dict[str, list[MarketRecord]],
    journal_entries: list[dict[str, Any]],
) -> list[str]:
    """执行此前交易日挂出的卖单：仅当 ``as_of > signal_date`` 时按新 bar 收盘价成交。"""
    pending = list(account.get("pending_sells") or [])
    if not pending:
        return []
    as_of_iso = as_of.isoformat()
    lots_by_id = {str(l.get("lot_id")): l for l in account.get("open_lots", [])}
    executed: list[str] = []
    keep: list[dict[str, Any]] = []
    removed_ids: set[str] = set()
    for order in pending:
        sig_date = str(order.get("signal_date") or "")
        if not sig_date or sig_date >= as_of_iso:
            keep.append(order)
            continue
        lid = str(order.get("lot_id") or "")
        lot = lots_by_id.get(lid)
        if lot is None:
            continue  # 批次已不存在（手工处理或重置），挂单作废
        iid = str(lot["item_id"])
        px = float(close_map.get(iid, 0.0) or 0.0)
        if px <= 0:
            keep.append(order)
            continue
        if today < _parse_date(lot["unlock_date"]) or (today - _parse_date(lot["entry_date"])).days < lock_days:
            keep.append(order)
            continue
        reason = str(order.get("reason") or "SELL")
        net_proc, s_fee, trade = _execute_sell_lot(lot, today, px, cm, reason)
        trade["signal_date"] = sig_date
        trade["exec_price_basis"] = "next_bar_close"
        account["cash"] = round(float(account["cash"]) + net_proc, 2)
        account["total_fees_paid"] = round(float(account["total_fees_paid"]) + s_fee, 2)
        account["total_traded_notional"] = round(float(account["total_traded_notional"]) + net_proc, 2)
        account["realized_pnl"] = round(float(account["realized_pnl"]) + float(trade["net_pnl"]), 2)
        account["sell_count"] = int(account.get("sell_count", 0)) + 1
        account.setdefault("closed_trades", []).append(trade)
        removed_ids.add(lid)
        executed.append(
            f"{iid}({reason} {trade['net_return']*100:+.1f}% [信号{sig_date}→成交{as_of_iso}])"
        )
        if is_real_data:
            rec_last = grouped.get(iid, [None])[-1]
            journal_entries.append(
                _make_sell_journal_entry(
                    account_mode="live_autopilot",
                    cfg=cfg,
                    trading_cm=cm,
                    lot=lot,
                    trade=trade,
                    exec_date=today.isoformat(),
                    exec_price_basis="next_bar_close",
                    rec=rec_last,
                )
            )
    if removed_ids:
        account["open_lots"] = [
            l for l in account.get("open_lots", []) if str(l.get("lot_id")) not in removed_ids
        ]
    account["pending_sells"] = keep
    return executed


def _execute_pending_buys_live(
    account: dict[str, Any],
    *,
    cfg: AutopilotConfig,
    cm: CostModel,
    full_cm: CostModel,
    close_map: dict[str, float],
    as_of: date,
    today: date,
    lock_days: int,
    is_real_data: bool,
    grouped: dict[str, list[MarketRecord]],
    journal_entries: list[dict[str, Any]],
) -> list[str]:
    """执行此前交易日挂出的买单：只在出现更新一根真实 bar 后按该 bar 收盘价成交。

    修复旧版 ``step_autopilot_live`` 用「生成信号当天收盘价」立即成交的同 bar 偏差：
    信号日 t 的挂单必须等到 ``as_of > signal_date``（下一根真实日线）才可成交，
    成交日仍记为真实系统日 ``today``，并在成交流水中保留 signal_date。
    """
    pending = list(account.get("pending_buys") or [])
    if not pending:
        return []
    executed: list[str] = []
    keep: list[dict[str, Any]] = []
    as_of_iso = as_of.isoformat()
    for order in pending:
        sig_date = str(order.get("signal_date") or "")
        if not sig_date or sig_date >= as_of_iso:
            keep.append(order)
            continue
        iid = str(order.get("item_id") or "")
        raw_px = float(close_map.get(iid, 0.0))
        if raw_px <= 0:
            keep.append(order)
            continue
        exec_px = raw_px * cm.buy_cost_multiplier
        budget = min(float(order.get("budget", 0.0)), float(account.get("cash", 0.0)))
        qty = math.floor(budget / exec_px) if exec_px > 0 else 0
        if qty < 1 or qty * exec_px < cfg.min_order_notional:
            # 价格变化导致不足 1 件或低于最小下单额：挂单作废，不追高
            continue
        cost_basis = qty * exec_px
        b_fee = qty * (exec_px - raw_px)
        account["cash"] = round(float(account["cash"]) - cost_basis, 2)
        account["total_fees_paid"] = round(float(account.get("total_fees_paid", 0.0)) + b_fee, 2)
        account["total_traded_notional"] = round(float(account.get("total_traded_notional", 0.0)) + cost_basis, 2)
        account["buy_count"] = int(account.get("buy_count", 0)) + 1
        unlock = today + timedelta(days=lock_days)
        new_lot = {
            "lot_id": uuid.uuid4().hex[:8],
            "item_id": iid,
            "signal_date": sig_date,
            "quote_date": as_of_iso,
            "entry_date": today.isoformat(),
            "unlock_date": unlock.isoformat(),
            "exec_price_basis": "next_bar_close",
            "price_source": "steamdt_real_kline_next_close",
            "buy_platform": order.get("buy_platform") or str(cfg.platform).upper(),
            "best_sell_platform": order.get("best_sell_platform"),
            "qty": qty,
            "entry_raw_price": round(raw_px, 2),
            "entry_exec_price": round(exec_px, 2),
            "cost_basis": round(cost_basis, 2),
            "entry_fees": round(b_fee, 2),
            "last_price": round(raw_px, 2),
            "entry_prob": order.get("p_up"),
            "price_tier": order.get("price_tier"),
            "price_tier_label": order.get("price_tier_label"),
            "entry_reason": order.get("reason", ""),
            "entry_analysis": order.get("analysis") or {},
            "entry_features": order.get("features") or [],
        }
        account.setdefault("open_lots", []).append(new_lot)
        executed.append(f"{iid}×{qty}@{raw_px:.0f} [信号{sig_date}→成交{as_of_iso}]")
        if is_real_data:
            rec_last = grouped.get(iid, [None])[-1]
            journal_entries.append(
                _make_buy_journal_entry(
                    account_mode="live_autopilot",
                    cfg=cfg,
                    trading_cm=cm,
                    full_cm=full_cm,
                    lot=new_lot,
                    signal_date=sig_date,
                    exec_date=today.isoformat(),
                    exec_price_basis="next_bar_close",
                    rec=rec_last,
                    analysis=order.get("analysis") or {},
                    features=order.get("features") or [],
                )
            )
    account["pending_buys"] = keep
    return executed


def step_autopilot_live(
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
    monitor_path: Path | None = None,
    experiment_path: Path | None = None,
    calibration_state_path: Path | None = None,
    force_replan: bool = False,
    trigger_source: str = "manual",
    execution_mode: str | None = None,
) -> dict[str, Any]:
    """用最新真实行情重训/打分并执行一轮 AI 自动买卖调仓。

    双模式严格隔离：
      - **实时托管默认 ``execution_mode="live_instant"``**（当 ``grouped is None`` 或显式指定）：
        信号仅使用**已走完的昨日及更早日线（``r.date < as_of``）**，彻底不含今日未收盘价格；
        决策产生后**立刻按当下最新真实市价（``close_map``）成交**，``signal_date < entry_date``，
        且自成交日起严格锁定 **T+7**（7 天内严禁卖出）。
      - **历史回测 / ``execution_mode="next_bar_close"``**：
        保留原有次日收盘价（``next_bar_close``）撮合规则，防止历史回测同 bar 偏差。

    v1.23.0：每次 step 会把全横截面打分写入实时方向预测台账（``direction_predictions.jsonl``），
    并记录一次模型拟合实验（``model_experiments.jsonl``），供在线校准监控与冠军-挑战者对比。
    v1.24.0：真实行情下校准器候选会与 ``calibration_state.json`` 里持久化的线上冠军在同一
    OOF holdout 上比较，仅当显著更优才晋级（见 ``calibration_registry``）。
    """
    account = load_autopilot_account(path)
    is_real_data = grouped is None
    if grouped is None:
        grouped, _ = load_real_kline_dataset()
    effective_mode = execution_mode or ("live_instant" if is_real_data else "next_bar_close")
    is_instant = effective_mode == "live_instant"

    today = date.today()
    data_as_of, close_map = _latest_real_closes(grouped)
    as_of = min(data_as_of, today)
    cfg = AutopilotConfig(**account["config"]).normalized()
    cm, full_cm, withdraw_rate = _resolve_cost_models(cfg)
    stress_cm = _stress_cost_model(cfg, cm) if cfg.cost_stress_check else None
    lock_days = max(DEFAULT_TRADE_LOCK_DAYS, int(cm.trade_lock_days))

    # 实时即时成交模式下：信号严格基于已完成的前一日及更早日线（r.date < as_of），绝不偷看今日未收盘价
    signal_grouped = grouped
    signal_as_of = as_of
    if is_instant:
        prior_grouped = {
            iid: [r for r in recs if r.date < as_of]
            for iid, recs in grouped.items()
        }
        prior_grouped = {iid: recs for iid, recs in prior_grouped.items() if len(recs) >= 30}
        if len(prior_grouped) >= max(5, min(20, len(grouped) // 2)):
            signal_grouped = prior_grouped
            signal_as_of = max(recs[-1].date for recs in prior_grouped.values())

    panel = _prepare_panel_data(signal_grouped)
    cstate = calibration_state_path
    if cstate is None and is_real_data:
        from .calibration_registry import DEFAULT_CALIBRATION_STATE

        cstate = DEFAULT_CALIBRATION_STATE
    bundle = _fit_engines_as_of(panel, signal_as_of, cfg.horizon, cfg.engine, calibration_state_path=cstate)
    scores = _score_universe(bundle, panel, signal_as_of)

    # 在线校准监控：记录全横截面概率与市场状态（仅真实行情或显式指定台账路径）
    if scores and (is_real_data or monitor_path is not None):
        try:
            from . import model_monitor as _mm
            from .probability_calibration import calibration_summary

            mpath = monitor_path or _mm.DEFAULT_DIRECTION_LEDGER
            _mm.record_direction_predictions(
                [
                    {
                        "item_id": iid,
                        "p_up": sc.get("p_up"),
                        "p_up_raw": sc.get("p_up_raw"),
                        "p_lr": sc.get("p_lr"),
                        "p_hgb": sc.get("p_hgb"),
                        "p_et": sc.get("p_et"),
                        "edge": sc.get("edge"),
                        "exp_ret": sc.get("exp_ret"),
                        "calibration_method": sc.get("calibration_method"),
                        "regime": sc.get("regime"),
                        "breadth_regime": sc.get("breadth_regime"),
                        "anchor_price": float(close_map.get(iid, 0.0)),
                    }
                    for iid, sc in scores.items()
                ],
                as_of_date=as_of.isoformat(),
                horizon=cfg.horizon,
                engine=cfg.engine,
                path=mpath,
            )
            if bundle is not None:
                epath = experiment_path or _mm.DEFAULT_EXPERIMENT_LOG
                cal_meta = calibration_summary(bundle.get("calibrator"))
                _mm.record_experiment(
                    "fit",
                    {
                        "as_of": as_of.isoformat(),
                        "engine": cfg.engine,
                        "horizon": cfg.horizon,
                        "regime": str((bundle.get("market_regimes") or {}).get(as_of, "unknown")),
                        "breadth_regime": str((bundle.get("market_breadth") or {}).get(as_of, "unknown")),
                        "train_samples": bundle.get("train_samples"),
                        "total_samples": bundle.get("total_samples"),
                        "calibration_samples": bundle.get("calibration_samples"),
                        "calibration_source": bundle.get("calibration_source"),
                        "oof_folds": bundle.get("oof_folds"),
                        "calibration": cal_meta,
                        "calibration_version": bundle.get("calibration_version"),
                        "calibration_decision": bundle.get("calibration_decision"),
                        "calibration_holdout": bundle.get("calibration_holdout"),
                        "scored_items": len(scores),
                        "top_edge": max((float(s.get("edge") or 0.0) for s in scores.values()), default=None),
                        "top_p_up": max((float(s.get("p_up") or 0.0) for s in scores.values()), default=None),
                    },
                    path=epath,
                    dedupe_key=f"{as_of.isoformat()}|{cfg.engine}|{cfg.horizon}",
                )
        except Exception:
            pass

    buys_today: list[str] = []
    sells_today: list[str] = []
    queued_sells: list[str] = []
    journal_entries: list[dict[str, Any]] = []

    # 0) 先按最新收盘盯市更新净值/回撤（熔断判定先于出场信号）
    equity, dd, exposure = _update_equity_point(account, today, close_map)
    if not account.get("kill_switch_triggered") and dd >= cfg.max_drawdown_limit:
        account["kill_switch_triggered"] = True
        account["kill_switch_reason"] = f"回撤 {dd*100:.2f}% 触及熔断线 {cfg.max_drawdown_limit*100:.0f}%"

    # 1) 执行此前交易日挂出的卖单（等出现更新的一根真实日线才按新 bar 收盘价成交）
    sells_today.extend(
        _execute_pending_sells_live(
            account,
            cfg=cfg,
            cm=cm,
            close_map=close_map,
            as_of=as_of,
            today=today,
            lock_days=lock_days,
            is_real_data=is_real_data,
            grouped=grouped,
            journal_entries=journal_entries,
        )
    )

    # 1a) 当前出场信号（SL/TP/MAX_HOLD/MODEL_SELL/KILL_SWITCH）：
    #     - live_instant：仅对已满 T+7 的批次按当下最新真实市价即时成交；
    #     - next_bar_close：挂卖单等待下一根日线成交。
    pending_lot_ids = {str(o.get("lot_id")) for o in (account.get("pending_sells") or [])}
    removed_instant_lot_ids: set[str] = set()
    for lot in list(account.get("open_lots", [])):
        lot_id = str(lot.get("lot_id") or "")
        if lot_id in pending_lot_ids:
            continue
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

        if not reason:
            continue
        if today >= _parse_date(lot["unlock_date"]) and hold >= lock_days:
            if is_instant:
                net_proc, s_fee, trade = _execute_sell_lot(lot, today, px, cm, reason)
                trade["signal_date"] = signal_as_of.isoformat()
                trade["exec_price_basis"] = "live_quote_from_prior_close_signal"
                account["cash"] = round(float(account["cash"]) + net_proc, 2)
                account["total_fees_paid"] = round(float(account["total_fees_paid"]) + s_fee, 2)
                account["total_traded_notional"] = round(float(account["total_traded_notional"]) + net_proc, 2)
                account["realized_pnl"] = round(float(account["realized_pnl"]) + float(trade["net_pnl"]), 2)
                account["sell_count"] = int(account.get("sell_count", 0)) + 1
                account.setdefault("closed_trades", []).append(trade)
                removed_instant_lot_ids.add(lot_id)
                sells_today.append(
                    f"{lot['item_id']}({reason} {trade['net_return']*100:+.1f}% [即时¥{px:.2f}])"
                )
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
                            exec_price_basis="live_quote_from_prior_close_signal",
                            rec=rec_last,
                        )
                    )
            else:
                if _queue_sell_order(account, lot, reason=reason, as_of=as_of, ref_price=px, est_net_return=ret):
                    queued_sells.append(f"{lot['item_id']}({reason} 待下一交易日成交)")
        else:
            account["t7_lock_blocks"] = int(account.get("t7_lock_blocks", 0)) + 1
    if removed_instant_lot_ids:
        account["open_lots"] = [
            l for l in account.get("open_lots", []) if str(l.get("lot_id")) not in removed_instant_lot_ids
        ]

    # 1b) 执行此前挂出的买单（live_instant 下清空历史遗留挂单并释放预算，统一走当下实时即时成交）
    if account.get("kill_switch_triggered"):
        account["pending_buys"] = []
    elif is_instant:
        # 旧版 next_bar_close 遗留的待买单：如果已到期先按实时价成交，未到期则释放交由下方实时信号重新即时建仓
        legacy_pending = list(account.get("pending_buys") or [])
        if legacy_pending:
            buys_today.extend(
                _execute_pending_buys_live(
                    account,
                    cfg=cfg,
                    cm=cm,
                    full_cm=full_cm,
                    close_map=close_map,
                    as_of=as_of,
                    today=today,
                    lock_days=lock_days,
                    is_real_data=is_real_data,
                    grouped=grouped,
                    journal_entries=journal_entries,
                )
            )
            # live_instant 下若仍有旧版 next_bar_close 遗留的未到期待买单，直接释放预算交由今日昨日日线信号即时成交
            if account.get("pending_buys"):
                account["pending_buys"] = []
                force_replan = True
    else:
        buys_today.extend(
            _execute_pending_buys_live(
                account,
                cfg=cfg,
                cm=cm,
                full_cm=full_cm,
                close_map=close_map,
                as_of=as_of,
                today=today,
                lock_days=lock_days,
                is_real_data=is_real_data,
                grouped=grouped,
                journal_entries=journal_entries,
            )
        )

    # 2) 生成下一交易日待成交买单（不再用当日收盘价立即成交）
    top_signals_note: list[str] = []
    note = ""
    already_stepped = (
        str(account.get("last_step_date") or "") == today.isoformat()
        and not force_replan
    )
    if account.get("kill_switch_triggered"):
        note = str(account.get("kill_switch_reason") or "已触发熔断，暂停新开仓")
    elif already_stepped:
        note = "今日已完成 AI 调仓，同一交易日内不重复开新仓"
    else:
        pending_sell_lot_ids = {str(o.get("lot_id")) for o in (account.get("pending_sells") or [])}
        held_items = {
            lot["item_id"]
            for lot in account["open_lots"]
            if str(lot.get("lot_id")) not in pending_sell_lot_ids
        }
        slots_free = max(0, cfg.max_positions - len(held_items))
        cash = float(account["cash"])
        pending_budget = sum(float(o.get("budget", 0.0)) for o in (account.get("pending_buys") or []))
        investable_cash = max(0.0, cash - equity * cfg.cash_reserve - pending_budget)
        threshold_candidates = [
            (iid, sc)
            for iid, sc in scores.items()
            if iid not in held_items
            and float(sc["edge"]) >= cfg.buy_threshold
            and close_map.get(iid, 0.0) > 0
            and item_matches_focus(iid, float(close_map.get(iid, 0.0)), cfg.focus)
        ]
        candidates = [
            (iid, sc)
            for iid, sc in threshold_candidates
            if cm.net_return(float(sc["exp_ret"]), cfg.horizon) > 0
            and (stress_cm is None or stress_cm.net_return(float(sc["exp_ret"]), cfg.horizon) > 0)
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
            if str(lot.get("lot_id")) in pending_sell_lot_ids:
                continue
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

        # 挂单深度容量：无论是否 auto_best 都用最新平台报价限仓，避免「买得进、T+7 卖不掉」
        capacity_map: dict[str, dict[str, Any]] = {}
        capacity_blocked: list[str] = []
        if cfg.capacity_check and candidates:
            try:
                from .capacity import capacity_blocks_item, capacity_map_for_items
                from .platform_compare import get_cached_platform_quotes

                cached_quotes = get_cached_platform_quotes()
                quotes_by_item: dict[str, list[dict[str, Any]]] = {
                    iid: list(cached_quotes.get(iid) or [])
                    for iid, _ in candidates
                    if cached_quotes.get(iid)
                }
                for iid, cmp in plat_cmp_map.items():
                    plats = cmp.get("platforms") or []
                    if plats:
                        quotes_by_item[iid] = [
                            {
                                "platform": p.get("platform"),
                                "sell_price": p.get("sell_price"),
                                "sell_count": p.get("sell_count"),
                                "bidding_price": p.get("bidding_price"),
                                "bidding_count": p.get("bidding_count"),
                            }
                            for p in plats
                        ]
                capacity_map = capacity_map_for_items(
                    quotes_by_item,
                    grouped=grouped,
                    price_hint_map=buy_close_map,
                    participation_rate=cfg.max_liquidity_participation,
                )
                for iid, _ in candidates:
                    cap = capacity_map.get(iid)
                    if not cap:
                        continue
                    blocked, _why = capacity_blocks_item(
                        cap,
                        exec_price=float(buy_close_map.get(iid, 0.0)) * cm.buy_cost_multiplier,
                        min_order_notional=cfg.min_order_notional,
                    )
                    if blocked:
                        capacity_blocked.append(iid)
            except Exception:
                capacity_map = {}
                capacity_blocked = []

        held_category_values = _held_category_values(
            account["open_lots"], buy_close_map, skip_lot_ids=pending_sell_lot_ids
        )
        held_corr_items = [
            str(lot["item_id"])
            for lot in account["open_lots"]
            if str(lot.get("lot_id")) not in pending_sell_lot_ids
        ]
        corr_ids = [iid for iid, _ in candidates] + held_corr_items
        corr_returns = (
            returns_map_for_items(grouped, corr_ids, as_of=as_of)
            if cfg.max_pair_correlation < 1.0 and corr_ids
            else {}
        )
        risk_scale = drawdown_throttle(dd, cfg.max_drawdown_limit, start_ratio=cfg.dd_throttle_start)
        plan_targets = _plan_diversified_buys(
            candidates,
            buy_close_map,
            held_tier_counts,
            cfg,
            cm,
            equity,
            investable_cash,
            slots_free,
            stress_cm=stress_cm,
            risk_scale=risk_scale,
            held_category_values=held_category_values,
            corr_returns=corr_returns,
            held_corr_items=held_corr_items,
            capacity_map=capacity_map,
        )
        if plan_targets:
            tiers_hit: set[str] = set()
            total_units = 0
            new_orders: list[dict[str, Any]] = []
            cash_before = float(account["cash"])
            for iid, sc, planned_target, p_tier, planned_qty in plan_targets:
                cmp = plat_cmp_map.get(iid)
                buy_plat_label = (cmp["best_buy"]["label"] if cmp else cfg.platform.upper())
                buy_plat_code = (cmp["best_buy"]["platform"] if cmp else cfg.platform.upper())
                sell_in_plat = (cmp["best_sell_in_platform"] if cmp else None)
                sell_out_plat = (cmp["best_sell_cash_out"] if cmp else None)
                raw_px = float(buy_close_map[iid])
                tiers_hit.add(p_tier)
                total_units += int(planned_qty)
                analysis = {
                    "p_up": sc["p_up"],
                    "p_up_raw": sc.get("p_up_raw"),
                    "calibration_method": sc.get("calibration_method"),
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
                    "target_budget": round(float(planned_target), 2),
                    "portfolio_weight_pct": round(float(planned_target) / max(equity, 1e-6), 4),
                    "cash_before": round(cash_before, 2),
                    "equity_before": round(equity, 2),
                    "open_positions_before": len(account["open_lots"]),
                    "pending_orders_before": len(account.get("pending_buys") or []),
                    "fee_rate": cm.fee_rate,
                    "withdraw_fee_rate": withdraw_rate,
                    "execution_timing": "live_quote_from_prior_close_signal" if is_instant else "next_bar_close",
                    "signal_as_of": signal_as_of.isoformat(),
                    "risk_scale": round(risk_scale, 3),
                    "dd_throttle_start": cfg.dd_throttle_start,
                    "max_liquidity_participation": cfg.max_liquidity_participation,
                    "capacity": {
                        k: (capacity_map.get(iid) or {}).get(k)
                        for k in (
                            "max_qty",
                            "entry_depth",
                            "exit_depth",
                            "bid_depth",
                            "liquidity_grade",
                            "quote_age_minutes",
                            "stale",
                        )
                    },
                }
                if is_instant:
                    # 实时即时成交：基于已走完昨日日线（signal_as_of < as_of）选品，立刻按当下真实市价成交，严格锁 T+7
                    exec_px = raw_px * cm.buy_cost_multiplier
                    avail_cash = float(account.get("cash", 0.0))
                    qty_fill = math.floor(min(float(planned_target), avail_cash) / exec_px) if exec_px > 0 else 0
                    if qty_fill < 1 or qty_fill * exec_px < cfg.min_order_notional:
                        continue
                    cost_basis = qty_fill * exec_px
                    b_fee = qty_fill * (exec_px - raw_px)
                    unlock = today + timedelta(days=lock_days)
                    reason_str = (
                        f"[{PRICE_TIER_LABELS.get(p_tier, p_tier)} · {buy_plat_label}买] "
                        f"P(UP)={float(sc['p_up'])*100:.1f}% · {sc['driver']}（信号{signal_as_of.isoformat()}→即时成交¥{raw_px:.2f}）"
                    )
                    new_lot = {
                        "lot_id": uuid.uuid4().hex[:8],
                        "item_id": iid,
                        "signal_date": signal_as_of.isoformat(),
                        "quote_date": as_of.isoformat(),
                        "entry_date": today.isoformat(),
                        "unlock_date": unlock.isoformat(),
                        "exec_price_basis": "live_quote_from_prior_close_signal",
                        "price_source": "steamdt_real_live_instant",
                        "buy_platform": buy_plat_code,
                        "best_sell_platform": sell_out_plat["platform"] if sell_out_plat else None,
                        "qty": qty_fill,
                        "entry_raw_price": round(raw_px, 2),
                        "entry_exec_price": round(exec_px, 2),
                        "cost_basis": round(cost_basis, 2),
                        "entry_fees": round(b_fee, 2),
                        "last_price": round(raw_px, 2),
                        "entry_prob": sc["p_up"],
                        "price_tier": p_tier,
                        "price_tier_label": PRICE_TIER_LABELS.get(p_tier, p_tier),
                        "entry_reason": reason_str,
                        "entry_analysis": analysis,
                        "entry_features": sc.get("features") or [],
                    }
                    account["cash"] = round(avail_cash - cost_basis, 2)
                    account["total_fees_paid"] = round(float(account.get("total_fees_paid", 0.0)) + b_fee, 2)
                    account["total_traded_notional"] = round(float(account.get("total_traded_notional", 0.0)) + cost_basis, 2)
                    account["buy_count"] = int(account.get("buy_count", 0)) + 1
                    account.setdefault("open_lots", []).append(new_lot)
                    buys_today.append(
                        f"{iid}×{qty_fill}@¥{raw_px:.2f}[{buy_plat_label}·T+7锁至{unlock.isoformat()}]"
                    )
                    if is_real_data:
                        rec_last = grouped.get(iid, [None])[-1]
                        journal_entries.append(
                            _make_buy_journal_entry(
                                account_mode="live_autopilot",
                                cfg=cfg,
                                trading_cm=cm,
                                full_cm=full_cm,
                                lot=new_lot,
                                signal_date=signal_as_of.isoformat(),
                                exec_date=today.isoformat(),
                                exec_price_basis="live_quote_from_prior_close_signal",
                                rec=rec_last,
                                analysis=analysis,
                                features=list(sc.get("features") or []),
                            )
                        )
                else:
                    new_orders.append(
                        {
                            "order_id": uuid.uuid4().hex[:8],
                            "action": "BUY",
                            "item_id": iid,
                            "signal_date": as_of.isoformat(),
                            "created_at": _now_iso(),
                            "budget": round(float(planned_target), 2),
                            "planned_qty": int(planned_qty),
                            "ref_price": round(raw_px, 2),
                            "p_up": sc["p_up"],
                            "max_qty": (capacity_map.get(iid) or {}).get("max_qty"),
                            "capacity": analysis["capacity"],
                            "price_tier": p_tier,
                            "price_tier_label": PRICE_TIER_LABELS.get(p_tier, p_tier),
                            "buy_platform": buy_plat_code,
                            "buy_platform_label": buy_plat_label,
                            "best_sell_platform": sell_out_plat["platform"] if sell_out_plat else None,
                            "reason": (
                                f"[{PRICE_TIER_LABELS.get(p_tier, p_tier)} · {buy_plat_label}买] "
                                f"P(UP)={float(sc['p_up'])*100:.1f}% · {sc['driver']}（待下一交易日收盘成交）"
                            ),
                            "analysis": analysis,
                            "features": sc.get("features") or [],
                        }
                    )
            if is_instant:
                account["last_step_date"] = today.isoformat()
                note = (
                    f"已基于已走完过去日线（≤{signal_as_of.isoformat()}）决策，按当下真实市价即时买入 {len(buys_today)} 笔"
                    f"（覆盖 {len(tiers_hit)} 个价位档，全部严格锁定 T+7）"
                    + (f"；卖出 {len(sells_today)} 笔" if sells_today else "")
                    + (f"；挂单深度容量拦截 {len(capacity_blocked)} 个" if capacity_blocked else "")
                )
            else:
                account.setdefault("pending_buys", []).extend(new_orders)
                account["last_step_date"] = today.isoformat()
                note = (
                    f"已挂出 {len(new_orders)} 笔待成交买单（计划 {total_units} 件，覆盖 {len(tiers_hit)} 个价位档），"
                    f"将在下一交易日行情更新后按收盘价成交；今日已成交买入 {len(buys_today)} 笔、卖出 {len(sells_today)} 笔（候选 {len(candidates)}"
                    + (f"，挂单深度容量拦截 {len(capacity_blocked)} 个" if capacity_blocked else "")
                    + "）"
                )
        elif not candidates:
            if threshold_candidates:
                note = (
                    f"{len(threshold_candidates)} 个标的达到置信阈值（≥{cfg.buy_threshold*100:.0f}%），"
                    "但扣成本（含保守价差+滑点口径）后预期净收益不为正，保持观望"
                )
            else:
                note = f"当前无标的达到置信与扣成本门槛（≥{cfg.buy_threshold*100:.0f}% 且净收益为正），继续空仓/持有观望"
        elif slots_free == 0:
            note = f"已达最大持仓上限（{cfg.max_positions}），未新开仓"
        elif capacity_blocked and len(capacity_blocked) >= len(candidates):
            note = (
                f"{len(capacity_blocked)} 个候选标的均因挂单深度不足被容量约束拦截"
                f"（参与率上限 {cfg.max_liquidity_participation:.0%}，避免 T+7 解锁后卖不掉）"
            )
        else:
            note = "可用资金（扣缓冲与已挂单占用后）不足以开新仓"
            if capacity_blocked:
                note += f"；另有 {len(capacity_blocked)} 个候选受挂单深度容量约束拦截"
        if not note.startswith("已挂出") and not note.startswith("已基于已走完"):
            account["last_step_date"] = today.isoformat()
        if queued_sells and not note.startswith("已挂出"):
            note = f"{note}；已挂出 {len(queued_sells)} 笔待成交卖单（下一交易日收盘成交）"

    if is_real_data and journal_entries:
        append_journal_entries(journal_entries)

    equity, dd, exposure = _update_equity_point(account, today, close_map)
    now_iso = _now_iso()
    hour_slot = _current_hour_slot()
    open_lots_now = account.get("open_lots") or []
    locked_now = sum(
        1
        for lot in open_lots_now
        if today < _parse_date(str(lot.get("unlock_date") or today.isoformat()))
        or (today - _parse_date(str(lot.get("entry_date") or today.isoformat()))).days < lock_days
    )

    # 无论是否开新仓，每小时决策记录均补齐 Top 3 实时高置信候选以便复盘与模型训练
    if not top_signals_note and scores:
        top_ranked = sorted(
            (
                (iid, sc)
                for iid, sc in scores.items()
                if close_map.get(iid, 0.0) > 0
                and item_matches_focus(iid, float(close_map.get(iid, 0.0)), cfg.focus)
            ),
            key=lambda kv: float(kv[1].get("edge", 0.0)),
            reverse=True,
        )[:3]
        for iid, sc in top_ranked:
            net_e = cm.net_return(float(sc.get("exp_ret", 0.0)), cfg.horizon)
            top_signals_note.append(
                f"{iid} P(UP)={float(sc['p_up'])*100:.1f}% 净预期{net_e*100:+.1f}%"
            )

    if account.get("kill_switch_triggered"):
        decision_type = "RISK_LOCK"
    elif buys_today or sells_today:
        decision_type = "EXECUTE"
    elif note.startswith("已挂出"):
        decision_type = "BUY_PLAN"
    elif queued_sells:
        decision_type = "SELL_PLAN"
    elif open_lots_now:
        decision_type = "HOLD"
    else:
        decision_type = "WATCH"

    if already_stepped and not buys_today and not sells_today and not queued_sells and not account.get("kill_switch_triggered"):
        pb_cnt = len(account.get("pending_buys") or [])
        ps_cnt = len(account.get("pending_sells") or [])
        note = (
            f"每小时重评：当前持仓 {len(open_lots_now)} 笔（T+7 锁定 {locked_now} 笔）"
            + (f"、待买 {pb_cnt} 笔" if pb_cnt else "")
            + (f"、待卖 {ps_cnt} 笔" if ps_cnt else "")
            + f" · 现金 ¥{float(account['cash']):,.2f} · 今日已完成日度开仓配额，继续盯市风控与等待 T+7 解锁"
        )

    decision_entry: dict[str, Any] = {
        "date": today.isoformat(),
        "slot_hour": hour_slot,
        "decided_at": now_iso,
        "quote_date": as_of.isoformat(),
        "trigger_source": trigger_source,
        "decision_type": decision_type,
        "equity": round(equity, 2),
        "cash": round(float(account["cash"]), 2),
        "exposure": round(exposure, 4),
        "open_count": len(open_lots_now),
        "locked_count": locked_now,
        "buys": buys_today,
        "sells": sells_today,
        "queued_sells": queued_sells,
        "pending_buy_count": len(account.get("pending_buys") or []),
        "pending_sell_count": len(account.get("pending_sells") or []),
        "top_signals": top_signals_note[:4],
        "note": note,
    }
    account["last_hourly_decision_slot"] = hour_slot
    account["last_hourly_decision_at"] = now_iso
    log_list = account.setdefault("decision_log", [])
    log_list.append(decision_entry)
    if len(log_list) > DECISION_LOG_KEEP_COUNT:
        account["decision_log"] = log_list[-DECISION_LOG_KEEP_COUNT:]
    if is_real_data:
        _append_hourly_decision_archive(decision_entry)

    save_autopilot_account(account, path)
    snap = build_autopilot_snapshot(account, grouped=grouped)
    snap["top_watchlist"] = [
        {"item_id": iid, "last_price": round(float(close_map.get(iid, 0.0)), 2), **sc}
        for iid, sc in sorted(scores.items(), key=lambda kv: float(kv[1]["edge"]), reverse=True)[:10]
    ]
    try:
        from .probability_calibration import calibration_summary

        snap["calibration"] = calibration_summary((bundle or {}).get("calibrator"))
        snap["market_regime"] = str(((bundle or {}).get("market_regimes") or {}).get(as_of, "unknown"))
        snap["market_breadth"] = str(((bundle or {}).get("market_breadth") or {}).get(as_of, "unknown"))
        snap["calibration_version"] = (bundle or {}).get("calibration_version")
        snap["calibration_decision"] = (bundle or {}).get("calibration_decision")
        snap["calibration_holdout"] = (bundle or {}).get("calibration_holdout")
    except Exception:
        pass
    return snap


def set_autopilot_auto_step(
    enabled: bool,
    *,
    path: Path = DEFAULT_AUTOPILOT_FILE,
) -> dict[str, Any]:
    """开关 AI 托管「新真实交易日自动调仓」（后台 30 分钟循环调用）。"""
    account = load_autopilot_account(path)
    auto = dict(account.get("auto_step") or {})
    auto["enabled"] = bool(enabled)
    auto["updated_at"] = _now_iso()
    account["auto_step"] = auto
    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account)


def maybe_auto_step_autopilot_live(
    *,
    grouped: dict[str, list[MarketRecord]] | None = None,
    path: Path = DEFAULT_AUTOPILOT_FILE,
    monitor_path: Path | None = None,
    experiment_path: Path | None = None,
    calibration_state_path: Path | None = None,
) -> dict[str, Any]:
    """新真实交易日自动执行一轮 AI 调仓（同一根 bar 至多一次）。

    规则：
      - ``auto_step.enabled = false`` 时跳过（调用方仍会做盯市）；
      - ``auto_step.last_bar >= 行情最新交易日`` 时跳过：后台每 30 分钟轮询、
        周末/停牌不产生新 bar 时既不会重复挂单，也不会用旧数据再次调仓；
      - 否则调用 ``step_autopilot_live``（内含盯市、执行上一交易日挂单、生成本日新挂单），
        成功后记录 ``last_bar / last_run_at``；异常向上抛出，不推进 ``last_bar`` 以便下轮重试。
    """
    account = load_autopilot_account(path)
    auto = dict(account.get("auto_step") or {})
    if auto.get("enabled") is False:
        return {"ran": False, "reason": "auto_step_disabled"}
    g = grouped
    if g is None:
        g, _ = load_real_kline_dataset()
    as_of, close_map = _latest_real_closes(g)
    if not close_map:
        return {"ran": False, "reason": "no_market_data"}
    bar_iso = as_of.isoformat()
    last_bar = str(auto.get("last_bar") or "")
    if last_bar and last_bar >= bar_iso:
        return {"ran": False, "reason": "no_new_bar", "bar": bar_iso, "last_bar": last_bar}
    snap = step_autopilot_live(
        grouped=grouped,
        path=path,
        monitor_path=monitor_path,
        experiment_path=experiment_path,
        calibration_state_path=calibration_state_path,
    )
    fresh = load_autopilot_account(path)
    fresh["auto_step"] = {
        **auto,
        "enabled": auto.get("enabled", True) is not False,
        "last_bar": bar_iso,
        "last_run_at": _now_iso(),
        "last_run_date": date.today().isoformat(),
    }
    save_autopilot_account(fresh, path)
    note = ""
    if snap.get("decision_log"):
        note = str(snap["decision_log"][0].get("note") or "")
    return {"ran": True, "bar": bar_iso, "note": note, "snapshot": snap}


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
    today = date.today()
    account["cash"] = round(float(account["cash"]) + amt, 2)
    account["total_deposited"] = round(float(account["total_deposited"]) + amt, 2)
    # 入金是外部资金流，不再改动初始本金 initial_capital（否则收益率/基准/回撤口径全会失真）
    flows = _daily_flows(account)
    flows[today.isoformat()] = round(float(flows.get(today.isoformat(), 0.0) or 0.0) + amt, 2)
    cfg = AutopilotConfig(**account.get("config", {})).normalized()
    _adjust_bench_for_flow(account, amt, close_map, get_cost_preset(cfg.platform))
    account.setdefault("wallet_ledger", []).append(
        {
            "id": uuid.uuid4().hex[:8],
            "timestamp": _now_iso(),
            "date": today.isoformat(),
            "type": "DEPOSIT",
            "amount": amt,
            "fee": 0.0,
            "net_amount": amt,
            "account_cash_after": account["cash"],
            "wallet_balance_after": round(float(account["wallet_balance"]), 2),
            "note": note.strip() or "从钱包充入平台账户（0% 手续费，仅计为外部资金流，不改初始本金）",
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
    today = date.today()
    net_flow = round(-net_to_wallet, 2)  # 提现到账金额是流出；手续费作为账户成本留在 TWR 里
    flows = _daily_flows(account)
    flows[today.isoformat()] = round(float(flows.get(today.isoformat(), 0.0) or 0.0) + net_flow, 2)
    _adjust_bench_for_flow(account, -amt, close_map, get_cost_preset(cfg.platform))
    _update_equity_point(account, max(as_of, today), close_map)
    save_autopilot_account(account, path)
    return build_autopilot_snapshot(account, grouped=grouped)


# 并发安全：托管账户为「读-改-写」JSON，统一进程内重入锁，避免手动调仓/盯市/重置并发覆盖
from .security import locked_state as _locked_state  # noqa: E402

step_autopilot_live = _locked_state(step_autopilot_live)
mark_autopilot_live = _locked_state(mark_autopilot_live)
reset_autopilot_account = _locked_state(reset_autopilot_account)
deposit_to_autopilot = _locked_state(deposit_to_autopilot)
withdraw_from_autopilot = _locked_state(withdraw_from_autopilot)
