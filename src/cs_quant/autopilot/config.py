"""AI 托管配置、平台费率口径、品类过滤与价格档位分层。"""

from __future__ import annotations

from dataclasses import dataclass

from ..costs import CostModel, get_cost_preset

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


