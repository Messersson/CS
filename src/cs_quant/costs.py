"""CS2 饰品交易成本模型（精确复利口径 + 平台预设 + T+7 冷却期）。

真实饰品交易的成本远高于股票，且具备以下市场结构特征：
  1. 平台成交手续费 + 提现手续费（卖出/提现时按成交额扣除）；
  2. 双边盘口半价差与冲击滑点（买入加价、卖出折价）；
  3. **T+7 交易冷却期**：CS2 购入饰品后 7 天内无法再次交易/挂售；
  4. **复利精确扣除**：买入成交成本为 1 + s，卖出到手为 (1 + g)(1 - s)(1 - f)(1 - w)，
     不再使用早期近似的线性减法 ``g - (f + 2s)``。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


#: CS2 默认强制交易冷却天数（Steam 交易保护机制）。
DEFAULT_TRADE_LOCK_DAYS = 7


@dataclass(frozen=True)
class CostModel:
    """交易成本假设，全部为比例（0.01 = 1%）。"""

    #: 平台预设名称（便于前端展示与回测记录归档）。
    platform: str = "buff"
    #: 平台成交手续费（卖出时收取），Buff 系通常 2%~2.5%。
    fee_rate: float = 0.025
    #: 提现手续费（可选，Buff 银行卡/支付宝约 1%，场内滚存设为 0）。
    withdraw_fee_rate: float = 0.0
    #: 买卖价差的一半（吃单滑点）。饰品盘口价差通常 1%~3%。
    half_spread: float = 0.008
    #: 额外滑点：大单/低流动性标的的冲击成本。
    slippage: float = 0.004
    #: 提现/资金占用成本（年化比例，默认按 0 处理）。
    capital_rate_annual: float = 0.0
    #: CS2 购入后锁定天数；策略回测和模拟实盘严格遵守。
    trade_lock_days: int = DEFAULT_TRADE_LOCK_DAYS

    @property
    def side_slippage(self) -> float:
        """单边执行滑点 = 半价差 + 冲击滑点。"""
        return max(0.0, self.half_spread) + max(0.0, self.slippage)

    @property
    def sell_keep_ratio(self) -> float:
        """卖出时扣除滑点、手续费、提现费后的保留比例。"""
        return max(
            1e-9,
            (1.0 - self.side_slippage)
            * (1.0 - max(0.0, self.fee_rate))
            * (1.0 - max(0.0, self.withdraw_fee_rate)),
        )

    @property
    def buy_cost_multiplier(self) -> float:
        """买入时实际支付相对于基准价的倍数。"""
        return 1.0 + self.side_slippage

    @property
    def round_trip_rate(self) -> float:
        """一次完整买入-卖出循环在价格不变（g=0）时的精确亏损比例。"""
        return max(0.0, 1.0 - self.sell_keep_ratio / self.buy_cost_multiplier)

    @property
    def round_trip_linear_approx(self) -> float:
        """保留旧线性近似供对比审计。"""
        return self.fee_rate + self.withdraw_fee_rate + 2 * self.side_slippage

    def holding_cost(self, days: int) -> float:
        return max(0.0, self.capital_rate_annual) * max(days, 0) / 365.0

    def effective_holding_days(self, days: int) -> int:
        """实际最小持有天数不得低于 T+7 交易冷却期。"""
        return max(int(days), max(0, int(self.trade_lock_days)))

    def net_return(self, gross_return: float, days: int = 0) -> float:
        """毛收益 → 扣除精确复利往返成本与持有资金成本后的净收益。

        公式：
            r_net = (1 + g) * (1 - s) * (1 - f) * (1 - w) / (1 + s) - 1 - c_hold
        """
        entry_mult = self.buy_cost_multiplier
        exit_mult = (1.0 + gross_return) * self.sell_keep_ratio
        trading_net = (exit_mult / entry_mult) - 1.0
        return trading_net - self.holding_cost(days)

    def breakeven_move(self, days: int = 0) -> float:
        """价格至少要上涨多少才能刚好覆盖往返成本 + 资金成本（精确解）。"""
        hold = self.holding_cost(days)
        needed_gross = (1.0 + hold) * self.buy_cost_multiplier / self.sell_keep_ratio - 1.0
        return max(0.0, needed_gross)

    def required_return(self, days: int, edge_multiple: float = 1.0) -> float:
        """要达到「值得做」所需的最小毛收益。

        edge_multiple 用于要求成本之外还有额外安全边际，
        否则在成本线附近长期必亏。
        """
        be = self.breakeven_move(days)
        return be * (1.0 + max(edge_multiple - 1.0, 0.0))

    def to_json(self) -> dict[str, object]:
        data = asdict(self)
        data["round_trip_rate"] = round(self.round_trip_rate, 5)
        data["round_trip_linear_approx"] = round(self.round_trip_linear_approx, 5)
        data["breakeven_0d"] = round(self.breakeven_move(0), 5)
        data["side_slippage"] = round(self.side_slippage, 5)
        return data


#: 主流 CS2 饰品交易平台成本预设（默认按场内滚存 withdraw=0，可按需覆盖）。
PLATFORM_PRESETS: dict[str, CostModel] = {
    "buff": CostModel(
        platform="buff",
        fee_rate=0.025,
        withdraw_fee_rate=0.0,
        half_spread=0.008,
        slippage=0.004,
        capital_rate_annual=0.0,
        trade_lock_days=7,
    ),
    "buff_withdraw": CostModel(
        platform="buff_withdraw",
        fee_rate=0.025,
        withdraw_fee_rate=0.01,
        half_spread=0.008,
        slippage=0.004,
        capital_rate_annual=0.0,
        trade_lock_days=7,
    ),
    "youpin": CostModel(
        platform="youpin",
        fee_rate=0.02,
        withdraw_fee_rate=0.0,
        half_spread=0.008,
        slippage=0.004,
        capital_rate_annual=0.0,
        trade_lock_days=7,
    ),
    "csfloat": CostModel(
        platform="csfloat",
        fee_rate=0.02,
        withdraw_fee_rate=0.025,
        half_spread=0.01,
        slippage=0.005,
        capital_rate_annual=0.0,
        trade_lock_days=7,
    ),
    "c5": CostModel(
        platform="c5",
        fee_rate=0.02,
        withdraw_fee_rate=0.01,
        half_spread=0.009,
        slippage=0.005,
        capital_rate_annual=0.0,
        trade_lock_days=7,
    ),
    "steam": CostModel(
        platform="steam",
        fee_rate=0.1304,  # Steam 社区市场买家付 15% 相当于卖家实收 1/1.15 ≈ 86.96%
        withdraw_fee_rate=0.0,
        half_spread=0.015,
        slippage=0.005,
        capital_rate_annual=0.0,
        trade_lock_days=7,
    ),
    "otc_low": CostModel(
        platform="otc_low",
        fee_rate=0.01,
        withdraw_fee_rate=0.0,
        half_spread=0.004,
        slippage=0.002,
        capital_rate_annual=0.0,
        trade_lock_days=7,
    ),
}

PLATFORM_LABELS: dict[str, str] = {
    "buff": "网易 BUFF（场内滚存）",
    "buff_withdraw": "网易 BUFF（含 1% 提现）",
    "youpin": "悠悠有品（场内）",
    "csfloat": "CSFloat（含提现）",
    "c5": "C5GAME（含提现）",
    "steam": "Steam 社区市场",
    "otc_low": "自有渠道/低成本假设",
}


def get_cost_preset(platform: str | None) -> CostModel:
    """按平台名获取成本预设；未知平台回退默认 BUFF。"""
    if not platform:
        return DEFAULT_COST_MODEL
    key = platform.strip().lower()
    return PLATFORM_PRESETS.get(key, DEFAULT_COST_MODEL)


def sell_fee_only_model(platform: str | None = None, *, fee_rate: float | None = None) -> CostModel:
    """真实挂单滚存口径：买入 0% 手续费与 0% 滑点，卖出仅扣平台交易手续费，不按次扣提现费。"""
    base = get_cost_preset(platform)
    eff_fee = base.fee_rate if fee_rate is None else max(0.0, float(fee_rate))
    return CostModel(
        platform=base.platform,
        fee_rate=eff_fee,
        withdraw_fee_rate=0.0,
        half_spread=0.0,
        slippage=0.0,
        capital_rate_annual=0.0,
        trade_lock_days=base.trade_lock_days,
    )


def describe_cost_presets() -> list[dict[str, object]]:
    """返回所有平台预设供前端下拉与成本对比使用。"""
    out: list[dict[str, object]] = []
    for key, model in PLATFORM_PRESETS.items():
        row = model.to_json()
        row["label"] = PLATFORM_LABELS.get(key, key)
        out.append(row)
    return out


DEFAULT_COST_MODEL = PLATFORM_PRESETS["buff"]


def net_expected_return(
    gross_return: float,
    days: int,
    cost_model: CostModel = DEFAULT_COST_MODEL,
) -> float:
    return cost_model.net_return(gross_return, days)


def is_profitable(
    gross_return: float,
    days: int,
    cost_model: CostModel = DEFAULT_COST_MODEL,
    confidence: float = 1.0,
) -> bool:
    """扣除成本后仍有正收益，且置信度足够，才认为可执行。"""
    return net_expected_return(gross_return, days, cost_model) > 0 and confidence >= 0.5
