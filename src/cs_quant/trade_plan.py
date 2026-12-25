from __future__ import annotations

from dataclasses import asdict, dataclass

from .backtest import beats_baseline as _beats_baseline_check
from .backtest import is_reliable as _is_reliable_check
from .constants import OrderIntent, PlanStatus, RiskLevel, TradeAction
from .costs import CostModel, DEFAULT_COST_MODEL


@dataclass(frozen=True)
class TradePlan:
    action: str
    status: str
    order_intent: str
    risk_level: str
    position_fraction: float
    entry_price: float
    target_price: float
    take_profit: float
    stop_loss: float
    expected_return: float
    net_expected_return: float
    expected_cost: float
    breakeven_return: float
    confidence: float
    risk_reward: float
    max_loss_pct: float
    holding_days: int
    checks: list[str]
    blockers: list[str]
    notes: list[str]

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _risk_level(
    volatility: float, platform_spread: float, mape: float, quality_score: float = 1.0
) -> RiskLevel:
    if volatility >= 0.045 or platform_spread >= 0.25 or mape >= 0.16 or quality_score < 0.55:
        return RiskLevel.HIGH
    if volatility >= 0.025 or platform_spread >= 0.12 or mape >= 0.08 or quality_score < 0.8:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _position_fraction(
    action: TradeAction,
    risk_level: RiskLevel,
    confidence: float,
    edge: float,
) -> float:
    """仓位 = 风险预算 × 置信度 × 边际强度。

    edge 是「扣完成本后的净收益 / 成本线」，用来避免在成本附近重仓：
    净收益刚好为正时的交易，长期胜率不足以支撑大仓位。
    """
    if action is TradeAction.HOLD:
        return 0.0

    base = {
        RiskLevel.LOW: 0.28,
        RiskLevel.MEDIUM: 0.15,
        RiskLevel.HIGH: 0.06,
    }[risk_level]
    edge_factor = max(0.25, min(1.0, edge / 2.0))
    scaled = base * max(0.30, min(confidence, 0.95)) * edge_factor
    if action is TradeAction.SELL:
        scaled *= 0.75
    return round(max(0.0, min(0.30, scaled)), 4)


def build_trade_plan(
    *,
    signal: dict[str, object],
    layout: dict[str, object],
    metrics: dict[str, float],
    last_price: float,
    target_price: float | None,
    cost_model: CostModel = DEFAULT_COST_MODEL,
    horizon: int = 14,
    quality: dict[str, object] | None = None,
) -> TradePlan:
    action = TradeAction(str(signal.get("action") or TradeAction.HOLD.value))
    gross_return = _as_float(signal.get("expected_return"))
    net_return = _as_float(signal.get("net_expected_return"), gross_return)
    confidence = _as_float(signal.get("confidence"), 0.3)
    take_profit = _as_float(signal.get("take_profit"), last_price)
    stop_loss = _as_float(signal.get("stop_loss"), last_price * 0.94)
    target = target_price if target_price is not None else last_price

    quality = quality or {}
    quality_score = _as_float(quality.get("score"), 1.0)
    quality_usable = bool(quality.get("usable", True))
    stale_days = int(_as_float(quality.get("stale_days"), 0))

    layout_metrics = layout.get("metrics", {}) if isinstance(layout.get("metrics"), dict) else {}
    phase = str(layout.get("phase") or "")
    volatility = _as_float(layout_metrics.get("volatility_30d"))
    platform_spread = _as_float(layout_metrics.get("platform_spread"))
    turnover_proxy = _as_float(layout_metrics.get("turnover_proxy"))
    mape = _as_float(metrics.get("mape"))
    direction = _as_float(metrics.get("directional_accuracy"))
    sample_count = _as_float(metrics.get("sample_count"))
    folds = _as_float(metrics.get("folds"))
    edge_t_stat = _as_float(metrics.get("edge_t_stat"))
    fdr_q_value = metrics.get("fdr_q_value")
    metrics_valid = bool(metrics.get("valid"))
    # 统一复用 backtest.py 的三重可信度门槛与配对 t 检验门槛，
    # 杜绝 trade_plan 旁路放行单折运气或 t 不显著的模型。
    reliable = _is_reliable_check(metrics)
    beats_baseline = _beats_baseline_check(metrics)
    if fdr_q_value is not None and _as_float(fdr_q_value, 1.0) > 0.10:
        beats_baseline = False
    risk_level = _risk_level(volatility, platform_spread, mape, quality_score)

    checks: list[str] = []
    blockers: list[str] = []
    notes: list[str] = []

    if action is TradeAction.BUY:
        order_intent = OrderIntent.LIMIT_BUY
        checks.append("扣手续费与滑点后的净预期收益为正")
    elif action is TradeAction.SELL:
        order_intent = OrderIntent.LIMIT_SELL
        checks.append("净收益转负或触发减仓阈值")
    else:
        order_intent = OrderIntent.OBSERVE
        checks.append("预期收益未越过成本线加噪声门槛")

    if phase in {"吸筹布局", "拉升进攻"}:
        checks.append(f"主力阶段偏多：{phase}")
    elif phase in {"派发出货", "砸盘下行"}:
        notes.append(f"主力阶段偏空：{phase}")

    if not metrics_valid:
        blockers.append("回测未能完成，模型指标不可用")
    elif not reliable:
        blockers.append(
            f"回测样本或折数不足（样本 {int(sample_count)}，折数 {int(folds)}，要求 >=40 样本且 >=4 折）"
        )
    elif direction < 0.52:
        notes.append("方向命中率接近随机，降低计划权重")

    # 没有样本外统计显著优势的模型不得驱动真实买卖。
    if not beats_baseline and action is not TradeAction.HOLD:
        if fdr_q_value is not None and _as_float(fdr_q_value, 1.0) > 0.10:
            blockers.append(
                f"多重检验校正未通过（FDR q={_as_float(fdr_q_value, 1.0):.3f} > 0.10），疑似选择偏差"
            )
        elif edge_t_stat < 2.0:
            blockers.append(
                f"配对 t 统计量不显著（t={edge_t_stat:.2f} < 2.0），领先随机漫步可能是运气"
            )
        else:
            blockers.append("该模型样本外未跑赢随机漫步，不具备可执行的方向性依据")

    if not quality_usable:
        blockers.append("数据质量不足，禁止开新仓")
    if stale_days > 10:
        blockers.append(f"行情数据停更 {stale_days} 天，预测起点已失效")
    elif stale_days > 3:
        notes.append(f"数据延迟 {stale_days} 天，请确认是否仍在交易")

    if net_return <= 0 and action is TradeAction.BUY:
        blockers.append("毛收益扣完成本后为负，不具备可执行性")
    if turnover_proxy < 0.006:
        blockers.append("流动性偏弱，挂单成交效率不足")
    if platform_spread >= 0.18:
        blockers.append("跨平台价差偏大，滑点和搬砖风险较高")
    if volatility >= 0.045:
        blockers.append("近 30 日波动率过高")

    if action is TradeAction.BUY and phase in {"派发出货", "砸盘下行"}:
        blockers.append("模型买入信号与主力阶段冲突")
    if action is TradeAction.SELL and phase in {"吸筹布局", "拉升进攻"}:
        notes.append("减仓信号与主力阶段冲突，优先小幅处理")

    upside = max(take_profit - last_price, 0.0)
    downside = max(last_price - stop_loss, 0.01)
    risk_reward = 0.0
    if action is TradeAction.BUY:
        risk_reward = upside / downside
    elif action is TradeAction.SELL:
        risk_reward = abs(net_return) / max(cost_model.round_trip_rate, 0.01)

    status = PlanStatus.READY
    if blockers:
        status = PlanStatus.BLOCKED if action is TradeAction.BUY else PlanStatus.REDUCE
    elif action is TradeAction.HOLD:
        status = PlanStatus.WATCH
    elif risk_level is RiskLevel.HIGH:
        status = PlanStatus.REDUCE
    elif not reliable:
        status = PlanStatus.WATCH

    expected_cost = cost_model.breakeven_move(horizon)
    edge = net_return / expected_cost if expected_cost > 0 else 0.0
    position_fraction = _position_fraction(action, risk_level, confidence, edge)
    if status in {PlanStatus.BLOCKED, PlanStatus.WATCH}:
        position_fraction = 0.0
    elif status is PlanStatus.REDUCE:
        position_fraction = round(position_fraction * 0.5, 4)

    max_loss_pct = (last_price - stop_loss) / last_price if last_price else 0.0
    if risk_level is RiskLevel.HIGH:
        notes.append("高风险环境下仅保留小仓位或观察")
    if not blockers and action is not TradeAction.HOLD:
        notes.append(
            f"已按 {cost_model.round_trip_rate:.2%} 往返成本 + {horizon} 天持有成本测算"
        )

    return TradePlan(
        action=action.value,
        status=status.value,
        order_intent=order_intent.value,
        risk_level=risk_level.value,
        position_fraction=round(position_fraction, 4),
        entry_price=round(last_price, 2),
        target_price=round(target, 2),
        take_profit=round(take_profit, 2),
        stop_loss=round(stop_loss, 2),
        expected_return=round(gross_return, 4),
        net_expected_return=round(net_return, 4),
        expected_cost=round(expected_cost, 4),
        breakeven_return=round(cost_model.breakeven_move(horizon), 4),
        confidence=round(confidence, 4),
        risk_reward=round(risk_reward, 4),
        max_loss_pct=round(max_loss_pct, 4),
        holding_days=int(horizon),
        checks=checks[:6],
        blockers=blockers[:6],
        notes=notes[:5],
    )
