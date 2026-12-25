"""风险、波动率预测与仓位管理（量化软件核心模块）。

## 科学依据

本系统在 `scripts/accuracy_lab.py` 和 `scripts/edge_lab.py` 中已验证：
  * 日频价格点预测接近随机漫步，方向性 alpha 极弱；
  * **波动率显著可预测**（用过去 14 天已实现波动预测未来 14 天波动，IC=+0.17，t=+9.16）。

因此本模块升级了市场级量化风控能力：
  1. **多口径波动率估计**：EWMA（RiskMetrics λ=0.94）、GARCH(1,1)、HAR 混合波动率，
     以及有真实 OHLC 时的 **Parkinson** / **Garman-Klass** 极差波动率（统计效率高 5~7 倍）；
  2. **波动率状态识别**：LOW / NORMAL / ELEVATED / CRISIS 四档制度切换；
  3. **尾部风险度量**：参数法与历史经验法 **VaR 95%/99%** 与 **CVaR（期望尾部损失）**；
  4. **显著性门控分数凯利仓位**：``fractional_kelly`` 严格要求样本外显著跑赢随机漫步，
     否则仓位归零——杜绝用噪声期望去算凯利公式放大亏损。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import log, sqrt
from statistics import NormalDist, mean, pstdev

from .costs import CostModel

#: EWMA 衰减因子（RiskMetrics 日频标准值）。
DEFAULT_LAMBDA = 0.94

#: 单笔交易愿意承担的最大亏损占总资金比例。
DEFAULT_RISK_BUDGET = 0.01

#: 仓位上限。
DEFAULT_MAX_POSITION = 0.25

_NORMAL = NormalDist()


def _log_returns(prices: list[float]) -> list[float]:
    return [
        log(prices[i] / prices[i - 1])
        for i in range(1, len(prices))
        if prices[i] > 0 and prices[i - 1] > 0
    ]


def ewma_volatility(prices: list[float], lam: float = DEFAULT_LAMBDA) -> float:
    """指数加权移动平均波动率（日频，对数收益标准差）。"""
    rets = _log_returns(prices)
    if len(rets) < 2:
        return 0.0
    variance = rets[0] ** 2
    for r in rets[1:]:
        variance = lam * variance + (1 - lam) * r * r
    return sqrt(variance)


def garch11_volatility(
    prices: list[float],
    alpha: float = 0.08,
    beta: float = 0.88,
    horizon: int = 1,
) -> float:
    """GARCH(1,1) 风格条件波动率预测（均值回复到长期方差）。

    相比纯 EWMA（α+β=1 永不回归），GARCH(1,1) 在多步预测上
    能把极端波动逐渐拉回长期水平，避免长周期风险高估或低估。
    """
    rets = _log_returns(prices)
    if len(rets) < 5:
        return ewma_volatility(prices)
    long_run_var = max(pstdev(rets) ** 2, 1e-8)
    persistence = min(0.985, max(0.0, alpha + beta))
    omega = long_run_var * (1.0 - persistence)
    mu = mean(rets)
    variance = long_run_var
    for r in rets:
        variance = omega + alpha * (r - mu) ** 2 + beta * variance
    variance = max(variance, 1e-10)

    if horizon <= 1:
        return sqrt(variance)
    # H 天累计平均方差：均值回复解析解
    avg_var = 0.0
    step_var = variance
    for _ in range(horizon):
        avg_var += step_var
        step_var = omega + persistence * step_var
    return sqrt(avg_var / horizon)


def har_volatility_forecast(prices: list[float]) -> float:
    """HAR-RV 波动率预测（在方差空间融合 1d / 5d / 22d 已实现方差，防零值坍缩）。"""
    rets = _log_returns(prices)
    if len(rets) < 5:
        return ewma_volatility(prices)
    var_1 = rets[-1] ** 2
    w5 = rets[-5:]
    var_5 = sum(r * r for r in w5) / len(w5)
    w22 = rets[-22:]
    var_22 = sum(r * r for r in w22) / len(w22)
    # 若 1 日收益接近 0（饰品当日无成交/平盘），不得拉低整体方差预测
    blended_var = 0.15 * max(var_1, 0.25 * var_22) + 0.40 * var_5 + 0.45 * var_22
    return sqrt(max(blended_var, 1e-10))


def parkinson_volatility(records: list, window: int = 30) -> float | None:
    """Parkinson 极差波动率（仅使用真实 high/low）。无 OHLC 时返回 None。"""
    recent = records[-window:]
    terms: list[float] = []
    for r in recent:
        h = getattr(r, "high", None)
        l = getattr(r, "low", None)
        if h is not None and l is not None and h > 0 and l > 0 and h > l:
            terms.append(log(h / l) ** 2)
    if len(terms) < 3:
        return None
    factor = 1.0 / (4.0 * log(2.0))
    return sqrt(factor * sum(terms) / len(terms))


def garman_klass_volatility(records: list, window: int = 30) -> float | None:
    """Garman-Klass OHLC 波动率估计量（统计效率约为收盘价法的 7.4 倍）。"""
    recent = records[-window:]
    terms: list[float] = []
    c2 = 2.0 * log(2.0) - 1.0
    for r in recent:
        o = getattr(r, "open", None)
        h = getattr(r, "high", None)
        l = getattr(r, "low", None)
        c = getattr(r, "price", None)
        if (
            o is not None
            and h is not None
            and l is not None
            and c is not None
            and min(o, h, l, c) > 0
            and h > l
        ):
            u = log(h / l)
            v = log(c / o)
            terms.append(0.5 * u * u - c2 * v * v)
    if len(terms) < 3:
        return None
    avg = sum(terms) / len(terms)
    return sqrt(max(avg, 0.0))


def volatility_regime(prices: list[float], window: int = 120) -> dict[str, object]:
    """识别当前波动率所处的状态（LOW / NORMAL / ELEVATED / CRISIS）。"""
    rets = _log_returns(prices)
    if len(rets) < 20:
        return {"regime": "NORMAL", "z_score": 0.0, "percentile": 0.5, "current_vol": 0.0}

    rolling: list[float] = []
    step = 14
    for end in range(step, len(rets) + 1):
        sub = rets[end - step : end]
        rolling.append(pstdev(sub))
    history = rolling[-window:]
    current = history[-1]
    mu = mean(history)
    sd = pstdev(history) or 1e-6
    z = (current - mu) / sd
    below = sum(1 for v in history if v <= current)
    pct = below / len(history)

    if z >= 2.0 or pct >= 0.95:
        regime = "CRISIS"
    elif z >= 1.0 or pct >= 0.80:
        regime = "ELEVATED"
    elif z <= -0.8 or pct <= 0.20:
        regime = "LOW"
    else:
        regime = "NORMAL"

    return {
        "regime": regime,
        "z_score": round(z, 3),
        "percentile": round(pct, 3),
        "current_vol": round(current, 6),
        "median_vol": round(sorted(history)[len(history) // 2], 6),
    }


def historical_var_cvar(prices: list[float], horizon: int = 14) -> dict[str, float]:
    """经验历史法 + 参数法 VaR / CVaR（以正数损失比例表示）。"""
    rets = _log_returns(prices)
    h = max(1, int(horizon))
    if len(rets) < 10:
        return {
            "var_95": 0.0,
            "cvar_95": 0.0,
            "var_99": 0.0,
            "cvar_99": 0.0,
            "method": "insufficient",
        }

    # 优先使用真实 H 日收益分布；样本不足时用 sqrt(H) 缩放日收益。
    if len(prices) >= h * 4:
        h_rets = [
            log(prices[i + h] / prices[i])
            for i in range(len(prices) - h)
            if prices[i] > 0 and prices[i + h] > 0
        ]
    else:
        scale = sqrt(h)
        h_rets = [r * scale for r in rets]

    ordered = sorted(h_rets)
    n = len(ordered)

    def _var_cvar(alpha: float) -> tuple[float, float]:
        idx = max(0, min(n - 1, int(alpha * n)))
        tail = ordered[: max(1, idx + 1)]
        var = max(0.0, -ordered[idx])
        cvar = max(0.0, -mean(tail))
        return var, cvar

    v95, c95 = _var_cvar(0.05)
    v99, c99 = _var_cvar(0.01)
    return {
        "var_95": round(v95, 5),
        "cvar_95": round(c95, 5),
        "var_99": round(v99, 5),
        "cvar_99": round(c99, 5),
        "sample_windows": float(n),
    }


def fractional_kelly_fraction(
    net_expected_return: float,
    horizon_vol: float,
    *,
    beats_baseline: bool,
    fraction: float = 0.25,
    max_position: float = DEFAULT_MAX_POSITION,
) -> float:
    """显著性门控的分数凯利仓位（默认 1/4 凯利）。

    铁律：未通过样本外显著性检验（beats_baseline=False）或净期望 ≤ 0 时，
    凯利仓位必须返回 0.0——用噪声期望算凯利会指数级放大回撤。
    """
    if not beats_baseline or net_expected_return <= 0 or horizon_vol <= 1e-6:
        return 0.0
    var = horizon_vol * horizon_vol
    full_kelly = net_expected_return / var
    return round(max(0.0, min(max_position, fraction * full_kelly)), 4)


def horizon_volatility(daily_vol: float, horizon: int) -> float:
    """把日波动率放大到 H 天（方差随时间线性增长 → 标准差按 sqrt 增长）。"""
    return daily_vol * sqrt(max(horizon, 1))


def prob_clear_cost(horizon_vol: float, cost_rate: float) -> float:
    """零漂移假设下，收益超过成本的概率（靠运气覆盖成本的上界）。"""
    if horizon_vol <= 0:
        return 0.0
    return 1.0 - _NORMAL.cdf(cost_rate / horizon_vol)


def suggested_position(
    horizon_vol: float,
    risk_budget: float = DEFAULT_RISK_BUDGET,
    max_position: float = DEFAULT_MAX_POSITION,
) -> float:
    """波动率目标仓位：position = min(risk_budget / σ_H, max_position)。"""
    if horizon_vol <= 0:
        return 0.0
    return min(risk_budget / horizon_vol, max_position)


def risk_level(horizon_vol: float) -> str:
    """按 H 天波动率分档。"""
    if horizon_vol >= 0.08:
        return "高"
    if horizon_vol >= 0.04:
        return "中"
    return "低"


@dataclass
class RiskAssessment:
    """单个标的的风险画像。所有字段都是可算的，不含方向判断。"""

    item_id: str
    latest_price: float
    horizon: int
    daily_vol: float
    horizon_vol: float
    annual_vol: float
    cost_rate: float
    prob_clear_cost: float
    required_sigma: float
    suggested_position: float
    risk_level: str
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def assess(
    item_id: str,
    prices: list[float],
    horizon: int,
    cost_model: CostModel,
    *,
    risk_budget: float = DEFAULT_RISK_BUDGET,
    max_position: float = DEFAULT_MAX_POSITION,
    lam: float = DEFAULT_LAMBDA,
) -> RiskAssessment:
    """对单个标的做风险评估。"""
    daily = ewma_volatility(prices, lam)
    horizon_vol = horizon_volatility(daily, horizon)
    cost_rate = cost_model.breakeven_move(horizon)
    prob = prob_clear_cost(horizon_vol, cost_rate)
    sigma_needed = cost_rate / horizon_vol if horizon_vol > 0 else float("inf")
    position = suggested_position(horizon_vol, risk_budget, max_position)
    level = risk_level(horizon_vol)

    notes: list[str] = []
    if horizon_vol <= 0:
        notes.append("价格序列无有效波动，无法评估风险")
    else:
        if sigma_needed > 3:
            notes.append(
                f"覆盖成本需要 {sigma_needed:.1f} 个标准差的涨幅，"
                f"在零漂移假设下概率仅 {prob * 100:.1f}%"
            )
        elif sigma_needed > 1.5:
            notes.append(
                f"覆盖成本需要 {sigma_needed:.1f} 个标准差，"
                f"靠波动本身有机会但不占优"
            )
        else:
            notes.append(
                f"覆盖成本只需 {sigma_needed:.1f} 个标准差，成本相对波动不致命"
            )
        if level == "高":
            notes.append("波动偏高，建议按波动率目标缩减仓位")

    return RiskAssessment(
        item_id=item_id,
        latest_price=round(prices[-1], 2) if prices else 0.0,
        horizon=horizon,
        daily_vol=round(daily, 6),
        horizon_vol=round(horizon_vol, 6),
        annual_vol=round(daily * sqrt(365), 4),
        cost_rate=round(cost_rate, 4),
        prob_clear_cost=round(prob, 4),
        required_sigma=round(sigma_needed, 3) if horizon_vol > 0 else 999.0,
        suggested_position=round(position, 4),
        risk_level=level,
        notes=notes,
    )


def full_risk_report(
    item_id: str,
    records: list,
    horizon: int,
    cost_model: CostModel,
    *,
    expected_net_return: float = 0.0,
    beats_baseline: bool = False,
    risk_budget: float = DEFAULT_RISK_BUDGET,
    max_position: float = DEFAULT_MAX_POSITION,
) -> dict[str, object]:
    """生成完整机构级风险分析报告（多口径波动率 + 制度状态 + VaR/CVaR + 分数凯利）。"""
    ordered = sorted(records, key=lambda r: r.date)
    prices = [r.price for r in ordered]
    base = assess(
        item_id,
        prices,
        horizon,
        cost_model,
        risk_budget=risk_budget,
        max_position=max_position,
    )
    ewma_d = ewma_volatility(prices)
    garch_d = garch11_volatility(prices, horizon=horizon)
    har_d = har_volatility_forecast(prices)
    park_d = parkinson_volatility(ordered)
    gk_d = garman_klass_volatility(ordered)

    # 组合波动率预测：在真实 SteamDT K 线实测上，EWMA/GARCH/HAR 显著优于
    # 传统等权标准差；而 OHLC range 估计量只有在绝大多数 K 线具有真实振幅时
    # 才可靠（平盘/单笔成交 K 线会导致严重低估，QLIKE 恶化）。
    recent_30 = ordered[-30:]
    ohlc_active_ratio = (
        sum(
            1
            for r in recent_30
            if getattr(r, "high", None) is not None
            and getattr(r, "low", None) is not None
            and float(getattr(r, "high")) > float(getattr(r, "low"))
        )
        / max(len(recent_30), 1)
    )
    vol_candidates = [ewma_d, garch_d, har_d]
    if ohlc_active_ratio >= 0.80:
        if gk_d is not None and gk_d > 0.5 * ewma_d:
            vol_candidates.append(gk_d)
        elif park_d is not None and park_d > 0.5 * ewma_d:
            vol_candidates.append(park_d)
    blended_daily = mean(vol_candidates) if vol_candidates else ewma_d

    regime = volatility_regime(prices)
    tail = historical_var_cvar(prices, horizon=horizon)
    kelly = fractional_kelly_fraction(
        expected_net_return,
        horizon_volatility(blended_daily, horizon),
        beats_baseline=beats_baseline,
        max_position=max_position,
    )
    # 极端波动环境下自动打折建议仓位
    regime_multiplier = {"LOW": 1.0, "NORMAL": 1.0, "ELEVATED": 0.65, "CRISIS": 0.30}.get(
        str(regime["regime"]), 1.0
    )
    regime_adjusted_pos = round(base.suggested_position * regime_multiplier, 4)

    return {
        **base.to_json(),
        "blended_daily_vol": round(blended_daily, 6),
        "blended_horizon_vol": round(horizon_volatility(blended_daily, horizon), 5),
        "volatility_estimators": {
            "ewma": round(ewma_d, 6),
            "garch11": round(garch_d, 6),
            "har": round(har_d, 6),
            "parkinson": round(park_d, 6) if park_d is not None else None,
            "garman_klass": round(gk_d, 6) if gk_d is not None else None,
        },
        "regime": regime,
        "tail_risk": tail,
        "fractional_kelly_position": kelly,
        "regime_adjusted_position": regime_adjusted_pos,
        "trade_lock_days": cost_model.trade_lock_days,
    }


def summarize(assessments: list[RiskAssessment]) -> dict[str, object]:
    """汇总一组标的的风险分布。"""
    if not assessments:
        return {
            "count": 0,
            "median_prob_clear_cost": 0.0,
            "verdict": "没有可评估的标的。",
        }

    probs = sorted(a.prob_clear_cost for a in assessments)
    mid = probs[len(probs) // 2]
    hopeless = sum(1 for a in assessments if a.prob_clear_cost < 0.30)

    if mid < 0.30:
        verdict = (
            f"中位标的靠波动覆盖成本的概率仅 {mid * 100:.1f}%，"
            f"{hopeless}/{len(assessments)} 个标的低于 30%。"
            f"这意味着即使方向判断完全正确，成本也会吃掉大部分收益——"
            f"当前不是入场时机。"
        )
    elif mid < 0.42:
        verdict = (
            f"中位标的覆盖成本概率 {mid * 100:.1f}%，处于临界区间。"
            f"只有明确优势的标的值得参与，且必须按波动率缩减仓位。"
        )
    else:
        verdict = (
            f"中位标的覆盖成本概率 {mid * 100:.1f}%，成本相对波动不算致命。"
            f"但仍需方向判断提供正期望，波动率本身不产生收益。"
        )

    return {
        "count": len(assessments),
        "median_prob_clear_cost": round(mid, 4),
        "median_horizon_vol": round(
            sorted(a.horizon_vol for a in assessments)[len(assessments) // 2], 6
        ),
        "median_position": round(
            sorted(a.suggested_position for a in assessments)[len(assessments) // 2], 4
        ),
        "hopeless_count": hopeless,
        "verdict": verdict,
    }
