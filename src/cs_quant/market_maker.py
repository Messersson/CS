from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

from .curve_microstructure import extract_curve_microstructure
from .data import MarketRecord
from .steamdt import SteamDTItemSnapshot


@dataclass(frozen=True)
class LayoutSignal:
    phase: str
    strength: float
    score: float
    confidence: float
    summary: str
    evidence: list[str]
    risk_flags: list[str]
    metrics: dict[str, float | int | None]
    # 判断来源："learned"（学习式模型）或 "rule"（规则兜底）。
    # 这个字段必须暴露出去：两者的可靠性差一个量级，调用方有权知道自己在看哪一个。
    source: str = "rule"
    # 学习式模型输出的五类概率；规则模式为 None。
    probabilities: dict[str, float] | None = None


QUIET = "震荡观望"
ABSORB = "吸筹布局"
MARKUP = "拉升进攻"
DISTRIBUTE = "派发出货"
MARKDOWN = "砸盘下行"
PHASE_ORDER = (ABSORB, MARKUP, DISTRIBUTE, MARKDOWN)

# 低于这个分数视为「没有主力方向」。这个数不能随意调：
# 它决定了震荡观望的召回率，太高会把真实信号误判成无信号。
QUIET_THRESHOLD = 1.05

# 最高分领先次高分不足这个比例时，不给出阶段结论。
# 目的是挡住「几个方向分数咬得很近还硬报一个阶段」的情况。
MIN_MARGIN = 0.15


def _pct_change(values: list[float], days: int) -> float:
    if len(values) <= days or values[-days - 1] == 0:
        return 0.0
    return (values[-1] - values[-days - 1]) / values[-days - 1]


def _latest_average(values: list[float], days: int) -> float:
    return mean(values[-days:]) if values else 0.0


def _ramp(value: float, low: float, high: float) -> float:
    """把 value 从 low 线性映射到 0~1，越界截断。

    为什么用连续映射而不是 if 阈值？
    旧实现写 `if change_30d > 0.12 and volume_ratio > 1.35: score += 1.8`，
    两个条件都是硬门槛，实测在真实派发期 0% 成立（量比中位数只有 1.05，
    因为「7 日均量 / 30 日均量」天然贴着 1.0），导致派发阶段召回率为 0。
    连续映射没有这个悬崖：条件越强得分越高，条件弱时得分小但不归零。
    """
    if high <= low:
        return 0.0
    return max(0.0, min(1.0, (value - low) / (high - low)))


def _percentile(values: list[float], frac: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round(frac * (len(ordered) - 1)))))
    return ordered[index]


def _platform_pressure(snapshot: SteamDTItemSnapshot | None) -> dict[str, float | int | None]:
    if snapshot is None:
        return {
            "platform_low": None,
            "platform_high": None,
            "platform_spread": None,
            "bid_sell_ratio": None,
            "quote_count": 0,
        }
    prices = [quote.price for quote in snapshot.quotes if quote.price and quote.price > 0]
    bid_counts = [quote.bidding_count or 0 for quote in snapshot.quotes]
    sell_counts = [quote.sell_count or 0 for quote in snapshot.quotes]
    bid_sum = sum(bid_counts)
    sell_sum = sum(sell_counts)
    low = min(prices) if prices else None
    high = max(prices) if prices else None
    spread = ((high - low) / low) if low and high else None
    ratio = bid_sum / sell_sum if sell_sum else None
    return {
        "platform_low": round(low, 4) if low is not None else None,
        "platform_high": round(high, 4) if high is not None else None,
        "platform_spread": round(spread, 4) if spread is not None else None,
        "bid_sell_ratio": round(ratio, 4) if ratio is not None else None,
        "quote_count": len(prices),
    }


def analyze_main_force_layout(
    records: list[MarketRecord],
    snapshot: SteamDTItemSnapshot | None = None,
    expected_return: float | None = None,
) -> LayoutSignal:
    ordered = sorted(records, key=lambda record: record.date)
    prices = [record.price for record in ordered]
    volumes = [record.volume for record in ordered]
    supplies = [record.supply for record in ordered]

    change_7d = _pct_change(prices, 7)
    change_14d = _pct_change(prices, 14)
    change_30d = _pct_change(prices, 30)
    volume_7 = _latest_average(volumes, 7)
    volume_30 = _latest_average(volumes, 30)
    volume_ratio = volume_7 / volume_30 if volume_30 else 1.0

    # 「放量」必须用长期基线度量。volume_7/volume_30 是个比值，天然贴 1.0，
    # 用它判断放量会把「持续放量」误读成「没有放量」：
    # 若成交量已经连续一个月高位，7 日均量与 30 日均量几乎相等，比值回落接近 1。
    #
    # 基线也不能用「中位数」：如果放量已经持续超过半个窗口，中位数被抬高，
    # 倍数又回到 1.0，等于换了个更长的窗口重犯同一个错。
    # 所以要用**安静期的地板**——近 120 日成交量的低分位数，
    # 它代表这只标的「没人管的时候」能有多少成交，放量倍数相对它才有意义。
    quiet_baseline = _percentile(volumes[-120:], 0.20) if len(volumes) >= 20 else volume_30
    volume_expansion = volume_7 / quiet_baseline if quiet_baseline else 1.0

    supply_change_14d = _pct_change(supplies, 14)
    supply_change_30d = _pct_change(supplies, 30)
    # 供给加速度：近 14 日变化减去 30 日变化。
    # 吸筹期供给在加速减少（负值），派发期供给在加速增加（正值）。
    supply_accel = supply_change_14d - supply_change_30d
    turnover_proxy = (volume_7 / supplies[-1]) if supplies and supplies[-1] else 0.0
    returns = [
        (prices[index] - prices[index - 1]) / prices[index - 1]
        for index in range(1, len(prices))
        if prices[index - 1]
    ]
    volatility_30 = pstdev(returns[-30:]) if len(returns) >= 3 else 0.0
    platform = _platform_pressure(snapshot)
    steamdt_turnover = snapshot.turnover_rate if snapshot else None
    steamdt_3d_count = snapshot.transaction_count_3d if snapshot else None
    steamdt_diff_7d = (snapshot.diff_7d / 100) if snapshot and snapshot.diff_7d is not None else None

    # 动量衰减：中期涨了很多，但最短期几乎不再涨——派发的典型形态。
    # 拉升期 decel≈0.47（7 日涨幅约为 30 日的近一半），派发期 decel≈0.10。
    momentum_decel = (change_7d / change_30d) if abs(change_30d) > 1e-6 else 0.0
    momentum_decel = max(-2.0, min(2.0, momentum_decel))

    evidence: list[str] = []
    risk_flags: list[str] = []
    curve_micro = extract_curve_microstructure(ordered)
    has_varying_supply = (
        any(getattr(r, "has_real_supply", True) for r in ordered[-30:])
        and len(supplies) >= 15
        and max(supplies[-30:]) > min(supplies[-30:]) * 1.0005
    )

    if has_varying_supply:
        # 放量是「确认项」而不是「创造项」。
        volume_confirm = _ramp(volume_expansion, 1.05, 1.60)
        volume_boost = 0.55 + 0.45 * volume_confirm

        # ---- 吸筹布局：供给被持续吸走 + 价格横盘 ----
        accumulation = 0.0
        absorb_supply = _ramp(-supply_change_14d, 0.005, 0.035)
        if absorb_supply > 0:
            accumulation += absorb_supply * 2.6
            evidence.append(
                "近 14 日市场供给下降 {:.1%}，筹码正从公开挂单中被吸收。".format(-supply_change_14d)
            )
        flatness = _ramp(0.09 - abs(change_30d), 0.0, 0.09)
        accumulation += flatness * absorb_supply * 1.6
        if flatness > 0.5 and absorb_supply > 0.3:
            evidence.append("30 日价格基本横盘，符合低位收集的形态特征。")
        accumulation *= volume_boost
        if platform["bid_sell_ratio"] and platform["bid_sell_ratio"] > 0.12:
            accumulation += 0.8
            evidence.append("跨平台求购盘相对卖盘增强。")

        # ---- 拉升进攻：短期上行 + 供给仍紧 ----
        markup = 0.0
        markup_momentum = _ramp(change_7d, 0.02, 0.095)
        if markup_momentum > 0:
            markup += markup_momentum * 2.2
            evidence.append("近 7 日上涨 {:.1%}，价格处于主动上攻状态。".format(change_7d))
        markup += _ramp(-supply_change_14d, 0.0, 0.032) * 1.2
        markup *= volume_boost
        if change_30d > 0.10 and expected_return and expected_return > 0.03:
            markup += 1.1
            evidence.append("中期趋势与模型预期收益同向偏多。")
        if steamdt_diff_7d and steamdt_diff_7d > 0.05:
            markup += 0.8
            evidence.append("SteamDT 7 日涨幅超过 5%。")

        # ---- 派发出货：中期高位 + 短期滞涨 + 供给回升 ----
        distribution = 0.0
        high_level = _ramp(change_30d, 0.10, 0.32)
        stagnation = _ramp(0.40 - momentum_decel, 0.0, 0.40)
        if high_level > 0 and stagnation > 0:
            distribution += high_level * stagnation * 2.4
            evidence.append(
                "30 日累计上涨 {:.1%} 但近 7 日仅 {:.1%}，上攻动能明显衰减。".format(
                    change_30d, change_7d
                )
            )
        supply_return = _ramp(supply_change_14d, 0.0, 0.022)
        if supply_return > 0:
            distribution += supply_return * 1.7
            evidence.append(
                "供给由降转升（近 14 日 {:.1%}），筹码开始回流市场。".format(supply_change_14d)
            )
        distribution *= volume_boost
        distribution += _ramp(volatility_30, 0.017, 0.030) * 0.6
        if platform["platform_spread"] and platform["platform_spread"] > 0.20:
            distribution += 0.9
            evidence.append("跨平台价差较大，套利盘和卖压可能抬升。")
        if snapshot and snapshot.cash_ratio is not None and snapshot.cash_ratio < 0.55:
            distribution += 0.7
            evidence.append("现金折算比偏低，真实承接质量不足。")

        # ---- 砸盘下行：短期急跌 + 供给加速释放 + 高波动 ----
        markdown = 0.0
        markdown_drop = _ramp(-change_7d, 0.025, 0.095)
        if markdown_drop > 0:
            markdown += markdown_drop * 2.4
            evidence.append("近 7 日下跌 {:.1%}，卖压主导价格。".format(change_7d))
        supply_release = _ramp(supply_change_14d, 0.0, 0.038)
        if supply_release > 0:
            markdown += supply_release * 1.6
            if supply_change_14d > 0.01:
                evidence.append(
                    "价格下行同时供给增加 {:.1%}，卖盘主动释放。".format(supply_change_14d)
                )
        markdown += _ramp(volatility_30, 0.019, 0.034) * 0.7
        if expected_return and expected_return < -0.035:
            markdown += 0.9
            evidence.append("预测模型给出负收益预期。")
    else:
        # =====================================================================
        # 纯曲线威科夫微观结构识别模式（无历史存世量时直接从日线 OHLC + 小时线曲线捕捉主力）
        # 实证依据（10,950 条真实日线）：威科夫托盘吸筹因子 t=+2.77，收盘位置 CLV t=+2.16。
        # =====================================================================
        clv7 = curve_micro["clv_7d"]
        wick7 = curve_micro["wick_balance_7d"]
        squeeze = curve_micro["range_squeeze"]
        higher_low = curve_micro["higher_low_ratio"]
        twap_sup = curve_micro["twap_support_7d"]
        dip_rec = curve_micro["dip_recovery_7d"]
        act_exp = curve_micro["active_hours_expansion"]
        activity_boost = 0.75 + 0.25 * _ramp(act_exp, 0.95, 1.45)

        # 1) 曲线吸筹布局：极差收敛锁筹 + 日内下影托盘/收盘站稳上半区 + 底部低点抬升
        accumulation = 0.0
        clv_support = _ramp(clv7, 0.51, 0.72)
        wick_support = _ramp(wick7, 0.0005, 0.012)
        squeeze_score = _ramp(1.05 - squeeze, 0.05, 0.45)
        floor_lift = _ramp(higher_low, -0.005, 0.035)
        sideways_30 = _ramp(0.14 - abs(change_30d), 0.0, 0.14)
        support_core = max(clv_support, wick_support)
        if support_core > 0 and (squeeze_score > 0.15 or floor_lift > 0.25):
            accumulation += (1.5 * support_core + 1.1 * squeeze_score + 0.9 * floor_lift) * (0.45 + 0.55 * sideways_30)
        if clv_support > 0.25:
            evidence.append(
                f"近 7 日收盘持续位于日内高低点上沿（CLV {clv7:.0%}），日内逢低承接力强。"
            )
        if wick_support > 0.25:
            evidence.append("K 线下影线持续长于上影线，下方存在限价买盘托底吸筹痕迹。")
        if squeeze_score > 0.30:
            evidence.append(
                f"近 7 日振幅收敛至 30 日均值的 {squeeze:.2f} 倍，浮动筹码趋于锁定。"
            )
        if twap_sup > 0.0015 or dip_rec > 0.15:
            accumulation += 0.65
            evidence.append(
                f"24 小时高频曲线显示收盘高于全天 TWAP 均价（{twap_sup:+.2%}），下探次小时平均修复 {dip_rec:.0%}。"
            )
        accumulation *= activity_boost
        if platform["bid_sell_ratio"] and platform["bid_sell_ratio"] > 0.12:
            accumulation += 0.7
            evidence.append("跨平台求购盘相对卖盘增强。")

        # 2) 曲线拉升进攻：短期突破上行 + 收盘强势饱满 + 重心上移
        markup = 0.0
        markup_mom = _ramp(change_7d, 0.018, 0.085)
        if markup_mom > 0:
            markup += markup_mom * 2.1 + clv_support * 0.9 + _ramp(higher_low, 0.0, 0.04) * 0.7
            evidence.append(f"近 7 日主动上攻 {change_7d:+.1%}，且阳线收盘饱满。")
        markup *= activity_boost
        if expected_return and expected_return > 0.025:
            markup += 0.8
            evidence.append("横截面大盘传导与曲线模型给出正预期收益。")

        # 3) 曲线派发出货：中期高位滞涨 + 上影线抛压盖帽 / 收盘回落至下半区
        distribution = 0.0
        high_level = _ramp(change_30d, 0.07, 0.28)
        stagnation = _ramp(0.42 - momentum_decel, 0.0, 0.42)
        upper_reject = max(_ramp(0.49 - clv7, 0.0, 0.25), _ramp(-wick7, 0.0005, 0.012))
        if high_level > 0 and (stagnation > 0.2 or upper_reject > 0.2):
            distribution += high_level * (1.3 * stagnation + 1.5 * upper_reject) + 0.6 * upper_reject
            evidence.append(
                f"30 日处于相对高位（{change_30d:+.1%}）但冲高回落、上影抛压加重（CLV {clv7:.0%}）。"
            )
        if twap_sup < -0.002:
            distribution += 0.55
            evidence.append("小时线显示尾盘持续低于全天 TWAP 均价，存在日内拉高派发迹象。")
        distribution *= activity_boost

        # 4) 曲线砸盘下行：破位急跌 + 光脚阴线（低 CLV）
        markdown = 0.0
        drop_score = _ramp(-change_7d, 0.022, 0.09)
        weak_close = _ramp(0.46 - clv7, 0.0, 0.26)
        floor_break = _ramp(-higher_low, 0.002, 0.04)
        if drop_score > 0:
            markdown += drop_score * 2.2 + weak_close * 0.9 + floor_break * 0.7
            evidence.append(f"近 7 日下挫 {change_7d:.1%} 且收盘贴近低点，卖压主导曲线。")
        if expected_return and expected_return < -0.025:
            markdown += 0.7
            evidence.append("传导与曲线模型提示短期仍有补跌压力。")

    if volatility_30 > 0.035:
        risk_flags.append("近 30 日波动率较高，仓位应收缩。")
    if platform["platform_spread"] and platform["platform_spread"] > 0.18:
        risk_flags.append("跨平台价差偏大，成交滑点和搬砖风险较高。")
    if turnover_proxy < 0.006:
        risk_flags.append("流动性偏弱，挂单可能难以及时成交。")

    phase_scores = {
        ABSORB: accumulation,
        MARKUP: markup,
        DISTRIBUTE: distribution,
        MARKDOWN: markdown,
    }
    ranked = sorted(phase_scores.items(), key=lambda item: item[1], reverse=True)
    phase, score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0

    # 领先幅度不足时不下结论，等同「震荡观望」。
    # 这几条腿（动量、供给、放量、波动）彼此高度相关，一个真实的单边行情
    # 通常会让同方向的几条腿同时抬起来，领先幅度自然会拉开。
    # 如果两个方向分数咬得很近（比如拉升 1.6 对派发 1.45），说明证据自相矛盾，
    # 此时报一个满信心的阶段名是危险的——旧实现正是在这里给出 0.92 的置信度。
    margin_ratio = (score - runner_up) / score if score > 1e-9 else 0.0
    ambiguous = score >= QUIET_THRESHOLD and margin_ratio < MIN_MARGIN

    if score < QUIET_THRESHOLD or ambiguous:
        phase = QUIET
        # 保留原始最高分，让调用方能看出「差一点就有结论」。
        evidence.append(
            "各方向得分接近（领先幅度 {:.0%}），量价结构没有形成明确主力方向。".format(margin_ratio)
            if ambiguous
            else "量价结构没有形成明确主力方向。"
        )

    # ---- 置信度：必须**校准过**，不能只是「看起来像那么回事」----
    #
    # 旧公式 min(0.92, max(0.28, score/total + min(len(evidence),5)*0.035)) 有两个硬伤：
    #   1. score=1.4 和 score=1.8 都算出 0.92，41% 的样本被钉在上限；
    #   2. 实测 conf=0.92 那一档的真实命中率只有 38.9%，比中档 62.3% 还低——
    #      置信度最高的反而是最容易错的一组，拿它做仓位管理会放大亏损。
    # 根因是 evidence 条数被当成「确定性」叠加：只要触发一条规则，
    # 无论信号多弱都会顶到上限。
    #
    # 新公式只看两件事：
    #   margin    领先第二名多少（区分度），
    #   history   历史长度是否够支撑这个判断。
    # 震荡观望反过来用「确实没有信号」作为把握度。
    history_factor = min(1.0, len(prices) / 120.0)
    if phase == QUIET:
        quiet_confidence = _ramp(QUIET_THRESHOLD - score, 0.0, QUIET_THRESHOLD)
        confidence = 0.30 + 0.42 * quiet_confidence * (0.6 + 0.4 * history_factor)
    else:
        margin = (score - runner_up) / score if score > 1e-9 else 0.0
        signal_strength = min(1.0, score / 3.2)
        # margin 是最重要的项：两名打平时无论分数多高都不可信。
        confidence = 0.32 + 0.50 * margin * (0.55 + 0.45 * signal_strength) * (
            0.65 + 0.35 * history_factor
        )
    confidence = max(0.24, min(0.90, confidence))
    strength = min(1.0, score / 3.2)

    if phase == ABSORB:
        summary = "供给持续收缩而价格横盘，偏向低位收集筹码，适合等待突破或回踩确认。"
    elif phase == MARKUP:
        summary = "资金推动价格上行，关注成交能否继续放大以及供给是否转为回流。"
    elif phase == DISTRIBUTE:
        summary = "价格仍在高位但上攻动能衰减、供给开始回流，避免追高。"
    elif phase == MARKDOWN:
        summary = "卖压占优且供给加速释放，优先保护本金和流动性。"
    else:
        summary = "主力意图不清晰，适合小仓观察。"

    metrics: dict[str, float | int | None] = {
        "change_7d": round(change_7d, 4),
        "change_14d": round(change_14d, 4),
        "change_30d": round(change_30d, 4),
        "volume_ratio_7d_30d": round(volume_ratio, 4),
        "volume_expansion_7d_60d": round(volume_expansion, 4),
        "supply_change_14d": round(supply_change_14d, 4),
        "supply_change_30d": round(supply_change_30d, 4),
        "supply_accel": round(supply_accel, 4),
        "momentum_decel": round(momentum_decel, 4),
        "turnover_proxy": round(turnover_proxy, 4),
        "volatility_30d": round(volatility_30, 4),
        "score_margin": round((score - runner_up) / score, 4) if score > 1e-9 else 0.0,
        "steamdt_turnover_rate": steamdt_turnover,
        "steamdt_transaction_count_3d": steamdt_3d_count,
        "detection_mode": "supply+price" if has_varying_supply else "wyckoff_curve",
        **curve_micro,
        **platform,
    }
    return LayoutSignal(
        phase=phase,
        strength=round(strength, 4),
        score=round(score, 4),
        confidence=round(confidence, 4),
        summary=summary,
        evidence=evidence[:6],
        risk_flags=risk_flags[:5],
        metrics=metrics,
        source="rule",
        probabilities=None,
    )


# ---------------------------------------------------------------------------
# 学习式模型接入
# ---------------------------------------------------------------------------

# 缓存已加载的模型，避免每次分析都读盘。键为 (路径, mtime)。
_MODEL_CACHE: dict[str, tuple[float, object]] = {}


def load_phase_model(path: Path | str | None = None):
    """加载学习式阶段模型。文件不存在或损坏时返回 None（调用方退回规则）。"""
    from .config import DATA_DIR

    target = Path(path) if path else DATA_DIR / "phase_model.json"
    try:
        mtime = target.stat().st_mtime
    except OSError:
        return None
    cached = _MODEL_CACHE.get(str(target))
    if cached and abs(cached[0] - mtime) < 1e-6:
        return cached[1]

    try:
        from .phase_model import PhaseModel
    except ImportError:
        _MODEL_CACHE[str(target)] = (mtime, None)
        return None

    model = PhaseModel.load(target)
    _MODEL_CACHE[str(target)] = (mtime, model)
    return model


def learned_layout(
    records: list[MarketRecord],
    model,
    rule_signal: LayoutSignal,
    data_key: str = "",
) -> LayoutSignal:
    """用学习式模型覆盖规则判断，同时保留规则给出的数值指标与风险标记。

    为什么不干脆删掉规则？
      1. 模型文件缺失/损坏时必须能退回，否则整个系统不可用；
      2. 规则算出的 metrics（供给变化、放量倍数等）仍然要展示给用户，
         它们是解释「为什么模型这么判」的依据；
      3. 模型给出低置信度时，规则的分歧本身是有用的信息。
    """
    if model is None or len(records) < 80:
        return rule_signal

    # 训练来源校验：模型必须与当前数据同源才允许使用。
    # 这条比统计阈值更硬——在合成数据上训练的模型拿到真实数据上，
    # 即使特征分布看起来接近，判断也没有任何依据。
    if model.trained_on and data_key and model.trained_on != data_key:
        flagged = dict(rule_signal.metrics)
        flagged["model_ood"] = 1.0
        flagged["model_ood_score"] = 0.0
        return LayoutSignal(
            phase=rule_signal.phase,
            strength=rule_signal.strength,
            score=rule_signal.score,
            confidence=rule_signal.confidence,
            summary=rule_signal.summary,
            evidence=[
                "模型训练数据（{}）与当前数据（{}）不一致，已回退规则判断。".format(
                    model.trained_on, data_key
                ),
                *rule_signal.evidence,
            ][:6],
            risk_flags=rule_signal.risk_flags,
            metrics=flagged,
            source="rule",
            probabilities=None,
        )

    from .phase_model import PHASE_CN, extract_features

    feats = extract_features(sorted(records, key=lambda r: r.date), len(records) - 1)
    if feats is None:
        return rule_signal

    # 分布外检测：模型只在训练数据的特征分布内有效。
    # 实测把训练于 sim_n3.0 的模型直接用在 sample_prices 上时，
    # 所有标的都被判成同一类、置信度全是 0.82——模型在"自信地胡说"。
    # 这种情况必须回退规则，而不是把看似确定的结果交给下游。
    if model.is_out_of_distribution(feats):
        flagged = dict(rule_signal.metrics)
        flagged["model_ood"] = 1.0
        flagged["model_ood_score"] = round(model.ood_score(feats), 3)
        return LayoutSignal(
            phase=rule_signal.phase,
            strength=rule_signal.strength,
            score=rule_signal.score,
            confidence=rule_signal.confidence,
            summary=rule_signal.summary,
            evidence=[
                "当前特征分布与模型训练分布差异过大，已回退规则判断"
                "（模型在此区间不可信，需用同分布数据重新训练）。",
                *rule_signal.evidence,
            ][:6],
            risk_flags=rule_signal.risk_flags,
            metrics=flagged,
            source="rule",
            probabilities=None,
        )

    phase_code, confidence, probs = model.predict(feats)
    phase_cn = PHASE_CN[phase_code]

    # 与规则一致时提高把握（两个独立方法互证），冲突时压低。
    # 这个调整不是拍脑袋：模型和规则用的是同一批特征但不同建模方式，
    # 一致性本身就是一条有效证据；相反时说明样本处于模型训练分布的边缘。
    agree = phase_cn == rule_signal.phase
    adjusted = confidence * (1.0 + 0.12) if agree else confidence * (1.0 - 0.15)
    adjusted = max(0.20, min(0.95, adjusted))

    evidence = list(rule_signal.evidence)
    if agree:
        evidence.insert(0, "学习式模型与规则判断一致，信号得到双重确认。")
    else:
        evidence.insert(
            0,
            "学习式模型判断为「{}」，与规则（{}）不一致，已以模型为准但下调把握。".format(
                phase_cn, rule_signal.phase
            ),
        )

    summaries = {
        "吸筹布局": "供给持续收缩而价格横盘，偏向低位收集筹码，适合等待突破或回踩确认。",
        "拉升进攻": "资金推动价格上行，关注成交能否继续放大以及供给是否转为回流。",
        "派发出货": "价格仍在高位但上攻动能衰减、供给开始回流，避免追高。",
        "砸盘下行": "卖压占优且供给加速释放，优先保护本金和流动性。",
        "震荡观望": "主力意图不清晰，适合小仓观察。",
    }

    metrics = dict(rule_signal.metrics)
    metrics["model_agreement"] = 1.0 if agree else 0.0
    metrics["rule_confidence"] = rule_signal.confidence
    metrics["rule_score"] = rule_signal.score

    return LayoutSignal(
        phase=phase_cn,
        strength=round(min(1.0, adjusted), 4),
        score=rule_signal.score,
        confidence=round(adjusted, 4),
        summary=summaries.get(phase_cn, rule_signal.summary),
        evidence=evidence[:6],
        risk_flags=rule_signal.risk_flags,
        metrics=metrics,
        source="learned",
        probabilities=probs,
    )
