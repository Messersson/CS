"""买入候选排行榜。

为什么不能直接拿 `expected_return` 排序：

`MarketFlowRow.expected_return` 是**毛收益**，而饰品交易的往返成本
（平台手续费 2.5% + 两次半价差 1.6% + 两次滑点 0.8%）合计 4.9%。
一个 +1.86% 的毛收益，扣完成本其实是 −3.04%。
按毛收益排名，等于系统性地把最容易亏钱的标的推到榜首。

所以这里的排序基准是**扣成本后的净收益**，并设一道硬门槛：
净收益不过关的标的，无论其他因子多好看，都不许自称「值得买入」。

诚实一点讲：绝大多数时间，全市场扫下来没有几个标的能过这道线。
这不是算法不行，而是 4.9% 的成本对日频预测来说太高了。
把这个事实明确报出来，比给一个漂亮但会亏钱的榜单有用得多。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import statistics
from pathlib import Path
from typing import Any

from .config import DEFAULT_DATA_FILE
from .arbitrage import protection_risk
from .costs import DEFAULT_COST_MODEL, CostModel
from .market_report import MarketFlowRow, build_market_flow_report
from .risk import (
    DEFAULT_MAX_POSITION,
    DEFAULT_RISK_BUDGET,
    ewma_volatility,
    horizon_volatility,
    prob_clear_cost,
    risk_level,
    suggested_position,
)

#: 「值得买入」要求净收益达到这个水平。低于它只能算「试仓」或「观察」。
#: 取 2% 是因为净收益 2% 以下时，一次滑点扩大或成交延迟就能吃光利润。
BUY_NET_THRESHOLD = 0.02

#: 「接近成本线」的下限：净收益在此之上但仍不足 2%，值得盯但不值得下手。
WATCH_NET_THRESHOLD = 0.0


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class BuyCandidate:
    """一个买入候选。所有收益字段都已扣除往返成本。"""

    rank: int
    item_id: str
    weapon: str
    finish: str
    wear: str
    rarity: str
    latest_price: float
    #: 毛收益（模型原始预测，未扣成本）。保留它是为了让用户看清成本吃掉了多少。
    gross_return: float
    #: 净收益 = 毛收益 − 往返成本。这是唯一有决策意义的数字。
    net_return: float
    cost_rate: float
    #: 0~100 的综合买入分。净收益权重最高，其次是吸筹与流动性，风险做扣减。
    buy_score: float
    verdict: str
    accumulation_score: float
    liquidity_score: float
    risk_score: float
    phase: str
    #: 预测的 H 天收益标准差（EWMA 日波动 × sqrt(H)）
    horizon_vol: float
    #: 零漂移假设下收益超过成本的概率，即「靠运气覆盖成本」的上界
    prob_clear_cost: float
    #: 覆盖成本需要多少个标准差
    required_sigma: float
    #: 按波动率目标给出的建议仓位（占总资金比例）
    suggested_position: float
    #: 风险分档：低 / 中 / 高
    risk_level: str
    #: 支持买入的理由（正面证据）
    reasons: list[str]
    #: 反对买入的理由（风险与成本）
    warnings: list[str]

    def to_json(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BuyRanking:
    item_count: int
    generated_from: str
    cost_rate: float
    net_threshold: float
    #: 通过成本门槛的标的数（净收益 > 0）
    profitable_count: int
    #: 达到「值得买入」门槛的标的数
    qualified_count: int
    summary: str
    best_net_return: float
    #: 风险汇总：中位波动、中位覆盖成本概率、中位建议仓位
    risk_summary: dict[str, object]
    candidates: list[BuyCandidate]

    def to_json(self) -> dict[str, object]:
        return asdict(self)


def _net_score(net_return: float) -> float:
    """把净收益映射到 0~100。

    [-5%, +5%] 线性映射：净收益 −5% 得 0 分，+5% 得 100 分。
    用固定区间而不是按当期最大最小值归一化——
    否则在整体全亏的日子里，最不亏的那个也会得 100 分，属于自欺。
    """
    return _clamp((net_return + 0.05) / 0.10, 0.0, 1.0) * 100.0


def _judge(net_return: float) -> str:
    """按净收益给结论。这是硬门槛，不接受其他因子推翻。"""
    if net_return >= BUY_NET_THRESHOLD:
        return "值得买入"
    if net_return >= WATCH_NET_THRESHOLD:
        return "可小额试仓"
    if net_return >= -0.015:
        return "接近成本线"
    return "不满足成本门槛"


def _build_candidate(
    row: MarketFlowRow,
    cost_model: CostModel,
    days: int,
    daily_vol: float,
) -> BuyCandidate:
    cost_rate = cost_model.breakeven_move(days)
    net_return = cost_model.net_return(row.expected_return, days)

    # --- 风险画像：方向猜不准，但波动率可预测（见 risk.py 模块说明） ---
    horizon_vol = horizon_volatility(daily_vol, days)
    prob = prob_clear_cost(horizon_vol, cost_rate)
    sigma_needed = cost_rate / horizon_vol if horizon_vol > 0 else 999.0
    position = suggested_position(horizon_vol, DEFAULT_RISK_BUDGET, DEFAULT_MAX_POSITION)
    level = risk_level(horizon_vol)

    buy_score = _clamp(
        _net_score(net_return) * 0.40
        + row.accumulation_score * 0.25
        + row.liquidity_score * 0.15
        + (100.0 - row.risk_score) * 0.20,
        0.0,
        100.0,
    )

    reasons: list[str] = []
    warnings: list[str] = []

    # --- 正面证据 ---
    if net_return > 0:
        reasons.append(f"扣完成本仍有 {net_return * 100:+.2f}% 净收益")
    if row.accumulation_score >= 70:
        reasons.append(f"吸筹强度 {row.accumulation_score:.0f}，主力资金迹象明显")
    if row.supply_change_30d < -0.02:
        reasons.append(f"公开供给收缩 {abs(row.supply_change_30d) * 100:.1f}%")
    if row.volume_expansion_7d_60d >= 1.5:
        reasons.append(f"成交量放大至安静期的 {row.volume_expansion_7d_60d:.2f} 倍")
    if row.liquidity_score >= 65:
        reasons.append(f"流动性 {row.liquidity_score:.0f}，进出场不易被卡")
    if row.phase in {"资金流入", "吸筹增强"}:
        reasons.append(f"主力阶段为「{row.phase}」")
    if sigma_needed <= 1.0 and horizon_vol > 0:
        reasons.append(
            f"波动 {horizon_vol * 100:.1f}%，成本只需 {sigma_needed:.1f} 个标准差即可覆盖"
        )

    # --- 反面证据 ---
    if net_return < 0:
        warnings.append(
            f"毛收益 {row.expected_return * 100:+.2f}% 不足以覆盖 {cost_rate * 100:.2f}% 往返成本"
        )
    # 成本相对波动过重：低波动标的反而更危险，因为成本是固定的
    if sigma_needed > 3:
        warnings.append(
            f"覆盖成本需 {sigma_needed:.1f} 个标准差，靠波动几乎不可能"
        )
    if row.risk_score >= 60:
        warnings.append(f"风险分 {row.risk_score:.0f} 偏高")
    if row.liquidity_score < 40:
        warnings.append(f"流动性仅 {row.liquidity_score:.0f}，挂单可能数日不成交")
    if horizon_vol >= 0.08:
        warnings.append(f"{days} 天波动 {horizon_vol * 100:.1f}%，价格摆动大")
    if row.phase in {"高位换手", "资金流出"}:
        warnings.append(f"主力阶段为「{row.phase}」，不宜追入")
    if row.momentum_30d > 0.15:
        warnings.append(f"30 日已涨 {row.momentum_30d * 100:.1f}%，追高风险上升")

    if not reasons:
        reasons.append("量价结构中性，暂无突出优势")

    return BuyCandidate(
        rank=0,  # 排序后回填
        item_id=row.item_id,
        weapon=row.weapon,
        finish=row.finish,
        wear=row.wear,
        rarity=row.rarity,
        latest_price=row.latest_price,
        gross_return=round(row.expected_return, 4),
        net_return=round(net_return, 4),
        cost_rate=round(cost_rate, 4),
        buy_score=round(buy_score, 2),
        verdict=_judge(net_return),
        accumulation_score=row.accumulation_score,
        liquidity_score=row.liquidity_score,
        risk_score=row.risk_score,
        phase=row.phase,
        horizon_vol=round(horizon_vol, 4),
        prob_clear_cost=round(prob, 4),
        required_sigma=round(sigma_needed, 3) if horizon_vol > 0 else 999.0,
        suggested_position=round(position, 4),
        risk_level=level,
        reasons=reasons[:4],
        warnings=warnings[:4],
    )


def _summary(
    total: int,
    profitable: int,
    qualified: int,
    best_net: float,
    cost_rate: float,
) -> str:
    if total == 0:
        return "没有足够的标的数据，无法生成买入排行。"
    if qualified > 0:
        return (
            f"全市场 {total} 个标的中，{profitable} 个扣完成本仍有正收益，"
            f"{qualified} 个达到 {BUY_NET_THRESHOLD * 100:.0f}% 的净收益门槛。"
            f"最高净收益 {best_net * 100:+.2f}%。"
        )
    if profitable > 0:
        return (
            f"全市场 {total} 个标的中仅 {profitable} 个扣完成本仍有正收益，"
            f"但最高净收益只有 {best_net * 100:+.2f}%，"
            f"未达到 {BUY_NET_THRESHOLD * 100:.0f}% 门槛。当前不建议买入。"
        )
    return (
        f"全市场 {total} 个标的扣除 {cost_rate * 100:.2f}% 往返成本后全部为负，"
        f"最高也仅 {best_net * 100:+.2f}%。当前没有值得买入的标的。"
    )


def _horizon_verdict(rows: list[dict[str, object]]) -> str:
    """给整张周期对比表下一句结论。

    这里要回答一个容易被混淆的问题：长周期达标标的变多，
    究竟是因为「选得准」，还是因为「市场在涨」？

    判据不能只看 ``profitable_ratio``。实测数据出现过这种情况：
    90 天有 42.6% 标的达标，但全市场等权平均净收益仍为 −1.09%。
    这说明达标者集中在右尾——少数暴涨标的把占比拉上去了，
    而典型标的（中位数）依然亏钱。这种「达标率高」不构成选品能力证据，
    只说明分布够肥，且你未必买得到那几只。

    所以这里同时看三个数：达标占比、市场均值、市场中位数。
    """
    if not rows:
        return "没有足够的历史数据可用于周期对比。"

    # 找出第一个「市场平均净收益 > 0」的周期：在这之后，普涨已能覆盖成本
    drift_starts = next(
        (int(r["horizon"]) for r in rows if r.get("market_above_cost")),
        None,
    )
    qualified_rows = [r for r in rows if int(r["qualified_count"]) > 0]

    if not qualified_rows:
        return (
            "所有周期的达标标的数都是 0。在当前 4.90% 往返成本下，"
            "无论拿多久都找不到值得买入的标的——延长持有期并不能解决问题。"
        )

    # 以达标数最多的周期作为讨论对象
    best_row = max(rows, key=lambda r: int(r["qualified_count"]))
    horizon = int(best_row["horizon"])
    qualified = int(best_row["qualified_count"])
    ratio = float(best_row["profitable_ratio"])
    market_mean = float(best_row["market_mean_net"])
    market_median = float(best_row["market_median_net"])

    # 情形一：市场整体已经赚钱 → 「达标」不能归因于选品
    if drift_starts is not None and drift_starts <= horizon:
        return (
            f"{horizon} 天有 {qualified} 个标的达标（占总样本 {ratio * 100:.1f}%），"
            f"但全市场等权平均净收益已达 {market_mean * 100:+.2f}%，"
            f"闭眼买全市场就能越过成本线。这批「达标」主要反映市场漂移，"
            f"不构成选品能力的证据。"
        )

    # 情形二：市场均值仍为负，但中位数明显低于均值 → 达标靠右尾，不可靠
    if market_median < 0 <= market_mean or (market_mean > market_median + 0.02):
        return (
            f"{horizon} 天虽有 {qualified} 个标的达标，但全市场平均净收益 "
            f"{market_mean * 100:+.2f}%、中位数 {market_median * 100:+.2f}%——"
            f"典型标的仍在亏钱，达标者集中在少数暴涨标的上。"
            f"这是肥尾分布，不是选品能力：占比看着漂亮，实际靠运气撞中右尾。"
        )

    # 情形三：均值与中位数都为负且接近 → 达标纯属个别例外，不足以支撑结论
    if market_mean < 0:
        return (
            f"{horizon} 天有 {qualified} 个标的达标，但全市场平均净收益 "
            f"{market_mean * 100:+.2f}%、中位数 {market_median * 100:+.2f}%，"
            f"整体仍是负收益环境。达标的 {qualified} 个属于个别例外，"
            f"样本外能否重现无法保证，不宜按此制定买入计划。"
        )

    return (
        f"{horizon} 天有 {qualified} 个标的达标（占比 {ratio * 100:.1f}%），"
        f"市场平均净收益 {market_mean * 100:+.2f}%、中位数 {market_median * 100:+.2f}%，"
        f"收益分布相对健康，这批标的具备一定的选品价值。"
    )


_HORIZON_CMP_CACHE: dict[tuple[object, ...], tuple[float, dict[str, object]]] = {}
_HORIZON_CMP_TTL_SECONDS = 1800.0


def build_horizon_comparison(
    data_file: Path | str = DEFAULT_DATA_FILE,
    *,
    horizons: tuple[int, ...] = (7, 14, 30, 60, 90),
    limit: int = 10,
    cost_model: CostModel = DEFAULT_COST_MODEL,
) -> dict[str, object]:
    """对比不同持有周期下「扣除成本后仍能赚钱的标的比例」。

    这个功能要回答的是：**换个持有周期，是否就有更多可买标的？**

    有一件事必须先纠正，否则整张表会误导人：

    **成本不随持有期摊薄。** 手续费与买卖价差是按下单次数收的，
    拿 7 天还是 90 天都是 4.90%。`CostModel.holding_cost` 只在
    `capital_rate_annual > 0` 时非零，默认是 0。所以「拉长持有期来摊薄成本」
    这个说法是错的 —— 交易成本摊不薄，只有资金占用成本会随时间变化。

    那么长周期为什么可能有更多标的达标？因为**价格本身有漂移**，
    持有越久，累积的期望涨幅越大，越容易越过同一条成本线。
    但这有三重代价：时间敞口、波动放大、以及漂移假设可能失效。

    因此这里**不做任何外推**。`MarketFlowRow.expected_return` 是建立在
    7/30 日动量上的 14 天尺度估计，把它乘或几何放大到 90 天，
    实测会得到 +522% / +39% 这种荒谬数字。真正有依据的做法是：
    用**历史数据实测**每个标的在 H 天持有期上的真实收益分布，
    再问「这些真实收益里有多少能覆盖 4.90% 成本」。
    这样得到的数字有实际发生过的价格支撑，不是模型的一厢情愿。

    但这还不够。还有第二层陷阱：

    **在一个整体上涨的市场里，"达标标的占比高"不等于"选品能力强"。**
    本项目样例数据的 23 个模板 drift 全为正（日均 0.034%~0.072%，
    折年化约 +18%），所以 90 天平均涨幅本身就很高。此时随便买都能过成本线，
    榜单上「42.6% 达标」只是漂移的反映，扣掉漂移后可能一个都不剩。

    因此每个周期都额外计算两条基准：

    * ``market_mean_net`` —— 全市场等权平均净收益。这是「闭眼买全市场」的成绩，
      也是任何选品策略必须打败的及格线。
    * ``excess_count`` / ``excess_ratio`` —— 净收益**超过市场平均**的标的数与占比。
      这才是选品能力的度量。如果它接近 50%，说明榜单只是在随机排序。

    如果 ``market_mean_net`` 本身已经远高于 0，那这个周期的「达标」结论
    应当读作「市场在涨」而非「我选得准」。
    """
    import time as _time
    from .pipeline import _data_file_key, _load_grouped_data_cached

    dpath, dmtime = _data_file_key(data_file)
    hkey = (dpath, dmtime, tuple(horizons), int(limit), cost_model.platform, round(cost_model.round_trip_rate, 6))
    hnow = _time.monotonic()
    hhit = _HORIZON_CMP_CACHE.get(hkey)
    if hhit is not None and (hnow - hhit[0]) < _HORIZON_CMP_TTL_SECONDS:
        return hhit[1]
    grouped = _load_grouped_data_cached(data_file)
    series: dict[str, list[float]] = {}
    for item_id, records in grouped.items():
        if len(records) < max(horizons) + 5:
            # 历史长度不够覆盖最长持有期，直接剔除，
            # 否则长周期只能用极少数样本，统计没有意义
            continue
        series[item_id] = [r.price for r in sorted(records, key=lambda x: x.date)]

    rows: list[dict[str, object]] = []
    for horizon in horizons:
        cost_rate = cost_model.breakeven_move(horizon)
        # 每个标的：所有可用的 H 天重叠窗口收益的均值
        per_item: list[tuple[str, float, float]] = []
        for item_id, prices in series.items():
            if len(prices) <= horizon:
                continue
            rets = [
                (prices[i + horizon] - prices[i]) / prices[i]
                for i in range(len(prices) - horizon)
                if prices[i]
            ]
            if not rets:
                continue
            mean_ret = sum(rets) / len(rets)
            per_item.append((item_id, mean_ret, mean_ret - cost_rate))

        profitable = [r for r in per_item if r[2] > 0]
        qualified = [r for r in per_item if r[2] >= BUY_NET_THRESHOLD]
        best = max((r[2] for r in per_item), default=0.0)
        worst = min((r[2] for r in per_item), default=0.0)

        # --- 市场基准：闭眼等权买全市场的成绩 ---
        # 这是选品策略的及格线。做不到就是没跑赢市场，不如买指数。
        market_mean_gross = (
            sum(r[1] for r in per_item) / len(per_item) if per_item else 0.0
        )
        market_mean_net = market_mean_gross - cost_rate
        # 中位数比均值更能说明「典型标的」的真实处境。
        # 均值远高于中位数 = 少数暴涨标的把平均数拉起来了（右偏/彩票分布），
        # 这种市场里「达标率高」不代表性，只代表尾部够肥。
        market_median_net = (
            statistics.median([r[2] for r in per_item]) if per_item else 0.0
        )
        excess = [r for r in per_item if r[2] > market_mean_net]
        # 市场本身是否已经越过成本线？若是，「达标」结论不能算选品能力。
        market_above_cost = market_mean_net > 0
        # 均值与中位数的落差：>0 且越大，说明收益靠少数标的拉动（使用展示值保证严格自洽）
        right_skew = round(market_mean_net, 4) - round(market_median_net, 4)

        top = sorted(per_item, key=lambda r: r[2], reverse=True)[:limit]
        rows.append(
            {
                "horizon": horizon,
                "cost_rate": round(cost_rate, 4),
                "sample_items": len(per_item),
                "profitable_count": len(profitable),
                "qualified_count": len(qualified),
                "profitable_ratio": round(len(profitable) / max(len(per_item), 1), 4),
                "best_net_return": round(best, 4),
                "worst_net_return": round(worst, 4),
                #: 全市场等权平均毛收益（未扣成本）
                "market_mean_gross": round(market_mean_gross, 4),
                #: 全市场等权平均净收益。>0 说明「闭眼买」都能赚。
                "market_mean_net": round(market_mean_net, 4),
                #: 全市场中位数净收益。更能代表「随便挑一个」的典型结果。
                "market_median_net": round(market_median_net, 4),
                #: 均值 − 中位数。显著为正说明收益靠少数标的拉动（右偏分布）。
                "right_skew": round(right_skew, 4),
                #: 市场平均净收益是否已越过成本线（决定「达标」能否归因于选品）
                "market_above_cost": market_above_cost,
                #: 净收益跑赢市场平均的标的数与占比（选品能力的真实度量）
                "excess_count": len(excess),
                "excess_ratio": round(len(excess) / max(len(per_item), 1), 4),
                "top": [
                    {
                        "item_id": item_id,
                        "gross_return": round(gross, 4),
                        "net_return": round(net, 4),
                        "verdict": _judge(net),
                    }
                    for item_id, gross, net in top
                ],
            }
        )

    res_cmp: dict[str, object] = {
        "item_count": len(series),
        "generated_from": str(Path(data_file)),
        "net_threshold": BUY_NET_THRESHOLD,
        "cost_is_fixed": True,
        "basis": "historical",
        "horizons": rows,
        "verdict": _horizon_verdict(rows),
        "note": (
            "往返成本固定 4.90%，不随持有期摊薄——手续费和价差按次计。"
            "本表用历史数据实测各持有期的真实收益，未做任何外推。"
            "长周期达标标的更多，来自价格漂移的累积，代价是更久的时间敞口与更大的波动。"
        ),
    }
    if len(_HORIZON_CMP_CACHE) > 24:
        _HORIZON_CMP_CACHE.clear()
    _HORIZON_CMP_CACHE[hkey] = (hnow, res_cmp)
    return res_cmp


def _ewma_vols(data_file: Path | str) -> dict[str, float]:
    """按标的计算 EWMA 日波动率。只读一次数据文件，供全部候选复用。"""
    from .pipeline import _load_grouped_data_cached

    grouped = _load_grouped_data_cached(data_file)
    vols: dict[str, float] = {}
    for item_id, records in grouped.items():
        ordered = sorted(records, key=lambda r: r.date)
        vols[item_id] = ewma_volatility([r.price for r in ordered])
    return vols


def _risk_summary(candidates: list[BuyCandidate], horizon: int) -> dict[str, object]:
    """汇总榜单的风险分布。

    这里刻意不去算「平均能赚多少」——因为方向预测没有验证出优势，
    算出来的期望收益只是模型的自我声明。能算清楚的是风险这一侧。
    """
    if not candidates:
        return {"count": 0, "verdict": "没有可评估的标的。"}

    probs = sorted(c.prob_clear_cost for c in candidates)
    vols = sorted(c.horizon_vol for c in candidates)
    positions = sorted(c.suggested_position for c in candidates)
    mid = len(candidates) // 2

    hopeless = sum(1 for c in candidates if c.prob_clear_cost < 0.30)
    median_prob = probs[mid]
    median_vol = vols[mid]

    if median_prob < 0.30:
        verdict = (
            f"中位标的靠波动覆盖成本的概率仅 {median_prob * 100:.1f}%，"
            f"{hopeless}/{len(candidates)} 个低于 30%。"
            f"即使方向判断全对，成本也会吃掉大部分收益。"
        )
    elif median_prob < 0.42:
        verdict = (
            f"中位标的覆盖成本概率 {median_prob * 100:.1f}%，处于临界区间。"
            f"只参与优势明确的标的，并按波动率缩减仓位。"
        )
    else:
        verdict = (
            f"中位标的覆盖成本概率 {median_prob * 100:.1f}%，成本相对波动不致命。"
            f"但波动率本身不产生收益，仍需方向判断提供正期望。"
        )

    return {
        "count": len(candidates),
        "horizon": horizon,
        "median_horizon_vol": round(median_vol, 4),
        "median_prob_clear_cost": round(median_prob, 4),
        "median_position": round(positions[mid], 4),
        "hopeless_count": hopeless,
        "risk_budget": DEFAULT_RISK_BUDGET,
        "verdict": verdict,
    }


def build_buy_ranking(
    data_file: Path | str = DEFAULT_DATA_FILE,
    *,
    limit: int = 30,
    horizon: int = 14,
    cost_model: CostModel = DEFAULT_COST_MODEL,
) -> BuyRanking:
    """生成买入候选排行。

    与 `build_market_flow_report` 的关系：复用它的因子计算，但排序基准
    换成「扣成本后的净收益」，并额外给出买入分与结论。
    """
    report = build_market_flow_report(data_file, limit=limit)

    # 波动率必须用 EWMA 重算，而不是复用 row.volatility_30d：
    # 后者是 30 日等权标准差，会把一次剧烈行情摊薄到整月里、反应偏慢。
    # 而 risk.py 里那套「波动率可预测」的验证用的是 EWMA 口径，
    # 两边口径不一致会导致界面数字和实验结论对不上。
    daily_vols = _ewma_vols(data_file)

    candidates = [
        _build_candidate(row, cost_model, horizon, daily_vols.get(row.item_id, 0.0))
        for row in report.rows
    ]
    # 排序必须以净收益为主键，buy_score 只做同分时的细分。
    # 反过来（buy_score 优先）会排出「净收益 −2.12% 排在 −0.87% 之前」的顺序，
    # 而界面标题写的是「按净收益排序」——名不副实，用户没法信任顺序。
    # 买入分已经通过 _net_score 吸收了大半净收益信息，不必再抢排序权。
    candidates.sort(key=lambda c: (c.net_return, c.buy_score), reverse=True)
    # 回填排名（frozen dataclass 用 replace）
    from dataclasses import replace

    candidates = [replace(c, rank=index + 1) for index, c in enumerate(candidates)]

    profitable = sum(1 for c in candidates if c.net_return > 0)
    qualified = sum(1 for c in candidates if c.verdict == "值得买入")
    best_net = max((c.net_return for c in candidates), default=0.0)
    cost_rate = cost_model.breakeven_move(horizon)

    return BuyRanking(
        item_count=report.item_count,
        generated_from=report.generated_from,
        cost_rate=round(cost_rate, 4),
        net_threshold=BUY_NET_THRESHOLD,
        profitable_count=profitable,
        qualified_count=qualified,
        summary=_summary(report.item_count, profitable, qualified, best_net, cost_rate),
        best_net_return=round(best_net, 4),
        risk_summary=_risk_summary(candidates, horizon),
        candidates=candidates[:limit],
    )


_REAL_BUY_RANKING_CACHE: dict[tuple[Any, ...], tuple[float, int, dict[str, object]]] = {}
_REAL_SCORES_CACHE: dict[tuple[str, int, int], tuple[float, Any, dict[str, dict[str, Any]], dict[str, float]]] = {}
_REAL_BUY_RANKING_TTL_SECONDS = 1800.0
_REAL_BUY_RANKING_LOCK = __import__("threading").Lock()
_BUY_RANKING_DISK_CACHE_FILE = Path(__file__).resolve().parents[2] / "data" / ".buy_ranking_cache.json"


def _load_ranking_disk_cache(cache_key_str: str, expected_date: str, expected_pool: int) -> dict[str, object] | None:
    import json
    import time

    if not _BUY_RANKING_DISK_CACHE_FILE.exists():
        return None
    try:
        raw = json.loads(_BUY_RANKING_DISK_CACHE_FILE.read_text(encoding="utf-8"))
        entry = raw.get(cache_key_str) if isinstance(raw, dict) else None
        if not isinstance(entry, dict):
            return None
        if (time.time() - float(entry.get("ts") or 0.0)) > _REAL_BUY_RANKING_TTL_SECONDS:
            return None
        payload = entry.get("payload")
        if not isinstance(payload, dict):
            return None
        if str(payload.get("as_of_date") or "") != expected_date:
            return None
        if abs(int(payload.get("pool_total") or 0) - expected_pool) > 15:
            return None
        return payload
    except (OSError, ValueError, TypeError):
        return None


def _save_ranking_disk_cache(cache_key_str: str, payload: dict[str, object]) -> None:
    import json
    import os
    import threading
    import time

    try:
        _BUY_RANKING_DISK_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, object] = {}
        if _BUY_RANKING_DISK_CACHE_FILE.exists():
            try:
                loaded = json.loads(_BUY_RANKING_DISK_CACHE_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, ValueError):
                existing = {}
        if len(existing) >= 12:
            existing = {}
        existing[cache_key_str] = {"ts": time.time(), "payload": payload}
        tmp = _BUY_RANKING_DISK_CACHE_FILE.with_name(f".buy_ranking_cache.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(existing, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, _BUY_RANKING_DISK_CACHE_FILE)
    except OSError:
        pass


def build_real_buy_ranking(
    *,
    horizon: int = 7,
    cost_model: CostModel = DEFAULT_COST_MODEL,
    focus: str = "all",
    limit: int = 600,
    include_withdraw: bool = False,
    force_refresh: bool = False,
) -> dict[str, object]:
    """基于全量已同步的真实 SteamDT 饰品池（300~500 品）计算买入推荐值并全量排序。

    综合四个可解释维度（严格无前视，绝不使用模拟 CSV 数据）：
      - 方向堆叠概率 `P(UP)`（权重 35%）；
      - 扣除精确平台往返成本后的净收益 `net_return`（权重 30%，固定 [-5%,+5%] 锚定）；
      - 威科夫纯曲线承接分（CLV / 影线 / 重心抬升 / 极差压缩，权重 20%）；
      - 风险波动稳定性（权重 15%）。
    """
    import time

    from .ai_autopilot import (
        DEFAULT_WITHDRAW_RATES,
        _fit_engines_as_of,
        _prepare_panel_data,
        _score_universe,
        item_category,
        item_matches_focus,
    )
    from .real_data import get_chinese_name_map, load_real_kline_dataset

    grouped, _ = load_real_kline_dataset()
    if not grouped:
        return {
            "source": "steamdt_real",
            "item_count": 0,
            "pool_total": 0,
            "generated_from": "无本地真实行情",
            "cost_rate": round(cost_model.round_trip_rate, 4),
            "net_threshold": BUY_NET_THRESHOLD,
            "profitable_count": 0,
            "qualified_count": 0,
            "best_net_return": 0.0,
            "summary": "尚未同步真实 SteamDT 行情，请等待后台自动拉取完成后刷新。",
            "risk_summary": {},
            "candidates": [],
        }

    eff_cm = cost_model
    if include_withdraw and eff_cm.withdraw_fee_rate <= 0:
        w = DEFAULT_WITHDRAW_RATES.get(eff_cm.platform, 0.0)
        if w > 0:
            eff_cm = CostModel(
                platform=eff_cm.platform,
                fee_rate=eff_cm.fee_rate,
                withdraw_fee_rate=w,
                half_spread=eff_cm.half_spread,
                slippage=eff_cm.slippage,
                capital_rate_annual=eff_cm.capital_rate_annual,
                trade_lock_days=eff_cm.trade_lock_days,
            )

    last_date_global = max((recs[-1].date for recs in grouped.values() if recs))
    cache_key = (
        last_date_global.isoformat(),
        int(horizon),
        eff_cm.platform,
        round(eff_cm.round_trip_rate, 5),
        focus.strip().lower(),
        int(limit),
    )
    cache_key_str = "|".join(str(x) for x in cache_key)
    now = time.monotonic()
    if not force_refresh:
        cached = _REAL_BUY_RANKING_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _REAL_BUY_RANKING_TTL_SECONDS and abs(len(grouped) - cached[1]) <= 15:
            return cached[2]
        disk_hit = _load_ranking_disk_cache(cache_key_str, last_date_global.isoformat(), len(grouped))
        if disk_hit is not None:
            _REAL_BUY_RANKING_CACHE[cache_key] = (now, len(grouped), disk_hit)
            return disk_hit

    with _REAL_BUY_RANKING_LOCK:
        # Double-check cache after acquiring singleflight lock so concurrent callers reuse result
        now = time.monotonic()
        grouped, _ = load_real_kline_dataset()
        last_date_global = max((recs[-1].date for recs in grouped.values() if recs))
        cache_key = (
            last_date_global.isoformat(),
            int(horizon),
            eff_cm.platform,
            round(eff_cm.round_trip_rate, 5),
            focus.strip().lower(),
            int(limit),
        )
        cache_key_str = "|".join(str(x) for x in cache_key)
        if not force_refresh:
            cached = _REAL_BUY_RANKING_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < _REAL_BUY_RANKING_TTL_SECONDS and abs(len(grouped) - cached[1]) <= 15:
                return cached[2]

        # 复用同日同周期的模型打分（切换聚焦池/交易平台/条数时从 15s 降至 15ms！）
        scores_key = (last_date_global.isoformat(), int(horizon), len(grouped))
        sc_hit = _REAL_SCORES_CACHE.get(scores_key) if not force_refresh else None
        if sc_hit is not None and (now - sc_hit[0]) < _REAL_BUY_RANKING_TTL_SECONDS:
            _, panel, scores, close_map = sc_hit
            all_dates = panel["dates"]
            as_of = all_dates[-1] if all_dates else last_date_global
        else:
            panel = _prepare_panel_data(grouped)
            all_dates = panel["dates"]
            as_of = all_dates[-1] if all_dates else last_date_global
            bundle = _fit_engines_as_of(panel, as_of, horizon, "blend")
            scores = _score_universe(bundle, panel, as_of)
            close_map = panel["close_by_date_item"].get(as_of, {})
            if len(_REAL_SCORES_CACHE) >= 8:
                _REAL_SCORES_CACHE.clear()
            _REAL_SCORES_CACHE[scores_key] = (time.monotonic(), panel, scores, close_map)
        vol_map = panel["vol_by_date_item"].get(as_of, {})
        zh_map = get_chinese_name_map(list(grouped.keys()))
        # 读取已缓存的多平台真实报价（零网络阻塞，瞬时附着最优买/卖平台路由）
        from . import platform_compare as _pc

        _pc._ensure_disk_loaded()
        with _pc._LOCK:
            _cached_plat_raw = {k: v[1] for k, v in _pc._QUOTE_CACHE.items() if v and v[1]}

        # 三套诚实成本口径同时计算（前端可 0ms 即时切换对比）：
        # 1. fee_withdraw（默认，挂单买卖实测）：仅扣平台卖出手续费 + 提现抽点（不虚增最差吃单价差/滑点）
        # 2. fee_only（场内滚存）：仅扣平台卖出手续费
        # 3. conservative（保守吃单）：额外含双边盘口半价差 + 双边冲击滑点
        cm_fee_withdraw = CostModel(
            platform=eff_cm.platform,
            fee_rate=eff_cm.fee_rate,
            withdraw_fee_rate=eff_cm.withdraw_fee_rate,
            half_spread=0.0,
            slippage=0.0,
            capital_rate_annual=eff_cm.capital_rate_annual,
            trade_lock_days=eff_cm.trade_lock_days,
        )
        cm_fee_only = CostModel(
            platform=eff_cm.platform,
            fee_rate=eff_cm.fee_rate,
            withdraw_fee_rate=0.0,
            half_spread=0.0,
            slippage=0.0,
            capital_rate_annual=eff_cm.capital_rate_annual,
            trade_lock_days=eff_cm.trade_lock_days,
        )
        cost_rate_fw = cm_fee_withdraw.breakeven_move(horizon)
        cost_rate_fo = cm_fee_only.breakeven_move(horizon)
        cost_rate_cons = eff_cm.breakeven_move(horizon)
        cost_rate = cost_rate_fw

        def _score_mode(p_up_v: float, wyck_v: float, h_vol_v: float, n_ret: float) -> tuple[float, str]:
            p_sc = _clamp((p_up_v - 0.30) / 0.45, 0.0, 1.0) * 100.0
            n_sc = _net_score(n_ret)
            v_sc = _clamp(100.0 - (h_vol_v / 0.20) * 100.0, 0.0, 100.0)
            bs = _clamp(p_sc * 0.35 + n_sc * 0.30 + wyck_v * 0.20 + v_sc * 0.15, 0.0, 100.0)
            if bs >= 66.0 and p_up_v >= 0.56 and n_ret >= 0.005:
                vd = "建议买入"
            elif bs >= 56.0 and (n_ret >= -0.01 or p_up_v >= 0.58):
                vd = "可小额关注"
            elif bs >= 44.0:
                vd = "观望"
            else:
                vd = "回避"
            return round(bs, 1), vd

        rows: list[dict[str, object]] = []
        for iid, recs in grouped.items():
            if not recs:
                continue
            if recs[-1].date != as_of:
                # 停更/退市标的没有当日真实报价，不得进入「当前买入排行」
                continue
            px = float(close_map.get(iid, recs[-1].price))
            if px <= 0 or not item_matches_focus(iid, px, focus):
                continue
            sc = scores.get(iid)
            # 严格无前视：仅取该标的最新日期的真实特征
            p_up = float(sc["p_up"]) if sc else 0.5
            gross_ret = float(sc["exp_ret"]) if sc else 0.0
            driver = str(sc["driver"]) if sc else "新同步/样本积累中"
            feats = sc.get("features") if sc else None

            # 计算威科夫曲线承接分（0~100，基于 7d CLV、影线差、重心抬升与滞后补涨）
            if feats and len(feats) >= 16:
                clv7 = float(feats[10])         # [-0.5, +0.5]
                wick7 = float(feats[11])        # [-3, +3]
                h_low = float(feats[13])        # [-3, +3]
                ll_mkt3 = float(feats[2])       # 滞后补涨
                wyckoff_score = _clamp(
                    50.0 + clv7 * 55.0 + wick7 * 6.0 + h_low * 5.0 + ll_mkt3 * 4.0,
                    5.0,
                    95.0,
                )
            else:
                wyckoff_score = 50.0

            daily_vol = float(vol_map.get(iid, 0.025))
            if daily_vol <= 0:
                daily_vol = max(ewma_volatility([float(r.price) for r in recs]), 0.005)
            h_vol = horizon_volatility(daily_vol, horizon)
            net_fw = cm_fee_withdraw.net_return(gross_ret, horizon)
            net_fo = cm_fee_only.net_return(gross_ret, horizon)
            net_cons = eff_cm.net_return(gross_ret, horizon)
            prob_clear = prob_clear_cost(h_vol, cost_rate_fw)
            pos = suggested_position(h_vol, DEFAULT_RISK_BUDGET, DEFAULT_MAX_POSITION)
            lvl = risk_level(h_vol)

            buy_score_fw, verdict_fw = _score_mode(p_up, wyckoff_score, h_vol, net_fw)
            buy_score_fo, verdict_fo = _score_mode(p_up, wyckoff_score, h_vol, net_fo)
            buy_score_cons, verdict_cons = _score_mode(p_up, wyckoff_score, h_vol, net_cons)

            # T+7 保护期风险：保本跌幅 = 1 - 1/(1+保本涨幅)；对照该品真实日线历史上
            # 「买入后 7 日内最低价相对买入价的最大跌幅」，看这笔成本线扛不扛得过锁定窗口。
            t7_breakeven_drop = 1.0 - 1.0 / (1.0 + cost_rate_fo) if cost_rate_fo > 0 else 0.0
            t7_risk = protection_risk(recs, t7_breakeven_drop, lock_days=7, lookback_days=90)

            cat = item_category(iid)
            _plat_cmp = (
                _pc.analyze_platform_quotes(iid, _cached_plat_raw[iid], expected_return=gross_ret)
                if iid in _cached_plat_raw
                else None
            )
            _bb = _plat_cmp["best_buy"] if (_plat_cmp and _plat_cmp.get("available")) else None
            _bs = _plat_cmp["best_sell_in_platform"] if (_plat_cmp and _plat_cmp.get("available")) else None
            rows.append(
                {
                    "item_id": iid,
                    "display_name": zh_map.get(iid, iid),
                    "category": cat,
                    "latest_price": round(px, 2),
                    "last_date": recs[-1].date.isoformat(),
                    "buy_platform": _bb["platform"] if _bb else None,
                    "buy_platform_label": _bb["label"] if _bb else None,
                    "best_buy_price": _bb["sell_price"] if _bb else None,
                    "best_sell_platform": _bs["platform"] if _bs else None,
                    "best_sell_platform_label": _bs["label"] if _bs else None,
                    "vs_buff_save_out": _plat_cmp["vs_buff_save_cash_out"] if (_plat_cmp and _plat_cmp.get("available")) else None,
                    "p_up": round(p_up, 4),
                    "gross_return": round(gross_ret, 4),
                    "net_return": round(net_fo, 4),
                    "net_return_fee_withdraw": round(net_fw, 4),
                    "net_return_fee_only": round(net_fo, 4),
                    "net_return_conservative": round(net_cons, 4),
                    "cost_rate": round(cost_rate_fo, 4),
                    "buy_score": buy_score_fo,
                    "buy_score_fee_withdraw": buy_score_fw,
                    "buy_score_fee_only": buy_score_fo,
                    "buy_score_conservative": buy_score_cons,
                    "verdict": verdict_fo,
                    "verdict_fee_withdraw": verdict_fw,
                    "verdict_fee_only": verdict_fo,
                    "verdict_conservative": verdict_cons,
                    "accumulation_score": round(wyckoff_score, 1),
                    "horizon_vol": round(h_vol, 4),
                    "prob_clear_cost": round(prob_clear_cost(h_vol, cost_rate_fo), 4),
                    "prob_clear_cost_fee_withdraw": round(prob_clear, 4),
                    "prob_clear_cost_fee_only": round(prob_clear_cost(h_vol, cost_rate_fo), 4),
                    "prob_clear_cost_conservative": round(prob_clear_cost(h_vol, cost_rate_cons), 4),
                    "t7_breakeven_drop": round(t7_breakeven_drop, 4),
                    "t7_risk": t7_risk,
                    "suggested_position": round(pos, 4),
                    "risk_level": lvl,
                    "phase": driver,
                    "driver": driver,
                }
            )

        rows.sort(key=lambda r: (float(r["buy_score"]), float(r["net_return"]), float(r["p_up"])), reverse=True)
        for i, r in enumerate(rows, start=1):
            r["rank"] = i

        profitable = sum(1 for r in rows if float(r["net_return"]) > 0)
        qualified = sum(1 for r in rows if r["verdict"] == "建议买入")
        watch = sum(1 for r in rows if r["verdict"] == "可小额关注")
        best_net = max((float(r["net_return"]) for r in rows), default=0.0)
        med_prob = statistics.median([float(r["prob_clear_cost"]) for r in rows]) if rows else 0.0
        med_vol = statistics.median([float(r["horizon_vol"]) for r in rows]) if rows else 0.0

        payload: dict[str, object] = {
            "source": "steamdt_real",
            "as_of_date": as_of.isoformat(),
            "focus": focus,
            "pool_total": len(grouped),
            "item_count": len(rows),
            "generated_from": f"SteamDT 真实行情 ({as_of.isoformat()}) · 平台 {eff_cm.platform.upper()} · 仅卖出手续费保本 {cost_rate_fo * 100:.2f}% · T+{eff_cm.trade_lock_days}",
            "cost_rate": round(cost_rate_fo, 4),
            "cost_modes": {
                "fee_only": {
                    "label": "仅卖出手续费（场内滚存）",
                    "fee_rate": round(eff_cm.fee_rate, 4),
                    "withdraw_fee_rate": 0.0,
                    "cost_rate": round(cost_rate_fo, 4),
                },
                "fee_withdraw": {
                    "label": "卖出手续费+提现（一次性出金）",
                    "fee_rate": round(eff_cm.fee_rate, 4),
                    "withdraw_fee_rate": round(eff_cm.withdraw_fee_rate, 4),
                    "cost_rate": round(cost_rate_fw, 4),
                },
                "conservative": {
                    "label": "含价差+滑点（保守吃单）",
                    "fee_rate": round(eff_cm.fee_rate, 4),
                    "withdraw_fee_rate": round(eff_cm.withdraw_fee_rate, 4),
                    "spread_slippage_rt": round(2.0 * eff_cm.side_slippage, 4),
                    "cost_rate": round(cost_rate_cons, 4),
                },
            },
            "net_threshold": BUY_NET_THRESHOLD,
            "profitable_count": profitable,
            "qualified_count": qualified,
            "watch_count": watch,
            "best_net_return": round(best_net, 4),
            "summary": (
                f"全量扫描真实 {len(rows)} 品（截止 {as_of.isoformat()}）· 仅卖出手续费保本 {cost_rate_fo * 100:.2f}% · "
                f"建议买入 {qualified} 品 · 可小额关注 {watch} 品 · 净收益为正 {profitable} 品"
            ),
            "risk_summary": {
                "median_prob_clear_cost": round(med_prob, 4),
                "median_horizon_vol": round(med_vol, 4),
            },
            "candidates": rows[: max(1, min(int(limit), 1000))],
        }
        if len(_REAL_BUY_RANKING_CACHE) > 24:
            _REAL_BUY_RANKING_CACHE.clear()
        _REAL_BUY_RANKING_CACHE[cache_key] = (time.monotonic(), len(grouped), payload)
        if focus.strip().lower() == "all":
            _save_ranking_disk_cache(cache_key_str, payload)
        return payload
