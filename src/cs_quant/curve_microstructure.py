"""纯价格/OHLC/小时级曲线的威科夫主力微观结构与横截面大盘传导模块。

解决的核心痛点：
  1. 真实 K 线往往没有每日历史存世量（``supply``）或真实成交量（``volume``），
     传统依赖「存世量下降」的规则在纯曲线上会退化为 0 分；
  2. 单标的日线噪声大，主力资金进出 CS2 市场时往往遵循「龙头与大盘先行 →
     个股滞后传导（Lead-Lag `t = +6.00`）」与「威科夫 K 线承接/派发微观结构
     （下影托盘买墙、收盘位置 CLV、极差收敛、重心抬升 `t = +2.77`）」。

严格无前视（Zero-Lookahead）保证：
  - 横截面每日大盘指数 ``mkt_daily[d]`` 仅由 ``d-1 -> d`` 当日对数收益等权均值构成；
  - 面板回归在任意历史评估时点 ``as_of_date`` 训练时，严格过滤所有样本标签终点
    ``target_end_date <= as_of_date``，绝不触碰 ``as_of_date`` 之后的任何价格！
"""

from __future__ import annotations

from datetime import date
from math import log, sqrt, tanh
from statistics import mean, pstdev
from time import monotonic
from typing import Any

from .data import MarketRecord

BELLWETHER_ITEMS: frozenset[str] = frozenset(
    {
        "AK-47 | Redline (Field-Tested)",
        "AK-47 | Redline (Minimal Wear)",
        "AWP | Asiimov (Field-Tested)",
        "Dreams & Nightmares Case",
        "Kilowatt Case",
        "★ Karambit | Doppler (Factory New)",
        "★ Butterfly Knife | Fade (Factory New)",
    }
)

_PANEL_CACHE: dict[tuple[int, str], dict[str, Any]] = {}
_PANEL_CACHE_MEM: tuple[float, dict[str, Any]] | None = None
_PANEL_CACHE_TTL_SECONDS = 300.0


def extract_curve_microstructure(records: list[MarketRecord]) -> dict[str, float]:
    """仅从单条标的的 OHLC + 可选 1h 微观字段中提取威科夫主力曲线指标（无前视）。"""
    ordered = sorted(records, key=lambda r: r.date)
    n = len(ordered)
    if n < 3:
        return {
            "clv_7d": 0.5,
            "wick_balance_7d": 0.0,
            "range_squeeze": 1.0,
            "higher_low_ratio": 0.0,
            "lower_high_ratio": 0.0,
            "efficiency_10d": 0.0,
            "twap_support_7d": 0.0,
            "dip_recovery_7d": 0.0,
            "jump_ratio_7d": 0.0,
            "active_hours_expansion": 1.0,
        }

    prices = [r.price for r in ordered]
    opens = [r.open if (r.open is not None and r.open > 0) else r.price for r in ordered]
    highs = [max(r.price, opens[i], r.high or r.price) for i, r in enumerate(ordered)]
    lows = [
        min(r.price, opens[i], r.low if (r.low is not None and r.low > 0) else r.price)
        for i, r in enumerate(ordered)
    ]

    w7 = range(max(0, n - 7), n)
    clvs: list[float] = []
    wick_bals: list[float] = []
    for k in w7:
        rng = highs[k] - lows[k]
        if rng > max(prices[k] * 1e-5, 1e-6):
            clvs.append((prices[k] - lows[k]) / rng)
        else:
            # 无日内振幅时用日涨跌近似收盘强弱
            prev_p = prices[k - 1] if k > 0 else prices[k]
            clvs.append(0.62 if prices[k] > prev_p else (0.38 if prices[k] < prev_p else 0.50))
        body_hi = max(opens[k], prices[k])
        body_lo = min(opens[k], prices[k])
        lower_wick = max(0.0, body_lo - lows[k]) / max(prices[k], 1e-6)
        upper_wick = max(0.0, highs[k] - body_hi) / max(prices[k], 1e-6)
        wick_bals.append(lower_wick - upper_wick)

    def _eff_range(idx: int) -> float:
        prev_p = prices[idx - 1] if idx > 0 else prices[idx]
        true_hi = max(highs[idx], prev_p)
        true_lo = min(lows[idx], prev_p)
        return (true_hi - true_lo) / max(prices[idx], 1e-6)

    rng_7 = mean(_eff_range(k) for k in range(max(0, n - 7), n))
    rng_30 = mean(_eff_range(k) for k in range(max(0, n - 30), n))
    range_squeeze = rng_7 / max(rng_30, 1e-5)

    lo_7 = min(lows[-7:])
    lo_21 = min(lows[-21:]) if n >= 21 else min(lows)
    hi_7 = max(highs[-7:])
    hi_21 = max(highs[-21:]) if n >= 21 else max(highs)
    higher_low_ratio = (lo_7 - lo_21) / max(prices[-1], 1e-6)
    lower_high_ratio = (hi_21 - hi_7) / max(prices[-1], 1e-6)

    k_eff = min(10, n - 1)
    net_move = abs(log(prices[-1] / prices[-1 - k_eff])) if prices[-1 - k_eff] > 0 else 0.0
    path_move = sum(
        abs(log(prices[k] / prices[k - 1]))
        for k in range(n - k_eff, n)
        if prices[k - 1] > 0 and prices[k] > 0
    )
    efficiency_10d = net_move / max(path_move, 1e-6)

    # 小时级高频微观特征（最近 7 天可用时提取）
    twap_diffs = [
        (ordered[k].price - float(ordered[k].twap)) / float(ordered[k].twap)
        for k in w7
        if ordered[k].twap and float(ordered[k].twap) > 0
    ]
    dip_recs = [
        float(ordered[k].dip_recovery)
        for k in w7
        if ordered[k].dip_recovery is not None
    ]
    jumps = [
        float(ordered[k].intraday_jump)
        for k in w7
        if ordered[k].intraday_jump is not None
    ]
    act_recent = [
        float(ordered[k].active_hours)
        for k in w7
        if ordered[k].active_hours is not None
    ]
    act_base = [
        float(ordered[k].active_hours)
        for k in range(max(0, n - 45), n)
        if ordered[k].active_hours is not None
    ]
    if act_recent and len(act_base) >= 10:
        sorted_base = sorted(act_base)
        floor_act = max(1.0, sorted_base[max(0, int(0.25 * (len(sorted_base) - 1)))])
        active_exp = mean(act_recent) / floor_act
    else:
        active_exp = 1.0

    return {
        "clv_7d": round(mean(clvs), 4),
        "wick_balance_7d": round(mean(wick_bals), 5),
        "range_squeeze": round(range_squeeze, 4),
        "higher_low_ratio": round(higher_low_ratio, 4),
        "lower_high_ratio": round(lower_high_ratio, 4),
        "efficiency_10d": round(efficiency_10d, 4),
        "twap_support_7d": round(mean(twap_diffs), 5) if twap_diffs else 0.0,
        "dip_recovery_7d": round(mean(dip_recs), 4) if dip_recs else 0.0,
        "jump_ratio_7d": round(mean(jumps), 4) if jumps else 0.0,
        "active_hours_expansion": round(active_exp, 4),
    }


def invalidate_panel_cache() -> None:
    """当拉取新饰品或刷新真实行情后调用，强制面板与特征缓存重建。"""
    global _PANEL_CACHE_MEM
    _PANEL_CACHE.clear()
    _PANEL_CACHE_MEM = None
    try:
        from .real_data import invalidate_real_dataset_cache

        invalidate_real_dataset_cache()
    except Exception:
        pass


def get_real_panel_context() -> dict[str, Any]:
    """加载并缓存本地真实 SteamDT 面板上下文（带内存 TTL 缓存，避免每次调用重读磁盘）。"""
    global _PANEL_CACHE_MEM
    now = monotonic()
    if _PANEL_CACHE_MEM is not None and (now - _PANEL_CACHE_MEM[0]) < _PANEL_CACHE_TTL_SECONDS:
        return _PANEL_CACHE_MEM[1]

    from .real_data import load_real_kline_dataset

    grouped, summaries = load_real_kline_dataset()
    if not grouped:
        return {}
    sig_key = (
        len(grouped),
        f"{sum(s.rows for s in summaries)}:{max((s.last_date or '' for s in summaries), default='')}",
    )
    cached = _PANEL_CACHE.get(sig_key)
    if cached is not None:
        _PANEL_CACHE_MEM = (now, cached)
        return cached

    items = sorted(grouped)
    all_dates = sorted({r.date for recs in grouped.values() for r in recs})
    price_at = {iid: {r.date: r for r in recs} for iid, recs in grouped.items()}

    mkt_daily: dict[date, float] = {}
    bell_daily: dict[date, float] = {}
    for idx in range(1, len(all_dates)):
        d_prev, d_curr = all_dates[idx - 1], all_dates[idx]
        rs: list[float] = []
        brs: list[float] = []
        for iid in items:
            r0 = price_at[iid].get(d_prev)
            r1 = price_at[iid].get(d_curr)
            if r0 and r1 and r0.price > 0 and r1.price > 0:
                val = log(r1.price / r0.price)
                rs.append(val)
                if iid in BELLWETHER_ITEMS:
                    brs.append(val)
        mkt_daily[d_curr] = mean(rs) if rs else 0.0
        bell_daily[d_curr] = mean(brs) if brs else mkt_daily[d_curr]

    # 仅在真正需要 wyckoff_panel 训练时才惰性预计算，避免拖慢方向分类器冷启动！
    ctx = {
        "grouped": grouped,
        "mkt_daily": mkt_daily,
        "bell_daily": bell_daily,
        "precomputed": None,
    }
    _PANEL_CACHE.clear()
    _PANEL_CACHE[sig_key] = ctx
    _PANEL_CACHE_MEM = (monotonic(), ctx)
    return ctx


def get_precomputed_wyckoff_panel() -> dict[str, list[tuple[date, float, float, list[float]]]]:
    ctx = get_real_panel_context()
    if not ctx:
        return {}
    if ctx.get("precomputed") is not None:
        return ctx["precomputed"]
    grouped = ctx["grouped"]
    mkt_daily = ctx["mkt_daily"]
    bell_daily = ctx["bell_daily"]
    precomputed: dict[str, list[tuple[date, float, float, list[float]]]] = {}
    for iid in sorted(grouped):
        recs = grouped[iid]
        rows_i: list[tuple[date, float, float, list[float]]] = []
        for t in range(35, len(recs)):
            f_vec, sig = build_wyckoff_panel_feature(recs[: t + 1], mkt_daily, bell_daily)
            rows_i.append((recs[t].date, recs[t].price, sig, f_vec))
        precomputed[iid] = rows_i
    ctx["precomputed"] = precomputed
    return precomputed


def build_wyckoff_panel_feature(
    records_upto_t: list[MarketRecord],
    mkt_daily: dict[date, float] | None = None,
    bell_daily: dict[date, float] | None = None,
) -> tuple[list[float], float]:
    """构造 10 维无量纲「横截面大盘传导 + 威科夫 K 线主力承接」特征向量与当期波动率。

    严格因果：只读取 ``records_upto_t`` 及其对应日期 ``<= t`` 的市场日收益率。
    当 ``mkt_daily`` 缺失（如单测合成序列）时，自动回退使用 ``steam_index`` 对数变化率。
    """
    n = len(records_upto_t)
    prices = [r.price for r in records_upto_t]
    opens = [r.open if (r.open is not None and r.open > 0) else r.price for r in records_upto_t]
    highs = [max(r.price, opens[i], r.high or r.price) for i, r in enumerate(records_upto_t)]
    lows = [
        min(r.price, opens[i], r.low if (r.low is not None and r.low > 0) else r.price)
        for i, r in enumerate(records_upto_t)
    ]
    dates = [r.date for r in records_upto_t]

    r1 = log(prices[-1] / prices[-2]) if n >= 2 and prices[-2] > 0 else 0.0
    r3 = log(prices[-1] / prices[-4]) if n >= 4 and prices[-4] > 0 else 0.0
    r7 = log(prices[-1] / prices[-8]) if n >= 8 and prices[-8] > 0 else 0.0

    def _mkt_at(idx: int) -> float:
        d = dates[idx]
        if mkt_daily and d in mkt_daily:
            return mkt_daily[d]
        if idx >= 1 and records_upto_t[idx - 1].steam_index > 0 and records_upto_t[idx].steam_index > 0:
            return log(records_upto_t[idx].steam_index / records_upto_t[idx - 1].steam_index)
        return 0.0

    def _bell_at(idx: int) -> float:
        d = dates[idx]
        if bell_daily and d in bell_daily:
            return bell_daily[d]
        return _mkt_at(idx)

    m1 = _mkt_at(n - 1)
    m3 = sum(_mkt_at(k) for k in range(max(1, n - 3), n))
    m7 = sum(_mkt_at(k) for k in range(max(1, n - 7), n))
    m14 = sum(_mkt_at(k) for k in range(max(1, n - 14), n))
    b3 = sum(_bell_at(k) for k in range(max(1, n - 3), n))

    k_win = min(60, n - 1)
    ir = [
        log(prices[-k] / prices[-k - 1])
        for k in range(1, k_win + 1)
        if prices[-k - 1] > 0 and prices[-k] > 0
    ]
    mr = [_mkt_at(n - k) for k in range(1, len(ir) + 1)]
    if len(ir) >= 5 and len(mr) == len(ir):
        mm, im = mean(mr), mean(ir)
        mv = sum((x - mm) ** 2 for x in mr)
        cov = sum((x - mm) * (y - im) for x, y in zip(mr, ir))
        beta = max(0.3, min(1.8, cov / mv)) if mv > 1e-8 else 1.0
    else:
        beta = 1.0

    clvs: list[float] = []
    wicks: list[float] = []
    for k in range(max(0, n - 7), n):
        rng = highs[k] - lows[k]
        clvs.append((prices[k] - lows[k]) / rng if rng > max(prices[k] * 1e-5, 1e-6) else 0.5)
        b_hi, b_lo = max(opens[k], prices[k]), min(opens[k], prices[k])
        wicks.append(((b_lo - lows[k]) - (highs[k] - b_hi)) / max(prices[k], 1e-6))

    clv7 = mean(clvs) - 0.5 if clvs else 0.0
    wick7 = mean(wicks) if wicks else 0.0
    lo7 = min(lows[-7:])
    lo21 = min(lows[-21:]) if n >= 21 else lo7
    higher_low = (lo7 - lo21) / max(prices[-1], 1e-6)

    sigma = max(pstdev(ir[:30]) if len(ir) >= 5 else 0.02, 0.004)
    # 用 tanh 限制极端异动（防止把 -25% 独立崩盘飞刀误判为补涨机会）
    ll1 = 2.0 * tanh(((beta * m1 - r1) / sigma) / 2.0)
    ll3 = 2.0 * tanh(((beta * m3 - r3) / (sigma * sqrt(3.0))) / 2.0)
    ll7 = 2.0 * tanh(((beta * m7 - r7) / (sigma * sqrt(7.0))) / 2.0)
    llb = 2.0 * tanh(((beta * b3 - r3) / (sigma * sqrt(3.0))) / 2.0)
    # 威科夫托盘门控交互项：滞后大盘 + 日内收盘承接强 = 护盘洗盘后的高胜率补涨
    support_gate = max(0.0, clv7 + 0.15) * max(0.0, ll3)

    return [
        ll1,
        ll3,
        ll7,
        llb,
        max(-3.5, min(3.5, m7 / (sigma * sqrt(7.0)))),
        max(-3.5, min(3.5, m14 / (sigma * sqrt(14.0)))),
        clv7 * 2.0,
        max(-3.0, min(3.0, wick7 / sigma)),
        max(-3.0, min(3.0, higher_low / (sigma * sqrt(7.0)))),
        support_gate,
    ], sigma
